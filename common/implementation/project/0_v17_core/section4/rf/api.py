"""Explicit-format RF input, fixed WPT and frozen feature bundles.

No payload values, router, semantic model, hardware or network access.
Batch 20260919-155242.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict
import hashlib
from pathlib import Path
import math

import numpy as np

from section4.contracts import RFBlockBatch, RFFormatSpec, FeatureBundle
from section4.ingest.artifacts import (ArtifactWriter, artifact_path, digest,
                                      file_hash, read_json, resolve_index)
from section4.paths import PROJECT_ROOT, RAW_ROOT, resolve_output_dir


def _get(row, key, default=None):
    return row.get(key, default) if isinstance(row, dict) else getattr(row, key, default)


def validate_format(spec):
    if isinstance(spec, dict):
        spec = RFFormatSpec(**spec)
    dtype = np.dtype(spec.dtype)
    if not spec.dtype.startswith(("<", ">")) or dtype.kind not in "fc":
        raise ValueError("explicit endian float/complex dtype required")
    if not spec.shape or any(type(d) is not int or d < 1 for d in spec.shape):
        raise ValueError("positive integer RF shape required")
    if type(spec.block_bytes) is not int or spec.block_bytes < 1 or math.prod(spec.shape) * dtype.itemsize != spec.block_bytes:
        raise ValueError("RF shape/dtype/block_bytes mismatch")
    if spec.layout != ("interleaved_complex" if dtype.kind == "c" else "real"):
        raise ValueError("unsupported RF layout for dtype")
    if spec.status not in ("confirmed", "layout_confirmed", "unverified"):
        raise ValueError("RF format status must be confirmed, layout_confirmed or unverified")
    if spec.status == "layout_confirmed":
        for key in ("sample_type", "shape", "block_bytes"):
            component = spec.component_evidence.get(key, {})
            if component.get("status") != "confirmed" or not component.get("source"):
                raise ValueError("layout_confirmed requires component capture-code evidence: " + key)
        if dtype.kind != "c" or dtype.itemsize != 8 or tuple(spec.shape) != (128,) or spec.block_bytes != 1024:
            raise ValueError("capture-code layout is complex64, 128 samples, 1024 bytes")
    if spec.status == "confirmed" and spec.component_evidence:
        if spec.component_evidence.get("byte_order", {}).get("status") != "confirmed":
            raise ValueError("full format confirmation requires byte-order evidence")
    if spec.status == "confirmed" and not spec.evidence:
        raise ValueError("confirmed RF format requires capture-code evidence")
    if spec.status != "confirmed" and not spec.allow_unverified:
        raise ValueError("RF format unverified; candidate diagnostics require explicit opt-in")
    if type(spec.batch_size) is not int or spec.batch_size < 1:
        raise ValueError("positive batch_size required")
    return spec


def iter_rf_blocks(capture, format_spec, start=0, count=None):
    spec = validate_format(format_spec)
    path = Path(_get(capture, "rf_path"))
    size = path.stat().st_size
    if size != _get(capture, "rf_bytes"):
        raise ValueError("RF source size changed since inventory")
    if size % spec.block_bytes:
        raise ValueError("RF file has a partial trailing block")
    total = size // spec.block_bytes
    if type(start) is not int or start < 0 or start > total:
        raise ValueError("RF start out of range")
    count = total - start if count is None else count
    if type(count) is not int or count < 0 or start + count > total:
        raise ValueError("RF count out of range")
    format_id = digest({k: v for k, v in asdict(spec).items() if k not in ("batch_size", "allow_unverified")})
    mismatch = total != _get(capture, "logged_valid_frames")
    with path.open("rb") as stream:
        stream.seek(start * spec.block_bytes)
        for first in range(start, start + count, spec.batch_size):
            n = min(spec.batch_size, start + count - first)
            raw = stream.read(n * spec.block_bytes)
            if len(raw) != n * spec.block_bytes:
                raise ValueError("short RF read")
            values = np.frombuffer(raw, dtype=spec.dtype).reshape((n,) + tuple(spec.shape))
            if not np.isfinite(values).all():
                raise ValueError(f"non-finite RF values at {path}:{first}")
            records = []
            for j in range(n):
                block = first + j
                records.append(dict(record_id=f"{_get(capture, 'capture_id')}@{block * spec.block_bytes}:{spec.block_bytes}",
                    capture_id=_get(capture, "capture_id"), source_file=str(path.resolve()),
                    byte_offset=block * spec.block_bytes, byte_length=spec.block_bytes, block_index=block,
                    tx_id=_get(capture, "tx_id"), rx_id=_get(capture, "rx_id"), rf_format_id=format_id,
                    rf_format_status=spec.status, alignment_status="count_mismatch" if mismatch else "unresolved",
                    origin=_get(capture, "origin", "real"), rf_role="preamble", rf_role_source="user_confirmed",
                    attempt_id=None, image_index=None, frame_id=None, local_attempt=None,
                    source_content_id=None, global_transmission_id=None,
                    transmission_evidence=None,
                    source_block_sha256=hashlib.sha256(raw[j * spec.block_bytes:(j + 1) * spec.block_bytes]).hexdigest()))
            yield RFBlockBatch(values, records)


def match_rf_to_frames(capture, attempts, evidence):
    """Return a candidate or proven linkage; never infer missing block positions.

    Count equality alone returns no frame IDs. A caller must provide an explicit
    capture-order statement and its provenance for confirmed positional linkage.
    """
    block_bytes = evidence.get("block_bytes", 1024)
    if type(block_bytes) is not int or block_bytes <= 0:
        raise ValueError("positive linkage block_bytes required")
    rows = [r for r in attempts if _get(r, "tx_id") == _get(capture, "tx_id") and
            _get(r, "rx_id") == _get(capture, "rx_id") and _get(r, "source_line") is not None]
    rows.sort(key=lambda r: _get(r, "source_line"))
    ordered = [(r, f) for r in rows for f in _get(r, "frame_ids_receive_order")]
    size = _get(capture, "rf_bytes")
    total = size // block_bytes
    consistent = size % block_bytes == 0 and total == len(ordered) == _get(capture, "logged_valid_frames")
    status = "count_mismatch" if not consistent else "unresolved"
    if consistent and evidence.get("ordering") == "same_as_rounds_receive_order" and evidence.get("source"):
        if not _get(capture, "log_order_valid", False):
            raise ValueError("cannot confirm linkage from conflicted logs")
        if evidence.get("status") in ("confirmed", "assumed"):
            status = evidence["status"]
    links = []
    for i in range(total):
        link = dict(rf_record_id=f"{_get(capture, 'capture_id')}@{i * block_bytes}:{block_bytes}",
                    alignment_status=status, evidence=evidence, attempt_id=None,
                    image_index=None, frame_id=None, local_attempt=None,
                    source_content_id=None, global_transmission_id=None, transmission_evidence=None)
        if status in ("confirmed", "assumed"):
            row, frame = ordered[i]
            link.update(attempt_id=_get(row, "attempt_id"), image_index=_get(row, "image_index"),
                        frame_id=frame, local_attempt=_get(row, "local_attempt"),
                        source_content_id=_get(row, "source_content_id"),
                        global_transmission_id=_get(row, "global_transmission_id"),
                        transmission_evidence=_get(row, "transmission_evidence"))
        links.append(link)
    return links


def make_split_plan(records, protocol):
    allowed = {"history_train", "history_val", "target_analysis", "unassigned"}
    assignments = protocol.get("by_capture", {})
    group_assignments = protocol.get("by_group", {})
    groups = protocol.get("groups", {})
    seen, group_splits, content_splits, event_splits, receiver_splits, unresolved_tx_splits = set(), {}, {}, {}, {}, {}
    output = []
    for r in records:
        rid, cap = r["record_id"], r["capture_id"]
        if rid in seen:
            raise ValueError("duplicate RF record_id")
        seen.add(rid)
        split = assignments.get(cap, "unassigned")
        if split not in allowed:
            raise ValueError("unsupported observation split")
        group = groups.get(rid, {})
        if group and (not group.get("id") or not group.get("evidence")):
            raise ValueError("explicit independence group needs id and evidence")
        unresolved_real_event = r.get("origin", "real") == "real" and not (
            r.get("alignment_status") == "confirmed" and r.get("global_transmission_id") and r.get("transmission_evidence"))
        default_gid = "unresolved-tx-campaign:" + r["tx_id"] if unresolved_real_event else "capture-file:" + cap
        gid = group.get("id", default_gid)
        group_split = group_assignments.get(gid)
        if group_split is not None:
            if group_split not in allowed:
                raise ValueError("unsupported group observation split")
            if split != "unassigned" and split != group_split:
                raise ValueError("capture and group split declarations conflict")
            split = group_split
        # A group-specific role must still pass all event and receiver guards.
        receiver_splits.setdefault(r["rx_id"], set()).add(split)
        if unresolved_real_event and split != "unassigned":
            unresolved_tx_splits.setdefault(r["tx_id"], set()).add(split)
        row = dict(record_id=rid, split=split, independence_group_id=gid,
                   group_evidence=group.get("evidence", "all receivers/rounds of this Tx kept together until event identity is evidenced" if unresolved_real_event else "file boundary only; within-file events unresolved"),
                   aggregation_unit=protocol.get("aggregation_unit", "preamble_block"),
                   independence_status="unresolved_event_identity" if unresolved_real_event else group.get("status", "conservative_file_only"))
        output.append(row)
        for mapping, key in ((group_splits, gid), (content_splits, r.get("source_content_id") if protocol.get("require_disjoint_content", False) else None),
                             (event_splits, r.get("global_transmission_id"))):
            if key is not None and split != "unassigned":
                mapping.setdefault(key, set()).add(split)
    if any(len(v) > 1 for mapping in (group_splits, content_splits, event_splits) for v in mapping.values()):
        raise ValueError("group/content/transmission crosses observation splits")
    if any(len(v) > 1 for v in unresolved_tx_splits.values()):
        raise ValueError("unresolved same-Tx events across receivers cannot cross splits")
    if any("target_analysis" in splits and splits.intersection({"history_train", "history_val"})
           for splits in receiver_splits.values()):
        raise ValueError("target receiver cannot participate in historical fit/calibration")
    return dict(protocol=protocol, records=output, split_hash=digest(output),
                held_out_eligible=bool(output) and all(r["independence_status"] == "confirmed" and
                                                      r["split"] != "unassigned" for r in output),
                note="No random RF-block splitting. Unresolved real events group all receivers of a Tx. Equal payload bytes are allowed for RF; content-disjoint testing is an explicit optional protocol.")


def decompose(values, config):
    """Fixed 1-D WPT along last sample axis; all channel axes preserved."""
    import pywt
    values = np.asarray(values)
    if values.ndim < 2 or not values.shape[0] or not np.isfinite(values).all():
        raise ValueError("finite nonempty [record,...,sample] array required")
    family, level = config["family"], config["level"]
    boundary, order = config["boundary"], config.get("order", "freq")
    if type(level) is not int or level < 1 or 2 ** level > values.shape[-1]:
        raise ValueError("WPT level incompatible with sample length")
    if config.get("axis", -1) != -1 or order not in ("freq", "natural"):
        raise ValueError("only declared last-axis WPT and freq/natural ordering supported")
    packet = pywt.WaveletPacket(values, family, mode=boundary, maxlevel=level, axis=-1)
    nodes = packet.get_level(level, order=order)
    blocks, slices, shapes, offset = [], [], [], 0
    for node in nodes:
        flat = node.data.reshape(values.shape[0], -1)
        blocks.append(flat)
        slices.append([[offset, offset + flat.shape[1]]])
        shapes.append(list(node.data.shape[1:]))
        offset += flat.shape[1]
    representation = dict(wpt=dict(family=family, level=level, boundary=boundary, order=order, axis=-1),
        band_slices=slices, band_labels=[node.path for node in nodes], band_shapes=shapes,
        input_shape=list(values.shape[1:]), coefficient_count=offset,
        complex_definition="complex-linear WPT; no independent amplitude/phase decomposition",
        padding="wavelet boundary extension only", cropping="reconstruction cropped to original last axis",
        signal_domain=config.get("signal_domain", "unknown"),
        descriptor="fixed_wpt_coefficients_real_imag", descriptor_status="explicit_diagnostic_not_trained_identity_model",
        normalization=dict(method="none"), historical_mean_real=None, historical_mean_imag=None)
    return np.concatenate(blocks, axis=1), representation


def reconstruct(coefficients, representation):
    import pywt
    coefficients = _validate_coefficients(coefficients, representation)
    wpt = representation["wpt"]
    packet = pywt.WaveletPacket(None, wpt["family"], mode=wpt["boundary"], maxlevel=wpt["level"], axis=-1)
    for label, spans, shape in zip(representation["band_labels"], representation["band_slices"], representation["band_shapes"]):
        flat = np.concatenate([coefficients[:, a:b] for a, b in spans], axis=1)
        packet[label] = flat.reshape((len(coefficients),) + tuple(shape))
    values = packet.reconstruct(update=False)
    return values[..., :representation["input_shape"][-1]]


def _validate_coefficients(coefficients, representation):
    x = np.asarray(coefficients)
    if x.ndim != 2 or x.shape[1] != representation["coefficient_count"] or not np.isfinite(x).all():
        raise ValueError("coefficient dimensions/values incompatible with representation")
    return x


def intervene_band(coefficients, band_id, intervention, representation):
    x = _validate_coefficients(coefficients, representation).copy()
    if isinstance(band_id, str):
        band_id = representation["band_labels"].index(band_id)
    if type(band_id) is not int or not 0 <= band_id < len(representation["band_slices"]):
        raise ValueError("band_id out of range")
    kind = intervention if isinstance(intervention, str) else intervention["kind"]
    for a, b in representation["band_slices"][band_id]:
        if kind == "zero":
            x[:, a:b] = 0
        elif kind == "attenuate":
            alpha = intervention["alpha"]
            if not np.isfinite(alpha) or not 0 <= alpha <= 1:
                raise ValueError("attenuation alpha must be in [0,1]")
            x[:, a:b] *= alpha
        elif kind == "history_mean":
            if representation.get("historical_mean_real") is None:
                raise ValueError("history_train means unavailable")
            mean = np.asarray(representation["historical_mean_real"])
            if np.iscomplexobj(x):
                mean = mean + 1j * np.asarray(representation["historical_mean_imag"])
            x[:, a:b] = mean[a:b]
        elif kind != "none":
            raise ValueError("unsupported intervention")
    return x


def encode_coefficients(coefficients, representation):
    x = _validate_coefficients(coefficients, representation)
    features = np.concatenate([x.real, x.imag], axis=1).astype(np.float64)
    norm = representation["normalization"]
    if norm["method"] == "history_zscore":
        features = (features - np.asarray(norm["mean"])) / np.asarray(norm["scale"])
    elif norm["method"] != "none":
        raise ValueError("unsupported frozen normalization")
    if not np.isfinite(features).all():
        raise ValueError("non-finite frozen features")
    return features


def prepare_features(captures, format_spec, representation_config, split_plan, output_dir):
    spec = validate_format(format_spec)
    config = dict(representation_config)
    resolve_output_dir(PROJECT_ROOT, config.get("raw_root", RAW_ROOT), output_dir)
    if spec.status != "confirmed" and config.get("mode") != "candidate_diagnostic":
        raise ValueError("unverified RF format requires candidate_diagnostic mode")
    # No file is written until all format, split and numeric validation succeeds.
    budget = config.get("blocks_per_capture", 4)
    if type(budget) is not int or budget < 1:
        raise ValueError("explicit positive blocks_per_capture budget required")
    arrays, records, actual_bytes = [], [], 0
    source_metadata, capture_qa = [], []
    for capture in captures:
        path = Path(_get(capture, "rf_path"))
        stat = path.stat()
        source_metadata.append(dict(path=str(path.resolve()), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns))
        total = stat.st_size // spec.block_bytes
        capture_qa.append(dict(capture_id=_get(capture, "capture_id"), file_bytes=stat.st_size,
            block_bytes=spec.block_bytes, blocks=total, logged_frames=_get(capture, "logged_valid_frames"),
            block_deficit=_get(capture, "logged_valid_frames") - total,
            alignment_status="unresolved" if total == _get(capture, "logged_valid_frames") else "count_mismatch"))
        for batch in iter_rf_blocks(capture, spec, count=min(total, budget)):
            arrays.append(batch.values)
            records.extend(batch.records)
            actual_bytes += batch.values.nbytes
    if not arrays:
        raise ValueError("no RF records selected")
    linkage = config.get("linkage", {})
    for row in records:
        row["origin"] = config.get("origin", "real")
        link = linkage.get(row["record_id"])
        if link:
            if link.get("rf_record_id") != row["record_id"]:
                raise ValueError("linkage record ID mismatch")
            if link.get("alignment_status") not in ("confirmed", "assumed", "unresolved", "count_mismatch"):
                raise ValueError("invalid linkage status")
            if link["alignment_status"] in ("confirmed", "assumed"):
                if row["alignment_status"] == "count_mismatch" or not link.get("evidence"):
                    raise ValueError("cannot override count mismatch or confirm linkage without evidence")
            elif any(link.get(k) is not None for k in ("attempt_id", "image_index", "frame_id", "local_attempt", "source_content_id", "global_transmission_id", "transmission_evidence")):
                raise ValueError("unresolved linkage cannot supply frame IDs")
            for key in ("alignment_status", "attempt_id", "image_index", "frame_id", "local_attempt",
                        "source_content_id", "global_transmission_id", "transmission_evidence"):
                row[key] = link.get(key)
    from section4.rf.acquisition import attach_acquisition_metadata
    records = attach_acquisition_metadata(records, config.get("acquisition_metadata", {}))
    if "records" in split_plan:
        protocol = split_plan["protocol"]
        resolved = make_split_plan(records, protocol)
        if resolved["records"] != split_plan["records"]:
            raise ValueError("split plan does not match selected RF rows/protocol")
    else:
        resolved = make_split_plan(records, split_plan)
    for row, split in zip(records, resolved["records"]):
        row.update(split)
    values = np.concatenate(arrays, axis=0)
    coeffs, rep = decompose(values, config)
    rep["rf_format"] = asdict(spec)
    rep["preprocessing"] = "none: preserve complex preamble values"
    rep["selection"] = dict(blocks_per_capture=budget, strategy="first blocks, equal maximum per capture; software smoke only")
    historical = np.array([r["split"] == "history_train" for r in records])
    norm = config.get("normalization", "none")
    if norm not in ("none", "history_zscore"):
        raise ValueError("unsupported normalization")
    if norm == "history_zscore" and not historical.any():
        raise ValueError("history_zscore requires history_train records")
    rep["fit_record_ids"] = [r["record_id"] for r in records if r["split"] == "history_train"]
    if historical.any():
        mean = coeffs[historical].mean(axis=0)
        rep["historical_mean_real"], rep["historical_mean_imag"] = mean.real.tolist(), mean.imag.tolist()
        if norm == "history_zscore":
            fit = encode_coefficients(coeffs[historical], rep)
            scale = fit.std(axis=0)
            scale[scale == 0] = 1.0
            rep["normalization"] = dict(method=norm, mean=fit.mean(axis=0).tolist(), scale=scale.tolist(),
                                          source_split="history_train", ddof=0)
    rep["representation_status"] = config.get("representation_status", "exploratory")
    rep["representation_evidence"] = config.get("representation_evidence")
    rep["representation_hash"] = digest(rep)
    features = encode_coefficients(coeffs, rep)
    error = float(np.max(np.abs(reconstruct(coeffs, rep) - values)))
    writer = ArtifactWriter(output_dir, "B", config.get("raw_root", RAW_ROOT),
        prefix=config.get("prefix"), origin=config.get("origin", "real"),
        config=dict(format=asdict(spec), representation=config, split=resolved),
        source_hash=digest(source_metadata))
    writer.jsonl("records.jsonl", records)
    npz_path = writer.path("features.npz")
    with npz_path.open("xb") as stream:
        np.savez_compressed(stream, features=features, coefficients=coeffs)
    writer.register("features.npz", npz_path, "npz_no_pickle")
    writer.json("representation.json", rep)
    writer.json("split_plan.json", resolved)
    writer.json("rf_format.json", asdict(spec))
    writer.json("source-metadata.json", source_metadata)
    writer.json("alignment-qa.json", dict(read_bytes=actual_bytes, selected_records=len(records),
        status_counts=dict(Counter(r["alignment_status"] for r in records)), captures=capture_qa,
        reconstruction_max_abs_error=error, held_out_eligible=resolved["held_out_eligible"],
        format_status=spec.status, cache_key=digest(dict(source=source_metadata,
            sampled_block_hashes=[r["source_block_sha256"] for r in records],
            code=writer.meta["code_revision_or_hash"], config=config, format=asdict(spec), split=resolved))))
    writer.text("rf-format-evidence.md", "# RF格式证据\n\n用途：用户确认是RF身份前导。\n\n"
        f"格式状态：{spec.status}；证据：{spec.evidence or '未找到采集写出点；当前只是显式候选解释'}。\n\n"
        f"分项证据：{spec.component_evidence}。\n\n"
        "layout_confirmed表示采集代码确认复数类型与块结构；字节序假设、信号域和帧联接仍分别追踪。\n"
        "有限浮点值与1024B整除不能单独确认字节序、变换域或帧联接。\n"
        "固定WPT系数描述器不是已训练身份网络。本次只完成该配置下的数据/软件验证。\n")
    writer.text("handoff.md", "# B RF接口\n\n用 section4.rf.api.load_feature_bundle 加载本目录时间前缀result-index。\n"
        "数组行与records逐行对应。C调用intervene_band/encode_coefficients，D/E复用冻结表示。\n"
        "未知图像/事件关联不自动补造；默认所有split=unassigned，不能用于声称独立held-out结果。\n")
    ready = (spec.status == "confirmed" and spec.domain != "unknown" and resolved["held_out_eligible"]
             and rep["representation_status"] == "confirmed" and bool(rep["representation_evidence"]))
    result = writer.finish({"fixed_rf_features": dict(status="run", evidence_level="real_smoke" if writer.meta["origin"] == "real" else "synthetic_fixture",
        reason="candidate interpretation" if spec.status != "confirmed" else "explicit format"),
        "scientific_ready": dict(status="run" if ready else "blocked",
                                 reason="requires confirmed binary layout/domain, representation and evidenced independent grouping")})
    return FeatureBundle(records, features, coeffs, rep, resolved, str(result))


def load_feature_bundle(path):
    index_path, index = resolve_index(path)
    if index.get("producer_task") != "B":
        raise ValueError("expected B feature bundle")
    rep = read_json(artifact_path(index_path, index, "representation.json"))
    expected = rep["representation_hash"]
    if digest({k: v for k, v in rep.items() if k != "representation_hash"}) != expected:
        raise ValueError("representation hash mismatch")
    with artifact_path(index_path, index, "records.jsonl").open("r", encoding="utf-8") as stream:
        import json
        records = [json.loads(line) for line in stream]
    with np.load(artifact_path(index_path, index, "features.npz"), allow_pickle=False) as archive:
        features, coefficients = archive["features"], archive["coefficients"]
    split = read_json(artifact_path(index_path, index, "split_plan.json"))
    if len(records) != len(features) or len(records) != len(coefficients):
        raise ValueError("feature record count mismatch")
    if not np.allclose(features, encode_coefficients(coefficients, rep), rtol=1e-10, atol=1e-12):
        raise ValueError("features inconsistent with frozen encoder")
    if [r["record_id"] for r in records] != [r["record_id"] for r in split["records"]]:
        raise ValueError("split/feature row alignment mismatch")
    if split["split_hash"] != digest(split["records"]) or len({r["record_id"] for r in records}) != len(records):
        raise ValueError("split hash or RF record uniqueness mismatch")
    return FeatureBundle(records, features, coefficients, rep, split, str(index_path))
