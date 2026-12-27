"""Worker 1: build_event_units. Guard/row-alignment audit: 20260920-001210.

Each unit is one receiving event = one source-image transmission seen by one
receiver. Frames within an event are aggregated (per-frame average across
rounds/retransmissions, then equal-weight average across unique frame IDs);
the resulting vector is a frozen 256-dim real descriptor derived from the
fixed db4 level=4 WPT over 128 complex64 samples.

The output is consumed by Worker 2 (coverage) and Worker 3 (plots) and is
NOT a Coverage/calibration/authentication result on its own.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from section4.contracts import SCHEMA_VERSION
from section4.ingest.artifacts import (ArtifactWriter, artifact_path, digest, file_hash,
                                       read_json, resolve_index)
from section4.paths import PROJECT_ROOT, RAW_ROOT, resolve_output_dir, within
from section4.rf.api import decompose, encode_coefficients

SESSION_SCHEMA = "section4.o2_session.units.v1"
PROTOCOL_ID = "o2_session_descriptive_v1"
EVIDENCE_LEVEL = "same_day_fixed_scene_descriptive"
INDEPENDENCE_STATUS = "within_session_dependence_unresolved"
WPT_CONFIG = dict(family="db4", level=4, boundary="periodization",
                  order="freq", axis=-1, signal_domain="unknown")
ASSUMED_ALIGNMENT = "assumed_user_branch_and_receive_order"
MISMATCH_ALIGNMENT = "count_mismatch_no_positions"


class RepresentationError(ValueError):
    """A changed mathematical representation must stop the run, not drop a unit."""


def _integer(value, name, minimum=0, maximum=None):
    if type(value) is not int or value < minimum or (maximum is not None and value > maximum):
        raise ValueError(f"invalid {name}: {value!r}")
    return value


def _project_path(path, project_root):
    path = Path(path)
    return (path if path.is_absolute() else project_root / path).resolve()


def _metadata_snapshot(root):
    """Metadata for all files under this run's input root, without content reads."""
    if not root.is_dir():
        raise ValueError("raw_root must be an existing directory")
    rows = []
    for path in sorted(root.rglob("*")):
        if path.is_file():
            stat = path.stat()
            rows.append([path.relative_to(root).as_posix(), stat.st_size, stat.st_mtime_ns])
    return dict(files=len(rows), bytes=sum(row[1] for row in rows), sha256=digest(rows),
                definition="canonical JSON of sorted relative_path,size,mtime_ns; NOT full content hash")


def _role_for_position(position: int) -> str:
    _integer(position, "source_position_1based", 1, 100)
    if 1 <= position <= 10:
        return "session_calibration_anchor"
    if 11 <= position <= 20:
        return "session_calibration_query"
    if 21 <= position <= 60:
        return "session_support"
    if 61 <= position <= 100:
        return "session_query"
    raise ValueError("source_position_1based out of 1..100: " + str(position))


def _stable_digest(*parts: Any) -> str:
    return digest(list(parts))


def _load_ledger(path: Path) -> dict:
    index_path, index = resolve_index(path)
    if index.get("producer_task") not in ("O2-acquisition-ledger", "o2-acquisition-ledger"):
        raise ValueError("ledger must come from the O2 acquisition ledger batch")
    out = {}
    source = dict(result_index=str(index_path), result_index_sha256=file_hash(index_path),
                  config_hash=index.get("config_hash"), origin=index.get("origin"), artifacts={})
    jsonl_names = ("source-events.jsonl", "attempt-links.jsonl", "sessions.jsonl")
    json_names = ("capture-alignment.json", "facts.json", "b-acquisition-metadata.json")
    for name in json_names:
        if name not in index["artifacts"]:
            raise ValueError("missing ledger artifact: " + name)
        source_path = artifact_path(index_path, index, name)
        out[name] = read_json(source_path)
        source["artifacts"][name] = dict(path=str(source_path), sha256=file_hash(source_path))
    for name in jsonl_names:
        if name not in index["artifacts"]:
            raise ValueError("missing ledger artifact: " + name)
        source_path = artifact_path(index_path, index, name)
        with source_path.open("r", encoding="utf-8") as fh:
            out[name] = [json.loads(line) for line in fh if line.strip()]
        source["artifacts"][name] = dict(path=str(source_path), sha256=file_hash(source_path))
    out["ledger_hash"] = source["result_index_sha256"]
    out["source"] = source
    return out


def _validate_plan(events, attempts, captures):
    """Reject inconsistent ownership/ranges before any RF content is read."""
    event_by_id, event_positions, planned = {}, set(), set()
    for event in events:
        eid = event["source_event_id"]
        position = _integer(event["source_position_1based"], "source_position_1based", 1, 100)
        position_key = (event["acquisition_session_id"], event["tx_id"], position)
        if not isinstance(eid, str) or not eid or eid in event_by_id or position_key in event_positions:
            raise ValueError("duplicate/invalid source event or source position")
        rxs = event["expected_receivers"]
        if not isinstance(rxs, list) or not rxs or len(set(rxs)) != len(rxs):
            raise ValueError("expected_receivers must be a nonempty unique list")
        if event.get("independence_status", INDEPENDENCE_STATUS) != INDEPENDENCE_STATUS:
            raise ValueError("event independence cannot be promoted by this protocol")
        event_by_id[eid] = event
        event_positions.add(position_key)
        planned.update((eid, rx) for rx in rxs)
    seen_attempts, local_owners, unit_captures = set(), {}, {}
    intervals = defaultdict(list)
    grouped = defaultdict(list)
    for attempt in attempts:
        aid, eid, rx = attempt["attempt_id"], attempt["source_event_id"], attempt["rx_id"]
        if not isinstance(aid, str) or not aid or aid in seen_attempts:
            raise ValueError("duplicate/invalid attempt_id")
        seen_attempts.add(aid)
        if (eid, rx) not in planned:
            raise ValueError("attempt ownership is outside planned event/receiver")
        event = event_by_id[eid]
        cap_id = attempt["capture_id"]
        if cap_id not in captures:
            raise ValueError("attempt references unknown capture")
        capture = captures[cap_id]
        if (attempt["tx_id"] != event["tx_id"] or capture["tx_id"] != event["tx_id"]
                or capture["rx_id"] != rx
                or capture["acquisition_session_id"] != event["acquisition_session_id"]
                or attempt["source_position_1based"] != event["source_position_1based"]):
            raise ValueError("attempt/capture/event ownership conflict")
        _integer(attempt["source_position_1based"], "attempt source position", 1, 100)
        _integer(attempt["round"], "round", 1)
        local = _integer(attempt["receiver_local_image_index"], "receiver local image", 1)
        owner_key = (cap_id, local)
        if owner_key in local_owners and local_owners[owner_key] != eid:
            raise ValueError("receiver-local image belongs to multiple source events")
        local_owners[owner_key] = eid
        unit_key = (eid, rx)
        if unit_key in unit_captures and unit_captures[unit_key] != cap_id:
            raise ValueError("one receiving event references multiple captures")
        unit_captures[unit_key] = cap_id
        expected_local = event.get("receiver_local_indices", {}).get(rx)
        if expected_local is not None and expected_local != local:
            raise ValueError("receiver-local index disagrees with source association")
        if attempt.get("independence_status", INDEPENDENCE_STATUS) != INDEPENDENCE_STATUS:
            raise ValueError("attempt independence cannot be promoted")
        frames = attempt["frame_ids_receive_order"]
        if not isinstance(frames, list):
            raise ValueError("frame_ids_receive_order must be a list")
        for fid in frames:
            _integer(fid, "frame_id", 0, 54)
        start, stop = attempt.get("rf_block_start"), attempt.get("rf_block_stop_exclusive")
        if attempt["alignment_status"] != capture["alignment"]:
            raise ValueError("attempt/capture alignment status conflict")
        if capture["alignment"] == MISMATCH_ALIGNMENT:
            if start is not None or stop is not None:
                raise ValueError("count-mismatch capture must not contain guessed positions")
        else:
            _integer(start, "rf_block_start")
            _integer(stop, "rf_block_stop_exclusive")
            if stop < start or stop > capture["n_blocks"] or stop - start != len(frames):
                raise ValueError("attempt frame/span mismatch or block range out of bounds")
            if start != stop:
                intervals[cap_id].append((start, stop, aid))
        grouped[unit_key].append(attempt)
    for cap_id, ranges in intervals.items():
        previous_stop = -1
        for start, stop, aid in sorted(ranges):
            if start < previous_stop:
                raise ValueError("overlapping/duplicate RF intervals in capture " + cap_id + ": " + aid)
            previous_stop = stop
    for unit_attempts in grouped.values():
        unit_attempts.sort(key=lambda a: (a["round"], a["attempt_id"]))
    return grouped


def _cell_id(tx_id: str, rx_id: str, day: str) -> str:
    return "cell:" + _stable_digest(tx_id, rx_id, day)


def _unit_id(source_event_id: str, rx_id: str) -> str:
    return "unit:" + _stable_digest(source_event_id, rx_id)


def _read_blocks(capture_path: Path, start: int, stop_exclusive: int,
                 block_bytes: int, dtype: str, io_stats=None) -> np.ndarray:
    """Stream-read [start, stop_exclusive) blocks as the configured dtype."""
    if block_bytes != 1024 or dtype != "<c8":
        raise ValueError("RF format must be explicit 1024-byte/<c8 (128 complex64)")
    _integer(start, "rf_block_start")
    _integer(stop_exclusive, "rf_block_stop_exclusive")
    size = capture_path.stat().st_size
    if size % block_bytes:
        raise ValueError("RF capture has partial trailing block: " + str(capture_path))
    total = size // block_bytes
    if start < 0 or stop_exclusive > total or start > stop_exclusive:
        raise ValueError("block range out of bounds: " +
                         f"start={start} stop={stop_exclusive} total={total}")
    n = stop_exclusive - start
    with capture_path.open("rb") as stream:
        stream.seek(start * block_bytes)
        raw = stream.read(n * block_bytes)
    if io_stats is not None:
        io_stats["bytes"] += len(raw)
        io_stats["blocks"] += len(raw) // block_bytes
    if len(raw) != n * block_bytes:
        raise ValueError("short RF read")
    arr = np.frombuffer(raw, dtype=dtype).reshape(n, 128)
    if not np.isfinite(arr).all():
        raise ValueError("non-finite RF values in range")
    return arr


def _build_unit_feature(attempts: list[dict], capture_meta: dict) -> np.ndarray | None:
    """Aggregate all attempts belonging to a single (event, rx) into one vector."""
    block_bytes = capture_meta["block_bytes"]
    dtype = capture_meta["dtype"]
    capture_path = Path(capture_meta["rf_path"])

    chunks, frame_ids = [], []
    for attempt in attempts:
        n_frames = len(attempt["frame_ids_receive_order"])
        span = attempt["rf_block_stop_exclusive"] - attempt["rf_block_start"]
        if span != n_frames:
            raise ValueError("attempt frame/span mismatch")
        if n_frames:
            chunks.append(_read_blocks(capture_path, attempt["rf_block_start"],
                                       attempt["rf_block_stop_exclusive"], block_bytes, dtype,
                                       capture_meta.get("io_stats")))
            frame_ids.extend(attempt["frame_ids_receive_order"])
    if not chunks:
        return None
    blocks = np.concatenate(chunks, axis=0)
    coefficients, representation = decompose(blocks, WPT_CONFIG)
    if coefficients.shape != (len(frame_ids), 128) or representation["coefficient_count"] != 128:
        raise RepresentationError("fixed WPT must produce exactly 128 coefficients per block")
    features = encode_coefficients(coefficients, representation)
    if features.shape != (len(frame_ids), 256):
        raise RepresentationError("frozen descriptor must have shape [n_blocks,256]")
    frame_ids = np.asarray(frame_ids)
    # The transform is batched once per event; averaging order is unchanged.
    feature = np.stack([features[frame_ids == fid].mean(axis=0)
                        for fid in sorted(set(frame_ids))]).mean(axis=0)
    if feature.shape != (256,) or not np.isfinite(feature).all():
        raise ValueError("non-finite or invalid event feature")
    return feature


def _empty_representation(coefficient_count: int) -> dict:
    """A minimal representation dict for encode_coefficients (normalization=none)."""
    return dict(
        wpt=dict(WPT_CONFIG),
        band_slices=[[[i, i + 1]] for i in range(coefficient_count)],
        band_labels=[f"unit-{i}" for i in range(coefficient_count)],
        band_shapes=[[1] for _ in range(coefficient_count)],
        input_shape=[128],
        coefficient_count=coefficient_count,
        complex_definition="complex-linear WPT; no independent amplitude/phase decomposition",
        padding="wavelet boundary extension only",
        cropping="reconstruction cropped to original last axis",
        signal_domain=WPT_CONFIG["signal_domain"],
        descriptor="fixed_wpt_coefficients_real_imag",
        descriptor_status="explicit_diagnostic_not_trained_identity_model",
        normalization=dict(method="none"),
        historical_mean_real=None,
        historical_mean_imag=None,
    )


def build_event_units(config: dict, output_dir: str | Path) -> Path:
    """Build the per-event frozen unit bundle."""
    project_root = Path(config.get("project_root", PROJECT_ROOT)).resolve()
    raw_root = _project_path(config.get("raw_root", RAW_ROOT), project_root)
    origin = config.get("origin", "real")
    if origin not in ("real", "synthetic_fixture"):
        raise ValueError("origin must be real or synthetic_fixture")
    if origin == "synthetic_fixture" and ("raw_root" not in config
            or within(raw_root, RAW_ROOT.resolve()) or within(RAW_ROOT.resolve(), raw_root)):
        raise ValueError("synthetic_fixture requires its own raw_root, separate from real RAW")
    ledger_path = _project_path(config["ledger_result_index"], project_root)
    block_bytes = config["rf_format"]["block_bytes"]
    dtype = config["rf_format"]["dtype"]
    if type(block_bytes) is not int or block_bytes != 1024 or dtype != "<c8":
        raise ValueError("RF format must be explicit 1024-byte/<c8 (128 complex64)")
    output_dir = resolve_output_dir(project_root, raw_root, output_dir)

    ledger = _load_ledger(ledger_path)
    if ledger["source"]["origin"] != origin:
        raise ValueError("ledger origin does not match unit origin")
    if config.get("ledger_sha256") and ledger["ledger_hash"] != config["ledger_sha256"]:
        raise ValueError("ledger result-index hash mismatch")
    source_evidence = dict(ledger=ledger["source"], additional_sources={})
    source_events = ledger["source-events.jsonl"]
    attempt_links = ledger["attempt-links.jsonl"]
    capture_alignment = ledger["capture-alignment.json"]
    facts = ledger["facts.json"]
    sessions = ledger["sessions.jsonl"]

    if facts["acquisition_day_kind"] != "relative_day_id":
        raise ValueError("only relative_day_id acquisition_day_kind supported")

    # Map capture_id -> metadata
    captures_by_id: dict[str, dict] = {}
    # rf_path is recorded in the original A captures.jsonl. The ledger does not
    # embed it; we look it up from the A result-index when rf_paths is missing.
    rf_paths: dict[str, str] = {}
    rf_config = config.get("rf_paths") or {}
    a_records = {}
    if config.get("a_result_index"):
        a_path, a_index = resolve_index(_project_path(config["a_result_index"], project_root))
        capture_table = artifact_path(a_path, a_index, "captures.jsonl")
        source_evidence["a_captures"] = dict(result_index=str(a_path),
            result_index_sha256=file_hash(a_path), captures_path=str(capture_table),
            captures_sha256=file_hash(capture_table))
        with capture_table.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec["capture_id"] in a_records:
                    raise ValueError("duplicate A capture_id")
                a_records[rec["capture_id"]] = rec
                rf_paths[rec["capture_id"]] = rec["rf_path"]
    rf_paths.update(rf_config)
    if not rf_paths:
        raise ValueError("config must supply either rf_paths or a_result_index")
    # Optional source-quality/association tables are verified as whole indexed
    # artifacts; the ledger's source-events/attempt-links are always mandatory.
    for name, path in sorted((config.get("source_result_indices") or {}).items()):
        source_index_path, source_index = resolve_index(_project_path(path, project_root))
        items = {}
        for artifact in source_index["artifacts"]:
            verified = artifact_path(source_index_path, source_index, artifact)
            items[artifact] = dict(path=str(verified), sha256=file_hash(verified))
        source_evidence["additional_sources"][name] = dict(
            result_index=str(source_index_path), result_index_sha256=file_hash(source_index_path),
            artifacts=items)
    source_evidence["rf_path_overrides_hash"] = digest(rf_config)
    owned_paths, capture_keys = {}, {}
    for entry in capture_alignment:
        cid = entry["capture_id"]
        if cid in captures_by_id:
            raise ValueError("duplicate capture_id in alignment ledger")
        if cid not in rf_paths:
            raise ValueError("rf_path missing for capture " + cid)
        path = _project_path(rf_paths[cid], project_root)
        if not within(path, raw_root) or (origin == "synthetic_fixture" and within(path, RAW_ROOT.resolve())):
            raise ValueError("RF path must stay inside the declared raw_root")
        if path in owned_paths:
            raise ValueError("one RF file is owned by multiple capture IDs")
        owned_paths[path] = cid
        size = path.stat().st_size
        if size % block_bytes or size // block_bytes != entry["rf_blocks"]:
            raise ValueError("capture size disagrees with RF block ledger: " + cid)
        if entry["alignment_status"] not in (ASSUMED_ALIGNMENT, MISMATCH_ALIGNMENT):
            raise ValueError("unsupported or promoted capture alignment status")
        if cid in a_records and (a_records[cid]["tx_id"] != entry["tx_id"]
                or a_records[cid]["rx_id"] != entry["rx_id"]):
            raise ValueError("A capture ownership disagrees with alignment ledger")
        session_id = entry.get("acquisition_session_id")
        if session_id is None:
            candidate_sessions = {event["acquisition_session_id"] for event in source_events
                                  if event["tx_id"] == entry["tx_id"]}
            if len(candidate_sessions) != 1:
                raise ValueError("capture session missing/ambiguous")
            session_id = next(iter(candidate_sessions))
        capture_key = (entry["tx_id"], entry["rx_id"], session_id)
        if capture_key in capture_keys:
            raise ValueError("multiple captures assigned to one Tx/Rx session")
        capture_keys[capture_key] = cid
        captures_by_id[cid] = dict(rf_path=str(path), dtype=dtype, block_bytes=block_bytes,
            n_blocks=size // block_bytes, alignment=entry["alignment_status"],
            tx_id=entry["tx_id"], rx_id=entry["rx_id"],
            acquisition_session_id=session_id)

    attempts_by_unit = _validate_plan(source_events, attempt_links, captures_by_id)
    metadata_before = _metadata_snapshot(raw_root)
    rf_hashes_before, io_by_capture = {}, defaultdict(lambda: dict(bytes=0, blocks=0))

    # Initialize cells from expected (tx, rx, day) grid: 5 Tx × 5 expected Rx
    expected_cells: set[tuple[str, str, str]] = set()
    for event in source_events:
        for rx in event["expected_receivers"]:
            expected_cells.add((event["tx_id"], rx, event["acquisition_day"]))
    cells: dict[str, dict] = {}
    for tx_id, rx_id, day in sorted(expected_cells):
        cid = _cell_id(tx_id, rx_id, day)
        cells[cid] = dict(
            cell_id=cid,
            tx_id=tx_id,
            rx_id=rx_id,
            acquisition_day=day,
            expected_source_positions=sum(1 for event in source_events
                if event["tx_id"] == tx_id and event["acquisition_day"] == day
                and rx_id in event["expected_receivers"]),
            planned_units=sum(1 for event in source_events
                if event["tx_id"] == tx_id and event["acquisition_day"] == day
                and rx_id in event["expected_receivers"]),
            observed_units=0,
            excluded_units=0,
            status="blocked",
            reason=None,
            independence_status=INDEPENDENCE_STATUS,
        )

    # Process every planned (event, rx) unit.
    units: list[dict] = []
    excluded: list[dict] = []
    feature_rows: list[np.ndarray] = []
    for event in source_events:
        tx_id = event["tx_id"]
        day = event["acquisition_day"]
        position = event["source_position_1based"]
        role = _role_for_position(position)
        for rx_id in event["expected_receivers"]:
            cid = _cell_id(tx_id, rx_id, day)
            cell = cells[cid]
            key = (event["source_event_id"], rx_id)
            attempts = attempts_by_unit.get(key, [])
            planned = attempts and any(a.get("rf_block_start") is not None for a in attempts)
            # Determine capture alignment.
            cap_id = attempts[0]["capture_id"] if attempts else capture_keys.get(
                (tx_id, rx_id, event["acquisition_session_id"]))
            cap_align = next((c for c in capture_alignment if c["capture_id"] == cap_id), None)
            if cap_align is None:
                excluded.append(_mk_excluded(event, rx_id, role, "capture_metadata_missing"))
                cell["excluded_units"] += 1
                continue
            if cap_align["alignment_status"] == "count_mismatch_no_positions":
                # J2/RxJ3 case: exclude the entire cell.
                excluded.append(_mk_excluded(event, rx_id, role, "capture_count_mismatch_no_positions"))
                cell["excluded_units"] += 1
                cell["reason"] = "capture_count_mismatch_no_positions"
                continue
            if not planned:
                # No usable RF attempts (all rounds count_mismatch etc).
                excluded.append(_mk_excluded(event, rx_id, role, "no_usable_rf_attempts"))
                cell["excluded_units"] += 1
                continue
            usable = [a for a in attempts if a.get("rf_block_start") is not None
                      and a["rf_block_stop_exclusive"] > a["rf_block_start"]]
            if not usable:
                excluded.append(_mk_excluded(event, rx_id, role, "no_observed_rf_frames"))
                cell["excluded_units"] += 1
                continue
            if cap_id not in rf_hashes_before:
                rf_file = Path(captures_by_id[cap_id]["rf_path"])
                rf_hashes_before[cap_id] = dict(path=str(rf_file), bytes=rf_file.stat().st_size,
                                               sha256=file_hash(rf_file))
            try:
                captures_by_id[cap_id]["io_stats"] = io_by_capture[cap_id]
                feature = _build_unit_feature(usable, captures_by_id[cap_id])
            except RepresentationError:
                raise
            except ValueError as exc:
                excluded.append(_mk_excluded(event, rx_id, role, "rf_read_failed:" + str(exc)))
                cell["excluded_units"] += 1
                continue
            if feature is None or not np.isfinite(feature).all():
                excluded.append(_mk_excluded(event, rx_id, role, "non_finite_feature"))
                cell["excluded_units"] += 1
                continue
            uid = _unit_id(event["source_event_id"], rx_id)
            unit = dict(
                unit_id=uid,
                cell_id=cid,
                feature_row=len(units),
                tx_id=tx_id,
                rx_id=rx_id,
                acquisition_day=day,
                acquisition_day_kind=facts["acquisition_day_kind"],
                acquisition_session_id=event["acquisition_session_id"],
                source_event_id=event["source_event_id"],
                source_position_1based=position,
                bank_index=event.get("bank_index"),
                image_uid=event.get("image_uid"),
                receiver_local_image_indices=sorted({a["receiver_local_image_index"] for a in attempts}),
                event_evidence=event.get("event_evidence"),
                role=role,
                n_observed_unique_frames=len(set(fid for a in usable for fid in a["frame_ids_receive_order"])),
                n_received_blocks=sum(len(a["frame_ids_receive_order"]) for a in usable),
                frame_coverage=len(set(fid for a in usable for fid in a["frame_ids_receive_order"])) / 55.0,
                alignment_status=usable[0]["alignment_status"],
                independence_status=INDEPENDENCE_STATUS,
                source_content_id=event.get("source_content_id") or event.get("image_uid"),
                # provisional hash; replaced after representation is finalised
                representation_hash=None,
                aggregation_provenance_ref=uid + "/provenance",
            )
            units.append(unit)
            feature_rows.append(feature.astype(np.float64, copy=False))
            cell["observed_units"] += 1

    # Sort units by (tx_id, rx_id, source_position_1based) for determinism.
    order = sorted(range(len(units)), key=lambda i: (units[i]["tx_id"], units[i]["rx_id"],
        units[i]["source_position_1based"], units[i]["acquisition_day"], units[i]["unit_id"]))
    units = [units[i] for i in order]
    feature_rows = [feature_rows[i] for i in order]
    for feature_row, unit in enumerate(units):
        unit["feature_row"] = feature_row
    excluded.sort(key=lambda u: (u["tx_id"], u["rx_id"], u["source_position_1based"]))

    # Update cell statuses after counting.
    for cell in cells.values():
        if cell["observed_units"] > 0 and cell["reason"] is None:
            cell["status"] = "run"
        elif cell["reason"] is None:
            cell["reason"] = "no_units_produced"

    # Finalise representation hash.
    rep_meta = dict(
        session_schema=SESSION_SCHEMA,
        protocol_id=PROTOCOL_ID,
        evidence_level=EVIDENCE_LEVEL,
        wpt=WPT_CONFIG,
        descriptor="fixed_wpt_coefficients_real_imag",
        descriptor_status="explicit_diagnostic_not_trained_identity_model",
        signal_domain=WPT_CONFIG["signal_domain"],
        little_endian=dtype.startswith("<"),
        byte_order_status="assumed_little_endian",
        rf_format=dict(dtype=dtype, block_bytes=block_bytes, samples_per_block=128),
        complex_definition="complex-linear WPT; no independent amplitude/phase decomposition",
        aggregation=dict(
            per_frame="mean across rounds/transmissions sharing the same frame_id",
            per_event="equal-weight mean across unique observed frame_ids",
            missing_frames="use only observed frames; do not impute; report frame_coverage",
            normalization="none"),
        role_assignment=dict(
            session_calibration_anchor="source_position_1based in [1,10]",
            session_calibration_query="source_position_1based in [11,20]",
            session_support="source_position_1based in [21,60]",
            session_query="source_position_1based in [61,100]"),
        rf_block_to_frame_order="assumed_user_branch_and_receive_order when counts match; null otherwise",
        branch_processing="user_declared_analysis_assumption: long preamble and payload are separate processing branches that do not affect each other",
        independence_status=INDEPENDENCE_STATUS,
        feature_dim=256,
        coefficient_count=128,
    )
    representation_hash = digest({k: v for k, v in rep_meta.items() if k != "representation_hash"})
    rep_meta["representation_hash"] = representation_hash
    for u in units:
        u["representation_hash"] = representation_hash

    # Aggregate provenance: per-unit list of attempts and the RF byte range used.
    provenance: list[dict] = []
    for unit, attempts in zip(units, [attempts_by_unit[(u["source_event_id"], u["rx_id"])]
                                       for u in units]):
        usable = [a for a in attempts if a.get("rf_block_start") is not None]
        bytes_read = sum((a["rf_block_stop_exclusive"] - a["rf_block_start"]) * block_bytes
                         for a in usable)
        blocks_read = sum(a["rf_block_stop_exclusive"] - a["rf_block_start"]
                          for a in usable)
        frame_counts = defaultdict(int)
        for attempt in usable:
            for fid in attempt["frame_ids_receive_order"]:
                frame_counts[str(fid)] += 1
        provenance.append(dict(
            unit_id=unit["unit_id"],
            cell_id=unit["cell_id"],
            capture_id=usable[0]["capture_id"],
            rf_path=captures_by_id[usable[0]["capture_id"]]["rf_path"],
            attempt_ids=[a["attempt_id"] for a in usable],
            rounds=[a["round"] for a in usable],
            receiver_local_image_indices=unit["receiver_local_image_indices"],
            source_position_1based=unit["source_position_1based"],
            source_event_id=unit["source_event_id"],
            frame_repeat_counts=dict(sorted(frame_counts.items(), key=lambda x: int(x[0]))),
            attempt_ranges=[dict(attempt_id=a["attempt_id"], round=a["round"],
                receiver_local_image_index=a["receiver_local_image_index"],
                rf_block_start=a["rf_block_start"], rf_block_stop_exclusive=a["rf_block_stop_exclusive"],
                frame_ids_receive_order=a["frame_ids_receive_order"]) for a in usable],
            rf_block_min_start=min(a["rf_block_start"] for a in usable),
            rf_block_max_stop_exclusive=max(a["rf_block_stop_exclusive"] for a in usable),
            n_blocks_read=blocks_read,
            n_bytes_read=bytes_read,
            frame_ids_union=sorted({fid for a in usable for fid in a["frame_ids_receive_order"]}),
            alignment_status=usable[0]["alignment_status"],
            source_content_id=unit["source_content_id"],
            ledger_sha256=ledger["ledger_hash"],
        ))
    provenance.sort(key=lambda p: p["unit_id"])

    # Build NPZ.
    feature_array = (np.stack(feature_rows, axis=0) if feature_rows
                     else np.zeros((0, 256), dtype=np.float64))
    if feature_array.shape != (len(units), 256) or not np.isfinite(feature_array).all():
        raise RepresentationError("unit features must be a finite [n_units,256] array")

    # Cells dict serialisable.
    cells_payload = dict(cells=[cell for cid, cell in sorted(cells.items())],
                         summary=dict(total_cells=len(cells),
                                       run_cells=sum(1 for c in cells.values() if c["status"] == "run"),
                                       blocked_cells=sum(1 for c in cells.values() if c["status"] == "blocked"),
                                       excluded_cells=sum(1 for c in cells.values()
                                                           if c["status"] == "blocked" and c["observed_units"] == 0)))

    # Per-tx / per-rx planned vs observed counts.
    planned_total = sum(len(event["expected_receivers"]) for event in source_events)
    observed_total = len(units)
    excluded_total = len(excluded)
    summary = dict(
        protocol_id=PROTOCOL_ID,
        evidence_level=EVIDENCE_LEVEL,
        independence_status=INDEPENDENCE_STATUS,
        planned_units=planned_total,
        observed_units=observed_total,
        excluded_units=excluded_total,
        cells_total=len(cells),
        cells_run=cells_payload["summary"]["run_cells"],
        cells_blocked=cells_payload["summary"]["blocked_cells"],
        cells_excluded=cells_payload["summary"]["excluded_cells"],
        feature_dim=256,
        bytes_read=int(sum(item["bytes"] for item in io_by_capture.values())),
        blocks_read=int(sum(item["blocks"] for item in io_by_capture.values())),
    )
    rf_checks = {}
    for cap_id, before in sorted(rf_hashes_before.items()):
        after_hash = file_hash(before["path"])
        after_size = Path(before["path"]).stat().st_size
        rf_checks[cap_id] = dict(path=before["path"], sha256_before=before["sha256"],
            sha256_after=after_hash, bytes_before=before["bytes"], bytes_after=after_size,
            unchanged=before["sha256"] == after_hash and before["bytes"] == after_size)
    metadata_after = _metadata_snapshot(raw_root)
    if metadata_before != metadata_after or not all(item["unchanged"] for item in rf_checks.values()):
        raise ValueError("input data changed during unit computation; no result published")
    source_evidence["rf_files"] = {cid: dict(path=item["path"], sha256=item["sha256_before"])
                                   for cid, item in rf_checks.items()}
    source_hash = digest(source_evidence)
    data_protection = dict(
        raw_root=str(raw_root),
        ledger_path=str(ledger_path),
        a_result_index=str(config.get("a_result_index") or ""),
        rf_format=dict(dtype=dtype, block_bytes=block_bytes),
        rf_path_overrides=config.get("rf_paths") or {},
        scope="synthetic_fixture_raw_root" if origin == "synthetic_fixture" else "configured_original_raw_root",
        raw_metadata_before=metadata_before, raw_metadata_after=metadata_after,
        raw_path_mtimes_unchanged=metadata_before == metadata_after,
        rf_file_checks=rf_checks, rf_content_hashes_unchanged=True,
        content_hash_bytes_read=sum(item["bytes_before"] + item["bytes_after"] for item in rf_checks.values()),
        source_manifest_hash=source_hash,
        note="Full configured raw-root file metadata checked before/after; full SHA256 checked for every RF file read. Payload contents were not read; this is not full raw-content hashing.",
    )

    writer = ArtifactWriter(output_dir, "O2S_UNITS", raw_root,
                            prefix=config.get("prefix", "20260920-001210"),
                            origin=origin,
                            config=dict(config, schema=SESSION_SCHEMA),
                            source_hash=source_hash)
    writer.jsonl("units.jsonl", [_serialize_unit(u) for u in units])
    npz_path = writer.path("unit_features.npz")
    with npz_path.open("xb") as fh:
        np.savez_compressed(fh, features=feature_array)
    writer.register("unit_features.npz", npz_path, "npz_no_pickle")
    writer.jsonl("excluded_units.jsonl", [_serialize_unit(e) for e in excluded])
    writer.json("representation.json", rep_meta)
    writer.json("cells.json", cells_payload)
    writer.jsonl("aggregation_provenance.jsonl", provenance)
    writer.json("summary.json", summary)
    writer.json("data-protection.json", data_protection)
    writer.json("source.json", source_evidence)
    writer.json("sessions.json", [s for s in sessions])
    return writer.finish(dict(
        session_schema=SESSION_SCHEMA,
        evidence_level=EVIDENCE_LEVEL,
        units=dict(status="run" if units else "blocked",
                   reason=None if units else "no_units_produced"),
        cells=dict(status="run" if any(c["status"] == "run" for c in cells.values()) else "blocked"),
        raw_io=dict(status="run",
                     bytes_read=summary["bytes_read"],
                     blocks_read=summary["blocks_read"],
                     captures_touched=len(rf_checks),
                     content_hash_bytes_read=data_protection["content_hash_bytes_read"],
                     captures_dict=dict(io_by_capture)),
    ))


def _mk_excluded(event: dict, rx_id: str, role: str, reason: str) -> dict:
    return dict(
        unit_id=_unit_id(event["source_event_id"], rx_id),
        cell_id=_cell_id(event["tx_id"], rx_id, event["acquisition_day"]),
        feature_row=None,
        tx_id=event["tx_id"],
        rx_id=rx_id,
        acquisition_day=event["acquisition_day"],
        acquisition_day_kind="relative_day_id",
        acquisition_session_id=event["acquisition_session_id"],
        source_event_id=event["source_event_id"],
        source_position_1based=event["source_position_1based"],
        bank_index=event.get("bank_index"),
        image_uid=event.get("image_uid"),
        receiver_local_image_indices=([event["receiver_local_indices"][rx_id]]
            if event.get("receiver_local_indices", {}).get(rx_id) is not None else []),
        event_evidence=event.get("event_evidence"),
        role=role,
        n_observed_unique_frames=0,
        n_received_blocks=0,
        frame_coverage=0.0,
        alignment_status="excluded",
        independence_status=INDEPENDENCE_STATUS,
        source_content_id=event.get("source_content_id") or event.get("image_uid"),
        representation_hash=None,
        reason=reason,
    )


def _serialize_unit(unit: dict) -> dict:
    """JSON-safe copy (np arrays converted to ints)."""
    out = dict(unit)
    if out.get("feature_row") is not None:
        out["feature_row"] = int(out["feature_row"])
    return out
