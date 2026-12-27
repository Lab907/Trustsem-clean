"""Read-only ingestion of deheaded, receive-order payloads.

Batch 20260919-155242. This is not a decoder for the missing 76-byte PDU.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict
from pathlib import Path
import re

from section4.contracts import AttemptRecord, CampaignIndex, CaptureRecord, PayloadLayout
from section4.ingest.artifacts import (ArtifactWriter, artifact_path, digest,
                                      read_json, resolve_index)
from section4.paths import within

FILE_RE = re.compile(r"(\d+)_round_(\d+)_of_(\d+)\.bin$")
ROW_RE = re.compile(r"^\|\s*(\d+)\s*/\s*(\d+)\s*\|\s*(.*?)\s*\|\s*(\d+)\s*/\s*(\d+)\s*\|\s*$")
IMAGE_RE = re.compile(r"^##\s+Image\s+(\d+)\s*$", re.I)


def frame_length(frame_id):
    if type(frame_id) is not int or not 0 <= frame_id < 55:
        raise ValueError("frame ID must be in 0..54")
    return 736 if frame_id == 54 else 1200


def issue(code, **details):
    return dict(code=code, **details)


def metadata_snapshot(raw_root):
    root = Path(raw_root).resolve(strict=True)
    rows = []
    for p in sorted(root.rglob("*")):
        if p.is_file():
            if not within(p.resolve(), root):
                raise ValueError("input link escapes campaign: " + str(p))
            stat = p.stat()
            rows.append((p.relative_to(root).as_posix(), stat.st_size, stat.st_mtime_ns))
    return dict(files=len(rows), bytes=sum(r[1] for r in rows),
                sha256=digest(rows), definition="canonical JSON of sorted relative_path,size,mtime_ns; NOT full content hash")


def _labels(path):
    tx = next((p.name for p in path.parents if re.fullmatch(r"tx-J\d+", p.name)), None)
    rx = path.parent.name
    if tx is None or not re.fullmatch(r"rx-J\d+", rx):
        raise ValueError("expected tx-J*/payload/rx-J*/rounds.md")
    return tx[3:], rx[3:]


def _check_attempt(row):
    frames = row.frame_ids_receive_order
    if row.image_index < 1:
        row.issues.append(issue("missing_or_invalid_image_header"))
    if row.local_attempt < 1 or row.local_attempt > row.planned_attempts:
        row.issues.append(issue("invalid_attempt"))
    if row.planned_frames != 55:
        row.issues.append(issue("invalid_total_frames", value=row.planned_frames))
    if len(frames) != row.valid_frames:
        row.issues.append(issue("frame_count_mismatch"))
    if len(set(frames)) != len(frames):
        # The producer records identical duplicates, including their log IDs.
        # Compare bytes on demand; metadata scanning must not read all payloads.
        row.duplicate_status = "pending_byte_comparison"
    if any(f < 0 or f >= 55 for f in frames):
        row.issues.append(issue("out_of_range_frame"))
    if row.payload_path is None or not Path(row.payload_path).is_file():
        row.payload_status = "missing"
        row.issues.append(issue("missing_file"))
        return
    row.payload_bytes = Path(row.payload_path).stat().st_size
    if all(0 <= f < 55 for f in frames):
        expected = sum(frame_length(f) for f in frames)
        if row.payload_bytes != expected:
            row.issues.append(issue("payload_length_mismatch", expected=expected,
                                    actual=row.payload_bytes))
    row.payload_status = ("invalid" if row.issues else
                          "complete" if len(set(frames)) == 55 else
                          "empty" if not frames else "partial")


def parse_rounds(path):
    path = Path(path).resolve(strict=True)
    tx, rx = _labels(path)
    image = -1
    rows, seen = [], {}
    with path.open("r", encoding="utf-8-sig") as stream:
        for line_no, line in enumerate(stream, 1):
            text = line.strip()
            header = IMAGE_RE.fullmatch(text)
            if header:
                image = int(header[1])
                continue
            if text.startswith("##"):
                image = -1
            if not text.startswith("|") or "轮数" in text or re.fullmatch(r"[|\s:\-]+", text):
                continue
            match = ROW_RE.fullmatch(text)
            if not match:
                rows.append(AttemptRecord(f"{tx}/{rx}/malformed/{line_no}", tx, rx, image,
                    0, 0, None, None, str(path), [], 0, payload_status="invalid",
                    source_line=line_no, issues=[issue("malformed_log_row", text=text)]))
                continue
            attempt, total, frame_text, count, planned = match.groups()
            attempt, total = int(attempt), int(total)
            problems = []
            if frame_text.strip() in ("", "[]", "-", "—"):
                frames = []
            elif re.fullmatch(r"\d+(\s*,\s*\d+)*", frame_text.strip()):
                frames = [int(f) for f in frame_text.split(",")]
            else:
                frames = []
                problems.append(issue("malformed_frame_list", text=frame_text))
            key = (image, attempt)
            record_id = f"{tx}/{rx}/image-{image}/attempt-{attempt}"
            row = AttemptRecord(record_id, tx, rx, image, attempt, total,
                str(path.parent / f"{image}_round_{attempt}_of_{total}.bin"), None,
                str(path), frames, int(count), int(planned), issues=problems,
                source_line=line_no)
            if key in seen:
                row.attempt_id += f"/duplicate-line-{line_no}"
                row.issues.append(issue("duplicate_log_row"))
                previous = seen[key]
                previous.issues.append(issue("duplicate_log_row", other_line=line_no))
                previous.payload_status = "invalid"
            else:
                seen[key] = row
            _check_attempt(row)
            rows.append(row)
    return rows


def default_plan():
    return dict(tx_ids=[f"J{i}" for i in range(1, 6)],
                rx_ids=[f"J{i}" for i in range(1, 7)], exclude_self=True,
                image_indices=list(range(1, 101)), ordinary_attempts=1,
                attempts_by_rx={"J6": 10})


def scan_campaign(raw_root, plan=None):
    root = Path(raw_root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("raw_root must be a directory")
    plan = dict(default_plan() if plan is None else plan)
    snapshot = metadata_snapshot(root)
    issues, rows, captures = [], [], []
    logs = sorted(root.glob("tx-J*/payload/rx-J*/rounds.md"))
    for path in logs:
        parsed = parse_rounds(path)
        rows.extend(parsed)
        if not parsed:
            issues.append(issue("empty_rounds_log", path=str(path)))
    by_pair = {}
    for row in rows:
        by_pair.setdefault((row.tx_id, row.rx_id), []).append(row)
    referenced = {r.payload_path for r in rows if r.payload_path}
    payload_files = sorted(root.glob("tx-J*/payload/rx-J*/*.bin"))
    for path in payload_files:
        if str(path) in referenced:
            continue
        tx, rx = _labels(path)
        match = FILE_RE.fullmatch(path.name)
        img, attempt, total = map(int, match.groups()) if match else (-1, 0, 0)
        orphan = AttemptRecord(f"{tx}/{rx}/orphan/{path.name}", tx, rx, img, attempt,
            total, str(path), path.stat().st_size, str(path.parent / "rounds.md"), [], 0,
            payload_status="orphan", issues=[issue("orphan_payload")])
        rows.append(orphan)
        by_pair.setdefault((tx, rx), []).append(orphan)
    for tx in plan["tx_ids"]:
        for rx in plan["rx_ids"]:
            if plan.get("exclude_self", True) and tx == rx:
                issues.append(issue("design_excluded_pair", tx_id=tx, rx_id=rx))
                continue
            pair_rows = by_pair.get((tx, rx), [])
            if not pair_rows:
                issues.append(issue("missing_receiver_capture", tx_id=tx, rx_id=rx))
            for img in plan["image_indices"]:
                actual = [r for r in pair_rows if r.image_index == img]
                # An orphan filename cannot silently redefine the logged plan.
                totals = {r.planned_attempts for r in actual if r.planned_attempts > 0 and r.source_line is not None}
                expected = plan.get("attempts_by_rx", {}).get(rx, plan.get("ordinary_attempts", 1))
                if totals and (len(totals) > 1 or any(t > 2 for t in totals) and rx != "J6"):
                    issues.append(issue("planned_attempt_conflict", tx_id=tx, rx_id=rx, image_index=img,
                                        totals=sorted(totals)))
                # Ordinary receivers may actually have two rounds. Preserve that valid plan.
                if rx != "J6" and totals and max(totals) <= 2:
                    expected = max(expected, max(totals))
                if rx == "J6" and totals and totals != {expected}:
                    issues.append(issue("retry_plan_mismatch", tx_id=tx, rx_id=rx, image_index=img))
                for attempt in range(1, expected + 1):
                    if not any(r.local_attempt == attempt for r in actual):
                        rows.append(AttemptRecord(f"{tx}/{rx}/image-{img}/attempt-{attempt}",
                            tx, rx, img, attempt, expected, None, None,
                            str(root / f"tx-{tx}/payload/rx-{rx}/rounds.md"), [], 0,
                            payload_status="missing", issues=[issue("missing_planned_attempt")]))
    for row in rows:
        if row.tx_id not in plan["tx_ids"] or row.rx_id not in plan["rx_ids"] or row.image_index not in plan["image_indices"]:
            issues.append(issue("outside_plan", attempt_id=row.attempt_id))
    for path in sorted(root.glob("tx-J*/rf/rx-J*/lt.bin")):
        tx, rx = _labels(path)
        actual = by_pair.get((tx, rx), [])
        trustworthy = bool(actual) and all(r.payload_status in ("complete", "partial", "empty") for r in actual)
        captures.append(CaptureRecord(f"{tx}/{rx}/lt.bin", tx, rx, str(path), path.stat().st_size,
            sum(r.valid_frames for r in actual if r.source_line is not None),
            log_order_valid=trustworthy))
    for tx in plan["tx_ids"]:
        for rx in plan["rx_ids"]:
            if not (plan.get("exclude_self", True) and tx == rx) and not any(c.tx_id == tx and c.rx_id == rx for c in captures):
                issues.append(issue("missing_rf_capture", tx_id=tx, rx_id=rx))
    rows.sort(key=lambda r: (r.tx_id, r.rx_id, r.image_index, r.local_attempt, r.source_line or 0))
    counts = Counter(r.payload_status for r in rows)
    summary = dict(status_counts=dict(counts), indexed_attempts=len(rows),
                   payload_files=len(payload_files),
                   log_rows=sum(r.source_line is not None for r in rows), rounds_logs=len(logs),
                   received_frames=sum(r.valid_frames for r in rows if r.source_line is not None),
                   rf_files=len(captures), issue_counts=dict(Counter(i["code"] for i in issues)),
                   completion_definition="55 unique frame IDs and matching size; duplicate bytes checked on load; offline original CRC unavailable",
                   image_index_scope="receiver_session_local; never a cross-Rx transmission ID")
    origin = plan.get("origin", "real")
    if origin not in ("real", "synthetic_fixture"):
        raise ValueError("unsupported campaign origin")
    for row in rows:
        row.origin = origin
    for capture in captures:
        capture.origin = origin
    return CampaignIndex(str(root), rows, captures, issues, plan, summary, snapshot, origin=origin)


def load_payload_fragments(attempt):
    if isinstance(attempt, dict):
        attempt = AttemptRecord(**attempt)
    if attempt.payload_status not in ("complete", "partial", "empty") or attempt.issues:
        raise ValueError("cannot reconstruct ambiguous/invalid attempt: " + attempt.attempt_id)
    fragments, offset, seen = [], 0, {}
    with Path(attempt.payload_path).open("rb") as stream:
        for frame in attempt.frame_ids_receive_order:
            length = frame_length(frame)
            data = stream.read(length)
            if len(data) != length:
                raise ValueError("payload short read")
            duplicate = frame in seen
            if duplicate and seen[frame] != data:
                raise ValueError("conflicting duplicate frame: " + str(frame))
            seen[frame] = data
            fragments.append(dict(frame_id=frame, compact_offset=offset,
                                  layout_offset=frame * 1200, data=data,
                                  receive_order=len(fragments), identical_duplicate=duplicate))
            offset += length
        if stream.read(1):
            raise ValueError("payload has extra bytes")
    return fragments


def merge_payload_rounds(attempts, fill_policy="zero"):
    """Merge only one receiver-local image; preserve all round provenance.

    A shared payload hash or local image number across receivers is not an event ID.
    """
    import numpy as np
    rows = [AttemptRecord(**r) if isinstance(r, dict) else r for r in attempts]
    if not rows or fill_policy not in ("zero", "error"):
        raise ValueError("nonempty rounds and explicit fill policy required")
    keys = {(r.tx_id, r.rx_id, r.rounds_path, r.image_index) for r in rows}
    if len(keys) != 1 or len({r.local_attempt for r in rows}) != len(rows):
        raise ValueError("round merge requires one receiver-session-local image and unique rounds")
    values, mask, provenance, seen = np.zeros(65536, dtype=np.uint8), np.zeros(65536, dtype=bool), [], {}
    for row in sorted(rows, key=lambda r: r.local_attempt):
        if row.payload_status == "missing":
            provenance.append(dict(attempt_id=row.attempt_id, status="missing"))
            continue
        for fragment in load_payload_fragments(row):
            frame, data = fragment["frame_id"], fragment["data"]
            if frame in seen and seen[frame] != data:
                raise ValueError("conflicting frame across rounds: " + str(frame))
            seen[frame] = data
            start = fragment["layout_offset"]
            values[start:start+len(data)] = np.frombuffer(data, dtype=np.uint8)
            mask[start:start+len(data)] = True
            provenance.append(dict(attempt_id=row.attempt_id, frame_id=frame,
                                   receive_order=fragment["receive_order"], compact_offset=fragment["compact_offset"]))
    if fill_policy == "error" and not mask.all():
        raise ValueError("incomplete merged payload")
    values.flags.writeable = mask.flags.writeable = False
    layout = PayloadLayout(values, mask, [], fill_policy, "complete" if mask.all() else "partial" if mask.any() else "empty")
    return layout, provenance


def load_payload_layout(attempt, fill_policy="zero"):
    import numpy as np
    if fill_policy not in ("zero", "error"):
        raise ValueError("fill_policy must be zero or error")
    if isinstance(attempt, dict):
        attempt = AttemptRecord(**attempt)
    if fill_policy == "error" and attempt.payload_status != "complete":
        raise ValueError("incomplete payload")
    values = np.zeros(65536, dtype=np.uint8)
    mask = np.zeros(65536, dtype=bool)
    for fragment in load_payload_fragments(attempt):
        start, data = fragment["layout_offset"], fragment["data"]
        values[start:start + len(data)] = np.frombuffer(data, dtype=np.uint8)
        mask[start:start + len(data)] = True
    values.flags.writeable = False
    mask.flags.writeable = False
    return PayloadLayout(values, mask, list(attempt.frame_ids_receive_order), fill_policy, attempt.payload_status)


def load_campaign(path):
    if isinstance(path, CampaignIndex):
        return path
    p = Path(path)
    if p.is_dir() or p.name.endswith("result-index.json"):
        p, index = resolve_index(p)
        p = artifact_path(p, index, "campaign-index.json")
    data = read_json(p)
    if data.get("schema_version") != "section4.parallel.v1":
        raise ValueError("unsupported campaign schema")
    data.pop("artifact_type", None)
    return CampaignIndex(attempts=[AttemptRecord(**r) for r in data.pop("attempts")],
                         captures=[CaptureRecord(**r) for r in data.pop("captures")], **data)


class RxDataset:
    def __init__(self, index):
        self.index = load_campaign(index)
        self._by_id = {r.attempt_id: r for r in self.index.attempts}
        if len(self._by_id) != len(self.index.attempts):
            raise ValueError("duplicate attempt IDs in index")

    def iter_attempts(self, filters=None, **kwargs):
        filters = dict(filters or {}, **kwargs)
        complete = filters.pop("complete_only", False)
        for row in self.index.attempts:
            if complete and row.payload_status != "complete":
                continue
            if all(getattr(row, k) == v for k, v in filters.items()):
                yield row

    def frame_rows(self, attempt_id):
        row = self._by_id[attempt_id]
        if row.payload_status not in ("complete", "partial", "empty"):
            raise ValueError("frame offsets unavailable for invalid/missing attempt")
        offset = 0
        for order, frame in enumerate(row.frame_ids_receive_order):
            length = frame_length(frame)
            yield dict(attempt_id=row.attempt_id, frame_id=frame, receive_order=order,
                       source_file=row.payload_path, byte_offset=offset, byte_length=length,
                       layout_offset=frame * 1200, crc_status="unavailable")
            offset += length

    def load_payload(self, attempt_id, fill_policy="zero"):
        return load_payload_layout(self._by_id[attempt_id], fill_policy)


def export_campaign(index, output_dir, prefix=None):
    writer = ArtifactWriter(output_dir, "A", index.raw_root, prefix=prefix, origin=index.origin,
                            config=index.plan, source_hash=index.metadata_snapshot["sha256"])
    writer.json("campaign-index.json", index.as_dict(), "campaign_index")
    writer.jsonl("attempts.jsonl", index.attempts)
    writer.jsonl("captures.jsonl", index.captures)
    writer.json("data-qa.json", dict(writer.meta, summary=index.summary, issues=index.issues,
                                     metadata_snapshot=index.metadata_snapshot), "data_qa")
    writer.text("handoff.md", "# A 数据接口\n\n使用 section4.ingest.api.RxDataset 加载本目录的时间前缀result-index。\n"
                "payload去头且按到达顺序拼接；缺帧必须消费valid_mask。CRC unavailable。\n"
                "采集脚本已证明76B协议头在保存前去除，并在保存前检查分片CRC；文件未保留CRC字段，离线不冒充复验。\n"
                "重复分片保留到达顺序，读取时比较内容，冲突拒绝；图像编号仅在接收会话内有效。\n"
                "merge_payload_rounds只合并同一Tx/Rx/日志/本地图像的轮次，保留缺失掩码与逐帧来源。\n")
    return writer.finish({"ingestion": dict(status="run", evidence_level="real_descriptive" if index.origin == "real" else "synthetic_fixture",
                                            reason="metadata and rounds indexed; payload read on demand")})
