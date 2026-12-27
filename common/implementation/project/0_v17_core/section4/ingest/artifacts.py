"""Versioned, timestamp-prefixed immutable outputs. Batch 20260919-155242."""
from __future__ import annotations

from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path
import re

from section4.contracts import SCHEMA_VERSION
from section4.paths import PROJECT_ROOT, RAW_ROOT, resolve_output_dir, within


def plain(value):
    if is_dataclass(value):
        return plain(asdict(value))
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


def digest(value):
    return hashlib.sha256(json.dumps(plain(value), ensure_ascii=False,
                                    sort_keys=True, allow_nan=False,
                                    separators=(",", ":")).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    def reject(value):
        raise ValueError("non-finite JSON: " + value)
    with Path(path).open("r", encoding="utf-8-sig") as stream:
        return json.load(stream, parse_constant=reject)


class ArtifactWriter:
    def __init__(self, output_dir, task, raw_root=RAW_ROOT, run_id=None,
                 prefix=None, origin="real", config=None, source_hash=None):
        self.directory = resolve_output_dir(PROJECT_ROOT, raw_root, output_dir)
        self.raw_root = raw_root
        now = datetime.now(timezone(timedelta(hours=8)))
        self.prefix = prefix or now.strftime("%Y%m%d-%H%M%S")
        if not re.fullmatch(r"\d{8}-\d{6}", self.prefix):
            raise ValueError("artifact prefix must be YYYYMMDD-HHMMSS")
        if self.directory.exists() and any(self.directory.iterdir()):
            raise FileExistsError("use a new empty output directory: " + str(self.directory))
        self.directory.mkdir(parents=True, exist_ok=True)
        self.artifacts = {}
        sources = sorted((PROJECT_ROOT / "0_v17_core/section4").rglob("*.py"))
        self.meta = dict(schema_version=SCHEMA_VERSION, producer_task=task,
                         run_id=run_id or self.directory.parent.name,
                         origin=origin, created_at=now.isoformat(),
                         config_hash=digest(config or {}), source_manifest_hash=source_hash,
                         code_revision_or_hash=digest({str(p.relative_to(PROJECT_ROOT)): file_hash(p)
                                                       for p in sources}))

    def path(self, name):
        if Path(name).name != name or name in ("", ".", ".."):
            raise ValueError("artifact names must be basenames")
        path = self.directory / (self.prefix + "-" + name)
        resolve_output_dir(PROJECT_ROOT, self.raw_root, path)
        if path.exists():
            raise FileExistsError(path)
        return path

    def register(self, name, path, kind):
        self.artifacts[name] = dict(path=path.name, sha256=file_hash(path),
                                    artifact_type=kind, schema_version=SCHEMA_VERSION)
        return path

    def json(self, name, value, kind="json"):
        path = self.path(name)
        with path.open("x", encoding="utf-8") as stream:
            json.dump(plain(value), stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        return self.register(name, path, kind)

    def jsonl(self, name, rows):
        path = self.path(name)
        with path.open("x", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(plain(row), ensure_ascii=False, allow_nan=False) + "\n")
        return self.register(name, path, "jsonl")

    def text(self, name, content):
        path = self.path(name)
        with path.open("x", encoding="utf-8") as stream:
            stream.write(content)
        return self.register(name, path, "text")

    def finish(self, subtasks):
        # The index cannot contain its own hash.
        value = dict(self.meta, artifact_type="result_index", status="run", artifacts=self.artifacts,
                     subtasks=subtasks)
        path = self.path("result-index.json")
        with path.open("x", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        return path


def resolve_index(path):
    path = Path(path).resolve()
    if path.is_dir():
        matches = list(path.glob("*-result-index.json"))
        if len(matches) != 1:
            raise ValueError("provide an explicit result-index path (directory is ambiguous)")
        path = matches[0]
    index = read_json(path)
    if index.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported schema")
    return path, index


def artifact_path(index_path, index, name):
    item = index["artifacts"][name]
    base = Path(index_path).parent.resolve()
    path = (base / item["path"]).resolve()
    if not within(path, base) or file_hash(path) != item["sha256"]:
        raise ValueError("artifact path/hash mismatch: " + name)
    return path
