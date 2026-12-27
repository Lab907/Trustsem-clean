"""Section IV data contracts. Implementation batch: 20260919-155242.

Module names remain importable; generated artifacts use a batch time prefix.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional

SCHEMA_VERSION = "section4.parallel.v1"
BATCH_ID = "20260919-155242"


@dataclass
class AttemptRecord:
    attempt_id: str
    tx_id: str
    rx_id: str
    image_index: int
    local_attempt: int
    planned_attempts: int
    payload_path: Optional[str]
    payload_bytes: Optional[int]
    rounds_path: str
    frame_ids_receive_order: list[int]
    valid_frames: int
    planned_frames: int = 55
    payload_status: str = "unverified"
    issues: list[dict] = field(default_factory=list)
    source_line: Optional[int] = None
    source_content_id: Optional[str] = None
    global_transmission_id: Optional[str] = None
    content_evidence: Optional[str] = None
    transmission_evidence: Optional[str] = None
    crc_status: str = "unavailable"
    label_source: str = "capture_directory"
    origin: str = "real"
    image_index_scope: str = "receiver_session_local"
    duplicate_status: str = "none"
    capture_crc_status: str = "not_independently_attested"

    @property
    def missing_frames(self):
        return sorted(set(range(55)) - set(self.frame_ids_receive_order))


@dataclass
class CaptureRecord:
    capture_id: str
    tx_id: str
    rx_id: str
    rf_path: str
    rf_bytes: int
    logged_valid_frames: int
    rf_role: str = "preamble"
    rf_role_source: str = "user_confirmed"
    log_order_valid: bool = True
    issues: list[dict] = field(default_factory=list)
    origin: str = "real"


@dataclass
class CampaignIndex:
    raw_root: str
    attempts: list[AttemptRecord]
    captures: list[CaptureRecord]
    issues: list[dict]
    plan: dict
    summary: dict
    metadata_snapshot: dict
    schema_version: str = SCHEMA_VERSION
    origin: str = "real"

    def as_dict(self):
        return asdict(self)


@dataclass
class PayloadLayout:
    values: Any
    valid_mask: Any
    frame_ids_receive_order: list[int]
    fill_policy: str
    status: str

    def complex64_view(self, serialization: str):
        """Explicit view, never an inferred RF/PHY representation."""
        import numpy as np
        if serialization != "little-endian-complex64-c-order":
            raise ValueError("explicit little-endian-complex64-c-order required")
        return self.values.view("<c8"), self.valid_mask.reshape(-1, 8).all(axis=1)


@dataclass
class RFFormatSpec:
    dtype: str = "<c8"
    block_bytes: int = 1024
    shape: tuple = (128,)
    status: str = "unverified"
    evidence: Optional[str] = None
    domain: str = "unknown"
    layout: str = "interleaved_complex"
    allow_unverified: bool = False
    batch_size: int = 256
    component_evidence: dict = field(default_factory=dict)


@dataclass
class RFBlockBatch:
    values: Any
    records: list[dict]


@dataclass
class FeatureBundle:
    records: list[dict]
    features: Any
    coefficients: Any
    representation: dict
    split_plan: dict
    result_index_path: Optional[str] = None
