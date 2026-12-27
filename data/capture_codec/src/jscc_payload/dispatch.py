from __future__ import annotations

import hashlib
from typing import Callable, Iterable, TypeVar

from .encoder import PreparedPayload


T = TypeVar("T")


def dispatch_same_payload(
    prepared: PreparedPayload,
    targets: Iterable[T],
    send_function: Callable[[T, memoryview, dict], None],
) -> None:
    """Pass the exact same immutable payload bytes to every downstream target."""
    expected = prepared.payload_sha256
    view = memoryview(prepared.payload_bytes)
    metadata = prepared.metadata()
    for target in targets:
        before = hashlib.sha256(view).hexdigest()
        if before != expected:
            raise RuntimeError("payload changed before dispatch")
        send_function(target, view, metadata)
        after = hashlib.sha256(view).hexdigest()
        if after != expected:
            raise RuntimeError("downstream sender modified the shared payload")
