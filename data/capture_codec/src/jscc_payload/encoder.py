from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch

from .model import LatentEncoder


MODEL_CONFIG_PATH = Path(__file__).resolve().parents[2] / "model" / "model_config.json"
EXPECTED_CHECKPOINT_SHA256 = json.loads(MODEL_CONFIG_PATH.read_text(encoding="utf-8"))["checkpoint_sha256"]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class PreparedPayload:
    """One immutable encoder result, reusable for every physical transmitter."""

    image_uid: str
    raw_latent: np.ndarray
    scale: float
    normalized_latent: np.ndarray
    complex_payload: np.ndarray
    payload_bytes: bytes
    latent_sha256: str
    payload_sha256: str
    checkpoint_sha256: str

    def metadata(self) -> Dict[str, object]:
        return {
            "schema_version": "2.0-rgb",
            "color_mode": "RGB",
            "input_shape": [3, 32, 32],
            "image_uid": self.image_uid,
            "scale": self.scale,
            "latent_shape": list(self.normalized_latent.shape),
            "payload_dtype": "little-endian-complex64",
            "payload_complex_count": int(self.complex_payload.size),
            "payload_byte_count": len(self.payload_bytes),
            "latent_sha256": self.latent_sha256,
            "payload_sha256": self.payload_sha256,
            "checkpoint_sha256": self.checkpoint_sha256,
            "pairing": "(ch[2m] + 1j*ch[2m+1]) / sqrt(2)",
            "flatten_order": "C:[pair,y,x]",
        }


class FrozenPayloadEncoder:
    """Image -> raw latent -> normalized latent -> 8192 complex64 payload."""

    def __init__(
        self,
        checkpoint: Path,
        device: str = "cuda",
        verify_checkpoint: bool = True,
    ):
        self.checkpoint = Path(checkpoint)
        actual_sha = sha256_file(self.checkpoint)
        self.checkpoint_sha256 = actual_sha
        if verify_checkpoint and actual_sha != EXPECTED_CHECKPOINT_SHA256:
            raise ValueError(
                f"checkpoint SHA256 mismatch: expected {EXPECTED_CHECKPOINT_SHA256}, got {actual_sha}"
            )
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable; use device='cpu'")
        self.device = torch.device(device)
        config = json.loads(MODEL_CONFIG_PATH.read_text(encoding="utf-8"))
        if config.get("input", {}).get("shape") != [3, 32, 32] or config.get("decoder", {}).get("out_ch") != 3:
            raise ValueError("RGB model_config and jointly trained RGB weights are required; a grayscale checkpoint is incompatible")
        self.model = LatentEncoder(in_ch=3, hidden=128, channel_ch=16)
        try:
            state = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
        except TypeError:
            # PyTorch builds shipped with older JetPack versions do not expose
            # weights_only. The bundled checkpoint is verified above first.
            state = torch.load(self.checkpoint, map_location="cpu")
        encoder_state = {
            key[len("encoder.") :]: value
            for key, value in state.items()
            if key.startswith("encoder.")
        }
        if not encoder_state:
            raise ValueError("checkpoint has no encoder.* parameters")
        if tuple(encoder_state["net.0.weight"].shape) != (128, 3, 3, 3):
            raise ValueError("Expected a trained 3-channel RGB encoder; refusing grayscale weights")
        self.model.load_state_dict(encoder_state, strict=True)
        self.model.eval().requires_grad_(False).to(self.device)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True)
        self.encode_call_count = 0

    def prepare(self, rgb_u8: np.ndarray, image_uid: str) -> PreparedPayload:
        rgb = np.asarray(rgb_u8)
        if rgb.shape != (3, 32, 32) or rgb.dtype != np.uint8:
            raise ValueError(f"expected uint8 [3,32,32], got {rgb.dtype} {rgb.shape}")
        image = torch.from_numpy(rgb.astype(np.float32) / 255.0)
        image = image.unsqueeze(0).to(self.device)
        with torch.inference_mode():
            raw = self.model(image)
            power = raw.pow(2).mean(dim=(1, 2, 3), keepdim=True).clamp_min(1e-6)
            scale = torch.sqrt(power)
            normalized = raw / scale
        self.encode_call_count += 1

        raw_np = np.ascontiguousarray(raw[0].detach().cpu().numpy(), dtype=np.float32)
        normalized_np = np.ascontiguousarray(
            normalized[0].detach().cpu().numpy(), dtype=np.float32
        )
        if raw_np.shape != (16, 32, 32):
            raise AssertionError(f"unexpected encoder output {raw_np.shape}")
        payload = (
            normalized_np[0::2] + 1j * normalized_np[1::2]
        ) / np.sqrt(np.float32(2.0))
        payload = np.ascontiguousarray(payload.reshape(-1), dtype=np.complex64)
        if payload.shape != (8192,):
            raise AssertionError(f"expected 8192 complex values, got {payload.shape}")
        if not np.isfinite(payload.real).all() or not np.isfinite(payload.imag).all():
            raise ValueError("encoder generated NaN or Inf")

        # Explicit little-endian wire representation for the next software layer.
        wire = payload.astype(np.dtype("<c8"), copy=False).tobytes(order="C")
        payload.setflags(write=False)
        raw_np.setflags(write=False)
        normalized_np.setflags(write=False)
        return PreparedPayload(
            image_uid=image_uid,
            raw_latent=raw_np,
            scale=float(scale.item()),
            normalized_latent=normalized_np,
            complex_payload=payload,
            payload_bytes=wire,
            latent_sha256=hashlib.sha256(normalized_np.tobytes()).hexdigest(),
            payload_sha256=hashlib.sha256(wire).hexdigest(),
            checkpoint_sha256=self.checkpoint_sha256,
        )


def inverse_complex_mapping(payload: np.ndarray) -> np.ndarray:
    value = np.asarray(payload, dtype=np.complex64)
    if value.shape != (8192,):
        raise ValueError(f"expected [8192], got {value.shape}")
    pairs = value.reshape(8, 32, 32)
    result = np.empty((16, 32, 32), dtype=np.float32)
    result[0::2] = np.sqrt(np.float32(2.0)) * pairs.real
    result[1::2] = np.sqrt(np.float32(2.0)) * pairs.imag
    return result
