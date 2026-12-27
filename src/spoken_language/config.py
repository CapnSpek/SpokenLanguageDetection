"""Configuration, dataset metadata constants, and JSON serialization."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

AUDIO_EXTENSIONS = (".wav", ".flac", ".ogg", ".mp3", ".m4a")

LANGUAGE_PREFIX_MAP = {
    "en": "English",
    "de": "German",
    "es": "Spanish",
    "fr": "French",
}


def infer_language(filename: str) -> str:
    """Infer spoken language label from an audio filename prefix."""
    lower = os.path.basename(filename).lower()
    prefix = lower.split("_", 1)[0]
    if prefix in LANGUAGE_PREFIX_MAP:
        return LANGUAGE_PREFIX_MAP[prefix]
    for code, label in LANGUAGE_PREFIX_MAP.items():
        if lower.startswith(code):
            return label
    return "Unknown"


@dataclass
class Config:
    """Configuration for audio feature extraction, normalization, and model mode."""

    mode: str = "tdnn"  # "tdnn" (Residual Dilated TDNN), "conv" (2D CNN), or "time" (LSTM)
    nfilt: int = 26
    nfeat: int = 13
    nfft: int = 512
    n_mels: int = 64
    n_mfcc: int = 20
    hop_length: int = 320  # 20 ms hop @ 16 kHz -> 50 fps (used by tdnn mode)
    rate: int = 16000
    window_sec: float = 5.0
    envelope_threshold: float = 0.0005
    use_envelope: bool = True
    use_cmvn: bool = True
    norm_method: str = "cmvn"  # "cmvn" (per-clip), "standard" (z-score), or "minmax"
    feat_min: Optional[float] = None
    feat_max: Optional[float] = None
    feat_mean: Optional[float] = None
    feat_std: Optional[float] = None
    classes: list[str] = field(default_factory=list)

    @property
    def step(self) -> int:
        return max(1, int(round(self.rate * self.window_sec)))

    @property
    def win_frames(self) -> int:
        return max(11, int(round(self.window_sec * self.rate / max(1, self.hop_length))))

    def to_dict(self) -> dict:
        data = asdict(self)
        data["step"] = self.step
        data["win_frames"] = self.win_frames
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "Config":
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)

    def save(self, path: str | os.PathLike) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str | os.PathLike) -> "Config":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))
