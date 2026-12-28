"""Model loader and real-time streaming language predictor with Unknown thresholding."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional

import numpy as np
from tensorflow.keras.models import load_model

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_SRC = str(_REPO_ROOT / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from spoken_language import (  # noqa: E402
    Config,
    apply_normalization,
    extract_clip_mfcc_deltas,
    extract_mfcc_window,
    pad_or_trim,
    register_custom_layers,
    reshape_for_model,
    resolve_model_files,
)


class StreamingLanguagePredictor:
    """Thread-safe wrapper around the trained Spoken Language model for live streams."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        meta_path: Optional[str] = None,
        model_dir: Optional[str] = None,
        mode: Optional[str] = None,
        default_threshold: float = 0.65,
        ema_alpha: float = 0.22,
    ) -> None:
        register_custom_layers()
        resolved_mode = mode or os.getenv("SLD_MODEL_MODE", "tdnn")
        resolved_dir = model_dir or os.getenv("SLD_MODEL_DIR", str(_REPO_ROOT / "models"))
        env_model = model_path or os.getenv("SLD_MODEL_PATH")
        env_meta = meta_path or os.getenv("SLD_META_PATH")

        self.model_path, self.meta_path = resolve_model_files(
            model_path=env_model,
            meta_path=env_meta,
            model_dir=resolved_dir,
            mode=resolved_mode,
        )
        self.config: Config = Config.load(self.meta_path)
        self.model = load_model(self.model_path)
        self.default_threshold = float(default_threshold)
        self.ema_alpha = float(ema_alpha)

        # Warm up Keras graph once so the first live prediction has low latency
        self._warmup()

    def _warmup(self) -> None:
        dummy = np.zeros(self.config.rate, dtype=np.float32)
        self.predict_probs(dummy)

    @property
    def sample_rate(self) -> int:
        return self.config.rate

    @property
    def window_sec(self) -> float:
        return self.config.window_sec

    @property
    def classes(self) -> list[str]:
        return list(self.config.classes)

    def predict_probs(self, signal: np.ndarray) -> np.ndarray:
        """Compute raw softmax class probabilities for a 1D mono float32 audio buffer."""
        if self.config.mode == "tdnn":
            feat = extract_clip_mfcc_deltas(signal, self.config.rate, self.config)
            win_frames = self.config.win_frames
            if feat.shape[0] < win_frames:
                pad = np.zeros((win_frames - feat.shape[0], feat.shape[1]), dtype=np.float32)
                feat = np.concatenate([feat, pad], axis=0)
            else:
                feat = feat[-win_frames:]
            X_raw = np.expand_dims(feat, axis=0)
        else:
            step = self.config.step
            sig = pad_or_trim(signal, step)
            hop = max(1, step // 2)
            starts = list(range(0, max(1, len(sig) - step + 1), hop))[-5:]
            X_raw = np.asarray(
                [extract_mfcc_window(sig[s : s + step], self.config.rate, self.config) for s in starts],
                dtype=np.float32,
            )

        X_norm = apply_normalization(X_raw, self.config)
        X = reshape_for_model(X_norm, self.config.mode)
        preds = self.model(X, training=False).numpy()
        return np.mean(preds, axis=0).astype(np.float32)

    def predict_stream(
        self,
        signal: np.ndarray,
        prev_probs: Optional[np.ndarray] = None,
        threshold: Optional[float] = None,
    ) -> tuple[dict, np.ndarray]:
        """Run gradually smoothed prediction and classify below-threshold outputs as ``Unknown``."""
        thresh = self.default_threshold if threshold is None else float(threshold)
        raw_probs = self.predict_probs(signal)

        if prev_probs is not None and prev_probs.shape == raw_probs.shape:
            probs = self.ema_alpha * raw_probs + (1.0 - self.ema_alpha) * prev_probs
        else:
            # Blend first prediction gently toward uniform so initial guess isn't overly spiky
            uniform = np.full_like(raw_probs, 1.0 / max(1, len(raw_probs)))
            probs = 0.65 * raw_probs + 0.35 * uniform

        probs = probs / max(1e-8, float(np.sum(probs)))
        top_idx = int(np.argmax(probs))
        top_conf = float(probs[top_idx])
        top_lang = self.config.classes[top_idx]

        is_confident = top_conf >= thresh
        language = top_lang if is_confident else "Unknown"
        status = "predicted" if is_confident else "unknown"

        payload = {
            "status": status,
            "language": language,
            "top_candidate": top_lang,
            "confidence": round(top_conf, 4),
            "threshold": round(thresh, 2),
            "probabilities": {
                cls: round(float(p), 4) for cls, p in zip(self.config.classes, probs)
            },
        }
        return payload, probs
