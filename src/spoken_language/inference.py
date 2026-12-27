"""Sliding-window clip-level inference utilities."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import numpy as np
from tensorflow.keras.models import load_model

from spoken_language.audio import (
    apply_normalization,
    extract_clip_mfcc_deltas,
    extract_mfcc_window,
    load_audio,
    pad_or_trim,
    reshape_for_model,
    trim_silence,
)
from spoken_language.config import AUDIO_EXTENSIONS, Config
from spoken_language.models import register_custom_layers


def resolve_model_files(
    model_path: Optional[str] = None,
    meta_path: Optional[str] = None,
    model_dir: str = "./models",
    mode: str = "tdnn",
) -> tuple[str, str]:
    if model_path is None:
        model_path = os.path.join(model_dir, f"spoken_language_{mode}.keras")
    if meta_path is None:
        stem = str(Path(model_path).with_suffix(""))
        meta_path = f"{stem}_meta.json"
    if not os.path.isfile(model_path):
        raise FileNotFoundError(
            f"Trained model not found at '{model_path}'. Run 'python scripts/train.py --mode {mode}' first."
        )
    if not os.path.isfile(meta_path):
        raise FileNotFoundError(
            f"Model metadata not found at '{meta_path}'. Re-train with 'python scripts/train.py --mode {mode}'."
        )
    return model_path, meta_path


def _extract_sliding_windows(
    signal: np.ndarray,
    rate: int,
    config: Config,
    hop_ratio: float = 0.5,
) -> np.ndarray:
    if config.mode == "tdnn":
        feat = extract_clip_mfcc_deltas(signal, rate, config)
        win_frames = config.win_frames
        if feat.shape[0] < win_frames:
            pad = np.zeros((win_frames - feat.shape[0], feat.shape[1]), dtype=np.float32)
            feat = np.concatenate([feat, pad], axis=0)
        hop = max(1, int(round(win_frames * hop_ratio)))
        starts = list(range(0, max(1, feat.shape[0] - win_frames + 1), hop))
        last_start = feat.shape[0] - win_frames
        if starts[-1] != last_start:
            starts.append(last_start)
        return np.asarray([feat[s : s + win_frames] for s in starts], dtype=np.float32)

    step = config.step
    sig = pad_or_trim(signal, step)
    hop = max(1, int(round(step * hop_ratio)))
    starts = list(range(0, max(1, len(sig) - step + 1), hop))
    last_start = len(sig) - step
    if starts[-1] != last_start:
        starts.append(last_start)

    windows = [extract_mfcc_window(sig[s : s + step], rate, config) for s in starts]
    return np.asarray(windows, dtype=np.float32)


def predict_audio(
    audio_path: str | os.PathLike,
    model,
    config: Config,
    hop_ratio: float = 0.5,
) -> dict:
    """Predict language probabilities for a single audio clip via sliding-window averaging."""
    signal, rate = load_audio(audio_path, target_rate=config.rate)
    if config.mode != "tdnn" and config.use_envelope:
        signal = trim_silence(
            signal,
            rate,
            threshold=config.envelope_threshold,
            min_samples=min(len(signal), config.step),
        )

    X_raw = _extract_sliding_windows(signal, rate, config, hop_ratio=hop_ratio)
    X_norm = apply_normalization(X_raw, config)
    X = reshape_for_model(X_norm, config.mode)

    window_probs = model.predict(X, verbose=0)
    mean_probs = np.mean(window_probs, axis=0)
    pred_idx = int(np.argmax(mean_probs))

    return {
        "file": str(audio_path),
        "predicted_language": config.classes[pred_idx],
        "confidence": float(mean_probs[pred_idx]),
        "num_windows": int(len(X)),
        "probabilities": {cls: float(prob) for cls, prob in zip(config.classes, mean_probs)},
    }


def collect_audio_inputs(inputs: list[str]) -> list[str]:
    files: list[str] = []
    for item in inputs:
        if os.path.isdir(item):
            for name in sorted(os.listdir(item)):
                full = os.path.join(item, name)
                if os.path.isfile(full) and name.lower().endswith(AUDIO_EXTENSIONS):
                    files.append(full)
        elif os.path.isfile(item):
            files.append(item)
        else:
            raise FileNotFoundError(f"Input path not found: {item}")
    if not files:
        raise FileNotFoundError(f"No audio files found in inputs: {inputs}")
    return files


def predict_paths(
    inputs: list[str],
    model_path: Optional[str] = None,
    meta_path: Optional[str] = None,
    model_dir: str = "./models",
    mode: str = "tdnn",
    hop_ratio: float = 0.5,
) -> list[dict]:
    register_custom_layers()
    resolved_model, resolved_meta = resolve_model_files(
        model_path, meta_path, model_dir=model_dir, mode=mode
    )
    config = Config.load(resolved_meta)
    model = load_model(resolved_model)
    audio_files = collect_audio_inputs(inputs)
    return [predict_audio(path, model, config, hop_ratio=hop_ratio) for path in audio_files]
