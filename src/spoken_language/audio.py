"""Audio I/O, silence trimming, MFCC extraction, and feature normalization."""

from __future__ import annotations

import math
import os
from typing import Optional

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
from python_speech_features import mfcc

from spoken_language.config import Config


def load_audio(
    file_path: str | os.PathLike,
    target_rate: Optional[int] = 16000,
) -> tuple[np.ndarray, int]:
    """Load an audio file as mono float32, optionally resampling to ``target_rate``."""
    path_str = str(file_path)
    try:
        signal, sr = sf.read(path_str, dtype="float32", always_2d=False)
        if signal.ndim > 1:
            signal = np.mean(signal, axis=1, dtype=np.float32)
        if target_rate is not None and sr != target_rate:
            signal = librosa.resample(signal, orig_sr=sr, target_sr=target_rate)
            sr = target_rate
        return np.asarray(signal, dtype=np.float32), int(sr)
    except Exception:
        signal, sr = librosa.load(path_str, sr=target_rate, mono=True)
        return np.asarray(signal, dtype=np.float32), int(sr)


def envelope(y: np.ndarray, rate: int, threshold: float = 0.0005) -> np.ndarray:
    """Compute a boolean activity mask filtering silent frames below ``threshold``."""
    if len(y) == 0:
        return np.array([], dtype=bool)
    window = max(1, int(rate / 10))
    y_mean = (
        pd.Series(np.abs(y))
        .rolling(window=window, min_periods=1, center=True)
        .mean()
        .to_numpy()
    )
    return y_mean > threshold


def trim_silence(
    y: np.ndarray,
    rate: int,
    threshold: float = 0.0005,
    min_samples: int = 1,
) -> np.ndarray:
    """Remove low-energy silence using ``envelope``, falling back if too little remains."""
    mask = envelope(y, rate, threshold)
    trimmed = y[mask]
    if len(trimmed) < min_samples:
        return y
    return trimmed


def compute_nfft(rate: int, base_nfft: int = 512, winlen: float = 0.025) -> int:
    """Return a power-of-two FFT size large enough for ``rate * winlen``."""
    min_nfft = int(math.ceil(rate * winlen))
    return max(base_nfft, 1 << (min_nfft - 1).bit_length())


def pad_or_trim(signal: np.ndarray, target_length: int) -> np.ndarray:
    """Ensure ``signal`` has exact length ``target_length``."""
    if len(signal) >= target_length:
        return signal[:target_length]
    padded = np.zeros(target_length, dtype=np.float32)
    padded[: len(signal)] = signal
    return padded


def extract_mfcc_window(sample: np.ndarray, rate: int, config: Config) -> np.ndarray:
    """Extract MFCC features for a single fixed-size window (used by ``conv`` and ``time``)."""
    segment = pad_or_trim(sample, config.step)
    nfft = compute_nfft(rate, config.nfft)
    feat = mfcc(
        segment,
        samplerate=rate,
        numcep=config.nfeat,
        nfilt=config.nfilt,
        nfft=nfft,
    ).astype(np.float32)
    return feat.T if config.mode == "conv" else feat


def _cmvn_along_time(mat: np.ndarray) -> np.ndarray:
    """Apply per-clip cepstral mean & variance normalization along the time axis (axis=1)."""
    mean = mat.mean(axis=1, keepdims=True)
    std = mat.std(axis=1, keepdims=True)
    return ((mat - mean) / (std + 1e-6)).astype(np.float32)


def extract_clip_mfcc_deltas(signal: np.ndarray, rate: int, config: Config) -> np.ndarray:
    """Extract clip-level MFCC + Δ + ΔΔ with per-clip CMVN to strip static speaker/channel bias.

    Returns a float32 array of shape ``(n_frames, 3 * config.n_mfcc)`` (default ``(T, 60)``).
    """
    min_len = max(1024, config.hop_length * 12)
    if len(signal) < min_len:
        signal = pad_or_trim(signal, min_len)

    fmax = min(7600, rate // 2)
    mel_spec = librosa.feature.melspectrogram(
        y=signal,
        sr=rate,
        n_fft=1024,
        win_length=min(400, 1024),
        hop_length=config.hop_length,
        n_mels=config.n_mels,
        fmin=50,
        fmax=fmax,
    )
    log_mel = librosa.power_to_db(mel_spec + 1e-10)
    m = librosa.feature.mfcc(S=log_mel, n_mfcc=config.n_mfcc).astype(np.float32)
    if config.use_cmvn:
        m = _cmvn_along_time(m)

    n_frames = m.shape[1]
    delta_width = min(9, n_frames if n_frames % 2 == 1 else max(3, n_frames - 1))
    d1 = librosa.feature.delta(m, width=delta_width, order=1).astype(np.float32)
    d2 = librosa.feature.delta(m, width=delta_width, order=2).astype(np.float32)
    if config.use_cmvn:
        d1 = _cmvn_along_time(d1)
        d2 = _cmvn_along_time(d2)

    return np.concatenate([m, d1, d2], axis=0).T


def fit_normalization(X: np.ndarray, config: Config) -> np.ndarray:
    """Fit normalization statistics on training features ``X`` and normalize them."""
    config.feat_min = float(np.amin(X))
    config.feat_max = float(np.amax(X))
    config.feat_mean = float(np.mean(X))
    config.feat_std = float(np.std(X))
    return apply_normalization(X, config)


def apply_normalization(X: np.ndarray, config: Config) -> np.ndarray:
    """Apply saved normalization statistics from ``config`` to feature array ``X``."""
    if config.norm_method == "cmvn":
        return np.asarray(X, dtype=np.float32)

    if config.norm_method == "minmax":
        if config.feat_min is None or config.feat_max is None:
            raise ValueError("Config is missing feat_min/feat_max normalization stats.")
        denom = config.feat_max - config.feat_min
        if denom <= 1e-8:
            return np.zeros_like(X, dtype=np.float32)
        return ((X - config.feat_min) / denom).astype(np.float32)

    if config.feat_mean is None or config.feat_std is None:
        raise ValueError("Config is missing feat_mean/feat_std normalization stats.")
    std = config.feat_std if config.feat_std > 1e-8 else 1.0
    return ((X - config.feat_mean) / std).astype(np.float32)


def reshape_for_model(X: np.ndarray, mode: str) -> np.ndarray:
    """Reshape 3D feature array to match CNN (4D) or TDNN/RNN (3D) input expectations."""
    if mode == "conv":
        return X.reshape(X.shape[0], X.shape[1], X.shape[2], 1)
    if mode in ("time", "tdnn"):
        return X.reshape(X.shape[0], X.shape[1], X.shape[2])
    raise ValueError(f"Unsupported mode: {mode!r}. Expected 'tdnn', 'conv', or 'time'.")
