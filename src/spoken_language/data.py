"""Dataset path resolution, speaker-disjoint splitting, and parallel feature extraction."""

from __future__ import annotations

import concurrent.futures
import os
from collections import Counter
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from tensorflow.keras.utils import to_categorical
from tqdm import tqdm

from spoken_language.audio import (
    extract_clip_mfcc_deltas,
    extract_mfcc_window,
    load_audio,
    pad_or_trim,
    trim_silence,
)
from spoken_language.config import AUDIO_EXTENSIONS, Config


def has_audio_files(folder: str | os.PathLike) -> bool:
    if not os.path.isdir(folder):
        return False
    return any(
        f.lower().endswith(AUDIO_EXTENSIONS) and os.path.isfile(os.path.join(folder, f))
        for f in os.listdir(folder)
    )


def resolve_dataset_paths(
    data_dir: Optional[str] = None,
    csv_path: Optional[str] = None,
    base_dir: str = ".",
) -> tuple[str, str]:
    """Resolve audio directory and metadata CSV, supporting full WAV, full FLAC, or small_dataset."""
    if data_dir and csv_path:
        return data_dir, csv_path

    full_wav_dir = os.path.join(base_dir, "dataset", "train", "wav_train")
    full_flac_dir = os.path.join(base_dir, "dataset", "train", "train")
    full_csv = os.path.join(base_dir, "file_language.csv")
    small_dir = os.path.join(base_dir, "small_dataset")
    small_csv_candidates = [
        os.path.join(base_dir, "small_dataset", "data.csv"),
        os.path.join(base_dir, "data.csv"),
    ]

    if data_dir is None:
        if has_audio_files(full_wav_dir):
            data_dir = full_wav_dir
        elif has_audio_files(full_flac_dir):
            data_dir = full_flac_dir
        else:
            data_dir = small_dir

    if csv_path is None:
        norm_dir = os.path.normpath(data_dir)
        is_full = norm_dir in (os.path.normpath(full_wav_dir), os.path.normpath(full_flac_dir))
        if is_full and os.path.isfile(full_csv):
            csv_path = full_csv
        else:
            found_small = next((p for p in small_csv_candidates if os.path.isfile(p)), None)
            if not is_full and found_small:
                csv_path = found_small
            elif os.path.isfile(full_csv):
                csv_path = full_csv
            elif found_small:
                csv_path = found_small
            else:
                raise FileNotFoundError(
                    "Could not locate metadata CSV (small_dataset/data.csv or file_language.csv). "
                    "Run scripts/create_csv.py first or pass --csv explicitly."
                )

    return data_dir, csv_path


def resolve_test_dir(base_dir: str = ".") -> Optional[str]:
    """Return the official held-out test audio directory if populated, else None."""
    for candidate in (
        os.path.join(base_dir, "dataset", "test", "wav_test"),
        os.path.join(base_dir, "dataset", "test", "test"),
    ):
        if has_audio_files(candidate):
            return candidate
    return None


def recording_group(fname: str) -> str:
    """Extract the unique speaker/recording prefix prior to the first dot."""
    return str(fname).split(".")[0]


def is_clean_clip(fname: str) -> bool:
    """Return True if a Kaggle dataset filename is an unaugmented clean fragment."""
    parts = str(fname).split(".")
    return len(parts) == 3 and parts[1].startswith("fragment")


def split_train_val_dataframe(
    df: pd.DataFrame,
    val_split: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, bool]:
    """Split files into train/val without speaker/recording leakage when possible.

    Returns ``(train_df, val_df, split_within_file)``. When each class has only
    a single recording (e.g., ``small_dataset``), returns ``split_within_file=True``
    so each audio clip is split chronologically into disjoint train/val segments.
    """
    df = df.copy()
    df["group"] = df["fname"].map(recording_group)
    groups_per_class = df.groupby("label")["group"].nunique()

    if (groups_per_class < 2).any():
        return df, df.copy(), True

    n_splits = max(2, int(round(1.0 / max(0.05, min(0.5, val_split)))))
    min_groups = int(groups_per_class.min())
    n_splits = min(n_splits, min_groups)

    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    train_idx, val_idx = next(splitter.split(df, df["label"], groups=df["group"]))
    return df.iloc[train_idx].reset_index(drop=True), df.iloc[val_idx].reset_index(drop=True), False


def select_balanced_train_subset(
    train_df: pd.DataFrame,
    max_files: int,
    seed: int,
) -> pd.DataFrame:
    """Keep all clean clips plus a pitch/speed-emphasized mix of augmentations."""
    if len(train_df) <= max_files:
        return train_df.reset_index(drop=True)

    clean_mask = train_df["fname"].map(is_clean_clip)
    tr_clean = train_df[clean_mask]
    tr_ps = train_df[~clean_mask & train_df["fname"].str.contains("pitch|speed", na=False)]
    tr_other = train_df[~clean_mask & ~train_df["fname"].str.contains("pitch|speed", na=False)]

    if tr_clean.empty and tr_ps.empty:
        return train_df.sample(n=max_files, random_state=seed).reset_index(drop=True)

    parts = [tr_clean]
    remaining = max(0, max_files - len(tr_clean))
    n_ps = min(len(tr_ps), int(round(remaining * 0.75)))
    if n_ps > 0:
        parts.append(tr_ps.sample(n=n_ps, random_state=seed))
        remaining -= n_ps
    n_other = min(len(tr_other), remaining)
    if n_other > 0:
        parts.append(tr_other.sample(n=n_other, random_state=seed))

    return pd.concat(parts, ignore_index=True)


def select_clean_val_subset(
    val_df: pd.DataFrame,
    max_files: int = 1500,
    seed: int = 42,
) -> pd.DataFrame:
    """Prefer clean clips for validation so metrics mirror clean unseen test audio."""
    clean_mask = val_df["fname"].map(is_clean_clip)
    target = val_df[clean_mask] if clean_mask.any() else val_df
    if len(target) > max_files:
        target = target.sample(n=max_files, random_state=seed)
    return target.reset_index(drop=True)


def _sample_windows_from_signal(
    signal: np.ndarray,
    rate: int,
    config: Config,
    n_windows: int,
    rng: np.random.Generator,
    deterministic: bool = False,
) -> list[np.ndarray]:
    step = config.step
    sig = pad_or_trim(signal, step)
    max_start = len(sig) - step

    if deterministic:
        if max_start == 0:
            starts = [0] * n_windows
        elif n_windows == 1:
            starts = [max_start // 2]
        else:
            starts = np.linspace(0, max_start, num=n_windows, dtype=int).tolist()
    else:
        if max_start == 0:
            starts = [0] * n_windows
        else:
            starts = rng.integers(0, max_start + 1, size=n_windows).tolist()

    return [extract_mfcc_window(sig[s : s + step], rate, config) for s in starts]


def build_features(
    df: pd.DataFrame,
    data_dir: str,
    config: Config,
    classes: list[str],
    n_samples: int,
    rng: np.random.Generator,
    slice_range: tuple[float, float] = (0.0, 1.0),
    deterministic: bool = False,
    desc: str = "Extracting MFCCs",
    workers: Optional[int] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract MFCC windows for ``conv`` / ``time`` modes by opening each selected file once."""
    class_dist = df.groupby("label")["length"].sum()
    class_dist = class_dist.reindex(classes).fillna(0.0)
    if float(class_dist.sum()) <= 0:
        prob_dist = np.full(len(classes), 1.0 / len(classes))
    else:
        prob_dist = (class_dist / class_dist.sum()).to_numpy()

    files_by_class = {c: df.loc[df["label"] == c, "fname"].tolist() for c in classes}
    label_by_file = dict(zip(df["fname"], df["label"]))

    chosen_classes = rng.choice(classes, size=n_samples, p=prob_dist)
    file_counts: Counter[str] = Counter()
    for c in chosen_classes:
        chosen_file = rng.choice(files_by_class[c])
        file_counts[str(chosen_file)] += 1

    start_frac, end_frac = slice_range
    items = list(file_counts.items())
    seeds = rng.integers(0, 2**31 - 1, size=len(items)).tolist()

    def _process_file(item: tuple[str, int, int]) -> tuple[list[np.ndarray], int]:
        fname, count, file_seed = item
        local_rng = np.random.default_rng(file_seed)
        signal, rate = load_audio(os.path.join(data_dir, fname), target_rate=config.rate)
        if config.use_envelope:
            signal = trim_silence(
                signal,
                rate,
                threshold=config.envelope_threshold,
                min_samples=min(len(signal), config.step),
            )

        n = len(signal)
        s0, s1 = int(round(n * start_frac)), int(round(n * end_frac))
        sub_signal = signal[s0:s1] if s1 > s0 else signal

        windows = _sample_windows_from_signal(
            sub_signal,
            rate,
            config,
            n_windows=count,
            rng=local_rng,
            deterministic=deterministic,
        )
        return windows, classes.index(label_by_file[fname])

    work = [(fname, count, file_seed) for (fname, count), file_seed in zip(items, seeds)]
    n_workers = workers if workers is not None else min(8, os.cpu_count() or 1, max(1, len(work)))

    X_list: list[np.ndarray] = []
    y_list: list[int] = []
    if n_workers <= 1 or len(work) <= 4:
        for entry in tqdm(work, desc=desc):
            windows, cls_idx = _process_file(entry)
            X_list.extend(windows)
            y_list.extend([cls_idx] * len(windows))
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as executor:
            for windows, cls_idx in tqdm(
                executor.map(_process_file, work), total=len(work), desc=desc
            ):
                X_list.extend(windows)
                y_list.extend([cls_idx] * len(windows))

    X = np.asarray(X_list, dtype=np.float32)
    y_idx = np.asarray(y_list, dtype=np.int64)
    perm = rng.permutation(len(X))
    return X[perm], to_categorical(y_idx[perm], num_classes=len(classes))


def build_tdnn_features(
    df: pd.DataFrame,
    data_dir: str,
    config: Config,
    classes: list[str],
    n_crops_per_clip: int,
    rng: np.random.Generator,
    slice_range: tuple[float, float] = (0.0, 1.0),
    random_crop: bool = True,
    shuffle: bool = True,
    desc: str = "Extracting CMVN MFCC+Δ+ΔΔ",
    workers: Optional[int] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract clip-level CMVN MFCC+Δ+ΔΔ crops for ``tdnn`` mode in parallel."""
    fnames = df["fname"].astype(str).tolist()
    labels = [classes.index(lbl) for lbl in df["label"].tolist()]
    seeds = rng.integers(0, 2**31 - 1, size=len(fnames)).tolist()
    win_frames = config.win_frames
    start_frac, end_frac = slice_range

    def _process(entry: tuple[str, int, int]) -> tuple[list[np.ndarray], int]:
        fname, cls_idx, file_seed = entry
        local_rng = np.random.default_rng(file_seed)
        signal, rate = load_audio(os.path.join(data_dir, fname), target_rate=config.rate)
        n = len(signal)
        s0, s1 = int(round(n * start_frac)), int(round(n * end_frac))
        sub_sig = signal[s0:s1] if s1 > s0 else signal

        feat = extract_clip_mfcc_deltas(sub_sig, rate, config)
        t_len = feat.shape[0]
        if t_len < win_frames:
            pad = np.zeros((win_frames - t_len, feat.shape[1]), dtype=np.float32)
            feat = np.concatenate([feat, pad], axis=0)
            t_len = win_frames

        max_s = t_len - win_frames
        if max_s == 0:
            starts = [0] * n_crops_per_clip
        elif random_crop:
            starts = local_rng.integers(0, max_s + 1, size=n_crops_per_clip).tolist()
        elif n_crops_per_clip == 1:
            starts = [max_s // 2]
        else:
            starts = np.linspace(0, max_s, num=n_crops_per_clip, dtype=int).tolist()

        return [feat[s : s + win_frames] for s in starts], cls_idx

    work = list(zip(fnames, labels, seeds))
    n_workers = workers if workers is not None else min(8, os.cpu_count() or 1, max(1, len(work)))

    X_list: list[np.ndarray] = []
    y_list: list[int] = []
    clip_ids: list[int] = []
    if n_workers <= 1 or len(work) <= 4:
        for cid, entry in enumerate(tqdm(work, desc=desc)):
            crops, cls_idx = _process(entry)
            X_list.extend(crops)
            y_list.extend([cls_idx] * len(crops))
            clip_ids.extend([cid] * len(crops))
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as executor:
            for cid, (crops, cls_idx) in enumerate(
                tqdm(executor.map(_process, work), total=len(work), desc=desc)
            ):
                X_list.extend(crops)
                y_list.extend([cls_idx] * len(crops))
                clip_ids.extend([cid] * len(crops))

    X = np.asarray(X_list, dtype=np.float32)
    y_idx = np.asarray(y_list, dtype=np.int64)
    cids = np.asarray(clip_ids, dtype=np.int64)

    if shuffle:
        perm = rng.permutation(len(X))
        X, y_idx, cids = X[perm], y_idx[perm], cids[perm]

    return X, to_categorical(y_idx, num_classes=len(classes)), cids
