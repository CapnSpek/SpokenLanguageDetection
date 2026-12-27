"""Train and evaluate a Spoken Language Identification model (ResTDNN, 2D CNN, or LSTM)."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

_SRC = str(Path(__file__).resolve().parent.parent / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from spoken_language import (  # noqa: E402
    Config,
    apply_normalization,
    build_features,
    build_tdnn_features,
    fit_normalization,
    get_conv_model,
    get_recurrent_model,
    get_tdnn_model,
    load_audio,
    recording_group,
    reshape_for_model,
    resolve_dataset_paths,
    select_balanced_train_subset,
    select_clean_val_subset,
    split_train_val_dataframe,
)


def train_pipeline(
    data_dir: Optional[str] = None,
    csv_path: Optional[str] = None,
    mode: str = "tdnn",
    epochs: int = 20,
    batch_size: Optional[int] = None,
    n_samples: Optional[int] = None,
    max_train_files: int = 12000,
    window_sec: Optional[float] = None,
    val_split: float = 0.2,
    model_dir: str = "./models",
    seed: int = 42,
    norm_method: Optional[str] = None,
) -> dict:
    """Run the end-to-end training, speaker-disjoint validation, and export pipeline."""
    import soundfile as sf
    import tensorflow as tf

    np.random.seed(seed)
    tf.random.set_seed(seed)
    rng = np.random.default_rng(seed)

    resolved_dir, resolved_csv = resolve_dataset_paths(data_dir, csv_path)
    print(f"Audio directory: {resolved_dir}")
    print(f"Metadata CSV:    {resolved_csv}")

    df = pd.read_csv(resolved_csv)
    if "fname" not in df.columns or "label" not in df.columns:
        raise ValueError(f"CSV '{resolved_csv}' must contain 'fname' and 'label' columns.")

    existing_files = set(os.listdir(resolved_dir))
    existing_mask = df["fname"].astype(str).isin(existing_files)
    missing_count = int((~existing_mask).sum())
    if missing_count:
        print(f"Skipping {missing_count} CSV entries not found in '{resolved_dir}'.")
    df = df[existing_mask].reset_index(drop=True)
    if df.empty:
        raise FileNotFoundError(
            f"No matching audio files from '{resolved_csv}' exist inside '{resolved_dir}'."
        )

    if "length" not in df.columns:
        df["length"] = np.nan
    df["length"] = pd.to_numeric(df["length"], errors="coerce")

    needs_lengths = df["length"].isna() | (df["length"] <= 0)
    if needs_lengths.any() or len(df) <= 500:
        target_idx = df.index if len(df) <= 500 else df.index[needs_lengths]
        for idx in target_idx:
            fname = str(df.at[idx, "fname"])
            try:
                df.at[idx, "length"] = float(sf.info(os.path.join(resolved_dir, fname)).duration)
            except Exception:
                sig, sr = load_audio(os.path.join(resolved_dir, fname), target_rate=None)
                df.at[idx, "length"] = len(sig) / float(sr)

    classes = sorted(df["label"].unique().tolist())
    if len(classes) < 2:
        raise ValueError(f"Need at least 2 language classes to train, found: {classes}")

    train_df, val_df, split_within_file = split_train_val_dataframe(df, val_split, seed)
    if split_within_file:
        print(
            "Single recording per language detected -> splitting each audio clip chronologically "
            f"(train: 0%-{int((1 - val_split) * 100)}%, val: {int((1 - val_split) * 100)}%-100%)."
        )
        train_slice = (0.0, 1.0 - val_split)
        val_slice = (1.0 - val_split, 1.0)
    else:
        tr_recs = train_df["fname"].map(recording_group).nunique()
        va_recs = val_df["fname"].map(recording_group).nunique()
        print(
            f"Speaker-disjoint split: {len(train_df):,} train files ({tr_recs} speakers), "
            f"{len(val_df):,} val files ({va_recs} unseen speakers)."
        )
        train_slice = (0.0, 1.0)
        val_slice = (0.0, 1.0)

    resolved_window = window_sec
    if resolved_window is None:
        resolved_window = (2.0 if split_within_file else 5.0) if mode == "tdnn" else 0.5

    resolved_norm = norm_method or ("cmvn" if mode == "tdnn" else "standard")
    resolved_batch = batch_size or (96 if (mode == "tdnn" and not split_within_file) else 32)

    config = Config(
        mode=mode,
        window_sec=resolved_window,
        norm_method=resolved_norm,
        classes=classes,
    )

    val_clip_ids: Optional[np.ndarray] = None
    if mode == "tdnn":
        train_sub = train_df if split_within_file else select_balanced_train_subset(train_df, max_train_files, seed)
        val_sub = val_df if split_within_file else select_clean_val_subset(val_df, seed=seed)
        n_tr_crops = max(12, int(round((n_samples or 120) / max(1, len(train_sub))))) if split_within_file else 2
        n_va_crops = 5 if split_within_file else 3
        print(
            f"Classes ({len(classes)}): {classes} | mode=tdnn | window={resolved_window}s "
            f"({config.win_frames} frames) | train_clips={len(train_sub):,} (x{n_tr_crops}), "
            f"val_clips={len(val_sub):,} (x{n_va_crops})"
        )
        X_train_raw, y_train, _ = build_tdnn_features(
            train_sub,
            resolved_dir,
            config,
            classes,
            n_crops_per_clip=n_tr_crops,
            rng=rng,
            slice_range=train_slice,
            random_crop=True,
            shuffle=True,
            desc="Train CMVN MFCC+Δ+ΔΔ",
        )
        X_val_raw, y_val, val_clip_ids = build_tdnn_features(
            val_sub,
            resolved_dir,
            config,
            classes,
            n_crops_per_clip=n_va_crops,
            rng=rng,
            slice_range=val_slice,
            random_crop=False,
            shuffle=False,
            desc="Val CMVN MFCC+Δ+ΔΔ",
        )
    else:
        if n_samples is None:
            total_sec = float(df["length"].sum())
            estimated = int(round(total_sec / max(0.1, resolved_window) * 6))
            n_samples = int(np.clip(estimated, 300, 40_000))

        n_val_samples = max(len(classes) * 10, int(round(n_samples * val_split)))
        n_train_samples = max(len(classes) * 20, n_samples - n_val_samples)

        print(
            f"Classes ({len(classes)}): {classes} | mode={mode} | window={resolved_window}s | "
            f"train_windows={n_train_samples:,}, val_windows={n_val_samples:,}"
        )
        X_train_raw, y_train = build_features(
            train_df,
            resolved_dir,
            config,
            classes,
            n_samples=n_train_samples,
            rng=rng,
            slice_range=train_slice,
            deterministic=False,
            desc="Train MFCCs",
        )
        X_val_raw, y_val = build_features(
            val_df,
            resolved_dir,
            config,
            classes,
            n_samples=n_val_samples,
            rng=rng,
            slice_range=val_slice,
            deterministic=True,
            desc="Val MFCCs",
        )

    X_train = reshape_for_model(fit_normalization(X_train_raw, config), mode)
    X_val = reshape_for_model(apply_normalization(X_val_raw, config), mode)

    if mode == "tdnn":
        model = get_tdnn_model((X_train.shape[1], X_train.shape[2]), num_classes=len(classes))
    elif mode == "conv":
        model = get_conv_model((X_train.shape[1], X_train.shape[2], 1), num_classes=len(classes))
    elif mode == "time":
        model = get_recurrent_model((X_train.shape[1], X_train.shape[2]), num_classes=len(classes))
    else:
        raise ValueError(f"Unsupported mode: {mode!r}. Expected 'tdnn', 'conv', or 'time'.")

    model.summary()

    y_train_flat = np.argmax(y_train, axis=1)
    unique_cls = np.unique(y_train_flat)
    weights = compute_class_weight("balanced", classes=unique_cls, y=y_train_flat)
    class_weight_dict = {int(cls): float(w) for cls, w in zip(unique_cls, weights)}

    Path(model_dir).mkdir(parents=True, exist_ok=True)
    model_path = os.path.join(model_dir, f"spoken_language_{mode}.keras")
    meta_path = os.path.join(model_dir, f"spoken_language_{mode}_meta.json")

    callbacks = [
        ModelCheckpoint(model_path, monitor="val_loss", mode="min", save_best_only=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5, verbose=1),
        EarlyStopping(
            monitor="val_loss",
            patience=max(5, epochs // 3),
            restore_best_weights=True,
            verbose=1,
        ),
    ]

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=resolved_batch,
        shuffle=True,
        class_weight=class_weight_dict,
        callbacks=callbacks,
        verbose=2,
    )

    model.save(model_path)
    config.save(meta_path)

    y_val_true = np.argmax(y_val, axis=1)
    y_val_probs = model.predict(X_val, batch_size=resolved_batch, verbose=0)
    y_val_pred = np.argmax(y_val_probs, axis=1)

    val_acc = float(accuracy_score(y_val_true, y_val_pred))
    val_clip_acc: Optional[float] = None
    if val_clip_ids is not None:
        clip_true, clip_pred = [], []
        for cid in np.unique(val_clip_ids):
            mask = val_clip_ids == cid
            clip_true.append(int(y_val_true[mask][0]))
            clip_pred.append(int(np.argmax(y_val_probs[mask].mean(axis=0))))
        val_clip_acc = float(accuracy_score(clip_true, clip_pred))

    cm = confusion_matrix(y_val_true, y_val_pred, labels=list(range(len(classes))))
    cm_df = pd.DataFrame(cm, index=[f"true_{c}" for c in classes], columns=[f"pred_{c}" for c in classes])

    print(f"\nValidation Window Accuracy: {val_acc * 100:.2f}%")
    if val_clip_acc is not None:
        print(f"Validation Clip Accuracy:   {val_clip_acc * 100:.2f}%")
    print("\nConfusion Matrix (rows=true, cols=predicted):")
    print(cm_df)
    print("\nClassification Report:")
    print(
        classification_report(
            y_val_true,
            y_val_pred,
            labels=list(range(len(classes))),
            target_names=classes,
            zero_division=0,
        )
    )
    print(f"Saved trained model to:  {model_path}")
    print(f"Saved model metadata to: {meta_path}")

    return {
        "model_path": model_path,
        "meta_path": meta_path,
        "classes": classes,
        "val_accuracy": val_acc,
        "val_clip_accuracy": val_clip_acc,
        "confusion_matrix": cm.tolist(),
        "history": {k: [float(v) for v in vals] for k, vals in history.history.items()},
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a Spoken Language Detection model.")
    parser.add_argument("--data-dir", default=None, help="Directory with audio files.")
    parser.add_argument("--csv", default=None, help="Metadata CSV path.")
    parser.add_argument(
        "--mode",
        choices=("tdnn", "conv", "time"),
        default="tdnn",
        help="Model architecture: 'tdnn' (Residual TDNN, default), 'conv' (2D CNN), or 'time' (LSTM).",
    )
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Mini-batch size (auto if omitted).")
    parser.add_argument("--n-samples", type=int, default=None, help="Total windows for conv/time modes.")
    parser.add_argument(
        "--max-train-files",
        type=int,
        default=12000,
        help="Max training clips sampled for tdnn mode on large datasets (default: 12000).",
    )
    parser.add_argument("--window-sec", type=float, default=None, help="Window length in seconds.")
    parser.add_argument("--val-split", type=float, default=0.2, help="Validation fraction (default: 0.2).")
    parser.add_argument("--model-dir", default="./models", help="Output directory for model files.")
    parser.add_argument(
        "--norm-method",
        choices=("cmvn", "standard", "minmax"),
        default=None,
        help="Feature normalization method.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    return parser.parse_args()


def main() -> None:
    cli_args = parse_args()
    train_pipeline(
        data_dir=cli_args.data_dir,
        csv_path=cli_args.csv,
        mode=cli_args.mode,
        epochs=cli_args.epochs,
        batch_size=cli_args.batch_size,
        n_samples=cli_args.n_samples,
        max_train_files=cli_args.max_train_files,
        window_sec=cli_args.window_sec,
        val_split=cli_args.val_split,
        model_dir=cli_args.model_dir,
        seed=cli_args.seed,
        norm_method=cli_args.norm_method,
    )


if __name__ == "__main__":
    main()
