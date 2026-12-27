"""Exploratory audio visualization CLI (waveforms, FFT, filterbanks, and MFCCs)."""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from python_speech_features import logfbank, mfcc

_SRC = str(Path(__file__).resolve().parent.parent / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from spoken_language import compute_nfft, load_audio, resolve_dataset_paths, trim_silence  # noqa: E402


def _make_grid(n_items: int, title: str):
    import matplotlib.pyplot as plt

    ncols = min(5, max(1, n_items))
    nrows = math.ceil(n_items / ncols)
    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        sharex=False,
        sharey=True,
        figsize=(5 * ncols, 4 * nrows),
        squeeze=False,
    )
    fig.suptitle(title, size=16)
    flat_axes = axes.ravel()
    for ax in flat_axes[n_items:]:
        ax.axis("off")
    return fig, flat_axes


def plot_signals(signals: dict[str, np.ndarray]):
    fig, axes = _make_grid(len(signals), "Time Series")
    for ax, (label, sig) in zip(axes, signals.items()):
        ax.set_title(label)
        ax.plot(sig)
        ax.get_xaxis().set_visible(False)
        ax.get_yaxis().set_visible(False)
    fig.tight_layout()
    return fig


def plot_fft(fft_data: dict[str, tuple[np.ndarray, np.ndarray]]):
    fig, axes = _make_grid(len(fft_data), "Fourier Transforms")
    for ax, (label, (Y, freq)) in zip(axes, fft_data.items()):
        ax.set_title(label)
        ax.plot(freq, Y)
        ax.set_xlabel("Hz")
        ax.get_yaxis().set_visible(False)
    fig.tight_layout()
    return fig


def plot_fbank(fbank: dict[str, np.ndarray]):
    fig, axes = _make_grid(len(fbank), "Filter Bank Coefficients")
    for ax, (label, bank) in zip(axes, fbank.items()):
        ax.set_title(label)
        ax.imshow(bank, cmap="hot", interpolation="nearest", aspect="auto")
        ax.get_xaxis().set_visible(False)
        ax.get_yaxis().set_visible(False)
    fig.tight_layout()
    return fig


def plot_mfccs(mfccs: dict[str, np.ndarray]):
    fig, axes = _make_grid(len(mfccs), "Mel Frequency Cepstrum Coefficients")
    for ax, (label, mel) in zip(axes, mfccs.items()):
        ax.set_title(label)
        ax.imshow(mel, cmap="hot", interpolation="nearest", aspect="auto")
        ax.get_xaxis().set_visible(False)
        ax.get_yaxis().set_visible(False)
    fig.tight_layout()
    return fig


def calc_fft(y: np.ndarray, rate: int) -> tuple[np.ndarray, np.ndarray]:
    n = len(y)
    freq = np.fft.rfftfreq(n, d=1.0 / rate)
    Y = np.abs(np.fft.rfft(y) / max(1, n))
    return Y, freq


def run_visualization(
    data_dir: str | None = None,
    csv_path: str | None = None,
    output_dir: str | None = None,
    show: bool = True,
    sample_rate: int = 16000,
) -> dict[str, int]:
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import soundfile as sf

    resolved_dir, resolved_csv = resolve_dataset_paths(data_dir, csv_path)
    print(f"Using audio directory: {resolved_dir}")
    print(f"Using metadata CSV:    {resolved_csv}")

    df = pd.read_csv(resolved_csv)
    existing_files = set(os.listdir(resolved_dir))
    df = df[df["fname"].astype(str).isin(existing_files)].reset_index(drop=True)
    if df.empty:
        raise FileNotFoundError(
            f"None of the files listed in '{resolved_csv}' were found in '{resolved_dir}'."
        )

    if "length" not in df.columns:
        df["length"] = np.nan
    df["length"] = pd.to_numeric(df["length"], errors="coerce")
    needs_lengths = df["length"].isna() | (df["length"] <= 0)
    if needs_lengths.any() or len(df) <= 500:
        target_idx = df.index if len(df) <= 500 else df.index[needs_lengths]
        for idx in target_idx:
            audio_path = os.path.join(resolved_dir, str(df.at[idx, "fname"]))
            try:
                df.at[idx, "length"] = float(sf.info(audio_path).duration)
            except Exception:
                sig, sr = load_audio(audio_path, target_rate=None)
                df.at[idx, "length"] = len(sig) / float(sr)

    classes = sorted(df["label"].unique().tolist())
    class_dist = df.groupby("label")["length"].sum()

    if output_dir:
        Path(output_dir).mkdir(parents=True, exist_ok=True)

    def _finish_figure(fig, filename: str) -> None:
        if output_dir:
            out_path = os.path.join(output_dir, filename)
            fig.savefig(out_path, dpi=150, bbox_inches="tight")
            print(f"Saved {out_path}")
        if show:
            plt.show()
        else:
            plt.close(fig)

    fig_pie, ax = plt.subplots()
    ax.set_title("Class Distribution (Total Duration)", y=1.08)
    ax.pie(class_dist, labels=class_dist.index, autopct="%1.1f%%", shadow=False, startangle=90)
    ax.axis("equal")
    _finish_figure(fig_pie, "class_distribution.png")

    signals, fft_data, fbank, mfccs = {}, {}, {}, {}
    nfft = compute_nfft(sample_rate, base_nfft=512)
    for c in classes:
        wav_file = df.loc[df["label"] == c, "fname"].iloc[0]
        signal, rate = load_audio(os.path.join(resolved_dir, wav_file), target_rate=sample_rate)
        signal = trim_silence(signal, rate, threshold=0.0005, min_samples=min(len(signal), rate))

        signals[c] = signal
        fft_data[c] = calc_fft(signal, rate)
        snippet = signal[:rate]
        fbank[c] = logfbank(snippet, rate, nfilt=26, nfft=nfft).T
        mfccs[c] = mfcc(snippet, rate, numcep=13, nfilt=26, nfft=nfft).T

    print(f"Computed features for {len(signals)} classes: {', '.join(classes)}")
    _finish_figure(plot_signals(signals), "time_series.png")
    _finish_figure(plot_fft(fft_data), "fft.png")
    _finish_figure(plot_fbank(fbank), "fbank.png")
    _finish_figure(plot_mfccs(mfccs), "mfccs.png")
    return {"classes": len(classes), "files": len(df)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize audio waveforms, FFT, filter banks, and MFCCs."
    )
    parser.add_argument("--data-dir", default=None, help="Directory with WAV/FLAC audio files.")
    parser.add_argument("--csv", default=None, help="Path to metadata CSV.")
    parser.add_argument("--output-dir", default=None, help="Optional directory to save PNG figures.")
    parser.add_argument("--no-show", action="store_true", help="Disable interactive windows.")
    parser.add_argument("--sample-rate", type=int, default=16000, help="Target sample rate (Hz).")
    return parser.parse_args()


def main() -> None:
    cli_args = parse_args()
    run_visualization(
        data_dir=cli_args.data_dir,
        csv_path=cli_args.csv,
        output_dir=cli_args.output_dir,
        show=not cli_args.no_show,
        sample_rate=cli_args.sample_rate,
    )


if __name__ == "__main__":
    main()
