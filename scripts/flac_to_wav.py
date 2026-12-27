"""Cross-platform FLAC -> WAV audio converter (uses soundfile by default, optional ffmpeg)."""

from __future__ import annotations

import argparse
import glob
import multiprocessing
import os
import shutil
import subprocess
from pathlib import Path
from typing import Optional

import soundfile as sf
from tqdm import tqdm


def _convert_with_soundfile(
    flac_file: str,
    wav_file: str,
    sample_rate: Optional[int] = None,
) -> None:
    data, sr = sf.read(flac_file, dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sample_rate is not None and sr != sample_rate:
        import librosa

        data = librosa.resample(data, orig_sr=sr, target_sr=sample_rate)
        sr = sample_rate
    sf.write(wav_file, data, sr, subtype="PCM_16")


def _convert_with_ffmpeg(
    flac_file: str,
    wav_file: str,
    sample_rate: Optional[int] = None,
) -> None:
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        raise FileNotFoundError(
            "ffmpeg executable not found on PATH. Install ffmpeg or use --backend soundfile."
        )
    cmd = [ffmpeg_bin, "-y", "-i", flac_file]
    if sample_rate is not None:
        cmd.extend(["-ar", str(sample_rate), "-ac", "1"])
    cmd.append(wav_file)
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed for {flac_file}: {result.stderr.strip()}")


def convert_flac_to_wav(
    flac_file: str,
    output_dir: str,
    sample_rate: Optional[int] = None,
    backend: str = "auto",
    overwrite: bool = False,
) -> str:
    """Convert a single FLAC file into ``output_dir`` as a WAV file."""
    os.makedirs(output_dir, exist_ok=True)
    wav_file = os.path.join(
        output_dir, os.path.splitext(os.path.basename(flac_file))[0] + ".wav"
    )
    if os.path.exists(wav_file) and not overwrite:
        return "skipped"

    use_backend = "soundfile" if backend == "auto" else backend
    if use_backend == "soundfile":
        _convert_with_soundfile(flac_file, wav_file, sample_rate=sample_rate)
    elif use_backend == "ffmpeg":
        _convert_with_ffmpeg(flac_file, wav_file, sample_rate=sample_rate)
    else:
        raise ValueError(f"Unsupported backend: {backend!r}. Expected auto, soundfile, or ffmpeg.")

    return "converted"


def _worker(args: tuple[str, str, Optional[int], str, bool]) -> tuple[str, str, Optional[str]]:
    flac_file, output_dir, sample_rate, backend, overwrite = args
    try:
        status = convert_flac_to_wav(
            flac_file,
            output_dir,
            sample_rate=sample_rate,
            backend=backend,
            overwrite=overwrite,
        )
        return flac_file, status, None
    except Exception as exc:  # pragma: no cover
        return flac_file, "failed", str(exc)


def convert_all_flac_to_wav(
    input_dir: str,
    output_dir: str,
    sample_rate: Optional[int] = None,
    backend: str = "auto",
    overwrite: bool = False,
    workers: Optional[int] = None,
) -> dict[str, int]:
    """Convert all ``*.flac`` files in ``input_dir`` to WAV files in ``output_dir``."""
    os.makedirs(output_dir, exist_ok=True)
    flac_files = sorted(glob.glob(os.path.join(input_dir, "*.flac")))
    counts = {"converted": 0, "skipped": 0, "failed": 0}
    if not flac_files:
        print(f"No .flac files found in {Path(input_dir).resolve()}")
        return counts

    task_args = [
        (flac_file, output_dir, sample_rate, backend, overwrite)
        for flac_file in flac_files
    ]
    n_workers = workers if workers is not None else min(os.cpu_count() or 1, len(flac_files))

    if n_workers <= 1:
        results = [_worker(arg) for arg in tqdm(task_args, desc="FLAC -> WAV")]
    else:
        with multiprocessing.Pool(processes=n_workers) as pool:
            results = list(
                tqdm(
                    pool.imap_unordered(_worker, task_args),
                    total=len(task_args),
                    desc="FLAC -> WAV",
                )
            )

    errors: list[str] = []
    for flac_file, status, err in results:
        counts[status] += 1
        if err:
            errors.append(f"{flac_file}: {err}")

    if errors:
        print(f"Encountered {len(errors)} conversion error(s):")
        for msg in errors[:10]:
            print(f"  - {msg}")

    print(
        f"Done: {counts['converted']} converted, {counts['skipped']} skipped, "
        f"{counts['failed']} failed -> {output_dir}"
    )
    return counts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert FLAC files in a folder to WAV.")
    parser.add_argument("--input-dir", default="./dataset/test/test", help="Input .flac directory.")
    parser.add_argument("--output-dir", default="./dataset/test/wav_test", help="Output .wav directory.")
    parser.add_argument("--sample-rate", type=int, default=None, help="Optional target sample rate (Hz).")
    parser.add_argument("--backend", choices=("auto", "soundfile", "ffmpeg"), default="auto")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing .wav files.")
    parser.add_argument("--workers", type=int, default=None, help="Number of worker processes.")
    return parser.parse_args()


def main() -> None:
    cli_args = parse_args()
    convert_all_flac_to_wav(
        input_dir=cli_args.input_dir,
        output_dir=cli_args.output_dir,
        sample_rate=cli_args.sample_rate,
        backend=cli_args.backend,
        overwrite=cli_args.overwrite,
        workers=cli_args.workers,
    )


if __name__ == "__main__":
    main()
