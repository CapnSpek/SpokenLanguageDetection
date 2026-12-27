"""Generate a metadata CSV mapping audio filenames to language labels and real durations."""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import os
import sys
from pathlib import Path

import soundfile as sf
from tqdm import tqdm

_SRC = str(Path(__file__).resolve().parent.parent / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from spoken_language.config import infer_language  # noqa: E402

AUDIO_EXTENSIONS = (".wav", ".flac")


def get_audio_duration(file_path: str) -> float:
    """Return audio duration in seconds by reading only the file header."""
    return round(float(sf.info(file_path).duration), 3)


def create_csv(folder_path: str, csv_file: str) -> int:
    """Scan ``folder_path`` for audio files and write metadata to ``csv_file``."""
    if not os.path.isdir(folder_path):
        raise FileNotFoundError(f"Audio folder does not exist: {folder_path}")

    audio_files = sorted(
        f
        for f in os.listdir(folder_path)
        if f.lower().endswith(AUDIO_EXTENSIONS)
        and os.path.isfile(os.path.join(folder_path, f))
    )
    if not audio_files:
        raise FileNotFoundError(
            f"No audio files ({', '.join(AUDIO_EXTENSIONS)}) found in {Path(folder_path).resolve()}"
        )

    csv_parent = os.path.dirname(os.path.abspath(csv_file))
    if csv_parent:
        os.makedirs(csv_parent, exist_ok=True)

    def _row_meta(filename: str) -> tuple[str, str, float]:
        file_path = os.path.join(folder_path, filename)
        return filename, infer_language(filename), get_audio_duration(file_path)

    n_workers = min(8, os.cpu_count() or 1, len(audio_files))
    if len(audio_files) <= 100 or n_workers <= 1:
        rows = [_row_meta(f) for f in audio_files]
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as executor:
            rows = list(
                tqdm(
                    executor.map(_row_meta, audio_files),
                    total=len(audio_files),
                    desc="Scanning audio headers",
                )
            )

    with open(csv_file, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["index", "fname", "label", "length"])
        for index, (filename, language, duration) in enumerate(rows):
            writer.writerow([index, filename, language, duration])

    print(f"Wrote {len(audio_files)} entries from '{folder_path}' -> '{csv_file}'")
    return len(audio_files)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a CSV file with index, fname, label, and audio duration."
    )
    parser.add_argument("--folder", default=None, help="Directory containing audio files.")
    parser.add_argument("--output", default=None, help="Output CSV path.")
    return parser.parse_args()


def main() -> None:
    cli_args = parse_args()
    full_wav = "./dataset/train/wav_train"
    full_flac = "./dataset/train/train"

    def _has_audio(d: str) -> bool:
        return os.path.isdir(d) and any(
            f.lower().endswith(AUDIO_EXTENSIONS) for f in os.listdir(d)
        )

    if cli_args.folder:
        folder = cli_args.folder
    elif _has_audio(full_wav):
        folder = full_wav
    elif _has_audio(full_flac):
        folder = full_flac
    else:
        folder = "./small_dataset"

    if cli_args.output:
        output = cli_args.output
    else:
        is_full = os.path.normpath(folder) in (
            os.path.normpath(full_wav),
            os.path.normpath(full_flac),
        )
        output = "file_language.csv" if is_full else "small_dataset/data.csv"

    create_csv(folder, output)


if __name__ == "__main__":
    main()
