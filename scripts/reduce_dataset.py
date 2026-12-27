"""Reduce a large audio dataset by removing a fraction of recordings per language.

All fragments and augmentations sharing a recording prefix (``filename.split('.')[0]``)
are kept or removed together to preserve speaker/recording integrity.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import random
from typing import Iterable, Optional

AUDIO_EXTENSIONS = (".flac", ".wav")


def _list_audio_files(folder_path: str) -> list[str]:
    if not os.path.isdir(folder_path):
        raise FileNotFoundError(f"Dataset folder does not exist: {folder_path}")
    return sorted(
        f
        for f in os.listdir(folder_path)
        if f.lower().endswith(AUDIO_EXTENSIONS)
        and os.path.isfile(os.path.join(folder_path, f))
    )


def delete(files_to_remove: Iterable[str], folder_path: str = "./dataset/train/train") -> int:
    """Delete specified files from ``folder_path`` using a thread pool."""
    targets = list(files_to_remove)
    if not targets:
        return 0

    def delete_file(file_name: str) -> None:
        os.remove(os.path.join(folder_path, file_name))

    with concurrent.futures.ThreadPoolExecutor() as executor:
        list(executor.map(delete_file, targets))

    return len(targets)


def find_and_delete_files(
    language: str,
    folder_path: str = "./dataset/train/train",
    keep_ratio: float = 1 / 3,
    dry_run: bool = False,
    seed: Optional[int] = None,
) -> list[str]:
    """Randomly remove recordings for ``language`` so ``keep_ratio`` remain."""
    if not 0.0 < keep_ratio <= 1.0:
        raise ValueError(f"keep_ratio must be in (0, 1], got {keep_ratio}")

    files = _list_audio_files(folder_path)
    lang_files = [f for f in files if f.startswith(f"{language}_")]
    recording_prefixes = sorted({f.split(".")[0] for f in lang_files})

    if not recording_prefixes:
        print(f"[{language}] No audio files found in {folder_path}")
        return []

    num_keep = max(1, int(round(len(recording_prefixes) * keep_ratio)))
    num_remove = max(0, len(recording_prefixes) - num_keep)

    rng = random.Random(seed)
    prefixes_to_remove = set(rng.sample(recording_prefixes, num_remove))
    files_to_remove = [f for f in lang_files if f.split(".")[0] in prefixes_to_remove]

    if dry_run:
        print(
            f"[{language}] Dry run: would remove {len(files_to_remove)}/{len(lang_files)} files "
            f"({num_remove}/{len(recording_prefixes)} recordings)."
        )
        return files_to_remove

    removed = delete(files_to_remove, folder_path=folder_path)
    print(
        f"[{language}] Removed {removed}/{len(lang_files)} files "
        f"({num_remove}/{len(recording_prefixes)} recordings)."
    )
    return files_to_remove


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reduce dataset size by removing a fraction of recordings per language."
    )
    parser.add_argument("--folder", default="./dataset/train/train", help="Audio folder.")
    parser.add_argument("--keep-ratio", type=float, default=1 / 3, help="Fraction to keep.")
    parser.add_argument("--languages", nargs="+", default=["de", "en", "es"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true", help="Preview without deleting.")
    return parser.parse_args()


def main() -> None:
    cli_args = parse_args()
    for idx, lang in enumerate(cli_args.languages):
        lang_seed = None if cli_args.seed is None else cli_args.seed + idx
        find_and_delete_files(
            language=lang,
            folder_path=cli_args.folder,
            keep_ratio=cli_args.keep_ratio,
            dry_run=cli_args.dry_run,
            seed=lang_seed,
        )


if __name__ == "__main__":
    main()
