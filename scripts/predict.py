"""CLI for predicting spoken language on audio files or evaluating a labeled directory."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from sklearn.metrics import accuracy_score, classification_report

_SRC = str(Path(__file__).resolve().parent.parent / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from spoken_language import infer_language, predict_paths  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict the spoken language of audio file(s) or a directory of audio files."
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help="One or more audio files (.wav, .flac, ...) or directories containing audio files.",
    )
    parser.add_argument("--model", default=None, help="Path to saved .keras model file.")
    parser.add_argument("--meta", default=None, help="Path to saved *_meta.json file.")
    parser.add_argument("--model-dir", default="./models", help="Directory with saved models.")
    parser.add_argument(
        "--mode",
        choices=("tdnn", "conv", "time"),
        default="tdnn",
        help="Model mode when --model is omitted (default: tdnn).",
    )
    parser.add_argument(
        "--hop-ratio",
        type=float,
        default=0.5,
        help="Sliding window hop ratio relative to window length (default: 0.5).",
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Infer ground-truth labels from filename prefixes (en_/de_/es_) and print accuracy report.",
    )
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")
    return parser.parse_args()


def main() -> None:
    cli_args = parse_args()
    results = predict_paths(
        inputs=cli_args.inputs,
        model_path=cli_args.model,
        meta_path=cli_args.meta,
        model_dir=cli_args.model_dir,
        mode=cli_args.mode,
        hop_ratio=cli_args.hop_ratio,
    )

    if cli_args.as_json:
        print(json.dumps(results, indent=2))
        return

    if cli_args.evaluate:
        y_true = [infer_language(r["file"]) for r in results]
        y_pred = [r["predicted_language"] for r in results]
        valid = [(t, p) for t, p in zip(y_true, y_pred) if t != "Unknown"]
        if not valid:
            raise ValueError("No files with recognizable language prefixes (en_/de_/es_) found.")
        vt, vp = zip(*valid)
        acc = accuracy_score(vt, vp)
        print(f"Evaluated {len(valid)} clips | Clip-Level Accuracy: {acc * 100:.2f}%\n")
        print(classification_report(vt, vp, zero_division=0))
        return

    for res in results:
        probs_str = ", ".join(
            f"{lang}: {prob * 100:.1f}%"
            for lang, prob in sorted(
                res["probabilities"].items(), key=lambda kv: kv[1], reverse=True
            )
        )
        print(
            f"{Path(res['file']).name:<60} -> {res['predicted_language']:<8} "
            f"({res['confidence'] * 100:.1f}%) | [{probs_str}]"
        )


if __name__ == "__main__":
    main()
