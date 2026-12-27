"""Automated test suite covering the spoken_language package, CLI scripts, and all 3 model modes."""

from __future__ import annotations

import csv
import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

import spoken_language as sl
from scripts import create_csv, flac_to_wav, reduce_dataset, train, visualize

REPO_ROOT = Path(__file__).resolve().parent.parent
SMALL_DATASET = REPO_ROOT / "small_dataset"
DATA_CSV = SMALL_DATASET / "data.csv"


def _write_sine_audio(path: Path, sr: int = 16000, duration: float = 1.5, freq: float = 440.0) -> None:
    t = np.linspace(0.0, duration, int(sr * duration), endpoint=False, dtype=np.float32)
    wave = 0.25 * np.sin(2.0 * np.pi * freq * t)
    sf.write(str(path), wave, sr)


def test_flac_to_wav_conversion(tmp_path: Path) -> None:
    in_dir = tmp_path / "flac_in"
    out_dir = tmp_path / "wav_out"
    in_dir.mkdir()
    flac_path = in_dir / "en_sample.flac"
    _write_sine_audio(flac_path, sr=22050, duration=1.2)

    counts = flac_to_wav.convert_all_flac_to_wav(
        str(in_dir), str(out_dir), sample_rate=16000, workers=1
    )
    assert counts == {"converted": 1, "skipped": 0, "failed": 0}

    wav_path = out_dir / "en_sample.wav"
    assert wav_path.is_file()
    info = sf.info(str(wav_path))
    assert info.samplerate == 16000
    assert info.channels == 1
    assert abs(info.duration - 1.2) < 0.05

    counts_skip = flac_to_wav.convert_all_flac_to_wav(
        str(in_dir), str(out_dir), sample_rate=16000, workers=1
    )
    assert counts_skip == {"converted": 0, "skipped": 1, "failed": 0}


def test_reduce_dataset_preserves_groups_and_ignores_txt(tmp_path: Path) -> None:
    for i in range(6):
        (tmp_path / f"de_m_rec{i}.fragment1.flac").write_bytes(b"fake")
        (tmp_path / f"de_m_rec{i}.fragment2.flac").write_bytes(b"fake")
    placeholder = tmp_path / "FlacTrainFilesGoHere.txt"
    placeholder.write_text("placeholder", encoding="utf-8")

    planned = reduce_dataset.find_and_delete_files(
        "de", folder_path=str(tmp_path), keep_ratio=1 / 3, dry_run=True, seed=7
    )
    assert len(planned) == 8
    assert len(list(tmp_path.glob("*.flac"))) == 12

    removed = reduce_dataset.find_and_delete_files(
        "de", folder_path=str(tmp_path), keep_ratio=1 / 3, dry_run=False, seed=7
    )
    assert len(removed) == 8
    remaining_flacs = sorted(p.name for p in tmp_path.glob("*.flac"))
    assert len(remaining_flacs) == 4
    assert len({name.split(".")[0] for name in remaining_flacs}) == 2
    assert placeholder.is_file()


def test_create_csv_filters_non_audio_and_computes_real_durations(tmp_path: Path) -> None:
    _write_sine_audio(tmp_path / "en_m_01.wav", sr=16000, duration=2.0)
    _write_sine_audio(tmp_path / "de_f_02.wav", sr=16000, duration=1.5)
    _write_sine_audio(tmp_path / "es_f_03.wav", sr=16000, duration=1.0)
    (tmp_path / "WavTrainFilesGoHere.txt").write_text("ignore me", encoding="utf-8")

    out_csv = tmp_path / "meta.csv"
    written = create_csv.create_csv(str(tmp_path), str(out_csv))
    assert written == 3

    with open(out_csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    assert [r["fname"] for r in rows] == ["de_f_02.wav", "en_m_01.wav", "es_f_03.wav"]
    assert [r["label"] for r in rows] == ["German", "English", "Spanish"]
    assert abs(float(rows[0]["length"]) - 1.5) < 0.05
    assert abs(float(rows[1]["length"]) - 2.0) < 0.05
    assert abs(float(rows[2]["length"]) - 1.0) < 0.05


def test_visualization_script_runs_headless(tmp_path: Path) -> None:
    result = visualize.run_visualization(
        data_dir=str(SMALL_DATASET),
        csv_path=str(DATA_CSV),
        output_dir=str(tmp_path),
        show=False,
    )
    assert result == {"classes": 3, "files": 3}
    for expected in ("class_distribution.png", "time_series.png", "fft.png", "fbank.png", "mfccs.png"):
        assert (tmp_path / expected).is_file()


def test_config_and_feature_extractors_on_short_clip(tmp_path: Path) -> None:
    short_sig = np.zeros(100, dtype=np.float32)

    cfg = sl.Config(mode="conv", window_sec=0.5, norm_method="standard", classes=["English", "German", "Spanish"])
    feat = sl.extract_mfcc_window(short_sig, 16000, cfg)
    assert feat.shape[0] == cfg.nfeat

    cfg_time = sl.Config(mode="time", window_sec=0.5, norm_method="standard", classes=["English", "German", "Spanish"])
    feat_time = sl.extract_mfcc_window(short_sig, 16000, cfg_time)
    assert feat_time.shape[1] == cfg_time.nfeat

    cfg_tdnn = sl.Config(mode="tdnn", window_sec=2.0, norm_method="cmvn", classes=["English", "German", "Spanish"])
    feat_tdnn = sl.extract_clip_mfcc_deltas(short_sig, 16000, cfg_tdnn)
    assert feat_tdnn.shape[1] == 3 * cfg_tdnn.n_mfcc

    normed = sl.fit_normalization(np.stack([feat, feat + 1.0]), cfg)
    assert normed.dtype == np.float32

    meta_path = tmp_path / "meta.json"
    cfg.save(meta_path)
    loaded = sl.Config.load(meta_path)
    assert loaded.classes == cfg.classes
    assert loaded.step == cfg.step
    assert loaded.feat_mean == pytest.approx(cfg.feat_mean)


@pytest.mark.parametrize("mode", ["tdnn", "conv", "time"])
def test_train_and_predict_end_to_end(tmp_path: Path, mode: str) -> None:
    model_dir = tmp_path / f"models_{mode}"
    metrics = train.train_pipeline(
        data_dir=str(SMALL_DATASET),
        csv_path=str(DATA_CSV),
        mode=mode,
        epochs=3,
        batch_size=16,
        n_samples=90,
        window_sec=1.0 if mode == "tdnn" else 0.5,
        model_dir=str(model_dir),
        seed=42,
    )
    assert os.path.isfile(metrics["model_path"])
    assert os.path.isfile(metrics["meta_path"])
    assert metrics["classes"] == ["English", "German", "Spanish"]
    assert 0.0 <= metrics["val_accuracy"] <= 1.0

    preds = sl.predict_paths(
        inputs=[str(SMALL_DATASET)],
        model_dir=str(model_dir),
        mode=mode,
    )
    assert len(preds) == 3
    for pred in preds:
        assert pred["predicted_language"] in metrics["classes"]
        assert 0.0 <= pred["confidence"] <= 1.0
        assert sum(pred["probabilities"].values()) == pytest.approx(1.0, abs=1e-4)
        assert pred["num_windows"] >= 1
