# Spoken Language Detection

[![CI](https://github.com/CapnSpek/SpokenLanguageDetection/actions/workflows/ci.yml/badge.svg)](https://github.com/CapnSpek/SpokenLanguageDetection/actions/workflows/ci.yml)
[![Python 3.10–3.12](https://img.shields.io/badge/python-3.10%E2%80%933.12-blue.svg)](https://www.python.org/downloads/)
[![TensorFlow / Keras](https://img.shields.io/badge/TensorFlow-2.16%2B-orange.svg)](https://www.tensorflow.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

End-to-end deep learning system for **Spoken Language Identification** across **English (`en`)**, **German (`de`)**, and **Spanish (`es`)**, trained from scratch on the [Kaggle Spoken Language Identification](https://www.kaggle.com/datasets/toponowicz/spoken-language-identification) benchmark (73,080 training clips; 540 official held-out test clips).

---

## Key Results & Speaker-Generalization Study

A critical property of the Kaggle Spoken Language Identification dataset is its speaker structure:

- **Training split:** 73,080 clips (10s each, 203 hours) derived from **84 unique speakers** (28 per language × 30 clean fragments × 29 clean/noise/pitch/speed augmentations).
- **Official test split:** 540 clean clips from **6 completely unseen speakers** (1 female + 1 male per language, zero speaker overlap with training).

Naive file-level train/val splits leak speakers across splits and inflate validation metrics, while raw short-window MFCCs with dense flattening memorize speaker voice/microphone signatures rather than language phonetics.

Switching to **speaker-disjoint `StratifiedGroupKFold`**, **clip-level Cepstral Mean & Variance Normalization (CMVN)** on **20 MFCC + Δ + ΔΔ (60 dims)**, **5-second context windows**, and a compact **Residual Dilated 1D TDNN with x-vector statistical pooling** (`~329K` parameters) increased unseen-speaker test accuracy by **+50.7 percentage points**:

| Model & Feature Pipeline | Parameters | Unseen-Speaker Val Window Acc *(17 speakers)* | Unseen-Speaker Val Clip Acc *(510 clips, 17 speakers)* | Official Kaggle Test Clip Acc *(540 clips, 6 unseen speakers)* |
| --- | ---: | ---: | ---: | ---: |
| 2D CNN baseline (`conv`, 0.5s raw 13-MFCC) | 695,555 | 41.90% | — | 47.78% (`258 / 540`) |
| 1D Dilated TDNN v1 (5.0s CMVN MFCC+Δ+ΔΔ, StatsPool) | 279,299 | 79.87% | 83.92% | — |
| **Residual Dilated TDNN (`tdnn`, +SpecAugment, AdamW, L2)** | **328,963** | **87.78%** | **89.02%** (`454 / 510`) | **98.52%** (`532 / 540`) |

### Official Test Set Per-Language & Per-Speaker Performance (`540` unseen clips)

| Language | Precision | Recall | F1-Score | Female Speaker Acc (90 clips) | Male Speaker Acc (90 clips) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **English** | 1.00 | 0.97 | 0.98 | 100.0% | 93.3% |
| **German** | 0.99 | 0.99 | 0.99 | 97.8% | 100.0% |
| **Spanish** | 0.97 | 1.00 | 0.98 | 100.0% | 100.0% |
| **Macro Avg** | **0.99** | **0.99** | **0.99** | **99.3%** | **97.8%** |

### Training Curves & Confusion Matrices

![Training and Unseen-Speaker Validation Curves](assets/training_curves.png)

<p align="center">
  <img src="assets/val_confusion_matrix.png" alt="Validation Confusion Matrix (17 Unseen Speakers)" width="48%" />
  <img src="assets/test_confusion_matrix.png" alt="Official Kaggle Test Confusion Matrix (540 Unseen Clips)" width="48%" />
</p>

---

## Model Architecture (`ResTDNN`)

```mermaid
flowchart LR
    A["Raw Audio (.flac / .wav)\n16 kHz Mono"] --> B["64-Mel → 20 MFCC + Δ + ΔΔ\nPer-Clip CMVN (250 × 60)"]
    B --> C["GaussianNoise (0.05)\n+ SpecAugment1D"]
    C --> D["Conv1D(128, k=5)\n+ BN + ReLU"]
    D --> E["Residual Dilated Block\nConv1D(128, d=2) + SpatialDropout\n+ Conv1D(128, d=3) + Skip"]
    E --> F["MaxPool1D(2) → Conv1D(192, d=2)\n→ Conv1D(256, k=1)"]
    F --> G["StatsPool1D\n(Temporal Mean ⊕ Std → 512)"]
    G --> H["Dropout(0.5) → Dense(128)\n→ Dropout(0.3) → Softmax(3)"]
```

- **Why Per-Clip CMVN?** Subtracting each clip's per-coefficient temporal mean and dividing by its temporal standard deviation cancels static speaker vocal-tract coloration and microphone channel offsets, preserving temporal phonetic transitions.
- **Why X-Vector Statistical Pooling (`StatsPool1D`)?** Pooling both mean and standard deviation across time makes the classifier time-shift invariant, captures phonetic variability across multi-word windows, and eliminates the 590K-parameter `Flatten → Dense` speaker-memorization bottleneck.
- **Three selectable architectures:** `--mode tdnn` (default Residual Dilated TDNN), `--mode conv` (4-layer 2D CNN), and `--mode time` (2-layer LSTM + `TimeDistributed` RNN).

---

## Repository Structure

```text
SpokenLanguageDetection/
├── src/spoken_language/            # Core installable Python package
│   ├── config.py                   # Config dataclass, JSON persistence, language mapping
│   ├── audio.py                    # Audio loading/resampling, silence envelope, CMVN MFCC+Δ+ΔΔ
│   ├── models.py                   # ResTDNN (SpecAugment1D, StatsPool1D), 2D CNN, LSTM
│   ├── data.py                     # Speaker-disjoint StratifiedGroupKFold & parallel extraction
│   └── inference.py                # Sliding-window clip-level inference
├── scripts/                        # CLI entrypoints
│   ├── train.py                    # Training & speaker-disjoint validation (`sld-train`)
│   ├── predict.py                  # Clip inference & labeled directory evaluation (`sld-predict`)
│   ├── visualize.py                # Waveforms, FFT, filterbanks & MFCCs EDA (`sld-visualize`)
│   └── create_csv.py               # Parallel metadata CSV generator
├── notebooks/
│   └── spoken_language_detection.ipynb  # Full walkthrough notebook with embedded plots & results
├── tests/
│   ├── test_pipeline.py            # Automated pytest suite (all scripts + tdnn/conv/time modes)
│   └── test_web.py                 # FastAPI, PWA & WebSocket streaming tests
├── web/                            # Real-time live-mic PWA (FastAPI WebSockets + 60 fps canvas UI + Dockerfile)
├── assets/                         # Evaluation figures rendered in this README
├── small_dataset/                  # Bundled 3-language sample clips + data.csv for instant setup
├── dataset/                        # Directory scaffold for the full Kaggle dataset
├── pyproject.toml                  # Package config, CLI scripts & pytest settings
└── requirements.txt
```

---

## Quick Start

### 1. Install

Requires Python 3.10–3.12.

```bash
git clone https://github.com/CapnSpek/SpokenLanguageDetection.git
cd SpokenLanguageDetection
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-deps
```

### 2. Run Immediately on the Bundled `small_dataset/`

All commands work out of the box using `small_dataset/` when the full Kaggle dataset is not present:

```bash
# Train the Residual Dilated TDNN (or pass --mode conv / --mode time)
sld-train --mode tdnn --epochs 15

# Predict spoken language on audio files or a folder
sld-predict small_dataset/

# Export exploratory audio feature plots (waveforms, FFT, log filterbank, MFCCs)
sld-visualize --output-dir outputs/plots --no-show

# Run the automated test suite
pytest -v

# Launch the live real-time microphone PWA (http://localhost:8000)
pip install -e ".[web]"
uvicorn web.backend.app:app --host 0.0.0.0 --port 8000
```

### 3. Reproduce Full Kaggle Dataset Results

1. Download and extract [Kaggle – Spoken Language Identification](https://www.kaggle.com/datasets/toponowicz/spoken-language-identification) into `dataset/` so FLAC clips reside in `dataset/train/train/` (73,080 files) and `dataset/test/test/` (540 files).
   *(No FLAC → WAV conversion is needed — the pipeline decodes `.flac` natively via `soundfile`.)*
2. Generate the training metadata CSV with exact audio durations:
   ```bash
   python scripts/create_csv.py --folder ./dataset/train/train --output file_language.csv
   ```
3. Train the Residual Dilated TDNN with speaker-disjoint validation:
   ```bash
   sld-train --mode tdnn --epochs 20
   ```
4. Evaluate clip-level accuracy on all 540 unseen official Kaggle test clips:
   ```bash
   sld-predict dataset/test/test/ --evaluate
   ```
5. Or explore the complete end-to-end walkthrough in [`notebooks/spoken_language_detection.ipynb`](notebooks/spoken_language_detection.ipynb).

---

## Limitations & Future Work

- **Accent & Domain Shift:** Although the ResTDNN achieves **98.5%** on unseen LibriVox speakers from the Kaggle test split, the training set contains only **28 speakers per language** (predominantly native US/UK/European audiobook narrators recorded in quiet environments). On out-of-distribution accents (e.g., non-native or Indian English) or reverberant laptop microphones, accuracy degrades and the model can confuse English with German/Spanish.
- **Next Steps:**
  - Train on large multi-accent corpora such as **Mozilla Common Voice** or **Google FLEURS** (thousands of diverse speakers and microphones).
  - Add **Room Impulse Response (RIR)** reverberation and real background-noise augmentation during training.
  - Extend beyond 3 languages and calibrate confidence via temperature scaling for more reliable open-set `Unknown` rejection.

---

## License

MIT License — see [LICENSE](LICENSE).
