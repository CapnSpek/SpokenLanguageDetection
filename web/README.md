# Spoken Language Detection — Live Web App & PWA

Single-page, installable Progressive Web App (PWA) for real-time microphone spoken language identification (`English`, `German`, `Spanish`, or `Unknown` when uncertain).

## Architecture

```text
web/
├── backend/
│   ├── app.py            # FastAPI server: /ws/detect WebSocket, /api/health, PWA static hosting, switch hysteresis
│   ├── stream_buffer.py  # 5s 16 kHz rolling ring buffer + adaptive energy/ZCR Voice Activity Detector (VAD)
│   └── predictor.py      # Loads trained ResTDNN once, runs CMVN MFCC+Δ+ΔΔ + gradual EMA + Unknown gate
├── frontend/
│   ├── index.html        # Single-page dark-studio UI
│   ├── styles.css        # Responsive glassmorphic styling & language-reactive aura
│   ├── manifest.webmanifest  # PWA manifest
│   ├── sw.js             # Service worker (app shell caching)
│   ├── icons/            # 192×192 and 512×512 app icons
│   └── js/
│       ├── app.js        # UI state & PWA lifecycle controller
│       ├── audio.js      # Mic permission, 16 kHz mono PCM capture + AnalyserNode
│       ├── visualizer.js # 60 fps layered reactive waveform + frequency bars on <canvas>
│       └── ws_client.js  # Binary PCM WebSocket streamer & JSON prediction handler
└── Dockerfile            # Ready-to-deploy container for Render, Railway, Fly.io, Cloud Run
```

## Streaming Behavior

- **Speech-only inference (Adaptive VAD):** Tracks the room's ambient noise floor alongside RMS energy and zero-crossing rate (with a 0.35s hangover for natural pauses between words). During silence, chunks are not buffered and **zero model inferences run**.
- **Smooth, stable predictions:** Uses gradual exponential moving average smoothing (`ema_alpha = 0.22`) plus **2-tick switch hysteresis** so probability bars glide smoothly and the displayed language does not flicker on a single noisy syllable.
- **Sticky held results:** When you stop speaking (or tap Stop), the last prediction and probability bars remain on screen until you speak again (resuming after a ≥2.5s pause cleanly starts a fresh utterance).
- **Unknown gate:** Active speech whose top smoothed probability stays below the confidence threshold (default `65%`, adjustable live via the slider) displays **`Unknown`**.

## Run Locally

From the repository root (requires a trained model in `models/spoken_language_tdnn.keras` — run `sld-train` first if missing):

```bash
pip install -e ".[web]"
uvicorn web.backend.app:app --host 0.0.0.0 --port 8000
```

Open **http://localhost:8000**, click the mic button, grant microphone permission, and speak.

> Browsers allow `getUserMedia()` and PWA installation on `http://localhost` automatically. For mobile or remote access, deploy behind HTTPS.

## Deploy with Docker (Render / Railway / Fly.io / Cloud Run)

Build from the repository root so `src/`, `web/`, and `models/` are included in the context:

```bash
docker build -f web/Dockerfile -t spoken-language-pwa .
docker run -p 8000:8000 spoken-language-pwa
```

### Environment Variables

| Variable | Default | Description |
| --- | --- | --- |
| `PORT` | `8000` | HTTP/WebSocket listening port |
| `SLD_MODEL_DIR` | `./models` | Directory containing `spoken_language_<mode>.keras` & `_meta.json` |
| `SLD_MODEL_MODE` | `tdnn` | Model architecture (`tdnn`, `conv`, or `time`) |
| `SLD_CONFIDENCE_THRESHOLD` | `0.65` | Below this confidence, predictions display `Unknown` |
| `SLD_SILENCE_RMS` | `0.012` | Base RMS energy floor for adaptive VAD |
| `SLD_MIN_SPEECH_SEC` | `2.0` | Minimum buffered speech before emitting the first prediction |
| `SLD_NEW_UTTERANCE_PAUSE_SEC` | `2.5` | Silence duration after which resuming speech starts a fresh buffer |
| `SLD_SWITCH_CONFIRM_TICKS` | `2` | Consecutive ticks required before flipping to a different language |
| `SLD_CORS_ORIGINS` | `*` | Comma-separated allowed CORS origins |
