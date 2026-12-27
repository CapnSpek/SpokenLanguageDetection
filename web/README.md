# Spoken Language Detection — Live Web App & PWA

Single-page, installable Progressive Web App (PWA) for real-time microphone spoken language identification (`English`, `German`, `Spanish`, or `Unknown` when uncertain).

## Architecture

```text
web/
├── backend/
│   ├── app.py            # FastAPI server: /ws/detect WebSocket, /api/health, PWA static hosting
│   ├── stream_buffer.py  # Per-connection 5s 16 kHz rolling ring buffer + RMS silence gate
│   └── predictor.py      # Loads trained ResTDNN once, runs CMVN MFCC+Δ+ΔΔ + EMA + Unknown gate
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
| `SLD_SILENCE_RMS` | `0.008` | RMS energy floor for silence detection |
| `SLD_CORS_ORIGINS` | `*` | Comma-separated allowed CORS origins |
