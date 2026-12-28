"""FastAPI application serving the real-time WebSocket API and installable PWA."""

from __future__ import annotations

import asyncio
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from web.backend.predictor import StreamingLanguagePredictor
from web.backend.stream_buffer import AudioRingBuffer, VoiceActivityDetector

WEB_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = WEB_ROOT / "frontend"

DEFAULT_THRESHOLD = float(os.getenv("SLD_CONFIDENCE_THRESHOLD", "0.65"))
MIN_SPEECH_SEC = float(os.getenv("SLD_MIN_SPEECH_SEC", "2.0"))
INFER_STEP_SEC = float(os.getenv("SLD_INFER_STEP_SEC", "0.5"))
SILENCE_RMS_THRESHOLD = float(os.getenv("SLD_SILENCE_RMS", "0.012"))
NEW_UTTERANCE_PAUSE_SEC = float(os.getenv("SLD_NEW_UTTERANCE_PAUSE_SEC", "2.5"))
SWITCH_CONFIRM_TICKS = int(os.getenv("SLD_SWITCH_CONFIRM_TICKS", "2"))


def create_app(predictor: Optional[StreamingLanguagePredictor] = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    state: dict[str, Optional[StreamingLanguagePredictor]] = {"predictor": predictor}

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if state["predictor"] is None:
            state["predictor"] = StreamingLanguagePredictor(
                default_threshold=DEFAULT_THRESHOLD
            )
        yield

    app = FastAPI(
        title="Spoken Language Detection — Live PWA",
        version="1.0.0",
        lifespan=lifespan,
    )

    cors_origins = [
        origin.strip()
        for origin in os.getenv("SLD_CORS_ORIGINS", "*").split(",")
        if origin.strip()
    ]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    async def health() -> JSONResponse:
        pred = state["predictor"]
        if pred is None:
            return JSONResponse({"status": "loading", "model_loaded": False}, status_code=503)
        return JSONResponse(
            {
                "status": "ok",
                "model_loaded": True,
                "mode": pred.config.mode,
                "classes": pred.classes,
                "sample_rate": pred.sample_rate,
                "window_sec": pred.window_sec,
                "default_threshold": pred.default_threshold,
            }
        )

    @app.websocket("/ws/detect")
    async def ws_detect(websocket: WebSocket) -> None:
        await websocket.accept()
        pred = state["predictor"]
        if pred is None:
            await websocket.send_json({"status": "error", "message": "Model is still loading."})
            await websocket.close(code=1013)
            return

        ring = AudioRingBuffer(sample_rate=pred.sample_rate, max_seconds=pred.window_sec)
        vad = VoiceActivityDetector(
            sample_rate=pred.sample_rate,
            min_rms=SILENCE_RMS_THRESHOLD,
            new_utterance_pause_sec=NEW_UTTERANCE_PAUSE_SEC,
        )
        infer_step_samples = max(1, int(round(pred.sample_rate * INFER_STEP_SEC)))
        threshold = pred.default_threshold
        ema_probs: Optional[np.ndarray] = None
        last_result: Optional[dict] = None
        displayed_language: Optional[str] = None
        pending_language: Optional[str] = None
        pending_ticks = 0
        sent_holding = False

        await websocket.send_json(
            {
                "status": "ready",
                "speaking": False,
                "language": "Listening",
                "confidence": 0.0,
                "threshold": threshold,
                "sample_rate": pred.sample_rate,
                "classes": pred.classes,
                "probabilities": {c: 0.0 for c in pred.classes},
            }
        )

        try:
            while True:
                msg = await websocket.receive()
                if msg.get("type") == "websocket.disconnect":
                    break

                # Control messages (JSON text)
                if msg.get("text") is not None:
                    try:
                        cmd = json.loads(msg["text"])
                    except json.JSONDecodeError:
                        continue
                    cmd_type = cmd.get("type")
                    if cmd_type == "reset":
                        ring.clear()
                        vad.reset()
                        ema_probs = None
                        last_result = None
                        displayed_language = None
                        pending_language = None
                        pending_ticks = 0
                        sent_holding = False
                        await websocket.send_json(
                            {
                                "status": "ready",
                                "speaking": False,
                                "language": "Listening",
                                "confidence": 0.0,
                                "threshold": threshold,
                                "probabilities": {c: 0.0 for c in pred.classes},
                            }
                        )
                    elif cmd_type == "config" and "threshold" in cmd:
                        threshold = float(np.clip(float(cmd["threshold"]), 0.35, 0.95))
                    continue

                # Audio PCM frames (little-endian float32 @ 16 kHz mono)
                raw_bytes = msg.get("bytes")
                if not raw_bytes:
                    continue

                usable = len(raw_bytes) - (len(raw_bytes) % 4)
                if usable <= 0:
                    continue
                samples = np.frombuffer(raw_bytes[:usable], dtype="<f4")

                is_speech, is_new_utterance, rms = vad.process_chunk(samples)

                if not is_speech:
                    # Do NOT append silence or run model inference while silent.
                    # Hold the last prediction on screen instead of wiping it to Unknown.
                    if not sent_holding:
                        sent_holding = True
                        if last_result is not None:
                            held = dict(last_result)
                            held["status"] = "holding"
                            held["speaking"] = False
                            held["rms"] = round(rms, 4)
                            await websocket.send_json(held)
                        else:
                            await websocket.send_json(
                                {
                                    "status": "waiting",
                                    "speaking": False,
                                    "language": "Listening",
                                    "confidence": 0.0,
                                    "threshold": round(threshold, 2),
                                    "buffered_sec": round(ring.buffered_seconds, 2),
                                    "rms": round(rms, 4),
                                    "probabilities": {c: 0.0 for c in pred.classes},
                                }
                            )
                    continue

                # Active speech detected
                sent_holding = False
                if is_new_utterance:
                    ring.clear()
                    ema_probs = None
                    pending_language = None
                    pending_ticks = 0

                ring.append(samples)

                if ring.samples_since_infer < infer_step_samples:
                    continue
                ring.mark_inferred()

                buffered = round(ring.buffered_seconds, 2)
                if ring.buffered_seconds < MIN_SPEECH_SEC:
                    if last_result is not None:
                        held = dict(last_result)
                        held["status"] = "buffering_next"
                        held["speaking"] = True
                        held["buffered_sec"] = buffered
                        held["rms"] = round(rms, 4)
                        await websocket.send_json(held)
                    else:
                        await websocket.send_json(
                            {
                                "status": "buffering",
                                "speaking": True,
                                "language": "Listening",
                                "confidence": 0.0,
                                "threshold": round(threshold, 2),
                                "buffered_sec": buffered,
                                "rms": round(rms, 4),
                                "probabilities": {c: 0.0 for c in pred.classes},
                            }
                        )
                    continue

                audio_snapshot = ring.get_audio()
                payload, ema_probs = await asyncio.to_thread(
                    pred.predict_stream,
                    audio_snapshot,
                    ema_probs,
                    threshold,
                )

                # Hysteresis: require SWITCH_CONFIRM_TICKS consecutive ticks before flipping
                # from one confident language to another (prevents jumpy mid-sentence flips).
                candidate_lang = payload["language"]
                if (
                    displayed_language is not None
                    and displayed_language != "Unknown"
                    and candidate_lang != displayed_language
                    and candidate_lang != "Unknown"
                ):
                    if candidate_lang == pending_language:
                        pending_ticks += 1
                    else:
                        pending_language = candidate_lang
                        pending_ticks = 1

                    if pending_ticks < SWITCH_CONFIRM_TICKS:
                        payload["language"] = displayed_language
                        payload["confidence"] = payload["probabilities"].get(
                            displayed_language, payload["confidence"]
                        )
                        payload["status"] = "predicted"
                    else:
                        displayed_language = candidate_lang
                        pending_language = None
                        pending_ticks = 0
                else:
                    displayed_language = candidate_lang
                    pending_language = None
                    pending_ticks = 0

                payload["speaking"] = True
                payload["buffered_sec"] = buffered
                payload["rms"] = round(rms, 4)
                last_result = dict(payload)
                await websocket.send_json(payload)

        except WebSocketDisconnect:
            return

    # Serve PWA manifest & service worker from root scope
    @app.get("/manifest.webmanifest")
    async def manifest():
        return FileResponse(
            FRONTEND_DIR / "manifest.webmanifest",
            media_type="application/manifest+json",
        )

    @app.get("/sw.js")
    async def service_worker():
        return FileResponse(
            FRONTEND_DIR / "sw.js",
            media_type="application/javascript",
            headers={"Service-Worker-Allowed": "/", "Cache-Control": "no-cache"},
        )

    @app.get("/")
    async def index():
        return FileResponse(FRONTEND_DIR / "index.html", media_type="text/html")

    if FRONTEND_DIR.is_dir():
        app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("web.backend.app:app", host=host, port=port, reload=False)
