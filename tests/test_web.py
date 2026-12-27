"""Tests for the FastAPI WebSocket streaming backend and PWA static serving."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

import spoken_language as sl
from web.backend.app import create_app
from web.backend.stream_buffer import AudioRingBuffer

REPO_ROOT = Path(__file__).resolve().parent.parent


class _StubPredictor:
    """Lightweight deterministic predictor so CI tests don't require committed model weights."""

    def __init__(self, probs: list[float]) -> None:
        self.config = sl.Config(mode="tdnn", rate=16000, window_sec=5.0, classes=["English", "German", "Spanish"])
        self.default_threshold = 0.65
        self._probs = np.asarray(probs, dtype=np.float32)

    @property
    def sample_rate(self) -> int:
        return self.config.rate

    @property
    def window_sec(self) -> float:
        return self.config.window_sec

    @property
    def classes(self) -> list[str]:
        return list(self.config.classes)

    def predict_stream(self, signal: np.ndarray, prev_probs=None, threshold=None):
        thresh = self.default_threshold if threshold is None else float(threshold)
        probs = self._probs / float(np.sum(self._probs))
        top_idx = int(np.argmax(probs))
        top_conf = float(probs[top_idx])
        top_lang = self.classes[top_idx]
        confident = top_conf >= thresh
        return (
            {
                "status": "predicted" if confident else "unknown",
                "language": top_lang if confident else "Unknown",
                "top_candidate": top_lang,
                "confidence": round(top_conf, 4),
                "threshold": round(thresh, 2),
                "probabilities": {c: round(float(p), 4) for c, p in zip(self.classes, probs)},
            },
            probs,
        )


def test_ring_buffer_rolling_and_rms() -> None:
    buf = AudioRingBuffer(sample_rate=100, max_seconds=1.0)  # capacity = 100
    buf.append(np.full(60, 0.2, dtype=np.float32))
    assert buf.buffered_seconds == 0.6
    buf.append(np.full(80, 0.5, dtype=np.float32))
    assert buf.buffered_seconds == 1.0
    audio = buf.get_audio()
    assert len(audio) == 100
    assert np.allclose(audio[:20], 0.2)
    assert np.allclose(audio[20:], 0.5)
    assert abs(buf.recent_rms(0.5) - 0.5) < 1e-4


def test_health_and_pwa_assets() -> None:
    app = create_app(predictor=_StubPredictor([0.85, 0.10, 0.05]))
    with TestClient(app) as client:
        res = client.get("/api/health")
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "ok"
        assert body["classes"] == ["English", "German", "Spanish"]

        assert client.get("/").status_code == 200
        manifest = client.get("/manifest.webmanifest")
        assert manifest.status_code == 200
        assert manifest.json()["display"] == "standalone"

        sw = client.get("/sw.js")
        assert sw.status_code == 200
        assert sw.headers.get("service-worker-allowed") == "/"


def test_websocket_silence_unknown_and_confident_prediction() -> None:
    # 1. Confident prediction (>= 0.65)
    app = create_app(predictor=_StubPredictor([0.08, 0.87, 0.05]))
    with TestClient(app) as client:
        with client.websocket_connect("/ws/detect") as ws:
            ready = ws.receive_json()
            assert ready["status"] == "ready"

            # Send 0.6s of silence -> should report "silence" / "Unknown"
            silent = np.zeros(int(16000 * 0.6), dtype="<f4")
            ws.send_bytes(silent.tobytes())
            msg = ws.receive_json()
            assert msg["status"] == "silence"
            assert msg["language"] == "Unknown"

            # Send 2.0s of active audio -> should predict "German"
            t = np.linspace(0, 2.0, int(16000 * 2.0), dtype="<f4")
            tone = (0.25 * np.sin(2 * np.pi * 440 * t)).astype("<f4")
            ws.send_bytes(tone.tobytes())
            pred = ws.receive_json()
            assert pred["status"] == "predicted"
            assert pred["language"] == "German"
            assert pred["confidence"] >= 0.85

            # Raise threshold to 0.92 via control frame -> should flip to "Unknown"
            ws.send_json({"type": "config", "threshold": 0.92})
            ws.send_bytes(tone[: int(16000 * 0.6)].tobytes())
            low = ws.receive_json()
            assert low["status"] == "unknown"
            assert low["language"] == "Unknown"
