"""Tests for the FastAPI WebSocket streaming backend, adaptive VAD, and PWA serving."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

import spoken_language as sl
from web.backend.app import create_app
from web.backend.stream_buffer import AudioRingBuffer, VoiceActivityDetector

REPO_ROOT = Path(__file__).resolve().parent.parent


class _StubPredictor:
    """Lightweight deterministic predictor that also counts how many times inference ran."""

    def __init__(self, probs: list[float]) -> None:
        self.config = sl.Config(mode="tdnn", rate=16000, window_sec=5.0, classes=["English", "German", "Spanish"])
        self.default_threshold = 0.65
        self._probs = np.asarray(probs, dtype=np.float32)
        self.call_count = 0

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
        self.call_count += 1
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


def _speech_like_wave(seconds: float, sr: int = 16000) -> np.ndarray:
    t = np.linspace(0, seconds, int(sr * seconds), endpoint=False, dtype="<f4")
    return (0.20 * np.sin(2 * np.pi * 320 * t) + 0.12 * np.sin(2 * np.pi * 1100 * t)).astype("<f4")


def test_ring_buffer_rolling_and_rms() -> None:
    buf = AudioRingBuffer(sample_rate=100, max_seconds=1.0)
    buf.append(np.full(60, 0.2, dtype=np.float32))
    assert buf.buffered_seconds == 0.6
    buf.append(np.full(80, 0.5, dtype=np.float32))
    assert buf.buffered_seconds == 1.0
    audio = buf.get_audio()
    assert len(audio) == 100
    assert np.allclose(audio[:20], 0.2)
    assert np.allclose(audio[20:], 0.5)
    assert abs(buf.recent_rms(0.5) - 0.5) < 1e-4


def test_vad_speech_silence_hangover_and_new_utterance() -> None:
    vad = VoiceActivityDetector(sample_rate=16000, min_rms=0.012, hangover_sec=0.35, new_utterance_pause_sec=1.5)
    silent = np.zeros(4000, dtype=np.float32)  # 0.25s
    speech = _speech_like_wave(0.25)

    # Initial silence -> not speech
    is_sp, is_new, _ = vad.process_chunk(silent)
    assert not is_sp and not is_new

    # Active speech -> speech
    is_sp, is_new, _ = vad.process_chunk(speech)
    assert is_sp and not is_new

    # Brief 0.25s pause -> stays active via hangover
    is_sp, _, _ = vad.process_chunk(silent)
    assert is_sp

    # Extended silence (2.0s) -> leaves hangover & crosses new-utterance pause threshold
    for _ in range(8):
        is_sp, _, _ = vad.process_chunk(silent)
    assert not is_sp

    # Resuming speech after long pause -> flagged as new utterance
    is_sp, is_new, _ = vad.process_chunk(speech)
    assert is_sp and is_new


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


def test_websocket_skips_inference_on_silence_and_holds_last_result() -> None:
    stub = _StubPredictor([0.08, 0.87, 0.05])
    app = create_app(predictor=stub)
    with TestClient(app) as client:
        with client.websocket_connect("/ws/detect") as ws:
            ready = ws.receive_json()
            assert ready["status"] == "ready"

            # Initial silence: must NOT run inference and should report "waiting"
            silent = np.zeros(int(16000 * 0.5), dtype="<f4")
            ws.send_bytes(silent.tobytes())
            waiting = ws.receive_json()
            assert waiting["status"] == "waiting"
            assert stub.call_count == 0

            # Active speech (2.0s): runs inference and predicts German
            tone = _speech_like_wave(2.0)
            ws.send_bytes(tone.tobytes())
            pred = ws.receive_json()
            assert pred["status"] == "predicted"
            assert pred["language"] == "German"
            assert pred["confidence"] >= 0.85
            calls_after_speech = stub.call_count
            assert calls_after_speech == 1

            # Silence after speech (past 0.35s hangover): enters silent hold and
            # stops running inference while preserving the last prediction ("German")!
            short_silent = np.zeros(int(16000 * 0.25), dtype="<f4")
            ws.send_bytes(short_silent.tobytes())  # 0.25s hangover tail (< 0.5s infer step)
            ws.send_bytes(short_silent.tobytes())  # hangover expires -> enters silent hold
            held = ws.receive_json()
            assert held["status"] == "holding"
            assert held["language"] == "German"
            assert held["confidence"] >= 0.85
            assert stub.call_count == calls_after_speech

            # Several more silent chunks must trigger ZERO additional inferences
            for _ in range(4):
                ws.send_bytes(short_silent.tobytes())
            assert stub.call_count == calls_after_speech

            # Raise confidence threshold -> active speech now flips cleanly to "Unknown"
            ws.send_json({"type": "config", "threshold": 0.92})
            ws.send_bytes(_speech_like_wave(0.6).tobytes())
            low = ws.receive_json()
            assert low["status"] == "unknown"
            assert low["language"] == "Unknown"


def test_websocket_switch_hysteresis_prevents_single_tick_flip() -> None:
    stub = _StubPredictor([0.85, 0.10, 0.05])  # Starts English
    app = create_app(predictor=stub)
    with TestClient(app) as client:
        with client.websocket_connect("/ws/detect") as ws:
            _ = ws.receive_json()  # ready
            ws.send_bytes(_speech_like_wave(2.2).tobytes())
            first = ws.receive_json()
            assert first["language"] == "English"

            # Suddenly flip raw predictor to German: tick 1 must STILL hold English!
            stub._probs = np.asarray([0.05, 0.90, 0.05], dtype=np.float32)
            ws.send_bytes(_speech_like_wave(0.6).tobytes())
            tick1 = ws.receive_json()
            assert tick1["language"] == "English"

            # Tick 2 confirming German -> now switches cleanly to German!
            ws.send_bytes(_speech_like_wave(0.6).tobytes())
            tick2 = ws.receive_json()
            assert tick2["language"] == "German"
