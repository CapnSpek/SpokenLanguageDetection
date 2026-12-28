"""Rolling 16 kHz mono PCM ring buffer and adaptive Voice Activity Detector (VAD)."""

from __future__ import annotations

import numpy as np


class AudioRingBuffer:
    """Fixed-capacity chronological audio buffer for streaming speech inference."""

    def __init__(self, sample_rate: int = 16000, max_seconds: float = 5.0) -> None:
        self.sample_rate = int(sample_rate)
        self.max_seconds = float(max_seconds)
        self.capacity = max(1, int(round(self.sample_rate * self.max_seconds)))
        self._buf = np.zeros(self.capacity, dtype=np.float32)
        self._length = 0
        self._samples_since_infer = 0

    @property
    def buffered_seconds(self) -> float:
        return self._length / float(self.sample_rate)

    @property
    def samples_since_infer(self) -> int:
        return self._samples_since_infer

    def mark_inferred(self) -> None:
        self._samples_since_infer = 0

    def clear(self) -> None:
        self._buf.fill(0.0)
        self._length = 0
        self._samples_since_infer = 0

    def append(self, chunk: np.ndarray) -> float:
        """Append 1D float32 PCM samples and return the chunk's RMS energy."""
        arr = np.asarray(chunk, dtype=np.float32).ravel()
        if arr.size == 0:
            return 0.0

        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
        arr = np.clip(arr, -1.0, 1.0)
        n = arr.size
        self._samples_since_infer += n

        if n >= self.capacity:
            self._buf[:] = arr[-self.capacity :]
            self._length = self.capacity
        elif self._length + n <= self.capacity:
            self._buf[self._length : self._length + n] = arr
            self._length += n
        else:
            overflow = (self._length + n) - self.capacity
            self._buf[: self._length - overflow] = self._buf[overflow : self._length]
            self._buf[self._length - overflow :] = arr
            self._length = self.capacity

        return float(np.sqrt(np.mean(np.square(arr))))

    def get_audio(self) -> np.ndarray:
        """Return a contiguous copy of currently buffered audio in chronological order."""
        return self._buf[: self._length].copy()

    def recent_rms(self, window_sec: float = 0.6) -> float:
        """Compute RMS loudness over the most recent ``window_sec`` seconds."""
        if self._length == 0:
            return 0.0
        n = min(self._length, max(1, int(round(self.sample_rate * window_sec))))
        recent = self._buf[self._length - n : self._length]
        return float(np.sqrt(np.mean(np.square(recent))))


class VoiceActivityDetector:
    """Adaptive energy + zero-crossing-rate VAD with speech hangover and pause tracking.

    Adapts to ambient room noise so quiet rooms and noisy laptops both trigger
    cleanly without extra binary dependencies.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        min_rms: float = 0.012,
        snr_ratio: float = 2.2,
        hangover_sec: float = 0.35,
        new_utterance_pause_sec: float = 1.5,
        min_zcr: float = 0.005,
        max_zcr: float = 0.45,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.min_rms = float(min_rms)
        self.snr_ratio = float(snr_ratio)
        self.hangover_sec = float(hangover_sec)
        self.new_utterance_pause_sec = float(new_utterance_pause_sec)
        self.min_zcr = float(min_zcr)
        self.max_zcr = float(max_zcr)

        self._noise_floor = min_rms * 0.5
        self._hangover_remaining = 0.0
        self._silence_sec = 0.0
        self._was_speaking = False

    def reset(self) -> None:
        self._noise_floor = self.min_rms * 0.5
        self._hangover_remaining = 0.0
        self._silence_sec = 0.0
        self._was_speaking = False

    def process_chunk(self, chunk: np.ndarray) -> tuple[bool, bool, float]:
        """Classify a PCM chunk as speech vs. silence.

        Returns ``(is_speech, is_new_utterance, rms)`` where:
        - ``is_speech`` is True during active speech or the brief hangover tail.
        - ``is_new_utterance`` is True when speech resumes after a pause >= ``new_utterance_pause_sec``.
        - ``rms`` is the chunk's RMS amplitude.
        """
        arr = np.asarray(chunk, dtype=np.float32).ravel()
        if arr.size == 0:
            return False, False, 0.0

        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
        duration = arr.size / float(self.sample_rate)
        rms = float(np.sqrt(np.mean(np.square(arr))))

        # Zero-crossing rate helps reject pure DC hum (very low ZCR) and harsh hiss/static (very high ZCR)
        if arr.size > 1:
            zcr = float(np.mean(arr[:-1] * arr[1:] < 0.0))
        else:
            zcr = 0.0

        adaptive_thresh = max(self.min_rms, self._noise_floor * self.snr_ratio)
        speech_like = (rms >= adaptive_thresh) and (self.min_zcr <= zcr <= self.max_zcr)

        is_new_utterance = False
        if speech_like:
            if not self._was_speaking and self._silence_sec >= self.new_utterance_pause_sec:
                is_new_utterance = True
            self._hangover_remaining = self.hangover_sec
            self._silence_sec = 0.0
            self._was_speaking = True
            return True, is_new_utterance, rms

        # Update ambient noise floor slowly during non-speech frames
        if rms < adaptive_thresh:
            alpha = 0.08 if rms > self._noise_floor else 0.15
            self._noise_floor = float(
                np.clip(
                    (1.0 - alpha) * self._noise_floor + alpha * rms,
                    self.min_rms * 0.2,
                    self.min_rms * 2.5,
                )
            )

        if self._hangover_remaining > 0.0:
            self._hangover_remaining = max(0.0, self._hangover_remaining - duration)
            if self._hangover_remaining > 0.0:
                return True, False, rms

        self._silence_sec += duration
        self._was_speaking = False
        return False, False, rms
