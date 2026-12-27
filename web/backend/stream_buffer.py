"""Rolling 16 kHz mono PCM ring buffer with RMS silence detection."""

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

        # Guard against NaN/Inf from rogue browser audio frames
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
