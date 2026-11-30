"""Polyphonic plucked-string voices for the string-ball game.

The gesture synth is deliberately monophonic: it holds one chord. A ball can
strike several strings within a few milliseconds, so it needs independent
voices with their own decay envelopes. Each voice is a small additive sine
stack; the bank mixes them, and the existing synth chain (filter, reverb,
limiter) still applies to the sum.

No audio device is touched here, so the bank can be rendered and measured in
unit tests.
"""
from __future__ import annotations

import math
import threading

import numpy as np

#: Loudness of one voice at velocity 1.0. Eight simultaneous voices stay
#: below the soft clipper; a single hit is audible without being jarring.
VOICE_GAIN = 0.22


class PluckVoice:
    """One exponentially decaying additive voice."""

    __slots__ = ("sample_rate", "active", "phase", "freq", "amp", "decay",
                 "brightness")

    def __init__(self, sample_rate: int):
        self.sample_rate = int(sample_rate)
        self.active = False
        self.phase = 0.0
        self.freq = 440.0
        self.amp = 0.0
        self.decay = 0.0
        self.brightness = 0.5

    def trigger(self, freq: float, velocity: float, decay_s: float,
                brightness: float = 0.5) -> None:
        self.freq = max(1.0, float(freq))
        self.phase = 0.0
        self.amp = max(0.0, min(1.0, float(velocity))) * VOICE_GAIN
        self.decay = math.exp(-1.0 / (max(0.02, float(decay_s)) * self.sample_rate))
        self.brightness = max(0.0, min(1.0, float(brightness)))
        self.active = self.amp > 0.0

    def render(self, frames: int) -> np.ndarray:
        if not self.active or frames <= 0:
            return np.zeros(max(0, frames), dtype=np.float64)

        inc = self.freq / self.sample_rate
        phase = (self.phase + np.arange(frames, dtype=np.float64) * inc) % 1.0

        b = self.brightness
        wave = (np.sin(2.0 * np.pi * phase)
                + b * 0.60 * np.sin(4.0 * np.pi * phase)
                + b * b * 0.25 * np.sin(6.0 * np.pi * phase))
        wave /= 1.0 + 0.60 * b + 0.25 * b * b

        envelope = self.amp * self.decay ** np.arange(frames, dtype=np.float64)
        out = wave * envelope

        self.phase = (self.phase + frames * inc) % 1.0
        self.amp *= self.decay ** frames
        if self.amp < 1e-4:
            self.active = False
        return out


class PluckBank:
    """A fixed-size pool of voices, mixed into the synth callback."""

    def __init__(self, sample_rate: int, max_voices: int = 8):
        self._voices = [PluckVoice(sample_rate)
                        for _ in range(max(1, int(max_voices)))]
        self._lock = threading.Lock()

    @property
    def max_voices(self) -> int:
        return len(self._voices)

    @property
    def active_count(self) -> int:
        with self._lock:
            return sum(1 for v in self._voices if v.active)

    def trigger(self, freq: float, velocity: float, decay_s: float,
                brightness: float = 0.5) -> None:
        with self._lock:
            free = [v for v in self._voices if not v.active]
            if free:
                voice = free[0]
            else:
                # Steal the quietest voice: the least audible loss.
                voice = min(self._voices, key=lambda v: v.amp)
            voice.trigger(freq, velocity, decay_s, brightness)

    def render(self, frames: int) -> np.ndarray:
        with self._lock:
            if not any(v.active for v in self._voices):
                return np.zeros(max(0, frames), dtype=np.float64)
            out = np.zeros(max(0, frames), dtype=np.float64)
            for voice in self._voices:
                if voice.active:
                    out += voice.render(frames)
            return out

    def clear(self) -> None:
        with self._lock:
            for voice in self._voices:
                voice.active = False
                voice.amp = 0.0
