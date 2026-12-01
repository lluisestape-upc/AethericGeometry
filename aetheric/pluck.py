"""Polyphonic note voices for the string-ball game.

The gesture synth is deliberately monophonic: it holds one chord. A ball can
strike several strings within a few milliseconds, so it needs independent
voices with their own decay envelopes.

Two note models are provided:

* ``MalletVoice`` (default) — a struck bar, bell or tine. Its sound comes from
  the preset named by ``pluck_model``; ``MALLET_PRESETS`` holds xylophone,
  marimba, vibraphone, kalimba, steel_drum and glockenspiel. Each preset gives
  *inharmonic* mode ratios, per-mode decay, a strike click, and optionally
  detune or vibrato. Strike strength raises both level and brightness, and high
  notes decay faster, as real bars do.
* ``PluckVoice`` (``pluck_model: karplus_strong``) — a Karplus-Strong string:
  filtered noise circulating in a fractional-length delay line through a gentle
  lowpass. High partials die first, so the attack is bright and the tail is
  mellow, and the pitch follows the delay length exactly. The excitation is
  comb-shaped by the pick position, a short pick click supplies the attack, the
  tail is deliberately longer than the struck presets, and a fixed body EQ adds
  the resonances of an acoustic guitar.

The bank mixes the voices, and the existing synth chain (filter, reverb,
limiter) still applies to the sum. No audio device is touched here, so the
bank can be rendered and measured in unit tests.
"""
from __future__ import annotations

import math
import threading
from dataclasses import dataclass

import numpy as np

try:  # scipy gives us a C-speed IIR for the guitar body; optional, as in dsp.py
    from scipy.signal import lfilter as _lfilter  # type: ignore
    _SCIPY = True
except ImportError:  # pragma: no cover - only on installs without scipy
    _SCIPY = False

#: Loudness of one voice at velocity 1.0. Eight simultaneous voices stay
#: below the soft clipper; a single hit is audible without being jarring.
VOICE_GAIN = 0.22

#: The Karplus-Strong loop reads roughly half its peak into the output, so trim
#: it up to sit at the same loudness as the struck presets.
STRING_GAIN = 1.4

#: Loop gain of the delay line per round trip. Kept just below 1 so the string
#: rings for seconds on its own; the audible decay comes from the envelope,
#: which is what the game controls. The averaging filter still makes the high
#: partials die first, which is the part that sounds like a plucked string.
LOOP_FEEDBACK = 0.9995

#: A plucked string keeps ringing after the attack. The game's `pluck_decay`
#: is scaled by this for the string model, so it has an audible tail instead
#: of stopping like a struck bar.
STRING_DECAY_SCALE = 2.0

#: Pick position as a fraction of the string length. Plucking near the bridge
#: (small value) gives a thin, bright tone; near the middle is fuller.
PICK_POSITION = 0.13

#: Length of the pick click added on top of the Karplus-Strong attack.
PICK_CLICK_S = 0.003

#: Length of the noise burst that stands in for the mallet hitting the bar.
MALLET_CLICK_S = 0.004


@dataclass(frozen=True)
class MalletPreset:
    """Mode ratios, levels and strike character of one struck instrument."""

    ratios: tuple[float, ...]
    gains: tuple[float, ...]
    #: Mode decay time relative to the note's decay. The first entry is the
    #: fundamental; later entries fall faster, as real overtones do.
    decay_scales: tuple[float, ...]
    #: Click level as a fraction of the voice amplitude.
    click: float
    #: Click brightness: 0 = dull thud, 1 = sharp tick.
    click_tone: float
    #: Overall sustain relative to `pluck_decay`: 0.5 = staccato, 3 = ringing.
    decay_scale: float = 1.0
    #: Output level trim, so switching instruments does not jump in volume.
    level: float = 1.0
    #: Frequency multiplier per mode; slight detune adds shimmer or beating.
    detune: tuple[float, ...] = ()
    vibrato_hz: float = 0.0
    vibrato_depth: float = 0.0


MALLET_PRESETS = {
    # Bright wooden bar — the classic xylophone. Short, hard, upper modes loud.
    "xylophone": MalletPreset(
        (1.0, 3.0, 6.0, 10.0), (1.0, 0.90, 0.60, 0.30),
        (1.6, 0.50, 0.30, 0.20), click=0.50, click_tone=0.90,
        decay_scale=0.7, level=1.0),
    # Softer wood: quiet overtones, soft strike, long warm fundamental.
    "marimba": MalletPreset(
        (1.0, 4.0, 10.0), (1.0, 0.30, 0.12),
        (3.0, 0.80, 0.40), click=0.10, click_tone=0.25,
        decay_scale=1.4, level=1.1),
    # Metal bar: long sustain, detuned modes, obvious motor tremolo.
    "vibraphone": MalletPreset(
        (1.0, 4.0, 10.0), (1.0, 0.35, 0.15),
        (3.5, 1.00, 0.60), click=0.12, click_tone=0.50,
        decay_scale=2.2, level=0.9,
        detune=(1.0, 1.0010, 0.9985),
        vibrato_hz=5.5, vibrato_depth=0.30),
    # Short tine with a loud, very inharmonic overtone — a sharp "plink".
    "kalimba": MalletPreset(
        (1.0, 5.8, 12.0), (1.0, 0.80, 0.30),
        (1.0, 0.35, 0.20), click=0.65, click_tone=0.95,
        decay_scale=0.5, level=1.0),
    # Handpan-like: near-harmonic modes with audible beating.
    "steel_drum": MalletPreset(
        (1.0, 2.0, 3.0, 4.2), (1.0, 0.45, 0.30, 0.15),
        (2.5, 1.20, 0.80, 0.50), click=0.12, click_tone=0.30,
        decay_scale=1.6, level=1.0,
        detune=(1.0, 1.003, 0.997, 1.004)),
    # Free-free metal bar: bright attack and a very long shimmer.
    "glockenspiel": MalletPreset(
        (1.0, 2.76, 5.40, 8.93), (1.0, 0.65, 0.45, 0.25),
        (4.0, 2.00, 1.20, 0.70), click=0.35, click_tone=0.95,
        decay_scale=2.6, level=0.8),
}

#: Every value ``pluck_model`` accepts, in audition order.
PLUCK_MODELS = ("xylophone", "marimba", "vibraphone", "kalimba",
                "steel_drum", "glockenspiel", "karplus_strong")


class PluckVoice:
    """One Karplus-Strong plucked-string voice."""

    __slots__ = ("sample_rate", "active", "freq", "amp", "decay",
                 "brightness", "_buf", "_size", "_delay", "_write",
                 "_last", "_click", "_click_pos", "_env", "_amp0")

    def __init__(self, sample_rate: int):
        self.sample_rate = int(sample_rate)
        self.active = False
        self.freq = 440.0
        self.amp = 0.0
        self.decay = 0.0
        self.brightness = 0.5
        self._buf = [0.0, 0.0, 0.0, 0.0]
        self._size = 4
        self._delay = 4.0
        self._write = 0
        self._last = 0.0
        self._click = np.zeros(0, dtype=np.float64)
        self._click_pos = 0
        self._env = 0.0
        self._amp0 = 0.0

    def trigger(self, freq: float, velocity: float, decay_s: float,
                brightness: float = 0.5) -> None:
        self.freq = max(1.0, min(float(freq), self.sample_rate * 0.45))
        velocity = max(0.0, min(1.0, float(velocity)))
        self.amp = velocity * VOICE_GAIN * STRING_GAIN
        decay_s = max(0.02, float(decay_s)) * STRING_DECAY_SCALE
        self.decay = math.exp(-1.0 / (decay_s * self.sample_rate))
        self.brightness = max(0.0, min(1.0, float(brightness)))
        self.active = self.amp > 0.0
        self._last = 0.0
        self._click = np.zeros(0, dtype=np.float64)
        self._click_pos = 0
        self._env = 1.0
        self._amp0 = self.amp
        if not self.active:
            return

        # A harder pluck digs in with a harder pick: brighter and clickier.
        bright = self.brightness * (0.55 + 0.45 * velocity)

        # The averaging filter in the loop contributes half a sample of delay,
        # so shorten the delay line by that much to keep the pitch exact.
        delay = max(2.0, self.sample_rate / self.freq - 0.5)
        self._delay = delay
        self._size = int(math.ceil(delay)) + 2
        self._write = 0

        # Excitation: a period of noise, lowpassed towards `brightness`.
        rng = np.random.default_rng()
        noise = rng.standard_normal(self._size)
        coeff = 0.05 + 0.90 * bright
        shaped = np.empty(self._size, dtype=np.float64)
        acc = 0.0
        for i in range(self._size):
            acc += coeff * (noise[i] - acc)
            shaped[i] = acc
        shaped -= shaped.mean()
        # Plucking at a point along the string cancels partials that have a
        # node there. This comb is what makes the attack read as a picked
        # string instead of hollow filtered noise.
        pick = max(1, int(round(delay * PICK_POSITION)))
        raw = shaped.copy()
        for i in range(self._size):
            shaped[i] -= 0.7 * raw[(i - pick) % self._size]
        peak = float(np.max(np.abs(shaped)))
        if peak < 1e-9:
            shaped = rng.standard_normal(self._size)
            peak = float(np.max(np.abs(shaped)))
        self._buf = (shaped / peak * self.amp).tolist()

        # Pick click: a few milliseconds of highpassed noise, scaled by how
        # hard the string was hit.
        length = max(1, int(PICK_CLICK_S * self.sample_rate))
        noise = rng.standard_normal(length)
        lp = np.empty(length, dtype=np.float64)
        acc = 0.0
        for i in range(length):
            acc += 0.15 * (noise[i] - acc)
            lp[i] = acc
        click = (noise - lp) * np.exp(
            -np.arange(length) / (0.0008 * self.sample_rate))
        peak = float(np.max(np.abs(click))) or 1.0
        self._click = (click / peak * self.amp * 0.22
                       * (0.35 + 0.65 * velocity) * (0.4 + 0.6 * bright))

    def render(self, frames: int) -> np.ndarray:
        if not self.active or frames <= 0:
            return np.zeros(max(0, frames), dtype=np.float64)

        buf = self._buf
        size = self._size
        write = self._write
        delay = self._delay
        whole = int(delay)
        frac = delay - whole
        last = self._last
        out = np.empty(frames, dtype=np.float64)

        for i in range(frames):
            i0 = write - whole
            if i0 < 0:
                i0 += size
            i1 = i0 - 1
            if i1 < 0:
                i1 += size
            # Fractional read: linear interpolation keeps high notes in tune
            # even when one period is only ~42 samples long.
            delayed = buf[i0] * (1.0 - frac) + buf[i1] * frac
            filtered = 0.5 * (delayed + last)   # one-zero lowpass in the loop
            last = delayed
            buf[write] = LOOP_FEEDBACK * filtered
            out[i] = filtered
            write += 1
            if write >= size:
                write = 0

        self._write = write
        self._last = last

        # The game's `decay_s` controls loudness over time; the loop's own
        # high-frequency damping shapes the timbre underneath it.
        env = self._env * self.decay ** np.arange(frames, dtype=np.float64)
        out *= env
        self._env *= self.decay ** frames

        # The pick click is an attack transient, independent of the tail.
        if self._click_pos < len(self._click):
            start = self._click_pos
            stop = min(start + frames, len(self._click))
            out[:stop - start] += self._click[start:stop]
            self._click_pos = stop

        self.amp = self._amp0 * self._env
        if self.amp < 1e-4:
            self.active = False
        return out


class MalletVoice:
    """One struck bar or bell: inharmonic modes plus a strike transient."""

    __slots__ = ("sample_rate", "preset", "active", "freq", "amp", "decay",
                 "brightness", "_phases", "_partial_amps", "_partial_decays",
                 "_click", "_click_pos", "_vib_phase", "_env", "_amp0")

    def __init__(self, sample_rate: int, preset: str = "xylophone"):
        self.sample_rate = int(sample_rate)
        self.preset = MALLET_PRESETS.get(str(preset).lower(),
                                         MALLET_PRESETS["xylophone"])
        self.active = False
        self.freq = 440.0
        self.amp = 0.0
        self.decay = 0.0
        self.brightness = 0.5
        n = len(self.preset.ratios)
        self._phases = [0.0] * n
        self._partial_amps = [0.0] * n
        self._partial_decays = [1.0] * n
        self._click = np.zeros(0, dtype=np.float64)
        self._click_pos = 0
        self._vib_phase = 0.0
        self._env = 0.0
        self._amp0 = 0.0

    def trigger(self, freq: float, velocity: float, decay_s: float,
                brightness: float = 0.5) -> None:
        preset = self.preset
        n_modes = len(preset.ratios)
        self.freq = max(1.0, min(float(freq), self.sample_rate * 0.45))
        velocity = max(0.0, min(1.0, float(velocity)))
        self.amp = velocity * VOICE_GAIN * preset.level
        decay_s = max(0.02, float(decay_s)) * preset.decay_scale
        # High bars ring shorter than low ones, as real struck instruments do.
        decay_s *= max(0.55, min(1.5, (self.freq / 261.63) ** -0.18))
        self.decay = math.exp(-1.0 / (decay_s * self.sample_rate))
        self.brightness = max(0.0, min(1.0, float(brightness)))
        self.active = self.amp > 0.0
        self._phases = [0.0] * n_modes
        self._vib_phase = 0.0
        self._click_pos = 0
        self._env = 1.0
        self._amp0 = self.amp
        if not self.active:
            self._partial_amps = [0.0] * n_modes
            self._click = np.zeros(0, dtype=np.float64)
            return

        # A harder strike is not only louder: it is also brighter and
        # clickier. That velocity → timbre link carries most of the realism.
        hardness = (0.35 + 0.65 * self.brightness) * (0.55 + 0.45 * velocity)
        gains = [g * hardness ** (0.6 * i)
                 for i, g in enumerate(preset.gains)]
        total = sum(gains) or 1.0
        self._partial_amps = [self.amp * g / total for g in gains]

        # The global envelope below carries the fundamental's decay; each mode
        # on top of that decays faster according to the preset.
        self._partial_decays = [
            math.exp(-1.0 / (decay_s * preset.decay_scales[i]
                             * self.sample_rate))
            for i in range(n_modes)
        ]

        # Strike click: a few milliseconds of noise, lowpassed by the preset
        # and the strike strength.
        length = max(1, int(MALLET_CLICK_S * self.sample_rate))
        rng = np.random.default_rng()
        noise = rng.standard_normal(length)
        coeff = preset.click_tone * (0.35 + 0.65 * self.brightness)
        shaped = np.empty(length, dtype=np.float64)
        acc = 0.0
        for i in range(length):
            acc += coeff * (noise[i] - acc)
            shaped[i] = acc
        shaped *= np.exp(-np.arange(length) / (0.0012 * self.sample_rate))
        peak = float(np.max(np.abs(shaped))) or 1.0
        self._click = (shaped / peak * self.amp
                       * preset.click * hardness)

    def render(self, frames: int) -> np.ndarray:
        if not self.active or frames <= 0:
            return np.zeros(max(0, frames), dtype=np.float64)

        preset = self.preset
        n = np.arange(frames, dtype=np.float64)
        out = np.zeros(frames, dtype=np.float64)
        nyquist_guard = self.sample_rate * 0.45

        for i, ratio in enumerate(preset.ratios):
            detune = preset.detune[i] if preset.detune else 1.0
            freq = self.freq * ratio * detune
            if freq >= nyquist_guard:
                continue
            inc = freq / self.sample_rate
            phase = (self._phases[i] + n * inc) % 1.0
            mode_env = self._partial_amps[i] * self._partial_decays[i] ** n
            out += np.sin(2.0 * np.pi * phase) * mode_env
            self._phases[i] = (self._phases[i] + frames * inc) % 1.0
            self._partial_amps[i] *= self._partial_decays[i] ** frames

        out *= self._env * self.decay ** n
        self._env *= self.decay ** frames

        # Vibraphone motor: a slow amplitude tremolo across every mode.
        if preset.vibrato_depth > 0.0:
            rate = preset.vibrato_hz
            lfo = 0.5 - 0.5 * np.cos(
                2.0 * np.pi * rate * n / self.sample_rate + self._vib_phase)
            out *= 1.0 - preset.vibrato_depth * lfo
            self._vib_phase = float(
                (self._vib_phase + 2.0 * np.pi * rate * frames
                 / self.sample_rate) % (2.0 * np.pi))

        # The click lasts longer than one block only in theory; handle both.
        if self._click_pos < len(self._click):
            start = self._click_pos
            stop = min(start + frames, len(self._click))
            out[:stop - start] += self._click[start:stop]
            self._click_pos = stop

        self.amp = self._amp0 * self._env
        if self.amp < 1e-4:
            self.active = False
        return out


_STRING_MODELS = {"karplus_strong", "guitar", "string"}


def _peaking(sample_rate: int, freq: float, q: float, gain_db: float):
    """RBJ peaking-EQ biquad, normalised so a0 = 1."""
    amp = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * freq / sample_rate
    alpha = math.sin(w0) / (2.0 * q)
    cos_w0 = math.cos(w0)
    b = np.array([1.0 + alpha * amp, -2.0 * cos_w0, 1.0 - alpha * amp])
    den = np.array([1.0 + alpha / amp, -2.0 * cos_w0, 1.0 - alpha / amp])
    return b / den[0], den / den[0]


#: Fixed acoustic-guitar body resonances: air mode, top mode and presence.
_GUITAR_BODY = ((105.0, 0.9, 4.0), (220.0, 1.1, 3.0), (3000.0, 0.9, 3.0))


def _make_voice(model: str, sample_rate: int):
    key = str(model).lower()
    if key in _STRING_MODELS:
        return PluckVoice(sample_rate)
    if key not in MALLET_PRESETS:
        key = "xylophone"
    return MalletVoice(sample_rate, key)


class PluckBank:
    """A fixed-size pool of voices, mixed into the synth callback."""

    def __init__(self, sample_rate: int, max_voices: int = 8,
                 model: str = "karplus_strong"):
        key = str(model).lower()
        self._body = []
        if key in _STRING_MODELS and _SCIPY:
            for freq, q, gain in _GUITAR_BODY:
                b, a = _peaking(sample_rate, freq, q, gain)
                self._body.append((b, a, np.zeros(2)))
        self._voices = [_make_voice(model, sample_rate)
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
            # The body is shared by the whole bank, as it would be by one
            # instrument, and only applies to the string model.
            for i, (b, a, zi) in enumerate(self._body):
                out, zf = _lfilter(b, a, out, zi=zi)
                self._body[i] = (b, a, zf)
            return out

    def clear(self) -> None:
        with self._lock:
            for voice in self._voices:
                voice.active = False
                voice.amp = 0.0
