"""Unit tests for the polyphonic pluck bank — no audio device required."""
import numpy as np
import pytest

from aetheric.pluck import (
    MALLET_PRESETS, MalletVoice, PluckBank, PluckVoice, _peaking,
)


def _fundamental(samples, sample_rate, expected):
    """Estimate the fundamental with autocorrelation around `expected`."""
    x = samples - samples.mean()
    n = len(x)
    spectrum = np.fft.rfft(x, n=2 * n)
    autocorr = np.fft.irfft(spectrum * np.conj(spectrum))[:n]
    lo = max(2, int(sample_rate / expected * 0.8))
    hi = min(n - 2, int(sample_rate / expected * 1.2) + 2)
    lag = lo + int(np.argmax(autocorr[lo:hi]))
    y0, y1, y2 = autocorr[lag - 1], autocorr[lag], autocorr[lag + 1]
    denom = y0 - 2.0 * y1 + y2
    shift = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0
    return sample_rate / (lag + shift)


def _centroid(samples, sample_rate):
    """Spectral centroid in Hz — a rough measure of brightness."""
    window = np.hanning(len(samples))
    spectrum = np.abs(np.fft.rfft(samples * window))
    freqs = np.fft.rfftfreq(len(samples), 1.0 / sample_rate)
    return float((spectrum * freqs).sum() / max(spectrum.sum(), 1e-12))


class TestPluckVoice:
    def test_trigger_and_decay(self):
        voice = PluckVoice(44100)
        voice.trigger(220.0, 1.0, decay_s=0.2)
        first = voice.render(1024)
        assert first.shape == (1024,)
        assert np.isfinite(first).all()
        assert np.max(np.abs(first)) > 0.0
        level = voice.amp
        voice.render(1024)
        assert voice.amp < level

    def test_inactive_voice_is_silent(self):
        voice = PluckVoice(44100)
        out = voice.render(128)
        np.testing.assert_allclose(out, 0.0)

    def test_short_decay_finishes(self):
        voice = PluckVoice(44100)
        voice.trigger(440.0, 1.0, decay_s=0.02)
        for _ in range(20):
            voice.render(1024)
        assert voice.active is False

    def test_karplus_strong_pitch_follows_the_delay_length(self):
        for freq in (220.0, 440.0, 880.0):
            voice = PluckVoice(44100)
            voice.trigger(freq, 1.0, decay_s=1.5)
            rendered = voice.render(8192)
            measured = _fundamental(rendered, 44100, freq)
            assert measured == pytest.approx(freq, rel=0.01)

    def test_brightness_shifts_the_spectrum(self):
        dark = PluckVoice(44100)
        dark.trigger(220.0, 1.0, decay_s=1.5, brightness=0.1)
        bright = PluckVoice(44100)
        bright.trigger(220.0, 1.0, decay_s=1.5, brightness=0.9)
        dark_centroid = _centroid(dark.render(4096), 44100)
        bright_centroid = _centroid(bright.render(4096), 44100)
        assert bright_centroid > dark_centroid * 1.2

    def test_high_partials_decay_first(self):
        voice = PluckVoice(44100)
        voice.trigger(220.0, 1.0, decay_s=2.0, brightness=0.9)
        rendered = voice.render(16384)
        early = _centroid(rendered[2000:3000], 44100)
        late = _centroid(rendered[12000:13000], 44100)
        assert late < early

    def test_string_keeps_a_tail(self):
        voice = PluckVoice(44100)
        voice.trigger(220.0, 1.0, decay_s=0.5)
        for _ in range(90):             # ~1 s of audio
            voice.render(512)
        assert voice.active
        assert voice.amp > 0.02

    def test_harder_plucks_are_brighter(self):
        def average_centroid(velocity):
            values = []
            for _ in range(8):          # the excitation is random; average it
                voice = PluckVoice(44100)
                voice.trigger(220.0, velocity, decay_s=1.0, brightness=0.9)
                values.append(_centroid(voice.render(4096), 44100))
            return float(np.mean(values))

        assert average_centroid(1.0) > average_centroid(0.25) * 1.03

    def test_body_filter_has_the_requested_peak(self):
        b, a = _peaking(44100, 105.0, 0.9, 4.0)
        w = 2.0 * np.pi * 105.0 / 44100
        z = np.exp(-1j * w)
        response = ((b[0] + b[1] * z + b[2] * z ** 2)
                    / (a[0] + a[1] * z + a[2] * z ** 2))
        assert abs(response) == pytest.approx(10 ** (4.0 / 20.0), rel=0.05)


class TestMalletVoice:
    def test_bar_modes_are_inharmonic(self):
        voice = MalletVoice(44100)
        voice.trigger(220.0, 1.0, decay_s=1.0, brightness=0.9)
        rendered = voice.render(4096)
        spectrum = np.abs(np.fft.rfft(rendered * np.hanning(len(rendered))))
        freqs = np.fft.rfftfreq(len(rendered), 1.0 / 44100)

        def energy_at(freq, width=8.0):
            return float(spectrum[np.abs(freqs - freq) <= width].max())

        fundamental = energy_at(220.0)
        assert fundamental > 0.0
        # A string would have its energy at 2x, 3x...; a bar at 3x and 6x.
        assert energy_at(660.0) > fundamental * 0.05
        assert energy_at(1320.0) > fundamental * 0.01

    def test_brightness_shifts_the_spectrum(self):
        dark = MalletVoice(44100)
        dark.trigger(220.0, 1.0, decay_s=1.0, brightness=0.1)
        bright = MalletVoice(44100)
        bright.trigger(220.0, 1.0, decay_s=1.0, brightness=0.9)
        dark_centroid = _centroid(dark.render(2048), 44100)
        bright_centroid = _centroid(bright.render(2048), 44100)
        assert bright_centroid > dark_centroid * 1.2

    def test_high_modes_decay_first(self):
        voice = MalletVoice(44100)
        voice.trigger(220.0, 1.0, decay_s=2.0, brightness=0.9)
        rendered = voice.render(16384)
        early = _centroid(rendered[2000:3000], 44100)
        late = _centroid(rendered[12000:13000], 44100)
        assert late < early

    def test_short_decay_finishes(self):
        voice = MalletVoice(44100)
        voice.trigger(440.0, 1.0, decay_s=0.02)
        for _ in range(20):
            voice.render(1024)
        assert voice.active is False


class TestMalletPresets:
    @pytest.mark.parametrize("preset", sorted(MALLET_PRESETS))
    def test_every_preset_renders_audio(self, preset):
        voice = MalletVoice(44100, preset)
        voice.trigger(440.0, 1.0, decay_s=0.6, brightness=0.6)
        out = voice.render(2048)
        assert out.shape == (2048,)
        assert np.isfinite(out).all()
        assert np.max(np.abs(out)) > 0.0

    def test_unknown_preset_falls_back_to_xylophone(self):
        voice = MalletVoice(44100, "not-an-instrument")
        assert voice.preset is MALLET_PRESETS["xylophone"]

    def test_harder_strikes_are_brighter(self):
        quiet = MalletVoice(44100)
        quiet.trigger(220.0, 0.25, decay_s=1.0, brightness=0.9)
        hard = MalletVoice(44100)
        hard.trigger(220.0, 1.0, decay_s=1.0, brightness=0.9)
        quiet_centroid = _centroid(quiet.render(2048), 44100)
        hard_centroid = _centroid(hard.render(2048), 44100)
        assert hard_centroid > quiet_centroid

    def test_high_notes_decay_faster(self):
        low = MalletVoice(44100)
        low.trigger(131.0, 1.0, decay_s=1.0)
        high = MalletVoice(44100)
        high.trigger(1046.0, 1.0, decay_s=1.0)
        low.render(8192)
        high.render(8192)
        assert high.amp < low.amp

    def test_presets_sound_different(self):
        def render(name):
            voice = MalletVoice(44100, name)
            voice.trigger(440.0, 1.0, decay_s=0.9, brightness=0.65)
            return _centroid(voice.render(8192), 44100)

        kalimba = render("kalimba")
        marimba = render("marimba")
        steel = render("steel_drum")
        assert kalimba > marimba * 1.2      # bright tine vs soft wood
        assert steel < marimba              # dark, near-harmonic drum

    def test_sustain_varies_by_preset(self):
        def tail(name):
            voice = MalletVoice(44100, name)
            voice.trigger(440.0, 1.0, decay_s=0.9, brightness=0.65)
            voice.render(4096)
            later = voice.render(32768)
            return float(np.sqrt(np.mean(later[-4096:] ** 2)))

        assert tail("glockenspiel") > tail("xylophone") * 2.0


class TestPluckBank:
    def test_two_notes_mix(self):
        bank = PluckBank(44100, max_voices=4)
        bank.trigger(220.0, 1.0, 0.5)
        bank.trigger(330.0, 1.0, 0.5)
        assert bank.active_count == 2
        out = bank.render(512)
        assert out.shape == (512,)
        assert np.isfinite(out).all()
        assert np.max(np.abs(out)) > 0.0

    def test_voice_stealing_keeps_the_bank_bounded(self):
        bank = PluckBank(44100, max_voices=2)
        for freq in (220.0, 330.0, 440.0):
            bank.trigger(freq, 1.0, 1.0)
        assert bank.active_count == 2
        assert np.isfinite(bank.render(128)).all()

    def test_clear_silences_everything(self):
        bank = PluckBank(44100, max_voices=4)
        bank.trigger(220.0, 1.0, 1.0)
        bank.clear()
        assert bank.active_count == 0
        np.testing.assert_allclose(bank.render(64), 0.0)

    def test_bank_can_use_the_xylophone_model(self):
        bank = PluckBank(44100, max_voices=2, model="xylophone")
        bank.trigger(220.0, 1.0, 0.5)
        assert bank.active_count == 1
        out = bank.render(512)
        assert np.isfinite(out).all()
        assert np.max(np.abs(out)) > 0.0

    def test_bank_can_use_the_marimba_model(self):
        bank = PluckBank(44100, max_voices=2, model="marimba")
        bank.trigger(220.0, 1.0, 0.5)
        out = bank.render(512)
        assert bank.active_count == 1
        assert np.max(np.abs(out)) > 0.0
