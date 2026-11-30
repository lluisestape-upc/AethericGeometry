"""Unit tests for the polyphonic pluck bank — no audio device required."""
import numpy as np

from aetheric.pluck import PluckBank, PluckVoice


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
