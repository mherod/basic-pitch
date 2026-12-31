"""Controlled repeats and negative examples for electronic sirens."""

import numpy as np
import pytest
from scipy import signal

from basic_pitch.performance_siren import perform_siren


@pytest.mark.parametrize("rate", [22050, 44100])
def test_rising_signal_uses_repeated_waveform_and_copy_level(rate: int) -> None:
    t = np.arange(rate // 2) / rate
    sweep = 0.2 * signal.chirp(t, f0=500, f1=6300, t1=0.5)
    gap = np.zeros(rate // 2)
    audio = np.concatenate((gap, sweep, gap, -sweep * 0.35, gap))
    track = perform_siren(audio, rate)
    assert track is not None
    first, second = track.notes
    assert first.start == pytest.approx(0.5, abs=0.025)
    assert second.start == pytest.approx(1.5, abs=0.025)
    assert first.pitch == second.pitch
    for note in track.notes:
        bends = [b.pitch for b in track.pitch_bends if note.start <= b.time <= note.end]
        assert -8192 <= bends[0] < 0 < bends[-2] <= 8191
        assert bends[-1] == 0
        assert note.end - note.start == pytest.approx(0.5, abs=0.04)
    cc = track.control_changes
    assert all(c.number == 11 and 0 <= c.value <= 127 for c in cc)
    assert max(c.value for c in cc if second.start <= c.time < second.end) < cc[0].value
    assert cc[-1].value == 127


def test_rejects_lone_or_unrelated_chirps() -> None:
    rate = 22050
    t = np.arange(rate // 2) / rate
    rising = signal.chirp(t, f0=480, f1=6500, t1=0.5)
    different = signal.chirp(t, f0=700, f1=4400, t1=0.5)
    gap = np.zeros(rate)
    for other in [gap, different]:
        assert perform_siren(np.concatenate((rising, gap, other)), rate) is None


def test_rejects_ordinary_instrument_repeats_and_drums() -> None:
    rate = 22050
    t = np.arange(rate // 2) / rate
    tone = np.sin(2 * np.pi * 440 * t)
    guitar = signal.sawtooth(2 * np.pi * 220 * t + 0.5 * np.sin(2 * np.pi * 5 * t)) * np.exp(-4 * t)
    snare = np.random.default_rng(1).normal(0, 0.1, len(t)) * np.exp(-20 * t)
    for sound in (tone, guitar, snare, tone + guitar + snare, np.zeros_like(t)):
        assert perform_siren(np.tile(sound, 6), rate) is None
