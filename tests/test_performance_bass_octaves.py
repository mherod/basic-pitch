"""Synthetic bass tests for partial jumps, fresh attacks and genuine octave changes."""

import numpy as np
import pretty_midi
import pytest

from basic_pitch.performance_bass_octaves import stabilize_bass


def _part() -> pretty_midi.Instrument:
    part = pretty_midi.Instrument(38, name="Bass")
    part.notes = [pretty_midi.Note(88, pitch, i / 4, (i + 1) / 4) for i, pitch in enumerate([33, 45, 57, 33] * 2)]
    part.pitch_bends = [pretty_midi.PitchBend(1234, 0.6)]
    return part


@pytest.mark.parametrize("rate", [22050, 44100])
def test_correct_overtones_preserving_an_attack(rate: int) -> None:
    part = _part()
    t = np.arange(2 * rate) / rate
    wave = 0.1 * np.sin(2 * np.pi * 55 * t) + 0.14 * np.sin(2 * np.pi * 110 * t)
    wave[(t > 0.92) & (t < 1)] = 0
    fixed = stabilize_bass(part, wave, rate)
    assert [(n.pitch, n.start, n.end) for n in fixed.notes] == [(33, 0, 1), (33, 1, 2)]
    assert all(b.pitch == 0 for b in fixed.pitch_bends)
    assert len(part.notes) == 8 and part.pitch_bends[0].pitch == 1234


def test_intentional_jumps_and_stable_parts_are_unchanged() -> None:
    part = _part()
    rate = 22050
    t = np.arange(2 * rate) / rate
    wave = np.zeros_like(t)
    for n in part.notes:
        sel = (t >= n.start) & (t < n.end)
        wave[sel] = np.sin(2 * np.pi * pretty_midi.note_number_to_hz(n.pitch) * t[sel])
    assert stabilize_bass(part, wave, rate) is part
    assert stabilize_bass(part, np.zeros_like(t), rate) is part
    for n in part.notes:
        n.pitch = 45
    assert stabilize_bass(part, np.sin(2 * np.pi * 55 * t), rate) is part
