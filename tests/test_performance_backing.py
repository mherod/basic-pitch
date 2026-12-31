"""A sustained chord can contain one genuinely re-attacked voice."""

from typing import Tuple

import numpy as np
import pretty_midi
import pytest

from basic_pitch.performance_backing import refine_backing


def _pad(rate: int) -> Tuple[pretty_midi.Instrument, np.ndarray]:
    t = np.arange(5 * rate) / rate
    first = np.sin(2 * np.pi * 440 * t)
    second = np.sin(2 * np.pi * pretty_midi.note_number_to_hz(64) * t)
    second[(t < 0.5) | ((t >= 1.93) & (t < 2))] = 0
    part = pretty_midi.Instrument(49)
    part.notes = [
        pretty_midi.Note(90, pitch, i / 8, (i + 1) / 8)
        for i in range(40)
        for pitch in (64, 69)
        if pitch == 69 or i >= 4
    ]
    part.control_changes = [pretty_midi.ControlChange(11, 98, 0.6)]
    part.pitch_bends = [pretty_midi.PitchBend(300, 0.2), pretty_midi.PitchBend(400, 0.7)]
    return part, 0.1 * (first + second)


@pytest.mark.parametrize("rate", [22050, 44100])
def test_clean_only_sustained_voices_and_center_bends_at_chord_entry(rate: int) -> None:
    part, wave = _pad(rate)
    result = refine_backing(part, wave, rate, 120)
    assert result.program == 48
    assert [(n.pitch, n.start, n.end) for n in result.notes] == [(69, 0, 5), (64, 0.5, 2), (64, 2, 5)]
    assert [(b.pitch, b.time) for b in result.pitch_bends] == [(300, 0.2), (0, 0.5)]
    assert result.control_changes[0].value == 98
    assert len(part.notes) == 76 and part.program == 49 and part.pitch_bends[1].pitch == 400


def test_quiet_short_unsupported_note_without_rewriting_the_chord() -> None:
    part, wave = _pad(22050)
    part.notes.append(pretty_midi.Note(90, 78, 0.7, 0.8))
    result = refine_backing(part, wave, 22050, 120)
    quiet = next(n for n in result.notes if n.pitch == 78)
    assert (quiet.start, quiet.end) == (0.7, 0.8)
    assert quiet.velocity < 0.6 * result.notes[0].velocity


def test_leave_melody_effects_silence_and_real_pulses_alone() -> None:
    part, wave = _pad(22050)
    for program in (4, 50, 65):
        part.program = program
        assert refine_backing(part, wave, 22050, 120) is part
    part.program = 49
    part.is_drum = True
    assert refine_backing(part, wave, 22050, 120) is part
    part.is_drum = False
    assert refine_backing(part, np.zeros_like(wave), 22050, 120) is part
    assert refine_backing(part, wave, 22050, 0) is part
    t = np.arange(len(wave)) / 22050
    assert refine_backing(part, wave * (t % 0.125 > 0.035), 22050, 120) is part
    part.notes = [n for n in part.notes if n.pitch == 69]
    assert refine_backing(part, wave, 22050, 120) is part
