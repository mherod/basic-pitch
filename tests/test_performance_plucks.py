"""A leaky upper partial and a genuine high pluck should not be interchangeable."""

from typing import Tuple

import numpy as np
import pretty_midi
import pytest

from basic_pitch.performance_plucks import refine_plucks


def _part(rate: int, divisions: int = 3) -> Tuple[pretty_midi.Instrument, np.ndarray, np.ndarray]:
    part = pretty_midi.Instrument(25)
    audio = np.zeros(9 * rate)
    backing = np.zeros_like(audio)
    for i in range(40):
        start = 0.25 + i * 0.5 / divisions
        left = round(start * rate)
        t = np.arange(round(0.1 * rate)) / rate
        region = slice(left, left + len(t))
        pitch = 91 if i % 8 == 0 else 60
        tone = pretty_midi.note_number_to_hz(pitch)
        audio[region] = 0.08 * np.sin(2 * np.pi * tone * t)
        if pitch == 91 and i != 0:
            backing[region] = 0.3 * np.sin(2 * np.pi * tone / 6 * t)
        # Symmetric onset errors leave the pulse itself unchanged.
        onset = start + (-0.012 if i % 2 else 0.012)
        part.notes.append(pretty_midi.Note(90, pitch, onset, start + 0.1))
    return part, audio, backing


@pytest.mark.parametrize("rate,divisions", [(22050, 3), (44100, 4)])
def test_retain_independent_high_pick_and_align_confirmed_attacks(rate: int, divisions: int) -> None:
    part, audio, backing = _part(rate, divisions)
    part.pitch_bends = [pretty_midi.PitchBend(76, part.notes[i].start + 0.04) for i in (0, 8)]
    result = refine_plucks(part, audio, rate, 120, other=backing)
    assert len(result.notes) == 36
    assert [n.start for n in result.notes if n.pitch == 91] == pytest.approx([0.25])
    assert result.notes[0].velocity == 90
    assert len(result.pitch_bends) == 1
    assert all(n.start < n.end for n in result.notes)
    assert len(part.notes) == 40 and len(part.pitch_bends) == 2
    assert part.notes[0].start == pytest.approx(0.262)


def test_require_companion_harmonics_and_steady_pulse() -> None:
    part, audio, backing = _part(22050)
    assert refine_plucks(part, audio, 22050, 120) is part
    assert refine_plucks(part, audio, 22050, 120, other=np.zeros_like(backing)) is part
    assert refine_plucks(part, audio, 22050, 107, other=backing) is part
    assert refine_plucks(part, np.zeros_like(audio), 22050, 120, other=backing) is part
    part.program = 27
    assert refine_plucks(part, audio, 22050, 120, other=backing) is part


def test_a_faint_isolated_pluck_stays_quiet() -> None:
    part, audio, backing = _part(22050)
    audio[: round(0.39 * 22050)] *= 0.1
    result = refine_plucks(part, audio, 22050, 120, other=backing)
    assert result.notes[0].pitch == 91
    assert 0 < result.notes[0].velocity < result.notes[1].velocity / 2


def test_join_sustained_split_but_keep_new_pick_and_quiet_harmony() -> None:
    rate = 22050
    part, audio, backing = _part(rate)
    for i, gain in enumerate((0.1, 0.1, 0.35)):
        start = 7.5 + 0.125 * i
        left = round(start * rate)
        t = np.arange(round(0.125 * rate)) / rate
        audio[left : left + len(t)] = gain * np.sin(2 * np.pi * 440 * t)
        part.notes.append(pretty_midi.Note(80, 69, start, start + 0.125))
    part.notes.append(pretty_midi.Note(80, 60, 7.5, 7.6))
    result = refine_plucks(part, audio, rate, 120, other=backing)
    assert [n.end for n in result.notes if n.pitch == 69] == [7.75, 7.875]
    assert next(n.velocity for n in result.notes if n.pitch == 60 and n.start >= 7) < 80
