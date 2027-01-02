"""An overtone is not another note, a real leap is not a mistake, and two singers are two voices."""

from typing import Sequence, Tuple

import numpy as np
import pretty_midi
import pytest

from basic_pitch.performance_register import (
    RATE,
    Line,
    find_harmony,
    local_register,
    settle_octaves,
    settle_register,
    sing_harmony,
)
from performance_synth import line

SOFT = (1.0, 0.5, 0.35, 0.2, 0.12)
OPEN = (0.12, 1.0, 0.15, 0.4, 0.1)  # The second partial is far stronger than the first.


def _tones(notes: Sequence[Tuple[float, float, float, Sequence[float]]], seconds: float) -> np.ndarray:
    """Sum notes given as a MIDI pitch, a start, an end and the level of each partial."""
    wave = np.zeros(round(seconds * RATE))
    for pitch, start, end, partials in notes:
        t = np.arange(round((end - start) * RATE)) / RATE
        root = 440 * 2 ** ((pitch - 69) / 12)
        sound = sum(level * np.sin(2 * np.pi * root * k * t) for k, level in enumerate(partials, start=1))
        at = round(start * RATE)
        wave[at : at + len(t)] += 0.1 * sound * np.minimum(1, np.minimum(t, t[::-1]) / 0.01)
    return wave


def _line(notes: Sequence[Tuple[float, float, float]], seconds: float) -> Line:
    """Describe what a pitch tracker heard, as one value every 10 ms."""
    pitch, clear = np.zeros(round(seconds * 100)), np.zeros(round(seconds * 100), dtype=bool)
    for key, start, end in notes:
        pitch[round(start * 100) : round(end * 100)] = key
        clear[round(start * 100) : round(end * 100)] = True
    return pitch, clear


def test_a_strong_second_partial_does_not_move_the_note_up() -> None:
    sung = [(64.0, i * 0.5, i * 0.5 + 0.45, OPEN if i == 5 else SOFT) for i in range(12)]
    wave = _tones(sung, 6)
    heard = _line([(76 if i == 5 else 64, a, b) for i, (_, a, b, _) in enumerate(sung)], 6)
    settled, clear = settle_octaves(wave, heard)
    assert np.allclose(settled[clear], 64)
    part = line("Vocals", [(76 if i == 5 else 64, a, b) for i, (_, a, b, _) in enumerate(sung)], 53)
    fixed = settle_register(part, (settled, clear))
    assert [note.pitch for note in fixed.notes] == [64] * 12
    assert [note.pitch for note in part.notes].count(76) == 1


def test_a_real_leap_of_an_octave_stays() -> None:
    keys = [64 if i != 5 else 76 for i in range(12)]
    wave = _tones([(key, i * 0.5, i * 0.5 + 0.45, SOFT) for i, key in enumerate(keys)], 6)
    heard = _line([(key, i * 0.5, i * 0.5 + 0.45) for i, key in enumerate(keys)], 6)
    settled, clear = settle_octaves(wave, heard)
    assert np.array_equal(settled, heard[0]) and np.array_equal(clear, heard[1])
    part = line("Vocals", [(key, i * 0.5, i * 0.5 + 0.45) for i, key in enumerate(keys)], 53)
    assert settle_register(part, (settled, clear)) is part


def test_a_bass_played_an_octave_too_high_comes_down_but_chords_stay() -> None:
    heard = _line([(33, i * 0.5, i * 0.5 + 0.45) for i in range(8)], 4)
    high = line("Bass", [(45 if i in (2, 3) else 33, i * 0.5, i * 0.5 + 0.45) for i in range(8)], 38)
    assert {note.pitch for note in settle_register(high, heard).notes} == {33}
    octaves = line("Bass", [(key, i * 0.5, i * 0.5 + 0.45) for i in range(8) for key in (33, 45)], 38)
    assert settle_register(octaves, heard) is octaves


def test_the_register_follows_the_tune_and_ignores_a_few_wrong_octaves() -> None:
    keys = [60 + i % 3 for i in range(40)]
    keys[7] = keys[21] = 73
    usual = local_register(_line([(key, i * 0.5, i * 0.5 + 0.45) for i, key in enumerate(keys)], 20))
    assert np.all(np.abs(usual - 61) < 2)
    assert not local_register(_line([], 2)).any()


def test_one_voice_with_a_strong_overtone_is_still_one_voice() -> None:
    lead = [(64.0, 0.5, 2.5, OPEN)]
    part = line("Vocals", [(64, 0.5, 2.5)], 53)
    found = find_harmony(_tones(lead, 3), _line([(64, 0.5, 2.5)], 3), part.notes)
    assert not found and sing_harmony(part, found) is None


def test_a_second_singer_gets_a_track_of_their_own() -> None:
    """660 and 880 Hz share only their higher partials."""
    wave = _tones([(76, 0.5, 2.5, SOFT), (81, 1.0, 2.4, tuple(0.7 * level for level in SOFT))], 3)
    lead = line("Vocals", [(76, 0.5, 2.5)], 53)
    lead.control_changes.append(pretty_midi.ControlChange(7, 88, 0.0))
    found = find_harmony(wave, _line([(76, 0.5, 2.5)], 3), lead.notes)
    assert [item.pitch for item in found] == [81]
    assert (found[0].start, found[0].end) == pytest.approx((1.0, 2.4), abs=0.08)
    voice = sing_harmony(lead, found)
    assert voice is not None and voice.name == "Vocal harmony" and voice.program == lead.program
    assert voice.notes[0].velocity < lead.notes[0].velocity
    assert [(c.number, c.value) for c in voice.control_changes] == [(7, 88)]
