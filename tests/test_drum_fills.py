"""A fill that fades keeps all its hits, each as quiet as it sounds. A dropped hit stays silent."""

from typing import Dict, List, Sequence, Tuple

import numpy as np
import pretty_midi
import pytest

from basic_pitch.drum_fills import find_fills, match_fills
from basic_pitch.performance_strikes import RATE, _bands
from performance_synth import beat, play, song

FILL = ((36, 0.0), (38, 0.3), (42, 0.55), (38, 0.8), (36, 1.05))
EVERY = 5.0
FIRST = 12.0


def _song(levels: Sequence[int], silent: Sequence[Tuple[int, int]] = ()) -> pretty_midi.Instrument:
    """Play a beat, then the fill alone once for each velocity. Leave out hits given as (copy, hit)."""
    part = beat(4)
    for i, velocity in enumerate(levels):
        for j, (pitch, offset) in enumerate(FILL):
            if (i, j) not in silent:
                start = FIRST + EVERY * i + offset
                part.notes.append(pretty_midi.Note(velocity, pitch, start, start + 0.05))
    return part


def _wave(part: pretty_midi.Instrument) -> np.ndarray:
    return np.pad(play(song(part), [part], RATE), (0, 3 * RATE))


def _copies(part: pretty_midi.Instrument, count: int) -> List[Dict[float, Tuple[int, int]]]:
    result: List[Dict[float, Tuple[int, int]]] = [{} for _ in range(count)]
    for note in part.notes:
        if note.start > FIRST - 1:
            i = int((note.start - FIRST + 0.1) // EVERY)
            offset = min((at for _, at in FILL), key=lambda at: abs(note.start - FIRST - EVERY * i - at))
            assert offset not in result[i] and abs(note.start - FIRST - EVERY * i - offset) < 0.03
            result[i][offset] = (note.pitch, note.velocity)
    return result


LEVELS = (100, 95, 90, 100, 45, 38, 32)


def test_a_fading_fill_plays_every_hit_at_its_own_level() -> None:
    played = _song(LEVELS)
    heard = _song(LEVELS, silent=[(4, 0), (4, 2), (5, 0), (5, 1), (5, 2), (5, 4), (6, 0), (6, 2), (6, 3)])
    fixed = match_fills(heard, _wave(played))
    copies = _copies(fixed, len(LEVELS))
    expected = {offset: pitch for pitch, offset in FILL}
    assert [{at: pitch for at, (pitch, _) in copy.items()} for copy in copies] == [expected] * len(LEVELS)
    for copy, level in zip(copies, LEVELS):
        assert np.median([velocity for _, velocity in copy.values()]) == pytest.approx(level, abs=8)
    # The beat, and every hit that was clearly heard, stay as they were.
    kept = [(n.pitch, n.start, n.velocity) for n in heard.notes if n.start < FIRST + 4 * EVERY - 1]
    assert [(n.pitch, n.start, n.velocity) for n in fixed.notes if n.start < FIRST + 4 * EVERY - 1] == kept


def test_a_dropped_hit_stays_silent() -> None:
    dropout = [(5, 1), (5, 3)]
    played = _song(LEVELS, silent=dropout)
    heard = _song(LEVELS, silent=[*dropout, (5, 0), (6, 1)])
    copies = _copies(match_fills(heard, _wave(played)), len(LEVELS))
    assert [len(copy) for copy in copies] == [5, 5, 5, 5, 5, 3, 5]
    assert not {0.3, 0.8} & set(copies[5])


def test_a_steady_beat_and_a_single_fill_are_not_repeats() -> None:
    for part in (beat(6), _song((100,)), _song((24, 23, 22))):
        wave = _wave(part)
        assert find_fills(_bands(wave)) == [] and match_fills(part, wave) is part


def test_different_fills_do_not_mix() -> None:
    part = beat(4)
    patterns = (FILL, ((42, 0.0), (42, 0.15), (42, 0.3), (46, 0.45)))
    for i in range(8):
        for pitch, offset in patterns[i % 2]:
            start = FIRST + EVERY * i + offset
            part.notes.append(pretty_midi.Note(100, pitch, start, start + 0.05))
    groups = find_fills(_bands(_wave(part)))
    assert sorted(len(group) for group in groups) == [4, 4]
    assert [(n.pitch, n.start) for n in match_fills(part, _wave(part)).notes] == [
        (n.pitch, n.start) for n in sorted(part.notes, key=lambda n: (n.start, n.pitch))
    ]
