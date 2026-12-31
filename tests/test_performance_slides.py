"""A bass slide has one attack and a moving pitch. Plucked steps and vibrato stay as they are."""

from copy import deepcopy
from typing import Callable, List, Sequence, Tuple

import numpy as np
import pretty_midi
import pytest

from basic_pitch.performance import arrange
from basic_pitch.performance_slides import WHEEL, find_slides, perform_slides
from basic_pitch.performance_voice import played_pitch
from performance_synth import line, play, song

RATE = 16000


def _bend(start: float, end: float, path: Callable[[np.ndarray], np.ndarray]) -> pretty_midi.Instrument:
    """Play key 40 with a bend in semitones that follows the path from 0 to 1."""
    part = line("Bass", [(40, start, end)], 81)
    part.control_changes = [pretty_midi.ControlChange(6, WHEEL, 0)]
    steps = np.linspace(0, 1, round((end - start) * 200))
    part.pitch_bends = [
        pretty_midi.PitchBend(int(np.clip(value * 8192 / WHEEL, -8192, 8191)), start + position * (end - start))
        for position, value in zip(steps, path(steps))
    ]
    return part


def _record(*parts: pretty_midi.Instrument) -> np.ndarray:
    waves = [play(song(part), [part], RATE) for part in parts]
    return np.asarray(np.sum([np.pad(w, (0, max(map(len, waves)) - len(w))) for w in waves], axis=0))


def _up_and_down(x: np.ndarray) -> np.ndarray:
    return np.asarray(np.interp(x, [0, 0.2, 0.55, 0.65, 0.95, 1], [0, 0, 11, 11, 5, 5]))


def _stairs(start: float, keys: Sequence[int], length: float) -> List[Tuple[int, float, float]]:
    return [(key, start + i * length, start + (i + 1) * length) for i, key in enumerate(keys)]


def _sounding(part: pretty_midi.Instrument, truth: pretty_midi.Instrument, start: float, end: float) -> float:
    frames = slice(round(start * 100) + 3, round(end * 100) - 3)
    gap = played_pitch(part, 1000)[frames] - played_pitch(truth, 1000)[frames]
    return float(np.mean(np.abs(gap) < 0.5))


def test_a_staircase_becomes_one_bent_note() -> None:
    slide = _bend(1, 2.4, _up_and_down)
    plain = line("Bass", [(38, 0.2, 0.9), (43, 3, 3.6)], 81)
    heard = line("Bass", [(38, 0.2, 0.9), *_stairs(1, (40, 40, 44, 47, 51, 51, 50, 48, 46, 45), 0.14), (43, 3, 3.6)])
    heard.pitch_bends = [pretty_midi.PitchBend(1200, 0.3), pretty_midi.PitchBend(0, 0.9)]
    original = deepcopy(heard)
    result = perform_slides(heard, _record(slide, plain), RATE)
    assert [n.pitch for n in heard.notes] == [n.pitch for n in original.notes]  # The input stays.
    assert len(result.notes) == 3
    assert result.notes[1].start == pytest.approx(1, abs=0.02) and result.notes[1].end == pytest.approx(2.4, abs=0.05)
    result.control_changes = [pretty_midi.ControlChange(6, WHEEL, 0)]
    assert _sounding(result, slide, 1, 2.4) > 0.95 > 0.6 > _sounding(original, slide, 1, 2.4)
    # Bends elsewhere move to the wider wheel without changing pitch.
    assert result.pitch_bends[0].pitch == 200 and (result.notes[0].pitch, result.notes[2].pitch) == (38, 43)
    assert [bend.pitch for bend in result.pitch_bends if bend.time > 2.3][-1] == 0


@pytest.mark.parametrize(
    "recorded,notes",
    [
        (
            line("", _stairs(0.2, (40, 43, 45, 47, 45, 43) * 2, 0.2), 81),
            _stairs(0.2, (40, 43, 45, 47, 45, 43) * 2, 0.2),
        ),
        (_bend(0.2, 2.2, lambda x: 0.6 * np.sin(2 * np.pi * 11 * x)), _stairs(0.2, (40, 41) * 5, 0.2)),
    ],
    ids=["plucked steps", "vibrato"],
)
def test_other_lines_do_not_change(recorded: pretty_midi.Instrument, notes: List[Tuple[int, float, float]]) -> None:
    part = line("Bass", notes)
    assert perform_slides(part, _record(recorded), RATE) is part


def test_a_slide_that_already_plays_is_left_alone() -> None:
    slide = _bend(1, 2.4, _up_and_down)
    audio = _record(slide)
    narrow = line("Bass", _stairs(1, (40, 40, 44, 47, 51, 51, 50, 48, 46, 45), 0.14))
    once = perform_slides(narrow, audio, RATE)
    once.control_changes = [pretty_midi.ControlChange(6, WHEEL, 0)]
    assert perform_slides(once, audio, RATE) is once
    for quiet in (np.zeros(RATE), np.zeros((RATE, 2)), np.zeros(0)):
        assert perform_slides(narrow, quiet, RATE) is narrow
    assert find_slides(np.zeros(5), np.ones(5, dtype=bool)) == []


def test_the_arranged_bass_has_the_range_it_needs() -> None:
    audio = _record(_bend(1, 2.4, _up_and_down))
    part = line("Bass", _stairs(1, (40, 40, 44, 47, 51, 51, 50, 48, 46, 45), 0.14), 33)
    bass = arrange({"bass": part}, {"bass": audio}, RATE, 120)["bass"]
    assert len(bass.notes) == 1 and bass.program == 33
    assert [c.value for c in bass.control_changes if c.number == 6] == [WHEEL]
