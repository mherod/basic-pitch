"""Regression tests for the single-track repeated phrase detector."""

from typing import List

import pytest

from basic_pitch.note_creation import NoteEvent
from basic_pitch.riffs import find_riffs


def _phrase(start: float, beat: float = 0.5) -> List[NoteEvent]:
    pitches = [60, 64, 62, 65, 67, 64, 69, 67]
    return [(start + i * beat, start + i * beat + 0.24, pitch, 0.8, None) for i, pitch in enumerate(pitches)]


def test_missing_extra_and_late_notes_do_not_hide_a_repeat() -> None:
    clean = _phrase(0.23)
    second = _phrase(5.27)
    del second[3]
    third = _phrase(14.19)
    third[4] = (16.215, 16.44, 67, 0.3, None)
    third.append((14.95, 15.1, 71, 0.2, None))
    notes = third + clean + second
    original = list(notes)
    riffs = find_riffs(notes, 120)
    assert notes == original
    assert len(riffs) == 1
    assert riffs[0].starts == pytest.approx((0.23, 5.27, 14.19))
    assert riffs[0].duration == pytest.approx(4.0)
    assert 0.8 < riffs[0].similarity < 1


def test_polyphonic_copies_follow_the_specified_tempo() -> None:
    notes = _phrase(0.5, 0.6) + _phrase(8.0, 0.6)
    notes += [(s, e, p + 7, a, b) for s, e, p, a, b in notes]
    riffs = find_riffs(notes, 100)
    assert len(riffs) == 1
    assert riffs[0].starts == pytest.approx((0.5, 8.0))
    assert riffs[0].duration == pytest.approx(4.8)
    assert riffs[0].similarity == pytest.approx(1.0)


def test_back_to_back_repeats_are_reported_once_per_copy() -> None:
    starts = [0.15, 4.14, 8.15, 12.16]
    notes = [event for start in starts for event in _phrase(start)]
    riffs = find_riffs(notes, 120)
    assert len(riffs) == 1
    assert riffs[0].starts == pytest.approx(starts)
    assert all(a + riffs[0].duration <= b + 1e-8 for a, b in zip(starts, starts[1:]))


def test_silence_static_chords_and_a_one_off_phrase_are_not_riffs() -> None:
    assert not find_riffs([], 120)
    assert not find_riffs(_phrase(0.0), 120)
    for pitches in ([60], [60, 64, 67]):
        notes = [(i * 0.5, i * 0.5 + 0.2, p, 0.5, None) for i in range(32) for p in pitches]
        assert not find_riffs(notes, 120)


def test_same_rhythm_in_different_registers_is_not_a_pitch_consensus() -> None:
    notes = _phrase(0.0)
    notes += [(s, e, p + 12, a, b) for s, e, p, a, b in _phrase(5.25)]
    assert not find_riffs(notes, 120)


@pytest.mark.parametrize("bpm", [0, -12, float("nan"), float("inf")])
def test_bad_tempo(bpm: float) -> None:
    with pytest.raises(ValueError):
        find_riffs([], bpm)
