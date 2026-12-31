"""Check that other copies of a phrase inform edits without overriding the actual recording."""

from typing import List

import numpy as np

from basic_pitch.constants import AUDIO_SAMPLE_RATE
from basic_pitch.note_creation import NoteEvent
from basic_pitch.riff_review import review_repeats
from basic_pitch.riffs import Riff

PHRASE = Riff((0.0, 1.0, 2.0), 1.0, 0.90)
NOTES: List[NoteEvent] = [(0.2, 0.35, 57, 0.9, None), (1.2, 1.35, 69, 0.7, [0.3]), (2.2, 2.35, 57, 0.8, None)]


def _tone(hz: float) -> np.ndarray:
    return np.sin(2 * np.pi * hz * np.arange(3 * AUDIO_SAMPLE_RATE) / AUDIO_SAMPLE_RATE)


def test_report_only_marks_the_disagreeing_copy() -> None:
    events, groups = review_repeats(NOTES, [PHRASE], "Vocals", True)
    assert events == NOTES
    (variation,) = groups[0].variations
    assert variation.start == 1.2 and variation.consensus == 57
    assert variation.support == 2 and not variation.applied


def test_harmonic_outlier_requires_local_confirmation() -> None:
    events, groups = review_repeats(NOTES, [PHRASE], "Bass", True, _tone(220))
    assert events[1] == (1.2, 1.35, 57, 0.7, None)
    assert groups[0].variations[0].applied
    assert events[::2] == NOTES[::2] and NOTES[1][2] == 69
    for waveform in (_tone(440), _tone(0)):
        unchanged, groups = review_repeats(NOTES, [PHRASE], "Bass", True, waveform)
        assert unchanged == NOTES
        assert not groups[0].variations[0].applied


def test_no_edits_on_missing_votes_chords_or_intentional_intervals() -> None:
    for events, mono in [(NOTES[:2], True), (NOTES, False)]:
        result, groups = review_repeats(events, [PHRASE], "Other", mono, _tone(220))
        assert result == events and not groups[0].variations
    passing = [NOTES[0], (1.2, 1.35, 58, 0.7, None), NOTES[2]]
    result, groups = review_repeats(passing, [PHRASE], "Vocals", True, _tone(220))
    assert result == passing
    assert not groups[0].variations[0].applied


def test_small_steps_require_three_votes_and_a_clear_local_pitch() -> None:
    events: List[NoteEvent] = [NOTES[0], (1.2, 1.35, 55, 0.7, None), NOTES[2], (3.2, 3.35, 57, 0.8, None)]
    group = Riff((0, 1, 2, 3), 1.0, 0.8)
    corrected, review = review_repeats(events, [group], "Bass", True, _tone(220))
    assert review[0].variations[0].applied and corrected[1][2] == 57
    assert review_repeats(events, [PHRASE], "Bass", True, _tone(220))[0] == events
    assert review_repeats(events, [group], "Bass", True, _tone(196))[0] == events
    events[1] = (1.2, 1.35, 55, 0.7, [5.5, 5.8, 6.0])
    assert review_repeats(events, [group], "Bass", True, _tone(220))[0] == events
