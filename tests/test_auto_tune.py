"""Pitch correction must not rewrite the performance."""

from typing import List

import numpy as np
import pytest

from basic_pitch.note_creation import NoteEvent, steady_pitch_bends


def test_bends_move_towards_the_recording_and_retain_expression() -> None:
    curve = np.tile([-0.3, 0.6], 16).tolist()
    events: List[NoteEvent] = [(0.3, 0.7, 69, 0.8, curve)]
    tuned = steady_pitch_bends(events, tuning_cents=10, scale=(9,), strength=0.45)
    assert tuned[0][:4] == events[0][:4]
    bends = tuned[0][4]
    assert bends is not None
    assert (bends[0], bends[-1]) == (curve[0], curve[-1])
    assert 0 < np.ptp(bends[5:-5]) < np.ptp(curve)
    assert np.mean(curve) < np.mean(bends[5:-5]) < 0.3
    assert curve == np.tile([-0.3, 0.6], 16).tolist()


def test_chromatic_notes_slides_and_short_attacks_are_untouched() -> None:
    wave = [0.1, 0.0, 0.3, 0.6, 0.0, -0.3, -0.2]
    events: List[NoteEvent] = [
        (0, 0.5, 70, 0.6, wave),
        (0.5, 0.8, 69, 0.7, np.linspace(-1.5, 1.5, 24).tolist()),
        (0.8, 0.86, 69, 0.5, wave),
        (1, 2, 69, 0.5, None),
    ]
    assert steady_pitch_bends(events, 3, (9, 11, 1, 2, 4, 6, 8), 1) == events
    assert steady_pitch_bends(events, 3, (), 0) == events
    assert steady_pitch_bends(events, 3, (), 0.45)[0] != events[0]


@pytest.mark.parametrize("strength", [-0.1, 1.1, float("nan")])
def test_invalid_strength(strength: float) -> None:
    with pytest.raises(ValueError, match="strength"):
        steady_pitch_bends([], 0, (), strength)
