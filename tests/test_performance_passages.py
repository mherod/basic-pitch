"""Passages to loop come from changes in the level of each part. All levels are synthetic."""

from typing import Any, Dict, List, Tuple

import numpy as np
import pytest

from basic_pitch.performance_passages import RATE, find_cues, measure_levels

SECONDS = 120.0


def _part(*spans: Tuple[float, float]) -> np.ndarray:
    """Make a part that plays in some spans and is silent outside them, as power over time."""
    power = np.full(round(SECONDS * RATE), 1e-10)
    for start, end in spans:
        power[round(start * RATE) : round(end * RATE)] = 0.01
    return power


def _starts(cues: List[List[Any]]) -> Dict[str, float]:
    return {label: start for start, _, label in cues}


def test_passages_show_what_enters_and_what_stands_alone() -> None:
    levels = {
        "vocals": _part((10, 50), (60, 90), (98, 112)),
        "bass": _part((27, 115)),
        "drums": _part((2, 80), (95, 118)),
        "guitar": _part((15, 24), (84, 94)),
        "other": _part((0, 30), (50, 76)),
    }
    cues = find_cues(levels, 120, SECONDS)
    found = _starts(cues)
    assert found["Opening"] == 0 and "Ending" in found
    # Levels are smoothed over a second, so a part seems to enter a little early.
    assert found["Bass enters"] == pytest.approx(27 - 1.35, abs=0.5)
    assert found["Drums return"] == pytest.approx(95 - 1.35, abs=0.5)
    assert found["First vocal"] == pytest.approx(10 - 0.35, abs=0.5)
    assert len(cues) <= 12
    for (_, end, _), (start, _, _) in zip(cues, cues[1:]):
        assert start - end >= 1.249
    assert all(0 <= start < end <= SECONDS for start, end, _ in cues)


def test_opposite_channels_still_count_as_sound() -> None:
    tone = 0.2 * np.sin(np.arange(4410) / 9).astype(np.float32)
    wide = measure_levels(np.stack([tone, -tone], axis=1), 44100)
    assert wide.shape == (1,) and wide[0] == pytest.approx(0.02, rel=0.05)


def test_a_short_song_is_split_into_three() -> None:
    cues = find_cues({"bass": _part((0, 20))}, 120, 20)
    assert [label for _, _, label in cues] == ["Opening", "Middle", "Ending"]
    assert cues[0][0] == 0 and cues[-1][1] == 20
    assert find_cues({}, 120, 1.5)[-1][1] == 1.5


def test_effects_in_a_vocal_stem_are_not_called_a_voice() -> None:
    levels = {"vocals": _part((20, 60), (95, 110)), "drums": _part((0, 40), (70, 120))}
    labels = [label for _, _, label in find_cues(levels, 120, SECONDS, sung=False)]
    assert "Vocal effects" in labels
    assert not {"First vocal", "Late vocal", "Exposed vocal", "Voice and band"} & set(labels)


def test_a_silent_recording_still_has_passages() -> None:
    assert len(find_cues({"vocals": np.zeros(1200), "bass": np.zeros(1200)}, 120, SECONDS)) >= 2
