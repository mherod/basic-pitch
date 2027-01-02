"""Each take of a phrase is checked against its own moment in the recording as well as its peers."""

from copy import deepcopy
from typing import Any, Dict, List

import numpy as np
import pretty_midi
import pytest

from basic_pitch import performance_evaluation as ev
from basic_pitch.performance_stems import StemEvidence
from basic_pitch.performance_takes import check_riffs, compare_takes, takes_to_check
from performance_synth import beat, fit, line, play, song

STARTS = [0.0, 4.0, 8.0, 12.0]
PHRASE = ((60, 0.1), (64, 0.6), (67, 1.1), (65, 1.45), (62, 2.1), (69, 2.6), (64, 3.05), (60, 3.5))


def _part(keys: Dict[int, int], late: Dict[int, float]) -> pretty_midi.Instrument:
    """Play the phrase four times. Move some takes by semitones or seconds."""
    notes = []
    for take, start in enumerate(STARTS):
        shift, delay = keys.get(take, 0), late.get(take, 0.0)
        notes += [(key + shift, start + at + delay, start + at + delay + 0.3) for key, at in PHRASE]
    return line("Vocals", notes)


def _evidence(recorded: pretty_midi.Instrument, played: pretty_midi.Instrument, **options: Any) -> StemEvidence:
    waves = [fit(play(song(part), [part], ev._RATE), 16, ev._RATE) for part in (recorded, played)]
    ref = ev._features(waves[0])
    after = ev._features(waves[1], len(ref.active))
    return StemEvidence(ref, after, after, ("Vocals",), **options)


def _status(evidence: StemEvidence) -> List[str]:
    return [take["status"] for take in compare_takes(STARTS, 4.0, evidence)]


@pytest.mark.parametrize("keys, late", [({2: 1}, {}), ({}, {2: 0.09})])
def test_one_wrong_take_stands_out_while_the_recording_repeats(keys: Dict[int, int], late: Dict[int, float]) -> None:
    evidence = _evidence(_part({}, {}), _part(keys, late))
    takes = compare_takes(STARTS, 4.0, evidence)
    assert [take["status"] for take in takes] == ["consistent", "consistent", "check", "consistent"]
    assert takes[2]["source"] < min(takes[i]["source"] for i in (0, 1, 3)) - 0.1
    assert takes[2]["recorded_peers"] > 0.9
    if late:
        assert takes[2]["lag_ms"] == pytest.approx(90, abs=10) and takes[0]["lag_ms"] == 0


def test_a_take_that_the_musician_varied_is_kept() -> None:
    varied = _part({1: 3}, {1: 0.12})
    assert _status(_evidence(varied, varied)) == ["consistent", "varied", "consistent", "consistent"]


def test_an_error_shared_by_every_take_is_visible_only_against_the_recording() -> None:
    """Peers agree with each other here, so only the comparison with the source shows the problem."""
    right, wrong = _part({}, {}), _part(dict.fromkeys(range(4), 1), {})
    takes = compare_takes(STARTS, 4.0, _evidence(right, wrong))
    assert all(take["played_peers"] > 0.9 and take["pitch"] < 0.3 for take in takes)
    assert all(take["source"] < 0.7 for take in takes)


def test_doubtful_or_hidden_audio_gives_no_verdict() -> None:
    part = _part({}, {})
    assert set(_status(_evidence(part, part, ambiguous=True))) == {"unclear"}
    hidden = np.zeros(1600, dtype=bool)
    hidden[400:800] = True
    assert _status(_evidence(part, part, hidden=hidden))[1] == "unclear"


def test_groups_gain_takes_from_their_own_stem_and_drum_patterns_are_found() -> None:
    vocals, drums = _part({3: 1}, {}), beat(8)
    evidence = {"vocals": _evidence(_part({}, {}), vocals), "drums": _evidence(drums, deepcopy(drums))}
    group = {"starts": STARTS, "duration": 4.0, "similarity": 1.0, "track": "Vocals", "variations": ()}
    other = {**group, "track": "Other"}
    shared = {**group, "track": "Echo"}
    stems = {"vocals": ("Vocals", "Echo"), "drums": ("Drums", "Echo")}
    groups = check_riffs([group, other, shared], song(vocals, drums), stems, evidence)
    assert groups[0]["stem"] == "vocals" and "takes" not in group
    assert "takes" not in groups[1] and "takes" not in groups[2]  # No stem, or more than one.
    patterns = [found for found in groups if found["track"] == "Drums"]
    assert patterns and all(take["status"] == "consistent" for found in patterns for take in found["takes"])
    assert takes_to_check(groups) == [{"stem": "vocals", "start": 12.0, "duration": 4.0}]
