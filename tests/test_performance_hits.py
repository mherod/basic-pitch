"""Drum character is measured per hit, and choosing a kit never moves the groove."""

from copy import deepcopy
from typing import List, Tuple

import numpy as np
import pretty_midi
import pytest

from basic_pitch.performance_hits import RATE, audition_kits, check_hits, compare_hits, measure_hits, shape_velocities
from performance_synth import beat, play, song


def _strike(track: pretty_midi.Instrument, rate: int = RATE) -> np.ndarray:
    return play(song(track), [track], rate)


def _timing(part: pretty_midi.Instrument) -> List[Tuple[float, float]]:
    return sorted((note.start, note.end) for note in part.notes)


def test_hits_expose_tone_and_decay_that_an_onset_check_cannot() -> None:
    drums = beat()
    reference = _strike(beat(kit=16))
    same, other = compare_hits(reference, reference, drums), compare_hits(reference, _strike(drums), drums)
    assert same["tone_db"] == same["decay_db"] == same["level_db"] == 0
    assert other["tone_db"] > 1 and other["decay_db"] > 3
    assert other["hits"] == 48 and other["sounds"]["Bass drum"]["hits"] == 18
    assert other["sounds"]["Bass drum"]["decay_db"] > other["sounds"]["Closed hi-hat"]["decay_db"]
    assert compare_hits(reference, 0.2 * reference, drums)["level_db"] == pytest.approx(0, abs=0.05)
    assert not compare_hits(reference, reference, pretty_midi.Instrument(0, is_drum=True))


def test_strikes_that_start_together_count_once() -> None:
    hits = measure_hits(_strike(beat(1)), beat(1))
    assert len(hits.times) == 8 and hits.keys[2] == (38, 42)
    assert hits.levels.shape == (8, 5, 50)


@pytest.mark.parametrize("kit", [0, 16, 25])
def test_the_closest_kit_is_first_and_keeps_every_hit_in_place(kit: int) -> None:
    drums = beat()
    options = audition_kits(drums, _strike(beat(kit=kit)), _strike)
    assert [trial["program"] for trial, _ in options][0] == kit and len(options) == 5
    for trial, candidate in options:
        assert candidate.is_drum and candidate.program == trial["program"]
        assert _timing(candidate) == _timing(drums)
        roles = {35: 36, 40: 38, 44: 42, 49: 46}
        assert sorted(roles.get(n.pitch, n.pitch) for n in candidate.notes) == sorted(n.pitch for n in drums.notes)
    assert drums.program == 0


def test_kits_need_drums_and_a_recording() -> None:
    assert not audition_kits(beat(), np.zeros(RATE), _strike)
    keys = beat()
    keys.is_drum = False
    assert not audition_kits(keys, _strike(beat()), _strike)


def test_velocities_follow_recorded_accents_without_changing_the_balance_of_sounds() -> None:
    accented, flat = beat(), beat()
    for part, loud in ((accented, True), (flat, False)):
        kicks = sorted((n for n in part.notes if n.pitch == 36), key=lambda n: n.start)
        for i, note in enumerate(kicks):
            note.velocity = (110 if i % 3 == 0 else 60) if loud else 80
    reference = _strike(accented)
    shaped = shape_velocities(flat, reference, _strike(flat))
    kicks = sorted((n for n in shaped.notes if n.pitch == 36), key=lambda n: n.start)
    assert np.mean([n.velocity for n in kicks[::3]]) > np.mean([n.velocity for n in kicks[1::3]]) + 20
    assert (
        compare_hits(reference, _strike(shaped), flat)["level_db"]
        < compare_hits(reference, _strike(flat), flat)["level_db"]
    )
    assert _timing(shaped) == _timing(flat) and all(20 <= n.velocity <= 127 for n in shaped.notes)


def test_missing_and_unsupported_hits_are_suggestions_with_times() -> None:
    drums = beat()
    wave = _strike(drums)
    assert check_hits(wave, drums) == {"missing": [], "unsupported": []}
    fewer = deepcopy(drums)
    gone = sorted({n.start for n in fewer.notes if n.pitch == 38})[3]
    fewer.notes = [n for n in fewer.notes if n.start != gone]
    fewer.notes.append(pretty_midi.Note(90, 38, 3.99, 4.02))
    found = check_hits(np.pad(wave, (0, RATE)), fewer)
    assert found["missing"] == pytest.approx([gone], abs=0.02)
    assert found["unsupported"] == [3.99]
