"""Recovered picks need both a corroborating guitar run and a real attack at the target."""

from typing import Dict, List, Tuple

import numpy as np
import pytest

from basic_pitch.note_creation import NoteEvent
from basic_pitch.picking import recover_picks

SR = 12000


def _parts() -> Tuple[Dict[str, np.ndarray], List[NoteEvent]]:
    stems = {stem: np.zeros(SR * 6, dtype=np.float32) for stem in ["guitar", "piano"]}
    events: List[NoteEvent] = []
    rng = np.random.default_rng(7)
    time = np.arange(round(SR * 0.08)) / SR
    for beat in range(8):
        attack = np.sin(2 * np.pi * 220 * time) * np.exp(-18 * time)
        attack += rng.normal(size=len(time)) * 0.12 * np.exp(-110 * time)
        for offset in [0.5, 2.5, 4.5]:
            start = offset + beat * 0.1
            k = round(start * SR)
            track = "piano" if offset == 0.5 else "guitar"
            stems[track][k : k + len(time)] = attack
            if track == "guitar":
                events.append((start, start + 0.08, 57, 0.7, None))
    return stems, events


def test_repeated_run_recovers_picks_on_another_stem() -> None:
    stems, events = _parts()
    events.append((*events[0][:4], [1, 2]))
    before = list(events)
    added = recover_picks(stems, SR, events, 150)
    assert events == before
    assert len(added) >= 5
    assert all(s < 1.3 and abs(s * 10 - round(s * 10)) < 0.05 and p == 57 for s, _, p, _, _ in added)
    assert all(a[1] <= b[0] for a, b in zip(added, added[1:]))
    assert not recover_picks(stems, SR, events + added, 150)


@pytest.mark.parametrize("case", ["silent", "octave", "sustain", "held", "missing", "weak", "duplicates", "no_guitar"])
def test_no_picks_without_independent_evidence(case: str) -> None:
    stems, events = _parts()
    if case == "silent":
        stems["piano"][:] = 0
    elif case == "octave":
        stems["piano"][:] = np.sin(2 * np.pi * 440 * np.arange(6 * SR) / SR)
    elif case == "sustain":
        stems["piano"][:] = np.sin(2 * np.pi * 220 * np.arange(6 * SR) / SR)
    elif case == "held":
        events.append((0.1, 1.4, 69, 0.8, None))
    elif case == "missing":
        del stems["piano"]
    elif case == "weak":
        events = [(s, e, n, 0.3, None) for s, e, n, _, _ in events]
    elif case == "duplicates":
        events = events[:2] * 10
    elif case == "no_guitar":
        stems["piano"] += stems["guitar"]
        stems["guitar"][:] = 0
    assert recover_picks(stems, SR, events, 150) == []


def test_a_missing_attack_is_not_filled_from_the_grid() -> None:
    stems, events = _parts()
    stems["piano"][round(0.8 * SR) : round(0.9 * SR)] = 0
    added = recover_picks(stems, SR, events, 150)
    assert added
    assert all(abs(n[0] - 0.8) > 0.05 for n in added)
