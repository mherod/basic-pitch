"""Exercise repeated drum recognition on independent synthetic percussion fixtures."""

from typing import Tuple

import numpy as np
import pretty_midi
import pytest

from basic_pitch.rhythm_review import collapse_composite_hits, resolve_subdivision

SR = 16000


def _pattern(bpm: float, steps: Tuple[int, ...]) -> np.ndarray:
    times = np.tile(np.array(steps), 14) + np.repeat(np.arange(14) * 8, len(steps))
    times = 0.231 + times * 30 / bpm
    audio = np.zeros(round((times[-1] + 0.4) * SR), dtype=np.float32)
    click = np.exp(-np.arange(400) / 90)
    for t in times:
        pos = round(t * SR)
        audio[pos : pos + len(click)] = click
    return audio


@pytest.mark.parametrize("tempo", [135.0, 149.5, 168.0])
def test_recover_dotted_estimate_from_complete_cycles(tempo: float) -> None:
    stem = _pattern(tempo, (0, 3, 6))
    assert resolve_subdivision(stem, SR, tempo / 1.5 + 0.7) == pytest.approx(tempo, abs=0.03)
    assert resolve_subdivision(stem, SR, tempo) == tempo


@pytest.mark.parametrize("steps", [(0,), (0, 2, 4, 6), (0, 1, 2, 3, 4, 5, 6, 7)])
def test_preserve_other_rhythms_and_ambiguous_subdivisions(steps: Tuple[int, ...]) -> None:
    audio = _pattern(138, steps)
    assert resolve_subdivision(audio, SR, 92.0) == 92.0
    assert resolve_subdivision(audio[:SR], SR, 92.0) == 92.0
    assert resolve_subdivision(np.zeros_like(audio), SR, 92.0) == 92.0


def _fixture(variation: str = "") -> Tuple[pretty_midi.Instrument, np.ndarray]:
    rng = np.random.default_rng(11)
    part = pretty_midi.Instrument(0, is_drum=True)
    audio = np.zeros(8 * SR, dtype=np.float32)
    time = np.arange(round(0.09 * SR)) / SR
    kick = np.cos(2 * np.pi * 72 * time) * np.exp(-35 * time)
    noise = rng.normal(size=len(kick)) * np.exp(-70 * time)
    for i in range(12):
        t = 0.1 + 0.55 * i
        extra = 0.023 if variation == "flam" else (i % 2) * 0.011
        part.notes.append(pretty_midi.Note(93, 36, t, t + 0.08))
        if variation != "backbeat" or i % 2:
            part.notes.append(pretty_midi.Note(80, 38, t + extra, t + 0.08))
        part.notes.append(pretty_midi.Note(85, 42, t, t + 0.08))
        hit = kick + 0.25 * noise
        if variation == "live" or (variation == "exception" and i == 5):
            hit = kick + 0.25 * rng.normal(size=len(kick)) * np.exp(-70 * time)
        pos = round((t + extra) * SR)
        audio[pos : pos + len(hit)] = hit
    return part, audio


def test_recurring_broadband_sample_keeps_original_kick_and_unrelated_hits() -> None:
    part, audio = _fixture()
    kicks = [n for n in part.notes if n.pitch == 36]
    offbeat = pretty_midi.Note(72, 42, 0.38, 0.43)
    part.notes.append(offbeat)
    assert collapse_composite_hits(part, audio, SR) == 24
    assert part.notes == kicks + [offbeat]
    assert collapse_composite_hits(part, audio, SR) == 0


@pytest.mark.parametrize("case", ["backbeat", "live", "flam", "silence", "sine", "melodic", "sparse"])
def test_keep_ambiguous_or_independent_notes(case: str) -> None:
    part, audio = _fixture(case)
    if case == "melodic":
        part.is_drum = False
    elif case == "sparse":
        part.notes = part.notes[:18]
    elif case == "silence":
        audio.fill(0)
    elif case == "sine":
        audio = np.sin(2 * np.pi * 100 * np.arange(len(audio)) / SR)
    before = list(part.notes)
    assert collapse_composite_hits(part, audio, SR) == 0
    assert part.notes == before


def test_regional_exception_and_roll_are_untouched() -> None:
    part, audio = _fixture("exception")
    roll = pretty_midi.Note(65, 38, 0.149, 0.20)
    keep = part.notes[:3] + part.notes[15:18] + [roll]
    part.notes.append(roll)
    assert collapse_composite_hits(part, audio, SR) == 20
    assert all(n in part.notes for n in keep)
