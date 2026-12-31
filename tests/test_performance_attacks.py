"""A swallowed pick comes back only where it sounds, and only as the note that its own copies play."""

from typing import List, Sequence, Tuple

import numpy as np
import pretty_midi
import pytest

from basic_pitch.performance_attacks import RATE, add_attacks, recover_attacks, restore_pool
from performance_synth import line, play, song

PHRASE = (45, 52, 57, 60, 57, 52, 48, 55)
STEP = 0.2


def _picks(phrases: Sequence[Sequence[int]], start: float = 0.5) -> pretty_midi.Instrument:
    keys = [key for phrase in phrases for key in phrase]
    return line("Guitar", [(key, start + STEP * i, start + STEP * i + 0.15) for i, key in enumerate(keys)], 81)


def _wave(*tracks: pretty_midi.Instrument) -> np.ndarray:
    return play(song(*tracks), tracks, RATE)


def _without(part: pretty_midi.Instrument, *gone: int) -> pretty_midi.Instrument:
    result = pretty_midi.Instrument(part.program, name=part.name)
    result.notes = [note for i, note in enumerate(part.notes) if i not in gone]
    return result


def _found(tracks: List[pretty_midi.Instrument], pool: np.ndarray) -> List[Tuple[int, float]]:
    return [(attack.note.pitch, round(attack.note.start, 2)) for attack in recover_attacks(tracks, pool)]


def test_a_missing_pick_is_recovered_from_similar_picks() -> None:
    whole = _picks([PHRASE] * 8)
    part = _without(whole, 27)
    (attack,) = recover_attacks([part], _wave(whole))
    lost = whole.notes[27]
    assert (attack.track, attack.note.pitch) == ("Guitar", lost.pitch)
    assert attack.note.start == pytest.approx(lost.start, abs=0.02)
    assert attack.note.velocity == pytest.approx(lost.velocity, abs=15) and attack.votes >= 4
    fixed = add_attacks(part, [attack])
    assert len(fixed.notes) == len(whole.notes) and len(part.notes) == len(whole.notes) - 1


def test_a_changed_ending_keeps_its_own_notes() -> None:
    first, second = (*PHRASE[:6], 48, 55), (*PHRASE[:6], 50, 59)
    whole = _picks([first, second] * 6)
    # The seventh phrase has the first ending, and the eighth has the second.
    part = _without(whole, 55, 63)
    assert _found([part], _wave(whole)) == [(55, 11.5), (59, 13.1)]


def test_an_attack_that_separation_lost_comes_from_the_mix() -> None:
    whole = _picks([PHRASE] * 8)
    part = _without(whole, 27)
    faint = _picks([PHRASE] * 8)
    faint.notes[27].velocity = 14
    stem, mix = _wave(faint), _wave(whole)
    assert _found([part], stem) == []
    assert _found([part], restore_pool(stem, np.zeros_like(stem), mix)) == [(whole.notes[27].pitch, 5.9)]
    # A sound that belongs to the other stems must not come back as a pick.
    assert _found([part], restore_pool(stem, mix - stem, mix)) == []


def test_nothing_is_added_without_a_local_attack() -> None:
    whole = _picks([PHRASE] * 8)
    part = _without(whole, 27)
    assert _found([part], _wave(part)) == []


def test_a_unique_intro_and_ending_gain_nothing() -> None:
    whole = _picks([PHRASE] * 8, start=3.0)
    others = [(63, 0.5, 1.4), (66, 1.5, 2.4), (70, 16.5, 17.4), (61, 17.5, 18.4)]
    assert _found([whole], _wave(whole, line("Bells", others, 85))) == []


def test_a_strong_harmonic_is_not_a_second_note() -> None:
    low = _picks([PHRASE] * 8)
    high = line("Piano", [(n.pitch + 12, n.start, n.end) for n in low.notes], 81)
    pool = _wave(low)
    assert _found([_without(low, 27), _without(high, 27)], pool) == [(low.notes[27].pitch, 5.9)]


def test_a_new_attack_ends_the_note_that_it_interrupts() -> None:
    held = line("Guitar", [(57, 0.5, 2.0), (60, 0.5, 2.0)], 81)
    whole = _picks([PHRASE] * 8)
    (attack,) = recover_attacks([_without(whole, 26)], _wave(whole))
    attack.note.start, attack.note.end = 1.0, 1.1
    assert attack.note.pitch == 57
    notes = [(n.pitch, n.start, n.end) for n in add_attacks(held, [attack]).notes]
    assert notes == [(57, 0.5, 1.0), (60, 0.5, 2.0), (57, 1.0, 2.0)]


@pytest.mark.parametrize("wave", [np.zeros(RATE * 4), np.zeros(10)])
def test_silence_and_short_audio_are_safe(wave: np.ndarray) -> None:
    assert recover_attacks([_picks([PHRASE])], wave) == [] and recover_attacks([], wave) == []
