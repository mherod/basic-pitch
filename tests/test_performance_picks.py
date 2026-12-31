"""A struck note starts at an attack in its stem. A held one, a real rest and a real repeat stay as they are."""

from copy import deepcopy
from typing import List, Sequence, Tuple

import numpy as np
import pretty_midi
import pytest

from basic_pitch import performance_evaluation as ev
from basic_pitch.note_creation import set_bend_range
from basic_pitch.performance_picks import find_picks, rock_guitars, settle_picks, shift_notes, sound_delay
from performance_synth import line, play, song

TIMES = [round(0.5 + 0.4 * i, 2) for i in range(16)]
KEYS = (45, 52, 57, 60)


def _attacks(times: Sequence[float], strengths: Sequence[float] = ()) -> np.ndarray:
    """Draw a small peak every time a string is struck."""
    curve = np.zeros(900)
    for time, strength in zip(times, strengths or [1.0] * len(times)):
        at = round(time * 100)
        curve[at - 1 : at + 2] += np.array([0.5, 1.0, 0.5]) * strength
    return curve


def _struck(length: float = 0.35) -> List[Tuple[int, float, float]]:
    return [(KEYS[i % 4], t, t + length) for i, t in enumerate(TIMES)]


def _starts(track: pretty_midi.Instrument) -> List[float]:
    return sorted(note.start for note in track.notes)


def test_pieces_of_one_ringing_string_become_one_note_at_its_attack() -> None:
    pieces = [(key, t + a, t + b) for key, t, _ in _struck() for a, b in ((0.02, 0.2), (0.21, 0.35))]
    settled = settle_picks(line("Guitar", pieces, 25), _attacks(TIMES))
    assert _starts(settled) == pytest.approx(TIMES, abs=0.002)
    assert [round(note.end - note.start, 2) for note in settled.notes] == [0.35] * len(TIMES)


def test_a_string_that_is_struck_again_and_a_played_rest_both_stay() -> None:
    repeated = [(45, t, t + 0.38) for t in TIMES]
    assert len(settle_picks(line("Guitar", repeated, 25), _attacks(TIMES)).notes) == len(TIMES)
    # The last note comes back after a rest, too softly to show an attack.
    late = [*_struck(), (KEYS[3], TIMES[-1] + 0.6, TIMES[-1] + 0.9)]
    settled = settle_picks(line("Guitar", late, 25), _attacks(TIMES))
    assert len(settled.notes) == len(TIMES) + 1
    assert settled.notes[-1].velocity < settled.notes[-2].velocity


def test_a_soft_pickup_and_a_long_release_survive() -> None:
    notes = [(40, 0.1, 0.3), *_struck(), (33, TIMES[-1] + 0.4, TIMES[-1] + 2.4)]
    settled = settle_picks(line("Bass", notes, 38), _attacks([*TIMES, TIMES[-1] + 0.4]), renew=True)
    first, last = min(settled.notes, key=lambda n: n.start), max(settled.notes, key=lambda n: n.start)
    assert (first.pitch, first.start) == (40, 0.1)
    assert last.pitch == 33 and last.end == pytest.approx(TIMES[-1] + 2.4)


def test_loudness_follows_the_attacks_as_far_as_the_depth_allows() -> None:
    strengths = [1.0, 0.6] * 8
    part, curve = line("Guitar", _struck(), 25), _attacks(TIMES, strengths)
    ranges = []
    for depth in (0.0, 0.5, 1.0):
        loud = [note.velocity for note in settle_picks(part, curve, depth).notes]
        ranges.append(max(loud) - min(loud))
    assert ranges[0] == 0 < ranges[1] < ranges[2]


def test_a_bass_can_strike_one_held_note_again() -> None:
    held = line("Bass", [(33, t, t + 0.8) for t in TIMES[::2]], 38)
    curve = _attacks(TIMES)
    assert len(settle_picks(held, curve).notes) == 8
    settled = settle_picks(held, curve, renew=True)
    assert _starts(settled) == pytest.approx(TIMES, abs=0.002)
    ordered = sorted(settled.notes, key=lambda n: n.start)
    assert all(a.end <= b.start + 1e-6 for a, b in zip(ordered, ordered[1:]))


def test_a_held_part_is_left_alone() -> None:
    pad = line("Strings", [(60, 0.93 + i, 1.8 + i) for i in range(6)], 48)
    assert settle_picks(pad, _attacks(TIMES[:4])) is pad
    assert settle_picks(pad, np.zeros(900)) is pad
    assert not len(find_picks(np.zeros(900))[0])


def test_a_sound_that_speaks_late_starts_earlier() -> None:
    part = line("Lead", _struck(), 81)
    late = deepcopy(part)
    for note in late.notes:
        note.start += 0.03
        note.end += 0.03
    wave = play(song(late), [late], ev._RATE)
    delay = sound_delay(part, ev._features(wave).attacks)
    assert delay == pytest.approx(0.03, abs=0.006)
    assert _starts(shift_notes(part, delay)) == pytest.approx([t - delay for t in TIMES], abs=1e-6)
    early = shift_notes(line("Lead", [(60, 0.01, 0.4)], 81), 0.03).notes[0]
    assert early.start == 0 and early.end == 0.4


@pytest.mark.parametrize("delay", [0.0, 0.01, 0.09])
@pytest.mark.parametrize("step", [0.12, 0.4])
def test_the_delay_of_a_soft_sound_is_not_taken_from_the_next_note(delay: float, step: float) -> None:
    times = [round(0.5 + step * i, 2) for i in range(16)]
    part = line("Bass", [(40, t, t + 0.9 * step) for t in times], 79)
    assert sound_delay(part, _attacks([t + delay for t in times])) == pytest.approx(delay, abs=0.003)


def test_slides_and_swells_move_with_their_notes() -> None:
    part = line("Bass", [(KEYS[i % 4], t + (0.03 if i % 2 else -0.02), t + 0.35) for i, t in enumerate(TIMES)], 33)
    part.control_changes = [pretty_midi.ControlChange(7, 90, 0.0)]
    offsets = (0.0, 0.05, 0.1, 0.2)
    for note in part.notes:
        part.pitch_bends += [pretty_midi.PitchBend(round(2000 * o), note.start + o) for o in offsets]
        part.control_changes.append(pretty_midi.ControlChange(11, 80, note.start + 0.1))
    set_bend_range(part, 12, 1 / 1920)
    setup = [(c.number, c.time) for c in part.control_changes if c.number != 11]
    for moved in (settle_picks(part, _attacks(TIMES)), shift_notes(part, 0.04), shift_notes(part, -0.04)):
        starts = _starts(moved)
        assert starts != pytest.approx(_starts(part), abs=0.01)
        assert [b.time for b in moved.pitch_bends] == pytest.approx([s + o for s in starts for o in offsets], abs=1e-6)
        swells = [c.time for c in moved.control_changes if c.number == 11]
        assert swells == pytest.approx([s + 0.1 for s in starts], abs=1e-6)
        assert [(c.number, c.time) for c in moved.control_changes if c.number != 11] == setup


def test_rock_guitars_keep_every_note() -> None:
    chords = [(key, t, t + 0.9) for t in (0.5, 1.5) for key in (40, 47, 52)]
    part = line("Guitar", [*chords, *((45, 3 + 0.2 * i, 3.1 + 0.2 * i) for i in range(4))], 25)
    part.control_changes.append(pretty_midi.ControlChange(7, 90, 0.0))
    parts = rock_guitars(part, 0.5)
    assert [(p.name, p.program, len(p.notes)) for p in parts] == [
        ("Guitar", 28, 4),
        ("Driven guitar left", 30, 2),
        ("Driven guitar right", 26, 2),
        ("Driven guitar middle", 29, 2),
    ]
    together = sorted((n.start, n.pitch, n.end, n.velocity) for p in parts for n in p.notes)
    assert together == sorted((n.start, n.pitch, n.end, n.velocity) for n in part.notes)
    assert all(any(c.number == 7 and c.value == 90 for c in p.control_changes) for p in parts)
    # A part that is driven throughout still answers to the name of the track.
    assert rock_guitars(line("Guitar", chords, 25), 0.5)[0].name == "Guitar"
    assert [p.program for p in rock_guitars(part, float("inf"))] == [28]
