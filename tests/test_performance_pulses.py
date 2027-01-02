"""A pumping bass plays one note per swell. Plucks, melodic steps and rests are left alone."""

from typing import List, Sequence, Tuple

import numpy as np
import pretty_midi
import pytest

from basic_pitch.performance_pulses import find_swells, join_swells
from basic_pitch.performance_voice import played_pitch
from performance_synth import line

RATE = 16000
BEAT = 0.5
KEY = 41

Notes = List[Tuple[int, float, float]]


def _tone(pitch: np.ndarray, breaks: Sequence[float] = ()) -> np.ndarray:
    """Play a pitch in every sample. The phase jumps at each break, as it does when a string is struck."""
    phase = np.cumsum(2 * np.pi * 440 * 2 ** ((pitch - 69) / 12) / RATE)
    for i, time in enumerate(breaks):
        phase[round(time * RATE) :] += 2.0 + (i % 3)
    return np.asarray(np.sin(phase) + 0.3 * np.sin(3 * phase))


def _pump(beats: int, fall: float = 0.0) -> np.ndarray:
    """Hold one tone and duck it on every beat. Each swell takes 80 ms and can sag in pitch."""
    t = np.arange(round((beats * BEAT + 0.3) * RATE)) / RATE
    place = t % BEAT
    level = np.interp(place, [0, 0.08, 0.38, BEAT], [-34, 0, -4, -34])
    level[t >= beats * BEAT] = -90
    pitch = KEY + fall * np.interp(place, [0, 0.1, 0.25], [1, 1, 0])
    return np.asarray(0.5 * 10 ** (level / 20) * _tone(pitch), dtype=np.float32)


def _split(beats: int, second: int = KEY) -> Notes:
    """List what a decoder hears. It finds three attacks while the tone swells."""
    result: Notes = []
    for beat in range(beats):
        at = beat * BEAT
        result += [(second, at + 0.03, at + 0.09), (second, at + 0.09, at + 0.17), (KEY, at + 0.17, at + 0.42)]
    return result


def test_each_swell_becomes_one_note() -> None:
    beats = 12
    part = line("Bass", _split(beats), 38)
    joined = join_swells(part, _pump(beats), RATE)
    # The first and last swell have no dip on both sides, so they stay as they are.
    inner = [n for n in joined.notes if BEAT <= n.start < (beats - 1) * BEAT]
    assert len(inner) == beats - 2 and {n.pitch for n in inner} == {KEY}
    assert all(n.end - n.start > 0.35 for n in inner)
    assert len(part.notes) == 3 * beats, "the input is not changed"


def test_a_joined_note_fades_in_with_the_recording() -> None:
    joined = join_swells(line("Bass", _split(12), 38), _pump(12), RATE)
    note = next(n for n in joined.notes if n.start > 2)
    inside = [c.value for c in joined.control_changes if c.number == 11 and note.start <= c.time < note.end]
    assert inside == sorted(inside) and inside[0] < 70 and inside[-1] == 127


def test_a_downward_bend_stays_in_the_wheel() -> None:
    beats = 12
    part = line("Bass", _split(beats, KEY + 1), 38)
    joined = join_swells(part, _pump(beats, fall=1.0), RATE)
    notes = [n for n in joined.notes if BEAT <= n.start < (beats - 1) * BEAT]
    assert len(notes) == beats - 2 and {n.pitch for n in notes} == {KEY + 1}
    pitch = played_pitch(joined, round(beats * BEAT * 100))
    for note in notes:
        beat = round(note.start / BEAT - 0.05)
        assert pitch[round((beat * BEAT + 0.12) * 100)] == pytest.approx(KEY + 1, abs=0.1)
        assert pitch[round((beat * BEAT + 0.3) * 100)] == pytest.approx(KEY, abs=0.1)


@pytest.mark.parametrize("bright", [False, True])
def test_a_tone_that_is_struck_again_keeps_both_notes(bright: bool) -> None:
    """The second note starts inside a swell. Its phase breaks, or a click comes with it."""
    beats = 12
    t = np.arange(round((beats * BEAT + 0.3) * RATE)) / RATE
    again = [beat * BEAT + 0.25 for beat in range(beats)]
    level = np.interp(t % BEAT, [0, 0.03, 0.42, BEAT], [-34, 0, -4, -34])
    wave = 0.5 * 10 ** (level / 20) * _tone(np.full(len(t), float(KEY)), () if bright else again)
    if bright:
        rng = np.random.default_rng(1)
        for time in again:
            at = round(time * RATE)
            wave[at : at + 400] += 0.4 * rng.standard_normal(400) * np.exp(-np.arange(400) / 80)
    else:
        for time in again:  # A soft restart has no click. Only the phase gives it away.
            wave *= 1 - np.exp(-(((t - time) / 0.004) ** 2))
    notes = [(KEY, beat * BEAT + a, beat * BEAT + b) for beat in range(beats) for a, b in ((0.02, 0.25), (0.25, 0.44))]
    part = line("Bass", notes, 38)
    assert join_swells(part, wave.astype(np.float32), RATE) is part


def test_two_long_notes_a_semitone_apart_stay_two_notes() -> None:
    size = round(9 * RATE)
    t = np.arange(size) / RATE
    level = np.interp(t % 1.5, [0, 0.05, 1.3, 1.5], [-34, 0, -3, -34])
    pitch = KEY + (t % 1.5 >= 0.7)
    wave = (0.5 * 10 ** (level / 20) * _tone(pitch.astype(float))).astype(np.float32)
    notes = [
        (KEY + k, 1.5 * bar + a, 1.5 * bar + b) for bar in range(6) for k, a, b in ((0, 0.03, 0.7), (1, 0.7, 1.35))
    ]
    part = line("Bass", notes, 38)
    assert join_swells(part, wave, RATE) is part


def test_ripples_in_a_rest_are_not_swells() -> None:
    level = np.full(1200, -12.0)
    level[300:900] = -70 + 8 * np.sin(np.arange(600) / 6)
    level[1000:1010] = level[1100:1110] = -40
    swells = find_swells(level)
    assert len(swells) == 2 and 300 <= swells[0][0] < 900, "the whole rest is one dip"
    assert 1000 <= swells[1][0] < 1010 and 1100 <= swells[1][1] < 1110
    assert find_swells(np.zeros(5)) == []


def test_silence_chords_and_drums_are_left_alone() -> None:
    wave = _pump(6)
    chord = line("Bass", [(41, 0.5, 1.5), (48, 0.6, 1.4)], 38)
    drums = pretty_midi.Instrument(0, is_drum=True, name="Drums")
    drums.notes = [pretty_midi.Note(90, 36, t, t + 0.1) for t in (0.5, 1.0)]
    assert join_swells(chord, wave, RATE) is chord
    assert join_swells(drums, wave, RATE) is drums
    part = line("Bass", _split(6), 38)
    assert join_swells(part, np.zeros_like(wave), RATE) is part
