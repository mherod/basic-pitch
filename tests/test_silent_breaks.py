"""A break is part of the arrangement. Repeats that play through it are not evidence against it."""

from typing import Dict, List, Tuple

import numpy as np
import pretty_midi
import pytest

from basic_pitch.performance import arrange
from basic_pitch.silent_breaks import clear_breaks, find_breaks
from performance_synth import beat, fit, line, play, song

RATE = 16000
SECONDS = 24
PLUCKS = (48, 55, 52, 60)
DROPOUT = (9.0, 10.0)


def _repeats() -> Tuple[pretty_midi.Instrument, pretty_midi.Instrument]:
    """Six copies of a two-bar phrase, four seconds each, over a steady beat."""
    notes = [(PLUCKS[i % 4], 0.05 + 0.5 * i, 0.05 + 0.5 * i + 0.45) for i in range(2 * SECONDS - 1)]
    return line("Piano", notes, 0), beat(SECONDS // 2)


def _dropout(wave: np.ndarray, span: Tuple[float, float] = DROPOUT) -> np.ndarray:
    result = wave.copy()
    result[round(span[0] * RATE) : round(span[1] * RATE)] = 0
    return result


def _audio(*tracks: pretty_midi.Instrument) -> List[np.ndarray]:
    return [fit(play(song(*tracks), [track], RATE), SECONDS, RATE) for track in tracks]


def _sounding(track: pretty_midi.Instrument, start: float, end: float) -> List[pretty_midi.Note]:
    return [n for n in track.notes if n.end > start + 0.03 and n.start < end - 0.07]


def test_a_break_late_in_a_song_is_found_on_time() -> None:
    # A frame of 10 ms is not a whole number of samples at this rate.
    rate = 22050
    tracks = _repeats()
    mix = np.tile(fit(play(song(*tracks), tracks, rate), SECONDS, rate), 9)
    mix[round(201.0 * rate) : round(202.0 * rate)] = 0
    assert np.allclose(find_breaks(mix, rate), [(201.0, 202.05)], atol=0.03)


def test_only_a_silence_inside_the_music_is_a_break() -> None:
    piano, drums = _audio(*_repeats())
    mix = piano + drums
    assert find_breaks(mix, RATE) == []
    # The sound returns with the next note.
    assert np.allclose(find_breaks(_dropout(mix), RATE), [(9.0, 10.05)], atol=0.02)
    # The gaps between plucks, the space around the song and a moment of quiet playing all stay.
    assert find_breaks(_dropout(mix, (0, 3)), RATE) == []
    assert find_breaks(_dropout(mix, (20, SECONDS)), RATE) == []
    quieter = mix.copy()
    quieter[round(9 * RATE) : round(10 * RATE)] *= 0.1
    assert find_breaks(quieter, RATE) == []
    assert find_breaks(np.zeros(RATE * 4), RATE) == [] and find_breaks(np.zeros(9), RATE) == []


def test_a_long_or_a_very_short_silence_is_not_a_break() -> None:
    piano, drums = _audio(*_repeats())
    mix = piano + drums
    assert find_breaks(_dropout(mix, (9, 9.1)), RATE) == []
    assert find_breaks(_dropout(mix, (6, 14)), RATE) == []


def test_a_fade_is_not_a_break() -> None:
    piano, drums = _audio(*_repeats())
    fade = np.interp(np.arange(len(piano)) / RATE, [0, 8, 14, SECONDS], [1, 1, 0.0005, 0.0005])
    assert find_breaks((piano + drums) * fade, RATE) == []


def test_notes_stop_for_the_break_and_return_with_the_sound() -> None:
    held = line("Pad", [(60, 7.0, 12.0), (64, 9.3, 9.6), (67, 9.5, 11.0), (69, 9.97, 11.0), (72, 3.0, 4.0)])
    cleared = clear_breaks(held, [DROPOUT])
    assert [(n.pitch, n.start, n.end) for n in sorted(cleared.notes, key=lambda n: (n.pitch, n.start))] == [
        (60, 7.0, 9.0),
        (60, 10.0, 12.0),
        (67, 10.0, 11.0),
        (69, 9.97, 11.0),
        (72, 3.0, 4.0),
    ]
    assert len(held.notes) == 5 and held.notes[0].end == 12.0
    assert clear_breaks(cleared, [DROPOUT]) is cleared
    assert clear_breaks(held, []) is held


@pytest.mark.parametrize("protected", [(), ("piano",)])
def test_every_repeat_but_one_plays(protected: Tuple[str, ...]) -> None:
    piano, drums = _repeats()
    tracks = {"piano": piano, "drums": drums}
    whole: Dict[str, np.ndarray] = dict(zip(tracks, _audio(piano, drums)))
    usual = {**tracks, **arrange(tracks, whole, RATE, 120, protected)}
    changes = arrange(tracks, {name: _dropout(wave) for name, wave in whole.items()}, RATE, 120, protected)
    for key in tracks:
        assert _sounding(usual[key], *DROPOUT)
        assert not _sounding(changes[key], *DROPOUT)
        # The same place in the other copies keeps its notes.
        for start in (1, 5, 13, 17):
            assert len(_sounding(changes[key], start, start + 1)) == len(_sounding(usual[key], start, start + 1))
