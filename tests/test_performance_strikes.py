"""Similar drum hits settle each other's labels. Good hits keep their time, and a leak gains no hit."""

from copy import deepcopy
from typing import List, Tuple

import numpy as np
import pretty_midi
import pytest

from basic_pitch.performance_strikes import (
    RATE,
    align_strikes,
    find_attacks,
    match_strikes,
    scale_strikes,
    settle_kicks,
    split_strikes,
    tally,
)
from performance_synth import beat, line, play, song


def _wave(*tracks: pretty_midi.Instrument) -> np.ndarray:
    return play(song(*tracks), tracks, RATE)


def _hits(part: pretty_midi.Instrument) -> List[Tuple[int, float]]:
    return [(note.pitch, round(note.start, 2)) for note in part.notes]


def test_a_correct_part_stays_as_it_is() -> None:
    part = beat(8)
    matched = match_strikes(part, _wave(part))
    assert not any(tally(part, matched).values())
    assert len(find_attacks(_wave(part))) == 8 * 8


def test_a_missing_hit_and_a_wrong_label_follow_the_same_sounds() -> None:
    played = beat(8)
    part = deepcopy(played)
    lost = next(n for n in part.notes if n.pitch == 38 and n.start > 6)
    part.notes.remove(lost)
    wrong = next(n for n in part.notes if n.pitch == 36 and n.start > 10)
    wrong.pitch = 38
    extra = pretty_midi.Note(90, 39, wrong.start, wrong.end)
    part.notes.append(extra)
    fixed = match_strikes(part, _wave(played))
    assert _hits(fixed) == _hits(played)
    new = next(n for n in fixed.notes if n.pitch == 38 and abs(n.start - lost.start) < 0.03)
    assert new.velocity == pytest.approx(lost.velocity, abs=15)


def test_a_kick_gets_its_hat_only_where_the_recording_is_bright() -> None:
    played = beat(8)
    under = [
        n for n in played.notes if n.pitch == 42 and any(k.pitch == 36 and k.start == n.start for k in played.notes)
    ]
    part = deepcopy(played)
    part.notes = [n for n in played.notes if n not in under]
    assert len(under) == 8 and _hits(split_strikes(part, _wave(played))) == _hits(played)
    assert _hits(split_strikes(part, _wave(part))) == _hits(part)


def test_a_ripple_in_a_long_kick_is_not_another_kick() -> None:
    played = beat(8, 25)
    wave = _wave(played)
    wave = wave * (1 + 0.3 * np.sin(2 * np.pi * 7 * np.arange(len(wave)) / RATE)).astype(np.float32)
    part = deepcopy(played)
    ripples = [n.start + 0.125 for n in played.notes if n.pitch == 36]
    part.notes += [pretty_midi.Note(90, 36, time, time + 0.05) for time in ripples]
    assert len(ripples) == 24 and _hits(settle_kicks(part, wave)) == _hits(played)


def test_a_kick_under_a_snare_is_found_and_a_lone_snare_gets_none() -> None:
    played = beat(8)
    hidden = [pretty_midi.Note(94, 36, n.start, n.end) for n in played.notes if n.pitch == 38][::3]
    part = deepcopy(played)
    played.notes += hidden
    settled = settle_kicks(part, _wave(played))
    assert sorted(_hits(settled)) == sorted(_hits(played))
    assert settled.notes is not part.notes and _hits(settle_kicks(part, _wave(part))) == _hits(part)


def test_a_hat_that_was_called_a_kick_becomes_a_hat() -> None:
    played = beat(8)
    part = deepcopy(played)
    wrong = [n for n in part.notes if n.pitch == 42 and round((n.start - 0.1) % 2, 2) == 0.25][:3]
    for note in wrong:
        note.pitch = 36
    assert len(wrong) == 3 and _hits(settle_kicks(part, _wave(played))) == _hits(played)


def test_a_leak_from_another_stem_gains_no_hit() -> None:
    part = beat(8)
    leak = line("Lead", [(60 + 3 * i, 16.6 + 0.7 * i, 17.1 + 0.7 * i) for i in range(5)], 81)
    assert not any(tally(part, match_strikes(part, _wave(part, leak))).values())


def test_each_sound_keeps_its_natural_offset() -> None:
    played = beat(8)
    for note in played.notes:
        if note.pitch == 42:
            note.start += 0.014
    part = beat(8)
    aligned = align_strikes(part, _wave(played), _wave(part))
    covered = {round(note.start, 2) for note in part.notes if note.pitch == 38}
    for note, real in zip(sorted(aligned.notes, key=_order), sorted(played.notes, key=_order)):
        # The noise of a snare hides a hat that follows it, so that hat stays with the snare.
        wanted = real.start - 0.014 if note.pitch == 42 and round(real.start - 0.014, 2) in covered else real.start
        assert note.start == pytest.approx(wanted, abs=0.005)
        assert note.velocity == real.velocity
    # A hit without an attack of its own in the recording has nothing to follow.
    lone = deepcopy(part)
    lone.notes.append(pretty_midi.Note(100, 42, 17.0, 17.05))
    assert align_strikes(lone, _wave(played), _wave(lone)).notes[-1].start == 17.0


def _order(note: pretty_midi.Note) -> Tuple[int, float]:
    return note.pitch, note.start


def test_a_fade_follows_the_recording_and_a_silent_hit_goes() -> None:
    played = beat(8)
    for note in played.notes:
        if note.start > 12.09:
            note.velocity = round(note.velocity * 0.35)
    part = beat(8)
    part.notes.append(pretty_midi.Note(100, 36, 17.0, 17.05))
    scaled = scale_strikes(part, np.pad(_wave(played), (0, RATE)))
    assert all(note.start < 17 for note in scaled.notes) and len(scaled.notes) == len(played.notes)
    for note, real in zip(scaled.notes, played.notes):
        # Where a kick covers a hat, only the louder one can be measured.
        if note.pitch in (36, 38):
            assert note.velocity == pytest.approx(real.velocity, abs=15)


def test_silence_and_pitched_tracks_are_left_alone() -> None:
    part, lead = beat(8), line("Lead", [(60, 0, 1)])
    silence = np.zeros(RATE * 17)
    assert match_strikes(part, silence) is part and scale_strikes(part, silence) is part
    assert align_strikes(part, silence, silence) is part and match_strikes(lead, _wave(part)) is lead
