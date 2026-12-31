"""A sung line is joined where the voice carries on, and keeps its real attacks, breaths and slides."""

from copy import deepcopy
from typing import List, Tuple

import numpy as np
import pretty_midi
import pytest
from scipy import signal

from basic_pitch.performance_voice import (
    RATE,
    audition_voices,
    compare_voice,
    connect_voice,
    follow_pitch,
    match_expression,
    played_pitch,
)
from performance_synth import fit, line, play, song

SR = 22050
# Three pitches in one vowel, a consonant, two more pitches, then a breath and a last note.
NOTES = [(60, 0.3, 0.8), (62, 0.82, 1.3), (64, 1.32, 1.8), (62, 1.9, 2.4), (60, 2.42, 2.9), (65, 3.5, 4.3)]


def _voice(notes: List[Tuple[int, float, float]], seconds: float = 5.0) -> np.ndarray:
    """Sing with continuous phase. The voice stops only at the consonant and the breath."""
    t = np.arange(round(seconds * SR)) / SR
    turns = np.array([(at, key) for key, a, b in notes for at in (a + 0.02, b - 0.02)])
    pitch = np.interp(t, turns[:, 0], turns[:, 1])
    level = np.zeros(len(t))
    for a, b in ((0.3, 1.84), (1.92, 2.9), (3.5, 4.3)):
        level = np.maximum(level, np.clip(np.minimum((t - a) / 0.02, (b - t) / 0.04), 0, 1))
    phase = np.cumsum(2 * np.pi * 440 * 2 ** ((pitch - 69) / 12) / SR)
    vowel = sum(a * np.sin(n * phase) for n, a in enumerate((0.2, 0.25, 0.12, 0.08, 0.05), start=1))
    hiss = signal.sosfilt(
        signal.butter(4, 5000, btype="highpass", fs=SR, output="sos"), np.random.default_rng(1).standard_normal(len(t))
    )
    return np.asarray(vowel * level + 0.12 * hiss * ((t > 1.83) & (t < 1.92)))


def _legato(part: pretty_midi.Instrument) -> List[Tuple[float, int]]:
    return [(round(c.time, 2), c.value) for c in part.control_changes if c.number == 68]


def test_pitch_changes_inside_a_vowel_have_no_new_attack() -> None:
    source = line("Vocals", NOTES)
    part = connect_voice(source, _voice(NOTES), SR)
    assert [n.pitch for n in part.notes] == [n.pitch for n in source.notes]
    assert part.name == "Vocals" and part.program == 53
    gaps = [b.start - a.end for a, b in zip(part.notes, part.notes[1:])]
    # Joined notes overlap for an instant. A consonant and a breath keep a gap and a fresh attack.
    assert all(gap == pytest.approx(-0.012) for gap in (gaps[0], gaps[1], gaps[3]))
    assert gaps[2] > 0.015 and gaps[4] > 0.4
    assert [value for _, value in _legato(part)] == [127, 0, 127, 0]
    assert len({n.velocity for n in part.notes[:3]}) == 1
    # A synth that ignores CC68 still plays every note, almost in its original place.
    for old, new in zip(source.notes, part.notes):
        assert abs(new.start - old.start) < 0.08
    assert not source.control_changes and not source.pitch_bends


def test_a_repeated_note_in_one_vowel_does_not_overlap_itself() -> None:
    notes = [(60, a, b) if i == 1 else (key, a, b) for i, (key, a, b) in enumerate(NOTES)]
    part = connect_voice(line("Vocals", notes), _voice(notes), SR)
    gaps = [b.start - a.end for a, b in zip(part.notes, part.notes[1:])]
    assert gaps[0] == pytest.approx(0) and gaps[1] == pytest.approx(-0.012)


def test_slides_and_vibrato_follow_the_recording_within_the_default_wheel() -> None:
    t = np.arange(3 * SR) / SR
    sway = 0.35 * np.sin(2 * np.pi * 5.5 * t) * (t > 1.2)
    bend = np.where(t < 0.5, -1.2 * (1 - np.clip((t - 0.3) / 0.2, 0, 1)), 0) + sway
    phase = np.cumsum(2 * np.pi * 440 * 2 ** ((62 + bend - 69) / 12) / SR)
    gate = (t > 0.3) & (t < 2.5)
    wave = sum(a * np.sin(n * phase) for n, a in enumerate((0.25, 0.2, 0.1, 0.05), start=1)) * gate
    source = line("Vocals", [(62, 0.32, 1.2), (62, 1.21, 2.5)])
    raw = connect_voice(source, wave, SR, tune_strength=0)
    assert not any(c.number in (6, 100, 101) for c in raw.control_changes)
    pitch = played_pitch(raw, 250) - 62
    assert pitch[34] < -0.6 and abs(pitch[60:110]).max() < 0.15
    assert np.ptp(pitch[130:230]) == pytest.approx(0.7, abs=0.2)
    # Tuning pulls the resting pitch in, and keeps a restrained vibrato.
    tuned = played_pitch(connect_voice(source, wave, SR, tune_strength=1), 250) - 62
    assert 0.1 < np.ptp(tuned[130:230]) < 0.5
    assert follow_pitch(raw, signal.resample_poly(wave, 1, 2))[1].sum() > 150


def test_other_parts_are_returned_unchanged() -> None:
    wave = _voice(NOTES)
    part = line("Vocals", NOTES)
    assert connect_voice(line("Lead", NOTES, 81), wave, SR).program == 81
    for change in ("program", "chord", "control", "silence", "single"):
        other, audio = deepcopy(part), wave
        if change == "program":
            other.program = 81
        elif change == "chord":
            other.notes[0].end = 1.2
        elif change == "control":
            other.control_changes.append(pretty_midi.ControlChange(74, 90, 0))
        elif change == "silence":
            audio = np.zeros_like(wave)
        else:
            other.notes = other.notes[:1]
        assert connect_voice(other, audio, SR) is other, change


def _reference(program: int = 85) -> Tuple[pretty_midi.Instrument, np.ndarray]:
    """Render a target voice with a swell in every note."""
    part = line("Vocals", [(62 + i % 3, 0.2 + i, 1.0 + i) for i in range(6)], program)
    for note in part.notes:
        for k in range(16):
            level = round(60 + 67 * np.sin(np.pi * (k + 1) / 17))
            part.control_changes.append(pretty_midi.ControlChange(11, level, note.start + 0.05 * k))
    return part, fit(play(song(part), [part], RATE), 7, RATE)


def _sing(track: pretty_midi.Instrument) -> np.ndarray:
    return play(song(track), [track], RATE)


def test_expression_follows_the_recorded_level() -> None:
    target, reference = _reference()
    flat = deepcopy(target)
    flat.control_changes = [pretty_midi.ControlChange(68, 127, 0.1)]
    shaped = match_expression(flat, reference, _sing)
    before, after = (compare_voice(reference, fit(_sing(track), 7, RATE)) for track in (flat, shaped))
    assert after["level_db"] < 0.5 * before["level_db"] and after["level_match"] > 0.95
    assert {c.number for c in shaped.control_changes} == {11, 68}
    assert [(n.pitch, n.start, n.end) for n in shaped.notes] == [(n.pitch, n.start, n.end) for n in flat.notes]
    assert len(flat.control_changes) == 1


def test_the_closest_voice_comes_first_and_near_ties_keep_the_default() -> None:
    part, reference = _reference(85)
    part.program = 53
    options = audition_voices(part, reference, _sing)
    assert [trial["program"] for trial, _ in options][0] == 85 and len(options) == 4
    trial, chosen = options[0]
    assert chosen.program == 85 and trial["tone_db"] < 1 and abs(trial["presence_db"]) < 1
    assert next(t for t, _ in options if t["program"] == 54)["presence_db"] < -10  # Dull beside the recording.
    same = audition_voices(part, _reference(53)[1], _sing)
    assert same[0][0]["program"] == 53
    assert not audition_voices(part, np.zeros(7 * RATE), _sing)
