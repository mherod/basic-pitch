"""Check that repeated chord cleanup preserves genuinely re-articulated notes."""

from typing import Tuple

import numpy as np
import pretty_midi
import pytest

from basic_pitch.performance_chords import perform_chords


def _example(rate: int, picked: bool = False) -> Tuple[pretty_midi.Instrument, np.ndarray]:
    part = pretty_midi.Instrument(25, name="Guitar")
    audio = np.zeros(rate * 5)
    t = np.arange(rate) / rate
    key = 57
    phase = 2 * np.pi * pretty_midi.note_number_to_hz(key) * t
    chord = np.sin(phase) + 0.8 * np.sin(7 * phase) + np.sin(phase * 2 ** (7 / 12))
    for index in range(4):
        start = 0.15 + 1.2 * index
        a = round(rate * start)
        audio[a : a + rate] = chord * np.exp(-4 * t)
        for offset, pitch in [(0, key), (0, key + 7), (0, key + 34), (0.25, key), (0.51, key)]:
            part.notes.append(pretty_midi.Note(82, pitch, start + offset, start + offset + 0.12))
        if picked:
            pos = a + round(0.70 * rate)
            audio[pos : pos + rate // 5] += (0.2 * np.sin(phase) * np.exp(-8 * t))[: rate // 5]
            part.notes.append(pretty_midi.Note(44, key, start + 0.70, start + 0.86))
        part.pitch_bends.append(pretty_midi.PitchBend(700, start + 0.3))
    return part, audio


@pytest.mark.parametrize("rate", [22050, 44100])
def test_regroups_fragments_and_bright_harmonics(rate: int) -> None:
    part, audio = _example(rate)
    result = perform_chords(part, audio, rate)
    assert result.name == part.name and result.program == part.program
    assert [note.pitch for note in result.notes] == [57, 64] * 4
    assert all(0.25 < n.end - n.start < 0.75 for n in result.notes)
    assert all(n.velocity == 82 for n in result.notes)
    assert all(bend.pitch == 0 for bend in result.pitch_bends)
    assert len(part.notes) == 20 and part.pitch_bends[0].pitch == 700


def test_soft_picking_remains_separate() -> None:
    part, audio = _example(22050, picked=True)
    result = perform_chords(part, audio, 22050)
    assert len(result.notes) == 12
    assert len([n for n in result.notes if n.velocity == 44]) == 4


def test_a_single_chord_is_not_repeat_evidence() -> None:
    part, audio = _example(22050)
    audio[22050:] = 0
    assert perform_chords(part, audio, 22050) is part


def test_one_fragmented_chord_among_clean_repeats_is_not_enough() -> None:
    part, audio = _example(22050)
    part.notes = [n for i, n in enumerate(part.notes) if i < 5 or i % 5 < 2]
    assert perform_chords(part, audio, 22050) is part


def test_unrelated_notes_cannot_be_rewritten_by_another_instruments_attacks() -> None:
    part, audio = _example(22050)
    for note in part.notes:
        note.pitch += 12
    assert perform_chords(part, audio, 22050) is part


def test_unaffected_later_phrase_keeps_its_notes_and_bends() -> None:
    part, audio = _example(22050)
    part.notes.append(pretty_midi.Note(55, 74, 6.2, 6.4))
    part.pitch_bends.append(pretty_midi.PitchBend(-512, 6.3))
    result = perform_chords(part, np.pad(audio, (0, 44100)), 22050)
    assert result.notes[-1].start == 6.2
    assert result.pitch_bends[-1].pitch == -512
    assert result.pitch_bends[-1].time == 6.3


def test_retains_separate_bright_attacks_in_a_continuous_resonance() -> None:
    rate = 22050
    part = pretty_midi.Instrument(25)
    t = np.arange(rate * 7) / rate
    wave = 0.7 * np.sin(2 * np.pi * 440 * t)
    for start in (0.4, 2.4, 4.4):
        wave += np.sin(2 * np.pi * 2200 * t) * np.exp(-20 * np.maximum(0, t - start)) * (t >= start)
    for i in range(30):
        part.notes.append(pretty_midi.Note(80, 69, 0.4 + 0.2 * i, 0.59 + 0.2 * i))
    result = perform_chords(part, wave, rate)
    assert len(result.notes) == 3
    assert [n.start for n in result.notes] == pytest.approx([0.4, 2.4, 4.4], abs=0.12)
