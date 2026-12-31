"""Singing follows the recorded phrasing and respects the existing arrangement."""

from typing import Tuple

import numpy as np
import pretty_midi
import pytest

from basic_pitch.performance import arrange
from basic_pitch.performance_singing import refine_singing


def _fragments(rate: int) -> Tuple[pretty_midi.Instrument, np.ndarray]:
    part = pretty_midi.Instrument(53, name="Vocals")
    audio = np.zeros(8 * rate)
    for j in range(10):
        # Each vowel has five decoder attacks, one on a strong second harmonic.
        key = 62 if j % 3 == 0 else 65
        onset = 0.12 + j * 0.75
        t = np.arange(round(0.55 * rate)) / rate
        angle = t * 2 * np.pi * pretty_midi.note_number_to_hz(key + 0.18)
        vowel = 0.13 * np.sin(angle) + 0.21 * np.sin(2 * angle) + 0.07 * np.sin(3 * angle)
        left = round(onset * rate)
        audio[left : left + len(t)] = vowel
        for i in range(5):
            start = onset + 0.03 + i * 0.1
            part.notes.append(pretty_midi.Note(90, key + (12 if i == 2 else 0), start, start + 0.097))
    return part, audio


@pytest.mark.parametrize("rate", [22050, 44100])
def test_acoustic_starts_and_pitch_continuity(rate: int) -> None:
    part, audio = _fragments(rate)
    result = refine_singing(part, audio, rate, 120)
    assert len(result.notes) == 10
    assert len(part.notes) == 50 and not part.control_changes
    assert result.name == part.name and result.program == 53
    for i, note in enumerate(result.notes):
        onset = 0.12 + i * 0.75
        assert onset - 0.045 <= note.start <= onset
        assert note.end == pytest.approx(onset + 0.55, abs=0.04)
        assert note.pitch == part.notes[5 * i].pitch
        assert any(b.time == note.end and b.pitch == 0 for b in result.pitch_bends)
    assert 0 < max(abs(b.pitch) for b in result.pitch_bends) <= 910
    assert {c.number for c in result.control_changes} == {11}
    assert all(0 < c.value < 128 for c in result.control_changes)


def test_sung_reattack_and_tuning_control() -> None:
    part, audio = _fragments(22050)
    audio[round(0.36 * 22050) : round(0.41 * 22050)] *= 0.05
    raw = refine_singing(part, audio, 22050, 120, tune_strength=0)
    centered = refine_singing(part, audio, 22050, 120, tune_strength=1)
    assert len(raw.notes) == len(centered.notes) == 11
    assert raw.notes[0].pitch == raw.notes[1].pitch
    assert 0.33 < raw.notes[0].end < raw.notes[1].start < 0.42
    assert max(abs(b.pitch) for b in raw.pitch_bends) > 600
    assert all(b.pitch == 0 for b in centered.pitch_bends)


def test_unrelated_audio_and_polyphony_keep_the_input() -> None:
    part, audio = _fragments(22050)
    assert refine_singing(part, np.zeros_like(audio), 22050, 120) is part
    assert refine_singing(part, np.roll(audio, 3 * 22050 // 4), 22050, 120) is part
    assert refine_singing(part, audio, 22050, 0) is part
    part.notes[0].end = 1.0
    assert refine_singing(part, audio, 22050, 120) is part
    part.notes[0].end = 0.24
    part.control_changes.append(pretty_midi.ControlChange(11, 100, 0))
    assert refine_singing(part, audio, 22050, 120) is part


def test_performance_protects_extracted_sounds_and_forwards_tuning() -> None:
    part, audio = _fragments(22050)
    tracks, stems = {"vocals": part}, {"vocals": audio}
    assert not arrange(tracks, stems, 22050, 120, protected={"vocals"})
    resting = {}
    for strength in (0.0, 1.0):
        voice = arrange(tracks, stems, 22050, 120, tune_strength=strength)["vocals"]
        assert len(voice.notes) == 10
        # Full tuning centers every held note. Small movements around it are kept.
        held = [[b.pitch for b in voice.pitch_bends if n.start + 0.1 < b.time < n.end - 0.1] for n in voice.notes]
        resting[strength] = [np.median(bends) / 4096 for bends in held]
    assert resting[0.0] == pytest.approx([0.18] * 10, abs=0.03)
    assert resting[1.0] == pytest.approx([0] * 10, abs=0.02)
