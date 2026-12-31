"""Check low-brass grouping against detached tones and plucked-string controls."""

from typing import Tuple

import numpy as np
import pretty_midi
import pytest

from basic_pitch.performance_brass import perform_brass


def _attacks(sample_rate: int, style: str) -> Tuple[pretty_midi.Instrument, np.ndarray]:
    source = pretty_midi.Instrument(26, name="Guitar")
    audio = np.zeros(sample_rate * 4)
    t = np.arange(int(sample_rate * 0.23)) / sample_rate
    swell = np.interp(t, (0, 0.045, 0.090, 0.18), (0, 1, 0.86, 0))
    for i, key in enumerate([43, 48, 43, 48, 43, 48, 43, 48]):
        start = 0.12 + i * 0.45
        first = round(start * sample_rate)
        phase = 2 * np.pi * t * pretty_midi.note_number_to_hz(key)
        tone = sum(gain * np.sin(h * phase) for h, gain in enumerate((0.7, 1, 0.8, 0.5, 0.4), 1))
        if style == "sine":
            tone = np.sin(phase)
        envelope = np.minimum(1, t / 0.004) * np.exp(-t / 0.06) if style == "pluck" else swell
        audio[first : first + len(t)] = (0.2 + i * 0.02) * tone * envelope
        for offset in (0, 12, 19):
            source.notes.append(pretty_midi.Note(75, key + offset, start + 0.02, start + 0.17))
    source.pitch_bends.append(pretty_midi.PitchBend(376, 0.14))
    return source, audio


@pytest.mark.parametrize("rate", [22050, 44100])
def test_groups_bright_overtones_into_measured_roots(rate: int) -> None:
    source, audio = _attacks(rate, "brass")
    result = perform_brass(source, audio, rate)
    assert (result.program, result.name) == (58, "Low brass")
    assert [note.pitch for note in result.notes] == [43, 48] * 4
    for i, note in enumerate(result.notes):
        assert note.start == pytest.approx(0.12 + i * 0.45, abs=0.025)
        assert 0.13 < note.end - note.start < 0.19
    assert result.notes[0].velocity < result.notes[-1].velocity
    assert not result.pitch_bends
    assert len(source.notes) == 24 and source.program == 26 and len(source.pitch_bends) == 1


def test_repetition_does_not_fill_a_silent_gap() -> None:
    rate = 22050
    source, audio = _attacks(rate, "brass")
    audio[rate : round(1.4 * rate)] = 0
    result = perform_brass(source, audio, rate)
    assert len(result.notes) == 7
    assert not any(1 < note.start < 1.4 for note in result.notes)


@pytest.mark.parametrize("style", ["sine", "pluck", "silence", "isolated", "unrelated"])
def test_keep_original_when_evidence_is_weak(style: str) -> None:
    rate = 22050
    source, audio = _attacks(rate, style)
    if style == "silence":
        audio.fill(0)
    elif style == "isolated":
        audio[rate:] = 0
    elif style == "unrelated":
        for note in source.notes:
            note.pitch = 86
    assert perform_brass(source, audio, rate) is source
