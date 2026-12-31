"""A synthetic repeated vocal glide and negative controls."""

import numpy as np
import pretty_midi
import pytest

from basic_pitch.performance_vocal_fx import perform_vocal_fx


def _source() -> pretty_midi.Instrument:
    part = pretty_midi.Instrument(program=53, name="Vocals")
    for start in (1, 5, 9):
        for i in range(8):
            t = start + i * 0.12
            part.notes.append(pretty_midi.Note(90, 64, t, t + 0.1))
        part.pitch_bends.append(pretty_midi.PitchBend(777, start + 0.1))
    return part


def _sweep(rate: int) -> np.ndarray:
    t = np.arange(rate) / rate
    phase = 2 * np.pi * np.cumsum(330 + 50 * np.exp(-6 * t)) / rate
    return np.asarray((0.8 * np.sin(phase) + 0.25 * np.sin(2 * phase)) * np.exp(-1.6 * t))


@pytest.mark.parametrize("rate", [22050, 44100])
def test_vocal_samples_preserve_dynamics_and_unrelated_notes(rate: int) -> None:
    original = _source()
    original.notes.append(pretty_midi.Note(100, 66, 11.4, 11.6))
    original.pitch_bends.append(pretty_midi.PitchBend(600, 11.45))
    audio = np.zeros(rate * 16)
    for start, gain in [(1, 1.0), (5, 0.75), (9, 1.0), (13, 0.85)]:
        audio[rate * start : rate * (start + 1)] = gain * _sweep(rate)
    result = perform_vocal_fx(original, audio, rate)
    assert result is not original
    assert result.name == original.name and result.program == original.program
    assert len(result.notes) == 5
    assert len(original.notes) == 25 and original.pitch_bends[-1].pitch == 600
    assert result.notes[3].start == 11.4 and result.notes[3].pitch == 66
    assert next(b.pitch for b in result.pitch_bends if b.time == 11.45) == 100
    assert result.notes[-1].start == pytest.approx(13, abs=0.025)
    first = result.notes[0]
    bends = [b.pitch for b in result.pitch_bends if first.start <= b.time <= first.end]
    assert first.pitch == 64 and bends[0] > bends[-2] and bends[-1] == 0
    assert max(abs(value) for value in bends) <= 8192
    assert len({c.value for c in result.control_changes}) > 5
    assert result.control_changes[-1].value == 127


def test_preserve_structured_lead_existing_expression_and_dense_audio() -> None:
    rate = 8000
    repeated = np.tile(np.r_[np.zeros(rate), _sweep(rate), np.zeros(rate * 2)], 3)
    lead = _source()
    for i, n in enumerate(lead.notes):
        n.pitch += i % 5
    assert perform_vocal_fx(lead, repeated, rate) is lead
    source = _source()
    assert perform_vocal_fx(source, np.tile(_sweep(rate), 12), rate) is source
    source.control_changes.append(pretty_midi.ControlChange(11, 89, 0))
    assert perform_vocal_fx(source, repeated, rate) is source


def test_unrelated_syllables_and_repeated_unvoiced_noise_bypass() -> None:
    rate = 8000
    part = _source()
    rng = np.random.default_rng(77)
    noise = rng.normal(0, 0.2, rate)
    t = np.arange(rate) / rate
    for unvoiced in [False, True]:
        audio = np.zeros(12 * rate)
        for start in (1, 5, 9):
            syllable = np.sin(2 * np.pi * (330 * t + start * t**2 * 15)) * np.sin(np.pi * t) ** 2
            audio[start * rate : (start + 1) * rate] = noise if unvoiced else syllable
        assert perform_vocal_fx(part, audio, rate) is part
