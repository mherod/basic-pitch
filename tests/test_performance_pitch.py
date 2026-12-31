"""Synthetic, pitch-controlled checks for the optional lead and sub-bass performance tracks."""

from typing import Tuple

import numpy as np
import pretty_midi
import pytest

from basic_pitch.performance_pitch import _phrases, perform_bass, perform_lead


def _tone(wave: np.ndarray, sr: int, start: float, length: float, hz: float, target: float) -> None:
    times = np.arange(round(length * sr)) / sr
    phase = np.cumsum(hz + (target - hz) * times / length) * (2 * np.pi / sr)
    loc = round(start * sr)
    wave[loc : loc + len(times)] = 0.15 * np.sin(phase)


def _lead(sr: int, repeats: bool = True, glide: bool = True) -> Tuple[pretty_midi.Instrument, np.ndarray]:
    source = pretty_midi.Instrument(53, name="Vocals")
    wave = np.zeros(sr * 4, dtype=np.float32)
    for t in (0.2, 1.2) if repeats else (0.2,):
        _tone(wave, sr, t, 0.48, 490, 305 if glide else 490)
        # A decoder turns each smooth fall into a staircase.
        for j in range(6):
            source.notes.append(pretty_midi.Note(90, 71 - j, t + j * 0.08, t + (j + 1) * 0.08))
        _tone(wave, sr, t + 0.58, 0.12, 490, 490)
        source.notes.append(pretty_midi.Note(88, 71, t + 0.58, t + 0.70))
        source.pitch_bends.append(pretty_midi.PitchBend(257, t + 0.10))
    _tone(wave, sr, 3.6, 0.18, 196, 196)
    source.notes.append(pretty_midi.Note(78, 55, 3.6, 3.78))
    source.pitch_bends.append(pretty_midi.PitchBend(663, 3.6))
    return source, wave


@pytest.mark.parametrize("sr", [22050, 44100])
def test_recurring_scoops_follow_the_recorded_curve_and_respect_gaps(sr: int) -> None:
    source, wave = _lead(sr)
    residual, lead = perform_lead(source, wave, sr)
    assert lead is not None and lead.name == "Gliding lead" and lead.program == 81
    assert [n.start for n in lead.notes] == pytest.approx([0.2, 0.78, 1.2, 1.78], abs=0.015)
    assert [n.end for n in lead.notes] == pytest.approx([0.68, 0.90, 1.68, 1.90], abs=0.015)
    bends = {b.time: b.pitch for b in lead.pitch_bends}
    for n in lead.notes:
        assert bends[n.end] == 0
    fall = lead.notes[0]
    assert bends[fall.start] > 0
    assert min(v for t, v in bends.items() if t < fall.end) < -1500
    assert len(source.notes) == 15 and len(source.pitch_bends) == 3
    assert residual is not source and [n.start for n in residual.notes] == [3.6]
    assert [(b.time, b.pitch) for b in residual.pitch_bends] == [(3.6, 663)]


@pytest.mark.parametrize("case", ["steady", "single", "chord", "silence", "noise"])
def test_no_change_to_unconfirmed_lead(case: str) -> None:
    source, wave = _lead(22050, repeats=case != "single", glide=case != "steady")
    if case == "chord":
        source.notes.append(pretty_midi.Note(86, 52, 0.32, 0.65))
    elif case == "silence":
        wave.fill(0)
    elif case == "noise":
        wave = np.random.default_rng(8).normal(0, 0.2, len(wave))
    residual, lead = perform_lead(source, wave, 22050)
    assert residual is source and lead is None


@pytest.mark.parametrize("same_attack", [False, True])
def test_layered_fragments_need_waveform_agreement_beside_matching_glides(same_attack: bool) -> None:
    # The two strong glides agree. Only a real repeated attack should override low periodicity.
    rng = np.random.default_rng(50)
    wave = rng.normal(0, 0.02, 400 * 55)
    level = np.full(400, -80.0)
    pitch = np.zeros(400)
    quality = np.zeros(400)
    for i in [40, 240]:
        level[i : i + 20] = -18
        pitch[i : i + 20] = 72
        quality[i : i + 20] = 0.56
        level[i + 30 : i + 100] = -17
        pitch[i + 30 : i + 100] = np.linspace(61, 55, 70)
        quality[i + 30 : i + 100] = 0.95
    if same_attack:
        wave[240 * 55 : 260 * 55] = wave[40 * 55 : 60 * 55]
    gates = _phrases(wave, level, pitch, quality, -17)
    assert (70, 140) in gates and (270, 340) in gates
    assert ((40, 60) in gates) == ((240, 260) in gates) == same_attack


def test_residual_drops_a_sustain_spanning_two_gates_but_preserves_its_later_wheel() -> None:
    source, wave = _lead(22050)
    source.notes = [pretty_midi.Note(90, 71, 0.50, 0.94), *source.notes[7:]]
    # The later retained note inherits the last wheel state without a new message at its own onset.
    source.pitch_bends = [pretty_midi.PitchBend(345, 1.42)]
    residual, lead = perform_lead(source, wave, 22050)
    assert lead is not None
    assert [n.start for n in residual.notes] == [3.6]
    assert [b.pitch for b in residual.pitch_bends] == [345]


@pytest.mark.parametrize("sr", [22050, 44100])
def test_sub_bass_uses_measured_gates_and_limits_wheel(sr: int) -> None:
    source = pretty_midi.Instrument(38, name="Bass")
    wave = np.zeros(sr * 3)
    for t in (0.15, 0.66, 1.55, 2.2):
        _tone(wave, sr, t, 0.33, 43, 45)
        for i in range(3):
            source.notes.append(pretty_midi.Note(82, 29, t + 0.11 * i, t + 0.11 * (i + 1)))
    bass = perform_bass(source, wave, sr)
    assert bass.name == "Sub bass" and bass.program == 38
    assert len(source.notes) == 12 and not source.pitch_bends
    assert [n.start for n in bass.notes] == pytest.approx([0.15, 0.66, 1.55, 2.2], abs=0.03)
    assert all(n.pitch == 29 and 0.29 <= n.end - n.start <= 0.38 for n in bass.notes)
    assert 0 < max(abs(b.pitch) for b in bass.pitch_bends) < 5600
    assert all(any(b.time == n.end and b.pitch == 0 for b in bass.pitch_bends) for n in bass.notes)


@pytest.mark.parametrize("sr", [22050, 44100])
def test_round_bass_preserves_dynamics_and_respects_bright_tones_and_custom_programs(sr: int) -> None:
    source = pretty_midi.Instrument(38, name="Bass")
    source.notes.append(pretty_midi.Note(81, 41, 0, 2))
    source.pitch_bends.append(pretty_midi.PitchBend(805, 0.45))
    t = np.arange(2 * sr) / sr
    wave = 0.15 * np.sin(2 * np.pi * t * 88)
    played = perform_bass(source, wave, sr)
    assert played.name == "Round bass" and played.program == 79
    assert source.program == 38 and played.notes[0].velocity == 81 and played.pitch_bends[0].pitch == 805
    for overtone in (176, 1760):
        bright = wave + 0.1 * np.sin(2 * np.pi * t * overtone)
        assert perform_bass(source, bright, sr) is source
    source.program = 33
    assert perform_bass(source, wave, sr) is source


@pytest.mark.parametrize("case", ["regular", "upper", "chord", "sustained", "silence"])
def test_sub_bass_fallback(case: str) -> None:
    source = pretty_midi.Instrument(38, name="Bass")
    wave = np.zeros(22050 * 3)
    for t in (0.15, 0.75, 1.4):
        _tone(wave, 22050, t, 0.3, 44, 44)
        source.notes.append(pretty_midi.Note(86, 40 if case == "upper" else 29, t, t + 0.3))
    if case == "regular":
        wave += 0.2 * np.sin(2 * np.pi * np.arange(len(wave)) * 88 / 22050)
    elif case == "chord":
        source.notes.append(pretty_midi.Note(81, 31, 0.2, 0.4))
    elif case == "sustained":
        _tone(wave, 22050, 0, 2.98, 44, 44)
    elif case == "silence":
        wave.fill(0)
    assert perform_bass(source, wave, 22050) is source
