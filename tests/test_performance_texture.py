"""Tests for soft backing instruments, harmonic tracking and intentional reattacks."""

from typing import Tuple

import numpy as np
import pretty_midi
import pytest

from basic_pitch.performance import arrange
from basic_pitch.performance_chords import separate_ringing
from basic_pitch.performance_overtones import perform_overtones
from basic_pitch.performance_texture import perform_texture


def _pad(rate: int) -> Tuple[pretty_midi.Instrument, np.ndarray]:
    t = np.arange(5 * rate) / rate
    part = pretty_midi.Instrument(4)
    part.notes = [pretty_midi.Note(90, 69, i / 8, (i + 1) / 8) for i in range(40)]
    return part, (0.14 + 0.09 * np.sin(2 * np.pi * t)) * np.sin(2 * np.pi * 440 * t)


@pytest.mark.parametrize("rate", [22050, 44100])
def test_preserve_swell_and_genuine_reattack(rate: int) -> None:
    part, wave = _pad(rate)
    wave[2 * rate - rate // 20 : 2 * rate] = 0
    changed = perform_texture(part, wave, rate)
    assert changed.program == 49
    assert [(n.start, n.end) for n in changed.notes] == [(0, 2), (2, 5)]
    assert len({c.value for c in changed.control_changes if c.number == 11}) > 5
    assert len(part.notes) == 40 and not part.control_changes


def test_respect_separate_attacks_controller_and_protected_stem() -> None:
    part, wave = _pad(22050)
    assert not arrange({"other": part}, {"other": wave}, 22050, 120, protected={"other"})
    assert not arrange({"piano": part}, {"piano": wave}, 22050, 120, protected={"piano"})
    assert perform_texture(part, np.zeros_like(wave), 22050) is part
    t = np.arange(len(wave)) / 22050
    assert perform_texture(part, wave * ((t % 0.125) > 0.025), 22050) is part
    part.control_changes.append(pretty_midi.ControlChange(11, 73, 0))
    assert perform_texture(part, wave, 22050) is part


@pytest.mark.parametrize("rate", [22050, 44100])
def test_sixteenth_pulses_follow_the_stem_and_do_not_add_attacks(rate: int) -> None:
    part, _ = _pad(rate)
    t = np.arange(5 * rate) / rate
    # Split at the crest, away from the fast rise where a fresh attack is plausible.
    pulse = 0.12 + 0.065 * np.cos(2 * np.pi * 8 * t)
    wave = pulse * np.sin(2 * np.pi * 440 * t)
    gated = perform_texture(part, wave, rate, 120)
    smooth = perform_texture(part, wave, rate, 94)
    assert gated.program == 50 and smooth.program == 49
    assert len(gated.notes) == len(smooth.notes)
    cc = gated.control_changes
    assert len(cc) > len(smooth.control_changes)
    expected = [pulse[round(c.time * rate)] for c in cc]
    assert np.corrcoef(expected, [c.value for c in cc])[0, 1] > 0.95


def test_slow_swells_keep_the_original_controls_even_with_a_tempo() -> None:
    part, wave = _pad(22050)
    with_tempo = perform_texture(part, wave, 22050, 120)
    without = perform_texture(part, wave, 22050)
    assert with_tempo.program == without.program == 49
    assert [(c.time, c.value) for c in with_tempo.control_changes] == [
        (c.time, c.value) for c in without.control_changes
    ]


def _harmonics(rate: int, root: bool = False) -> Tuple[pretty_midi.Instrument, np.ndarray]:
    part = pretty_midi.Instrument(53)
    wave = np.zeros(8 * rate)
    t = np.arange(rate // 2) / rate
    phase = 2 * np.pi * np.cumsum(440 + 10 * np.sin(2 * np.pi * t * 3)) / rate
    pulse = 0.09 * (np.sin(2 * phase) + (0.85 + t) * np.sin(3 * phase))
    if root:
        pulse += 0.25 * np.sin(phase)
    for start in (1, 5):
        wave[start * rate : start * rate + len(t)] = pulse
        for k, pitch in enumerate((81, 88, 81, 88)):
            part.notes.append(pretty_midi.Note(95, pitch, start + k / 8, start + (k + 1) / 8))
    return part, wave


@pytest.mark.parametrize("rate", [22050, 44100])
def test_overtones_follow_root_without_octave_jumps(rate: int) -> None:
    part, wave = _harmonics(rate)
    result = perform_overtones(part, wave, rate)
    assert [n.pitch for n in result.notes] == [69, 69]
    assert [n.start for n in result.notes] == pytest.approx([1, 5], abs=0.03)
    assert max(b.pitch for b in result.pitch_bends) > 800
    assert min(b.pitch for b in result.pitch_bends) < -800
    assert result.pitch_bends[-1].pitch == 0 and result.control_changes
    assert len(part.notes) == 8 and not part.pitch_bends


def test_no_replacement_for_single_clip_audible_root_or_polyphony() -> None:
    part, wave = _harmonics(22050, root=True)
    assert perform_overtones(part, wave, 22050) is part
    part, wave = _harmonics(22050)
    assert perform_overtones(part, wave[: 4 * 22050], 22050) is part
    part.notes.append(pretty_midi.Note(81, 58, 1, 2))
    assert perform_overtones(part, wave, 22050) is part


def test_only_filtered_sustains_get_independent_brightness() -> None:
    rate = 22050
    t = np.arange(8 * rate) / rate
    wave = 0.2 * np.sin(2 * np.pi * 440 * t)
    part = pretty_midi.Instrument(25)
    part.notes = [
        pretty_midi.Note(87, 69, 0.1, 3.6),
        pretty_midi.Note(82, 69, 4.1, 7.6),
        pretty_midi.Note(88, 64, 7.7, 7.9),
    ]
    assert separate_ringing(part, wave, rate) == (part, None)
    wave += 0.05 * (1 + np.sin(2 * np.pi * t)) * np.sin(2 * np.pi * 1760 * t)
    remaining, ringing = separate_ringing(part, wave, rate)
    assert ringing and ringing.program == 29 and len(ringing.notes) == 2
    assert {c.number for c in ringing.control_changes} == {11, 74}
    assert [n.pitch for n in remaining.notes] == [64]
    assert len(part.notes) == 3 and not part.control_changes
