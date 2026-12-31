"""Synthetic controls for a repeated sweep with a nearly missing fundamental."""

from typing import Tuple

import numpy as np
import pretty_midi
import pytest

from basic_pitch.performance import arrange
from basic_pitch.performance_resonance import separate_resonance


def _fixture(rate: int, moving: bool = True) -> Tuple[pretty_midi.Instrument, np.ndarray]:
    part = pretty_midi.Instrument(25)
    audio = np.zeros(16 * rate)
    t = np.arange(rate) / rate
    phase = 2 * np.pi * 220 * t + 1.4 * np.sin(2 * np.pi * t)
    mix = 0.5 + 0.45 * np.cos(2 * np.pi * t) if moving else 0.5
    wave = mix * np.sin(3 * phase) + 0.45 * np.sin(5 * phase) + (1 - mix) * np.sin(7 * phase)
    for start in (1, 6, 11):
        audio[start * rate : (start + 1) * rate] = wave
        for i, pitch in enumerate([57, 76, 57, 85, 57, 91, 57, 76]):
            at = start + i * 0.12
            part.notes.append(pretty_midi.Note(91, pitch, at, at + 0.11))
        part.pitch_bends.append(pretty_midi.PitchBend(400, start + 0.25))
    part.notes.append(pretty_midi.Note(82, 63, 14, 14.5))
    part.pitch_bends.append(pretty_midi.PitchBend(500, 14.1))
    return part, audio


@pytest.mark.parametrize("rate", [22050, 44100])
def test_route_confirmed_sustains_to_an_independent_channel(rate: int) -> None:
    part, audio = _fixture(rate)
    changes = arrange({"guitar": part}, {"guitar": audio}, rate, 120)
    residual, effect = changes["guitar"], changes["resonance"]
    assert [n.pitch for n in residual.notes] == [63]
    assert [b.pitch for b in residual.pitch_bends] == [500]
    assert [n.pitch for n in effect.notes] == [57] * 3
    assert [n.start for n in effect.notes] == pytest.approx([1, 6, 11], abs=0.035)
    assert len({c.value for c in effect.control_changes if c.number == 74}) > 10
    assert all(any(b.time == n.end and b.pitch == 0 for b in effect.pitch_bends) for n in effect.notes)
    assert len(part.notes) == 25 and len(part.pitch_bends) == 4
    assert not arrange({"guitar": part}, {"guitar": audio}, rate, 120, protected={"guitar"})


def test_require_moving_harmonics_and_repeated_evidence() -> None:
    rate = 22050
    part, flat = _fixture(rate, moving=False)
    assert separate_resonance(part, flat, rate) == (part, None)
    part, audio = _fixture(rate)
    part.notes[1].pitch += 2  # A distinct chord tone makes one of the three swells ambiguous.
    assert separate_resonance(part, audio, rate) == (part, None)
    part, audio = _fixture(rate)
    audio[rate : 2 * rate] += np.sin(2 * np.pi * 440 * 2 ** (5 / 12) * np.arange(rate) / rate)
    assert separate_resonance(part, audio, rate) == (part, None)
