"""Regression tests for kick releases that create fresh spectral flux."""

from typing import List

import numpy as np
import pytest

from basic_pitch.drums import DRUM_SAMPLE_RATE, GM_KICK, _is_kick_tail, transcribe_drums_audio


def _kick_times(
    starts: List[float], levels: List[float], frequency: float, decay: float, duration: float
) -> List[float]:
    audio = np.zeros(2 * DRUM_SAMPLE_RATE, dtype=np.float32)
    t = np.arange(round(DRUM_SAMPLE_RATE * duration)) / DRUM_SAMPLE_RATE
    drum = np.cos(2 * np.pi * frequency * t) * np.exp(-decay * t)
    for start, level in zip(starts, levels):
        offset = round(start * DRUM_SAMPLE_RATE)
        audio[offset : offset + len(t)] += level * drum
    return [note.start for note in transcribe_drums_audio(audio).notes if note.pitch == GM_KICK]


def test_gated_kick_releases_do_not_retrigger() -> None:
    # Cutting off a ringing bass drum redistributes energy into adjacent bins.
    starts = [0.19, 0.70, 1.21]
    times = _kick_times(starts, [0.8] * 3, frequency=43, decay=7, duration=0.15)
    assert times == pytest.approx(starts, abs=0.02)


def test_quieter_off_grid_roll_keeps_each_attack() -> None:
    # These real strikes have spacings comparable to the spurious releases above.
    starts = [0.215, 0.347, 0.495, 0.662]
    times = _kick_times(starts, [0.85, 0.55, 0.42, 0.75], frequency=65, decay=29, duration=0.10)
    assert times == pytest.approx(starts, abs=0.02)


def test_falling_energy_alone_does_not_rule_out_a_new_strike() -> None:
    kick = np.linspace(1.0, 0.1, 24)
    mid = kick.copy()
    assert _is_kick_tail(0, 15, kick, mid, fps=100)
    # A new click can cut through a long, decaying bass sound.
    mid[15] = 0.9
    assert not _is_kick_tail(0, 15, kick, mid, fps=100)
    # A brief dip before the hit can also reveal a new low-band attack.
    mid[15] = kick[15]
    kick[14] = 0.1
    assert not _is_kick_tail(0, 15, kick, mid, fps=100)
