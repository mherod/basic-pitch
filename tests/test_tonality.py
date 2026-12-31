"""Synthetic signals for the global tuning and key estimator."""

from typing import Tuple

import numpy as np
import pytest

from basic_pitch.tonality import Tonality, estimate_tonality


def _chord(pitches: Tuple[int, ...], cents: float, sr: int) -> np.ndarray:
    hz = 440.0 * 2 ** ((np.asarray(pitches) + cents / 100.0 - 69.0) / 12)
    time = np.arange(sr) / sr
    return np.sin(2 * np.pi * hz[:, None] * time).mean(axis=0).astype(np.float32)


@pytest.mark.parametrize(
    "sr,pitches,cents,key,scale",
    [
        (22050, (60, 64, 67), 20, "C major", (0, 2, 4, 5, 7, 9, 11)),
        (48000, (57, 60, 64), -19, "A minor", (9, 11, 0, 2, 4, 5, 7)),
        (16000, (63, 67, 70), -44, "Eb major", (3, 5, 7, 8, 10, 0, 2)),
    ],
)
def test_detuned_chords(sr: int, pitches: Tuple[int, ...], cents: float, key: str, scale: Tuple[int, ...]) -> None:
    result = estimate_tonality(_chord(pitches, cents, sr), sr)
    assert result.tuning_cents == pytest.approx(cents, abs=1)
    assert result.key == key
    assert result.scale == scale


def test_open_fifth_has_tuning_but_no_major_or_minor_key() -> None:
    result = estimate_tonality(_chord((45, 52), -20, 22050), 22050)
    assert result.tuning_cents == pytest.approx(-20, abs=1)
    assert result.key is None
    assert result.scale == ()


def test_unreliable_recordings_give_no_correction() -> None:
    sr = 22050
    tone = _chord((60, 64, 67), 23, sr)
    for audio in (
        np.zeros(0),
        np.zeros(sr),
        tone[: sr // 8],
        tone * 1e-8,
        np.random.default_rng(42).normal(size=3 * sr),
    ):
        assert estimate_tonality(audio, sr) == Tonality(0.0, None, ())


def test_opposing_tunings_do_not_detune_the_recording() -> None:
    sr = 22050
    audio = np.concatenate([_chord((60, 64, 67), cents, sr) for cents in (-25, 25)])
    assert estimate_tonality(audio, sr) == Tonality(0.0, None, ())
