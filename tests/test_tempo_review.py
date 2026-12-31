"""Check tempo estimates against recurring audio and the backbeat."""

import numpy as np
import pytest

from basic_pitch.tempo_review import beat_level, repeat_tempo, review_tempo

RATE = 22050


def _loop(tempo: float, beats: int = 16, copies: int = 10, seed: int = 3) -> np.ndarray:
    """Repeat a phrase of decaying notes to the sample."""
    rng = np.random.default_rng(seed)
    length = round(RATE * 60 * beats / tempo)
    phrase = np.zeros(length)
    t = np.arange(round(0.4 * RATE)) / RATE
    for beat in np.arange(0, beats, 0.5):
        at = round(beat * RATE * 60 / tempo)
        tone = np.sin(2 * np.pi * rng.choice([196, 233, 294, 349, 440]) * t) * np.exp(-6 * t)
        phrase[at : at + len(t)] += tone[: length - at]
    return np.asarray(np.tile(phrase, copies), dtype=np.float32)


def _drums(tempo: float, snares: "list[float]", bars: int = 24) -> np.ndarray:
    """Play a kick on the first beat of each bar, and snares at the given beats."""
    rng = np.random.default_rng(5)
    t = np.arange(round(0.16 * RATE)) / RATE
    kick = np.sin(2 * np.pi * 60 * t) * np.exp(-22 * t)
    snare = (0.5 * np.sin(2 * np.pi * 190 * t) + 0.6 * rng.normal(size=len(t))) * np.exp(-28 * t)
    audio = np.zeros(round((bars * 4 + 2) * 60 / tempo * RATE), dtype=np.float32)
    for bar in range(bars):
        for beat, sound in [(0.0, kick)] + [(b, snare) for b in snares]:
            at = round((bar * 4 + beat) * 60 / tempo * RATE)
            audio[at : at + len(t)] += 0.6 * sound
    return audio


def test_a_repeating_loop_removes_tempo_drift() -> None:
    # A frame-rounded estimate moves by 0.7 seconds over an eight-minute song.
    assert repeat_tempo({"piano": _loop(86)}, RATE, 86.13) == 86


def test_a_fractional_tempo_is_kept() -> None:
    assert repeat_tempo({"piano": _loop(97.4)}, RATE, 97.9) == pytest.approx(97.4, abs=0.01)


def test_music_without_an_exact_copy_keeps_its_estimate() -> None:
    noise = np.random.default_rng(1).normal(size=90 * RATE).astype(np.float32)
    assert repeat_tempo({"other": noise}, RATE, 86.13) == 86.13
    assert repeat_tempo({}, RATE, 86.13) == 86.13


def test_a_backbeat_every_four_beats_means_half_time() -> None:
    assert review_tempo({"drums": _drums(86, [1, 3])}, RATE, 172) == 86


def test_a_fast_backbeat_keeps_its_tempo() -> None:
    assert review_tempo({"drums": _drums(174, [1, 3])}, RATE, 174) == 174


def test_a_snare_on_every_slow_beat_means_double_time() -> None:
    assert review_tempo({"drums": _drums(150, [1, 3])}, RATE, 75) == 150


def test_a_slow_backbeat_keeps_its_tempo() -> None:
    assert review_tempo({"drums": _drums(70, [1, 3])}, RATE, 70) == 70


def test_irregular_or_rare_snares_do_not_change_the_level() -> None:
    times = np.sort(np.random.default_rng(2).uniform(0, 120, 60))
    assert beat_level(times, 172) == 172 and beat_level(times[:8], 172) == 172
    assert beat_level(np.arange(0, 60, 2 * 60 / 120), 120) == 120
