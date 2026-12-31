"""Estimate the recording's tuning and key independently of model pitch bends."""

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class Tonality:
    """Cents relative to A440, key name and tonic-first pitch classes (C=0)."""

    tuning_cents: float
    key: Optional[str]
    scale: Tuple[int, ...]


_UNKNOWN = Tonality(0.0, None, ())
_NAMES = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
_SCALES = {"major": (0, 2, 4, 5, 7, 9, 11), "minor": (0, 2, 3, 5, 7, 8, 10)}
# Krumhansl-Kessler pitch-class profiles, starting at the tonic.
_PROFILES = {
    "major": (6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88),
    "minor": (6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17),
}


def _match_key(chroma: np.ndarray, cents: float) -> Tonality:
    """Abstain for sparse, flat or closely competing key profiles."""
    unknown_key = Tonality(cents, None, ())
    if np.count_nonzero(chroma > 0.04) < 3 or np.ptp(chroma) < 0.04:
        return unknown_key
    scores = sorted(
        (np.corrcoef(chroma, np.roll(profile, root))[0, 1], root, mode)
        for mode, profile in _PROFILES.items()
        for root in range(12)
    )
    score, root, mode = scores[-1]
    if score < 0.60 or score - scores[-2][0] < 0.05:
        return unknown_key
    scale = tuple((root + step) % 12 for step in _SCALES[mode])
    return Tonality(cents, f"{_NAMES[root]} {mode}", scale)


def estimate_tonality(audio: np.ndarray, sample_rate: int) -> Tonality:
    """Estimate global tuning and major/minor key from mono audio.

    Sample at most 1024 quarter-second windows across the recording, keeping
    the strongest 16 spectral peaks per frame. Equal frame weights keep loud
    sections from dominating. An empty scale means no reliable key was found.
    """
    if audio.ndim != 1 or sample_rate <= 0:
        raise ValueError("Expected mono audio and a positive sample rate")
    if sample_rate < 1000 or len(audio) < sample_rate // 2:
        return _UNKNOWN

    width = round(sample_rate / 4)
    n_fft = 2 * width
    window = np.hanning(width)
    count = min(1024, 1 + (len(audio) - width) // (width // 2))
    # Ignore sub-bass transients and high harmonics. Retain a neighbour on
    # each side for sub-bin interpolation of log spectral magnitude.
    lo = round(65 * n_fft / sample_rate)
    hi = min(width, round(1700 * n_fft / sample_rate))
    pitches, weights = [], []
    for start in np.linspace(0, len(audio) - width, count, dtype=int):
        spectrum = np.abs(np.fft.rfft(audio[start : start + width] * window, n=n_fft))
        band = spectrum[lo:hi]
        peak = band.max()
        if not np.isfinite(peak) or peak < max(1e-6 * width, 5 * np.median(band)):
            continue
        bins = lo + np.flatnonzero(
            (band > spectrum[lo - 1 : hi - 1]) & (band >= spectrum[lo + 1 : hi + 1]) & (band > 0.1 * peak)
        )
        if not bins.size:
            continue
        if bins.size > 16:
            bins = bins[np.argpartition(spectrum[bins], -16)[-16:]]
        left, centre, right = np.log(spectrum[bins + np.arange(-1, 2)[:, None]] + 1e-15)
        delta = 0.5 * (left - right) / (left - 2 * centre + right)
        hz = (bins + delta) * sample_rate / n_fft
        pitches.append(69 + 12 * np.log2(hz / 440))
        weights.append(spectrum[bins] / spectrum[bins].sum())

    if len(pitches) < 3:
        return _UNKNOWN
    midi = np.concatenate(pitches)
    weight = np.concatenate(weights)
    # Fractional semitones wrap at +/-50 cents. A short mean vector means
    # the peaks do not agree on a common tuning reference.
    vector = np.average(np.exp(2j * np.pi * midi), weights=weight)
    if abs(vector) < max(0.15, 0.65 / np.sqrt(len(pitches))):
        return _UNKNOWN
    offset = float(np.angle(vector) / (2 * np.pi))
    classes = np.rint(midi - offset).astype(int) % 12
    chroma = np.bincount(classes, weights=weight, minlength=12)
    return _match_key(chroma / chroma.sum(), 100 * offset)
