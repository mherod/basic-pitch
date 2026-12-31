"""Group the partials of a recurring, short low-brass sound into single notes."""

from math import gcd
from typing import Tuple

import numpy as np
import pretty_midi
from scipy import ndimage, signal

_RATE = 11025
_HOP = 55
_STEP = _HOP / _RATE
_KEYS = np.arange(30, 56)


def _partials(wave: np.ndarray, peaks: np.ndarray) -> np.ndarray:
    """Measure the fundamental and first four overtones of each candidate at each attack."""
    hz = 440 * 2 ** ((_KEYS - 69) / 12)
    bins = np.rint(hz[:, None] * np.arange(1, 6) * 4096 / _RATE).astype(int)
    window = np.hanning(1300)
    padded = np.pad(wave, len(window) // 2)
    harmonics = np.empty((len(peaks), *bins.shape))
    for i, peak in enumerate(peaks):
        start = peak * _HOP
        spectrum = np.abs(np.fft.rfft(padded[start : start + len(window)] * window, 4096))
        # Allow a small tuning error and the slight pitch drift typical of a brass attack.
        harmonics[i] = ndimage.maximum_filter1d(spectrum, 5)[bins] / max(spectrum.max(), 1e-8)
    return harmonics


def _edges(level: np.ndarray, peaks: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Measure attack and release relative to each peak, limiting tails in noisy gaps."""
    before = np.maximum(0, peaks[:, None] - np.arange(20))
    after = np.minimum(len(level) - 1, peaks[:, None] + np.arange(70))

    def crossing(indices: np.ndarray, drop: float) -> np.ndarray:
        quiet = level[indices] < level[peaks, None] - drop
        return np.asarray(np.where(quiet.any(axis=1), quiet.argmax(axis=1), indices.shape[1] - 1))

    rise = crossing(before, 12) - crossing(before, 2)
    starts = np.maximum(0, peaks - crossing(before, 14))
    ends = np.minimum(len(level) - 1, peaks + crossing(after, 15))
    ends[:-1] = np.minimum(ends[:-1], starts[1:] - 1)
    return starts, ends, rise


def perform_brass(instrument: pretty_midi.Instrument, audio: np.ndarray, sample_rate: int) -> pretty_midi.Instrument:
    """Replace a stem only if repeated low, swelling, harmonic attacks dominate its MIDI."""
    if instrument.is_drum or len(instrument.notes) < 6 or audio.ndim != 1 or sample_rate < 4000:
        return instrument
    if len(audio) < sample_rate or not np.isfinite(audio).all() or np.max(np.abs(audio)) < 1e-4:
        return instrument

    common = gcd(sample_rate, _RATE)
    wave = signal.resample_poly(audio, _RATE // common, sample_rate // common)
    power = ndimage.uniform_filter1d(wave.astype(float) ** 2, round(_RATE * 0.015))[::_HOP]
    level = 10 * np.log10(np.maximum(power, 1e-10))
    reference = np.percentile(level, 98)
    peaks = signal.find_peaks(level, height=reference - 18, distance=22, prominence=7)[0]
    if len(peaks) < 6:
        return instrument
    starts, ends, rise = _edges(level, peaks)
    # A plucked string is loud almost immediately. Require a measurable swell
    # and a compact release across the stem before regrouping any notes.
    short = (ends - starts >= 14) & (ends - starts <= 65)
    swelling = (rise >= 3) & (rise <= 14)
    if short.mean() < 0.65 or (short & swelling).mean() < 0.4:
        return instrument

    partials = _partials(wave, peaks)
    score = partials.sum(axis=2) + 0.5 * partials[:, :, 0]
    rows = np.arange(len(peaks))
    best = score.argmax(axis=1)
    harmonics = partials[rows, best]
    clear = (harmonics[:, 0] >= 0.3) & (harmonics[:, 1:].sum(axis=1) >= 1.3)
    # Do not let an ambiguous transient vote for its own correction on every repeat.
    runner_up = np.partition(score, -2, axis=1)[:, -2]
    distinct = score[rows, best] >= 1.12 * runner_up
    counts = np.bincount(best[short & clear & distinct], minlength=len(_KEYS))
    repeated = counts >= max(3, 0.01 * len(peaks))
    if (clear & short & repeated[best]).mean() < 0.45:
        return instrument

    # Prefer a well-attested root when two harmonic series explain a hit almost
    # equally well. A repeated pitch cannot create a note in an empty gap.
    best = (score * np.where(repeated, 1.25, 1.0)).argmax(axis=1)
    keys = _KEYS[best]
    valid = (ends - starts >= 10) & (score[rows, best] >= 1.6) & (partials[rows, best, 0] >= 0.15)
    valid &= repeated[best] | (distinct & clear & (score[rows, best] >= 3.2))
    if valid.mean() < 0.7:
        return instrument

    times = peaks[valid] * _STEP
    pitches = keys[valid]
    support = 0
    for note in instrument.notes:
        a, b = np.searchsorted(times, (note.start - 0.13, note.start + 0.13))
        offsets = note.pitch - pitches[a:b, None] - np.array([-12, 0, 12, 19, 24])
        if np.any(np.abs(offsets) <= 1):
            support += 1
    if support < 0.55 * len(instrument.notes):
        return instrument

    brass = pretty_midi.Instrument(program=58, name="Low brass")
    for i in np.flatnonzero(valid):
        velocity = int(np.clip(94 + 2.5 * (level[peaks[i]] - reference), 42, 115))
        brass.notes.append(pretty_midi.Note(velocity, int(keys[i]), starts[i] * _STEP, ends[i] * _STEP))
    return brass
