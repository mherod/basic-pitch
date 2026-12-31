"""Recover a single moving voice when the decoder alternates between its partials."""

from copy import deepcopy
from typing import Optional

import numpy as np
import pretty_midi
from scipy import ndimage, signal

from basic_pitch.performance_timbre import _regions
from basic_pitch.performance_texture import _expression

_RATE = 11025
_HOP = 110
_WIDTH = 441


def _fundamental(frames: np.ndarray) -> Optional[np.ndarray]:
    """Look for a persistent 2:3 frequency pair with little energy at its shared root."""
    spectrum = abs(np.fft.rfft(frames * np.hanning(_WIDTH), 2048))
    hz = np.arange(180, 620, 2)
    bins = np.rint(np.arange(1, 5)[:, None] * hz * 2048 / _RATE).astype(int)
    partials = spectrum[:, bins] / np.maximum(spectrum.max(axis=1)[:, None, None], 1e-8)
    first, second, third, fourth = np.moveaxis(partials, 1, 0)
    score = np.sqrt(second * third) + 0.12 * (first + fourth)
    best = score.argmax(axis=1)
    index = np.arange(len(frames))
    supported = (score[index, best] > 0.41) & (first[index, best] < 0.25)
    if np.mean(supported) < 0.65:
        return None
    pitches = 69 + 12 * np.log2(hz[best] / 440)
    center = round(float(np.median(pitches[supported])))
    # Reject competing roots, then interpolate through short masked regions.
    supported &= np.abs(pitches - center) <= 2
    if np.mean(supported) < 0.60 or np.max(np.diff(np.r_[-1, index[supported], len(frames)])) > 14:
        return None
    curve = np.interp(index, index[supported], pitches[supported])
    return np.asarray(ndimage.gaussian_filter1d(ndimage.median_filter(curve, 5), 1.35))


def perform_overtones(
    instrument: pretty_midi.Instrument, audio: np.ndarray, sample_rate: int
) -> pretty_midi.Instrument:
    """Require repeated, short, monophonic passages with large jumps between harmonics."""
    if instrument.is_drum or instrument.program != 53 or len(instrument.notes) < 6 or instrument.control_changes:
        return instrument
    if sample_rate < 8000 or audio.ndim != 1 or len(audio) < sample_rate or not np.isfinite(audio).all():
        return instrument
    notes = sorted(instrument.notes, key=lambda n: n.start)
    if any(a.end > b.start for a, b in zip(notes, notes[1:])) or np.median([n.pitch for n in notes]) < 72:
        return instrument
    wave = signal.resample_poly(audio - np.mean(audio), _RATE, sample_rate)
    frames = np.lib.stride_tricks.sliding_window_view(wave, _WIDTH)[::_HOP]
    level = 10 * np.log10(np.mean(frames**2, axis=1) + 1e-11)
    floor = max(-56, np.percentile(level, 99.8) - 23)
    active = ndimage.binary_closing(np.pad(level > floor, 6), iterations=6)[6:-6]
    if np.mean(active) > 0.25:
        return instrument
    cues = []
    for a, b in _regions(active):
        if not 30 <= b - a <= 300:
            continue
        start, end = (a + 2) * _HOP / _RATE, (b + 2) * _HOP / _RATE
        local = [n for n in notes if start < n.end and n.start < end]
        if len(local) < 3 or np.ptp([n.pitch for n in local]) < 7:
            continue
        if local[0].start < start - 0.06 or local[-1].end > end + 0.06:
            continue
        curve = _fundamental(frames[a:b])
        if curve is None:
            continue
        key = round(float(np.median(curve)))
        offsets = np.array([n.pitch - key for n in local])
        # The decoder must have visited at least two of the measured partials.
        matches = np.abs(offsets[:, None] - np.array([0, 12, 19, 24])) <= 1
        if matches.any(axis=0).sum() < 2 or matches.any(axis=1).mean() < 0.65:
            continue
        cues.append((start, end, key, curve, local))

    if len(cues) < 2:
        return instrument
    result = deepcopy(instrument)
    for start, end, key, curve, local in cues:
        left, right = min(start, local[0].start), max(end, local[-1].end)
        result.notes = [n for n in result.notes if n.end <= left or n.start >= right]
        result.pitch_bends = [b for b in result.pitch_bends if not left <= b.time < right]
        result.notes.append(pretty_midi.Note(max(n.velocity for n in local), key, start, end))
        for i, pitch in enumerate(curve):
            amount = int(np.clip(round((pitch - key) * 4096), -8192, 8191))
            result.pitch_bends.append(pretty_midi.PitchBend(amount, start + i * _HOP / _RATE))
        result.pitch_bends.append(pretty_midi.PitchBend(0, end))
    result.notes.sort(key=lambda n: n.start)
    result.pitch_bends.sort(key=lambda b: b.time)
    _expression(result, wave, _RATE)
    return result
