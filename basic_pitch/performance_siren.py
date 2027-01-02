"""Find repeated electronic up-sweeps, including quieter copies masked by other instruments."""

from typing import Optional, Tuple

import numpy as np
import pretty_midi
from scipy import ndimage, signal

from basic_pitch.performance_timbre import _gesture, _regions

_RATE = 22050
_HOP = 220
_WIDTH = 441


def _ridge(audio: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Measure dominant frequency and level in 20 ms windows. Reject diffuse and weak peaks."""
    frames = np.lib.stride_tricks.sliding_window_view(audio, _WIDTH)[::_HOP]
    window = np.hanning(_WIDTH)
    batches = []
    for i in range(0, len(frames), 1024):
        power = abs(np.fft.rfft(frames[i : i + 1024] * window)) ** 2
        peak = power.max(axis=1)
        hz = power.argmax(axis=1) * (_RATE / _WIDTH)
        level = 10 * np.log10(peak / (window.sum() / 2) ** 2 + 1e-12)
        batches.append(np.stack((hz, level, peak / (power.sum(axis=1) + 1e-12))))
    hz, level, concentration = np.concatenate(batches, axis=1)
    return hz, level, (level > -42) & (concentration > 0.07)


def _matches(audio: np.ndarray, snippet: np.ndarray) -> np.ndarray:
    """Require a repeated waveform, allowing changes in volume, polarity and backing."""
    energy = np.cumsum(np.r_[0.0, audio**2], dtype=float)
    length = len(snippet)
    own = float(np.sum(snippet**2))
    # In silence, rounding errors can resemble any waveform. Follow copies down to 40 dB below.
    norm = np.sqrt(np.maximum(energy[length:] - energy[:-length], 1e-4 * own) * own)
    corr = signal.oaconvolve(audio, snippet[::-1], mode="valid") / np.maximum(norm, 1e-8)
    # Include the first and last possible alignments.
    hits, _ = signal.find_peaks(np.pad(abs(corr), 1), height=0.52, distance=length)
    return np.asarray(hits - 1, dtype=int)


def perform_siren(audio: np.ndarray, sample_rate: int) -> Optional[pretty_midi.Instrument]:
    """Track repeated fast multi-octave glides and their high, rippling decay."""
    if sample_rate < 8000 or audio.ndim != 1 or len(audio) < sample_rate or not np.isfinite(audio).all():
        return None
    if sample_rate != _RATE:
        audio = signal.resample_poly(audio, _RATE, sample_rate)
    hz, level, clear = _ridge(audio)
    steps = np.diff(hz)
    rising = clear[1:] & clear[:-1] & (steps > 0) & (steps < 600)
    track = pretty_midi.Instrument(program=80, name="Rising siren")
    for start, last in _regions(rising):
        # A continuously climbing ridge over at least 0.2 s rules out most
        # drum transients, octave jumps and vibrato on a single guitar note.
        if last - start < 20 or hz[last] < max(3500, hz[start] * 4):
            continue
        if any(n.start <= start * _HOP / _RATE < n.end for n in track.notes):
            continue
        snippet = audio[start * _HOP : last * _HOP + _WIDTH]
        hits = _matches(audio, snippet)
        if len(hits) < 2:
            continue
        # Follow high echoes until they fade or give way to another part.
        end = last + 1
        floor = np.median(level[start:last]) - 27
        tail = slice(end, end + last - start)
        high = ndimage.median_filter(hz[tail], 3) if end < len(hz) else hz[tail]
        valid = (high >= hz[last] * 0.65) & (level[tail] > floor)
        length = int(np.count_nonzero(np.logical_and.accumulate(valid)))
        path = 69 + 12 * np.log2(np.maximum(200, np.r_[hz[start:end], high[:length]]) / 440)
        end += length
        centre = float((path.min() + path.max()) / 2)
        wheel = (path - centre) * min(1.0, 24 / np.ptp(path))
        # Compare each copy against the reference in short windows. Only the
        # component shared with the template contributes to expression.
        reference = audio[start * _HOP : end * _HOP].reshape(-1, _HOP)
        for hit in hits:
            count = min(len(reference), (len(audio) - hit) // _HOP)
            times = (hit + np.arange(count + 1) * _HOP) / _RATE
            if any(n.start < times[-1] and times[0] < n.end for n in track.notes):
                continue
            copy = audio[hit : hit + count * _HOP].reshape(-1, _HOP)
            gain = np.sum(copy * reference[:count], axis=1) / (np.sum(reference[:count] ** 2, axis=1) + 1e-10)
            db = level[start : start + count] + 20 * np.log10(np.clip(abs(gain), 0.01, 2.0))
            _gesture(track, times, ndimage.median_filter(db, 5), round(centre), wheel)
    if not track.notes:
        return None
    track.notes.sort(key=lambda note: note.start)
    track.control_changes.sort(key=lambda cc: cc.time)
    track.pitch_bends.sort(key=lambda bend: bend.time)
    return track
