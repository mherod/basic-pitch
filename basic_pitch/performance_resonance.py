"""Separate an isolated buzzing sustain when its moving harmonics look like many notes."""

from copy import deepcopy
from typing import Optional, Set, Tuple

import numpy as np
import pretty_midi
from scipy import ndimage


def _swell(clip: np.ndarray, rate: int, hz: float) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Check for a single harmonic series, even when the fundamental is nearly missing."""
    hop = 2 * round(0.01 * rate)
    width = 4 * hop
    padded = np.pad(clip, (width // 2, width // 2 - 1))
    frames = np.lib.stride_tricks.sliding_window_view(padded, width)[::hop]
    freq = np.fft.rfftfreq(width, 1 / rate)
    power = abs(np.fft.rfft(frames * np.hanning(width))) ** 2
    # Score the first sixteen harmonics. Do not count energy above the series.
    band = freq <= min(5300, 16.5 * hz)
    freq, power = freq[band], power[:, band]
    multiple = np.rint(freq / hz)
    mask = (multiple > 0) & (abs(freq - multiple * hz) < np.minimum(20 + 0.016 * freq, 0.35 * hz))
    weight = power[:, mask] / np.maximum(power.sum(axis=1, keepdims=True), 1e-12)
    share = weight.sum(axis=1)
    harmonics = multiple[mask].astype(int)
    strength = np.bincount(harmonics, weights=weight.mean(axis=0))
    if np.percentile(share, 20) < 0.85 or np.count_nonzero(strength[3:] > 0.025) < 3:
        return None
    # The strongest partial changes as the filter opens. Track brightness
    # independently of tuning so those changes do not cause octave jumps.
    normalized = weight / np.maximum(share[:, None], 1e-9)
    centroid = normalized @ harmonics
    if np.ptp(np.percentile(centroid, [10, 90])) < 1.2:
        return None
    tuning = normalized @ (freq[mask] / (harmonics * hz))
    cents = 1200 * np.log2(np.clip(tuning, 0.975, 1.025))
    return ndimage.gaussian_filter1d(centroid, 1.5), ndimage.gaussian_filter1d(cents, 2)


def separate_resonance(
    instrument: pretty_midi.Instrument, audio: np.ndarray, rate: int
) -> Tuple[pretty_midi.Instrument, Optional[pretty_midi.Instrument]]:
    """Leave ordinary chords and all notes outside verified swells on their original channel."""
    notes = instrument.notes
    if instrument.program != 25 or instrument.is_drum or instrument.control_changes or len(notes) < 18:
        return instrument, None
    counts = np.bincount([n.pitch for n in notes])
    key = int(counts.argmax())
    if not 45 <= key <= 76 or counts[key] < 0.25 * len(notes):
        return instrument, None
    if rate < 8000 or audio.ndim != 1 or len(audio) < rate or not np.isfinite(audio).all():
        return instrument, None
    hop = round(0.01 * rate)
    power = ndimage.uniform_filter1d((audio.astype(float) - audio.mean()) ** 2, 4 * hop)[::hop]
    level = 10 * np.log10(np.maximum(power, 1e-12))
    peak = level.max()
    active = level > max(-54, peak - 28)
    if active.mean() > 0.35:
        return instrument, None
    active = ndimage.binary_closing(np.pad(active, 6), iterations=6)[6:-6]
    regions = np.flatnonzero(np.diff(np.r_[False, active, False])).reshape(-1, 2)
    # The bright sustained reed in GM carries upper harmonics even on players
    # that ignore filter cutoff (CC74).
    effect = pretty_midi.Instrument(111, name="Resonant swells")
    replaced: Set[int] = set()
    for a, b in regions:
        if not 100 <= b - a <= 600:
            continue
        start, end = a * hop / rate, min(len(audio), b * hop) / rate
        local = [n for n in notes if start < n.end and n.start < end]
        if len(local) < 6 or sum(n.pitch == key for n in local) < 3:
            continue
        ratios = np.array([2 ** ((n.pitch - key) / 12) for n in local])
        if np.any((ratios < 1) | (np.abs(ratios - np.rint(ratios)) > 0.04 * ratios)):
            continue
        if any(n.start < start - 0.12 or n.end > end + 0.12 for n in local):
            continue
        curve = _swell(audio[a * hop : b * hop], rate, pretty_midi.note_number_to_hz(key))
        if curve is None:
            continue
        brightness, cents = curve
        replaced.update(id(n) for n in local)
        effect.notes.append(pretty_midi.Note(max(n.velocity for n in local), key, start, end))
        for i, (color, bend) in enumerate(zip(brightness, cents)):
            time = (a + 2 * i) * hop / rate
            db = level[a + 2 * i] - peak
            expression = int(np.clip(127 * 10 ** (db / 42), 12, 127))
            effect.control_changes.append(pretty_midi.ControlChange(11, expression, time))
            effect.control_changes.append(pretty_midi.ControlChange(74, int(np.clip(12 * color, 25, 120)), time))
            effect.pitch_bends.append(pretty_midi.PitchBend(round(float(bend) * 8192 / 200), time))
        effect.pitch_bends.append(pretty_midi.PitchBend(0, end))
    if len(effect.notes) < 3:
        return instrument, None
    residual = deepcopy(instrument)
    residual.notes = [deepcopy(n) for n in notes if id(n) not in replaced]
    residual.pitch_bends = [
        b for b in residual.pitch_bends if not any(n.start <= b.time <= n.end for n in effect.notes)
    ]
    return residual, effect
