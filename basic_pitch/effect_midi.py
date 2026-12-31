"""Represent tonal sound effects with measured pitch and expression on a dedicated channel."""

from typing import List, Optional, Sequence, Tuple

import numpy as np
import pretty_midi
from scipy import ndimage, signal

from basic_pitch.effect_samples import EffectClip

_BEND_RANGE = 12
_Trace = Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[Tuple[int, float, float]]]


def _continuous_peaks(power: np.ndarray, tonal: np.ndarray) -> np.ndarray:
    """Track competing harmonics through rough patches without octave flips."""
    peaks = np.where(power == ndimage.maximum_filter1d(power, 9, axis=1), power, 0)
    candidates = np.argpartition(peaks, -8, axis=1)[:, -8:]
    strength = np.take_along_axis(peaks, candidates, axis=1)
    strength = np.sqrt(strength / np.maximum(strength.max(axis=1, keepdims=True), 1e-20))
    strength[~tonal] = 0
    semitones = 12 * np.log2(np.maximum(candidates, 1))
    score = strength[0]
    previous = np.zeros_like(candidates)
    for i in range(1, len(strength)):
        transitions = score[:, None] - 0.22 * np.abs(semitones[i, None, :] - semitones[i - 1, :, None])
        previous[i] = transitions.argmax(axis=0)
        score = transitions.max(axis=0) + strength[i]
    best = int(score.argmax())
    path = np.empty(len(power), dtype=int)
    for i in reversed(range(len(power))):
        path[i] = candidates[i, best]
        best = previous[i, best]
    return path


def _trace(clip: EffectClip) -> Optional[_Trace]:
    """Track a bright, sustained partial. Shorter frames preserve the alternating tones of a ring."""
    ring = clip.label == "telephone"
    sr = clip.sample_rate
    size = round(sr * (0.016 if ring else 0.032))
    hop = round(sr * (0.005 if ring else 0.008))
    if sr < 2000 or len(clip.audio) < 2 * size or not np.isfinite(clip.audio).all():
        return None
    freq, times, spectrum = signal.stft(
        clip.audio, fs=sr, nperseg=size, noverlap=size - hop, nfft=4 * size, padded=False
    )
    power = np.abs(spectrum.T) ** 2
    level = np.sqrt(power.sum(axis=1))
    active = level > max(1e-5, 0.05 * level.max())
    power[:, (freq < 100) | (freq > 6500)] = 0
    peak = power.max(axis=1)
    # A single strong partial occupies several neighboring bins due to the padded Hann window.
    tonal = active & (peak > 0.035 * level**2)
    if tonal.sum() < max(4, active.sum() * 0.25):
        return None
    rows = np.arange(len(times))
    if ring:
        # A ring can alternate abruptly and its second harmonic may be louder than the fundamental.
        bins = power.argmax(axis=1)
        sub = bins[:, None] // 2 + np.arange(-3, 4)
        sub = sub[rows, power[rows[:, None], sub].argmax(axis=1)]
        bins = np.where(power[rows, sub] > 0.06 * peak, sub, bins)
    else:
        bins = _continuous_peaks(power, tonal)
    lead = power[rows, bins]
    tonal &= lead > 0.025 * peak
    if not tonal.any():
        return None
    # Refine the maximum between FFT bins, then interpolate over weak or noisy frames.
    left = power[rows, np.maximum(bins - 1, 0)]
    right = power[rows, np.minimum(bins + 1, len(freq) - 1)]
    shift = np.clip((right - left) / np.maximum(4 * lead - 2 * (left + right), 1e-20), -0.5, 0.5)
    hz = np.interp(times, times[tonal], (bins[tonal] + shift[tonal]) * freq[1])
    pitch = 69 + 12 * np.log2(ndimage.median_filter(hz, size=3) / 440)
    expression = np.sqrt(np.minimum(1, level / np.percentile(level[active], 95)))
    lower = None
    if not ring:
        # Only voice a lower partial if a separate spectral peak confirms it for at least 50 ms.
        local = ndimage.maximum_filter1d(power, size=9, axis=1)
        for harmonic in (2, 3, 4):
            sub = np.rint(hz / (harmonic * freq[1])).astype(int)
            supported = tonal & (sub >= 12) & (local[rows, sub] > peak * 0.06)
            supported = ndimage.binary_closing(supported, iterations=3)
            groups = ndimage.find_objects(ndimage.label(supported)[0])
            if groups:
                span = max((g[0] for g in groups), key=lambda s: s.stop - s.start)
                start = float(times[span.start])
                end = float(times[span.stop - 1])
                if end - start >= 0.05 and (lower is None or end - start > lower[2] - lower[1]):
                    lower = (round(12 * np.log2(harmonic)), start, end)
    return times, pitch, expression, lower


def _loudness(clip: EffectClip) -> float:
    """Level near the peak of the sounding part. Unusable audio counts as silent."""
    if not clip.audio.size or not np.isfinite(clip.audio).all():
        return 0.0
    level = np.abs(clip.audio)
    return float(np.percentile(level[level >= 0.05 * level.max()], 95))


def render_effects(label: str, clips: Sequence[EffectClip]) -> pretty_midi.Instrument:
    """Keep the recording's timing and pitch movement without allowing overlapping wheel automation."""
    if label not in ("telephone", "whinny"):
        raise ValueError("Expected telephone or whinny")
    events: List[Tuple[EffectClip, Optional[_Trace]]] = []
    for clip in sorted(clips, key=lambda c: c.start):
        if clip.label != label or clip.start < 0 or clip.end <= clip.start:
            continue
        if events and clip.start < events[-1][0].end:
            continue
        events.append((clip, _trace(clip)))
    measured = any(trace is not None for _, trace in events)
    program = 72 if label == "whinny" else (80 if measured else 124)
    part = pretty_midi.Instrument(program=program, name="Horse Whinny" if label == "whinny" else "Telephone")
    if measured:
        # Separate the RPN select, data entry and deselect steps even after MIDI tick rounding.
        for number, value, time in [
            (101, 0, 0),
            (100, 0, 0),
            (6, _BEND_RANGE, 0.01),
            (38, 0, 0.01),
            (101, 127, 0.02),
            (100, 127, 0.02),
        ]:
            part.control_changes.append(pretty_midi.ControlChange(number, value, time))
    # Expression is relative to each clip. Velocity carries the difference between
    # clips on the same square-root curve, with the loudest at full strength.
    levels = [_loudness(clip) for clip, _ in events]
    loudest = max(levels, default=0.0) or 1.0
    for i, (clip, trace) in enumerate(events):
        start, end = clip.start, clip.end
        gain = float(np.sqrt(levels[i] / loudest))
        if trace is None:
            if measured:
                part.pitch_bends.append(pretty_midi.PitchBend(0, start))
                part.control_changes.append(pretty_midi.ControlChange(11, 127, start))
            part.notes.append(pretty_midi.Note(max(1, round(90 * gain)), 60, start, end))
            continue
        times, pitch, expression, lower = trace
        key = int(round(np.median(pitch)))
        part.notes.append(pretty_midi.Note(max(1, round(100 * gain)), key, start, end))
        if lower is not None:
            interval, a, b = lower
            if start + a < end:
                velocity = max(1, round(78 * gain))
                part.notes.append(pretty_midi.Note(velocity, key - interval, start + a, min(end, start + b)))
        for time, value, volume in zip(times, pitch, expression):
            if start + time >= end:
                break
            wheel = int(np.clip(round(8192 * (value - key) / _BEND_RANGE), -8192, 8191))
            part.pitch_bends.append(pretty_midi.PitchBend(wheel, start + float(time)))
            part.control_changes.append(pretty_midi.ControlChange(11, round(127 * volume), start + float(time)))
        # Let the muted release die before restoring expression. Never reset over the next attack.
        gap = events[i + 1][0].start - end if i + 1 < len(events) else 1.0
        if gap >= 0.02:
            reset = end + min(0.3, gap / 2)
            part.control_changes.append(pretty_midi.ControlChange(11, 0, end))
            part.pitch_bends.append(pretty_midi.PitchBend(0, end))
            part.control_changes.append(pretty_midi.ControlChange(11, 127, reset))
    return part
