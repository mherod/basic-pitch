"""Track recurring horn-like sounds with a falling attack and a sustained tail."""

from math import gcd
from typing import List, Optional, Tuple

import numpy as np
import pretty_midi
from scipy import ndimage, signal

from basic_pitch.performance_pitch import _LEAD_HOP, _LEAD_RATE, _STEP, _gates, _lead_frames


def _falling_attack(pitch: np.ndarray, quality: np.ndarray) -> Optional[np.ndarray]:
    """Require a steep, continuous drop that settles on one periodic tone."""
    if np.median(quality) < 0.8:
        return None
    stable = np.median(pitch[65:])
    usable = (quality > 0.55) & (pitch > stable - 1.2) & (pitch < stable + 11)
    if np.mean(usable) < 0.75 or np.mean(abs(pitch[65:] - stable) < 0.55) < 0.75:
        return None
    curve = np.interp(np.arange(len(pitch)), np.flatnonzero(usable), pitch[usable])
    if curve[4] - stable < 3.0 or curve[4] - curve[36] < 2.3 or np.max(np.abs(np.diff(curve[:45]))) > 1.5:
        return None
    return np.asarray(ndimage.gaussian_filter1d(curve, 1.5))


def perform_horn(audio: np.ndarray, sample_rate: int) -> Optional[pretty_midi.Instrument]:
    """Use a second waveform match to distinguish repeated horn samples from melodic glides."""
    if audio.ndim != 1 or sample_rate < 4000 or len(audio) < sample_rate * 1.5 or not np.isfinite(audio).all():
        return None
    common = gcd(sample_rate, _LEAD_RATE)
    wave = signal.resample_poly(audio, _LEAD_RATE // common, sample_rate // common)
    level, pitch, quality = _lead_frames(wave)
    floor = max(-52, float(np.percentile(level, 98)) - 22, float(level.max()) - 32)
    proposals: List[Tuple[int, np.ndarray]] = []
    for a, b in _gates(level, floor):
        if not 0.6 <= (b - a) * _STEP <= 3.0:
            continue
        curve = _falling_attack(pitch[a:b], quality[a:b])
        if curve is not None:
            proposals.append((a, curve))
    if len(proposals) < 2:
        return None

    # The clearest example supplies the attack shape. Search the isolated waveform
    # once, including locations where another sound obscures the start or release.
    start, template = max(proposals, key=lambda item: np.median(quality[item[0] : item[0] + len(item[1])]))
    size = round(0.32 * _LEAD_RATE)
    offset = start * _LEAD_HOP
    attack = wave[offset : offset + size].astype(float)
    power = np.cumsum(np.r_[0.0, wave**2], dtype=float)
    local = power[size:] - power[:-size]
    dot = signal.correlate(wave, attack, mode="valid", method="fft")
    score = dot / np.sqrt(np.maximum(1e-10, local * np.dot(attack, attack)))
    peaks = signal.find_peaks(np.pad(score, 1), height=0.47, distance=round(len(template) * _LEAD_HOP * 0.8))[0] - 1
    if np.count_nonzero(score[peaks] >= 0.75) < 2:
        return None

    part = pretty_midi.Instrument(program=62, name="Horn slides")
    for pos in peaks:
        t = float(pos / _LEAD_RATE)
        if part.notes and t < part.notes[-1].end:
            continue
        a = round(pos / _LEAD_HOP)
        if a + len(template) > len(level) + 3 or np.median(level[a : a + 60]) < floor + 3:
            continue
        if score[pos] < 0.75:
            # In a busy mix, demand that the same offset predicts the sustained
            # tail too. A masked attack by itself is insufficient.
            n = min(len(template) * _LEAD_HOP, len(wave) - pos, len(wave) - offset)
            tail = wave[pos + size : pos + n]
            ref = wave[offset + size : offset + n]
            if np.dot(tail, ref) <= 0.4 * np.linalg.norm(tail) * np.linalg.norm(ref):
                continue
        curve = next((c for i, c in proposals if abs(i - a) < 12), template)
        end = min(t + len(curve) * _STEP, len(audio) / sample_rate)
        key = round(float(np.median(curve)))
        velocity = int(np.clip(112 + 2 * (np.median(level[a : a + 60]) + 22), 65, 120))
        part.notes.append(pretty_midi.Note(velocity, key, t, end))
        for i in range(0, len(curve), 2):
            if t + i * _STEP >= end:
                break
            wheel = int(np.clip((curve[i] - key) * 8192 / 12, -8192, 8191))
            part.pitch_bends.append(pretty_midi.PitchBend(wheel, t + i * _STEP))
        part.pitch_bends.append(pretty_midi.PitchBend(0, end))
    return part if len(part.notes) >= 2 else None
