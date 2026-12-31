"""Recover repeated, isolated vocal samples split into short notes by the pitch model."""

from copy import deepcopy
from typing import Optional

import numpy as np
import pretty_midi
from scipy import ndimage, signal

from basic_pitch.performance_pitch import _mono
from basic_pitch.performance_timbre import _gesture, _regions

_RATE = 8000
_HOP = 80


def _matches(clip: np.ndarray, peer: np.ndarray) -> bool:
    """Look for the central 350 ms anywhere in a peer, allowing trimmed attacks."""
    mid = len(clip) // 2
    reference = clip[mid - 1400 : mid + 1400]
    dot = signal.correlate(peer, reference, mode="valid")
    energy = np.cumsum(np.r_[0, peer**2], dtype=float)
    norm = np.dot(reference, reference) * (energy[len(reference) :] - energy[: -len(reference)])
    return bool(np.max(np.abs(dot) / np.sqrt(norm + 1e-10)) >= 0.70)


def _contour(clip: np.ndarray, anchor: int) -> Optional[np.ndarray]:
    """Track local periodicity in the octave of the reliable, recurring MIDI pitch."""
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(clip, 240), 480)[::_HOP][:-1]
    power = abs(np.fft.rfft(frames * np.hanning(480), n=1024)) ** 2
    corr = np.fft.irfft(power)
    corr /= np.maximum(corr[:, :1], 1e-12)
    # Estimate a register for the whole excerpt before tracking movement.
    # This stops louder harmonics from moving a single vowel by an octave.
    centre = _RATE / pretty_midi.note_number_to_hz(anchor)
    lags = np.arange(round(centre / np.sqrt(2)), round(centre * np.sqrt(2)) + 1)
    pooled = ndimage.maximum_filter1d(corr[:, : lags[-1] + 2], 3, axis=1)
    period = lags[np.argmax(pooled[:, lags].mean(axis=0) / lags**0.15)]
    candidates = lags[np.abs(np.log2(lags / period)) < 0.48]
    score = corr[:, candidates] - 0.65 * np.log2(candidates / period) ** 2
    peak = candidates[np.argmax(score, axis=1)]
    indices = np.arange(len(peak))
    # Parabolic interpolation avoids whole-bin pitch steps on high notes.
    left, mid, right = (corr[indices, peak + k] for k in (-1, 0, 1))
    if np.median(mid) < 0.28:
        return None
    offset = np.clip(0.5 * (right - left) / np.maximum(2 * mid - left - right, 1e-8), -0.5, 0.5)
    pitch = 69 + 12 * np.log2(_RATE / (peak + offset) / 440)
    voiced = mid > 0.25
    pitch = np.interp(indices, indices[voiced], pitch[voiced])
    return np.asarray(ndimage.gaussian_filter1d(ndimage.median_filter(pitch, 9), 3))


def perform_vocal_fx(instrument: pretty_midi.Instrument, audio: np.ndarray, sample_rate: int) -> pretty_midi.Instrument:
    """Join fragmented vocal samples with repeated waveform evidence. Use a ±12 wheel."""
    notes = instrument.notes
    if len(notes) < 12 or np.median([n.end - n.start for n in notes]) > 0.18:
        return instrument
    counts = np.bincount([n.pitch for n in notes])
    anchor = int(counts.argmax())
    if not 48 <= anchor <= 80 or counts[anchor] < len(notes) * 0.60:
        return instrument
    if any(cc.number in (11, 100, 101) for cc in instrument.control_changes):
        return instrument
    wave = _mono(instrument, audio, sample_rate, _RATE)
    if wave is None:
        return instrument
    energy = ndimage.uniform_filter1d(wave.astype(float) ** 2, 240)[::_HOP]
    level = 10 * np.log10(np.maximum(energy, 1e-12))
    active = level > max(-50, level.max() - 22)
    if active.mean() > 0.35:
        return instrument
    regions = _regions(ndimage.binary_closing(np.pad(active, 6), iterations=6)[6:-6])
    gates = [(i, j) for i, j in regions if 50 <= j - i <= 350 and j * _HOP <= len(wave)]
    if len(gates) < 3:
        return instrument
    clips = [wave[i * _HOP : j * _HOP] for i, j in gates]
    contours = [_contour(clip, anchor) for clip in clips]
    gestures = []
    for k, ((i, j), clip) in enumerate(zip(gates, clips)):
        peers = [m for m, peer in enumerate(clips) if k != m and _matches(clip, peer)]
        if not peers:
            continue
        pitch = contours[k]
        # With multiple matching copies, a clearer take can supply the
        # trajectory of a masked sample. Keep this copy's timing and volume.
        if pitch is None and len(peers) >= 2:
            for m in peers:
                other = contours[m]
                if other is not None and abs(len(other) / (j - i) - 1) < 0.2:
                    pitch = np.interp(np.linspace(0, len(other) - 1, j - i), np.arange(len(other)), other)
                    break
        if pitch is not None:
            gestures.append((i, j, pitch))
    if len(gestures) < max(3, 0.75 * len(gates)) or not any(np.ptp(pitch) > 0.65 for _, _, pitch in gestures):
        return instrument

    def replaced(note: pretty_midi.Note) -> bool:
        for i, j, pitch in gestures:
            if note.start < j / 100 and note.end > i / 100:
                return True
            # Very short fragments just past the gate can be the same vowel
            # trailing below the threshold. Keep any new audible attack.
            if 0 <= note.start - j / 100 <= 0.04 and note.end - note.start < 0.12:
                if abs(note.pitch - pitch[-1]) < 0.75 and not active[j : round(note.end * 100)].any():
                    return True
        return False

    result = deepcopy(instrument)
    result.notes = [n for n in result.notes if not replaced(n)]
    if len(result.notes) > 0.25 * len(notes):
        return instrument
    result.pitch_bends = [b for b in result.pitch_bends if any(n.start <= b.time <= n.end for n in result.notes)]
    for bend in result.pitch_bends:
        bend.pitch = round(bend.pitch / 6)  # Preserve the original ±2 wheel on untouched notes.
    for i, j, pitch in gestures:
        key = round(float(np.median(pitch)))
        db = ndimage.gaussian_filter1d(level[i:j], 2)
        _gesture(result, np.arange(i, j + 1) / 100, db, key, pitch - key)
    result.notes.sort(key=lambda n: n.start)
    result.pitch_bends.sort(key=lambda b: b.time)
    result.control_changes.sort(key=lambda c: c.time)
    return result
