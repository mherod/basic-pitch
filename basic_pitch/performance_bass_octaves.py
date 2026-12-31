"""Recover a sustained bass fundamental when the decoder hops between overtones."""

from copy import deepcopy
from typing import List, Tuple

import numpy as np
import pretty_midi
from scipy import ndimage

from basic_pitch.performance_pitch import _mono

_RATE = 2205


def _roots(wave: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Use the lowest prominent bass peak, including when its octave is louder."""
    width = 440
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(wave, width // 2), width)
    pitches: List[int] = []
    for first in range(0, len(centers), 256):
        frames = windows[centers[first : first + 256]]
        spectrum = abs(np.fft.rfft(frames * np.hanning(width), n=_RATE))[:, :220]
        peaks = (spectrum == ndimage.maximum_filter1d(spectrum, 11, axis=1)) & (
            spectrum > 0.15 * spectrum.max(axis=1, keepdims=True)
        )
        index = 23 + np.argmax(peaks[:, 23:111], axis=1)
        rows = np.arange(len(index))
        left, mid, right = (spectrum[rows, index + i] for i in (-1, 0, 1))
        hz = index + np.clip(0.5 * (right - left) / np.maximum(2 * mid - left - right, 1e-8), -0.5, 0.5)
        pitch = np.rint(69 + 12 * np.log2(hz / 440)).astype(int)
        pitches.extend(np.where(peaks[rows, index] & (mid > 0.10), pitch, 0))
    return np.asarray(pitches)


def _continuous(wave: np.ndarray, start: float, pitch: int) -> bool:
    """Require continuous fundamental phase across the split and no amplitude attack."""
    offsets = np.arange(-5, 6) * 20
    taps = np.arange(-72, 73)
    center = round(start * _RATE)
    if center < 172 or center + 172 >= len(wave):
        return False
    frames = wave[center + offsets[:, None] + taps]
    omega = 2j * np.pi * pretty_midi.note_number_to_hz(pitch) / _RATE
    tone = (frames @ (np.hanning(len(taps)) * np.exp(omega * taps))) * np.exp(omega * offsets)
    level = 20 * np.log10(abs(tone) + 1e-8)
    drift = np.angle(tone[1:] * tone[:-1].conj())
    return bool(
        level.min() > -20 and np.max(level[4:] - level[:-4]) < 5 and np.max(abs(drift - np.median(drift))) < 0.7
    )


def stabilize_bass(instrument: pretty_midi.Instrument, audio: np.ndarray, sample_rate: int) -> pretty_midi.Instrument:
    """Only correct repeated register jumps above a stable, audible bass fundamental."""
    if instrument.program != 38 or len(instrument.notes) < 6 or instrument.control_changes:
        return instrument
    notes = sorted(instrument.notes, key=lambda n: n.start)
    # Isolated register changes, even a few rapid fills, are common in real bass lines.
    jumps = np.array([b.start for a, b in zip(notes, notes[1:]) if abs(a.pitch - b.pitch) >= 10])
    if len(jumps) < 3 or np.median(np.searchsorted(jumps, jumps + 1) - np.arange(len(jumps))) < 3:
        return instrument
    wave = _mono(instrument, audio, sample_rate, _RATE)
    if wave is None:
        return instrument
    centers = np.array([round((n.start + n.end) * _RATE / 2) for n in notes])
    if centers.min() < 0 or centers.max() >= len(wave):
        return instrument
    roots = _roots(wave - wave.mean(), centers)
    smooth = ndimage.median_filter(roots, 3, mode="nearest")
    # At a pitch transition the analysis window can straddle two roots.
    # A tiny split can still agree exactly with its neighbour's octave.
    for i, note in enumerate(notes):
        if note.end - note.start < 0.1 and (note.pitch - smooth[i]) % 12:
            for near in (i + 1, i - 1):
                if 0 <= near < len(notes) and note.pitch - roots[near] == 12:
                    smooth[i] = roots[near]
                    break
    gaps = np.array([b.start - a.end for a, b in zip(notes, notes[1:])])
    # A weak fundamental may briefly disappear under a louder second partial.
    # Only pool octave-related estimates; require a strong majority below.
    bounds = np.r_[0, np.flatnonzero((np.diff(smooth) % 12 != 0) | (gaps > 0.5)) + 1, len(notes)]
    result = deepcopy(instrument)
    ordered = sorted(result.notes, key=lambda n: n.start)
    kept: List[pretty_midi.Note] = []
    edits: List[Tuple[float, float]] = []
    for a, b in zip(bounds, bounds[1:]):
        group = ordered[a:b]
        root = int(np.median(smooth[a:b]))
        pitches = np.array([n.pitch for n in group])
        ratios = 2 ** ((pitches - root) / 12)
        harmonic = (ratios >= 1) & (np.abs(ratios - np.rint(ratios)) < 0.04 * ratios)
        if (
            root == 0
            or len(group) < 4
            or np.mean(roots[a:b] == root) < 0.65
            or np.mean(harmonic) < 0.8
            or np.sum(abs(np.diff(pitches)) >= 10) < 2
        ):
            kept.extend(group)
            continue
        edits.append((group[0].start, group[-1].end))
        for i, note in enumerate(group):
            note.pitch = root
            if (
                i
                and _continuous(wave, note.start, root)
                and all(_continuous(wave, t, root) for t in np.arange(kept[-1].end, note.start - 0.015, 0.045))
            ):
                kept[-1].end = note.end
                kept[-1].velocity = max(note.velocity, kept[-1].velocity)
            else:
                kept.append(note)
    if not edits:
        return instrument
    result.notes = kept
    if result.pitch_bends:
        bends = [p for p in result.pitch_bends if not any(start <= p.time < end for start, end in edits)]
        bends.extend(pretty_midi.PitchBend(0, start) for start, _ in edits)
        result.pitch_bends = sorted(bends, key=lambda p: p.time)
    return result
