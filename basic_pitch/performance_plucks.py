"""Recover dynamics and timing in short, rhythmically repeated plucked parts."""

from copy import deepcopy
from typing import Dict, Optional

import numpy as np
import pretty_midi

from basic_pitch.performance_texture import _continuous


def _spectrum(audio: np.ndarray, rate: int, start: float) -> np.ndarray:
    left = max(0, round(start * rate))
    right = max(0, round((start + 0.096) * rate))
    clip = audio[left:right]
    return np.abs(np.fft.rfft(clip * np.hanning(len(clip)), round(rate * 0.2)))


def _level(spectrum: np.ndarray, hz: float) -> float:
    # Five Hz bins, allowing small tuning deviations at the top of the register.
    index = hz * 0.2
    return float(np.max(spectrum[round(0.98 * index) : round(1.02 * index) + 1], initial=0.0))


def refine_plucks(
    instrument: pretty_midi.Instrument,
    audio: np.ndarray,
    rate: int,
    bpm: float,
    *,
    other: Optional[np.ndarray] = None,
) -> pretty_midi.Instrument:
    """Require a clear pulse and separate low plucks from leaking high harmonics."""
    notes = instrument.notes
    if instrument.is_drum or instrument.program != 25 or len(notes) < 32 or instrument.control_changes:
        return instrument
    if audio.ndim != 1 or rate < 8000 or not np.isfinite(bpm) or bpm <= 0 or not np.isfinite(audio).all():
        return instrument
    if other is None or other.shape != audio.shape or not np.isfinite(other).all():
        return instrument
    if np.median([n.end - n.start for n in notes]) > 0.25 or not np.any(audio):
        return instrument

    # Let the played notes choose between triplets and straight sixteenths.
    starts = np.array([n.start for n in notes])
    steps = 60 / bpm / np.array([3, 4])
    phases = np.mean(np.exp(2j * np.pi * starts[:, None] / steps), axis=0)
    best = int(np.argmax(abs(phases)))
    if abs(phases[best]) < 0.42 or abs(phases[best]) - abs(phases[1 - best]) < 0.15:
        return instrument
    step = steps[best]
    origin = np.angle(phases[best]) * step / (2 * np.pi)

    peaks = [_spectrum(audio, rate, n.start).max() for n in notes]
    upper = max(84, np.median([n.pitch for n in notes]) + 19)
    leakage = set()
    for i, note in enumerate(notes):
        if note.pitch < upper or note.end - note.start > 0.5:
            continue
        hz = pretty_midi.note_number_to_hz(note.pitch)
        backing = _spectrum(other, rate, note.start)
        root = max(_level(backing, hz / multiple) for multiple in range(3, 9))
        if root > max(1.25 * peaks[i], 0.4 * backing.max(), 1e-6):
            leakage.add(i)
    if len(leakage) < 4 or len(leakage) == len(notes):
        return instrument

    # A faint harmonic may be the strongest sound in a quiet frame. Compare
    # with the part's other attacks before giving it a foreground velocity.
    reference = max(1e-6, 0.8 * np.percentile([v for i, v in enumerate(peaks) if i not in leakage], 85))
    result = deepcopy(instrument)
    last: Dict[int, pretty_midi.Note] = {}
    kept = []
    for i, note in sorted(enumerate(result.notes), key=lambda pair: pair[1].start):
        if i in leakage:
            continue
        hz = pretty_midi.note_number_to_hz(note.pitch)
        spectrum = _spectrum(audio, rate, note.start)
        attack = _level(spectrum, hz)
        before = _level(_spectrum(audio, rate, note.start - 0.1), hz)
        previous = last.get(note.pitch)
        if (
            previous
            and 0 <= note.start - previous.end < 0.025
            and 0.2 * before < attack < 1.25 * before
            and _continuous(audio, rate, note)
        ):
            # The fundamental continues through the detector's split.
            previous.end = max(previous.end, note.end)
            continue
        peak = peaks[i]
        if peak > 1e-6:
            # Preserve chord tones, but avoid playing each quiet partial at lead volume.
            weight = float(np.clip(attack / peak, 0.01, 1.0)) ** 0.23
            weight *= min(1.0, peak / reference) ** 0.43
            if note.pitch >= upper and attack < 4 * before:
                weight *= 0.65
            note.velocity = max(1, round(note.velocity * weight))
            target = origin + round((note.start - origin) / step) * step
            if attack > 1.6 * before and abs(target - note.start) < min(0.035, step * 0.22):
                earliest = previous.end if previous else 0.0
                if earliest <= target <= note.end - 0.025:
                    note.start = float(target)
        kept.append(note)
        last[note.pitch] = note

    result.notes = sorted(kept, key=lambda n: n.start)
    result.pitch_bends = [b for b in result.pitch_bends if b.pitch == 0 or any(n.start <= b.time < n.end for n in kept)]
    return result
