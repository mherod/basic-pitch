"""Separate repeated attacks from splits in a dense, sustained accompaniment."""

from copy import deepcopy
from math import gcd
from typing import List

import numpy as np
import pretty_midi
from scipy import signal

_RATE = 11025


def _sustained(wave: np.ndarray, hz: float, time: float) -> bool:
    """Follow one partial through the boundary, ignoring swells on other pitches."""
    offsets = np.rint(np.arange(-5, 6) * 0.01 * _RATE).astype(int)
    radius = round(_RATE * np.clip(10 / hz, 0.021, 0.045))
    center = round(time * _RATE)
    if center + offsets[0] < radius or center + offsets[-1] + radius >= len(wave):
        return False
    taps = np.arange(-radius, radius + 1)
    frames = wave[center + offsets[:, None] + taps]
    window = np.hanning(len(taps))
    omega = 2j * np.pi * hz / _RATE
    tones = (frames @ (window * np.exp(omega * taps))) * np.exp(omega * offsets) * (2 / window.sum())
    levels = np.abs(tones)
    phase = np.angle(tones[1:] * tones[:-1].conj())
    return bool(
        levels.min() > max(0.0004, 0.4 * levels.max())
        and levels[6:].mean() < 1.6 * levels[:5].mean()
        and np.max(np.abs(phase - np.median(phase))) < 0.7
    )


def _support(wave: np.ndarray, note: pretty_midi.Note) -> float:
    """Compare the fundamental to the dominant peak, allowing a half-semitone of drift."""
    center = round((note.start + note.end) * _RATE / 2)
    frame = wave[max(0, center - 768) : center + 768]
    if len(frame) < 768:
        return 1.0
    spectrum = np.abs(np.fft.rfft(frame * np.hanning(len(frame)), 4096))
    index = round(pretty_midi.note_number_to_hz(note.pitch) * 4096 / _RATE)
    width = max(1, round(index * 0.029))
    if index + width >= len(spectrum) or spectrum.max() < 0.1:
        return 1.0
    return float(spectrum[index - width : index + width + 1].max() / spectrum.max())


def _protect_chords(part: pretty_midi.Instrument) -> None:
    """A bend follows a single voice. Center it as soon as a second note enters."""
    starts = np.sort([n.start for n in part.notes])
    ends = np.sort([n.end for n in part.notes])
    changes = {b.time: b.pitch for b in part.pitch_bends}
    part.pitch_bends = []
    current = 0
    for time in sorted(set(starts) | set(changes)):
        voices = np.searchsorted(starts, time, side="right") - np.searchsorted(ends, time, side="right")
        pitch = changes.get(time, current) if voices == 1 else 0
        if current != pitch:
            part.pitch_bends.append(pretty_midi.PitchBend(pitch, time))
            current = pitch


def refine_backing(
    instrument: pretty_midi.Instrument, audio: np.ndarray, rate: int, bpm: float
) -> pretty_midi.Instrument:
    """Keep a busy pad responsive without adding attacks at every transcription split."""
    if instrument.is_drum or instrument.program != 49 or len(instrument.notes) < 32 or not 60 <= bpm <= 210:
        return instrument
    if audio.ndim != 1 or rate < 8000 or len(audio) < rate or not np.isfinite(audio).all():
        return instrument
    notes = instrument.notes
    short = min(0.22, 22.5 / bpm)
    starts = np.sort([n.start for n in notes])
    ends = np.sort([n.end for n in notes])
    polyphony = np.searchsorted(starts, starts, side="right") - np.searchsorted(ends, starts, side="right")
    if np.median(polyphony) < 2 or np.median([n.end - n.start for n in notes]) > short:
        return instrument

    common = gcd(rate, _RATE)
    wave = signal.resample_poly(audio, _RATE // common, rate // common)
    result = deepcopy(instrument)
    held: List[pretty_midi.Note] = []
    for note in sorted(result.notes, key=lambda n: (n.pitch, n.start)):
        if held and held[-1].pitch == note.pitch and 0 <= note.start - held[-1].end <= 0.035:
            if _sustained(wave, pretty_midi.note_number_to_hz(note.pitch), (held[-1].end + note.start) / 2):
                held[-1].end = note.end
                continue
        held.append(note)
    if len(notes) - len(held) < max(8, 0.08 * len(notes)):
        return instrument

    # The slow-string attack can occupy most of a short accompaniment note.
    # Use the quicker, louder ensemble with a compensating reduction in velocity.
    result.program = 48
    result.notes = sorted(held, key=lambda n: n.start)
    for note in result.notes:
        gain = 0.8
        if note.end - note.start < short:
            gain *= min(1.0, 0.45 + 3 * _support(wave, note))
        note.velocity = max(1, round(note.velocity * gain))
    if result.pitch_bends:
        _protect_chords(result)
    return result
