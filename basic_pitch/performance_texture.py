"""Follow sustained upper voices without striking a key at every change of level."""

from copy import deepcopy
from typing import List

import numpy as np
import pretty_midi
from scipy import ndimage


def _continuous(audio: np.ndarray, rate: int, note: pretty_midi.Note) -> bool:
    """Compare level and phase at this pitch, even when a second instrument plays over it."""
    center = round(note.start * rate)
    radius = round(0.017 * rate)
    offsets = np.rint(np.arange(-5, 6) * 0.008 * rate).astype(int)
    if center + offsets[0] < radius or center + offsets[-1] + radius >= len(audio):
        return False
    hz = pretty_midi.note_number_to_hz(note.pitch)
    if not 110 <= hz < 0.45 * rate:
        return False
    taps = np.arange(-radius, radius + 1)
    window = np.hanning(len(taps))
    omega = 2j * np.pi * hz / rate
    frames = audio[center + offsets[:, None] + taps]
    tone = (frames @ (window * np.exp(omega * taps))) * np.exp(omega * offsets) * (2 / window.sum())
    level = 20 * np.log10(np.abs(tone) + 1e-9)
    # Veto quiet gaps, fresh attacks and phase resets. A slightly detuned
    # sustained note has a steady phase drift, which is safe to subtract.
    drift = np.angle(tone[1:] * tone[:-1].conj())
    return bool(
        np.min(level[3:8]) > -68
        and np.max(level[4:10] - level[1:7]) < 5
        and np.max(np.abs(drift[2:8] - np.median(drift))) < 1.25
    )


def _gated(level: np.ndarray, frame_rate: float, bpm: float) -> bool:
    """Require two consecutive bars of audible, phase-locked sixteenth-note modulation."""
    if not 60 <= bpm <= 210:
        return False
    period = frame_rate * 15 / bpm
    width = round(16 * period)
    if len(level) < 2 * width:
        return False
    # A slow fade or a few isolated gaps should not turn a pad into a gated synth.
    floor = max(-65, float(np.percentile(level, 95)) - 24)
    motion = level - ndimage.uniform_filter1d(level, round(period * 2))
    phase = np.exp(2j * np.pi * np.arange(len(level)) / period)
    previous = 0j
    for start in range(0, len(level) - width + 1, width):
        bar = slice(start, start + width)
        pulse = complex(np.mean(phase[bar] * motion[bar]))
        strength = abs(pulse)
        if np.mean(level[bar] >= floor) < 0.85 or strength < 1.25 or strength * np.sqrt(2) < 0.55 * np.std(motion[bar]):
            previous = 0j
            continue
        current = pulse / strength
        if (current * previous.conjugate()).real >= 0.85:
            return True
        previous = current
    return False


def _levels(audio: np.ndarray, hop: int) -> np.ndarray:
    power = ndimage.uniform_filter1d(audio.astype(float) ** 2, 3 * hop)[::hop]
    return np.asarray(10 * np.log10(np.maximum(power, 1e-12)))


def _expression(part: pretty_midi.Instrument, audio: np.ndarray, rate: int, bpm: float = 0) -> None:
    """Carry the swells of a pad into MIDI CC11. Only send changes while notes sound."""
    hop = round(0.005 * rate)
    fast = _levels(audio, hop) if bpm else np.empty(0)
    gated = bool(bpm) and _gated(fast, rate / hop, bpm)
    if gated:
        level = fast
    else:
        hop = round(0.02 * rate)
        level = _levels(audio, hop)
    active = np.zeros(len(level), dtype=bool)
    for note in part.notes:
        active[int(note.start * rate / hop) : int(note.end * rate / hop) + 1] = True
    if not np.any(active):
        return
    reference = np.percentile(level[active], 95)
    if gated:
        # Synth strings respond promptly to short swells. Follow the actual
        # level, including off-grid accents, without creating new note attacks.
        part.program = 50
        depth = np.clip(122 * 10 ** ((level - reference) / 43), 8, 127)
    else:
        depth = np.clip(103 * 10 ** ((level - reference) / 65), 25, 117)
    previous = 0
    for i in np.flatnonzero(active):
        value = round(float(depth[i]))
        if abs(value - previous) >= 3:
            part.control_changes.append(pretty_midi.ControlChange(11, value, i * hop / rate))
            previous = value
    part.control_changes.sort(key=lambda c: c.time)


def perform_texture(
    instrument: pretty_midi.Instrument, audio: np.ndarray, sample_rate: int, bpm: float = 0
) -> pretty_midi.Instrument:
    """Replace a percussive default only when many split notes are audibly continuous."""
    if instrument.is_drum or instrument.program != 4 or len(instrument.notes) < 24:
        return instrument
    if audio.ndim != 1 or sample_rate < 8000 or len(audio) < sample_rate or not np.isfinite(audio).all():
        return instrument
    if any(c.number == 11 for c in instrument.control_changes):
        return instrument
    ordered = sorted(instrument.notes, key=lambda n: (n.pitch, n.start))
    adjacent = [
        i
        for i, (left, right) in enumerate(zip(ordered, ordered[1:]), 1)
        if left.pitch == right.pitch and 0 <= right.start - left.end <= 0.025
    ]
    if len(adjacent) < max(12, 0.3 * len(ordered)):
        return instrument
    centered = audio - np.mean(audio)
    joins = {i for i in adjacent if _continuous(centered, sample_rate, ordered[i])}
    if len(joins) < max(10, 0.13 * len(ordered)):
        return instrument

    result = deepcopy(instrument)
    held: List[pretty_midi.Note] = []
    for i, note in enumerate(sorted(result.notes, key=lambda n: (n.pitch, n.start))):
        if i in joins:
            held[-1].end = note.end
        else:
            held.append(note)
    result.notes = sorted(held, key=lambda n: n.start)
    result.program = 49  # Slow strings have a softer attack than the default electric piano.
    _expression(result, centered, sample_rate, bpm)
    return result
