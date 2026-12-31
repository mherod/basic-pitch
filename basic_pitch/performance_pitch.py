"""Recover gestures from monophonic stems, with the original MIDI as a fallback."""

from bisect import bisect_right
from copy import deepcopy
from math import gcd
from typing import Iterator, List, Optional, Set, Tuple

import librosa
import numpy as np
import pretty_midi
from scipy import ndimage, signal

# Analysis rates share the same approximately 5 ms frame times.
_LEAD_RATE = 11025
_BASS_RATE = 2205
_LEAD_HOP = 55
_STEP = _LEAD_HOP / _LEAD_RATE


def _mono(instrument: pretty_midi.Instrument, audio: np.ndarray, sr: int, rate: int) -> Optional[np.ndarray]:
    notes = sorted(instrument.notes, key=lambda n: n.start)
    if instrument.is_drum or not notes or any(a.end > b.start + 0.01 for a, b in zip(notes, notes[1:])):
        return None
    if sr < 2000 or audio.ndim != 1 or len(audio) < 0.3 * sr or not np.isfinite(audio).all():
        return None
    if np.max(np.abs(audio)) < 1e-4:
        return None
    common = gcd(sr, rate)
    return np.asarray(signal.resample_poly(audio, rate // common, sr // common))


def _gates(level: np.ndarray, floor: float) -> Iterator[Tuple[int, int]]:
    """Bridge dropouts of up to two frames. Preserve gates touching either file boundary."""
    active = ndimage.binary_closing(np.pad(level > floor, 1))[1:-1]
    for a, b in np.flatnonzero(np.diff(np.r_[False, active, False])).reshape(-1, 2):
        yield int(a), int(b)


def _add(track: pretty_midi.Instrument, start: int, pitch: np.ndarray, velocity: float, wheel: int) -> None:
    """Anchor one note near the median, leaving room for the measured bend in either direction."""
    curve = ndimage.gaussian_filter1d(pitch, 1.35)
    curve[:3], curve[-3:] = curve[3], curve[-4]
    low, high = np.percentile(curve, [1, 99])
    key = int(round(np.clip(np.median(curve), high - wheel, low + wheel)))
    end = (start + len(curve) - 0.3) * _STEP
    track.notes.append(pretty_midi.Note(int(np.clip(velocity, 30, 120)), key, start * _STEP, end))
    for i in range(0, len(curve), 2):
        amount = int(np.clip(round((curve[i] - key) * 8192 / wheel), -8192, 8191))
        track.pitch_bends.append(pretty_midi.PitchBend(amount, (start + i) * _STEP))
    track.pitch_bends.append(pretty_midi.PitchBend(0, end))


def _lead_frames(wave: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Follow short pitch scoops with YIN and check waveform agreement one local period apart."""
    hop, width = _LEAD_HOP, 460
    levels = ndimage.uniform_filter1d(wave.astype(float) ** 2, 132)[::hop]
    padded = np.pad(wave, width // 2)
    pitches = np.empty(len(levels))
    quality = np.empty(len(levels))
    # Limit temporary analysis buffers on long recordings.
    for first in range(0, len(levels), 2000):
        last = min(first + 2000, len(levels))
        clip = padded[first * hop : (last - 1) * hop + width]
        hz = librosa.yin(
            clip,
            sr=_LEAD_RATE,
            frame_length=width,
            hop_length=hop,
            fmin=86,
            fmax=850,
            trough_threshold=0.21,
            center=False,
        )
        pitches[first:last] = librosa.hz_to_midi(hz)
        lag = np.rint(_LEAD_RATE / hz).astype(int)[:, None]
        indices = np.arange(len(hz))[:, None] * hop + np.arange(width // 4, 3 * width // 4) - lag // 2
        a, b = clip[indices], clip[indices + lag]
        quality[first:last] = 2 * (a * b).sum(axis=1) / ((a**2 + b**2).sum(axis=1) + 1e-10)
    return 10 * np.log10(np.maximum(levels, 1e-12)), ndimage.median_filter(pitches, 3), quality


def _same_fragment(wave: np.ndarray, start: int, stop: int, offset: int) -> bool:
    """Verify a short attack at the same relative point beside a second confirmed glide."""
    lo, hi = (start + offset - 4) * _LEAD_HOP, (stop + offset + 4) * _LEAD_HOP
    if lo < 0 or hi > len(wave) or abs(offset) < stop - start + 4:
        return False
    clip = wave[start * _LEAD_HOP : stop * _LEAD_HOP]
    peer = wave[lo:hi]
    dot = signal.correlate(peer, clip, mode="valid")
    energy = np.cumsum(np.r_[0, peer**2], dtype=float)
    # Symmetric normalization rejects both poor matches and a quiet copy leaking through.
    norm = np.dot(clip, clip) + energy[len(clip) :] - energy[: -len(clip)]
    return bool(np.max(2 * dot / (norm + 1e-12)) >= 0.85)


def _phrases(
    wave: np.ndarray, level: np.ndarray, pitch: np.ndarray, quality: np.ndarray, ceiling: float
) -> List[Tuple[int, int]]:
    """Find repeated glide shapes and the short, gated notes sharing their landing pitch."""
    gates = []
    sweeps = []
    for a, b in _gates(level, ceiling - 17):
        # Fast discontinuities between consecutive frames are new attacks, not glissandi.
        cuts = np.r_[a, a + 1 + np.flatnonzero(np.abs(np.diff(pitch[a:b])) > 2), b]
        for start, stop in zip(cuts, cuts[1:]):
            if stop - start < 9 or np.percentile(level[start:stop], 80) < ceiling - 13:
                continue
            confidence = np.median(quality[start:stop])
            core = pitch[start + 2 : stop - 2]
            if confidence < 0.40 or np.ptp(core) > 23:
                continue
            gates.append((int(start), int(stop), confidence))
            if confidence >= 0.86 and len(core) >= 24 and abs(core[-1] - core[0]) >= 3:
                shape = np.interp(np.linspace(0, len(core) - 1, 16), np.arange(len(core)), core)
                sweeps.append((int(start), int(stop), shape - np.mean(shape)))
    seeds = set()
    repeats = set()
    for i, (a, b, shape) in enumerate(sweeps):
        for c, d, other in sweeps[:i]:
            if abs((b - a) / (d - c) - 1) <= 0.18 and np.mean((shape - other) ** 2) < 0.25:
                seeds.update([(a, b), (c, d)])
                if abs(pitch[a + 3] - pitch[c + 3]) < 0.75:
                    repeats.update([(a, b, c - a), (c, d, a - c)])
    selected = []
    for start, stop, confidence in gates:
        anchored = confidence >= 0.80 and any(
            max(start - b, a - stop) * _STEP <= 1.75
            and min(abs(pitch[x] - pitch[y]) for x in (start + 3, stop - 4) for y in (a + 3, b - 4)) < 1.2
            for a, b in seeds
        )
        # Layered attacks can obscure a periodic contour. Keep only the pitch measured
        # here, and only if the actual audio agrees beside a matching repeated sweep.
        if anchored or (
            (stop - start) * _STEP <= 0.25
            and any(
                max(start - b, a - stop) * _STEP <= 1.5 and _same_fragment(wave, start, stop, offset)
                for a, b, offset in repeats
            )
        ):
            selected.append((start, stop))
    return selected


def perform_lead(
    instrument: pretty_midi.Instrument, audio: np.ndarray, sample_rate: int
) -> Tuple[pretty_midi.Instrument, Optional[pretty_midi.Instrument]]:
    """Split a recurring gliding lead from other material on the same stem. Use a ±12 wheel on the lead."""
    wave = _mono(instrument, audio, sample_rate, _LEAD_RATE)
    if wave is None:
        return instrument, None
    level, pitch, quality = _lead_frames(wave)
    ceiling = max(float(np.percentile(level, 98)), float(level.max()) - 12)
    gates = _phrases(wave, level, pitch, quality, ceiling)
    if not gates:
        return instrument, None
    lead = pretty_midi.Instrument(program=81, name="Gliding lead")
    covered = np.zeros(len(level), dtype=bool)
    for start, stop in gates:
        _add(lead, start, pitch[start:stop], 116 + 2 * (np.median(level[start:stop]) - ceiling), 12)
        covered[start:stop] = True

    def moved(note: pretty_midi.Note) -> bool:
        # A single decoder note can straddle two gates with its midpoint in the rest.
        a, b = round(note.start / _STEP), round(note.end / _STEP)
        overlap = covered[max(0, a) : b]
        return bool(overlap.size and np.count_nonzero(overlap) >= 0.25 * (b - a))

    residual = deepcopy(instrument)
    residual.notes = [n for n in residual.notes if not moved(n)]
    if len(residual.notes) == len(instrument.notes):
        return instrument, None
    # Remove wheel data only where notes moved. Keep a held bend at the start of a retained note.
    if residual.notes:
        times = [bend.time for bend in residual.pitch_bends]
        kept: Set[int] = set()
        for n in residual.notes:
            a = max(0, bisect_right(times, n.start) - 1)
            kept.update(range(a, bisect_right(times, n.end)))
        residual.pitch_bends = [bend for i, bend in enumerate(residual.pitch_bends) if i in kept]
    else:
        residual.pitch_bends.clear()
    return residual, lead


def perform_bass(instrument: pretty_midi.Instrument, audio: np.ndarray, sample_rate: int) -> pretty_midi.Instrument:
    """Match smooth bass tones or follow the sub-band envelope and phase with a ±2 wheel."""
    wave = _mono(instrument, audio, sample_rate, _BASS_RATE)
    if wave is None:
        return instrument
    if np.mean([n.pitch < 37 for n in instrument.notes]) < 0.7:
        # At low pitches the GM ocarina approximates a sine wave. Keep the
        # original notes, bends and dynamics when only the timbre needs changing.
        if instrument.program == 38 and np.mean([37 <= n.pitch <= 49 for n in instrument.notes]) >= 0.9:
            freq, power = signal.welch(wave, _BASS_RATE, nperseg=min(1024, len(wave)), scaling="density")
            fundamental = power[(freq >= 67) & (freq <= 140)].sum() * freq[1]
            # Compare with full-band energy so bright overtones lost in resampling
            # still disqualify a plucked or distorted bass.
            if fundamental >= 0.9 * np.mean(audio**2):
                smooth = deepcopy(instrument)
                smooth.program = 79
                smooth.name = "Round bass"
                return smooth
        return instrument
    band = signal.sosfiltfilt(signal.butter(4, (27, 66), fs=_BASS_RATE, btype="bandpass", output="sos"), wave)
    if np.sum(band**2) < np.sum(wave**2) * 0.67:
        return instrument
    analytic = signal.hilbert(band)
    hz = ndimage.gaussian_filter1d(np.gradient(np.unwrap(np.angle(analytic))) * _BASS_RATE / (2 * np.pi), 30)
    level = 20 * np.log10(np.abs(analytic[::11]) + 1e-8)
    pitch = librosa.hz_to_midi(np.clip(hz[::11], 25, 90))
    ceiling = max(float(np.percentile(level, 96)), float(level.max()) - 12)
    bass = pretty_midi.Instrument(program=38, name="Sub bass")
    for start, stop in _gates(level, ceiling - 11.5):
        dips = signal.find_peaks(-level[start:stop], prominence=6, distance=19)[0] + start
        dips = dips[(level[dips] < ceiling - 4.5) & (dips > start + 12) & (dips < stop - 12)]
        cuts = np.r_[start, dips, stop]
        for a, b in zip(cuts, cuts[1:]):
            if b - a < 14 or np.median(level[a:b]) < ceiling - 9.5:
                continue
            curve = pitch[a:b].copy()
            middle = np.median(curve[4:-4])
            # The Hilbert phase at an attack or release is unreliable.
            curve[:5], curve[-5:] = curve[5], curve[-6]
            stable = middle + 0.57 * np.clip(curve - middle, -1.3, 1.3)
            _add(bass, int(a), stable, 87 + 1.9 * (np.median(level[a:b]) - ceiling), 2)
    return bass if len(bass.notes) >= 3 else instrument
