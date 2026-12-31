"""Recover an exposed reed-like lead when the same recorded phrase returns in the mix."""

from copy import deepcopy
from typing import List, Optional, Tuple

import numpy as np
import pretty_midi
from scipy import ndimage, signal

_RATE = 11025
_HOP = 110


def _trace(clip: np.ndarray) -> List[Tuple[int, np.ndarray, np.ndarray]]:
    """Demand a dominant fundamental, strong upper harmonics, bends and sustained notes."""
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(clip, 330), 660)[::_HOP]
    magnitude = abs(np.fft.rfft(frames * np.hanning(660), 2048))
    keys = np.arange(55, 80, 0.1)
    bins = np.rint(440 * 2 ** ((keys - 69) / 12)[:, None] * np.arange(1, 7) * 2048 / _RATE).astype(int)
    score = 1.8 * magnitude[:, bins[:, 0]]
    for harmonic in bins.T[1:]:
        score += magnitude[:, harmonic]
    best = score.argmax(axis=1)
    partials = magnitude[np.arange(len(best))[:, None], bins[best]]
    # Equivalent noise bandwidth of the Hann window in padded FFT bins.
    share = 1.5 * 2048 / 660 * (partials**2).sum(axis=1) / ((magnitude**2).sum(axis=1) + 1e-9)
    bright = partials[:, 1:].sum(axis=1) > partials[:, 0] * 0.8
    level = 20 * np.log10(np.linalg.norm(partials, axis=1) / 165 + 1e-9)
    valid = (share > 0.4) & (level > max(-50, level.max() - 18))
    if np.mean(valid & bright) < 0.55 or np.median(share) < 0.58:
        return []
    pitch = ndimage.median_filter(keys[best], 5)
    cuts = np.r_[0, 1 + np.flatnonzero(abs(np.diff(pitch)) > 0.8), len(pitch)]
    phrases = []
    for a, b in zip(cuts, cuts[1:]):
        audible = np.flatnonzero(valid[a:b])
        if len(audible) < max(6, 0.55 * (b - a)):
            continue
        start, end = a + audible[0], a + audible[-1] + 1
        curve = np.interp(np.arange(start, end), a + audible, pitch[a + audible])
        phrases.append((int(start), ndimage.gaussian_filter1d(curve, 1.2), level[start:end]))
    long = [curve for _, curve, _ in phrases if len(curve) >= 60]
    if len(long) < 2 or len(phrases) < 5 or sum(map(len, long)) < 0.48 * len(pitch):
        return []
    if np.ptp([np.median(c) for c in long]) < 3 or np.median([np.ptp(c) for c in long]) < 0.4:
        return []
    return phrases


def _copies(high: np.ndarray, offset: int, size: int) -> np.ndarray:
    """Verify the recording itself across four bars, even where chords mask the lead."""
    ref = high[offset : offset + size]
    power = np.cumsum(np.r_[0.0, high**2], dtype=float)
    energy = power[size:] - power[:-size]
    dot = signal.correlate(high, ref, mode="valid", method="fft")
    reference = np.dot(ref, ref)
    corr = dot / np.sqrt(np.maximum(1e-10, energy * reference))
    # In a silent window, FFT roundoff divided by near-zero energy can exceed
    # even the exact match. Reject copies more than 20 dB below the reference.
    corr[energy < 0.01 * reference] = 0
    peaks = signal.find_peaks(np.pad(corr, 1), distance=round(0.95 * size), height=0.17)[0] - 1
    if np.count_nonzero(corr[peaks] >= 0.27) < 3:
        return np.empty(0, dtype=int)
    return np.asarray(peaks)


def _supported(ref: np.ndarray, local: np.ndarray) -> bool:
    """Never fill a missing note simply because the surrounding phrase repeated."""
    return bool(
        np.dot(local, ref) > 0.1 * np.linalg.norm(local) * np.linalg.norm(ref)
        and np.linalg.norm(local) > 0.06 * np.linalg.norm(ref)
    )


def separate_reed(
    instrument: pretty_midi.Instrument, audio: np.ndarray, rate: int, bpm: float
) -> Tuple[pretty_midi.Instrument, Optional[pretty_midi.Instrument]]:
    """Follow both takes of an opening solo separately. Keep other parts under the returning lead."""
    if instrument.is_drum or not instrument.notes or not 60 <= bpm <= 210 or rate < 8000 or audio.ndim != 1:
        return instrument, None
    size = round(16 * 60 * _RATE / bpm)
    if len(audio) / rate < 3 * size / _RATE or not np.isfinite(audio).all():
        return instrument, None
    wave = signal.resample_poly(audio - audio.mean(), _RATE, rate)
    lead = pretty_midi.Instrument(65, name="Reed lead")
    high = signal.sosfilt(signal.butter(3, 880, fs=_RATE, btype="highpass", output="sos"), wave).astype(np.float32)
    for offset in (0, size):
        notes = _trace(wave[offset : offset + size])
        if not notes:
            continue
        for pos in _copies(high, offset, size):
            if any(pos / _RATE + 0.1 < n.end and n.start < (pos + size) / _RATE - 0.1 for n in lead.notes):
                continue
            for frame, curve, level in notes:
                a, b = frame * _HOP, min(size, (frame + len(curve)) * _HOP)
                if not _supported(high[offset + a : offset + b], high[pos + a : pos + b]):
                    continue
                start, end = (pos + a) / _RATE, (pos + b) / _RATE
                if any(start < n.end and n.start < end for n in lead.notes):
                    continue
                key = round(float(np.median(curve)))
                lead.notes.append(pretty_midi.Note(112 if pos == offset else 94, key, start, end))
                for i, (pitch, db) in enumerate(zip(curve, ndimage.gaussian_filter1d(level, 3))):
                    time = start + i * _HOP / _RATE
                    amount = round(float(np.clip(pitch - key, -1.99, 1.99)) * 4096)
                    lead.pitch_bends.append(pretty_midi.PitchBend(amount, time))
                    lead.control_changes.append(
                        pretty_midi.ControlChange(11, int(np.clip(121 + 2.5 * (db + 17), 45, 124)), time)
                    )
    if not lead.notes:
        return instrument, None
    lead.notes.sort(key=lambda n: n.start)
    lead.pitch_bends.sort(key=lambda bend: bend.time)
    lead.control_changes.sort(key=lambda cc: cc.time)

    def doubled(n: pretty_midi.Note) -> bool:
        return any(
            abs(n.pitch - cue.pitch) <= 1 and min(n.end, cue.end) - max(n.start, cue.start) >= 0.45 * (n.end - n.start)
            for cue in lead.notes
        )

    backing = deepcopy(instrument)
    backing.notes = [n for n in backing.notes if not doubled(n)]
    if len(backing.notes) == len(instrument.notes):
        return instrument, None
    backing.pitch_bends = [
        b for b in backing.pitch_bends if b.pitch == 0 or any(n.start <= b.time <= n.end for n in backing.notes)
    ]
    return backing, lead


def remove_reed_bleed(
    guitar: pretty_midi.Instrument, lead: pretty_midi.Instrument, audio: np.ndarray, source: np.ndarray, rate: int
) -> pretty_midi.Instrument:
    """Suppress short high partials leaking into a much quieter adjacent stem."""
    if guitar.program != 25 or audio.shape != source.shape:
        return guitar

    def leaked(note: pretty_midi.Note) -> bool:
        if note.end - note.start > 0.2 or note.velocity >= 96:
            return False
        middle = (note.start + note.end) / 2
        active = next((n for n in lead.notes if n.start <= middle <= n.end), None)
        if active is None or note.pitch < active.pitch - 1:
            return False
        region = slice(round(note.start * rate), round(note.end * rate))
        # Upper partials can be relatively strong in a very quiet stem.
        high = note.pitch >= active.pitch + 12 and np.mean(audio[region] ** 2) < 0.0004
        return bool(np.linalg.norm(audio[region]) < (0.2 if high else 0.13) * np.linalg.norm(source[region]))

    keep = [n for n in guitar.notes if not leaked(n)]
    if len(keep) == len(guitar.notes):
        return guitar
    result = deepcopy(guitar)
    result.notes = deepcopy(keep)
    result.pitch_bends = [
        b for b in result.pitch_bends if b.pitch == 0 or any(n.start <= b.time <= n.end for n in keep)
    ]
    return result
