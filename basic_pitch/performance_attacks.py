"""Recover attacks that separation moved to another stem or made too quiet to detect.

A picked line keeps its sound even when a separator hands it from the guitar to the piano or
the bass. Look for each attack in all pitched stems at once, and compare it with attacks that
already have notes. Several close matches must agree on a note before it is added.

Each attack stands alone. No bar length, tempo or phrase order is assumed, so a changed ending
matches the copies it really follows, and a passage that never repeats gains nothing.
"""

from copy import deepcopy
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pretty_midi
from scipy import ndimage, signal

RATE = 16000
_HOP = 80  # 5 ms.
_FFT = 1024
_NEAR = 0.045  # A note this close to an attack already plays it.
_AGAIN = 0.075  # A click this close to an attack of the same pitch belongs to it.
_ALIKE = 0.86
_VOTES = 4
_NEIGHBOURS = 8
_BINS = 36  # Per octave, enough to tell semitones apart.
_LOWEST = 82.4
_HARMONICS = (12, 19, 24, 28, 31, 36)

_Label = Dict[int, Tuple[pretty_midi.Note, str]]


@dataclass(frozen=True)
class Attack:
    """One new note, and the track whose notes it matches."""

    track: str
    note: pretty_midi.Note
    similarity: float
    votes: int


def _spectrogram(wave: np.ndarray) -> np.ndarray:
    padded = np.pad(wave, (_FFT // 2, _FFT // 2)).astype(np.float32)
    frames = np.lib.stride_tricks.sliding_window_view(padded, _FFT)[::_HOP]
    window = np.hanning(_FFT).astype(np.float32)
    rows = [np.fft.rfft(frames[i : i + 4096] * window).astype(np.complex64) for i in range(0, len(frames), 4096)]
    return np.concatenate(rows)


def restore_pool(pitched: np.ndarray, drums: Optional[np.ndarray], mix: Optional[np.ndarray]) -> np.ndarray:
    """Return the sum of the pitched stems, with energy that separation lost taken from the mix.

    The stems decide what share of each frequency is pitched. Apply that share to the recording,
    and use the result only where the stems together fall well short of it.
    """
    if drums is None or mix is None:
        return pitched
    size = max(len(pitched), len(drums), len(mix))
    p, d, m = (_spectrogram(np.pad(wave, (0, size - len(wave)))) for wave in (pitched, drums, mix))
    power, other = (ndimage.uniform_filter(np.abs(x), (5, 3)) for x in (p, d))
    share = power**1.2 / (power**1.2 + other**1.2 + 1e-9)
    # Where both are empty, their share says nothing about the mix.
    share *= power + other > 1e-3 * float(np.max(power + other, initial=1e-9))
    masked = m * share
    lost = ndimage.uniform_filter(np.abs(masked) ** 2, 9) > 4 * ndimage.uniform_filter(np.abs(p) ** 2, 9)
    kept = np.where(lost, masked, p)[::2]
    window = np.hanning(_FFT)
    result, weight = np.zeros(size + 2 * _FFT), np.zeros(size + 2 * _FFT)
    for i, frame in enumerate(np.fft.irfft(kept, n=_FFT, axis=1)):
        at = i * 2 * _HOP
        result[at : at + _FFT] += frame * window
        weight[at : at + _FFT] += window**2
    return np.asarray((result / np.maximum(weight, 0.1))[_FFT // 2 : _FFT // 2 + len(pitched)], dtype=np.float32)


def _onsets(level: np.ndarray) -> np.ndarray:
    """Find frames where new energy enters at many frequencies or strongly at a few."""
    scale = float(np.percentile(level, 99.5)) + 1e-9
    logs = np.log1p(30 * level / scale)
    rise = np.maximum(0, logs[6:] - logs[:-6]).mean(axis=1)
    rise = np.pad(ndimage.gaussian_filter1d(rise, 1.5), (3, 3))
    floor = ndimage.median_filter(rise, 61) + 0.25 * float(np.percentile(rise, 95))
    peaks = signal.find_peaks(rise, distance=8)[0]
    peaks = peaks[(rise[peaks] > floor[peaks]) & (peaks >= 13) & (peaks < len(level) - 17)]
    return np.asarray(peaks)


def _around(values: np.ndarray, frame: int) -> Tuple[np.ndarray, np.ndarray]:
    """Average the 40 ms before an attack and the 60 ms that follow its click."""
    return values[frame - 13 : frame - 5].mean(axis=0), values[frame + 5 : frame + 17].mean(axis=0)


def _fingerprints(spectra: np.ndarray, frames: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Describe what each attack adds to the sound before it, as a shape and a strength."""
    pairs = (_around(spectra, frame) for frame in frames)
    added = np.array([np.maximum(0, after - before) for before, after in pairs])
    hertz = np.arange(spectra.shape[1]) * RATE / _FFT
    centres = _LOWEST * 2 ** (np.arange(int(np.log2(6000 / _LOWEST) * _BINS)) / _BINS)
    shape = np.array([np.interp(centres, hertz, row) for row in np.sqrt(added)])
    shape = ndimage.gaussian_filter1d(shape, 1.0, axis=1)
    return shape / (np.linalg.norm(shape, axis=1, keepdims=True) + 1e-9), np.linalg.norm(added, axis=1)


def _fundamental(spectra: np.ndarray, pitch: int) -> np.ndarray:
    at = int(round(440 * 2 ** ((pitch - 69) / 12) * _FFT / RATE))
    return np.asarray(spectra[:, max(0, at - 1) : at + 2].max(axis=1))


def _elect(close: Sequence[int], labels: Sequence[_Label]) -> Dict[int, List[int]]:
    """List the pitches that most of the matching attacks play, without doubled harmonics."""
    votes: Dict[int, List[int]] = {}
    for j in close:
        for pitch in labels[j]:
            votes.setdefault(pitch, []).append(j)
    agreed = {pitch: who for pitch, who in votes.items() if len(who) >= max(_VOTES, 0.6 * len(close))}
    return {p: who for p, who in agreed.items() if not any(p - step in agreed for step in _HARMONICS)}


def recover_attacks(tracks: Sequence[pretty_midi.Instrument], pool: np.ndarray) -> List[Attack]:
    """Find attacks in the pitched stems, at 16 kHz, that match several others but have no note.

    Return only additions. They never count as evidence for each other.
    """
    tracks = [track for track in tracks if not track.is_drum and track.notes]
    if not tracks or len(pool) < RATE or np.max(np.abs(pool)) < 1e-4:
        return []
    spectra = np.abs(_spectrogram(pool))
    frames = _onsets(spectra)
    if len(frames) <= _NEIGHBOURS:
        return []
    times = frames * _HOP / RATE
    notes = sorted(((note, track.name) for track in tracks for note in track.notes), key=lambda item: item[0].start)
    starts = np.array([note.start for note, _ in notes])
    labels: List[_Label] = []
    for time in times:
        lo, hi = np.searchsorted(starts, [time - _NEAR, time + _NEAR])
        labels.append({note.pitch: (note, name) for note, name in notes[lo:hi]})
    examples = np.flatnonzero([bool(label) for label in labels])
    if len(examples) < _NEIGHBOURS:
        return []
    shapes, strengths = _fingerprints(spectra, frames)
    tones: Dict[int, np.ndarray] = {}
    found: List[Attack] = []
    for i in (i for i, label in enumerate(labels) if not label):
        scores = shapes[examples] @ shapes[i]
        order = np.argsort(-scores)[:_NEIGHBOURS]
        order = order[scores[order] >= _ALIKE]
        close = [int(j) for j in examples[order]]
        if len(close) < _VOTES or strengths[i] < 0.2 * np.median(strengths[close]):
            continue
        for pitch, who in sorted(_elect(close, labels).items()):
            tone = tones.setdefault(pitch, _fundamental(spectra, pitch))
            before, after = _around(tone, frames[i])
            usual = float(np.median([_around(tone, frames[j])[1] for j in who]))
            # The same note can ring on from the attack before it.
            if after < 1.1 * before or after < 0.2 * usual:
                continue
            models = [labels[j][pitch][0] for j in who]
            names = [labels[j][pitch][1] for j in who]
            start = float(times[i] + np.median([n.start - times[j] for n, j in zip(models, who)]))
            played = [n for n, _ in notes] + [attack.note for attack in found]
            if any(n.pitch == pitch and abs(n.start - start) < _AGAIN for n in played):
                continue
            gain = float(np.clip(strengths[i] / np.median(strengths[who]), 0.1, 2))
            velocity = int(np.clip(np.median([n.velocity for n in models]) * np.sqrt(gain), 20, 120))
            length = float(np.median([n.end - n.start for n in models]))
            note = pretty_midi.Note(velocity, pitch, start, start + max(0.04, length))
            similarity = round(float(np.mean(scores[order])), 3)
            found.append(Attack(max(sorted(set(names)), key=names.count), note, similarity, len(who)))
    return found


def add_attacks(track: pretty_midi.Instrument, found: Sequence[Attack]) -> pretty_midi.Instrument:
    """Return a copy with the new notes. A held note of the same pitch stops where its next attack begins."""
    result = deepcopy(track)
    for attack in found:
        if attack.track != track.name:
            continue
        new = deepcopy(attack.note)
        for note in result.notes:
            if note.pitch != new.pitch:
                continue
            if note.start < new.start < note.end:
                new.end = max(new.end, note.end)
                note.end = new.start
            elif new.start < note.start < new.end:
                new.end = note.start
        result.notes.append(new)
    result.notes.sort(key=lambda note: (note.start, note.pitch))
    return result
