"""Follow sustained sung pitches through fragmented monophonic transcriptions."""

from typing import Iterator, Tuple

import numpy as np
import pretty_midi
from scipy import ndimage, signal

from basic_pitch.performance_pitch import _LEAD_RATE, _mono

_HOP = 110
_STEP = _HOP / _LEAD_RATE


def _evidence(wave: np.ndarray, keys: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Score harmonics together so a loud overtone need not become the melody."""
    width, fft = 768, 4096
    padded = np.pad(wave, (width // 2, width // 2 - 1))
    frames = np.lib.stride_tricks.sliding_window_view(padded, width)[::_HOP]
    window = np.hanning(width).astype(np.float32)
    detune = np.linspace(-0.4, 0.4, 5)
    tones = 440 * 2 ** ((keys[:, None] + detune - 69) / 12)
    bins = np.rint(tones[:, :, None] * np.arange(1, 7) * fft / _LEAD_RATE).astype(int)
    strength = np.empty((len(frames), len(keys)))
    offsets = np.empty_like(strength)
    power = np.empty(len(frames))
    for start in range(0, len(frames), 512):
        block = slice(start, start + 512)
        spectra = np.abs(np.fft.rfft(frames[block] * window, n=fft))
        power[block] = np.linalg.norm(spectra, axis=1)
        partials = spectra[:, bins]
        # A subharmonic shares the even partials but lacks the odd ones.
        match = (partials * [1.0, 0.87, 0.83, 0.71, 0.68, 0.57]).sum(axis=-1)
        strength[block] = match.max(axis=-1)
        offsets[block] = detune[match.argmax(axis=-1)]
    return strength, offsets, power


def _path(score: np.ndarray) -> np.ndarray:
    """Follow a continuous line, requiring longer evidence for register jumps."""
    distance = np.abs(np.subtract.outer(np.arange(score.shape[1]), np.arange(score.shape[1])))
    cost = np.where(distance == 0, 0, 1.55 + 0.29 * np.minimum(distance, 12))
    best = score[0]
    parents = np.zeros(score.shape, dtype=int)
    for i in range(1, len(score)):
        choices = best[:, None] - cost
        parents[i] = choices.argmax(axis=0)
        best = score[i] + choices.max(axis=0)
    path = np.empty(len(score), dtype=int)
    path[-1] = best.argmax()
    for i in range(len(score) - 1, 0, -1):
        path[i - 1] = parents[i, path[i]]
    return path


def _syllables(path: np.ndarray, level: np.ndarray, minimum: int) -> Iterator[Tuple[int, int]]:
    """Keep distinct articulations on the same pitch when the singer takes a breath."""
    boundaries = np.r_[0, np.flatnonzero(np.diff(path)) + 1, len(path)]
    for left, right in zip(boundaries, boundaries[1:]):
        if path[left] < 0 or right - left < minimum:
            continue
        dips, _ = signal.find_peaks(-level[left:right], prominence=6, distance=minimum + 3, wlen=29)
        start = left
        for cut in left + dips:
            if cut - start >= minimum + 2 and right - cut >= minimum + 2:
                yield start, cut
                start = cut
        yield start, right


def refine_singing(
    instrument: pretty_midi.Instrument, audio: np.ndarray, sample_rate: int, bpm: float, tune_strength: float = 0.45
) -> pretty_midi.Instrument:
    """Replace rapid vocal fragments only when the stem corroborates the first pass."""
    notes = sorted(instrument.notes, key=lambda n: n.start)
    if instrument.program != 53 or instrument.control_changes or len(notes) < 40:
        return instrument
    if not 40 <= bpm <= 240 or np.median([n.end - n.start for n in notes]) > 0.16:
        return instrument
    wave = _mono(instrument, audio, sample_rate, _LEAD_RATE)
    if wave is None:
        return instrument

    # Keep the sixth harmonic (including detuning) below Nyquist.
    low, high = np.percentile([n.pitch for n in notes], [5, 95])
    keys = np.arange(max(40, int(low) - 7), min(82, int(high) + 8))
    if len(keys) < 3:
        return instrument
    strength, offsets, power = _evidence(wave, keys)
    peak = strength.max(axis=1)
    level = 20 * np.log10(peak + 1e-9)
    ceiling = max(float(np.percentile(level, 98)), float(level.max()) - 10)
    # Follow quiet verses without treating the delayed tail of a loud syllable as a new one.
    local = ndimage.maximum_filter1d(level, 161)
    floor = np.maximum(ceiling - 25, local - 14)
    clarity = peak / (power + 1e-9)
    guide = np.zeros(len(peak), dtype=int)
    for note in notes:
        guide[max(0, round(note.start / _STEP)) : round(note.end / _STEP)] = note.pitch
    # Allow less periodic consonants and breathy vowels near a detected note.
    nearby = ndimage.maximum_filter1d(guide, 11) > 0
    active = (level >= floor) & (clarity > np.where(nearby, 0.19, 0.26))
    if np.count_nonzero(active & (guide > 0)) < 0.45 * np.count_nonzero(guide):
        return instrument
    # Near a slide, prefer pitches the singer holds elsewhere. A distinct
    # harmonic series still wins for a passing tone outside this vocabulary.
    counts = np.bincount(guide[guide > 0] % 12, minlength=12)
    common = np.minimum(1.0, counts / max(1, counts.sum() * 0.05))
    score = strength / (peak[:, None] + 1e-9)
    score += 0.16 * (guide[:, None] == keys)
    score += 0.23 * tune_strength * common[keys % 12]
    score -= 0.05 * np.maximum(0, np.maximum(low - keys, keys - high))
    path = _path(score * active[:, None])
    rows = np.arange(len(path))
    supported = active & (strength[rows, path] >= 0.60 * peak)
    present = ndimage.binary_closing(np.pad(supported, 3), iterations=3)[3:-3]
    agree = (guide > 0) & supported
    if not agree.any() or np.mean(keys[path[agree]] == guide[agree]) < 0.6:
        return instrument

    result = pretty_midi.Instrument(program=instrument.program, name=instrument.name)
    minimum = int(np.clip(round(60 / bpm / 7 / _STEP), 6, 10))
    # Follow fast syllable accents in the body of the voice. Fricatives
    # contribute little energy here, even when loud in the full-band signal.
    body = signal.sosfilt(signal.butter(3, 1600, fs=_LEAD_RATE, output="sos"), wave)
    energy = ndimage.uniform_filter1d(body**2, 220)[::_HOP]
    body_db = 10 * np.log10(np.maximum(energy, 1e-12))
    body_peak = max(float(np.percentile(body_db, 98)), float(body_db.max()) - 10)
    envelope = ndimage.gaussian_filter1d(0.4 * level + 0.6 * (body_db + ceiling - body_peak), 0.8)
    played = np.zeros_like(supported)
    for a, b in _syllables(np.where(present, path, -1), envelope, minimum):
        column = path[a]
        if np.count_nonzero(supported[a:b]) < max(minimum - 1, (b - a) // 2):
            continue
        if not nearby[a:b].any() and np.median(clarity[a:b]) < 0.32:
            continue
        # Allow for the soft onset of Voice Oohs without overlapping adjacent pitches.
        start = max(0.0, (a - 2) * _STEP)
        end = min(len(audio) / sample_rate, (b - 2.4) * _STEP)
        played[a:b] = True
        pitch = int(keys[column])
        top = float(np.percentile(envelope[a:b], 85))
        velocity = int(np.clip(125 + 2.7 * (top - ceiling), 54, 125))
        result.notes.append(pretty_midi.Note(velocity, pitch, start, end))
        contour = offsets[a:b, column]
        motion = ndimage.gaussian_filter1d(contour, 2)
        motion = (1.0 - tune_strength) * (motion - tune_strength * np.median(motion))
        for i in range(0, b - a - 1, 3):
            time = max(0.0, (a + i - 2) * _STEP)
            bend = round(4096 * motion[i])
            result.pitch_bends.append(pretty_midi.PitchBend(bend, time))
            value = int(np.clip(124 + 3.8 * (envelope[a + i] - top), 52, 127))
            result.control_changes.append(pretty_midi.ControlChange(11, value, time))
        result.pitch_bends.append(pretty_midi.PitchBend(0, end))
    return result if np.mean(played[guide > 0]) >= 0.65 else instrument
