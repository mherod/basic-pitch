"""Play a bass stem with a stock synth patch that follows its pitch, its level and its two sides.

A separated bass is one line at a time, so its pitch can be followed through slides and soft notes. The
patch brings the tone, and expression gives it the level that was measured. Some basses play something
different on each side. Those get a track for the left and one for the right.
"""

from dataclasses import dataclass
from typing import List, NamedTuple, Optional, Tuple

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import pretty_midi
from scipy import fft, ndimage, signal

from basic_pitch.gm_drums import play_song
from basic_pitch.resonances import RATE, band_rms, find_runs, fold, side_share, to_hz, to_notes

LOWEST, HIGHEST = 18, 55
_HARMONICS = 6
_VELOCITY = 108
_LEAD = 0.005
_BEND = 1.85  # Semitones. Every player starts with a range of two.
_BANDS = (25, 129, 237, 377, 750, 1400)


class Phrase(NamedTuple):
    key: int
    first: int  # Steps of 10 ms.
    last: int


@dataclass
class BassLine:
    pitch: np.ndarray  # Tuned note number in each step.
    level: np.ndarray
    phrases: List[Phrase]


def _low_spectrum(wave: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return magnitudes up to 800 Hz every 10 ms, as (time, bin), and the frequency of each bin."""
    down, bins = 16, 4096
    slow = np.asarray(signal.resample_poly(wave, 1, down), dtype=np.float32)
    half = round(0.06 * RATE / down)
    at = np.round(np.arange(int(np.ceil(len(wave) * 100 / RATE))) * RATE / 100 / down).astype(int)
    views = sliding_window_view(np.pad(slow, half), 2 * half)[at]
    hz = fft.rfftfreq(bins, down / RATE)
    top = int(np.searchsorted(hz, 800))
    window = signal.windows.hann(2 * half).astype(np.float32)
    result = np.zeros((len(at), top), dtype=np.float32)
    for first in range(0, len(at), 512):
        result[first : first + 512] = np.abs(fft.rfft(views[first : first + 512] * window, n=bins))[:, :top]
    return result, hz[:top]


def follow_pitch(wave: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the key, the tuned pitch and the strength in each step. Prefer a line that stays where it is."""
    levels, hz = _low_spectrum(wave)
    strength = np.linalg.norm(levels, axis=1)
    if strength.max() < 1e-4:
        raise ValueError("Nothing sounds in the bass")
    keys = np.arange(LOWEST, HIGHEST + 1)
    score = levels[:, np.searchsorted(hz, to_hz(keys))]
    fundamental = score.copy()
    for harmonic, share in ((2, 0.24), (3, 0.22), (4, 0.13)):
        at = np.minimum(np.searchsorted(hz, to_hz(keys) * harmonic), len(hz) - 1)
        # An overtone supports a key only if that key sounds as well. Otherwise an octave below would win.
        score = score + share * np.minimum(levels[:, at], 2 * fundamental)
    quiet = max(float(np.quantile(strength, 0.99)) * 0.035, 1e-7)
    score /= np.maximum(score.max(axis=1, keepdims=True), 0.17 * quiet)
    apart = np.abs(keys[:, None] - keys)
    cost = np.where(apart > 0, np.minimum(0.48 + 0.125 * apart, 1.25), 0.0)
    best, back = score[0], np.zeros(score.shape, dtype=np.int16)
    for step in range(1, len(score)):
        # After a rest the line can go on anywhere.
        reached = best[:, None] - cost if strength[step - 1] >= quiet else np.zeros_like(cost)
        back[step] = reached.argmax(axis=0)
        best = score[step] + reached.max(axis=0)
        best = best - best.max()
    path = np.zeros(len(score), dtype=int)
    path[-1] = int(best.argmax())
    for step in range(len(score) - 1, 0, -1):
        path[step - 1] = back[step, path[step]]
    key = keys[path]
    pitches, weights = [], []
    for harmonic in range(1, 5):
        center = to_hz(key) * harmonic
        reach = round(max(6.0, float(np.median(center)) * 0.05) / hz[1])
        at = np.clip(np.searchsorted(hz, center)[:, None] + np.arange(-reach, reach + 1), 0, len(hz) - 1)
        around = np.take_along_axis(levels, at, axis=1)
        peak = around.argmax(axis=1)[:, None]
        pitch = to_notes(hz[np.take_along_axis(at, peak, axis=1)[:, 0]] / harmonic)
        pitches.append(pitch - key)
        weights.append(np.take_along_axis(around, peak, axis=1)[:, 0] ** 2 * np.exp(-(((pitch - key) / 0.95) ** 2)))
    detune = np.sum(np.multiply(pitches, weights), axis=0) / (np.sum(weights, axis=0) + 1e-9)
    return key, key + ndimage.gaussian_filter1d(detune, 0.86), strength


def _find_phrases(key: np.ndarray, strength: np.ndarray, bands: np.ndarray) -> List[Phrase]:
    """Start a note after a rest, at a new key that stays, or where the level falls and rises again."""
    floor = max(float(np.quantile(strength, 0.995)) * 0.031, 1e-6)
    sounding = ndimage.binary_closing(strength > floor, np.ones(4), border_value=1)
    level = ndimage.gaussian_filter1d(np.linalg.norm(bands, axis=1), 0.62)
    least = max(float(np.quantile(level, 0.995)) * 0.043, 1e-6)
    phrases = []
    for first, last in find_runs(sounding):
        if last - first < 5 or strength[first:last].max() < 1.6 * floor:
            continue
        starts = [first]
        for change in np.flatnonzero(np.diff(key[first:last])) + first + 1:
            if change - starts[-1] >= 6 and last - change >= 5:
                starts.append(int(change))
        for dip in signal.find_peaks(-level[first:last], distance=8, prominence=least)[0] + first:
            if min(abs(dip - start) for start in [*starts, last]) < 8:
                continue
            if level[dip] < 0.42 * min(level[dip - 8 : dip].max(), level[dip : dip + 8].max()):
                starts.append(int(dip))
        starts.sort()
        for start, stop in zip(starts, [*starts[1:], last]):
            votes = np.bincount(key[start:stop], weights=strength[start:stop] ** 2)
            phrases.append(Phrase(int(votes.argmax()), start, stop))
    return phrases


def _partial_levels(wave: np.ndarray, pitch: np.ndarray) -> np.ndarray:
    """Return the level of each harmonic of a moving pitch, as (time, harmonic)."""
    down = 9
    slow, rate = np.asarray(signal.resample_poly(wave, 1, down)), RATE // down
    hop = rate // 100
    hz = np.interp(np.arange(len(slow)) / hop, np.arange(len(pitch)), to_hz(pitch))
    turn = np.exp(-2j * np.pi * np.cumsum(hz) / rate).astype(np.complex64)
    # Slow enough to shut out the next harmonic, and quick enough for a short gate.
    smooth = signal.butter(4, 26, fs=rate, output="sos")
    result = np.zeros((len(pitch), _HARMONICS), dtype=np.float32)
    for harmonic in range(_HARMONICS):
        slow = slow * turn
        level = np.sqrt(2) * np.abs(signal.sosfiltfilt(smooth, slow))[::hop][: len(pitch)]
        result[: len(level), harmonic] = level
    return result


def read_bass(wave: np.ndarray) -> BassLine:
    """Follow a mono bass. Raise an error if it holds no notes."""
    key, pitch, strength = follow_pitch(wave)
    bands = band_rms(wave, _BANDS, 4)
    phrases = _find_phrases(key, strength, bands)
    if not phrases:
        raise ValueError("No notes in the bass")
    level = np.linalg.norm(_partial_levels(wave, pitch), axis=1)
    # Following the pitch blurs short gates. The bands show them.
    heard = np.linalg.norm(bands[:, :4], axis=1)
    return BassLine(pitch, level * np.clip(heard / (level + 1e-7), 0.01, 1.6), phrases)


def write_bass(line: BassLine, program: int, levels: np.ndarray, name: str = "Bass") -> pretty_midi.Instrument:
    """Write a line with levels from 0 to 1 as expression, and its slides as bends."""
    part = pretty_midi.Instrument(program, name=name)
    part.control_changes = [pretty_midi.ControlChange(7, 113, 0.0), pretty_midi.ControlChange(11, 0, 0.0)]
    active = np.zeros(len(levels), dtype=bool)
    for phrase in line.phrases:
        if levels[phrase.first : phrase.last].max() < max(0.025 * float(levels.max()), 1e-5):
            continue
        start = max(0.0, phrase.first / 100 - _LEAD)
        end = max(start + 0.02, phrase.last / 100 - _LEAD - 0.004)
        part.notes.append(pretty_midi.Note(_VELOCITY, phrase.key, start, end))
        active[phrase.first : phrase.last] = True
        sent: Optional[int] = None
        for step in range(phrase.first, phrase.last, 2):
            bend = round(4096 * float(np.clip(line.pitch[step] - phrase.key, -_BEND, _BEND)))
            if sent is None or abs(bend - sent) >= 100:
                part.pitch_bends.append(pretty_midi.PitchBend(bend, max(0.0, step / 100 - _LEAD)))
                sent = bend
    codes = np.where(active, np.round(127 * np.sqrt(np.clip(levels, 0, 1))), 0).astype(int)
    codes[codes < 6] = 0
    last = 0
    for step, code in enumerate(codes.tolist()):
        if abs(code - last) >= 2 or (code == 0 and last):
            part.control_changes.append(pretty_midi.ControlChange(11, code, max(0.0, step / 100 - _LEAD)))
            last = code
    return part


def _fit_side(wave: np.ndarray, program: int, name: str) -> pretty_midi.Instrument:
    """Write one line. Play it once, and correct its expression by what was heard."""
    line = read_bass(wave)
    loudest = float(np.quantile(line.level, 0.995))
    floor = max(0.006 * loudest, 1e-7)
    levels = line.level / loudest
    played = fold(play_song([write_bass(line, program, levels, name)], len(wave)))
    heard = np.linalg.norm(_partial_levels(played, line.pitch), axis=1)
    change = ndimage.gaussian_filter1d((line.level + floor) / (heard + floor), 0.95)
    return write_bass(line, program, np.clip(levels * np.clip(change, 0.25, 3) ** 0.91, 0, 1), name)


def is_wide(stem: np.ndarray) -> bool:
    """Tell whether both sides sound, and differ so much that one line in the middle cannot stand for them."""
    if stem.ndim == 1:
        return False
    sides = np.linalg.norm(stem, axis=0)
    return bool(side_share(stem) > 0.35 and sides.min() > 0.04 * np.linalg.norm(stem))


def fit_bass(stem: np.ndarray, program: int, room: int = 2) -> List[pretty_midi.Instrument]:
    """Write a bass stem for a stock patch. A wide one needs room for two tracks, each on its own channel."""
    if room < 2 or not is_wide(stem):
        return [_fit_side(fold(stem), program, "Bass")]
    tracks = []
    for side, name in enumerate(("Bass left", "Bass right")):
        track = _fit_side(stem[:, side], program, name)
        track.control_changes.append(pretty_midi.ControlChange(10, 127 * side, 0.0))
        tracks.append(track)
    return tracks
