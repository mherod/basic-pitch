"""Keep attacks of recurring chords together, without re-picking their decaying partials."""

from copy import deepcopy
from math import gcd
from typing import List, Optional, Tuple

import numpy as np
import pretty_midi
from scipy import ndimage, signal

from basic_pitch.performance_texture import _continuous

_RATE = 11025
_HOP = 110
_STEP = _HOP / _RATE
_WINDOW = np.hanning(2048)


def _attacks(wave: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Locate sharp rises and compare the spectra of their first 185 ms."""
    power = ndimage.uniform_filter1d(wave**2, round(_RATE * 0.045))[::_HOP]
    level = ndimage.gaussian_filter1d(10 * np.log10(np.maximum(power, 1e-10)), 1.5)
    rise = level - ndimage.minimum_filter1d(level, 15, origin=7)
    peaks = signal.find_peaks(np.where(rise >= 10, level, -120), height=np.percentile(level, 98) - 9, distance=35)[0]
    peaks = peaks[peaks * _HOP + len(_WINDOW) <= len(wave)]
    before = np.maximum(0, peaks[:, None] - np.arange(16))
    starts = peaks - np.argmax(level[before] < level[peaks, None] - 6, axis=1)
    if len(starts) < 3:
        return starts, level, np.zeros(len(starts), dtype=bool)

    windows = wave[starts[:, None] * _HOP + np.arange(len(_WINDOW))]
    spectrum = np.abs(np.fft.rfft(windows * _WINDOW, axis=1))
    signature = ndimage.maximum_filter1d(spectrum, 3, axis=1)
    signature /= np.maximum(np.linalg.norm(signature, axis=1, keepdims=True), 1e-9)
    repeated = np.zeros(len(starts), dtype=bool)
    for i in range(0, len(starts), 128):
        matches = signature[i : i + 128] @ signature.T
        repeated[i : i + 128] = (matches >= 0.89).sum(axis=1) >= 2
    return starts, level, repeated


def _amplitude(wave: np.ndarray, pitch: int, time: float) -> float:
    """Measure a short, narrow band around this note's fundamental."""
    center = round(time * _RATE)
    clip = wave[max(0, center - 512) : center + 512]
    if len(clip) < 256:
        return 0.0
    spectrum = np.abs(np.fft.rfft(clip * np.hanning(len(clip)), 2048))
    index = round(pretty_midi.note_number_to_hz(pitch) * 2048 / _RATE)
    radius = max(1, round(index * 0.025))
    return float(np.max(spectrum[max(0, index - radius) : index + radius + 1], initial=0))


def _partial(pitch: int, roots: List[int]) -> bool:
    """Upper partials of a bright strum can be louder than the actual strings."""
    for root in roots:
        ratio = 2 ** ((pitch - root) / 12)
        if 6 <= round(ratio) <= 12 and abs(ratio / round(ratio) - 1) < 0.04:
            return True
    return False


def _group(
    wave: np.ndarray, level: np.ndarray, notes: List[pretty_midi.Note], start: float, release: float
) -> List[pretty_midi.Note]:
    """Merge fragments of the attack, leaving new energy in a tail alone."""
    initial = [n for n in notes if n.start <= start + 0.14]
    roots: List[int] = []
    for key in sorted({n.pitch for n in initial}):
        if not _partial(key, roots):
            roots.append(key)
    if not roots or len(notes) < len(roots) + 2:
        return notes
    attack = {key: _amplitude(wave, key, start + 0.09) for key in {n.pitch for n in notes}}
    center = round((start + 0.09) * _RATE)
    peak = np.abs(np.fft.rfft(wave[center - 512 : center + 512] * np.hanning(1024))).max()
    if max(attack[key] for key in roots) < 0.01 * peak:
        return notes
    kept: List[pretty_midi.Note] = []
    for note in notes:
        if note.start > start + 0.14:
            after = _amplitude(wave, note.pitch, note.start + 0.045)
            before = _amplitude(wave, note.pitch, note.start - 0.055)
            first_level = attack[note.pitch]
            frame = round(note.start / _STEP)
            rising = level[frame : frame + 6].max() - level[frame - 7] > (3 if note.pitch in roots else 6)
            new_pick = after > 1.8 * before and (rising or after > 2.5 * first_level)
            related = note.pitch in roots or _partial(note.pitch, roots)
            fading = first_level > 0.05 * max(attack.values()) and after < 1.25 * first_level
            if (new_pick and not _continuous(wave, _RATE, note)) or not (related or fading):
                kept.append(note)
    for key in roots:
        first = min((n for n in initial if n.pitch == key), key=lambda n: abs(n.start - start))
        end = max(first.end, release)
        end = min([end] + [n.start for n in kept if n.pitch == key])
        kept.append(pretty_midi.Note(first.velocity, key, first.start, end))
    return kept


def _ringing(
    wave: np.ndarray, level: np.ndarray, notes: List[pretty_midi.Note], edits: List[Tuple[float, float]]
) -> List[pretty_midi.Note]:
    """A long resonant tail can hide later strums in the broadband envelope."""
    active = ndimage.binary_closing(level >= np.percentile(level, 98) - 23, np.ones(12))
    regions = np.flatnonzero(np.diff(np.r_[False, active, False])).reshape(-1, 2)
    for a, b in regions:
        if b - a < 300:
            continue
        centers = np.arange(a + 10, b - 10, 10)
        clips = wave[centers[:, None] * _HOP + np.arange(-1024, 1024)]
        bins = np.abs(np.fft.rfft(clips * _WINDOW, axis=1)).argmax(axis=1)
        keys = np.rint(69 + 12 * np.log2(np.maximum(1, bins * _RATE / len(_WINDOW)) / 440)).astype(int)
        pitches, counts = np.unique(keys, return_counts=True)
        if counts.max() < 0.8 * len(keys):
            continue
        key = int(pitches[counts.argmax()])
        # Only re-articulate the drone at repeated bright attacks in the audio.
        segment = wave[a * _HOP : b * _HOP]
        bright = signal.sosfilt(signal.butter(2, 1600, fs=_RATE, btype="highpass", output="sos"), segment)
        power = ndimage.gaussian_filter1d(ndimage.uniform_filter1d(bright**2, 4 * _HOP)[::_HOP], 4)
        high = 10 * np.log10(np.maximum(power, 1e-10))
        strikes = signal.find_peaks(np.r_[-110, high], height=high.max() - 9, distance=110, prominence=7)[0] - 1
        if len(strikes) < 2:
            continue
        starts = a + np.maximum(0, strikes - 10)
        if starts[0] - a < 12:
            starts[0] = a
        for first, last in zip(starts, np.r_[starts[1:], b]):
            start, end = first * _STEP, last * _STEP
            if end - start < 0.5:
                continue
            local = [n for n in notes if start <= n.start < end]
            held = [n for n in local if n.pitch == key]
            if len(held) < 5:
                continue
            related = [n for n in local if abs(n.pitch - key) in (0, 12) or _partial(n.pitch, [key - 12])]
            if len(related) < 0.85 * len(local):
                continue
            related_ids = {id(n) for n in related}
            notes = [n for n in notes if id(n) not in related_ids]
            notes.append(pretty_midi.Note(held[0].velocity, key, start, end - _STEP))
            edits.append((start, end))
    return notes


def perform_chords(instrument: pretty_midi.Instrument, audio: np.ndarray, sample_rate: int) -> pretty_midi.Instrument:
    """Consolidate repeated attacks only where the stem and MIDI agree on the onset."""
    if instrument.is_drum or len(instrument.notes) < 6 or sample_rate < 4000 or audio.ndim != 1:
        return instrument
    if len(audio) < sample_rate or not np.isfinite(audio).all() or np.max(np.abs(audio)) < 1e-4:
        return instrument

    common = gcd(sample_rate, _RATE)
    wave = signal.resample_poly(audio, _RATE // common, sample_rate // common)
    wave = signal.sosfilt(signal.butter(2, 60, fs=_RATE, btype="highpass", output="sos"), wave)
    starts, level, repeated = _attacks(wave)
    notes = sorted(instrument.notes, key=lambda n: n.start)
    times = np.array([n.start for n in notes])
    boundaries = np.r_[starts[1:], len(level)]
    result = []
    edits: List[Tuple[float, float]] = []
    previous = 0
    for i in np.flatnonzero(repeated):
        frame = starts[i]
        start = frame * _STEP
        stop = min(boundaries[i], frame + 210)
        a, b = np.searchsorted(times, (start - 0.08, stop * _STEP - 0.08))
        local = notes[a:b]
        decay = level[frame : stop - 8]
        sustain = np.flatnonzero(decay >= decay.max() - 14)
        release = min(stop - 5, frame + sustain[-1]) * _STEP
        if release - start < 0.18:
            continue
        group = _group(wave, level, local, start, release)
        if len(group) >= len(local):
            continue
        result.extend(notes[previous:a])
        result.extend(group)
        edits.append((start - 0.08, stop * _STEP - 0.08))
        previous = b

    result.extend(notes[previous:])
    # A similar spectrum elsewhere is insufficient if only one chord has a
    # fragmented tail. Require separate instances of the decoding error too.
    if len(edits) < 2:
        result = notes
        edits.clear()
    result = _ringing(wave, level, result, edits)
    if not edits:
        return instrument
    output = deepcopy(instrument)
    output.notes = deepcopy(sorted(result, key=lambda n: n.start))
    if output.pitch_bends:
        bends = [b for b in output.pitch_bends if not any(t <= b.time < u for t, u in edits)]
        bends.extend(pretty_midi.PitchBend(0, max(0.0, t)) for t, _ in edits)
        output.pitch_bends = sorted(bends, key=lambda b: b.time)
    return output


def separate_ringing(
    instrument: pretty_midi.Instrument, audio: np.ndarray, sample_rate: int
) -> Tuple[pretty_midi.Instrument, Optional[pretty_midi.Instrument]]:
    """Give a recurring, filtered guitar sustain its own channel for bends and brightness."""
    candidates = [n for n in instrument.notes if n.end - n.start >= 3 and n.pitch >= 55]
    if instrument.program != 25 or len(candidates) < 2 or instrument.control_changes:
        return instrument, None
    if any(a.end > b.start for a, b in zip(candidates, candidates[1:])):
        return instrument, None
    sustained = pretty_midi.Instrument(29, name="Ringing guitar")
    width, hop = round(0.06 * sample_rate), round(0.015 * sample_rate)
    window = np.hanning(width)
    freq = np.fft.rfftfreq(width, 1 / sample_rate)
    for note in candidates:
        clip = audio[round(note.start * sample_rate) : round(note.end * sample_rate)]
        if len(clip) < 3 * sample_rate or len(clip) > 30 * sample_rate:
            continue
        hz = pretty_midi.note_number_to_hz(note.pitch)
        frames = np.lib.stride_tricks.sliding_window_view(clip, width)[::hop]
        power = abs(np.fft.rfft(frames * window, axis=1)) ** 2
        if np.mean(abs(freq[power.argmax(axis=1)] / hz - 1) < 0.04) < 0.65:
            continue
        # Brightness follows the upper partials relative to the entire sound.
        upper = power[:, freq > hz * 2.5].sum(axis=1)
        ratio = 10 * np.log10((upper + 1e-10) / (power.sum(axis=1) + 1e-10))
        if np.ptp(np.percentile(ratio, [10, 90])) < 8:
            continue
        # Track only small changes around the measured pitch, even as the filter sweeps.
        omega = 2j * np.pi * hz / sample_rate
        tone = frames @ (window * np.exp(-omega * np.arange(width)))
        phase = np.unwrap(np.angle(tone * np.exp(-omega * hop * np.arange(len(tone)))))
        drift = np.gradient(phase) * sample_rate / (2 * np.pi * hop * hz)
        cents = 1200 * np.log2(1 + np.clip(drift, -0.022, 0.022))
        bend = ndimage.gaussian_filter1d(ndimage.median_filter(cents, 5), 2)
        sustained.notes.append(deepcopy(note))
        for i, db in enumerate(ndimage.gaussian_filter1d(ratio, 1.2)):
            time = note.start + i * hop / sample_rate
            for cc, amount in ((11, np.clip(125 + 2.3 * db, 57, 124)), (74, np.clip(85 + 3 * db, 30, 90))):
                sustained.control_changes.append(pretty_midi.ControlChange(cc, round(float(amount)), time))
            sustained.pitch_bends.append(pretty_midi.PitchBend(round(float(bend[i]) * 8192 / 200), time))
        sustained.pitch_bends.append(pretty_midi.PitchBend(0, note.end))
    if len(sustained.notes) < 2:
        return instrument, None
    keys = {(n.start, n.pitch) for n in sustained.notes}
    remaining = deepcopy(instrument)
    remaining.notes = [n for n in remaining.notes if (n.start, n.pitch) not in keys]
    return remaining, sustained
