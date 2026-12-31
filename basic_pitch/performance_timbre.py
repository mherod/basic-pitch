"""Conservative performance cues for broadband sweeps and repeated instrumental accents."""

from copy import deepcopy
from typing import NamedTuple, Optional, Tuple

import numpy as np
import pretty_midi
from scipy import ndimage, signal

_RATE = 22050
_HOP = 220
_DT = _HOP / _RATE


class _Spectrum(NamedTuple):
    level: np.ndarray
    centroid: np.ndarray
    flatness: np.ndarray
    peak: np.ndarray


def _spectrum(audio: np.ndarray, rate: int) -> Optional[_Spectrum]:
    """Measure a fixed audible band in batches to bound memory on long stems."""
    if rate < 8000 or audio.ndim != 1 or len(audio) < rate or not np.isfinite(audio).all():
        return None
    if rate != _RATE:
        audio = signal.resample_poly(audio, _RATE, rate)
    width, hop = 768, _HOP
    window = np.hanning(width)
    freq = np.fft.rfftfreq(width, 1 / _RATE)[3:]
    batches = []
    for i in range(0, len(audio) - width + 1, hop * 1024):
        block = audio[i : i + hop * 1023 + width]
        frames = np.lib.stride_tricks.sliding_window_view(block, width)[::hop]
        mag = np.abs(np.fft.rfft(frames * window, axis=1))[:, 3:] / window.sum()
        power = np.sum(mag**2, axis=1)
        batches.append(
            np.stack(
                [
                    10 * np.log10(power + 1e-14),
                    (mag @ freq) / (mag.sum(axis=1) + 1e-12),
                    np.exp(np.log(mag + 1e-14).mean(axis=1)) / (mag.mean(axis=1) + 1e-12),
                    mag.max(axis=1) ** 2 / (power + 1e-14),
                ]
            )
        )
    return _Spectrum(*np.concatenate(batches, axis=1))


def _regions(mask: np.ndarray) -> np.ndarray:
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def _windows(spec: _Spectrum) -> np.ndarray:
    """Find sustained noisy energy, bridging brief interruptions by other instruments."""
    active = spec.level > max(-46.0, np.percentile(spec.level, 95) - 32.0)
    diffuse = active & (spec.peak < 0.27) & (spec.flatness > 0.018)
    density = ndimage.uniform_filter1d(diffuse.astype(float), 39)
    return _regions(density >= 0.50)


def _gesture(track: pretty_midi.Instrument, times: np.ndarray, level: np.ndarray, key: int, curve: np.ndarray) -> None:
    """Translate a measured contour into one note with expression and a 12-semitone wheel."""
    end = float(times[-1])
    track.notes.append(pretty_midi.Note(111, key, float(times[0]), end))
    for t, db, pitch in zip(times[:-1], level, curve):
        volume = int(np.clip(119 + 3.1 * (db + 20), 8, 125))
        track.control_changes.append(pretty_midi.ControlChange(11, volume, float(t)))
        track.pitch_bends.append(pretty_midi.PitchBend(int(np.clip(pitch * 8192 / 12, -8192, 8191)), float(t)))
    track.pitch_bends.append(pretty_midi.PitchBend(0, end))
    track.control_changes.append(pretty_midi.ControlChange(11, 127, end))


def perform_noise(audio: np.ndarray, sample_rate: int) -> Optional[pretty_midi.Instrument]:
    """Follow a changing noise filter. Stationary hiss, pitched tones and isolated hits stay silent."""
    spec = _spectrum(audio, sample_rate)
    if spec is None:
        return None
    track = pretty_midi.Instrument(program=122, name="Filtered noise")
    # Require a broadband section. As the filter closes, the same sweep
    # can continue well into a narrower band with more pronounced peaks.
    broad = (spec.peak < 0.16) & (spec.flatness > 0.13)
    trace = ndimage.median_filter(np.log2(np.maximum(100, spec.centroid)), 31)
    for start, stop in _windows(spec):
        if stop - start < 120 or broad[start:stop].sum() < 60:
            continue
        smooth = ndimage.gaussian_filter1d(trace[start:stop], 16)
        delta = np.median(smooth[-25:]) - np.median(smooth[:25])
        if abs(delta) < 0.55 or abs(np.corrcoef(smooth, np.arange(len(smooth)))[0, 1]) < 0.78:
            continue
        if delta < 0:
            # Avoid playing a preceding transient before a high-to-low sweep.
            edge = np.percentile(smooth, 90) - 0.25
            start += int(np.argmax(trace[start:stop] >= edge))
        path = trace[start:stop]
        times = np.arange(start, stop + 1) * _DT
        centre = np.median(path)
        key = int(np.clip(round(60 + 8 * (centre - np.log2(3500))), 43, 72))
        wheel = ndimage.gaussian_filter1d((path - centre) * 8, 3)
        _gesture(track, times, spec.level[start:stop], key, wheel)
    return track if track.notes else None


def _buzz(spec: _Spectrum, audio: np.ndarray, rate: int) -> Optional[pretty_midi.Instrument]:
    """Find a train of pulses that accelerates into an audible buzz."""
    result = pretty_midi.Instrument(program=81, name="Accelerating buzz")
    length = round(0.22 * rate)
    window = np.hanning(length)
    for first, last in _windows(spec):
        if last - first < 130 or np.median(spec.flatness[first:last]) < 0.3:
            continue
        # Track the repetition frequency in the amplitude envelope, including
        # rates below the audio pitch detector's range.
        times = np.arange(first * _DT, last * _DT - 0.22, 0.05)
        rates = []
        for time in times:
            i = round(time * rate)
            env = np.abs(audio[i : i + length])
            mag = np.abs(np.fft.rfft((env - env.mean()) * window, rate))[10:161]
            peak = int(np.argmax(mag))
            rates.append(peak + 10 if mag[peak] > 5 * np.median(mag) else np.nan)
        reliable = np.isfinite(rates)
        if np.mean(reliable) < 0.60:
            continue
        clean = np.interp(times, times[reliable], np.asarray(rates)[reliable])
        values = ndimage.median_filter(clean, 5)
        low, high = np.median(values[:5]), np.median(values[-5:])
        if high < max(2 * low, 40) or np.corrcoef(values, times)[0, 1] < 0.82:
            continue
        frame_times = np.arange(first, last + 1) * _DT
        pitches = 69 + 12 * np.log2(np.maximum(27.5, np.interp(frame_times[:-1], times + 0.11, values)) / 440)
        key = round(float((pitches.min() + pitches.max()) / 2))
        _gesture(result, frame_times, spec.level[first:last], key, pitches - key)
    return result if result.notes else None


def _reed(note: pretty_midi.Note, audio: np.ndarray, rate: int) -> bool:
    """Require a rich, high-partial spectrum for a proposed short reed accent."""
    if not 0.06 <= note.end - note.start <= 0.32 or not 48 <= note.pitch <= 76:
        return False
    wave = audio[round(note.start * rate) : round(note.end * rate)]
    if len(wave) < rate * 0.055 or np.mean(wave**2) < 1e-5:
        return False
    mag = np.abs(np.fft.rfft(np.hanning(len(wave)) * wave))
    hz = 440 * 2 ** ((note.pitch - 69) / 12)
    bins = np.rint(hz * np.arange(1, 11) * len(wave) / rate).astype(int)
    peaks = ndimage.maximum_filter1d(mag, 3)[np.minimum(bins, len(mag) - 1)]
    return bool(np.sum(peaks > mag.max() * 0.12) >= 4 and max(peaks[3:]) > 0.75 * mag.max())


def perform_other(
    instrument: pretty_midi.Instrument, audio: np.ndarray, sample_rate: int
) -> Tuple[pretty_midi.Instrument, Optional[pretty_midi.Instrument]]:
    """Separate accelerating effects and collapse spurious harmonics on repeated reed accents."""
    if instrument.is_drum:
        return instrument, None
    spec = _spectrum(audio, sample_rate)
    if spec is None:
        return instrument, None
    buzz = _buzz(spec, audio, sample_rate)
    notes = sorted(instrument.notes, key=lambda n: n.start)
    if buzz:
        notes = [
            note
            for note in notes
            if not any(b.start <= note.start and note.end <= b.end and note.end - note.start < 0.25 for b in buzz.notes)
        ]
    # Real chord tones may coincide too. Look for repeated short overtones
    # confined to the lower note, with several different harmonics present.
    accents = []
    for i, base in enumerate(notes):
        upper = []
        for j in range(max(0, i - 6), len(notes)):
            note = notes[j]
            if note.start > base.start + 0.04:
                break
            offset = note.pitch - base.pitch
            if abs(note.start - base.start) <= 0.04 and offset in (12, 19, 24) and note.end <= base.end + 0.025:
                upper.append(note)
        if upper and _reed(base, audio, sample_rate):
            accents.append((base, upper))
    removed = {id(n) for _, group in accents for n in group}
    offsets = {n.pitch - base.pitch for base, group in accents for n in group}
    reed = len(accents) >= 6 and len(offsets) >= 2 and len(removed) >= 0.15 * len(notes)
    if not reed and len(notes) == len(instrument.notes):
        return instrument, buzz
    keep = {id(n) for n in notes if not reed or id(n) not in removed}
    result = deepcopy(instrument)
    result.notes = [copy for n, copy in zip(instrument.notes, result.notes) if id(n) in keep]
    if reed:
        result.program = 64
    return result, buzz
