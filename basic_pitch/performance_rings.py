"""Play the parts of a drum sound that no General MIDI kit holds: a long ring and a reversed hit.

A tuned kick can ring on one pitch for a third of a second, and a reversed snare swells up to a
beat instead of starting on it. A kit answers both with a short knock, and the recording goes on
without it. Each gets a quiet pitched track beside the kit, shaped by the level in the stem.

Both are measured, never assumed. A ring needs a steady pitch that the kit does not already play
and that the bass stem does not own. A reversed hit needs a level that climbs evenly and copies
of its waveform elsewhere, so that a crescendo or a single noise is left alone.
"""

from typing import List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import pretty_midi
from scipy import ndimage, signal

from basic_pitch.kit_check import band_levels

RATE = 32000
_LOW_RATE = 4000
_STEP = 0.02
_WINDOW = 376  # 94 ms at 4 kHz.
_FFT = 8192
_AFTER = (0.12, 0.16, 0.20, 0.245)
_STEADY = 0.8  # Semitones between three of the four windows.
_LOUDER = 6.0  # Over the kit's own ring, in dB.
_FEWEST = 8
_FADE = 15.0
_LONGEST = 1.0
_LEAD = 0.04
_CLIMB = 12.0
_SHORTEST = 0.18
_REACH = 2.5  # Seconds to look back from the end of a reversed hit.
_ROUND = 79  # The ocarina of a General MIDI set is close to a sine wave.
_NOISE = 119


class Ring(NamedTuple):
    """One swell or fade: its pitches with fine tuning, and its level every 20 ms in dB."""

    start: float
    pitches: Tuple[float, ...]
    levels: np.ndarray


def _midi(hertz: float) -> float:
    return float(69 + 12 * np.log2(hertz / 440))


def _db(value: np.ndarray) -> np.ndarray:
    return np.asarray(20 * np.log10(np.maximum(value, 1e-7)))


def _narrow(wave: np.ndarray, rate: int, pitch: float, width: float = 2.5) -> np.ndarray:
    """Return the level every 20 ms of a band around one pitch."""
    band = [440 * 2 ** ((pitch + side - 69) / 12) for side in (-width, width)]
    tone = signal.sosfiltfilt(signal.butter(2, band, btype="bandpass", fs=rate, output="sos"), wave)
    size = round(_STEP * rate)
    rows = tone[: len(tone) // size * size].reshape(-1, size)
    return _db(np.sqrt(np.mean(rows**2, axis=1)))


def _track(name: str, program: int, rings: Sequence[Ring]) -> pretty_midi.Instrument:
    """Play each ring as held notes that follow its level with expression."""
    track = pretty_midi.Instrument(program, name=name)
    top = max(float(ring.levels.max()) for ring in rings)
    for ring in sorted(rings, key=lambda r: r.start):
        end = ring.start + len(ring.levels) * _STEP
        track.notes = [n for n in track.notes if n.start < ring.start - 0.02]
        for note in track.notes:
            note.end = min(note.end, ring.start - 0.005)
        keys = sorted({round(pitch) for pitch in ring.pitches})
        track.notes += [pretty_midi.Note(110, key, ring.start, end) for key in keys]
        cents = float(np.mean([pitch - round(pitch) for pitch in ring.pitches]))
        track.pitch_bends.append(pretty_midi.PitchBend(int(np.clip(cents * 4096, -8191, 8191)), ring.start))
        track.control_changes = [c for c in track.control_changes if c.time < ring.start - 1e-6]
        for i, level in enumerate(ring.levels):
            # A synth's level follows the square of expression.
            value = int(np.clip(round(127 * 10 ** ((level - top) / 40)), 1, 127))
            track.control_changes.append(pretty_midi.ControlChange(11, value, ring.start + i * _STEP))
    return track


def _spectrum(wave: np.ndarray, time: float) -> np.ndarray:
    at = round(time * _LOW_RATE) - _WINDOW // 2
    clip = wave[max(0, at) : at + _WINDOW]
    if len(clip) < _WINDOW:
        return np.full(_FFT // 2 + 1, 1e-7)
    window = np.hanning(_WINDOW)
    return np.asarray(np.abs(np.fft.rfft(clip * window, _FFT)) * 2 / window.sum())


def _ring(waves: Sequence[np.ndarray], time: float) -> Optional[Tuple[float, float]]:
    """Measure the pitch and level that a drum stem holds after a kick, unless the kit or the bass plays it."""
    hertz = np.fft.rfftfreq(_FFT, 1 / _LOW_RATE)
    low, high = np.searchsorted(hertz, [33, 130])
    rows = []
    for after in _AFTER:
        stem, kit, bass = (_spectrum(wave, time + after) for wave in waves)
        peak = low + int(np.argmax(stem[low:high]))
        near = slice(peak - 12, peak + 13)
        rows.append((_midi(hertz[peak]), *_db(np.array([stem[peak], kit[near].max(), bass[near].max()]))))
    pitch, stem_db, kit_db, bass_db = np.array(rows).T
    order = np.sort(pitch)
    if min(np.ptp(order[:3]), np.ptp(order[1:])) > _STEADY:
        return None
    level = float(np.median(stem_db))
    if level < float(np.median(kit_db)) + _LOUDER or level < float(np.median(bass_db)):
        return None
    return float(np.median(pitch)), level


def ring_kicks(
    part: pretty_midi.Instrument, stem: np.ndarray, played: np.ndarray, bass: Optional[np.ndarray] = None
) -> Optional[pretty_midi.Instrument]:
    """Return a track that rings on after the kicks, where the drum stem does and the kit does not.

    All audio is mono at 32 kHz. Played is the kit's own render. A pitch counts only if several
    kicks share it.
    """
    kicks = sorted((note for note in part.notes if note.pitch in (35, 36)), key=lambda n: n.start)
    if not part.is_drum or len(kicks) < _FEWEST or not np.any(stem) or not np.any(played):
        return None
    scale = float(np.sqrt(np.mean(np.square(stem)) / np.mean(np.square(played))))
    size = len(stem)
    sources = [stem, played * scale, bass if bass is not None else np.zeros(1)]
    waves = [
        signal.resample_poly(np.pad(wave[:size], (0, max(0, size - len(wave)))), _LOW_RATE, RATE) for wave in sources
    ]
    struck = [float(_db(_spectrum(waves[0], note.start + 0.045))[1:268].max()) for note in kicks]
    loud = float(np.median(struck)) - 2 * _FADE
    found: List[Tuple[int, float, float]] = []
    for i, note in enumerate(kicks):
        gap = kicks[i + 1].start - note.start if i + 1 < len(kicks) else np.inf
        ring = _ring(waves, note.start) if gap > _AFTER[-1] + 0.05 else None
        if ring is not None and ring[1] > loud:
            found.append((i, *ring))
    rings: List[Ring] = []
    for key in {round(pitch) for _, pitch, _ in found}:
        group = [(i, pitch) for i, pitch, _ in found if round(pitch) == key]
        if len(group) < _FEWEST:
            continue
        # One drum has one pitch. Its median is steadier than any single kick.
        pitch = float(np.median([value for _, value in group]))
        levels = _narrow(waves[0], _LOW_RATE, pitch)
        for i, _ in group:
            # A round tone takes a moment to speak. Begin early enough to rise with the knock.
            start = max(0.0, kicks[i].start - _LEAD)
            last = min(_LONGEST, (kicks[i + 1].start - start - 0.03) if i + 1 < len(kicks) else _LONGEST)
            span = levels[round(start / _STEP) : round((start + last) / _STEP)]
            if len(span) < 5:
                continue
            below = np.flatnonzero(span[4:] < span[2:].max() - _FADE)
            span = span[: 4 + int(below[0])] if below.size else span
            rings.append(Ring(start, (pitch,), span))
    return _track("Kick tails", _ROUND, rings) if rings else None


def find_climbs(stem: np.ndarray) -> List[Tuple[float, float]]:
    """List passages of a drum stem at 32 kHz in which the level above 1 kHz climbs evenly to a peak."""
    high = signal.sosfiltfilt(signal.butter(4, 1000, btype="highpass", fs=RATE, output="sos"), stem)
    level = 0.5 * _db(ndimage.uniform_filter1d(high**2, 320)[::160])
    smooth = ndimage.gaussian_filter1d(level, 2)
    audible = float(np.percentile(level, 95)) - 20
    found: List[Tuple[float, float]] = []
    for peak in signal.find_peaks(smooth, prominence=8)[0]:
        first, low = int(peak), float(smooth[peak])
        while first > 0 and peak - first < 160 and smooth[first - 1] < low + 2 and low > smooth[peak] - 24:
            first -= 1
            low = min(low, float(smooth[first]))
        span, climb = smooth[first : peak + 1], float(smooth[peak]) - low
        if smooth[peak] < audible or len(span) < _SHORTEST / 0.005 or climb < _CLIMB:
            continue
        # A hit reaches its peak in one step. A reversed one takes all of its length.
        if np.corrcoef(np.arange(len(span)), span)[0, 1] > 0.9 and np.max(span[4:] - span[:-4]) < 0.45 * climb:
            found.append((first * 0.005, float(peak) * 0.005))
    return found


def _copies(stem: np.ndarray, climbs: Sequence[Tuple[float, float]]) -> List[List[float]]:
    """Group the ends of climbs that share a waveform, with quieter copies that no climb showed."""
    from basic_pitch.performance_siren import _matches

    high = signal.sosfiltfilt(signal.butter(4, 1000, btype="highpass", fs=RATE, output="sos"), stem).astype(np.float32)
    groups: List[List[float]] = []
    for start, end in climbs:
        if any(abs(end - other) < 0.05 for group in groups for other in group):
            continue
        a, b = round(start * RATE), round(end * RATE)
        ends = [float(hit / RATE + end - start) for hit in _matches(high, high[a:b])]
        if len(ends) >= 2:
            groups.append(sorted(ends))
    return groups


def _partials(low: np.ndarray, ends: Sequence[float]) -> Tuple[float, ...]:
    """Find up to two steady pitches that every copy of a reversed hit holds."""
    size = round(0.6 * _LOW_RATE)
    window = np.hanning(size)
    rows = []
    for end in ends:
        clip = low[max(0, round((end - 0.65) * _LOW_RATE)) :][:size]
        if len(clip) == size:
            rows.append(np.abs(np.fft.rfft(clip * window, 4 * _FFT)))
    if not rows:
        return ()
    # Other drums cover some copies. What stays in the quietest quarter belongs to them all.
    shape = np.quantile([row / (np.linalg.norm(row) + 1e-9) for row in rows], 0.25, axis=0)
    hertz = np.fft.rfftfreq(4 * _FFT, 1 / _LOW_RATE)
    inside = (hertz > 100) & (hertz < 1200)
    peaks = signal.find_peaks(np.where(inside, shape, 0), distance=60)[0]
    peaks = peaks[np.argsort(-shape[peaks])][:2]
    peaks = [p for p in peaks if shape[p] > 0.6 * shape[peaks[0]] and shape[p] > 12 * np.median(shape[inside])]
    pitches = [_midi(float(hertz[p])) for p in peaks]
    # Both notes share one pitch wheel.
    offsets = [pitch - round(pitch) for pitch in pitches]
    return tuple(pitches if len(pitches) < 2 or np.ptp(offsets) < 0.55 else pitches[:1])


def reverse_hits(stem: np.ndarray) -> List[pretty_midi.Instrument]:
    """Return tracks that swell into the beat with each reversed hit in a mono drum stem at 32 kHz.

    A hit with a pitch gets a round tone, and one without gets reversed noise.
    """
    if len(stem) < 4 * RATE or np.max(np.abs(stem)) < 1e-4:
        return []
    groups = _copies(stem, find_climbs(stem))
    if not groups:
        return []
    low = signal.resample_poly(stem, _LOW_RATE, RATE)
    bright = signal.sosfiltfilt(signal.butter(4, 1000, btype="highpass", fs=RATE, output="sos"), stem)
    size = round(_STEP * RATE)
    noise = _db(np.sqrt(np.mean(bright[: len(bright) // size * size].reshape(-1, size) ** 2, axis=1)))
    rings: List[Ring] = []
    hisses: List[Ring] = []
    for ends in groups:
        pitches = _partials(low, ends)
        level = np.max([_narrow(low, _LOW_RATE, p, 1.0) for p in pitches], axis=0) if pitches else noise
        reach = round(_REACH / _STEP)
        last = [round(end / _STEP) for end in ends]
        rows = np.array([np.pad(level, (reach, 0), constant_values=-140)[at : at + reach] for at in last])
        tops = np.median(rows[:, -8:], axis=1)
        # The copies share one swell. The quietest quarter at each moment is free of other drums.
        swell = np.quantile(rows - tops[:, None], 0.25, axis=0)
        swell = np.maximum.accumulate(ndimage.gaussian_filter1d(swell, 2))
        start = int(np.argmax(swell > swell[-1] - 28))
        swell = swell[start:]
        if len(swell) < _SHORTEST / _STEP:
            continue
        for at, top in zip(last, tops):
            begin = (at - len(swell)) * _STEP
            if begin >= 0:
                (rings if pitches else hisses).append(Ring(begin, pitches or (60.0,), swell + top))
    tracks = [("Reversed hits", _ROUND, rings), ("Reversed noise", _NOISE, hisses)]
    return [_track(name, program, found) for name, program, found in tracks if found]


def swell_noise(stem: np.ndarray, played: np.ndarray) -> Optional[pretty_midi.Instrument]:
    """Return a track for slow swells of a brush or cymbal that repeat at least three times.

    Both are mono at 32 kHz on the same scale, and played holds the drum part. A swell counts only if it
    rises above 2 kHz with little below it, and the part has nothing there.
    """
    from basic_pitch.performance_siren import _matches

    heard, ours = (band_levels(wave, RATE / 2) for wave in (stem, played[: len(stem)]))
    size = min(len(heard), len(ours))
    air, old = (np.linalg.norm(levels[:size, 4:], axis=1) for levels in (heard, ours))
    low = np.linalg.norm(heard[:size, :2], axis=1)
    top = float(np.quantile(air, 0.995)) if size else 0.0
    if top < 1e-4:
        return None
    high = signal.sosfiltfilt(signal.butter(4, 2350, btype="highpass", fs=RATE, output="sos"), stem).astype(np.float32)
    hot = ndimage.binary_closing((air > 0.042 * top) & (air > 2.8 * old) & (air > 4.5 * low), np.ones(13))
    step = round(100 * _STEP)
    rings: List[Ring] = []
    for first, last in np.flatnonzero(np.diff(np.r_[False, hot, False])).reshape(-1, 2):
        third = (last - first) // 3
        rises = third and np.median(air[last - third : last]) > 1.25 * np.median(air[first : first + third])
        if not 55 <= last - first <= 350 or not rises or any(abs(first / 100 - r.start) < 1 for r in rings):
            continue
        # Strokes and hats cover the soft start. The loud end tells one swell from another.
        reach = last - first - third
        ends = [
            int(at) * 100 // RATE for at in _matches(high, high[(first + third) * RATE // 100 : last * RATE // 100])
        ]
        before, count = third + 24, (last - first + 57) // step * step
        starts = [
            at - before for at in ends if before <= at <= size - count + before and np.mean(hot[at : at + reach]) > 0.6
        ]
        if len(starts) < 3:
            continue
        rows = np.array([_db(air[at : at + count].reshape(-1, step).mean(axis=1)) for at in starts])
        tops = np.sort(rows, axis=1)[:, -8:].mean(axis=1)
        shape = ndimage.gaussian_filter1d(np.median(rows - tops[:, None], axis=0), 1.5)
        rings += [Ring(at / 100, (60.0,), shape + top) for at, top in zip(starts, tops)]
    return _track("Noise swells", _NOISE, rings) if rings else None


def match_level(track: pretty_midi.Instrument, target: np.ndarray, played: np.ndarray, whole: bool = False) -> None:
    """Set the volume of a new track so that its notes are as loud as in the target.

    Both are at 32 kHz on the same scale, and played holds this track alone. A steady note shares
    the stem with other sounds, so compare only the band around it. A bent one needs the whole.
    Noise has no pitch, and lies above the kicks.
    """
    gaps = []
    if track.program == _NOISE:
        bright = signal.butter(4, 1000, btype="highpass", fs=RATE, output="sos")
        target, played, whole = signal.sosfilt(bright, target), signal.sosfilt(bright, played), True
    size = min(len(target), len(played))
    for pitch in [0] if whole else sorted({note.pitch for note in track.notes}):
        if whole:
            step = round(_STEP * RATE)
            levels = [
                _db(np.sqrt(np.mean(np.square(wave[: size // step * step].reshape(-1, step)), axis=1)))
                for wave in (target, played)
            ]
        else:
            low = [signal.resample_poly(wave[:size], _LOW_RATE, RATE) for wave in (target, played)]
            levels = [_narrow(wave, _LOW_RATE, pitch) for wave in low]
        for note in (note for note in track.notes if whole or note.pitch == pitch):
            span = slice(round(note.start / _STEP) + 3, max(round(note.end / _STEP), round(note.start / _STEP) + 5))
            pair = [level[span] for level in levels]
            if len(pair[0]) and len(pair[0]) == len(pair[1]):
                gaps.append(float(pair[0].max() - pair[1].max()))
    if gaps:
        volume = int(np.clip(round(100 * 10 ** (float(np.median(gaps)) / 40)), 1, 127))
        track.control_changes = [c for c in track.control_changes if c.number != 7]
        track.control_changes.insert(0, pretty_midi.ControlChange(7, volume, 0.0))
