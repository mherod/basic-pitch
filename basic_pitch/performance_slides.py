"""Play a sustained bass slide as one bent note.

A note decoder hears a slide as a staircase of short notes, each with an attack of its own.
The recording has one attack and a pitch that keeps moving, so follow that pitch instead.
"""

from copy import deepcopy
from typing import List, Tuple

import numpy as np
import pretty_midi
from scipy import ndimage

from basic_pitch.performance_stems import resample, track_melody
from basic_pitch.performance_voice import played_pitch

WHEEL = 12

_RATE = 16000
_STEP = 0.01


def _runs(mask: np.ndarray) -> np.ndarray:
    return np.asarray(np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0])).reshape(-1, 2))


def find_slides(pitch: np.ndarray, clear: np.ndarray) -> List[Tuple[int, int]]:
    """Find frames where a clear pitch moves steadily by two semitones or more.

    Separate notes jump within a few frames. Vibrato turns back before it gets that far.
    A rise that turns straight into a fall is one gesture.
    """
    if len(pitch) < 20:
        return []
    joined = np.r_[True, np.abs(np.diff(pitch)) < 0.7]
    sounding = ndimage.binary_closing(np.pad(clear, 3), iterations=2)[3:-3] & joined
    slides: List[Tuple[int, int]] = []
    for a, b in _runs(sounding):
        if b - a < 15:
            continue
        curve = ndimage.gaussian_filter1d(pitch[a:b], 2, mode="nearest")
        speed = np.gradient(curve) / _STEP
        for direction in (speed > 3, speed < -3):
            for c, d in _runs(ndimage.binary_closing(np.pad(direction, 3), iterations=2)[3:-3]):
                if d - c >= 12 and abs(curve[d - 1] - curve[c]) >= 2:
                    slides.append((int(a + c), int(a + d)))
    merged: List[Tuple[int, int]] = []
    for start, end in sorted(slides):
        if merged and start - merged[-1][1] <= 15 and sounding[merged[-1][1] : start].all():
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def _attacks(wave: np.ndarray, count: int) -> Tuple[np.ndarray, np.ndarray]:
    """Measure the level in dB, and mark frames where it jumps, as it does for a new pluck."""
    power = ndimage.uniform_filter1d(wave.astype(float) ** 2, 640)[::160][:count]
    level = 10 * np.log10(power + 1e-10)
    rise = np.zeros(count)
    rise[4:] = level[4:] - level[:-4]
    return level, np.asarray(rise > 6)


def perform_slides(instrument: pretty_midi.Instrument, audio: np.ndarray, sample_rate: int) -> pretty_midi.Instrument:
    """Replace the steps of each slide with one note and a measured bend, on a ±12 wheel.

    A slide needs a clear pitch, no new attack and notes that do not already follow it. Return the
    original track if there is none. Otherwise every bend in the result expects the ±12 range.
    """
    if instrument.is_drum or not instrument.notes or audio.ndim != 1 or np.max(np.abs(audio), initial=0) < 1e-4:
        return instrument
    if any(c.number in (6, 38, 100, 101) for c in instrument.control_changes):
        return instrument
    wave = resample(audio, sample_rate, _RATE)
    pitch, clear = track_melody(wave, "bass")
    ours = played_pitch(instrument, len(pitch))
    level, attacks = _attacks(wave, len(pitch))
    notes = sorted(deepcopy(instrument.notes), key=lambda n: n.start)
    bends = [pretty_midi.PitchBend(round(b.pitch * 2 / WHEEL), b.time) for b in instrument.pitch_bends]
    changed = False
    for first, last in find_slides(pitch, clear):
        near = np.abs(ours[first:last] - pitch[first:last]) <= 0.5
        if attacks[first + 8 : last - 4].any() or np.mean(near) > 0.6:
            continue
        # Begin with the note that the slide leaves, and end with the one it reaches.
        start, end = first * _STEP, last * _STEP
        for note in reversed(notes):
            joint = attacks[max(0, round(start / _STEP) - 4) : round(start / _STEP) + 6].any()
            held = note.start <= start < note.end or (0 <= start - note.end < 0.03 and not joint)
            if note.start < start and held and abs(note.pitch - pitch[first]) <= 1:
                start = note.start
        for note in notes:
            if note.start < end <= note.end and abs(note.pitch - pitch[last - 1]) <= 1:
                end = note.end
        # The tail of a fall can fade below a clear pitch while it still moves.
        tail, limit = round(end / _STEP), min(len(pitch), last + 20)
        floor = float(np.median(level[first:last])) - 18
        while tail < limit and abs(pitch[tail] - pitch[tail - 1]) < 0.7 and level[tail] > floor and not attacks[tail]:
            tail += 1
        end = max(end, tail * _STEP)
        inside = [n for n in notes if min(n.end, end) - max(n.start, start) >= 0.5 * (n.end - n.start)]
        if not inside:
            continue
        replaced = {id(n) for n in inside}
        kept = [n for n in notes if id(n) not in replaced]
        end = min([end, *(n.start for n in kept if n.start > start)])
        a, b = round(start / _STEP), min(round(end / _STEP), len(pitch))
        # An attack or a release can seem to jump an octave. Hold the pitch on the slide's side of it.
        curve = pitch[a:b].copy()
        jumps = a + 1 + np.flatnonzero(np.abs(np.diff(curve)) >= 0.7)
        before, after = jumps[jumps <= first], jumps[jumps >= last]
        if len(before):
            curve[: before[-1] - a] = curve[before[-1] - a]
        if len(after):
            curve[after[0] - a :] = curve[after[0] - a - 1]
        curve = ndimage.gaussian_filter1d(curve, 1, mode="nearest")
        low, high = float(curve.min()), float(curve.max())
        if high - low > 2 * WHEEL - 1:
            continue
        key = int(round(np.clip(np.median(curve), high - WHEEL, low + WHEEL)))
        for note in kept:
            if note.start < start < note.end:
                note.end = start
        notes = sorted(
            [*kept, pretty_midi.Note(max(n.velocity for n in inside), key, start, end)], key=lambda n: n.start
        )
        bends = [bend for bend in bends if not start <= bend.time <= end]
        amounts = np.clip(np.round((curve - key) * 8192 / WHEEL), -8192, 8191).astype(int)
        previous = None
        for i, amount in enumerate(amounts):
            if previous is None or abs(amount - previous) >= 20:
                bends.append(pretty_midi.PitchBend(int(amount), start + i * _STEP))
                previous = amount
        bends.append(pretty_midi.PitchBend(0, end))
        changed = True
    if not changed:
        return instrument
    result = deepcopy(instrument)
    result.notes = notes
    result.pitch_bends = sorted(bends, key=lambda bend: bend.time)
    return result
