"""Build an optional local drum kit from single hits in the separated recording.

MIDI notes still play every strike. Each sound holds at most a few short samples, chosen
from hits that ring with little else around them. The stem itself never plays underneath.
The samples come from the recording, so keep the kit out of anything you share.
"""

from copy import deepcopy
from math import gcd
from typing import Dict, List, Tuple

import numpy as np
import pretty_midi
from scipy import signal

from basic_pitch import soundfont as sf2
from basic_pitch.performance_hits import RATE, Hits, measure_hits

_SAMPLE_RATE = 32000
_LAYERS = 3
_FIRM = 110  # The velocity of a firm strike. It leaves room for a few that are harder.
_LONGEST = {35: 0.30, 36: 0.30, 38: 0.28, 39: 0.28, 40: 0.28, 42: 0.12, 44: 0.12, 46: 0.40, 49: 1.4, 51: 0.7, 57: 1.4}
_HATS = (42, 44, 46)
_DEEP = (35, 36)
# Remove what belongs to a sound struck at the same time.
_ROLE_RANGES = {35: (25, 1900), 36: (25, 1900), 38: (140, 7500), 40: (140, 7500), 39: (260, 9000)}
_BRIGHT_RANGE = (3200, 15500)


def _onset(audio: np.ndarray, rate: int, time: float) -> int:
    """Find the first sample of the attack near a note."""
    left = max(0, round((time - 0.02) * rate))
    clip = audio[left : round((time + 0.045) * rate)]
    step = rate // 1000
    count = len(clip) // step
    if count < 10:
        return max(0, round(time * rate))
    level = np.sqrt(np.mean(clip[: count * step].reshape(-1, step) ** 2, axis=1))
    floor = float(level[:5].min())
    above = np.flatnonzero(level > floor + 0.25 * (level.max() - floor))
    return max(0, left + int(above[0]) * step - round(0.002 * rate))


def _typical(ref: Hits, options: List[int]) -> int:
    """Choose the hit whose tone is closest to all the others."""
    shapes = ref.levels[options][:, :, :24]
    shapes = np.maximum(shapes, shapes.max(axis=(1, 2), keepdims=True) - 35)
    shapes = shapes - shapes.mean(axis=(1, 2), keepdims=True)
    distance = np.abs(shapes[:, None] - shapes[None]).mean(axis=(2, 3))
    return options[int(distance.sum(axis=1).argmin())]


def lift_part(part: pretty_midi.Instrument, audio: np.ndarray) -> pretty_midi.Instrument:
    """Raise the velocities of a sound that is loud in the recording but softly struck in the part.

    General MIDI samples of a kick can be far louder than its hats. A part that makes up for that would
    give the recorded kick a large gain, and the whole kit would have to be quiet. The audio is at RATE.
    """
    result = deepcopy(part)
    span = RATE // 20
    peaks = {
        key: float(np.median([np.abs(audio[a : a + span]).max(initial=0.0) for a in starts]))
        for key in {note.pitch for note in part.notes}
        for starts in [[round(note.start * RATE) for note in part.notes if note.pitch == key]]
    }
    loudest = max([*peaks.values(), 1e-6])
    for key, peak in peaks.items():
        notes = [note for note in result.notes if note.pitch == key]
        scale = _FIRM * np.sqrt(peak / loudest) / np.percentile([note.velocity for note in notes], 90)
        for note in notes:
            note.velocity = int(np.clip(round(note.velocity * max(1.0, scale)), 1, 127))
    return result


def build_kit(part: pretty_midi.Instrument, audio: np.ndarray, sample_rate: int) -> sf2.Preset:
    """Sample one to three hits for each sound the part uses, softer strikes first."""
    if not part.is_drum or not part.notes or not np.any(audio):
        raise ValueError("A source kit needs drum hits and their recording")
    common = gcd(sample_rate, _SAMPLE_RATE)
    wave = signal.resample_poly(audio, _SAMPLE_RATE // common, sample_rate // common)
    assert _SAMPLE_RATE == RATE
    ref = measure_hits(wave, part)
    gaps = np.diff(ref.times, append=len(wave) / _SAMPLE_RATE + 1.0)
    before = np.diff(ref.times, prepend=-1.0)
    loudest: Dict[Tuple[int, int], int] = {}
    for note in part.notes:
        index = int(np.searchsorted(ref.times, note.start + 1e-6, side="right")) - 1
        loudest[index, note.pitch] = max(note.velocity, loudest.get((index, note.pitch), 0))

    chosen: List[Tuple[int, int, int, float, np.ndarray]] = []
    for key in sorted({pitch for _, pitch in loudest}):
        strikes = sorted((velocity, index) for (index, pitch), velocity in loudest.items() if pitch == key)
        # Split by velocity, since equal velocities cannot select different samples.
        layers = min(_LAYERS, max(1, len(strikes) // 8))
        cuts = np.unique(np.quantile([v for v, _ in strikes], np.arange(1, layers) / layers).astype(int))
        split = [[s for s in strikes if np.searchsorted(cuts, s[0]) == i] for i in range(len(cuts) + 1)]
        groups = [group for group in split if group]
        length = _LONGEST.get(key, 0.25)
        low = 1
        for i, group in enumerate(groups):

            def crowding(item: Tuple[int, int]) -> float:
                """Prefer a hit alone in time, after the previous one has faded."""
                index = int(item[1])
                others = len(ref.keys[index]) - 1
                return others + 3 * max(0.0, 1 - gaps[index] / length) + max(0.0, 1 - before[index] / 0.15)

            clean = sorted(group, key=crowding)[: max(3, min(12, len(group) // 3))]
            index = _typical(ref, [int(item[1]) for item in clean])
            start = _onset(wave, _SAMPLE_RATE, float(ref.times[index]))
            stop = min(
                start + round(length * _SAMPLE_RATE), round((ref.times[index] + gaps[index] - 0.012) * _SAMPLE_RATE)
            )
            clip = wave[start : max(stop, start + round(0.05 * _SAMPLE_RATE))].astype(float)
            others = set(ref.keys[index]) - {key}
            if others:
                band = _ROLE_RANGES.get(key, _BRIGHT_RANGE if key in _HATS or key >= 49 else (60, 9000))
                clip = signal.sosfilt(signal.butter(3, band, btype="bandpass", fs=_SAMPLE_RATE, output="sos"), clip)
            elif key not in _DEEP:
                clip = signal.sosfilt(signal.butter(2, 90, btype="highpass", fs=_SAMPLE_RATE, output="sos"), clip)
            rise, fade = min(32, len(clip) // 8), len(clip) // 3
            clip[:rise] *= np.linspace(0, 1, rise)
            clip[-fade:] *= np.cos(np.linspace(0, np.pi / 2, fade)) ** 2
            velocity = float(np.median([item[0] for item in group]))
            high = 127 if i + 1 == len(groups) else int((group[-1][0] + groups[i + 1][0][0]) // 2)
            chosen.append((key, low, high, velocity, clip))
            low = high + 1

    # Players scale level by velocity squared. Compensate, so each layer keeps its recorded loudness. But
    # a soft note can sit on a loud hit, and its gain would then leave the rest of the kit quiet.
    ceiling = max(float(np.abs(clip).max()) for *_, clip in chosen) * (127 / _FIRM) ** 2
    zones = []
    for key, low, high, velocity, clip in chosen:
        scale = 0.95 * min((127 / velocity) ** 2 / ceiling, 1 / max(float(np.abs(clip).max()), 1e-9))
        # The sample ends by itself. A long release lets a short MIDI note play all of it.
        generators = {sf2.RELEASE: sf2.timecents(6.0)}
        if key in _HATS:
            generators[sf2.EXCLUSIVE_CLASS] = 1
        zones.append(sf2.Zone(clip * scale, _SAMPLE_RATE, key, (key, key), (low, high), generators=generators))
    return sf2.Preset("Recorded hits", 128, part.program, zones)
