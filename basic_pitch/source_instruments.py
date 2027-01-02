"""Make playable instruments from individual notes in a separated recording.

The arrangement supplies timing, pitches and dynamics. A sample supplies the attack and
tone of one note. A repeated figure reuses the same sounds, even after a MIDI edit.
"""

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, DefaultDict, Dict, List, Optional, Sequence, Tuple

import numpy as np
from pretty_midi import Instrument, Note
from scipy import signal

from basic_pitch import soundfont as sf2

_SECONDS = 0.65  # Keep no more than one short attack and its sustain.
_FRAMES = 100  # Resolution of the overlap and level measurements, in frames per second.


@dataclass(frozen=True)
class _Take:
    note: Note
    samples: np.ndarray
    clarity: float
    crowded: bool


def _candidates(
    part: Instrument,
    neighbours: Sequence[Instrument],
    wave: np.ndarray,
    rate: int,
    ignored: Sequence[Tuple[float, float]],
) -> Dict[int, List[Tuple[float, Note, bool]]]:
    """Prefer a clear attack with enough sound to hold. Check the other tracks in this stem too."""
    step = max(1, rate // _FRAMES)
    count = len(wave) // step
    levels = np.sqrt(np.mean(wave[: count * step].reshape(count, -1) ** 2, axis=1)) if count else np.zeros(0)
    active = np.zeros(count + 1)
    for track in neighbours:
        for n in track.notes:
            active[min(count, max(0, round(n.start * rate / step)))] += 1
            active[min(count, max(0, round(n.end * rate / step)))] -= 1
    active = np.cumsum(active)
    for start, end in ignored:
        active[max(0, round(start * rate / step)) : round(end * rate / step)] += 2
    found: DefaultDict[int, List[Tuple[float, Note, bool]]] = defaultdict(list)
    for note in part.notes:
        a = max(0, round(note.start * rate / step))
        b = min(count, round(min(note.end, note.start + _SECONDS) * rate / step))
        if b <= a or note.velocity < 1:
            continue
        level = float(np.max(levels[a:b]))
        if level <= 1e-6 or not np.isfinite(level):
            continue
        overlap = max(1.0, float(np.mean(active[a:b])))
        score = min(1.0, (b - a) / 23) ** 0.6 * level**0.35 / overlap
        found[note.pitch].append((score, note, overlap > 1.05))
    return found


def _wheel(part: Instrument) -> Tuple[np.ndarray, np.ndarray]:
    """The fork sets pitch sensitivity once at the start of a track with RPN 0."""
    span = next((c.value for c in part.control_changes if c.number == 6), 2)
    bends = sorted(part.pitch_bends, key=lambda bend: bend.time)
    return np.array([b.time for b in bends]), np.array([0, *(b.pitch for b in bends)]) * (span / 8192)


def _straighten(wave: np.ndarray, semitones: np.ndarray) -> np.ndarray:
    """Undo a pitch wheel before the player applies it again. Both sides use the same clock."""
    if not np.any(semitones):
        return wave
    step = np.exp2(semitones / 12)
    positions = np.cumsum(step) - step
    target = np.arange(0, positions[-1] + 0.5)
    return np.stack([np.interp(target, positions, side) for side in wave.T], axis=1).astype(np.float32)


def _tuning(clip: np.ndarray, rate: int, hz: float) -> Tuple[float, float]:
    """Measure the evidence for this key and the residual tuning of its strongest partials."""
    body = clip[: round(rate * 0.28)]
    size = 1 << (max(len(body) * 3, rate // 2) - 1).bit_length()
    spectrum = np.abs(np.fft.rfft(body * np.hanning(len(body))[:, None], n=size, axis=0)).sum(axis=1)
    # A louder partial can be an octave above the note. Search for a shift shared by the harmonics.
    offsets = np.linspace(-0.85, 0.85, 69)
    harmonics = np.arange(1, 9)
    bins = (hz * size / rate) * np.exp2(offsets[:, None] / 12) * harmonics
    # Quadratic interpolation keeps the bass in tune between FFT bins.
    k = np.clip(np.rint(bins).astype(int), 1, len(spectrum) - 2)
    a, b, c = spectrum[k - 1], spectrum[k], spectrum[k + 1]
    delta = bins - k
    peaks = np.where(bins < len(spectrum) - 1, b + 0.5 * delta * (c - a + delta * (a + c - 2 * b)), 0)
    support = np.linalg.norm(peaks / np.sqrt(harmonics), axis=1)
    best = int(np.argmax(support))
    clarity = float(support[best] / max(1e-8, np.linalg.norm(spectrum) * np.sqrt(len(body) / size)))
    shift = float(offsets[best]) if 0 < best < len(offsets) - 1 and clarity > 0.16 else 0.0
    return clarity, shift


def _pick(
    choices: Sequence[Tuple[float, Note, bool]],
    wave: np.ndarray,
    rate: int,
    wheel: Tuple[np.ndarray, np.ndarray],
    hz: float,
) -> Optional[_Take]:
    """Check several occurrences. A loud chord is often a worse sample than a quieter single note."""
    times, values = wheel
    best, score = None, -1.0
    for rank, note, crowded in sorted(choices, key=lambda pair: -pair[0])[:5]:
        a = max(0, round(note.start * rate))
        b = min(len(wave), round(note.end * rate), a + round(_SECONDS * rate))
        raw = wave[a:b]
        if len(raw) < max(64, rate // 80) or not np.isfinite(raw).all():
            continue
        peak = np.max(np.abs(raw), axis=1)
        if peak.max() < 1e-6 or np.max(np.ptp(raw, axis=0)) < 1e-6:
            continue
        # Lose only leading silence, not the pick or the hammer.
        first = max(0, int(np.argmax(peak > 0.018 * peak.max())) - rate // 1000)
        raw = raw[first:]
        if len(raw) < max(64, rate // 80):
            continue
        bends = values[np.searchsorted(times, np.arange(a + first, b) / rate, side="right")]
        clip = _straighten(raw, bends)
        if len(clip) < 64:
            continue
        clarity, shift = _tuning(clip, rate, hz)
        quality = rank * (0.08 + clarity)
        if quality > score:
            score = quality
            tuned = _straighten(clip, np.full(len(clip), shift)) if shift else clip
            best = _Take(note, tuned[: round(_SECONDS * rate)], clarity, crowded)
    return best


def _isolate(wave: np.ndarray, rate: int, hz: float) -> np.ndarray:
    """Keep a note's harmonics in a chord. Leave a little of the pick noise in its attack."""
    # About 42 cycles separate adjacent semitones by 2.5 bins, including in the bass.
    width = min(len(wave), round(rate * min(0.42, max(0.075, 42 / hz))))
    hop = max(1, width // 6)
    frequencies, times, spectrum = signal.stft(wave.T, rate, nperseg=width, noverlap=width - hop)
    harmonic = np.maximum(1, np.rint(frequencies / hz))
    distance = (frequencies - harmonic * hz) / np.maximum(0.85 * rate / width, harmonic * hz * 0.011)
    mask = np.exp(-0.5 * distance**2)
    attack = 0.12 * np.exp(-times / 0.018)
    spectrum *= np.maximum(mask[:, None], attack)
    _, filtered = signal.istft(spectrum, rate, nperseg=width, noverlap=width - hop)
    return np.asarray(filtered.T[: len(wave)], dtype=np.float32)


def _sustain(wave: np.ndarray, rate: int, hz: float) -> Tuple[int, int]:
    """Blend into a matching phase in the body of the note. Let a pluck that dies away finish."""
    size = len(wave)
    if size < 0.07 * rate:
        return 0, 0
    start, end = round(size * 0.43), round(size * 0.9)
    fade = min(round(rate * 0.035), size // 6)
    if np.std(wave[end - fade : end]) < 0.065 * np.std(wave):
        return 0, 0
    # Find the nearest similar cycle in both channels together. Avoid wrapping back into the attack.
    radius = min(round(rate / hz), size // 12)
    search = wave[start - fade - radius : start + radius]
    tail = wave[end - fade : end]
    matches = signal.correlate(search, tail, mode="valid", method="fft")[:, 0]
    start += int(np.argmax(matches)) - radius
    blend = np.sin(np.linspace(0, np.pi / 2, fade))[:, None] ** 2
    tail += blend * (wave[start - fade : start] - tail)
    return start, end


def _zones(
    take: _Take, rate: int, hz: float, keys: Tuple[int, int], velocities: Tuple[int, int], hold: float, focused: bool
) -> List[sf2.Zone]:
    """Use a common gain, loop and fade for the two sides of a stereo sound."""
    wave = take.samples.copy()
    if focused or (take.crowded and take.clarity > 0.07):
        wave = _isolate(wave, rate, hz)
    if focused:
        wave *= (0.58 + 0.42 * np.exp(-np.arange(len(wave)) / (rate * 0.055)))[:, None]
    wave -= wave.mean(axis=0)
    loop = _sustain(wave, rate, hz) if hold > 0.8 * len(wave) / rate else (0, 0)
    fade = min(len(wave) // 12, rate // 50)
    wave[: rate // 500] *= np.linspace(0, 1, len(wave[: rate // 500]))[:, None]
    wave[-fade:] *= np.linspace(1, 0, fade)[:, None]
    if wave.shape[1] == 2 and np.std(wave[:, 0] - wave[:, 1]) < 0.035 * np.std(wave):
        wave = wave.mean(axis=1, keepdims=True)
    wave *= min(0.19 / max(float(np.std(wave)), 1e-8), 0.94 / max(float(np.max(np.abs(wave))), 1e-8))
    zones = []
    for i, side in enumerate(wave.T):
        generators = {sf2.RELEASE: sf2.timecents(0.12 if focused else 0.32)}
        if wave.shape[1] == 2:
            generators[sf2.PAN] = -500 if i == 0 else 500
        zones.append(sf2.Zone(side, rate, take.note.pitch, keys, velocities, loop, generators=generators))
    return zones


@dataclass(frozen=True)
class InstrumentSamples:
    part: Instrument
    rate: int
    takes: Dict[int, List[_Take]]

    def preset(self, focused: bool = False) -> sf2.Preset:
        """Map each recorded root to its nearest keys, including notes added later in a MIDI editor."""
        part, rate, takes = self.part, self.rate, self.takes
        zones: List[sf2.Zone] = []
        roots = sorted(takes)
        low = 0
        for i, key in enumerate(roots):
            high = (key + roots[i + 1]) // 2 if i + 1 < len(roots) else 127
            low_velocity = 1
            hold = max(n.end - n.start for n in part.notes if low <= n.pitch <= high)
            for j, take in enumerate(takes[key]):
                upper = 127
                if j + 1 < len(takes[key]):
                    upper = (take.note.velocity + takes[key][j + 1].note.velocity) // 2
                hz = 440.0 * 2 ** ((key - 69) / 12)
                zones.extend(_zones(take, rate, hz, (low, high), (low_velocity, upper), hold, focused))
                low_velocity = upper + 1
            low = high + 1
        return sf2.Preset(part.name, 0, part.program, zones)

    def describe(self, preset: sf2.Preset) -> Dict[str, Any]:
        return {
            "track": self.part.name,
            "program": int(preset.program),
            "roots": sorted(int(key) for key in self.takes),
            "samples": sum(len(group) for group in self.takes.values()),
            "zones": len(preset.zones),
            "notes": len(self.part.notes),
            "nearest": sum(n.pitch not in self.takes for n in self.part.notes),
            "rate": int(self.rate),
        }


def sample_instrument(
    part: Instrument,
    neighbours: Sequence[Instrument],
    samples: np.ndarray,
    rate: int,
    ignored: Sequence[Tuple[float, float]] = (),
) -> InstrumentSamples:
    """Capture short notes once, so auditions of different envelopes start from identical audio."""
    wave = np.asarray(samples, dtype=np.float32)
    if wave.ndim == 1:
        wave = wave[:, None]
    candidates = _candidates(part, neighbours, wave, rate, ignored)
    wheel = _wheel(part)
    takes: Dict[int, List[_Take]] = {}
    for key, choices in sorted(candidates.items()):
        # Two dynamics when both are well represented. At most 128 takes (256 stereo zones) per preset.
        ordered = sorted(choices, key=lambda pair: pair[1].velocity)
        mid = len(ordered) // 2
        groups = [ordered]
        if len(ordered) >= 6 and len(candidates) <= 64:
            split = ordered[mid][1].velocity
            soft = [item for item in ordered if item[1].velocity < split]
            if len(soft) >= 3 and split - soft[len(soft) // 2][1].velocity >= 10:
                groups = [soft, ordered[len(soft) :]]
        for group in groups:
            take = _pick(group, wave, rate, wheel, 440.0 * 2 ** ((key - 69) / 12))
            if take is not None:
                takes.setdefault(key, []).append(take)
    if not takes:
        raise ValueError("No audible sample at the MIDI note times")
    return InstrumentSamples(part, rate, takes)
