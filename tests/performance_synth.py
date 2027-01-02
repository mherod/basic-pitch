"""A small deterministic synth for tests. It follows bends, expression, volume and velocity without a soundfont."""

from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pretty_midi
from scipy import signal

# Harmonic levels by program. An unknown program sounds like 53.
TONES: Dict[int, Tuple[float, ...]] = {
    52: (1.0, 0.7, 0.5, 0.35, 0.25, 0.2, 0.15, 0.1),
    53: (1.0, 0.25, 0.06),
    54: (1.0, 0.1),
    81: tuple(1.0 / n for n in range(1, 13)),
    85: (0.6, 1.0, 0.8, 0.4, 0.5, 0.6, 0.3, 0.2),
}
# Kick fade, noise fade and noise colour by drum kit.
KITS: Dict[int, Tuple[float, float, float]] = {
    0: (0.03, 0.02, 0.2),
    8: (0.02, 0.10, 0.1),
    16: (0.12, 0.06, 0.8),
    24: (0.05, 0.03, 0.5),
    25: (0.30, 0.02, 0.05),
}


def _controller(part: pretty_midi.Instrument, number: int, start: int, times: np.ndarray) -> np.ndarray:
    events = sorted((c.time, c.value) for c in part.control_changes if c.number == number)
    if not events:
        return np.full(len(times), float(start))
    index = np.searchsorted([time for time, _ in events], times, side="right")
    return np.array([float(start), *(float(value) for _, value in events)])[index]


def _drum(note: pretty_midi.Note, kit: int, rate: int) -> np.ndarray:
    deep, bright, colour = KITS.get(kit, KITS[0])
    t = np.arange(round(0.4 * rate)) / rate
    rng = np.random.default_rng(note.pitch)
    noise = signal.sosfilt(signal.butter(2, 3000, btype="highpass", fs=rate, output="sos"), rng.standard_normal(len(t)))
    if note.pitch in (35, 36):
        return np.asarray(np.sin(2 * np.pi * 60 * t) * np.exp(-t / deep) + 0.05 * colour * noise * np.exp(-t / 0.01))
    if note.pitch in (38, 40):
        return np.asarray((0.5 * np.sin(2 * np.pi * 200 * t) + colour * noise) * np.exp(-t / bright))
    return np.asarray(0.4 * noise * np.exp(-t / (bright * (4 if note.pitch in (46, 49) else 1))))


def play(
    midi: pretty_midi.PrettyMIDI,
    tracks: Iterable[pretty_midi.Instrument],
    sample_rate: int,
    fonts: Sequence[Path] = (),
    mono: bool = True,
) -> np.ndarray:
    """Stand in for performance_render.play_tracks."""
    tracks = list(tracks)
    end = max([0.1, *(note.end for track in tracks for note in track.notes)]) + 0.5
    result = np.zeros(round(end * sample_rate))
    for track in tracks:
        times = np.arange(round(end * 200)) / 200
        # A synth's level follows the square of each of these.
        gain = (_controller(track, 11, 127, times) / 127 * _controller(track, 7, 100, times) / 127) ** 2
        span = _controller(track, 6, 2, times).max()
        bends = sorted((b.time, b.pitch) for b in track.pitch_bends)
        wheel = np.zeros(len(times))
        if bends:
            index = np.searchsorted([time for time, _ in bends], times, side="right")
            wheel = np.array([0, *(pitch for _, pitch in bends)])[index] * span / 8192
        for note in track.notes:
            at = round(note.start * sample_rate)
            if track.is_drum:
                sound = _drum(note, track.program, sample_rate)
            else:
                t = np.arange(round((note.end - note.start) * sample_rate)) / sample_rate
                pitch = note.pitch + np.interp(note.start + t, times, wheel)
                phase = np.cumsum(2 * np.pi * 440 * 2 ** ((pitch - 69) / 12) / sample_rate)
                tones = TONES.get(track.program, TONES[53])
                sound = np.sum([a * np.sin(n * phase) for n, a in enumerate(tones, start=1)], axis=0)
                sound *= np.minimum(1, np.minimum(t, t[::-1]) / 0.008)
            sound = sound[: len(result) - at]
            level = np.interp(note.start + np.arange(len(sound)) / sample_rate, times, gain)
            result[at : at + len(sound)] += 0.3 * (note.velocity / 127) ** 2 * level * sound
    wave = result.astype(np.float32)
    return wave if mono else np.stack([wave, wave], axis=1)


def line(name: str, notes: Sequence[Tuple[int, float, float]], program: int = 53) -> pretty_midi.Instrument:
    """Make a track from ``(pitch, start, end)``."""
    part = pretty_midi.Instrument(program, name=name)
    part.notes = [pretty_midi.Note(100, pitch, start, end) for pitch, start, end in notes]
    return part


def beat(bars: int = 6, kit: int = 0) -> pretty_midi.Instrument:
    """Make a drum track with kicks, snares and hats that also sound alone."""
    part = pretty_midi.Instrument(kit, is_drum=True, name="Drums")
    for bar in range(bars):
        for step, keys in enumerate(((36,), (42,), (38, 42), (42,), (36, 42), (36,), (38,), (42,))):
            time = 0.1 + 2 * bar + step * 0.25
            part.notes += [pretty_midi.Note(100 - 6 * (step % 3), key, time, time + 0.05) for key in keys]
    return part


def song(*tracks: pretty_midi.Instrument, bpm: float = 120) -> pretty_midi.PrettyMIDI:
    midi = pretty_midi.PrettyMIDI(resolution=960, initial_tempo=bpm)
    midi.instruments = list(tracks)
    return midi


def fit(wave: np.ndarray, seconds: float, rate: int) -> np.ndarray:
    size = round(seconds * rate)
    return np.pad(wave[:size], (0, max(0, size - len(wave))))


def melody(count: int = 16, gap: float = 0.0) -> List[Tuple[int, float, float]]:
    """List a varied tune with steady steps of half a second."""
    keys = (60, 64, 67, 65, 62, 69, 64, 60, 67, 72, 71, 67, 64, 62, 65, 60)
    return [(keys[i % len(keys)], 0.2 + 0.5 * i, 0.2 + 0.5 * i + 0.45 - gap) for i in range(count)]
