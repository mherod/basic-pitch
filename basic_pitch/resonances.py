"""Follow the tones inside a part: how each one is tuned, how loud it is and when it sounds.

A drum rings at several pitches at once. Each of them falls and fades in its own way, and one written
note cannot follow that. So the sound is split into bands. In each band the strongest tone becomes a
line of its own, with a note for every time that it sounds, a bend for its pitch and expression for
its level. A plain synth patch or a sine wave can then play the line.
"""

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import pretty_midi
from scipy import fft, ndimage, signal

from basic_pitch.note_creation import set_bend_range

RATE = 44100
BEND_RANGE = 12
RESOLUTION = 1200  # Ticks in a beat. At 120 BPM, steps of 2.5 ms fall on whole ticks.
TICK = 0.5 / RESOLUTION
PHASE = 12  # The controller that holds the phase of a tone, for a synth that can set it.


@dataclass
class Tone:
    """One tone over the whole song, in steps of 1 / ``rate`` seconds. Gates are first and last steps."""

    name: str
    band: int
    hz: np.ndarray
    level: np.ndarray
    rate: int
    gates: List[Tuple[int, int]]
    phase: np.ndarray


def to_notes(hz: np.ndarray) -> np.ndarray:
    return np.asarray(69 + 12 * np.log2(np.maximum(hz, 1e-8) / 440))


def to_hz(note: np.ndarray) -> np.ndarray:
    return np.asarray(440 * 2.0 ** ((note - 69) / 12))


def find_runs(mask: np.ndarray) -> List[Tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.concatenate([[False], mask, [False]]).astype(int)))
    return [(int(a), int(b)) for a, b in edges.reshape(-1, 2)]


def fold(wave: np.ndarray) -> np.ndarray:
    """Turn stereo into mono without cancelling sides that have opposite phases.

    One side is turned by a quarter of a cycle before the two are added. A sound in the middle, on one
    side, or with opposite phases then keeps its average power. Sides that are a quarter of a cycle apart
    can still cancel, but few mixes have such a sound.
    """
    if wave.ndim == 1:
        return wave
    turned = np.imag(signal.hilbert(wave[:, 1], fft.next_fast_len(len(wave))))[: len(wave)]
    return np.asarray((wave[:, 0] + turned) / np.sqrt(2), dtype=np.float32)


def side_share(wave: np.ndarray) -> float:
    """Return 0 for a sound in the middle, 0.71 for one on a single side and 1 for opposite phases."""
    if wave.ndim == 1:
        return 0.0
    return float(np.linalg.norm(wave[:, 0] - wave[:, 1]) / max(np.sqrt(2) * float(np.linalg.norm(wave)), 1e-9))


def band_rms(
    wave: np.ndarray, edges: Union[Sequence[float], np.ndarray], steps: int = 6, rate: int = 100
) -> np.ndarray:
    """Return the level between each pair of edges in Hz, as (time, band). Stereo sides add up as power.

    There are ``rate`` values in a second, and each one covers ``steps`` of them.
    """
    sides = wave[:, None] if wave.ndim == 1 else wave
    hop = RATE / rate
    size = 2 * round(hop * steps / 2)
    bins = np.searchsorted(fft.rfftfreq(size, 1 / RATE), edges)
    if np.any(np.diff(bins) <= 0) or len(wave) < size:
        raise ValueError("The sound or its window is too short for these bands")
    centers = np.round(np.arange(int(np.ceil(len(wave) / hop))) * hop).astype(int)
    window = signal.windows.hann(size).astype(np.float32)
    window *= np.sqrt(2 / (size * np.sum(window**2)))
    views = sliding_window_view(np.pad(sides, ((size // 2, size // 2), (0, 0))), size, axis=0)
    levels = np.zeros((len(centers), len(edges) - 1), dtype=np.float32)
    for first in range(0, len(centers), 512):
        spectrum = fft.rfft(views[centers[first : first + 512]] * window)
        power = np.mean(np.abs(spectrum) ** 2, axis=1)
        for band, (low, high) in enumerate(zip(bins, bins[1:])):
            levels[first : first + 512, band] = np.sqrt(power[:, low:high].sum(axis=1))
    return levels


def find_gates(level: np.ndarray, rate: int) -> List[Tuple[int, int]]:
    """Find when a tone sounds. Split it where it fades and then rises, so that a double hit stays double."""
    floor = max(float(np.quantile(level, 0.995)) * 0.037, float(level.max()) * 0.006, 1e-5)
    gates: List[Tuple[int, int]] = []
    for first, last in find_runs(ndimage.binary_closing(level > floor, np.ones(3), border_value=1)):
        body = level[first:last]
        if last - first < 0.022 * rate or body.max() < 1.65 * floor:
            continue
        reach, start = round(0.064 * rate), first
        for dip in signal.find_peaks(-body, distance=max(1, round(0.048 * rate)), prominence=floor)[0] + first:
            if dip - start < 0.046 * rate or last - dip < 0.026 * rate:
                continue
            around = level[max(start, dip - reach) : dip].max(), level[dip : min(last, dip + reach)].max()
            if level[dip] < 0.49 * min(around):
                gates.append((start, int(dip)))
                start = int(dip)
        gates.append((start, last))
    return gates


def find_tones(wave: np.ndarray, edges: Sequence[float], rate: int = 200) -> List[Tone]:
    """Follow the strongest tone in each band of a mono sound. No audio is kept."""
    down = 9 if edges[-1] <= 1650 else 5
    slow = RATE / down
    low_rate = signal.resample_poly(wave, 1, down)
    # A step can fall between two samples of the slower sound. Correct the phase for that distance.
    exact = np.arange(int(np.ceil(len(wave) * rate / RATE))) * slow / rate
    at = np.minimum(np.round(exact).astype(int), len(low_rate) - 1)
    found = []
    for low, high in zip(edges, edges[1:]):
        band = signal.sosfiltfilt(signal.butter(4, (low, high), "bandpass", fs=slow, output="sos"), low_rate)
        turning = signal.hilbert(band, fft.next_fast_len(len(band)))[: len(band)]
        power = np.abs(turning) ** 2
        step = np.angle(turning[1:] * np.conj(turning[:-1])) * slow / (2 * np.pi)
        width = max(0.0017 * slow, min(0.006 * slow, 1.31 * slow / low))
        smooth = ndimage.gaussian_filter1d(power, width)
        hz = ndimage.gaussian_filter1d(np.concatenate([step[:1], step]) * power, width) / (smooth + 1e-14)
        hz = np.clip(hz[at], low, high)
        phase = np.angle(turning[at]) + np.pi / 2 + 2 * np.pi * hz * (exact - at) / slow
        found.append((hz, np.sqrt(np.maximum(smooth[at], 0) / 2), phase))
    # Overlapping filters hear a tone near an edge twice. Scale them to the level of the whole range.
    whole = band_rms(wave, [edges[0], edges[-1]], round(0.035 * rate), rate)[: len(at), 0]
    scale = np.clip(whole / (np.linalg.norm([level for _, level, _ in found], axis=0) + 1e-8), 0.08, 1.45)
    tones = []
    for index, (hz, level, phase) in enumerate(found):
        gates = find_gates(level * scale, rate)
        if gates:
            tones.append(Tone(f"Tone {index + 1}", index, hz, level * scale, rate, gates, phase))
    return tones


def write_tone(
    tone: Tone, program: int, levels: Optional[np.ndarray] = None, lead: float = 0.0
) -> pretty_midi.Instrument:
    """Write a tone as notes with bends and expression. Level follows the square of both velocity and expression.

    Without levels, each note gets its own velocity and the phase of the tone. Levels from 0 to 1 go
    straight into the expression instead, for an instrument whose own fading they make up for.
    """
    part = pretty_midi.Instrument(program, name=tone.name)
    loudest = max(float(tone.level.max()), 1e-7)
    for first, last in tone.gates:
        level, notes = tone.level[first:last], to_notes(tone.hz[first:last])
        key = int(np.clip(np.round(np.average(notes, weights=level**2 + 1e-12)), 1, 126))
        velocity = 121
        if levels is None:
            velocity = int(np.clip(round(127 * np.sqrt(float(level.max()) / loudest)), 1, 127))
        start = max(0.0, first / tone.rate - lead)
        end = max(start + 0.002, last / tone.rate - lead - 0.001)
        part.notes.append(pretty_midi.Note(velocity, key, start, end))
        shape = level / (loudest * (velocity / 127) ** 2) if levels is None else levels[first:last]
        codes = np.round(127 * np.sqrt(np.clip(shape, 0, 1))).astype(int)
        bends = np.round(np.clip((notes - key) / BEND_RANGE * 8192, -8192, 8191)).astype(int)
        if levels is None:
            _write_phase(part, tone, first, to_hz(key + bends * BEND_RANGE / 8192), lead)
        sent: Tuple[Optional[int], Optional[int]] = (None, None)
        for step, (code, bend) in enumerate(zip(codes.tolist(), bends.tolist())):
            time, final = max(0.0, (first + step) / tone.rate - lead), step == len(codes) - 1
            if sent[0] is None or abs(code - sent[0]) > 1 or final:
                part.control_changes.append(pretty_midi.ControlChange(11, code, time))
                sent = (code, sent[1])
            if sent[1] is None or abs(bend - sent[1]) > 20 or final:
                part.pitch_bends.append(pretty_midi.PitchBend(bend, time))
                sent = (sent[0], bend)
        if levels is not None:
            # The next attack would otherwise raise what still rings from this note.
            part.control_changes.append(pretty_midi.ControlChange(11, 0, end))
            part.control_changes.append(pretty_midi.ControlChange(120, 0, end))
    if levels is not None:
        part.control_changes += [pretty_midi.ControlChange(number, 0, 0.0) for number in (91, 93)]
    set_bend_range(part, BEND_RANGE, TICK)
    return part


def _write_phase(part: pretty_midi.Instrument, tone: Tone, first: int, hz: np.ndarray, lead: float) -> None:
    """Give the phase at the attack, and again when the bends have drifted from it. Neighbours then add up right."""
    turned = np.concatenate([[0.0], np.cumsum(np.pi * (hz[1:] + hz[:-1]) / tone.rate)])
    wanted = np.unwrap(tone.phase[first : first + len(hz)] - turned)
    sent = None
    for step, phase in enumerate(wanted.tolist()):
        if sent is None or step == len(wanted) - 1 or abs(phase - sent) > 0.22:
            value = round(phase % (2 * np.pi) * 127 / (2 * np.pi))
            time = max(0.0, (first + step) / tone.rate - lead)
            part.control_changes.append(pretty_midi.ControlChange(PHASE, value, time))
            sent = phase


def new_song(tracks: Sequence[pretty_midi.Instrument]) -> pretty_midi.PrettyMIDI:
    midi = pretty_midi.PrettyMIDI(resolution=RESOLUTION, initial_tempo=120)
    midi.instruments = list(tracks)
    return midi
