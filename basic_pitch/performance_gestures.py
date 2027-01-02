"""Trace sound effects that separation scatters: a long siren, and a falling shot that echoes.

A separator sends one part of a siren to the vocals and the next to the other instruments, and a
note decoder cuts each part into steps. Both are heard best in the sum of those stems. A louder
sound that repeats, such as an air horn, is taken out of that sum first, one matched copy at a
time, so that a single line can pass beneath it.

Neither trace asks which song it hears. A siren must travel far without stopping on a note. A shot
must fall by an octave or more in a fraction of a second, and its waveform must come back.
"""

from copy import deepcopy
from typing import List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import pretty_midi
from scipy import ndimage, signal

from basic_pitch.note_creation import set_bend_range
from basic_pitch.performance_siren import _matches, _ridge
from basic_pitch.performance_timbre import _regions

RATE = 22050
_HOP = 441
_BINS = 5  # In each semitone.
_HARMONICS = 5
_REACH = 5  # Bins that a line may move in one step, which is 50 semitones a second.
_FAR = 5.0
_SLOW = 2.0  # Semitones in a second. A held note moves less.
_GLIDE = 0.5
_SPREAD = 0.62  # Most of the travel that a glide may make in the fastest quarter of its time.
_LONG = 1.5
_PIECE = 0.6


class Line(NamedTuple):
    """One sound: a pitch at each step in seconds, with its level in dB."""

    start: float
    step: float
    pitch: np.ndarray
    level: np.ndarray

    @property
    def end(self) -> float:
        return self.start + self.step * len(self.pitch)

    def at(self, time: float) -> float:
        return float(self.pitch[int(np.clip((time - self.start) / self.step, 0, len(self.pitch) - 1))])


def _usable(audio: np.ndarray, sample_rate: int) -> bool:
    return sample_rate >= 8000 and audio.ndim == 1 and len(audio) >= 2 * sample_rate and bool(np.isfinite(audio).all())


def _salience(audio: np.ndarray, low: int, high: int, width: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Add the harmonics of each pitch. Also return their power, and the power of the whole frame."""
    pitches = np.arange(low, high, 1 / _BINS)
    size = 4 * width
    hertz = 440 * 2 ** ((pitches - 69) / 12)
    bins = np.rint(np.outer(np.arange(1, _HARMONICS + 1), hertz) * size / RATE).astype(int)
    bins = np.minimum(bins, size // 2)
    weights = 0.75 ** np.arange(_HARMONICS)
    window = np.hanning(width)
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(audio, width // 2), width)[::_HOP]
    floor = round(0.7 * hertz[0] * size / RATE)
    summed, strong, total = [], [], []
    for i in range(0, len(frames), 512):
        power = (np.abs(np.fft.rfft(frames[i : i + 512] * window, size)) * 2 / window.sum()) ** 2
        summed.append(np.tensordot(weights, np.sqrt(power)[:, bins], axes=(0, 1)))
        # A Hann window spreads one partial over 1.5 bins of a transform without padding.
        strong.append(np.sum(power[:, bins], axis=1) * 1.5)
        total.append(power[:, floor:].sum(axis=1) / 4)
    return np.concatenate(summed), np.concatenate(strong), np.concatenate(total)


def _follow(summed: np.ndarray) -> np.ndarray:
    """Find the strongest path that never jumps."""
    scores = np.log(summed + 1e-7)
    scores = scores - scores.max(axis=1, keepdims=True)
    count, width = scores.shape
    offsets = np.arange(-_REACH, _REACH + 1)
    cost = 0.02 * np.abs(offsets)
    back = np.zeros((count, width), dtype=np.int8)
    best = scores[0]
    for i in range(1, count):
        padded = np.pad(best, _REACH, constant_values=-np.inf)
        options = np.lib.stride_tricks.sliding_window_view(padded, len(offsets)) - cost
        choice = np.argmax(options, axis=1)
        back[i] = offsets[choice]
        best = options[np.arange(width), choice] + scores[i]
    path = np.empty(count, dtype=int)
    path[-1] = int(np.argmax(best))
    for i in range(count - 1, 0, -1):
        path[i - 1] = path[i] + back[i, path[i]]
    return path


def _glides(pitch: np.ndarray, step: float) -> bool:
    """Tell whether a line travels far in one direction without a rest. A melody does not.

    A melody moves in jumps, so nearly all of its travel falls in a few frames. A glide spreads it.
    A tune can slide between its notes too. It rests on them along the way, while a siren only waits
    where it turns.
    """
    smooth = ndimage.gaussian_filter1d(pitch, 2)
    size = round(0.3 / step)
    still = ndimage.maximum_filter1d(smooth, size) - ndimage.minimum_filter1d(smooth, size) < 0.3
    rests = [float(np.median(smooth[a:b])) for a, b in _regions(still)]
    if sum(smooth.min() + 2 < rest < smooth.max() - 2 for rest in rests) >= 2:
        return False
    slope = np.gradient(smooth) / step
    for moving in (slope > _SLOW, slope < -_SLOW):
        for a, b in _regions(moving):
            if (b - a) * step < _GLIDE or abs(pitch[b - 1] - pitch[a]) < _FAR:
                continue
            travel = np.sort(np.abs(np.diff(ndimage.gaussian_filter1d(pitch, 1)[a:b])))[::-1]
            if travel[: len(travel) // 4].sum() < _SPREAD * travel.sum():
                return True
    return False


def find_sirens(audio: np.ndarray, sample_rate: int, low: int = 55, high: int = 96) -> List[Line]:
    """Find long lines that glide through at least five semitones between two MIDI pitches."""
    if not _usable(audio, sample_rate) or np.max(np.abs(audio)) < 1e-4:
        return []
    wave = signal.resample_poly(audio, RATE, sample_rate) if sample_rate != RATE else audio
    # Three periods of the lowest pitch, or 46 ms.
    width = max(1024, round(3 * RATE / (440 * 2 ** ((low - 69) / 12))))
    summed, strong, total = _salience(wave, low, high, width)
    path = _follow(summed)
    at = np.arange(len(path))
    share = strong[at, path] / (total + 1e-12)
    level = 10 * np.log10(strong[at, path] + 1e-12)
    floor = max(-50.0, float(np.percentile(level, 95)) - 25)
    clear = ndimage.binary_closing((share > 0.3) & (level > floor), iterations=3)
    lines = []
    for a, b in _regions(clear):
        pitch = low + path[a:b] / _BINS
        step = _HOP / RATE
        # What is left of a sound that was taken out is no line of its own.
        if (b - a) * step >= _LONG and np.median(level[a:b]) > floor + 8 and _glides(pitch, step):
            smooth = ndimage.gaussian_filter1d(ndimage.median_filter(pitch, 3), 1.2)
            lines.append(Line(a * step, step, smooth, ndimage.gaussian_filter1d(level[a:b], 1)))
    return lines


def without_copies(audio: np.ndarray, sample_rate: int, starts: Sequence[float], seconds: float) -> np.ndarray:
    """Take a repeated sound out of the audio, wherever its waveform matches the clearest copy."""
    size, slack = round(seconds * sample_rate), round(0.02 * sample_rate)
    pairs = [(place, audio[place : place + size]) for place in (round(start * sample_rate) for start in starts)]
    pairs = [(place, clip) for place, clip in pairs if place >= 0 and len(clip) == size and np.any(clip)]
    if len(pairs) < 2:
        return audio
    found = []
    for _, clip in pairs:
        own = float(np.dot(clip, clip))
        row = []
        for place, _ in pairs:
            first = max(0, place - slack)
            around = audio[first : place + size + slack]
            dot = signal.correlate(around, clip, mode="valid", method="fft")
            power = np.cumsum(np.r_[0.0, around.astype(float) ** 2])
            match = np.abs(dot) / np.sqrt((power[size:] - power[:-size]) * own + 1e-12)
            best = int(np.argmax(match))
            row.append((float(match[best]), first + best, float(dot[best]) / own))
        found.append(row)
    # The copy that agrees best with the others is the one with the least on top of it.
    clearest = int(np.argmax([np.median([share for share, _, _ in row]) for row in found]))
    result = np.array(audio, dtype=np.float32)
    for share, at, gain in found[clearest]:
        if share > 0.35:
            result[at : at + size] -= (gain * pairs[clearest][1]).astype(np.float32)
    return result


def find_shots(audio: np.ndarray, sample_rate: int) -> List[Line]:
    """Find a short sound that falls by an octave or more, with every echo that shares its waveform."""
    if not _usable(audio, sample_rate):
        return []
    wave = signal.resample_poly(audio, RATE, sample_rate) if sample_rate != RATE else audio
    hz, level, clear = _ridge(wave)
    hop = 220
    steps = np.diff(hz)
    best: Optional[Tuple[np.ndarray, int, int]] = None
    for a, b in _regions(clear[1:] & clear[:-1] & (steps <= 0) & (steps > -600)):
        # A drum falls too, but it ends below 200 Hz.
        if not 5 <= b - a <= 30 or hz[b] < 200 or hz[a] < max(600.0, 2 * hz[b]):
            continue
        # A peak that moves between the partials of a chord falls in one step.
        fall = -np.diff(np.log2(hz[a : b + 1]))
        if fall.max() > 0.45 * fall.sum():
            continue
        hits = _matches(wave, wave[a * hop : b * hop + 441])
        if len(hits) >= 3 and (best is None or len(hits) > len(best[0])):
            best = (hits, int(a), int(b))
    if best is None:
        return []
    hits, a, b = best
    clip = wave[a * hop : b * hop + 441]
    pitch = ndimage.gaussian_filter1d(69 + 12 * np.log2(hz[a : b + 1] / 440), 0.7)
    shares = [abs(float(np.dot(wave[hit : hit + len(clip)], clip))) for hit in hits]
    gains = np.array(shares) / float(np.dot(clip, clip))
    # Near silence, chance alone can resemble any waveform.
    loud = gains > 0.1 * gains.max()
    hits, gains = hits[loud], gains[loud]
    if len(hits) < 3:
        return []
    lines = []
    for hit, following, gain in zip(hits, [*hits[1:], len(wave)], gains):
        count = min(len(pitch), int((following - hit) / hop))
        shape = level[a : a + count] + 20 * np.log10(gain)
        lines.append(Line(hit / RATE, hop / RATE, pitch[:count], shape))
    return lines


def play_lines(name: str, program: int, lines: Sequence[Line], tick: float) -> pretty_midi.Instrument:
    """Play each line as one bent note that follows its level. The tick is the length of one MIDI tick."""
    track = pretty_midi.Instrument(program, name=name)
    keys = [int(round((float(line.pitch.min()) + float(line.pitch.max())) / 2)) for line in lines]
    reach = max(float(np.max(np.abs(line.pitch - key))) for line, key in zip(lines, keys))
    reach = int(np.clip(np.ceil(reach + 0.01), 2, 24))
    top = max(float(np.percentile(line.level, 95)) for line in lines)
    for line, key in zip(lines, keys):
        track.notes.append(pretty_midi.Note(110, key, line.start, line.end))
        for i, (pitch, level) in enumerate(zip(line.pitch, line.level)):
            time = line.start + i * line.step
            wheel = int(np.clip((pitch - key) * 8192 / reach, -8192, 8191))
            # A synth's level follows the square of expression.
            value = int(np.clip(round(120 * 10 ** ((level - top) / 40)), 1, 127))
            track.pitch_bends.append(pretty_midi.PitchBend(wheel, time))
            track.control_changes.append(pretty_midi.ControlChange(11, value, time))
    set_bend_range(track, reach, tick)
    return track


def without_pieces(part: pretty_midi.Instrument, lines: Sequence[Line]) -> pretty_midi.Instrument:
    """Remove the short notes that a decoder made from a line or its overtones. Return a clean part unchanged."""

    def piece(note: pretty_midi.Note) -> bool:
        if part.is_drum or note.end - note.start > _PIECE:
            return False
        for line in lines:
            if min(note.end, line.end) - max(note.start, line.start) >= 0.75 * (note.end - note.start):
                near = [line.at(note.start), line.at((note.start + note.end) / 2), line.at(note.end)]
                if any(min(near) - 1.5 <= note.pitch - above <= max(near) + 1.5 for above in (0, 12, 19, 24)):
                    return True
        return False

    kept = [note for note in part.notes if not piece(note)]
    if len(kept) == len(part.notes):
        return part
    result = deepcopy(part)
    result.notes = deepcopy(kept)
    return result
