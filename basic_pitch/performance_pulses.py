"""Play each swell of a pumping bass as one note.

A bass that ducks under the kick swells back on every beat. A note decoder hears new attacks
inside the swell and splits it. The recording has one tone between two dips in its level, so
keep one note there, unless something in the sound itself shows that it was struck again.
"""

from copy import deepcopy
from typing import List, NamedTuple, Sequence, Tuple

import numpy as np
import pretty_midi
from scipy import ndimage, signal

from basic_pitch.performance_stems import resample

_RATE = 4000
_HOP = 20  # 5 ms.
_DIP = 10.0  # The level must fall this far between two swells, in dB.
_BREAK = 1.0  # A larger jump in phase, in radians, means that the tone started again.
_BRIGHT = 9.0  # A pluck adds this much to the overtones, in dB, beyond any rise of the tone itself.
_PIECE = 0.3  # A note shorter than this can be a piece of a longer one, in seconds.
_ONSET = 14.0  # A swell is heard once it is this close to its peak, in dB.
_SPEAKS = {79: 0.06}  # The ocarina of a round bass sounds this long after its note begins, in seconds.
_TAIL = 26.0  # It has died away once it is this far below.


class _Sound(NamedTuple):
    phase: np.ndarray  # Of the fundamental, in every sample.
    low: np.ndarray  # The level of the fundamental, in every hop.
    high: np.ndarray  # The level of the overtones, in every hop.


def _level(wave: np.ndarray, width: int = 120) -> np.ndarray:
    power = ndimage.uniform_filter1d(wave.astype(float) ** 2, width)[::_HOP]
    return np.asarray(10 * np.log10(power + 1e-10))


def find_swells(level: np.ndarray) -> List[Tuple[int, int]]:
    """Split a level in dB where it dips. Return the first and last hop of each swell."""
    if len(level) < 20:
        return []
    # Ripples in a rest are not swells, so ignore everything well below the music around them.
    level = np.maximum(level, ndimage.maximum_filter1d(level, 800) - 26)
    dips = signal.find_peaks(-np.pad(level, 1, constant_values=level.max()), prominence=_DIP)[0] - 1
    return [(int(a), int(b)) for a, b in zip(dips, dips[1:])]


def _struck(sound: _Sound, time: float, swelling: bool) -> bool:
    """Tell a new attack from a swell. The phase breaks, or the overtones jump ahead of the tone."""
    at, near, far = round(time * _RATE), round(0.012 * _RATE), round(0.06 * _RATE)
    if at - far < 0 or at + far >= len(sound.phase):
        return True
    i, wide = at // _HOP, 8
    before, after = slice(max(0, i - wide), i), slice(i, i + wide)
    rise = [float(band[after].max() - band[before].min()) for band in (sound.low, sound.high)]
    audible = sound.high[after].max() > sound.low[after].max() - 30
    if audible and rise[1] > _BRIGHT + max(0.0, rise[0]):
        return True
    if np.median(sound.low[before]) < sound.low[after].max() - (4 if swelling else 12):
        return False  # The tone is only now coming back, so the phase before it means nothing.
    # A bend curves the phase, so continue the curve from both sides to the joint.
    times = (np.arange(-far, -near), np.arange(near, far))
    ends = [np.polyval(np.polyfit(t, sound.phase[at + t], 2), 0) for t in times]
    return bool(abs((ends[1] - ends[0] + np.pi) % (2 * np.pi) - np.pi) > _BREAK)


def _listen(wave: np.ndarray, notes: Sequence[pretty_midi.Note]) -> _Sound:
    hertz = [float(pretty_midi.note_number_to_hz(n.pitch)) for n in notes]
    band = (max(25.0, 0.6 * float(np.percentile(hertz, 5))), 1.7 * float(np.percentile(hertz, 95)))
    tone = signal.sosfiltfilt(signal.butter(2, band, btype="bandpass", fs=_RATE, output="sos"), wave)
    edge = min(4.5 * float(np.median(hertz)), 1500)
    over = signal.sosfiltfilt(signal.butter(4, edge, btype="highpass", fs=_RATE, output="sos"), wave)
    return _Sound(np.unwrap(np.angle(signal.hilbert(tone))), _level(tone), _level(over, 60))


def join_swells(instrument: pretty_midi.Instrument, audio: np.ndarray, sample_rate: int) -> pretty_midi.Instrument:
    """Join the notes of each swell when they are one tone. Return the original track if none are.

    A short piece a semitone from its neighbour is part of a bend, and the wheel carries the step.
    Two long notes a semitone apart stay two notes. A joined note fades in with its swell and ends
    when the swell has died away.
    """
    if instrument.is_drum or len(instrument.notes) < 2 or audio.ndim != 1 or np.max(np.abs(audio), initial=0) < 1e-4:
        return instrument
    notes = sorted(deepcopy(instrument.notes), key=lambda n: n.start)
    if any(a.end > b.start + 0.03 for a, b in zip(notes, notes[1:])):
        return instrument
    wave = resample(audio, sample_rate, _RATE)
    sound, level, step = _listen(wave, notes), _level(wave), _HOP / _RATE
    early = _SPEAKS.get(instrument.program, 0.0)
    span = next((c.value for c in instrument.control_changes if c.number == 6), 2)
    bends = sorted(deepcopy(instrument.pitch_bends), key=lambda b: b.time)
    kept: List[pretty_midi.Note] = []
    shaped: List[Tuple[float, float, int, int]] = []
    done = 0

    def length(note: pretty_midi.Note) -> float:
        return float(note.end - note.start)

    for a, b in find_swells(level):
        below = level[a:b] - level[a:b].max()
        onset = (a + np.flatnonzero(below > -_ONSET)[0]) * step
        last = (a + np.flatnonzero(below > -_TAIL)[-1] + 1) * step
        first = done
        # A note that starts in the dip belongs to this swell if it lasts until the swell is heard.
        while first < len(notes) and (notes[first].start < a * step - 0.06 or notes[first].end < a * step):
            first += 1
        kept.extend(notes[done:first])
        done = first
        while done < len(notes) and notes[done].start < b * step - 0.06:
            done += 1
        group = notes[first:done]
        # Between two swells a decoder can take the noise of the dip for a pitch.
        while (
            len(group) > 1
            and group[0].end < min(onset + 0.01, group[0].start + _PIECE / 2)
            and group[1].start - group[0].end < 0.03
        ):
            group = group[1:]
        joined: List[pretty_midi.Note] = []
        for note in group:
            held = joined[-1] if joined else None
            if (
                held is None
                or abs(note.pitch - held.pitch) > (min(length(note), length(held)) < _PIECE)
                or note.start - held.end > 0.06
                # The first moments of a swell are its own attack, however bright.
                or (note.start - onset > 0.1 and _struck(sound, note.start, note.start - onset < 0.2))
            ):
                joined.append(note)
                continue
            if note.pitch != held.pitch:
                bends = _carry(bends, note.start, note.end, (note.pitch - held.pitch) * 8192 / span)
            held.end, held.velocity = note.end, max(held.velocity, note.velocity)
        if joined and len(joined) < done - first:
            joined[0].start = min(max(notes[first].start, a * step), joined[0].end - 0.03)
            if joined[-1].end < b * step + 0.06:  # A longer note also plays the next swell.
                joined[-1].end = max(joined[-1].start + 0.03, min(joined[-1].end, last))
            shaped.append((joined[0].start, joined[-1].end, a, b))
        kept.extend(joined)
    kept.extend(notes[done:])
    if len(kept) == len(notes):
        return instrument
    result = deepcopy(instrument)
    result.notes, result.pitch_bends = kept, bends
    if not any(c.number == 11 for c in result.control_changes):
        _follow(result, level, shaped, early)
    return result


def _follow(
    track: pretty_midi.Instrument, level: np.ndarray, swells: Sequence[Tuple[float, float, int, int]], early: float
) -> None:
    """Fade each joined note in with the recording. A sustained sound follows its fall as well."""
    starts = np.array([note.start for note in track.notes] + [np.inf])
    for start, end, a, b in swells:
        smooth = ndimage.gaussian_filter1d(level[a : b + 1], 2)
        peak = a + int(np.argmax(smooth))
        held = 127
        for time in np.arange(start, end, 0.01):
            at = int(np.clip(round((time + early) * _RATE / _HOP), a, b))
            fall = 0.0 if at >= peak and not early else min(0.0, float(smooth[at - a] - smooth.max()))
            value = int(np.clip(round(127 * 10 ** (fall / 40)), 20, 127))
            if value != held:
                track.control_changes.append(pretty_midi.ControlChange(11, value, float(time)))
                held = value
        if held != 127:
            after = float(starts[np.searchsorted(starts, end - 1e-6)])
            track.control_changes.append(pretty_midi.ControlChange(11, 127, min(after, end + 0.1)))
    track.control_changes.sort(key=lambda c: c.time)


def _carry(
    bends: Sequence[pretty_midi.PitchBend], start: float, end: float, amount: float
) -> List[pretty_midi.PitchBend]:
    """Shift the wheel by a fixed amount while a note plays on the key of the note before it."""

    def wheel(value: float) -> int:
        return int(np.clip(round(value), -8192, 8191))

    before = next((b.pitch for b in reversed(bends) if b.time <= start), 0)
    after = next((b.pitch for b in reversed(bends) if b.time <= end), 0)
    result = [b for b in bends if not start <= b.time <= end]
    result.append(pretty_midi.PitchBend(wheel(before + amount), start))
    result.extend(pretty_midi.PitchBend(wheel(b.pitch + amount), b.time) for b in bends if start < b.time < end)
    result.append(pretty_midi.PitchBend(wheel(after), end))
    return sorted(result, key=lambda b: b.time)
