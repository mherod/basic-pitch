"""Find soft strokes that repeat through the drums but are missing from the transcription.

A brush or a shaker can be too quiet to count as an attack. But it repeats one waveform, high above the
rest of the kit. A few strokes that sound alone teach that waveform, and a matched filter then finds its
copies under louder hits. Nothing here assumes a beat. A bar without strokes stays without them, and every
fourth stroke that sounds alone is kept out of the waveform, so that it can test the result.
"""

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pretty_midi
from scipy import signal

from basic_pitch.performance_strikes import RATE

KEYS = {70: "Maracas", 69: "Cabasa", 82: "Shaker", 44: "Pedal hat", 42: "Closed hat"}
_HOP = RATE // 100
_AIR = slice(5, 7)  # The bands of ``kit_check.band_levels`` above 5.1 kHz.
_BODY = slice(1, 5)
_HIGH = 7500  # Snares and claps leave little above this.
_FEWEST = 12
_BEFORE = 0.046  # How far a clip reaches back from the peak of its stroke, in seconds.
_CLIP = 0.116
_LENGTH = 31  # A stroke is over after this many frames.
_STEP = 64  # 2 ms.


class NoStrokes(ValueError):
    """The drums have no soft stroke that repeats and that the performance lacks."""


@dataclass(frozen=True)
class Stroke:
    """A copy of the waveform. ``level`` is its amplitude above 7.5 kHz, and ``match`` is 1 for an exact copy."""

    time: float
    level: float
    match: float


@dataclass(frozen=True)
class SoftStrokes:
    """The strokes that a part lacks, the times of those held out, and of clear copies that the part has."""

    strokes: Tuple[Stroke, ...]
    held_out: Tuple[float, ...]
    covered: Tuple[float, ...]
    report: Dict[str, Any]


@dataclass(frozen=True)
class _Copy:
    at: int
    gain: float
    match: float


def _high(wave: np.ndarray, edge: int = _HIGH) -> np.ndarray:
    filters = signal.butter(4, edge, btype="highpass", fs=RATE, output="sos")
    return np.asarray(signal.sosfiltfilt(filters, wave), dtype=np.float32)


def _air(levels: np.ndarray, bands: slice = _AIR) -> np.ndarray:
    return np.asarray(np.linalg.norm(levels[:, bands], axis=1))


def find_alone(heard: np.ndarray, played: np.ndarray) -> np.ndarray:
    """Return the frames where a high sound rises out of quiet and the part has none.

    Both are the band levels every 10 ms, of the drum stem and of its part, at one loudness. Raise
    ``NoStrokes`` if that happens too rarely.
    """
    air, body, old = _air(heard), _air(heard, _BODY), _air(played)
    top = float(np.quantile(air, 0.995)) if len(air) else 0.0
    if top < 1e-6:
        raise NoStrokes("Nothing sounds above the kit")
    peaks = signal.find_peaks(air, distance=14, height=0.024 * top, prominence=0.019 * top)[0]
    found = [
        p
        for p in peaks
        if 22 < p < len(air) - 40
        and air[p] > 5 * max(body[p], old[p], 1e-5)
        and np.median(air[p - 16 : p - 4]) < 0.3 * air[p]
        and np.median(air[p + 10 : p + 20]) < 0.45 * air[p]
    ]
    if len(found) < _FEWEST:
        raise NoStrokes("Too few high strokes sound alone and are missing")
    return np.array(found, dtype=int)


def _closest(high: np.ndarray, clip: np.ndarray, at: int, slack: int) -> _Copy:
    first = max(0, at - slack)
    around = high[first : at + len(clip) + slack]
    if len(around) < len(clip):
        return _Copy(at, 0.0, 0.0)
    dot = signal.correlate(around, clip, mode="valid", method="fft")
    best = int(np.argmax(dot))
    found, own = around[best : best + len(clip)], float(clip @ clip) + 1e-12
    return _Copy(first + best, float(dot[best]) / own, float(dot[best] / np.sqrt(own * float(found @ found) + 1e-20)))


def _families(high: np.ndarray, frames: np.ndarray) -> List[List[_Copy]]:
    """Group the strokes that share a waveform. The accents of a brush can alternate between two."""
    starts = frames * _HOP - round(_BEFORE * RATE)
    size = round(_CLIP * RATE)

    def some(count: int) -> np.ndarray:
        return np.asarray(starts[np.linspace(0, len(starts) - 1, min(len(starts), count), dtype=int)])

    clips = [high[at : at + size] for at in some(21)]
    votes = [np.median([_closest(high, clip, at, round(0.012 * RATE)).match for at in some(51)]) for clip in clips]
    if max(votes) < 0.48:
        raise NoStrokes("The high strokes do not share a waveform")
    lined = [_closest(high, clips[int(np.argmax(votes))], at, round(0.014 * RATE)) for at in starts]
    clean = [copy for copy in lined if copy.match > 0.62 and 0.3 < copy.gain < 2.6]
    if len(clean) < _FEWEST:
        raise NoStrokes("Too few high strokes share a waveform")
    shapes = np.stack([high[copy.at : copy.at + size] for copy in clean])
    shapes /= np.linalg.norm(shapes, axis=1, keepdims=True) + 1e-12
    centres = np.stack([shapes[0], shapes[int(np.argmin(shapes @ shapes[0]))]])
    labels = np.zeros(len(clean), dtype=int)
    for _ in range(5):
        labels = np.argmax(shapes @ centres.T, axis=1)
        if np.bincount(labels, minlength=2).min() < _FEWEST // 2:
            break
        centres = np.stack([shapes[labels == k].mean(axis=0) for k in (0, 1)])
        centres /= np.linalg.norm(centres, axis=1, keepdims=True)
    if np.bincount(labels, minlength=2).min() < _FEWEST // 2 or centres[0] @ centres[1] > 0.986:
        labels[:] = 0
    return [[copy for copy, label in zip(clean, labels) if label == k] for k in sorted(set(labels))]


def _scan(high: np.ndarray, clip: np.ndarray) -> List[_Copy]:
    """Return every place in the take that resembles the clip, also under louder sounds."""
    own = float(clip @ clip)
    found: List[_Copy] = []
    width = 6 * RATE
    for first in range(0, len(high) - len(clip) + 1, width):
        part = high[first : first + width + len(clip) - 1]
        gains = signal.oaconvolve(part, clip[::-1], mode="valid") / own
        for at in signal.find_peaks(np.r_[-1, gains, -1], height=0.17, distance=round(0.085 * RATE))[0] - 1:
            here, gain = part[at : at + len(clip)], float(gains[at])
            match = gain * float(np.sqrt(own / max(float(here @ here), 1e-16)))
            if match >= 0.16 and gain <= 2 and (match >= 0.38 or 0.46 < gain < 1.5):
                found.append(_Copy(first + int(at), gain, match))
    return found


def _onset(clip: np.ndarray) -> int:
    """Return the sample where the stroke in a clip begins."""
    level = np.sqrt(np.mean(clip[: len(clip) // _STEP * _STEP].reshape(-1, _STEP) ** 2, axis=1))
    return int(np.flatnonzero(level > 0.2 * level.max())[0]) * _STEP


def find_soft_strokes(audio: np.ndarray, frames: np.ndarray, heard: np.ndarray, played: np.ndarray) -> SoftStrokes:
    """Find copies of a soft stroke in mono audio at 32 kHz, which is the drum stem or the whole recording.

    ``frames`` come from ``find_alone``, and so do the levels. Raise ``NoStrokes`` without strong evidence.
    """
    high = _high(audio)
    families = _families(high, frames[frames * _HOP + RATE < len(high)])
    air, old = _air(heard), _air(played)
    size = round(_CLIP * RATE)
    found: List[Tuple[_Copy, Stroke]] = []
    held: List[float] = []
    covered: List[float] = []
    for family in families:
        pool = [copy for i, copy in enumerate(family) if i % 4]
        usual = float(np.median([copy.gain for copy in pool]))
        clip = np.median(np.stack([high[c.at : c.at + size] * usual / c.gain for c in pool]), axis=0)
        onset, level = _onset(clip), float(np.sqrt(np.mean(clip**2)))
        held += [(copy.at + onset) / RATE for copy in family[::4]]
        for copy in _scan(high, clip):
            peak = round(copy.at / _HOP + _BEFORE * 100)
            near = slice(max(0, peak - 3), peak + 5)
            if peak + 8 >= len(old):
                continue
            stroke = Stroke((copy.at + onset) / RATE, copy.gain * level, copy.match)
            if old[near].max() <= 0.45 * air[near].max():
                found.append((copy, stroke))
            elif copy.match > 0.7:
                covered.append(stroke.time)
    kept: List[Tuple[_Copy, Stroke]] = []
    for copy, stroke in sorted(found, key=lambda pair: pair[0].at):
        if kept and copy.at - kept[-1][0].at < 0.1 * RATE:
            if copy.match > kept[-1][0].match:
                kept[-1] = (copy, stroke)
        else:
            kept.append((copy, stroke))
    if len(kept) < _FEWEST:
        raise NoStrokes("Too few strokes repeat")
    gaps = np.diff([copy.at for copy, _ in kept]) / RATE
    usual = float(np.median(gaps))
    steady = np.r_[False, np.abs(gaps - usual) < 0.012, False]
    # A weak match counts only if a stroke beside it confirms the pulse there.
    strokes = tuple(s for i, (c, s) in enumerate(kept) if c.match > 0.53 or steady[i] or steady[i + 1])
    if len(strokes) < _FEWEST:
        raise NoStrokes("The strokes are too uncertain")
    report = {
        "strokes": len(strokes),
        "alone": len(frames),
        "waveforms": len(families),
        "similarity": round(float(np.median([stroke.match for stroke in strokes])), 4),
        "phrases": phrases([stroke.time for stroke in strokes]),
    }
    return SoftStrokes(strokes, tuple(held), tuple(covered), report)


def find_key(found: SoftStrokes, part: pretty_midi.Instrument) -> Optional[int]:
    """Return the key on which the part already plays some of the strokes, so that the others can sound the same."""
    near = Counter(
        note.pitch
        for note in part.notes
        if note.pitch in KEYS and found.covered and np.min(np.abs(np.array(found.covered) - note.start)) < 0.03
    )
    key, count = next(iter(near.most_common(1)), (0, 0))
    return key if count >= max(3, 0.1 * len(found.strokes)) else None


def search_both(
    stem: np.ndarray, song: np.ndarray, frames: np.ndarray, heard: np.ndarray, played: np.ndarray
) -> Tuple[SoftStrokes, np.ndarray]:
    """Search the drum stem and the recording. Return the better strokes and the audio that they came from.

    Separation can remove soft strokes that sound under other instruments. So take those in the recording
    if they confirm the ones in the stem and there are no fewer.
    """
    found: List[Tuple[SoftStrokes, np.ndarray]] = []
    reasons: List[NoStrokes] = []
    for audio in (stem, song):
        try:
            found.append((find_soft_strokes(audio, frames, heard, played), audio))
        except NoStrokes as why:
            reasons.append(why)
    if not found:
        raise reasons[0]
    first, last = found[0][0], found[-1][0]
    times = np.array([stroke.time for stroke in last.strokes])
    shared = np.mean([np.min(np.abs(times - stroke.time)) < 0.012 for stroke in first.strokes])
    better = len(last.strokes) >= len(first.strokes) and shared > 0.9 and last.report["similarity"] > 0.72
    return found[-1] if better else found[0]


def phrases(times: Sequence[float]) -> List[List[float]]:
    """Return the start, end and number of strokes of each passage without a longer rest."""
    if len(times) < 2:
        return [[round(time, 3), round(time, 3), 1] for time in times]
    gaps = np.diff(times)
    groups = np.split(np.array(times), np.flatnonzero(gaps > 2.7 * np.median(gaps)) + 1)
    return [[round(float(group[0]), 3), round(float(group[-1]), 3), len(group)] for group in groups]


def _profile(wave: np.ndarray, times: Sequence[float]) -> np.ndarray:
    """Return the usual level above 5.1 kHz around the strokes, every 2 ms from 40 ms before to 160 ms after."""
    high = _high(wave, 5100)
    before, size = round(0.04 * RATE), round(0.2 * RATE) // _STEP * _STEP
    firsts = [round(time * RATE) - before for time in times]
    rows = [high[at : at + size] for at in firsts if at >= 0 and at + size <= len(high)]
    return np.asarray(np.median([np.sqrt(np.mean(row.reshape(-1, _STEP) ** 2, axis=1)) for row in rows], axis=0))


def play_strokes(
    strokes: Sequence[Stroke],
    part: pretty_midi.Instrument,
    key: int,
    gain: float,
    target: np.ndarray,
    hear: Callable[[pretty_midi.Instrument], np.ndarray],
) -> pretty_midi.Instrument:
    """Add the strokes to a drum part on one key, at their own times and levels.

    ``target`` is the drum stem, and ``gain`` is the level of the part beside it.
    """
    track = deepcopy(part)
    track.notes = [pretty_midi.Note(100, key, stroke.time, stroke.time + 0.12) for stroke in strokes]
    clear = sorted(strokes, key=lambda stroke: -stroke.match)[:200]
    ours, theirs = (_profile(wave, [stroke.time for stroke in clear]) for wave in (hear(track), target))
    if not np.any(ours > 1e-7):
        return part
    # The sample can take longer to speak than the stroke. Line up the rise, not the first sample.
    dot = signal.correlate(theirs - theirs.mean(), ours - ours.mean(), mode="full")
    lags = np.arange(-len(ours) + 1, len(theirs)) * _STEP / RATE
    dot[np.abs(lags) > 0.03] = -np.inf
    late = float(lags[int(np.argmax(dot))])
    level = float(np.median([stroke.level for stroke in clear]))
    loud = gain * float(np.sqrt(np.sum(theirs**2) / np.sum(ours**2)))
    result = deepcopy(part)
    for stroke in strokes:
        velocity = int(np.clip(round(100 * np.sqrt(loud * stroke.level / level)), 1, 127))
        start = max(0.0, stroke.time + late)
        result.notes.append(pretty_midi.Note(velocity, key, start, start + 0.12))
    _end_at_next(result.notes, key)
    return result


def _end_at_next(notes: List[pretty_midi.Note], key: int) -> None:
    notes.sort(key=lambda note: (note.start, note.pitch))
    own = [note for note in notes if note.pitch == key]
    for note, after in zip(own, own[1:]):
        note.end = max(note.start + 0.004, min(note.end, after.start - 0.0015))


def compare_detail(found: SoftStrokes, heard: np.ndarray, played: np.ndarray) -> Dict[str, float]:
    """Measure only what sounds above 5 kHz: at the strokes, at those held out, and in the rests between phrases."""
    size = min(len(heard), len(played))
    masks = {name: np.zeros(size, dtype=bool) for name in ("strokes", "held_out")}
    for name, times in (("strokes", [s.time for s in found.strokes]), ("held_out", found.held_out)):
        for time in times:
            masks[name][round(time * 100) : round(time * 100) + _LENGTH] = True
    masks["rests"] = ~masks["strokes"]
    first, last = (round(found.strokes[i].time * 100) for i in (0, -1))
    masks["rests"][:first] = masks["rests"][last + _LENGTH :] = False
    result = {}
    for name, mask in masks.items():
        a, b = heard[:size][mask][:, _AIR], played[:size][mask][:, _AIR]
        result[name] = (
            round(float(np.linalg.norm(a - b) / max(float(np.linalg.norm(a)), 1e-9)), 4) if mask.any() else 0.0
        )
    here = 0
    air, ours = _air(heard[:size]), _air(played[:size])
    for stroke in found.strokes:
        at = round(stroke.time * 100)
        a, b = air[at : at + 19], ours[at : at + 19]
        if len(a) and a.max() > 1e-6:
            here += abs(int(a.argmax()) - int(b.argmax())) <= 2 and 0.45 < b.max() / a.max() < 2.2
    result["heard"] = int(here)
    return result


def detail_objection(old: Dict[str, float], new: Dict[str, float]) -> Optional[str]:
    """Say why the strokes are not an improvement, or return None."""
    if new["heard"] <= old["heard"]:
        return "No more of the soft strokes can be heard"
    for name, told in (("strokes", "at the soft strokes"), ("held_out", "at the strokes that were held out")):
        if new[name] >= old[name]:
            return f"No closer {told}"
    if new["rests"] > old["rests"] + 0.01:
        return "Further from the stem between the strokes"
    return None
