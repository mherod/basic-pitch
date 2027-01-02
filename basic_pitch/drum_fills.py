"""Play every copy of a returning drum fill alike, each as loud as it really is.

A fill can come back alone after the beat has stopped, quieter or duller each time. A detector
then hears a different set of hits in each copy. Find short drum passages with silence around
them, match them whatever their level, and let the copies vote on the hits. A copy plays a hit
only if the recording gains energy there, and as strongly as its own level says.
"""

from copy import deepcopy
from typing import List, NamedTuple, Tuple

import numpy as np
import pretty_midi
from scipy import ndimage

from basic_pitch.performance_strikes import _EVERY, _EVIDENCE, _HOP, RATE, _bands, _decibels, _family

_FRAME = _HOP / RATE
_QUIET = 36.0  # This far below the loud hits, the drums are silent.
_CLEAR = 15.0  # A copy that is not much quieter than the beat is good evidence for the others.
_REST = 1.5
_JOIN = 0.5
_LONGEST = 4.0
_LAG = 20  # 100 ms.
_ALIKE = 0.75
_COPIES = 3
_NEAR = 0.045
_SOFTEST = 10


class _Copy(NamedTuple):
    first: int  # Frame where the fill starts, lined up with the other copies.
    clear: bool


def _passages(level: np.ndarray) -> List[Tuple[int, int]]:
    """Find short sounding spans with silence on both sides, in frames."""
    sounding = np.flatnonzero(level > np.percentile(level, 95) - _QUIET)
    if not sounding.size:
        return []
    breaks = np.flatnonzero(np.diff(sounding) * _FRAME > _JOIN)
    starts = sounding[np.concatenate([[0], breaks + 1])]
    stops = sounding[np.concatenate([breaks, [len(sounding) - 1]])] + 1
    result = []
    for i, (start, stop) in enumerate(zip(starts, stops)):
        before = start - stops[i - 1] if i else start
        after = starts[i + 1] - stop if i + 1 < len(starts) else len(level) - stop
        if min(before, after) * _FRAME >= _REST and 0.2 <= (stop - start) * _FRAME <= _LONGEST:
            result.append((int(start), int(stop)))
    return result


def _similarity(a: np.ndarray, b: np.ndarray) -> Tuple[float, int]:
    """Compare two clips at every small lag. Return the best match and how much later b is."""
    inner = a[:, _LAG:-_LAG].ravel()
    scores = [
        float(np.corrcoef(inner, b[:, _LAG + lag : b.shape[1] - _LAG + lag].ravel())[0, 1])
        for lag in range(-_LAG, _LAG + 1)
    ]
    best = int(np.nanargmax(scores))
    return scores[best], best - _LAG


def find_fills(power: np.ndarray) -> List[List[_Copy]]:
    """Group matching passages. Power is one row per band, with a frame every 5 ms."""
    level = _decibels(ndimage.uniform_filter1d(power.sum(axis=0), 5))
    spans = _passages(level)
    if len(spans) < _COPIES:
        return []
    padded = np.pad(power, ((0, 0), (2 * _LAG, round(_LONGEST / _FRAME) + 2 * _LAG)), constant_values=1e-10)
    clips = []
    for start, stop in spans:
        clip = _decibels(padded[:, start : start + round(_LONGEST / _FRAME) + 2 * _LAG])
        clips.append(np.maximum(clip - clip.max(), -40))
    width = max(stop - start for start, stop in spans) + 4 * _LAG
    clips = [clip[:, :width] for clip in clips]
    pairs = {(i, j): _similarity(clips[i], clips[j]) for i in range(len(spans)) for j in range(i + 1, len(spans))}
    peaks = [float(level[start:stop].max()) for start, stop in spans]
    loud = float(np.percentile(level[level > level.max() - _QUIET], 90))
    waiting, result = set(range(len(spans))), []
    while waiting:
        # Start from the loudest copy, and follow the fade from one copy to the next.
        group = [max(waiting, key=lambda i: peaks[i])]
        lags = {group[0]: 0}
        waiting -= set(group)
        for i in group:
            for j in sorted(waiting):
                score, lag = pairs[min(i, j), max(i, j)]
                if score >= _ALIKE:
                    lags[j] = lags[i] + (lag if i < j else -lag)
                    group.append(j)
            waiting -= set(group)
        copies = [_Copy(spans[i][0] + lags[i], peaks[i] >= loud - _CLEAR) for i in sorted(group)]
        if len(group) >= _COPIES and sum(copy.clear for copy in copies) >= 2:
            result.append(copies)
    return result


def _strength(power: np.ndarray, time: float, key: int) -> Tuple[float, float]:
    """Return how loud a sound's own bands become near a time, and how much they gain, in dB."""
    bands = list(_EVIDENCE.get(key, _EVERY))
    at = round(time / _FRAME)
    clip = _decibels(power[bands, max(0, at - 8) : at + 10])
    if not clip.size:
        return -100.0, 0.0
    band = int(np.argmax(clip.max(axis=1)))
    peak = int(np.argmax(clip[band]))
    return float(clip[band].max()), float(clip[band].max() - clip[band][: peak + 1].min())


def match_fills(part: pretty_midi.Instrument, audio: np.ndarray) -> pretty_midi.Instrument:
    """Return the part with matching hits in every copy of a fill that plays alone.

    Audio is the drum stem in mono at 32 kHz. Nothing outside those passages changes. Return
    the original part if there are none.
    """
    if not part.is_drum or not part.notes or audio.ndim != 1 or np.max(np.abs(audio), initial=0) < 1e-4:
        return part
    power = _bands(audio)
    fills = find_fills(power)
    if not fills:
        return part
    result = deepcopy(part)
    for copies in fills:
        _agree(result, power, copies)
    result.notes.sort(key=lambda n: (n.start, n.pitch))
    return result


def _agree(part: pretty_midi.Instrument, power: np.ndarray, copies: List[_Copy]) -> None:
    """Rewrite each copy with the hits that the copies share."""
    level = power.sum(axis=0) > 10 ** ((np.percentile(_decibels(power.sum(axis=0)), 95) - _QUIET) / 10)
    held: List[List[pretty_midi.Note]] = []
    for copy in copies:
        # The passage lasts until the next rest.
        stop = copy.first
        while stop < len(level) and level[stop : stop + round(_JOIN / _FRAME)].any():
            stop += 1
        start, end = copy.first * _FRAME - 0.06, stop * _FRAME + 0.06
        held.append([n for n in part.notes if start <= n.start < end])
    hits = sorted(
        ((_family(n.pitch), n.start - copy.first * _FRAME, n, i) for i, copy in enumerate(copies) for n in held[i]),
        key=lambda hit: (hit[0], hit[1]),
    )
    events: List[List[Tuple[int, float, pretty_midi.Note, int]]] = []
    for hit in hits:
        last = events[-1] if events else []
        if last and last[-1][0] == hit[0] and hit[1] - last[-1][1] <= 0.03 and hit[1] - last[0][1] <= 0.06:
            last.append(hit)
        else:
            events.append([hit])
    clear = {i for i, copy in enumerate(copies) if copy.clear}
    # Clear copies keep every hit that was heard in them. Rebuild a faint one from what the clear ones share.
    kept = [note for i in clear for note in held[i]]
    for event in events:
        key = event[0][0]
        owners = {hit[3]: hit[2] for hit in event if hit[3] in clear}
        rivals = [e for e in events if (e[0][0], key) in ((42, 46), (46, 42)) and abs(e[0][1] - event[0][1]) < _NEAR]
        if len(owners) < 0.5 * len(clear) or any(len(e) > len(event) for e in rivals):
            continue  # One hat is either open or closed.
        offset = float(np.median([hit[1] for hit in event]))
        models = list(owners.values())
        usual = float(np.median([_strength(power, n.start, key)[0] for n in models]))
        velocity = float(np.median([n.velocity for n in models]))
        pitches = [n.pitch for n in models]
        pitch = max(sorted(set(pitches)), key=pitches.count)
        length = float(np.median([n.end - n.start for n in models]))
        alike = (42, 46) if key in (42, 46) else (key,)
        for i, copy in enumerate(copies):
            time = max(0.0, copy.first * _FRAME + offset)
            if i in clear and any(_family(n.pitch) in alike and abs(n.start - time) < 0.07 for n in held[i]):
                continue
            loud, gained = _strength(power, time, key)
            strength = velocity * 10 ** ((loud - usual) / 40)
            if gained >= 6 and strength >= _SOFTEST:
                kept.append(pretty_midi.Note(int(min(127, round(strength))), pitch, time, time + length))
    gone = {id(note) for notes in held for note in notes}
    part.notes = [note for note in part.notes if id(note) not in gone] + kept
