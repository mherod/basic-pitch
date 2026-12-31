"""Compare every drum strike with the others that sound like it, and settle what each one plays.

A detector judges each strike alone, so the same sample can be a kick in one bar and a kick
with a clap in the next. Here each strike has a fingerprint: how much it adds in ten bands over
its first 100 ms, whatever its level. Strikes with close fingerprints vote on their labels, so
a quiet repeat of a fill can learn from the loud ones and still keep its own level.

Only the sound decides. No bar length or pattern is assumed. Each function changes one thing
and returns a new part, so that every change can be tested alone.
"""

from copy import deepcopy
from dataclasses import dataclass
from typing import Dict, List, Sequence, Set, Tuple

import numpy as np
import pretty_midi
from scipy import ndimage, signal

RATE = 32000
_HOP = 160  # 5 ms.
_EDGES = (28, 65, 130, 240, 420, 800, 1550, 2800, 5000, 8000, 12000)
_FRAMES = 20
_TOGETHER = 0.03
_FLOOR = 30.0  # Quieter than this below a strike's own peak, a band does not describe it.
_NEIGHBOURS = 10
_FEWEST = 4
_CLOSE = 4.5
_FAINT = 40.0
_RENEWED = 12.0  # A kick that is struck again adds this much to the low bands, in dB.

_GROUPS = ((35, 36), (38, 40), (39,), (42, 44), (46,))
_FAMILIES = {key: group[0] for group in _GROUPS for key in group}
# The bands that show each sound. One must gain energy before that sound can be added.
_EVIDENCE = {35: (0, 1), 38: (3, 4, 5, 6), 39: (5, 6, 7), 42: (8, 9), 46: (8, 9)}
_EVERY = tuple(range(len(_EDGES) - 1))
# Where to look for the moment each sound begins, in Hz.
_CLICKS = {35: (28, 200), 38: (300, 5000), 39: (800, 5000)}
_BRIGHT = (5000, 12000)
_STEP = 64  # 2 ms.


@dataclass(frozen=True)
class Strike:
    """An attack in the recording, and the notes that already play it."""

    time: float
    notes: Tuple[pretty_midi.Note, ...]


def _family(pitch: int) -> int:
    return _FAMILIES.get(pitch, pitch)


def _decibels(power: np.ndarray) -> np.ndarray:
    return np.asarray(10 * np.log10(np.maximum(power, 1e-10)))


def _bands(wave: np.ndarray) -> np.ndarray:
    """Return the power of each band every 5 ms, as (band, frame)."""
    count = max(1, len(wave) // _HOP)
    wave = np.pad(wave[: count * _HOP], (0, max(0, count * _HOP - len(wave))))
    result = np.empty((len(_EDGES) - 1, count))
    for i, band in enumerate(zip(_EDGES, _EDGES[1:])):
        filtered = signal.sosfilt(signal.butter(2, band, btype="bandpass", fs=RATE, output="sos"), wave)
        result[i] = np.mean(filtered.reshape(-1, _HOP) ** 2, axis=1)
    return result


def _attacks(power: np.ndarray) -> np.ndarray:
    """Find frames where several bands gain energy together, or one gains a lot."""
    level = _decibels(ndimage.uniform_filter1d(power, 2, axis=1))
    level = np.maximum(level, np.percentile(level, 99.5, axis=1, keepdims=True) - 45)
    rise = np.zeros_like(level)
    rise[:, 2:-2] = np.maximum(0, level[:, 4:] - level[:, :-4])
    total = np.sort(rise, axis=0)[-3:].mean(axis=0)
    peaks = signal.find_peaks(total, height=8, distance=8, prominence=5)[0]
    return np.asarray(peaks[peaks < level.shape[1] - 4])


def find_attacks(audio: np.ndarray) -> List[float]:
    """List the times of attacks in a mono drum stem at 32 kHz."""
    return [float(frame * _HOP / RATE) for frame in _attacks(_bands(audio))]


def _strikes(part: pretty_midi.Instrument, power: np.ndarray) -> List[Strike]:
    """Join the notes that start together, and add attacks that have none."""
    clusters: List[List[pretty_midi.Note]] = []
    for note in sorted(part.notes, key=lambda n: (n.start, n.pitch)):
        if clusters and note.start - clusters[-1][0].start < _TOGETHER:
            clusters[-1].append(note)
        else:
            clusters.append([note])
    result = [Strike(cluster[0].start, tuple(cluster)) for cluster in clusters]
    starts = np.array([note.start for note in part.notes])
    for frame in _attacks(power):
        time = frame * _HOP / RATE
        if not starts.size or np.min(np.abs(starts - time)) > 0.045:
            result.append(Strike(time, ()))
    return sorted(result, key=lambda strike: strike.time)


def _fingerprints(power: np.ndarray, strikes: Sequence[Strike]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return each strike's shape in dB, the level it adds in each band, and its true first frame."""
    lead = 12
    padded = np.pad(power, ((0, 0), (lead, _FRAMES + 8)), constant_values=1e-10)
    broad = _decibels(padded).mean(axis=0)
    shapes, levels, firsts = [], [], []
    for strike in strikes:
        guess = min(power.shape[1] - 1, round(strike.time * RATE / _HOP)) + lead
        # A detector's frame can be 15 ms from the attack. Line every strike up on its steepest rise.
        steps = broad[guess - 3 : guess + 6] - broad[guess - 5 : guess + 4]
        first = guess - 3 + int(np.argmax(steps))
        before = padded[:, first - 5 : first - 2].mean(axis=1, keepdims=True)
        added = np.maximum(padded[:, first - 1 : first - 1 + _FRAMES] - before, 1e-10)
        added = added.reshape(len(added), _FRAMES // 2, 2).mean(axis=2)
        shape = _decibels(added)
        shapes.append(np.maximum(shape - shape.max(), -_FLOOR))
        levels.append(_decibels(added[:, :5].mean(axis=1)))
        firsts.append(first - lead)
    return np.array(shapes), np.array(levels), np.array(firsts)


def _distances(shapes: np.ndarray) -> np.ndarray:
    """Return the typical difference between each pair of fingerprints in dB."""
    flat = shapes.reshape(len(shapes), -1).astype(np.float32)
    square = np.sum(flat**2, axis=1)
    gap = np.maximum(0, square[:, None] + square[None] - 2 * flat @ flat.T)
    result = np.sqrt(gap / flat.shape[1])
    np.fill_diagonal(result, np.inf)
    return np.asarray(result)


def _usable(part: pretty_midi.Instrument, audio: np.ndarray) -> bool:
    return bool(part.is_drum and len(part.notes) >= 12 and audio.ndim == 1 and np.max(np.abs(audio), initial=0) > 1e-4)


def match_strikes(part: pretty_midi.Instrument, audio: np.ndarray) -> pretty_midi.Instrument:
    """Return the part with labels and missing sounds settled by similar strikes.

    Audio is the drum stem in mono at 32 kHz. A label stays unless few of the similar strikes
    have it. A sound is added only if most of them have it and its own bands gain energy here.
    Notes that stay keep their time and strength.
    """
    if not _usable(part, audio):
        return part
    power = _bands(audio)
    strikes = _strikes(part, power)
    shapes, levels, firsts = _fingerprints(power, strikes)
    distance = _distances(shapes)
    distance[:, [not strike.notes for strike in strikes]] = np.inf
    families = [{_family(n.pitch): n for n in strike.notes} for strike in strikes]
    order = np.argsort(distance, axis=1)[:, :_NEIGHBOURS]
    loudest = float(np.percentile(levels.max(axis=1), 95))
    result = deepcopy(part)
    result.notes = []
    for i, strike in enumerate(strikes):
        close = [int(j) for j in order[i] if distance[i, j] <= _CLOSE]
        have = families[i]
        if len(close) < _FEWEST:
            result.notes += deepcopy(list(strike.notes))
            continue
        votes: Dict[int, List[int]] = {}
        for j in close:
            for key in families[j]:
                votes.setdefault(key, []).append(j)
        share = {key: len(who) / len(close) for key, who in votes.items()}
        chosen = _elect(have, votes, share, levels, i) if levels[i].max() >= loudest - _FAINT else set(have)
        result.notes += [deepcopy(n) for n in strike.notes if _family(n.pitch) in chosen]
        for key in sorted(chosen - set(have)):
            models = [families[j][key] for j in votes[key]]
            late = float(np.median([n.start - firsts[j] * _HOP / RATE for n, j in zip(models, votes[key])]))
            start = max(0.0, firsts[i] * _HOP / RATE + float(np.clip(late, -0.015, 0.025)))
            if have:
                start = float(np.clip(start, strike.time - 0.01, strike.time + _TOGETHER))
            pitches = [n.pitch for n in models]
            pitch = max(sorted(set(pitches)), key=pitches.count)
            bands = list(_EVIDENCE.get(key, _EVERY))
            gap = levels[i][bands].max() - np.median([levels[j][bands].max() for j in votes[key]])
            velocity = float(np.median([n.velocity for n in models])) * 10 ** (gap / 40)
            length = float(np.median([n.end - n.start for n in models]))
            result.notes.append(pretty_midi.Note(int(np.clip(velocity, 12, 120)), pitch, start, start + length))
    result.notes.sort(key=lambda n: (n.start, n.pitch))
    return result


def _elect(
    have: Dict[int, pretty_midi.Note],
    votes: Dict[int, List[int]],
    share: Dict[int, float],
    levels: np.ndarray,
    i: int,
) -> Set[int]:
    """Choose the sounds of one strike from the votes and from its own bands."""
    chosen = {key for key in have if share.get(key, 0) >= 0.25}
    for key, amount in share.items():
        if key in have or amount < (0.6 if have else 0.7):
            continue
        bands = list(_EVIDENCE.get(key, _EVERY))
        usual = np.median([levels[j][bands].max() - levels[j].max() for j in votes[key]])
        if levels[i][bands].max() - levels[i].max() >= usual - 6:
            chosen.add(key)
    # One hat is either open or closed.
    if {42, 46} <= chosen:
        chosen.discard(min((42, 46), key=lambda key: (share.get(key, 0), key in have)))
    if not chosen and have:
        chosen = {max(have, key=lambda key: share.get(key, 0))}
    return chosen


def settle_kicks(part: pretty_midi.Instrument, audio: np.ndarray) -> pretty_midi.Instrument:
    """Return the part with a kick wherever the low band is struck, and nowhere else.

    A long kick ripples as it fades, and a snare or a hat can land on such a ripple. Neither is a
    new kick. A kick can also hide under a snare that starts with it. The clear kicks of the same
    part show how loud a hidden one must be.
    """
    if not _usable(part, audio):
        return part
    power = _bands(audio)
    strikes = [strike for strike in _strikes(part, power) if strike.notes]
    shapes, _, firsts = _fingerprints(power, strikes)
    bands = [_decibels(power[low:high].sum(axis=0)) for low, high in ((0, 2), (2, 5), (5, 10))]

    def rises(first: int) -> List[float]:
        before, after = slice(max(0, first - 5), max(1, first - 1)), slice(first, first + 8)
        return [float(band[after].max() - np.median(band[before])) for band in bands]

    found = [(s, rises(first), float(bands[0][first : first + 10].max())) for s, first in zip(strikes, firsts)]
    clear = [
        (level, note)
        for strike, rise, level in found
        for note in strike.notes
        if _family(note.pitch) == 35 and rise[0] > _RENEWED
    ]
    if len(clear) < _FEWEST:
        return part
    usual = float(np.median([level for level, _ in clear]))
    pitches = [note.pitch for _, note in clear]
    pitch = max(sorted(set(pitches)), key=pitches.count)
    velocity = float(np.median([note.velocity for _, note in clear]))
    length = float(np.median([note.end - note.start for _, note in clear]))
    result = deepcopy(part)
    result.notes = []
    others = [i for i, strike in enumerate(strikes) if all(_family(note.pitch) != 35 for note in strike.notes)]
    for i, (strike, (low, mid, high), level) in enumerate(found):
        rest = [note for note in strike.notes if _family(note.pitch) != 35]
        if len(rest) == len(strike.notes):
            result.notes += deepcopy(rest)
            if low > _RENEWED and level > usual - 8:
                strength = int(np.clip(velocity * 10 ** ((level - usual) / 40), 12, 120))
                result.notes.append(pretty_midi.Note(strength, pitch, strike.time, strike.time + length))
        elif low >= 4 or (level > usual - 6 and max(mid, high) >= 5):
            # If the low band was already full, another band has to show the attack.
            result.notes += deepcopy(list(strike.notes))
        elif rest or max(mid, high) < 10 or not others:
            result.notes += deepcopy(rest)
        else:
            # Something was struck, but it was not the kick. It is what it sounds most like.
            alike = min(others, key=lambda j: float(np.mean((shapes[j] - shapes[i]) ** 2)))
            for note in strikes[alike].notes:
                other = deepcopy(strike.notes[0])
                other.pitch = note.pitch
                result.notes.append(other)
    result.notes.sort(key=lambda n: (n.start, n.pitch))
    return result


def split_strikes(part: pretty_midi.Instrument, audio: np.ndarray) -> pretty_midi.Instrument:
    """Return the part with a hat on each lone kick that is as bright as the hats that play alone.

    A detector that names one sound per attack loses a hat under a kick. The click of a kick is
    over in 10 ms, so compare only the bright sound that follows it.
    """
    if not _usable(part, audio):
        return part
    power = _bands(audio)[8:].mean(axis=0)
    strikes = [(strike, {_family(n.pitch) for n in strike.notes}) for strike in _strikes(part, power[None])]

    def brightness(strike: Strike) -> float:
        at = round(strike.time * RATE / _HOP)
        before, after = power[max(0, at - 5) : max(1, at - 2)], power[at + 2 : at + 10]
        return float(_decibels(np.mean(after) - np.mean(before))) if len(after) else -100.0

    hats = [(brightness(strike), strike.notes[0]) for strike, keys in strikes if keys == {42}]
    if len(hats) < _FEWEST:
        return part
    usual = float(np.median([level for level, _ in hats]))
    velocity = float(np.median([note.velocity for _, note in hats]))
    length = float(np.median([note.end - note.start for _, note in hats]))
    result = deepcopy(part)
    for strike, keys in strikes:
        level = brightness(strike) if keys == {35} else -100.0
        if level >= usual - 3:
            strength = int(np.clip(velocity * 10 ** ((level - usual) / 40), 12, 120))
            result.notes.append(pretty_midi.Note(strength, 42, strike.time, strike.time + length))
    result.notes.sort(key=lambda n: (n.start, n.pitch))
    return result


def scale_strikes(part: pretty_midi.Instrument, audio: np.ndarray) -> pretty_midi.Instrument:
    """Return the part with each fading or faint strike as strong as its own bands show.

    A detector's strength hardly follows a long fade. Compare each strike's level with the usual
    one for its sound, and correct the velocity where they clearly differ. Leave out a strike
    that adds nothing of its own, such as a leak from another stem.
    """
    if not _usable(part, audio):
        return part
    strikes = [Strike(note.start, (note,)) for note in part.notes]
    levels = _fingerprints(_bands(audio), strikes)[1]
    groups: Dict[int, List[int]] = {}
    for i, note in enumerate(part.notes):
        groups.setdefault(_family(note.pitch), []).append(i)
    result = deepcopy(part)
    silent: Set[int] = set()
    for key, members in groups.items():
        found = levels[members][:, list(_EVIDENCE.get(key, _EVERY))].max(axis=1)
        usual = float(np.median([part.notes[i].velocity for i in members]))
        centre = float(np.median(found))
        for i, level in zip(members, found):
            # A synth's level follows the square of velocity.
            wanted = usual * 10 ** ((level - centre) / 40)
            step = 40 * float(np.log10(wanted / part.notes[i].velocity))
            if level < centre - _FAINT:
                silent.add(i)
            elif abs(step) > 9:
                result.notes[i].velocity = int(np.clip(round(wanted), 12, 127))
    result.notes = [note for i, note in enumerate(result.notes) if i not in silent]
    return result


def _rises(wave: np.ndarray, band: Tuple[int, int]) -> np.ndarray:
    """Return how fast one band gains energy every 2 ms, in dB."""
    count = len(wave) // _STEP
    sound = signal.sosfiltfilt(signal.butter(2, band, btype="bandpass", fs=RATE, output="sos"), wave)
    level = _decibels(ndimage.uniform_filter1d(np.mean(sound[: count * _STEP].reshape(-1, _STEP) ** 2, axis=1), 2))
    rise = np.zeros(count)
    rise[2:-2] = np.maximum(0, level[4:] - level[:-4])
    return rise


def align_strikes(part: pretty_midi.Instrument, audio: np.ndarray, played: np.ndarray) -> pretty_midi.Instrument:
    """Return the part with each sound beginning when it begins in the recording.

    Played is a render of the part at 32 kHz. Look for each attack in the bands of its own
    sound, so that a hat keeps its natural distance from a kick. Move only what has a clear
    attack in both, by up to 30 ms.
    """
    if not _usable(part, audio) or not np.any(played):
        return part
    bands = {_CLICKS.get(_family(note.pitch), _BRIGHT) for note in part.notes}
    curves = {band: (_rises(audio, band), _rises(played, band)) for band in bands}
    result = deepcopy(part)
    for note in result.notes:
        at = round(note.start * RATE / _STEP)
        found = []
        for curve in curves[_CLICKS.get(_family(note.pitch), _BRIGHT)]:
            window = curve[max(0, at - 15) : at + 18]
            if at >= 15 and len(window) == 33 and window.max() > 6:
                found.append(int(np.argmax(window)))
        if len(found) == 2 and abs(found[1] - found[0]) <= 15:
            shift = (found[0] - found[1]) * _STEP / RATE
            length = note.end - note.start
            note.start = max(0.0, note.start + shift)
            note.end = note.start + length
    result.notes.sort(key=lambda n: (n.start, n.pitch))
    return result


def tally(before: pretty_midi.Instrument, after: pretty_midi.Instrument) -> Dict[str, int]:
    """Count the notes that a change removed, added and moved or struck differently."""

    def missing(a: pretty_midi.Instrument, b: pretty_midi.Instrument) -> int:
        times = {p: np.array([n.start for n in b.notes if n.pitch == p]) for p in {n.pitch for n in b.notes}}
        return sum(n.pitch not in times or bool(np.min(np.abs(times[n.pitch] - n.start)) > 0.03) for n in a.notes)

    old = {(n.pitch, n.start, n.velocity) for n in before.notes}
    removed, added = missing(before, after), missing(after, before)
    changed = sum((n.pitch, n.start, n.velocity) not in old for n in after.notes)
    return {"removed": removed, "added": added, "changed": max(0, changed - added)}
