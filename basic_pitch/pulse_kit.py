"""Rebuild programmed drums around a kick that repeats one waveform.

A loud kick hides what sounds with it, and its click can pass for a snare. A programmed kick is the
same sample each time, so its copies line up and can be taken out of the stem. The rest of the kit is
then easier to hear and to name.

Without strong evidence this would invent a beat. The low hits must keep to the song's pulse, share a
waveform and leave little behind when they are taken out. Otherwise ``NoPulse`` says what is missing. The
pulse only decides whether to try. Each hit keeps its own time and level, and a rest stays empty.
"""

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pretty_midi
from scipy import ndimage, signal
from scipy.cluster.hierarchy import fcluster, linkage

from basic_pitch import soundfont as sf2
from basic_pitch.performance_strikes import RATE, Strike, _attacks, _bands, _decibels, _distances, _fingerprints
from basic_pitch.source_kit import _onset

_STEP = 64  # 2 ms.
_LOW = (28, 112)
_SHAPE = (25, 850)  # Claps and hats stay out of the band that lines kicks up.
_COARSE = 4000
_SLACK = 0.019  # How far apart two copies can sit from where their level crosses the line, in seconds.
_WINDOW = 0.2
_FEWEST = 20
_FAMILY = 5
_SAME = 0.8
_LEVEL_GAP = 1.85  # Kicks on both sides of a gap in level this wide can be other samples, in dB.
_STEADY = 0.8
_NEAR = 0.028
_CLOSE = 4.5
_LONGEST = 0.43
_LAYERS = 39
_KICK, _DULL_KICK = 36, 35
_KICKS = (_KICK, _DULL_KICK)
_NAMES = {
    35: "Dull kick",
    36: "Kick",
    37: "Side stick",
    38: "Snare",
    39: "Clap",
    42: "Closed hat",
    45: "Low tom",
    46: "Open hat",
    49: "Crash",
    70: "Shaker",
}


class NoPulse(ValueError):
    """The stem has no programmed kick that can be taken out of it."""


@dataclass(frozen=True)
class Hit:
    """One sound alone. Its attack comes ``lead`` seconds into the wave."""

    time: float
    key: int
    wave: np.ndarray
    lead: float
    family: int = 0

    @property
    def level(self) -> float:
        """The level of the first 80 ms, as an amplitude."""
        first = round(self.lead * RATE)
        return float(np.sqrt(np.mean(np.square(self.wave[first : first + round(0.08 * RATE)])) + 1e-16))

    @property
    def peak(self) -> float:
        return float(np.abs(self.wave).max())


@dataclass(frozen=True)
class PulseKit:
    hits: Tuple[Hit, ...]
    report: Dict[str, Any]


@dataclass(frozen=True)
class _Copy:
    """Where one kick sits in the stem, and how loud and how exact a copy of its template it is."""

    at: int
    gain: float
    match: float


def _filter(wave: np.ndarray, edges: Any, kind: str = "bandpass") -> np.ndarray:
    return np.asarray(signal.sosfiltfilt(signal.butter(3, edges, btype=kind, fs=RATE, output="sos"), wave))


def _rms(wave: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(wave)) + 1e-16)) if len(wave) else 1e-8


def _ease(wave: np.ndarray, rise: float, fall: float) -> np.ndarray:
    """Remove the click from both ends of a clip."""
    result = np.array(wave, dtype=float)
    for end, seconds in ((result, rise), (result[::-1], fall)):
        count = min(len(wave) // 2, round(seconds * RATE))
        end[:count] *= np.sin(np.linspace(0, np.pi / 2, count)) ** 2
    return result


def _low_hits(audio: np.ndarray) -> np.ndarray:
    """Return the sample where each low sound rises out of near silence."""
    low = _filter(audio, _LOW)
    count = len(low) // _STEP
    level = np.sqrt(ndimage.gaussian_filter1d(np.mean(low[: count * _STEP].reshape(-1, _STEP) ** 2, axis=1), 2))
    top = float(np.percentile(level, 99.5)) if count else 0.0
    if top < 1e-4:
        return np.zeros(0, dtype=int)
    found: List[int] = []
    for at in np.flatnonzero(np.diff((level > 0.19 * top).astype(int)) == 1) + 1:
        if at < 32 or found and at - found[-1] < 0.125 * RATE / _STEP:
            continue
        peak = float(level[at : at + 54].max())
        if peak > 0.23 * top and level[at - 32 : at - 2].min() < 0.25 * peak:
            found.append(int(at))
    return np.asarray(np.array(found, dtype=int) * _STEP)


def _likeness(shape: np.ndarray, places: np.ndarray) -> np.ndarray:
    """Return how well each pair of low hits matches at its best lag."""
    step = RATE // _COARSE
    coarse = signal.resample_poly(shape, 1, step)
    size, slack = round(_WINDOW * _COARSE), round(_SLACK * _COARSE)
    padded = np.pad(coarse, (slack, size + slack)).astype(np.float32)
    lags = np.arange(-slack, slack + 1)
    first = places // step + slack
    clips = padded[first[:, None] + np.arange(size)]
    clips /= np.linalg.norm(clips, axis=1, keepdims=True) + 1e-9
    best = np.zeros((len(places), len(places)), dtype=np.float32)
    for lag in lags:
        other = padded[first[:, None] + lag + np.arange(size)]
        other = other / (np.linalg.norm(other, axis=1, keepdims=True) + 1e-9)
        best = np.maximum(best, clips @ other.T)
    return np.asarray(np.maximum(best, best.T))


def _families(levels: np.ndarray, alike: np.ndarray) -> List[np.ndarray]:
    """Group kicks that share a waveform and a range of levels. Put the largest family first."""
    order = np.argsort(levels)
    groups = np.split(order, np.flatnonzero(np.diff(levels[order]) > _LEVEL_GAP) + 1)
    found: List[List[int]] = []
    for group in groups:
        left = [int(i) for i in group]
        while len(left) >= _FAMILY:
            shared = alike[np.ix_(left, left)]
            centre = int(np.argmax((shared > _SAME).sum(axis=1) + 0.5 * np.median(shared, axis=1)))
            same = [i for i, match in zip(left, shared[centre]) if match > _SAME]
            if len(same) < _FAMILY:
                break
            found.append(same)
            left = [i for i in left if i not in set(same)]
    # A kick under a loud clap matches less well. It belongs to the family that it is closest to.
    members = {i for family in found for i in family}
    homes = [list(family) for family in found]
    for i in range(len(levels)) if found else ():
        if i not in members:
            matches = [float(np.median(alike[i, family])) for family in found]
            if max(matches) > 0.6:
                homes[int(np.argmax(matches))].append(i)
    return [np.array(sorted(home)) for home in sorted(homes, key=len, reverse=True)]


def _find(shape: np.ndarray, template: np.ndarray, near: int) -> _Copy:
    slack = round(_SLACK * RATE)
    first = max(0, near - slack)
    around = shape[first : near + slack + len(template)]
    if len(around) < len(template):
        return _Copy(near, 0.0, 0.0)
    dot = signal.correlate(around, template, mode="valid", method="fft")
    best = int(np.argmax(dot))
    own = float(template @ template) + 1e-12
    clip = around[best : best + len(template)]
    return _Copy(first + best, float(dot[best]) / own, float(dot[best]) / np.sqrt(own * float(clip @ clip) + 1e-12))


def _template(
    audio: np.ndarray, shape: np.ndarray, bright: np.ndarray, places: np.ndarray, size: int
) -> Optional[Tuple[np.ndarray, List[_Copy], int]]:
    """Return one kick without the sounds around it, where its copies are and when it starts.

    Return None if it hardly ever sounds alone.
    """
    early, lead = round(0.009 * RATE), round(0.05 * RATE)
    extra = [_rms(bright[max(0, at - early) : at + round(0.07 * RATE)]) / _rms(shape[at : at + lead]) for at in places]
    clean = np.argsort(extra)[: max(4, round(0.4 * len(places)))]
    model = places[clean[len(clean) // 2]]
    if model < lead:
        model = places[clean[-1]]
    window = shape[model - lead : model - lead + round(_WINDOW * RATE)]
    copies = [_find(shape, window, int(at) - lead) for at in places]
    examples = [
        audio[copy.at : copy.at + size] / copy.gain
        for copy in (copies[i] for i in clean)
        if copy.match > 0.86 and copy.gain > 0.1 and copy.at + size <= len(audio)
    ]
    if len(examples) < 3:
        return None
    # Whatever sounds with only some of the kicks drops out of the median.
    usual = np.median(np.stack(examples), axis=0)
    body = _filter(usual, 185, "lowpass")
    fade = np.clip((0.112 * RATE - (np.arange(size) - lead)) / (0.051 * RATE), 0, 1)
    wave = body + (usual - body) * fade
    steps = np.sqrt(ndimage.gaussian_filter1d(np.mean(wave[: size // 32 * 32].reshape(-1, 32) ** 2, axis=1), 1.5))
    return wave, copies, int(np.flatnonzero(steps > 0.046 * steps.max())[0]) * 32


def _take_out_kicks(audio: np.ndarray, places: np.ndarray) -> Tuple[List[Hit], np.ndarray, Dict[str, Any]]:
    """Line up the copies of each kick and subtract them. Return the kicks and what is left of the stem."""
    shape, low, bright = _filter(audio, _SHAPE), _filter(audio, _LOW), _filter(audio, (1600, 11000))
    span = round(0.14 * RATE)
    levels = 20 * np.log10([_rms(low[at : at + span]) for at in places])
    alike = _likeness(shape, places)
    size = round(min(_LONGEST, 0.87 * float(np.median(np.diff(places))) / RATE) * RATE)
    early = round(0.005 * RATE)
    rest = np.array(audio, dtype=float)
    hits: List[Hit] = []
    matches: List[float] = []
    clicks: List[float] = []
    alone = set(range(len(places)))
    for family in _families(levels, alike):
        found = _template(audio, shape, bright, places[family], size)
        if found is None:
            continue
        wave, copies, start = found
        begin = max(0, start - early)
        wave = _ease(wave[begin:], 0.0015, 0.03)
        clicks.append(20 * np.log10(_rms(_filter(wave, (1600, 11000))) / _rms(_filter(wave, _LOW))))
        # The main kick is the usual bass drum. A clearly duller one gets the other key.
        key = _KICK if clicks[-1] > clicks[0] - 6 else _DULL_KICK
        for index, copy in zip(family, copies):
            at = copy.at + begin
            if at < 0 or copy.gain < 0.05 or copy.match < 0.5:
                continue
            count = min(len(rest) - at, len(wave))
            rest[at : at + count] -= copy.gain * wave[:count]
            hits.append(Hit((at + start - begin) / RATE, key, copy.gain * wave, (start - begin) / RATE, len(clicks)))
            matches.append(copy.match)
            alone.discard(int(index))
    if len(alone) > 0.1 * len(places):
        raise NoPulse("Too few of the low hits share a waveform")
    # A kick unlike any other keeps its own low body. What sounds above it stays with the other hits.
    deep = _filter(audio, 185, "lowpass")
    for index in alone:
        at = max(0, int(places[index]) - early)
        after = places[places > places[index]]
        stop = min(at + size, int(after[0]) - early) if len(after) else at + size
        wave = _ease(deep[at:stop], 0.0015, 0.03)
        rest[at:stop] -= wave
        hits.append(Hit(places[index] / RATE, _DULL_KICK, wave, (places[index] - at) / RATE, -int(index) - 1))
    after = _filter(rest, _LOW)
    taken = np.median([_rms(after[at : at + span]) / _rms(low[at : at + span]) for at in places])
    if taken > 0.35:
        raise NoPulse("The kick does not come out of the stem")
    report = {
        "kicks": len(hits),
        "kick_sounds": len(clicks),
        "single_kicks": len(alone),
        "similarity": round(float(np.median(matches)), 4),
        "left_behind_db": round(20 * float(np.log10(taken)), 1),
    }
    return sorted(hits, key=lambda hit: hit.time), rest, report


def _name(levels: np.ndarray, shape: np.ndarray, held: float) -> int:
    """Name a sound from the level that it adds in each band and how that fades. ``held`` is its length."""
    body, crack, air = float(levels[2:4].max()), float(levels[4:7].max()), float(levels[7:].max())
    curves = [10 * np.log10(np.mean(10 ** (shape[bands] / 10), axis=0)) for bands in (slice(5, 8), slice(8, 10))]
    short, ringing = (float(curve[:3].max() - curve[7:].mean()) for curve in curves)
    if body > max(crack, air) + 9:
        return 45
    if body > max(crack, air) - 6 and crack > air - 6:
        return 38
    if crack > air - 3:
        return 37 if short > 20 else 39
    if held > 0.5:
        return 49
    if ringing < 10:
        return 46
    # A shaker takes a moment to reach its peak.
    return 70 if curves[1][:5].max() - curves[1][0] > 4 else 42


def _other_hits(audio: np.ndarray, rest: np.ndarray, kicks: Sequence[Hit]) -> List[Hit]:
    """Find what is left once the kicks are gone. Hits that sound alike share one name."""
    upper = _filter(rest, 145, "highpass")
    power = _bands(upper)
    strikes = [Strike(float(frame * 160 / RATE), ()) for frame in _attacks(power)]
    if not strikes:
        return []
    shapes, levels, firsts = _fingerprints(power, strikes)
    whole = _fingerprints(_bands(audio), strikes)[1]
    loudest = float(np.percentile(levels[:, 2:].max(axis=1), 98.5))
    times = np.array([kick.time for kick in kicks])
    kept = []
    for i, first in enumerate(firsts):
        band = 2 + int(np.argmax(levels[i, 2:]))
        near = np.min(np.abs(times - first * 160 / RATE)) < _NEAR
        # A kick never comes out perfectly. What is mostly gone was a part of it.
        leftover = near and levels[i, band] < whole[i, band] - 6
        if not leftover and levels[i, band] > loudest - 36:
            kept.append(i)
    if not kept:
        return []
    places = [_onset(upper, RATE, float(firsts[i] * 160 / RATE)) for i in kept]
    steps = np.sqrt(ndimage.gaussian_filter1d(np.mean(upper[: len(upper) // 32 * 32].reshape(-1, 32) ** 2, axis=1), 1))
    waves, held = [], []
    for place, after in zip(places, [*places[1:], len(upper)]):
        stop = max(place + round(0.015 * RATE), min(after - round(0.005 * RATE), place + round(1.4 * RATE)))
        level = steps[place // 32 : stop // 32]
        heard = np.flatnonzero(level > 0.011 * level.max()) if len(level) else np.zeros(0, dtype=int)
        loud = np.flatnonzero(level > 0.1 * level.max()) if len(level) else heard
        stop = min(stop, place + 32 * (int(heard[-1]) + 8)) if len(heard) else stop
        waves.append(_ease(upper[place:stop], 0.0007, 0.0015))
        held.append(float(loud[-1]) * 32 / RATE if len(loud) else 0.0)
    groups = _alike(shapes[kept])
    keys = np.zeros(len(kept), dtype=int)
    for group in np.unique(groups):
        same = np.flatnonzero(groups == group)
        rows = [kept[j] for j in same]
        keys[same] = _name(
            np.median(levels[rows], axis=0), np.median(shapes[rows], axis=0), float(np.median(np.array(held)[same]))
        )
    lead = 0.002
    return [
        Hit(place / RATE + lead, int(key), wave, lead) for place, key, wave in zip(places, keys, waves) if np.any(wave)
    ]


def _alike(shapes: np.ndarray) -> np.ndarray:
    """Number the groups of hits with about the same shape."""
    if len(shapes) < 2:
        return np.zeros(len(shapes), dtype=int)
    distances = _distances(shapes)
    pairs = distances[np.triu_indices(len(shapes), 1)]
    return np.asarray(fcluster(linkage(pairs, "average"), _CLOSE, "distance"))


def find_pulse_kit(audio: np.ndarray, beats: Callable[[np.ndarray], np.ndarray]) -> PulseKit:
    """Take a mono drum stem at 32 kHz apart into single sounds.

    ``beats`` turns seconds into beats of the song's tempo map. Raise ``NoPulse`` if the stem has no
    programmed kick.
    """
    places = _low_hits(audio)
    if len(places) < _FEWEST:
        raise NoPulse("Too few low hits rise out of silence")
    at = beats(places / RATE)
    pulse = max(float(abs(np.mean(np.exp(2j * np.pi * parts * at)))) for parts in (1, 2, 4))
    if pulse < _STEADY:
        raise NoPulse("The low hits do not keep to the beat")
    kicks, rest, report = _take_out_kicks(audio, places)
    others = _other_hits(audio, rest, kicks)
    hits = sorted([*kicks, *others], key=lambda hit: (hit.time, hit.key))
    counts = {name: sum(hit.key == key for hit in hits) for key, name in _NAMES.items()}
    report.update(pulse=round(pulse, 3), sounds={name: count for name, count in counts.items() if count})
    return PulseKit(tuple(hits), report)


def beat_clock(midi: pretty_midi.PrettyMIDI) -> Callable[[np.ndarray], np.ndarray]:
    """Return a function that turns seconds into beats of a performance's tempo map."""
    return lambda times: np.array([midi.time_to_tick(float(time)) for time in times]) / midi.resolution


def measure_delay(kit: PulseKit, audio: np.ndarray, played: np.ndarray) -> float:
    """Return how long after its notes a player speaks, in seconds, from a render of the sampled part."""
    theirs, ours = _filter(audio, _SHAPE), _filter(played, _SHAPE)
    lags = []
    for hit in kit.hits:
        at = round(hit.time * RATE)
        clip = theirs[at : at + round(0.12 * RATE)]
        if hit.key in _KICKS and len(clip) > 0:
            copy = _find(ours, clip, at)
            if copy.match > 0.7:
                lags.append(copy.at - at)
    return float(np.median(lags)) / RATE if len(lags) >= 4 else 0.0


def write_part(hits: Sequence[Hit], like: pretty_midi.Instrument) -> pretty_midi.Instrument:
    """Write the hits as General MIDI percussion with the name, kit and controls of another part."""
    part = pretty_midi.Instrument(like.program, is_drum=True, name=like.name)
    part.control_changes = list(like.control_changes)
    usual = {key: np.percentile([h.level for h in hits if h.key == key], 90) for key in {h.key for h in hits}}
    for hit in hits:
        velocity = int(np.clip(round(100 * np.sqrt(hit.level / usual[hit.key])), 12, 127))
        part.notes.append(pretty_midi.Note(velocity, hit.key, hit.time, hit.time + 0.3))
    _end_at_next(part.notes)
    return part


def _end_at_next(notes: Sequence[pretty_midi.Note]) -> None:
    """End each note before the next one on its key."""
    last: Dict[int, pretty_midi.Note] = {}
    for note in sorted(notes, key=lambda n: n.start):
        if note.pitch in last:
            last[note.pitch].end = max(last[note.pitch].start + 0.004, min(last[note.pitch].end, note.start - 0.0015))
        last[note.pitch] = note


def _layers(hits: Sequence[Hit]) -> List[List[int]]:
    """Group the hits on one key that a single sample can play."""
    if hits[0].key in _KICKS:
        # Each family has one waveform. Keep its dynamics in steps of half a dB.
        steps = [(hit.family, round(40 * np.log10(hit.level))) for hit in hits]
        return [[i for i, own in enumerate(steps) if own == step] for step in sorted(set(steps))]
    count = int(np.clip(round(1.4 * np.sqrt(len(hits))), 3, _LAYERS))
    if len(hits) <= count:
        return [[i] for i in range(len(hits))]
    size = round(0.12 * RATE)
    clips = np.concatenate([np.pad(hit.wave[:size], (0, max(0, size - len(hit.wave)))) for hit in hits])
    shapes = _decibels(_bands(clips)).reshape(10, len(hits), -1, 3).mean(axis=3).transpose(1, 0, 2)
    flat = np.maximum(shapes, shapes.max() - 50).reshape(len(hits), -1)
    groups = fcluster(linkage(flat, "ward"), count, "maxclust")
    return [[int(i) for i in np.flatnonzero(groups == group)] for group in np.unique(groups)]


def build_pulse_kit(
    kit: PulseKit, like: pretty_midi.Instrument
) -> Tuple[sf2.Preset, pretty_midi.Instrument, Dict[str, int]]:
    """Sample a few hits of each sound, and write the part that plays them.

    A sound keeps a layer for each clear difference in tone or level. A note's velocity selects its
    layer. Return the preset, the part and the number of layers by sound.
    """
    part = pretty_midi.Instrument(like.program, is_drum=True, name=like.name)
    part.control_changes = list(like.control_changes)
    clips: List[Tuple[int, int, int, np.ndarray]] = []
    counts: Dict[str, int] = {}
    loudest = max(hit.peak for hit in kit.hits)
    for key in sorted({hit.key for hit in kit.hits}):
        hits = [hit for hit in kit.hits if hit.key == key]
        layers = []
        for group in _layers(hits):
            # The usual hit stands for the others, unless the next sound cut it short.
            level = np.array([hits[i].level for i in group])
            length = np.array([len(hits[i].wave) for i in group])
            odd = np.abs(np.log(level / np.median(level))) + np.maximum(0, np.median(length) - length) / RATE * 10
            layers.append((hits[group[int(np.argmin(odd))]], group))
        layers.sort(key=lambda layer: layer[0].peak)
        counts[_NAMES[key]] = len(layers)
        for (sample, group), (low, high) in zip(layers, _velocities([sample.peak for sample, _ in layers], loudest)):
            # Players scale level by velocity squared. Compensate, so each layer keeps its recorded level.
            clips.append((key, low, high, sample.wave * (127 / high) ** 2))
            for i in group:
                start = max(0.0, hits[i].time - sample.lead)
                heard = min(len(sample.wave), len(hits[i].wave) + round(0.004 * RATE)) / RATE
                part.notes.append(pretty_midi.Note(high, key, start, start + heard))
    part.notes.sort(key=lambda note: (note.start, note.pitch))
    _end_at_next(part.notes)
    scale = 0.95 / max(float(np.abs(wave).max()) for *_, wave in clips)
    release = {sf2.RELEASE: sf2.timecents(0.008)}
    zones = [
        sf2.Zone(
            np.pad(wave * scale, (0, max(0, 64 - len(wave)))), RATE, key, (key, key), (low, high), generators=release
        )
        for key, low, high, wave in clips
    ]
    return sf2.Preset("Layered hits", 128, like.program, zones), part, counts


def _velocities(peaks: Sequence[float], loudest: float) -> List[Tuple[int, int]]:
    """Give each layer a range of velocities that ends at its own, from soft to loud.

    Every velocity follows the peak of its sample beside the loudest in the kit. So no soft layer needs
    more gain than the loudest one, which would leave the whole kit quiet.
    """
    wanted = np.clip(np.ceil(127 * np.sqrt(np.array(peaks) / loudest)), 10, 127).astype(int)
    for i in range(1, len(wanted)):
        wanted[i] = max(wanted[i], wanted[i - 1] + 1)
    wanted = np.minimum(wanted, 127 - np.arange(len(wanted))[::-1])
    lows = [1, *(int(value) + 1 for value in wanted[:-1])]
    return [(low, int(high)) for low, high in zip(lows, wanted)]
