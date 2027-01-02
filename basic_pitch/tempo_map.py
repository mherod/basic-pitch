"""Fit the tempo to the drum attacks of a whole song, and follow a lasting change of tempo.

A beat tracker reports one tempo, rounded to its analysis frame. A spliced or partly re-recorded
song can hold two steady tempos, and one number then drifts away from the beat. Every decision here
needs support from the attacks themselves, and a steady song keeps the tempo it had.
"""

from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import pretty_midi
from scipy import ndimage, signal

from basic_pitch.tempo_review import review_tempo

_RATE = 11025
_HOP = 44
_WINDOW, _STEP = 24.0, 6.0
_HARMONICS = (1, 2, 4)
_REACH = 0.055
_SUPPORT = 0.38
_SHORTEST = 24.0
_BRIDGE = 4
_LAG_RATE = 5512


class Section(NamedTuple):
    """A steady tempo from this beat and time until the next section."""

    beat: float
    start: float
    bpm: float


class Repeat(NamedTuple):
    """One stem matches itself this many seconds later."""

    lag: float
    match: float
    seconds: float
    first: float
    gain_db: Tuple[float, float]


def _attacks(audio: np.ndarray, rate: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return the time and strength of each frame in which the spectrum grows."""
    divisor = int(np.gcd(rate, _RATE))
    low = signal.resample_poly(audio, _RATE // divisor, rate // divisor)
    _, times, spectrum = signal.stft(low, _RATE, nperseg=352, noverlap=352 - _HOP)
    growth = np.maximum(0, np.diff(np.abs(spectrum) ** 0.65, axis=1, prepend=0)).sum(axis=0)
    growth = ndimage.gaussian_filter1d(growth, 1)
    growth = np.maximum(0, growth - 1.1 * ndimage.uniform_filter1d(growth, 501))
    peak = float(growth.max()) if len(growth) else 0.0
    heard = growth > 0.02 * peak
    if peak < 1e-6:
        return np.empty(0), np.empty(0)
    return times[heard], growth[heard] / peak


def _support(times: np.ndarray, strength: np.ndarray, tempos: np.ndarray) -> np.ndarray:
    """Measure how well beats, half beats and quarter beats at each tempo line up with the attacks."""
    if len(times) < 24:
        return np.zeros(len(tempos))
    weights = strength / strength.sum()
    turns = 2j * np.pi * (times - times[0]) / 60
    total = np.zeros(len(tempos))
    for i, tempo in enumerate(tempos):
        total[i] = sum(abs(np.dot(weights, np.exp(turns * tempo * h))) for h in _HARMONICS)
    return total / len(_HARMONICS)


def _slices(times: np.ndarray, length: float) -> List[Tuple[float, slice]]:
    """Cut the attacks into overlapping windows. Leave out those with too few attacks to judge."""
    found = []
    for start in np.arange(0, max(_STEP, times[-1] - 0.7 * length), _STEP):
        a, b = np.searchsorted(times, [start, start + length])
        if b - a >= 24:
            found.append((start + length / 2, slice(int(a), int(b))))
    return found


def _path(scores: np.ndarray, change: float) -> np.ndarray:
    """Choose one tempo for each window. Every change of tempo must pay for itself."""
    total = scores[0].copy()
    back = np.zeros(scores.shape, dtype=int)
    for i in range(1, len(scores)):
        best = int(total.argmax())
        stay = total >= total[best] - change
        back[i] = np.where(stay, np.arange(len(total)), best)
        total = np.where(stay, total, total[best] - change) + scores[i]
    route = np.empty(len(scores), dtype=int)
    route[-1] = total.argmax()
    for i in range(len(scores) - 1, 0, -1):
        route[i - 1] = back[i, route[i]]
    return route


def _profile(times: np.ndarray, strength: np.ndarray, start: float, bpm: float) -> np.ndarray:
    """Fold the attacks into one beat of 96 steps."""
    phase = np.mod((times - start) * bpm / 60, 1)
    counts = np.bincount((phase * 96).astype(int) % 96, weights=strength, minlength=96)
    smooth = ndimage.gaussian_filter1d(counts, 1.5, mode="wrap")
    return np.asarray(smooth / (np.linalg.norm(smooth) + 1e-12))


def _join(times: np.ndarray, strength: np.ndarray, first: Section, bpm: float, near: float) -> Optional[List[Section]]:
    """Find where the second tempo takes over, and keep its beats at the same distance from the grid.

    One bar in between takes up the part of a beat by which a splice moved the music.
    """
    margin = _WINDOW / 2
    early = (times >= first.start) & (times < near - margin)
    late = times >= near + margin
    if early.sum() < 24 or late.sum() < 24:
        return None
    old = _profile(times[early], strength[early], first.start, first.bpm)
    new = _profile(times[late], strength[late], 0.0, bpm)
    shift = int(np.argmax([np.dot(np.roll(old, k), new) for k in range(96)])) / 96
    # Each attack votes for the grid on which it falls where such attacks usually fall.
    close = np.flatnonzero((times >= near - 1.5 * margin) & (times < near + 1.5 * margin))
    if not len(close):
        return None
    here = times[close]
    votes = strength[close] * (
        old[(np.mod((here - first.start) * first.bpm / 60, 1) * 96).astype(int) % 96]
        - new[(np.mod(here * bpm / 60, 1) * 96).astype(int) % 96]
    )
    turn = float(here[int(np.argmax(np.cumsum(votes)))])
    beats = max(1.0, np.floor((turn - first.start) * first.bpm / 60))
    leave = first.start + beats * 60 / first.bpm
    target = leave + _BRIDGE * 60 / bpm
    enter = (np.round(target * bpm / 60 - shift) + shift) * 60 / bpm
    bridge = Section(first.beat + beats, leave, _BRIDGE * 60 / (enter - leave))
    if abs(bridge.bpm / bpm - 1) < 0.002 and beats % 1 == 0 and shift == 0:
        # The bar in between plays at the new tempo as well, so the change comes before it.
        return [Section(bridge.beat, leave, bpm)]
    return [bridge, Section(bridge.beat + _BRIDGE, enter, bpm)]


def beats_at(sections: Sequence[Section], times: np.ndarray) -> np.ndarray:
    """Return the position of each time in beats."""
    index = np.clip(np.searchsorted([s.start for s in sections], times, side="right") - 1, 0, None)
    beat, start, bpm = (np.array(column)[index] for column in zip(*sections))
    return np.asarray(beat + (np.asarray(times) - start) * bpm / 60)


def _coherence(times: np.ndarray, strength: np.ndarray, sections: Sequence[Section]) -> float:
    """Measure how well one grid holds from the first attack to the last."""
    beats = beats_at(sections, times)
    weights = strength / strength.sum()
    return float(np.mean([abs(np.dot(weights, np.exp(2j * np.pi * h * beats))) for h in _HARMONICS]))


def follow_tempo(audio: np.ndarray, rate: int, bpm: float) -> Tuple[List[Section], Dict[str, Any]]:
    """Return the steady sections of a song, with the evidence for them.

    The result holds the given tempo alone unless the attacks support another one clearly better.
    Half and double time are outside the search, because the attacks fit those equally well.
    """
    kept = [Section(0.0, 0.0, bpm)]
    report: Dict[str, Any] = {"given_bpm": bpm, "sections": 1}
    if not 40 <= bpm <= 240 or len(audio) < 16 * rate:
        return kept, {**report, "reason": "The song is too short to check"}
    times, strength = _attacks(audio, rate)
    if len(times) < 48:
        return kept, {**report, "reason": "There are too few drum attacks to check"}
    tempos = bpm * np.exp(np.arange(-_REACH, _REACH, 0.0004))
    windows = _slices(times, _WINDOW)
    if len(windows) < 2:
        return kept, {**report, "reason": "The song is too short to check"}
    scores = np.array([_support(times[part], strength[part], tempos) for _, part in windows])
    route = _path(scores, 0.45)
    given = float(np.median(scores[:, int(np.argmin(np.abs(tempos - bpm)))]))
    found = float(np.median(scores[np.arange(len(scores)), route]))
    report.update(given_support=round(given, 3), support=round(found, 3))
    if found < _SUPPORT:
        return kept, {**report, "reason": "The drum attacks do not share a steady pulse"}

    edges = [0, *(np.flatnonzero(np.diff(route)) + 1).tolist(), len(route)]
    groups = [(a, b) for a, b in zip(edges, edges[1:]) if windows[b - 1][0] - windows[a][0] >= _SHORTEST]
    if not groups:
        return kept, {**report, "reason": "The tempo never stays the same for long"}

    def fine(a: int, b: int) -> Tuple[float, float]:
        """Refine a tempo on long windows. A small error grows with their length."""
        # The first and last window beside a change can reach across it.
        start = windows[a][0] - (_WINDOW / 2 if a == 0 else 0)
        stop = windows[b - 1][0] + (_WINDOW / 2 if b == len(windows) else 0)
        inside = (times >= start) & (times < stop)
        near = tempos[route[a]] * np.exp(np.arange(-0.0032, 0.0032, 0.00004))
        clips = [part for _, part in _slices(times[inside], min(3 * _WINDOW, stop - start))]
        total = np.sum([_support(times[inside][part], strength[inside][part], near) for part in clips], axis=0)
        return float(near[int(np.argmax(total))]), stop - start

    # A window that spans the change belongs to neither side.
    fitted = [(*fine(a, b), a, b) for a, b in groups]
    main = max(fitted, key=lambda item: item[1])[0]
    steady = found < given + 0.06 or abs(main / bpm - 1) < 0.0005
    single = kept if steady else [Section(0.0, 0.0, round(main, 3))]
    sections = [Section(0.0, 0.0, round(fitted[0][0], 3))]
    for (_, _, _, stop), (tempo, _, begin, _) in zip(fitted, fitted[1:]):
        if abs(tempo / sections[-1].bpm - 1) < 0.002:
            continue
        near = (windows[stop - 1][0] + windows[begin][0]) / 2
        joined = _join(times, strength, sections[-1], round(tempo, 3), near)
        if joined is None:
            break
        sections.extend(joined)
    one, several = _coherence(times, strength, single), _coherence(times, strength, sections)
    report.update(whole_song=round(one, 3))
    if len(sections) > 1 and several >= one + 0.05:
        report.update(sections=len(fitted), whole_song_with_changes=round(several, 3))
        return sections, {**report, "reason": "The song holds more than one steady tempo"}
    if single is kept:
        return kept, {**report, "reason": "The drum attacks agree with the tempo"}
    return single, {**report, "reason": "The drum attacks fit this tempo better"}


def main_tempo(sections: Sequence[Section], seconds: float) -> float:
    """Return the tempo that lasts longest."""
    ends = [*(section.start for section in sections[1:]), max(seconds, sections[-1].start)]
    return max(zip(sections, ends), key=lambda item: item[1] - item[0].start)[0].bpm


def rescale(sections: Sequence[Section], old: float, new: float) -> List[Section]:
    """Follow a later correction of the main tempo to half, double or a slightly different value."""
    if len(sections) == 1:
        return [Section(0.0, 0.0, new)]
    ratio = 2.0 ** round(np.log2(new / old))
    return [Section(s.beat * ratio, s.start, round(s.bpm * ratio, 3)) for s in sections]


def set_tempo_map(midi: pretty_midi.PrettyMIDI, sections: Sequence[Section]) -> None:
    """Give the MIDI file these tempos. PrettyMIDI keeps notes in seconds, so none of them moves."""
    scales = []
    for section in sections:
        tick = round(section.beat * midi.resolution)
        scales.append((tick, 60.0 / (section.bpm * midi.resolution)))
    midi._tick_scales = scales
    midi._update_tick_to_time(scales[-1][0] + 1)


def find_repeats(audio: np.ndarray, rate: int, count: int = 4) -> List[Repeat]:
    """List the times after which one stem matches its own waveform.

    Every stem gets lags of its own. A singer who repeats a verse a few milliseconds late must not
    move to the lag of the drums. The gain shows a repeat that fades in or out.
    """
    divisor = int(np.gcd(rate, _LAG_RATE))
    low = signal.resample_poly(audio, _LAG_RATE // divisor, rate // divisor)
    low = signal.sosfilt(signal.butter(2, 85, fs=_LAG_RATE, btype="highpass", output="sos"), low)
    if len(low) < 8 * _LAG_RATE or np.max(np.abs(low)) < 1e-5:
        return []
    # Compress the peaks so that a few loud hits cannot decide the match.
    low = np.sign(low) * np.abs(low) ** 0.64
    size = len(low)
    corr = signal.correlate(low, low, "full", method="fft")[size - 1 :]
    corr = corr / corr[0]
    begin = round(1.35 * _LAG_RATE)
    peaks = signal.find_peaks(corr[begin : size - 4 * _LAG_RATE], height=0.026, distance=round(0.18 * _LAG_RATE))[0]
    peaks = peaks + begin
    hop = round(2.1 * _LAG_RATE)
    found: List[Repeat] = []
    # The overlap of a long lag is short. Compare each peak with the most that its overlap allows.
    for peak in sorted(peaks, key=lambda p: -corr[p] * size / (size - p))[: 6 * count]:
        blocks = (size - peak) // hop
        a, b = (low[at : at + blocks * hop].reshape(blocks, hop) for at in (0, peak))
        power = np.sum(a**2, axis=1), np.sum(b**2, axis=1)
        match = np.sum(a * b, axis=1) / np.sqrt(power[0] * power[1] + 1e-9)
        same = (match > 0.3) & (power[0] > 1e-4 * power[0].max()) & (power[1] > 1e-4 * power[1].max())
        if same.sum() < 2:
            continue
        gains = np.percentile(10 * np.log10(power[1][same] / power[0][same]) / 0.64, [10, 90])
        found.append(
            Repeat(
                round(float(peak / _LAG_RATE), 4),
                round(float(np.median(match[same])), 3),
                round(float(same.sum() * hop / _LAG_RATE), 1),
                round(float(np.flatnonzero(same)[0] * hop / _LAG_RATE), 1),
                (round(float(gains[0]), 1), round(float(gains[1]), 1)),
            )
        )
    # A bar that repeats for a minute is one bar of evidence. A verse that returns once is a verse.
    return sorted(found, key=lambda r: -min(r.seconds, r.lag) * r.match)[:count]


def lag_tempo(repeats: Sequence[Repeat], bpm: float) -> Optional[float]:
    """Refine a tempo from a long repeat, when the repeat lasts a whole number of bars."""
    for repeat in sorted(repeats, key=lambda r: -r.lag):
        beats = repeat.lag * bpm / 60
        whole = 4 * round(beats / 4)
        if whole >= 32 and abs(beats - whole) < min(0.25, 0.002 * whole) and repeat.match > 0.5:
            return round(60 * whole / repeat.lag, 3)
    return None


def study_tempo(stems: Mapping[str, np.ndarray], rate: int, bpm: float) -> Tuple[List[Section], Dict[str, Any]]:
    """Check an estimate against the drums, long repeats and the backbeat. Return the tempos and the evidence."""
    sections = [Section(0.0, 0.0, bpm)]
    repeats = {name: find_repeats(audio, rate) for name, audio in stems.items()}
    report: Dict[str, Any] = {"first_estimate": bpm}
    if "drums" in stems:
        sections, report["fit"] = follow_tempo(stems["drums"], rate, bpm)
        exact = lag_tempo(repeats["drums"], sections[0].bpm)
        report["from_drum_repeats"] = exact
        if len(sections) == 1 and sections[0].bpm != bpm and exact and abs(exact / sections[0].bpm - 1) < 0.001:
            sections = [Section(0.0, 0.0, exact)]
    seconds = max((len(audio) for audio in stems.values()), default=0) / rate
    main = main_tempo(sections, seconds)
    sections = rescale(sections, main, review_tempo(stems, rate, main))
    report["bpm"] = main_tempo(sections, seconds)
    report["sections"] = [{"start": round(s.start, 3), "bpm": round(s.bpm, 3)} for s in sections]
    # Report every stem on its own clock. A late singer must not move to the lag of the drums.
    report["repeats"] = {name: [repeat._asdict() for repeat in found] for name, found in repeats.items()}
    return sections, report


def song_bpm(midi: pretty_midi.PrettyMIDI) -> float:
    """Return the tempo that lasts longest in a performance."""
    starts, tempos = midi.get_tempo_changes()
    ends = [*starts[1:], max(midi.get_end_time(), float(starts[-1]))]
    return float(max(zip(tempos, starts, ends), key=lambda item: item[2] - item[1])[0])
