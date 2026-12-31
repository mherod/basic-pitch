"""Conservative, opt-in checks for repeated drum samples and syncopated timing."""

from typing import List, Set, Tuple

import librosa
import numpy as np
import pretty_midi
from scipy.signal import correlate, find_peaks

from basic_pitch.drums import GM_CLOSED_HIHAT, GM_KICK, GM_SNARE


def _grid(times: np.ndarray, bpm: float) -> Tuple[float, float]:
    """Find the most consistent eighth-note grid, independent of the initial phase."""
    # The beat tracker quantizes its estimate to frames. Search finely enough
    # to keep the accumulated drift below a tenth of a subdivision.
    resolution = min(0.02, 3 / (times[-1] - times[0]))
    candidates = np.arange(bpm * 0.975, bpm * 1.025, resolution)
    # Limit the cost on long recordings while sampling their full duration.
    taps = times[np.linspace(0, len(times) - 1, min(len(times), 1024), dtype=int)]
    scores = np.array([abs(np.exp((2j * np.pi * b / 30) * taps).mean()) for b in candidates])
    index = int(np.argmax(scores))
    return float(candidates[index]), float(scores[index])


def resolve_subdivision(audio: np.ndarray, sample_rate: int, bpm: float) -> float:
    """Resolve a dotted-quarter estimate when the drum stem repeats a 3+3+2 pattern."""
    if sample_rate < 1000 or len(audio) < 12 * sample_rate or not 40 <= bpm <= 160:
        return bpm

    hop = round(sample_rate / 400)
    rms = librosa.feature.rms(y=audio.astype(np.float32), frame_length=2 * hop, hop_length=hop)[0]
    strength = np.maximum(rms[3:] - rms[:-3], 0)
    peaks, _ = find_peaks(strength, distance=round(0.075 * sample_rate / hop))
    if not len(peaks):
        return bpm
    threshold = max(1e-5, 0.50 * float(np.percentile(strength[peaks], 95)))
    times = peaks[strength[peaks] >= threshold] * (hop / sample_rate)
    if len(times) < 20 or times[-1] - times[0] < 10:
        return bpm

    # Require the offset accent and the short return to the beat. A periodic
    # click alone can fit several different subdivisions equally well.
    intervals = np.diff(times) * (1.5 * bpm / 30)
    long = np.abs(intervals - 3) < 0.20
    short = np.abs(intervals - 2) < 0.18
    cycles = np.count_nonzero(long[:-2] & long[1:-1] & short[2:])
    if cycles < max(5, 0.12 * len(times)):
        return bpm
    candidate, score = _grid(times, 1.5 * bpm)
    if candidate > 240 or score < 0.80 or score < _grid(times, bpm)[1] + 0.30:
        return bpm
    return round(candidate, 2)


def _same_hit(window: np.ndarray, reference: np.ndarray) -> bool:
    """Require both the low drum body and the sharper noise to repeat in phase."""
    offset = int(np.argmax(correlate(window, reference, mode="valid", method="fft")))
    clip = window[offset : offset + len(reference)]
    energy = float(np.linalg.norm(clip) * np.linalg.norm(reference))
    if energy < 1e-8 or np.dot(clip, reference) < 0.90 * energy:
        return False
    # Differencing emphasizes the snap. A matching kick under a different
    # snare or hat must not vote for merging those layers.
    a, b = np.diff(clip), np.diff(reference)
    return bool(np.dot(a, b) > 0.80 * np.linalg.norm(a) * np.linalg.norm(b))


def collapse_composite_hits(instrument: pretty_midi.Instrument, audio: np.ndarray, sample_rate: int) -> int:
    """Keep a single kick trigger for a recurring broadband hit. Return the number of labels removed."""
    if not instrument.is_drum or sample_rate < 1000 or not len(audio):
        return 0
    notes = sorted(instrument.notes, key=lambda n: n.start)
    starts = np.array([n.start for n in notes])
    kicks = [n for n in notes if n.pitch == GM_KICK]
    if len(kicks) < 8:
        return 0
    # A detector frame is about 11.6 ms. Reject nearby flams, rolls, open
    # hats and any cluster where a second strike could be intentional.
    clusters: List[Tuple[int, List[pretty_midi.Note]]] = []
    width = round(0.065 * sample_rate)
    margin = round(0.014 * sample_rate)
    for kick in kicks:
        lo, hi = np.searchsorted(starts, [kick.start - 0.06, kick.start + 0.06])
        group = notes[lo:hi]
        if group[-1].start - group[0].start > 0.012:
            continue
        pitches = sorted(n.pitch for n in group)
        if pitches not in ([GM_KICK, GM_SNARE], [GM_KICK, GM_SNARE, GM_CLOSED_HIHAT]):
            continue
        pos = round(kick.start * sample_rate)
        if pos + width + margin > len(audio):
            continue
        # Repeating phase in a continuous tone is insufficient. Require an
        # attack above the preceding floor and appreciable high-frequency energy.
        attack = audio[pos : pos + width]
        prior = audio[max(0, pos - 3 * margin) : max(0, pos - margin)]
        if len(prior) and np.mean(attack**2) <= 2 * np.mean(prior**2):
            continue
        if np.linalg.norm(np.diff(attack)) * sample_rate < 2 * np.pi * 240 * np.linalg.norm(attack):
            continue
        clusters.append((pos, [n for n in group if n is not kick]))

    # A conventional backbeat, or occasional simultaneous kick and snare,
    # is not evidence of a single composite sample.
    snares = sum(n.pitch == GM_SNARE for n in notes)
    if len(clusters) < max(8, 0.80 * len(kicks), 0.75 * snares):
        return 0
    remove: Set[int] = set()
    for i, (pos, extra) in enumerate(clusters):
        window = audio[max(0, pos - margin) : pos + width + margin]
        votes = 0
        for other, labels in clusters[max(0, i - 5) : i + 6]:
            if pos == other or len(labels) != len(extra):
                continue
            if _same_hit(window, audio[other : other + width]):
                votes += 1
                if votes >= 3:
                    remove.update(id(n) for n in extra)
                    break
    instrument.notes[:] = [n for n in instrument.notes if id(n) not in remove]
    return len(remove)
