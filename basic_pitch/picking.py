"""Recover repeated guitar picks corroborated across separated instrument stems."""

from collections import defaultdict
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np
from scipy.signal import correlate, find_peaks, resample_poly

from basic_pitch.note_creation import NoteEvent


def _pick_supported(clip: np.ndarray, period: float) -> bool:
    """Require a local attack and pitch support, rejecting a sustained or octave-up note."""
    # The matched note starts one quarter of the way through this window.
    body = clip[len(clip) // 4 :]
    if len(body) < 3 * period or period < 4:
        return False
    level = np.mean(body**2)
    if level < 1e-7:
        return False
    size = len(clip) // 10
    energy = np.mean(clip[: 6 * size].reshape(6, size) ** 2, axis=1)
    if np.max(np.diff(energy)) < 0.30 * level:
        return False

    def coherence(lag: float) -> float:
        shift = round(lag)
        a, b = body[shift:], body[:-shift]
        return float(2 * np.dot(a, b) / (np.dot(a, a) + np.dot(b, b) + 1e-12))

    score = coherence(period)
    return score >= 0.55 and score > coherence(period / 2) + 0.12


def recover_picks(
    stems: Mapping[str, np.ndarray], sample_rate: int, notes: Sequence[NoteEvent], tempo: float
) -> List[NoteEvent]:
    """Find omitted sixteenth-note attacks using confirmed guitar runs in other passages.

    Return only additions. Existing notes, including octave alternatives, block
    recovery. New events cannot become evidence for subsequent matches.
    """
    pulse = 15 / tempo if 80 <= tempo <= 220 else 0
    parts = [stems[name] for name in ("guitar", "piano", "other") if name in stems]
    if not pulse or sample_rate < 4000 or len(notes) < 6 or "guitar" not in stems or len(parts) < 2:
        return []
    if len({len(a) for a in parts}) != 1 or len(parts[0]) < 12 * pulse * sample_rate:
        return []
    # Limit the search to the guitar register. The waveform, including the
    # preceding and following attacks, must recur at the same pitch and speed.
    factor = max(1, round(sample_rate / 6000))
    rate = sample_rate / factor
    audio = resample_poly(np.sum(parts, axis=0), 1, factor)
    width = round(pulse * rate)
    energy = np.cumsum(np.r_[0.0, audio**2], dtype=np.float64)
    power = energy[3 * width :] - energy[: -3 * width]
    by_pitch: Dict[int, List[NoteEvent]] = defaultdict(list)
    for event in sorted(notes, key=lambda n: n[0]):
        start, end, pitch, amp, _ = event
        if 0.45 * pulse <= end - start <= 1.5 * pulse and amp >= 0.5:
            by_pitch[pitch].append(event)

    matches: Dict[int, List[Tuple[float, NoteEvent]]] = defaultdict(list)
    for pitch, group in by_pitch.items():
        times = np.array([n[0] for n in group])
        # Require distinct neighboring subdivisions. Duplicated detections at
        # one time must not give a single note the weight of a picked run.
        seeds = []
        for n in group:
            lo, hi = np.searchsorted(times, [n[0] - 2.25 * pulse, n[0] + 2.25 * pulse])
            offsets = (times[lo:hi] - n[0]) / pulse
            aligned = offsets[np.abs(offsets - offsets.round()) < 0.24]
            if len(set(aligned.round())) >= 3:
                seeds.append(n)
        if len(seeds) < 6:
            continue
        period = rate / (440 * 2 ** ((pitch - 69) / 12))
        for index in np.linspace(0, len(seeds) - 1, min(64, len(seeds)), dtype=int):
            seed = seeds[index]
            left = round(seed[0] * rate - 1.25 * width)
            if left < 0 or left + 3 * width > len(audio):
                continue
            ref = audio[left : left + 3 * width]
            centre = ref[width : 2 * width]
            s = round(seed[0] * sample_rate)
            guitar = stems["guitar"][s : s + round(pulse * sample_rate * 0.75)]
            if np.mean(guitar**2) < 0.04 * np.mean(centre**2) or np.mean(centre**2) < 1e-7:
                continue
            corr = correlate(audio, ref, mode="valid", method="fft")
            scores = corr / np.sqrt(power * np.dot(ref, ref) + 1e-9)
            positions = find_peaks(scores, height=0.84, distance=0.75 * width)[0]
            for pos in positions:
                if abs(pos - left) < 8 * width:
                    continue
                local = audio[pos + width : pos + 2 * width]
                if 2 * np.dot(centre, local) < 0.83 * (np.dot(centre, centre) + np.dot(local, local)):
                    continue
                if _pick_supported(local, period):
                    matches[pitch].append(((pos + 1.25 * width) / rate, seed))

    additions: List[NoteEvent] = []
    for pitch, votes in matches.items():
        votes.sort(key=lambda v: v[0])
        i = 0
        while i < len(votes):
            j = i + 1
            while j < len(votes) and votes[j][0] - votes[i][0] < 0.35 * pulse:
                j += 1
            cluster = votes[i:j]
            i = j
            sources = [n for _, n in cluster]
            if max(n[0] for n in sources) - min(n[0] for n in sources) < 8 * pulse:
                continue
            start = float(np.median([t for t, _ in cluster]))
            length = min(pulse * 0.80, float(np.median([n[1] - n[0] for n in sources])))
            if any(a < start + length and b > start - 0.15 * pulse for a, b, *_ in notes):
                continue
            if any(abs(a - start) < pulse * 0.8 for a, *_ in additions):
                continue
            amp = float(np.median([n[3] for n in sources]))
            additions.append((start, start + length, pitch, amp, None))
    return sorted(additions)
