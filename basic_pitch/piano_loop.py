"""Check recurring piano attacks against the recording at each repetition."""

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import correlate

from basic_pitch.constants import AUDIO_SAMPLE_RATE as SR
from basic_pitch.note_creation import MIDI_OFFSET, NoteEvent, model_frames_to_time

# The decoder can place a first-beat attack a few frames before the restart.
RESTART_SLACK = 0.05


@dataclass(frozen=True)
class Anchor:
    offset: float
    pitch: int
    support: int


@dataclass(frozen=True)
class AttackCheck:
    start: float
    end: float
    pitch: int
    support: int
    similarity: float
    onset: float
    applied: bool


@dataclass(frozen=True)
class PianoLoop:
    starts: Tuple[float, ...]
    duration: float
    beats: int
    similarity: float
    anchors: Tuple[Anchor, ...]
    checks: Tuple[AttackCheck, ...]
    track: str = "Piano"


def _period(audio: np.ndarray, bpm: float) -> Optional[Tuple[int, int, float]]:
    """Find a recurring recording, including longer phrases with alternating halves."""
    best = None
    for beats in (8, 16, 32, 64):
        expected = round(SR * 60 * beats / bpm)
        margin = round(expected * 0.02)
        if len(audio) < 8 * (expected - margin):
            break
        # Pool short windows spread across the whole track. Match the waveform
        # within 2% of the tempo estimate, retaining sample resolution.
        scores = []
        for start in np.linspace(0, len(audio) - expected - margin - SR, 24, dtype=int):
            base = start + expected - margin
            a = audio[start : start + SR]
            b = audio[base : base + SR + 2 * margin]
            power = np.cumsum(np.r_[0.0, b**2], dtype=np.float64)
            energy = np.sum(a**2) + power[SR:] - power[:-SR]
            scores.append(2 * correlate(b, a, mode="valid", method="fft") / (energy + 1e-12))
        profile = np.mean(scores, axis=0)
        peak = int(np.argmax(profile))
        lag = expected + peak - margin
        # Rank the candidate lags on the entire recording. A few windows may
        # overrepresent a recurring half-phrase or miss an alternating ending.
        a, b = audio[:-lag], audio[lag:]
        score = float(np.clip(2 * np.dot(a, b) / (np.dot(a, a) + np.dot(b, b) + 1e-12), 0, 1))
        if score >= 0.70 and (best is None or score > best[2] + 0.02):
            best = (beats, lag, score)
    return best


def _anchors(events: Sequence[NoteEvent], starts: Tuple[float, ...], duration: float) -> List[Anchor]:
    """Cluster same-key attacks in time, allowing one vote per repetition.

    An attack just before a restart counts towards the next pass, so its offset can be slightly negative.
    """
    by_pitch: Dict[int, List[Tuple[float, int]]] = defaultdict(list)
    for time, _, pitch, _, _ in events:
        copy = int((time - starts[0] + RESTART_SLACK) // duration)
        if 0 <= copy < len(starts):
            by_pitch[pitch].append((time - starts[copy], copy))

    anchors = []
    for pitch, attacks in by_pitch.items():
        attacks.sort()
        i = 0
        while i < len(attacks):
            j = i + 1
            while j < len(attacks) and attacks[j][0] - attacks[i][0] <= 0.085:
                j += 1
            votes = {copy: t for t, copy in attacks[i:j]}
            if len(votes) >= 0.85 * len(starts):
                anchors.append(Anchor(float(np.median(list(votes.values()))), pitch, len(votes)))
            i = j
    return sorted(anchors, key=lambda a: a.offset)


def _similarity(audio: np.ndarray, at: float, peers: List[float]) -> float:
    """Compare the same local passage, including the attack, with its other copies."""
    # Start every copy later by the same amount when one opens the recording.
    lead = min(round(0.02 * SR), *(round(time * SR) for time in (at, *peers)))

    def snippet(time: float) -> np.ndarray:
        first = round(time * SR) - lead
        return audio[first : first + round(0.18 * SR)]

    local = snippet(at)
    scores = []
    for peer in peers:
        other = snippet(peer)
        if len(other) == len(local):
            scores.append(np.dot(local, other) / (np.linalg.norm(local) * np.linalg.norm(other) + 1e-12))
    return float(np.clip(np.median(scores), 0, 1)) if scores else 0.0


def _has_fundamental(audio: np.ndarray, start: float, end: float, pitch: int) -> bool:
    """An agreeing chord alone cannot justify adding one of its absent notes."""
    clip = audio[round(start * SR) : round(min(end, start + 0.15) * SR)]
    frequency = 440.0 * 2 ** ((pitch - 69) / 12)
    if len(clip) * frequency < 6 * SR or np.mean(clip**2) < 1e-8:
        return False
    phase = -2j * np.pi * frequency * np.arange(len(clip)) / SR
    projection = abs(np.dot(clip * np.hanning(len(clip)), np.exp(phase)))
    return bool(projection >= 0.08 * np.linalg.norm(clip) * np.sqrt(len(clip)))


def _loop_starts(audio: np.ndarray, samples: int) -> Tuple[float, ...]:
    """Locate complete active-pass boundaries from the recording itself."""
    win = round(0.05 * SR)
    frames = len(audio) // win
    if frames == 0 or len(audio) < 8 * samples:
        return ()
    frame_power = np.mean(audio[: frames * win].reshape(frames, win) ** 2, axis=1, dtype=np.float64)
    active = np.flatnonzero(frame_power >= max(1e-8, 0.01 * float(np.max(frame_power))))
    if len(active) == 0:
        return ()
    first_active = int(active[0]) * win
    last_active = min(len(audio), int(active[-1] + 1) * win)

    candidates = (
        0,
        max(0, first_active - win) % samples,
        min(len(audio), last_active + 2 * win) % samples,
        len(audio) % samples,
    )
    best_starts: Tuple[float, ...] = ()
    best_energy = 0.0
    best_count = 0
    for offset in dict.fromkeys(candidates):
        total = (len(audio) - offset) // samples
        if total < 8:
            continue
        powers = [
            float(np.mean(audio[offset + i * samples : offset + (i + 1) * samples] ** 2, dtype=np.float64))
            for i in range(total)
        ]
        floor = max(1e-8, 0.05 * max(powers))
        lo, hi = 0, total
        while lo < hi and powers[lo] < floor:
            lo += 1
        while hi > lo and powers[hi - 1] < floor:
            hi -= 1
        count = hi - lo
        if count < 8:
            continue
        energy = sum(powers[lo:hi])
        if energy > best_energy * (1.0 + 1e-4) or (
            abs(energy - best_energy) <= best_energy * 1e-4 and (best_count == 0 or count < best_count)
        ):
            best_energy = energy
            best_count = count
            best_starts = tuple((offset + i * samples) / SR for i in range(lo, hi))
    return best_starts


def _without_other_music(audio: np.ndarray, starts: Tuple[float, ...], samples: int) -> Tuple[float, ...]:
    """Leave out an intro or ending that has its own music. It is not a faulty copy of the loop."""

    def alike(i: int, j: int) -> bool:
        a, b = (audio[round(starts[k] * SR) : round(starts[k] * SR) + samples] for k in (i, j))
        return bool(np.dot(a, b) >= 0.35 * np.linalg.norm(a) * np.linalg.norm(b))

    lo, hi = 0, len(starts)
    while lo + 1 < hi and not alike(lo, lo + 1):
        lo += 1
    while hi - 2 > lo and not alike(hi - 1, hi - 2):
        hi -= 1
    return starts[lo:hi]


def review_piano_loop(
    events: Sequence[NoteEvent],
    audio: np.ndarray,
    output: Dict[str, np.ndarray],
    bpm: float,
    *,
    refine: bool = False,
    onset_threshold: float = 0.42,
    frame_threshold: float = 0.25,
    minimum_note_length_ms: float = 60,
) -> Optional[PianoLoop]:
    """Review a sampled piano loop. Derive each proposed note from local gated model frames."""
    if not events or not np.isfinite(bpm) or not 20 <= bpm <= 300:
        return None
    match = _period(audio, bpm)
    if match is None:
        return None
    beats, samples, similarity = match
    duration = samples / SR
    starts = _without_other_music(audio, _loop_starts(audio, samples), samples)
    count = len(starts)
    if count < 8:
        return None
    anchors = _anchors(events, starts, duration)
    if len({a.pitch % 12 for a in anchors}) < 3 or len({round(a.offset * 4 * bpm / 60) for a in anchors}) < 6:
        return None

    times = model_frames_to_time(len(output["note"]))
    by_pitch: Dict[int, List[Tuple[float, float]]] = defaultdict(list)
    for s, e, pitch, _, _ in events:
        by_pitch[pitch].append((s, e))
    # Restored attacks never vote on other candidates.
    reserved: Dict[int, List[Tuple[float, float]]] = defaultdict(list)
    checks = []
    for anchor in anchors:
        if anchor.support == count or anchor.offset > duration - 0.18:
            continue
        pitch = anchor.pitch
        col = pitch - MIDI_OFFSET
        positions = [base + anchor.offset for base in starts]
        peers = [t for t in positions if any(abs(s - t) < 0.045 for s, _ in by_pitch[pitch])]
        if len(peers) < 0.85 * count:
            continue
        for at in positions:
            if at in peers or any(s < at + 0.085 and e > at - 0.035 for s, e in by_pitch[pitch]):
                continue
            lo, hi = np.searchsorted(times, [at - 0.04, at + 0.04])
            if lo >= hi:
                continue
            i = lo + int(np.argmax(output["onset"][lo:hi, col]))
            onset = float(output["onset"][i, col])
            if onset < onset_threshold or i + 1 >= len(times):
                continue
            # Allow slightly weaker sustain only after a genuine local onset.
            # End on the first unsupported frame, never at another copy's offset.
            j = i + 1
            while j < len(times) - 1 and output["note"][j, col] >= 0.75 * frame_threshold:
                j += 1
            start, end = float(times[i]), float(times[j])
            if end - start < minimum_note_length_ms / 1000 or end - start > 0.5:
                continue
            if any(s < end + 0.02 and e > start - 0.02 for s, e in by_pitch[pitch]):
                continue
            if any(s < end + 0.02 and e > start - 0.02 for s, e in reserved[pitch]):
                continue
            score = _similarity(audio, at, peers)
            apply = refine and score >= 0.85 and _has_fundamental(audio, start, end, pitch)
            if apply:
                reserved[pitch].append((start, end))
            checks.append(AttackCheck(start, end, pitch, len(peers), score, onset, apply))
    return PianoLoop(starts, duration, beats, similarity, tuple(anchors), tuple(sorted(checks, key=lambda c: c.start)))
