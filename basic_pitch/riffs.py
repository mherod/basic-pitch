"""Find repeated, rhythmically aligned phrases within a single pitched track."""

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np
from scipy.sparse import csr_matrix

from basic_pitch.note_creation import NoteEvent

_MIN_SIMILARITY = 0.60
_MIN_PAIR_SIMILARITY = 0.75


@dataclass(frozen=True)
class Riff:
    """Non-overlapping copies in seconds, scored by mean anchor-to-copy cosine similarity."""

    starts: Tuple[float, ...]
    duration: float
    similarity: float


def _fingerprints(
    times: np.ndarray, pitches: np.ndarray, beat: float, duration: float
) -> Tuple[np.ndarray, csr_matrix]:
    # Anchor at the first attack near each beat. The song need not start on a downbeat.
    anchors = np.unique(np.rint(times / beat), return_index=True)[1]
    tick = min(beat / 16, 0.033)
    stride = int(np.ceil(duration / tick)) + 4
    starts: List[float] = []
    columns: List[int] = []
    weights: List[float] = []
    offsets = [0]
    for first in anchors:
        start = times[first]
        end = np.searchsorted(times, start + duration)
        onset = times[first:end] - start
        pitch = pitches[first:end]
        if len(pitch) < 6 or onset[-1] < 0.7 * duration or len(set(pitch % 12)) < 3:
            continue
        # Reject a repeated static chord as well as single-note ostinatos.
        slots = np.rint(onset * 4 / beat)
        unique_slots = set(slots)
        if len(unique_slots) < 6 or all(set(pitch[slots == s]) == set(pitch) for s in unique_slots):
            continue

        # Each pitch gets its own time axis. Spread an attack over neighbouring
        # ticks so a small timing error reduces the score smoothly.
        position = onset / tick
        fraction = position % 1
        base = pitch * stride + position.astype(int)
        for delta, values in enumerate((1 - fraction, 2 - fraction, 1 + fraction, fraction)):
            columns.extend(base + delta)
            weights.extend(values)
        starts.append(start)
        offsets.append(len(columns))

    features = csr_matrix((weights, columns, offsets), shape=(len(starts), 128 * stride))
    features.sum_duplicates()
    norm = np.sqrt(features.multiply(features).sum(axis=1))
    return np.asarray(starts), features.multiply(1 / norm).tocsr()


def find_riffs(notes: Sequence[NoteEvent], bpm: float) -> List[Riff]:
    """Find two- and four-bar phrases in 4/4, allowing extra or missing attacks.

    Require at least three copies for noisy matches, or two for strong matches.
    Match absolute pitch, ignoring velocity, duration and bends. Never edit notes.
    """
    if not np.isfinite(bpm) or bpm <= 0:
        raise ValueError("bpm must be positive and finite")
    if len(notes) < 12:
        return []
    ordered = sorted(notes, key=lambda event: event[0])
    times = np.array([note[0] for note in ordered])
    pitches = np.array([note[2] for note in ordered], dtype=int)
    beat = 60 / bpm
    tolerance = min(0.06, beat / 8)
    # Compare both lengths before choosing a phrase. Four short repetitions
    # provide more evidence for a correction than two overlapping long pairs.
    windows = {}
    candidates = []
    for beats in (16, 8):
        duration = beats * beat
        starts, features = _fingerprints(times, pitches, beat, duration)
        if len(starts) < 2:
            continue
        free = np.ones(len(starts), dtype=bool)
        # Rank anchors in bounded batches. Never construct a song-sized square matrix.
        transpose = features.T.tocsr()
        windows[duration] = (starts, features, transpose, free)
        for lo in range(0, len(starts), 32):
            span = slice(lo, lo + 32)
            scores = (features[span] @ transpose).toarray()
            scores[np.abs(starts[span, None] - starts) < duration - tolerance] = 0
            for offset, row in enumerate(scores):
                count = np.count_nonzero(row >= _MIN_SIMILARITY)
                if count:
                    candidates.append((count, duration, round(float(row.max()), 6), lo + offset))

    riffs: List[Riff] = []
    for _, duration, _, anchor in sorted(candidates, key=lambda item: item[:3], reverse=True):
        starts, features, transpose, free = windows[duration]
        if not free[anchor]:
            continue
        scores = (features[anchor] @ transpose).toarray().ravel()
        copies = [anchor]
        for candidate in np.argsort(-scores, kind="stable"):
            if scores[candidate] < _MIN_SIMILARITY:
                break
            if not free[candidate] or any(abs(starts[candidate] - starts[i]) < duration - tolerance for i in copies):
                continue
            # Two variations can each resemble the anchor but not one another.
            if len(copies) > 1 and (features[copies] @ features[candidate].T).toarray().min() < 0.50:
                continue
            copies.append(candidate)
        if len(copies) < 2 or (len(copies) == 2 and scores[copies[1]] < _MIN_PAIR_SIMILARITY):
            continue
        aligned = tuple(sorted(float(starts[i]) for i in copies))
        # A slightly early repeat must not share notes with its predecessor.
        length = min(duration, float(np.min(np.diff(aligned))))
        similarity = float(np.clip(scores[copies[1:]].mean(), 0, 1))
        riffs.append(Riff(aligned, length, similarity))
        for width, (positions, _, _, available) in windows.items():
            for start in aligned:
                available &= (positions >= start + length) | (positions + width <= start)
    return sorted(riffs, key=lambda riff: (len(riff.starts), riff.similarity), reverse=True)
