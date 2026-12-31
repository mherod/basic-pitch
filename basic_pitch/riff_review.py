"""Use repeated phrases as independent context for checking monophonic pitches."""

from bisect import bisect_right
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import librosa
import numpy as np

from basic_pitch.constants import AUDIO_SAMPLE_RATE, CONTOURS_BINS_PER_SEMITONE
from basic_pitch.note_creation import NoteEvent, _periodicity
from basic_pitch.riffs import Riff


@dataclass(frozen=True)
class Variation:
    start: float
    end: float
    pitch: int
    consensus: int
    support: int
    applied: bool


@dataclass(frozen=True)
class RiffReview(Riff):
    track: str
    variations: Tuple[Variation, ...]


def _supports_change(audio: np.ndarray, event: NoteEvent, consensus: int, support: int) -> bool:
    """Require more evidence for a plausible melodic variation than for a stray harmonic."""
    start, end, pitch, _, bends = event
    distance = abs(consensus - pitch)
    harmonic = distance in (12, 19, 24, 28, 31, 36)
    close_step = distance <= 2 and support >= 3
    if end - start > 0.2 or not (harmonic or close_step):
        return False
    pad = (end - start) * 0.05
    clip = audio[round((start + pad) * AUDIO_SAMPLE_RATE) : round((end - pad) * AUDIO_SAMPLE_RATE)]
    if len(clip) < 2.5 * AUDIO_SAMPLE_RATE / float(librosa.midi_to_hz(min(pitch, consensus))):
        return False
    target = _periodicity(clip, consensus)
    original = _periodicity(clip, pitch)
    if harmonic:
        return target >= 0.85 and original < 0.6
    # Preserve an intentional bend into the other pitch. For small steps, demand
    # a very periodic tone with a local maximum at the repeated pitch.
    if bends and abs(consensus - pitch - np.median(bends) / CONTOURS_BINS_PER_SEMITONE) < 0.5:
        return False
    return (
        target >= 0.96
        and target - original >= 0.10
        and target > max(_periodicity(clip, consensus - 1), _periodicity(clip, consensus + 1))
    )


def review_repeats(
    events: Sequence[NoteEvent],
    riffs: Sequence[Riff],
    track: str,
    monophonic: bool,
    correction_audio: Optional[np.ndarray] = None,
) -> Tuple[List[NoteEvent], Tuple[RiffReview, ...]]:
    """Compare each copy with the others. Only supplying 22.05 kHz audio enables edits.

    Vote on the original events, never on the results of earlier corrections. Each
    other copy must sustain the same pitch over the middle half of the target.
    """
    updated = list(events)
    reviews = []
    starts = [e[0] for e in events]
    for riff in riffs:
        variants = []
        if monophonic and len(riff.starts) >= 3:
            for base in riff.starts:
                for i, event in enumerate(events):
                    start, end, pitch, amp, _ = event
                    if start < base or end > base + riff.duration or end - start < 0.055:
                        continue
                    votes = []
                    for other in riff.starts:
                        if other == base:
                            continue
                        left = other + (start - base) + 0.25 * (end - start)
                        j = bisect_right(starts, left) - 1
                        if j >= 0 and events[j][1] >= left + 0.5 * (end - start):
                            votes.append(events[j][2])
                    if len(votes) != len(riff.starts) - 1 or len(set(votes)) != 1 or votes[0] == pitch:
                        continue
                    agreed = votes[0]
                    apply = correction_audio is not None and _supports_change(
                        correction_audio, event, agreed, len(votes)
                    )
                    if apply:
                        updated[i] = (start, end, agreed, amp, None)
                    variants.append(Variation(start, end, pitch, agreed, len(votes), apply))
        reviews.append(RiffReview(riff.starts, riff.duration, riff.similarity, track, tuple(variants)))
    return updated, tuple(reviews)
