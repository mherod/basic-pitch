"""Check a tempo estimate against recurring audio and against the backbeat."""

from typing import Mapping

import numpy as np
from scipy.signal import resample_poly

from basic_pitch.constants import AUDIO_SAMPLE_RATE
from basic_pitch.drums import GM_CLAP, GM_SNARE, transcribe_drums_audio
from basic_pitch.piano_loop import _period

# Outside this range, a beat tracker often reports half or double the tempo.
_SLOW, _FAST = 80.0, 160.0


def repeat_tempo(stems: Mapping[str, np.ndarray], sample_rate: int, bpm: float) -> float:
    """Measure the tempo from the time between two copies of the same recording.

    A sampled loop gives the length of up to 64 beats to one audio sample. A beat tracker is
    accurate to one frame, so its grid moves away from the music during a long song.
    """
    if not 40 <= bpm <= 240 or not stems:
        return bpm
    found = []
    for audio in stems.values():
        divisor = int(np.gcd(sample_rate, AUDIO_SAMPLE_RATE))
        low = resample_poly(audio, AUDIO_SAMPLE_RATE // divisor, sample_rate // divisor).astype(np.float32)
        match = _period(low, bpm)
        if match:
            beats, lag, score = match
            found.append((score, 60 * beats * AUDIO_SAMPLE_RATE / lag))
    if not found:
        return bpm
    score, tempo = max(found)
    # One loop can be a loose copy. Trust a close copy, or two parts that agree.
    agreed = sum(abs(other / tempo - 1) < 0.0005 for _, other in found)
    if score < 0.85 and agreed < 2:
        return bpm
    seconds = max(len(audio) for audio in stems.values()) / sample_rate
    if abs(round(tempo) / tempo - 1) * seconds < 0.03:
        tempo = float(round(tempo))
    return round(tempo, 3) if abs(tempo / bpm - 1) * seconds > 0.01 else bpm


def _recurrence(times: np.ndarray, gap: float) -> float:
    """Return the share of hits that another hit follows after this gap."""
    early = times[times < times[-1] - gap]
    if not len(early):
        return 0.0
    nearest = np.abs(times[None, :] - early[:, None] - gap).min(axis=1)
    return float(np.mean(nearest < 0.03))


def beat_level(snares: np.ndarray, bpm: float) -> float:
    """Choose between half, equal and double time from the main snare hits.

    A backbeat comes on every second beat. When the snares of a fast estimate repeat only after
    four or eight beats, one beat is really two. When those of a slow estimate come on every beat,
    two beats are really one. Keep the estimate when the snares support it or do not repeat.
    """
    if _SLOW <= bpm <= _FAST or len(snares) < 16:
        return bpm
    beat = 60 / bpm
    if bpm > _FAST:
        bar = max(_recurrence(snares, 4 * beat), _recurrence(snares, 8 * beat))
        return bpm / 2 if bar >= 0.4 and _recurrence(snares, 2 * beat) <= 0.7 * bar else bpm
    pair = _recurrence(snares, 2 * beat)
    return bpm * 2 if pair >= 0.6 and _recurrence(snares, beat) >= 0.85 * pair else bpm


def main_snares(drums: np.ndarray, sample_rate: int) -> np.ndarray:
    """List the times of the loud snares and claps. Ghost notes do not mark the beat."""
    part = transcribe_drums_audio(drums, sample_rate=sample_rate)
    notes = sorted((n.start, n.velocity) for n in part.notes if n.pitch in (GM_SNARE, GM_CLAP))
    if not notes:
        return np.empty(0)
    times, levels = np.array(notes, dtype=float).T
    return np.asarray(times[levels >= 0.7 * np.percentile(levels, 75)])


def review_tempo(stems: Mapping[str, np.ndarray], sample_rate: int, bpm: float) -> float:
    """Correct the drift and the half or double time of an automatic tempo."""
    bpm = repeat_tempo(stems, sample_rate, bpm)
    if "drums" in stems and not _SLOW <= bpm <= _FAST:
        bpm = beat_level(main_snares(stems["drums"], sample_rate), bpm)
    return round(bpm, 3)
