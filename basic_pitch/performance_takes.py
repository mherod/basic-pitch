"""Check every take of a repeated phrase against its own moment in the recording, and against its peers.

A repeat is useful evidence in two directions. If the recorded takes agree but one
played take does not, that take is probably wrong. If the recorded take differs too,
the musician varied it, and the difference must stay.
"""

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pretty_midi

from basic_pitch import performance_evaluation as ev
from basic_pitch.performance import performance_events
from basic_pitch.performance_stems import StemEvidence
from basic_pitch.riffs import find_riffs
from basic_pitch.tempo_map import song_bpm

_JITTER = 3  # Takes start at a played note, which can be 30 ms from the recorded attack.


def _alike(x: ev._Features, y: ev._Features, a: int, b: int, count: int, jitter: int) -> Optional[float]:
    """Score one passage against another from 0 to 1 by attacks and pitch classes."""
    size = min(count, len(x.active) - a, len(y.active) - b)
    if size < 50:
        return None
    scores = []
    theirs = x.attacks[a : a + size]
    best = -1.0
    for lag in range(-jitter, jitter + 1):
        ours = y.attacks[max(0, b + lag) : max(0, b + lag) + size]
        if len(ours) == size and np.ptp(theirs) > 0.03 and np.ptp(ours) > 0.03:
            best = max(best, float(np.corrcoef(theirs, ours)[0, 1]))
    if best > -1:
        scores.append(max(0.0, best))
    step = ev._PITCH_STEP
    p, q = x.chroma[a // step : (a + size) // step], y.chroma[b // step : (b + size) // step]
    frames = min(len(p), len(q))
    p, q = p[:frames], q[:frames]
    shared = p.any(axis=1) & q.any(axis=1)
    if np.count_nonzero(shared) >= 5:
        scores.append(float(np.sum(p * q) / np.count_nonzero(shared)))
    return float(np.mean(scores)) if scores else None


def _median(values: Sequence[Optional[float]]) -> Optional[float]:
    known = [value for value in values if value is not None]
    return round(float(np.median(known)), 4) if known else None


def compare_takes(starts: Sequence[float], duration: float, evidence: StemEvidence) -> List[Dict[str, Any]]:
    """Measure each take of one phrase. Times are in seconds from the start of the recording."""
    ref, played = evidence.ref, evidence.after
    count = round(duration * 100)
    frames = [round(start * 100) for start in starts]
    takes: List[Dict[str, Any]] = []
    for start, at in zip(starts, frames):
        stop = min(len(ref.active), at + count)
        scores = ev._measure(ref, played, at, stop) if stop - at >= 50 else {}
        others = [other for other in frames if other != at]
        hidden = evidence.hidden[at:stop].mean() if evidence.hidden is not None and stop > at else 0.0
        takes.append(
            {
                "start": round(float(start), 3),
                "source": _median([_alike(ref, played, at, at, count, 0)]),
                "recorded_peers": _median([_alike(ref, ref, at, b, count, _JITTER) for b in others]),
                "played_peers": _median([_alike(played, played, at, b, count, _JITTER) for b in others]),
                **{key: scores.get(key) for key in ("timing", "lag_ms", "pitch", "coverage")},
                "status": "unclear" if evidence.ambiguous or hidden > 0.5 else "",
            }
        )
    usual = {key: _median([take[key] for take in takes]) for key in ("source", "recorded_peers", "played_peers")}
    for take in takes:
        source, recorded, ours = take["source"], take["recorded_peers"], take["played_peers"]
        if take["status"] or source is None or recorded is None or ours is None:
            take["status"] = "unclear"
        elif recorded < 0.4 or recorded < (usual["recorded_peers"] or 0.0) - 0.12:
            take["status"] = "varied"  # The recording itself changes here.
        elif source < (usual["source"] or 0.0) - 0.1 or ours < (usual["played_peers"] or 0.0) - 0.15:
            take["status"] = "check"
        else:
            take["status"] = "consistent"
    return takes


def check_riffs(
    groups: Sequence[Mapping[str, Any]],
    midi: pretty_midi.PrettyMIDI,
    stems: Mapping[str, Tuple[str, ...]],
    evidence: Mapping[str, StemEvidence],
) -> List[Dict[str, Any]]:
    """Add takes to each repeated phrase. Find repeated drum patterns too.

    ``stems`` maps each stem to its played tracks. A phrase whose track has no single stem
    to compare with is returned without takes.
    """
    owners: Dict[str, List[str]] = {}
    for stem, names in stems.items():
        for name in names:
            owners.setdefault(name, []).append(stem)
    result = [dict(group) for group in groups]
    bpm = song_bpm(midi)
    for part in midi.instruments:
        if part.is_drum and part.name in owners:
            for riff in find_riffs(performance_events(part), bpm):
                result.append(
                    dict(
                        starts=riff.starts,
                        duration=riff.duration,
                        similarity=riff.similarity,
                        track=part.name,
                        variations=(),
                    )
                )
    for group in result:
        home = owners.get(group["track"], [])
        if len(home) == 1 and home[0] in evidence:
            group["stem"] = home[0]
            group["takes"] = compare_takes(group["starts"], group["duration"], evidence[home[0]])
    return result


def takes_to_check(groups: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """List passages where the recorded takes agree but a played one stands out."""
    return [
        {"stem": group["stem"], "start": take["start"], "duration": group["duration"]}
        for group in groups
        for take in group.get("takes", ())
        if take["status"] == "check"
    ]
