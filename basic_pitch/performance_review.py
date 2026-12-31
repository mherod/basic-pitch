"""Find representative changes between two arrangements of the same recording."""

from typing import Any, Counter, Dict, List, Optional, Tuple

import numpy as np
import pretty_midi


def _parts(midi: pretty_midi.PrettyMIDI) -> Dict[str, pretty_midi.Instrument]:
    parts: Dict[str, pretty_midi.Instrument] = {}
    for part in midi.instruments:
        name = base = part.name or "Track"
        index = 1
        while name in parts:
            index += 1
            name = f"{base} ({index})"
        parts[name] = part
    return parts


def _profile(
    part: Optional[pretty_midi.Instrument],
) -> Tuple[Optional[Dict[str, Any]], Counter[Tuple[Any, ...]]]:
    """Count actual event differences, including changed notes with identical onset times."""
    events: Counter[Tuple[Any, ...]] = Counter()
    if part is None:
        return None, events
    ends: Dict[int, float] = {}
    overlaps = short = 0
    for note in sorted(part.notes, key=lambda n: n.start):
        previous = ends.get(note.pitch, 0.0)
        overlaps += int(note.start < previous)
        ends[note.pitch] = max(previous, note.end)
        short += int(not part.is_drum and note.pitch >= 80 and note.end - note.start < 0.18)
        # Record the release on its own. A longer or shorter note sounds the same at its onset.
        events[note.start, "note", note.pitch, note.velocity, part.program, part.is_drum] += 1
        events[note.end, "release", note.pitch, part.program, part.is_drum] += 1
    for cc in part.control_changes:
        events[cc.time, "cc", cc.number, cc.value] += 1
    for bend in part.pitch_bends:
        events[bend.time, "bend", bend.pitch] += 1
    return {
        "notes": len(part.notes),
        "program": int(part.program),
        "is_drum": bool(part.is_drum),
        "pitch_bends": len(part.pitch_bends),
        "control_changes": len(part.control_changes),
        "short_high_notes": short,
        "same_pitch_overlaps": overlaps,
    }, events


def review_performance(before: pretty_midi.PrettyMIDI, after: pretty_midi.PrettyMIDI) -> Dict[str, Any]:
    """Compare note, voice, pitch wheel and controller changes at their recorded times in seconds."""
    old, new = _parts(before), _parts(after)
    names = sorted(old.keys() | new.keys())
    notes = [n for part in (*old.values(), *new.values()) for n in part.notes]
    end = max(0.1, float(max((n.end for n in notes), default=0)))
    duration = min(3.1, end)
    frames = max(1, int(np.ceil(10 * end)))
    width = min(31, frames)
    tracks = {}
    # A controller can change every 5 ms. Limit its influence so a few
    # hundred changes in one held chord don't hide a short new solo part.
    weights = {"note": 1.0, "release": 0.5}
    scores = np.zeros((len(names), frames - width + 1))
    window = 0.25 + 0.75 * np.hanning(width + 2)[1:-1]
    for k, name in enumerate(names):
        left, a = _profile(old.get(name))
        right, b = _profile(new.get(name))
        tracks[name] = {"before": left, "after": right, "changed": left != right or a != b}
        if not tracks[name]["changed"]:
            continue
        audible = np.zeros(frames, dtype=bool)
        for part in (old.get(name), new.get(name)):
            if part is not None:
                for note in part.notes:
                    audible[int(note.start * 10) : int(np.ceil(note.end * 10))] = True
        motion = np.zeros(frames)
        for event, count in ((a - b) + (b - a)).items():
            # Place a release in the last frame where the note still sounds.
            frame = int(np.ceil(event[0] * 10)) - 1 if event[1] == "release" else int(event[0] * 10)
            if 0 <= frame < frames and audible[frame]:
                motion[frame] += count * weights.get(event[1], 0.06)
        scores[k] = np.convolve(np.minimum(motion, 2), window, mode="valid")
        scores[k] /= max(1.0, scores[k].max())

    # Cover different parts and sections. Exclude overlapping passages.
    priority = scores.copy()
    indices = np.arange(scores.shape[1])
    picks: List[int] = []
    while len(picks) < 5 and priority.any():
        # An exposed opening gives the listener a useful reference before
        # denser sections. Only include it if the performances differ there.
        best = 0 if not picks and np.any(scores[:, 0] >= 0.35) else int(priority.sum(axis=0).argmax())
        picks.append(best)
        priority[scores[:, best] > 0] *= 0.35
        # A repeating hook can win every time. Prefer other passages over
        # excerpts dominated by the same combination of changed parts.
        priority *= np.prod(1 - 0.9 * scores[scores[:, best] > 0.25], axis=0)
        distance = abs(indices - best)
        priority[:, distance <= width] = 0
        priority *= np.minimum(1.0, distance / max(width, frames / 8))
    if not picks:
        first = min((n.start for n in notes), default=0)
        picks = [max(0, min(int(first * 10) - 2, frames - width))]
    picks.sort()
    starts = [min(i / 10, end - duration) for i in picks]
    cues = [
        {"start": start, "tracks": [name for k, name in enumerate(names) if scores[k, i] > 0]}
        for start, i in zip(starts, picks)
    ]
    return {
        "changed": any(track["changed"] for track in tracks.values()),
        "tracks": tracks,
        "starts": starts,
        "duration": duration,
        "cues": cues,
    }
