"""Let the recorded attacks decide when the notes of a struck or picked part begin.

A note decoder splits one ringing string into many short notes, and starts the others a little
early or late. The stem shows where a string was really struck. A note that repeats a sounding
pitch without an attack continues it. A note near an attack starts there, as loud as the attack.

A part that is mostly held keeps its notes. No pattern, tempo or style is assumed, and every
change is tried alone and in the full mix before it stays.
"""

from copy import copy, deepcopy
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pretty_midi
from scipy import ndimage, signal

_REACH = 0.045  # A decoder places most notes this close to their attack.
_HOLD = 0.12  # A longer rest before the same pitch is a rest that somebody played.
_SHARE = 0.5  # Of the strong attacks within two seconds.
_SOFT = 0.6
_LEAST = 0.03
_CHORD = 0.03
_SETUP = (6, 7, 10, 38, 100, 101)  # Range, volume and pan.


def find_picks(attacks: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return the times and strengths of the attacks in a curve with one value every 10 ms."""
    if not np.any(attacks):
        return np.zeros(0), np.zeros(0)
    peaks = signal.find_peaks(attacks, distance=5)[0]
    around = ndimage.percentile_filter(attacks, 95, 400)
    peaks = peaks[attacks[peaks] > np.maximum(_SHARE * around[peaks], 0.05 * attacks.max())]
    left, middle, right = (attacks[peaks + i] for i in (-1, 0, 1))
    shift = 0.5 * (left - right) / np.minimum(left - 2 * middle + right, -1e-9)
    return np.asarray((peaks + np.clip(shift, -0.5, 0.5)) / 100), attacks[peaks]


def _carry(track: pretty_midi.Instrument, before: np.ndarray, after: np.ndarray) -> None:
    """Move bends and expression with the last note that began before them. Before and after hold note starts."""
    order = np.argsort(before, kind="stable")
    before, after = before[order], after[order]
    # The messages that set a range or a level come first in the file, and stay there.
    setup = max([c.time for c in track.control_changes if c.number in _SETUP and c.time < 0.05], default=0.0)
    for event in (*track.pitch_bends, *track.control_changes):
        if event.time <= setup:
            continue
        # Half a millisecond allows for times that were rounded to MIDI ticks.
        last = int(np.searchsorted(before, event.time + 0.0005, side="right")) - 1
        moved = event.time + (after[last] - before[last] if last >= 0 else 0.0)
        if last + 1 < len(after):
            moved = min(moved, after[last + 1])
        event.time = float(max(moved, setup))
    track.pitch_bends.sort(key=lambda bend: bend.time)
    track.control_changes.sort(key=lambda control: control.time)


def settle_picks(
    track: pretty_midi.Instrument, attacks: np.ndarray, depth: float = 1.0, renew: bool = False
) -> pretty_midi.Instrument:
    """Return the track with its notes struck where the stem is struck, or the track itself.

    Depth says how closely loudness follows the attacks, from 0 to 1. With renew, an attack
    during a single held note strikes that note again, as on a bass.
    """
    times, strengths = find_picks(attacks)
    if len(times) < 4 or not track.notes:
        return track
    result = deepcopy(track)
    notes = sorted(result.notes, key=lambda n: (n.start, n.pitch))
    starts = np.array([note.start for note in notes])
    after = np.clip(np.searchsorted(times, starts), 1, len(times) - 1)
    nearest = np.where(np.abs(times[after - 1] - starts) < np.abs(times[after] - starts), after - 1, after)
    struck = np.abs(times[nearest] - starts) <= _REACH
    if struck.mean() < 0.5:
        return track
    # Keep the part's usual loudness, and let the attacks decide how it varies.
    usual = float(np.median([note.velocity for note in notes]))
    scale = (strengths / float(np.median(strengths[nearest[struck]]))) ** (0.5 * depth)
    velocities = np.clip(np.rint(usual * scale), max(1, round(usual / 3)), 127).astype(int)
    held: Dict[int, pretty_midi.Note] = {}
    kept: List[pretty_midi.Note] = []
    for note, near, hit in zip(notes, nearest, struck):
        last = held.get(note.pitch)
        if hit:
            note.start = float(min(times[near], note.end - _LEAST))
            note.velocity = int(velocities[near])
        elif last is not None and note.start - last.end < _HOLD:
            last.end = max(last.end, note.end)
            continue
        else:
            note.velocity = max(1, round(note.velocity * _SOFT))
        if last is not None and note.start - last.start < _REACH:
            last.end, last.velocity = max(last.end, note.end), max(last.velocity, note.velocity)
            continue
        if last is not None:
            last.end = min(last.end, note.start)
        kept.append(note)
        held[note.pitch] = note
    _carry(result, starts, np.array([note.start for note in notes]))
    result.notes = [*kept, *_renewed(kept, times, velocities)] if renew else kept
    return result


def _renewed(notes: Sequence[pretty_midi.Note], times: np.ndarray, velocities: np.ndarray) -> List[pretty_midi.Note]:
    """Cut single held notes at the attacks that no note plays, and return the notes that follow."""
    starts = np.sort([note.start for note in notes])
    added: List[pretty_midi.Note] = []
    for time, velocity in zip(times, velocities):
        if np.min(np.abs(starts - time)) <= _REACH:
            continue
        sounding = [note for note in (*notes, *added) if note.start < time < note.end]
        if len(sounding) == 1 and sounding[0].start + 0.06 < time < sounding[0].end - 0.04:
            added.append(pretty_midi.Note(int(velocity), sounding[0].pitch, float(time), sounding[0].end))
            sounding[0].end = float(time)
    return added


def sound_delay(track: pretty_midi.Instrument, attacks: np.ndarray) -> float:
    """Return how long after its notes a sound speaks, in seconds. The curve comes from its own render."""
    times, _ = find_picks(attacks)
    starts = np.unique([note.start for note in track.notes])
    if len(times) < 4 or not len(starts):
        return 0.0
    # A soft sound can reach its peak closer to the next note than to its own. Find the usual delay
    # first. Take the shortest that fits, since steady notes also fit one step later.
    lags = np.arange(-2, 16)
    frames = np.rint(100 * starts).astype(int)[:, None] + lags
    heard = np.where(frames < len(attacks), attacks[np.clip(frames, 0, len(attacks) - 1)], 0).mean(axis=0)
    usual = float(lags[np.argmax(heard >= 0.9 * heard.max())]) / 100
    after = np.clip(np.searchsorted(times, starts + usual), 1, len(times) - 1)
    gaps = np.stack([times[after - 1], times[after]]) - starts - usual
    nearest = np.take_along_axis(gaps, np.argmin(np.abs(gaps), axis=0)[None], axis=0)[0]
    near = nearest[np.abs(nearest) < 0.04]
    return usual + float(np.median(near)) if len(near) >= len(starts) / 4 else 0.0


def shift_notes(track: pretty_midi.Instrument, seconds: float) -> pretty_midi.Instrument:
    """Return a copy that starts each note earlier, to make up for a sound that speaks late."""
    result = deepcopy(track)
    last: Dict[int, pretty_midi.Note] = {}
    notes = sorted(result.notes, key=lambda n: n.start)
    before = np.array([note.start for note in notes])
    for note in notes:
        note.start = float(np.clip(note.start - seconds, 0.0, note.end - 0.01))
        if note.pitch in last:
            last[note.pitch].end = min(last[note.pitch].end, note.start)
        last[note.pitch] = note
    _carry(result, before, np.array([note.start for note in notes]))
    return result


def rock_guitars(track: pretty_midi.Instrument, hold: float) -> List[pretty_midi.Instrument]:
    """Split a guitar part between muted picks and driven guitars. Every note stays as it is.

    Notes held at least this long are driven. The lowest of a chord plays on the left, the highest
    on the right and the rest between them. Which side is which is a mixing choice. The stem is
    compared in mono, so it says nothing about width.
    """
    sounds = ((track.name, 28, None), ("Driven guitar left", 30, 15), ("Driven guitar right", 26, 113))
    parts = []
    for name, program, pan in (*sounds, ("Driven guitar middle", 29, 64)):
        part = copy(track)
        part.name, part.program, part.notes = name, program, []
        if pan is not None:
            others = [c for c in track.control_changes if c.number != 10]
            part.control_changes = [*others, pretty_midi.ControlChange(10, pan, 0.0)]
        parts.append(part)
    chords: List[List[pretty_midi.Note]] = []
    for note in sorted(track.notes, key=lambda n: (n.start, n.pitch)):
        if chords and note.start - chords[-1][0].start < _CHORD:
            chords[-1].append(note)
        else:
            chords.append([note])
    for chord in chords:
        driven = sorted((n for n in chord if n.end - n.start >= hold), key=lambda n: n.pitch)
        parts[0].notes += [n for n in chord if n.end - n.start < hold]
        for i, note in enumerate(driven):
            parts[1 if i == 0 else 2 if i == len(driven) - 1 else 3].notes.append(note)
    parts = [part for part in parts if part.notes]
    if parts:
        parts[0].name = track.name
    return parts


def plain_guitar(parts: Sequence[pretty_midi.Instrument], program: int) -> pretty_midi.Instrument:
    """Join the parts that rock_guitars split, and give them one sound again."""
    track = copy(parts[0])
    track.program = program
    track.notes = sorted((note for part in parts for note in part.notes), key=lambda n: (n.start, n.pitch))
    if parts[0].program != 28:
        # Only the muted part keeps the position that the track had before.
        track.control_changes = [c for c in track.control_changes if c.number != 10]
    return track
