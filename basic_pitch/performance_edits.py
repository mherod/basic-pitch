"""Prepare one reversible, local correction for a measured melodic passage."""

from copy import deepcopy
from math import isfinite
from typing import Optional

import pretty_midi

_EXPRESSION = 11
_LEGATO = 68


def _overlaps(part: pretty_midi.Instrument, left: pretty_midi.Note, right: pretty_midi.Note) -> bool:
    """Tell a chord from a legato join, where CC68 is held and the notes touch for an instant."""
    if left.end <= right.start:
        return False
    switches = [c for c in part.control_changes if c.number == _LEGATO and c.time <= right.start]
    held = bool(switches) and max(switches, key=lambda c: c.time).value >= 64
    return not held or left.end - right.start > 0.02


def edit_phrase(
    part: pretty_midi.Instrument,
    start: float,
    duration: float,
    *,
    shift_ms: int = 0,
    semitones: int = 0,
) -> Optional[pretty_midi.Instrument]:
    """Move a monophonic phrase later (+ms), earlier (-ms), or by a signed pitch interval.

    Work only on complete notes inside the measured window. Return None when a
    change would cut through legato playing or ambiguous channel automation.
    """
    stop = start + duration
    if part.is_drum or not isfinite(stop) or start < 0 or duration <= 0:
        return None
    if bool(shift_ms) == bool(semitones) or shift_ms not in range(-150, 151) or semitones not in range(-2, 3):
        return None

    ordered = sorted(range(len(part.notes)), key=lambda i: part.notes[i].start)
    notes = [part.notes[i] for i in ordered]
    inside = [i for i, n in enumerate(notes) if start < n.end and n.start < stop]
    if not inside or any(_overlaps(part, notes[i], notes[i + 1]) for i in inside[:-1]):
        return None

    offset = shift_ms / 1000.0
    left, right = inside[0], inside[-1]
    # Leave a gap at both joins so even a bend reset exactly at a boundary
    # belongs unambiguously to one side, including after MIDI tick rounding.
    while left <= right:
        first = min(notes[left].start, notes[left].start + offset)
        if first >= start and (left == 0 or first - notes[left - 1].end >= 0.01):
            break
        left += 1
    while left <= right:
        last = max(notes[right].end, notes[right].end + offset)
        if last <= stop and (right + 1 == len(notes) or notes[right + 1].start - last >= 0.01):
            break
        right -= 1
    if left > right:
        return None

    selected = notes[left : right + 1]
    if any(n.end <= n.start or not 0 <= n.pitch + semitones <= 127 for n in selected):
        return None

    # A sustained voice can cross a gap that looks safe from note-offs alone.
    for number in (64, 66):
        pedal = [c for c in part.control_changes if c.number == number and c.time <= last]
        prior = max((c for c in pedal if c.time < first), key=lambda c: c.time, default=None)
        if (prior is not None and prior.value >= 64) or any(c.time >= first and c.value >= 64 for c in pedal):
            return None

    result = deepcopy(part)
    if offset:
        # Bend and expression events share the channel. Keep patch setup in
        # place, and refuse to cross a stationary event in a rest.
        crossed = []
        for event in result.pitch_bends + result.control_changes:
            if not first <= event.time <= last:
                continue
            control = isinstance(event, pretty_midi.ControlChange)
            if control and event.number not in (_EXPRESSION, _LEGATO):
                if event.time == 0:
                    continue
                return None
            if any(n.start <= event.time <= n.end for n in selected):
                event.time += offset
            elif any(n.start + min(0, offset) <= event.time <= n.end + max(0, offset) for n in selected):
                if not control or event.number != _EXPRESSION:
                    return None
                crossed.append(event)
        if crossed:
            # Expression in a rest only shapes a release. Drop what the phrase now
            # covers, and start each note at the level it had before.
            held = [c for c in part.control_changes if c.number == _EXPRESSION]
            result.control_changes = [c for c in result.control_changes if not any(c is e for e in crossed)]
            for note in selected:
                prior = max((c for c in held if c.time <= note.start), key=lambda c: c.time, default=None)
                if prior is not None and prior.time < note.start:
                    start_at = note.start + offset
                    result.control_changes.append(pretty_midi.ControlChange(_EXPRESSION, prior.value, start_at))
            result.control_changes.sort(key=lambda c: c.time)

    for index in ordered[left : right + 1]:
        note = result.notes[index]
        note.start += offset
        note.end += offset
        note.pitch += int(semitones)
    return result
