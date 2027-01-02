"""Write a performance so that every track keeps a channel of its own, and prove it from the file.

PrettyMIDI gives each track the next of fifteen melodic channels, and counts the drums as one of
them. With fifteen melodic tracks and the drums in the middle, the last track lands on the channel
of the first. Each then plays with the other's sound, volume and bends. Drums that come last take
nothing from the others.
"""

from copy import copy
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import pretty_midi

_DRUMS = 9
MELODIC = 15


def _release(track: pretty_midi.Instrument) -> pretty_midi.Instrument:
    """End each note before its own key is struck again. The first release would stop both notes."""
    held: Dict[int, pretty_midi.Note] = {}
    notes: List[pretty_midi.Note] = []
    changed = False
    for note in sorted(track.notes, key=lambda n: (n.start, n.pitch)):
        last = held.get(note.pitch)
        if last is not None and last.end > note.start:
            changed = True
            if note.start - last.start < 0.001:
                last.end, last.velocity = max(last.end, note.end), max(last.velocity, note.velocity)
                continue
            last.end = note.start
        held[note.pitch] = copy(note)
        notes.append(held[note.pitch])
    if not changed:
        return track
    result = copy(track)
    result.notes = notes
    return result


def release_keys(midi: pretty_midi.PrettyMIDI) -> pretty_midi.PrettyMIDI:
    """Return a shallow copy with the notes that a file can hold. A track without doubled keys stays the same object."""
    result = copy(midi)
    result.instruments = [track if track.is_drum else _release(track) for track in midi.instruments]
    return result


def order_tracks(midi: pretty_midi.PrettyMIDI) -> pretty_midi.PrettyMIDI:
    """Return a shallow copy without empty tracks or doubled keys, and with the drums at the end."""
    result = release_keys(midi)
    result.instruments = sorted((t for t in result.instruments if t.notes), key=lambda t: bool(t.is_drum))
    return result


def _read(track: Any) -> Dict[str, Any]:
    """Follow one track of a MIDI file as a synth would, message by message."""
    found: Dict[str, Any] = {"name": "", "channel": None, "program": None, "notes": 0, "bend_range": 2}
    channels = set()
    selected: List[Optional[int]] = [None, None]
    sounding = set()
    bent = False
    for message in track:
        if message.type == "track_name":
            found["name"] = message.name
        if message.is_meta or not hasattr(message, "channel"):
            continue
        channels.add(message.channel)
        if message.type == "program_change":
            found["program"] = message.program
        elif message.type == "note_on" and message.velocity > 0:
            found["notes"] += 1
            if message.note in sounding:
                found["doubled"] = found.get("doubled", 0) + 1
            sounding.add(message.note)
        elif message.type in ("note_on", "note_off"):
            sounding.discard(message.note)
        elif message.type == "pitchwheel" and message.pitch:
            bent = True
        elif message.type == "control_change":
            if message.control in (101, 100):
                selected[101 - message.control] = message.value
            elif message.control == 6 and selected == [0, 0]:
                found["bend_range"] = message.value
                if bent:
                    found["late_range"] = True
    found["channel"] = min(channels) if channels else None
    found["channels"] = len(channels)
    return found


def check_file(path: Union[Path, str], midi: pretty_midi.PrettyMIDI) -> Dict[str, Any]:
    """Read a saved file back, and list each way in which a synth would not play what was meant.

    Compare channels, programs, note counts and the range of each pitch wheel with the tracks in
    memory, and look for keys struck twice. The file must hold the tracks in the same order.
    """
    import mido

    tracks = [found for found in map(_read, mido.MidiFile(str(path)).tracks) if found["notes"]]
    problems: List[str] = []
    owners: Dict[int, str] = {}
    if len(tracks) != len(midi.instruments):
        problems.append(f"The file has {len(tracks)} tracks with notes instead of {len(midi.instruments)}")
    for found, track in zip(tracks, midi.instruments):
        name, channel = track.name, found["channel"]
        if found["channels"] != 1 or (channel == _DRUMS) != bool(track.is_drum):
            problems.append(f"{name} is on the wrong channel")
        elif not track.is_drum and channel in owners:
            problems.append(f"{name} shares channel {channel + 1} with {owners[channel]}")
        owners.setdefault(channel, name)
        if found["program"] != track.program:
            problems.append(f"{name} has program {found['program']} instead of {track.program}")
        if found["notes"] != len(track.notes):
            problems.append(f"{name} has {found['notes']} notes instead of {len(track.notes)}")
        if "doubled" in found and not track.is_drum:
            problems.append(f"{name} strikes {found['doubled']} keys that still sound")
        wanted = next((control.value for control in track.control_changes if control.number == 6), 2)
        if "late_range" in found:
            problems.append(f"{name} bends before its range is set")
        elif any(bend.pitch for bend in track.pitch_bends) and found["bend_range"] != wanted:
            problems.append(f"{name} bends by {found['bend_range']} semitones instead of {wanted}")
    listed = [{key: found[key] for key in ("name", "channel", "program", "notes", "bend_range")} for found in tracks]
    free = max(0, MELODIC - len(owners.keys() - {_DRUMS}))
    return {"tracks": listed, "melodic_channels_free": free, "problems": problems}


def write_midi(midi: pretty_midi.PrettyMIDI, path: Union[Path, str]) -> Dict[str, Any]:
    """Save the tracks with the drums last, then read the file back and report what it holds."""
    ordered = order_tracks(midi)
    ordered.write(str(path))
    return check_file(path, ordered)
