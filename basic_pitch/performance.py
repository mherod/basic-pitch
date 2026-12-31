"""Arrange separated notes for General MIDI playback without using audio samples."""

from bisect import bisect_left
from copy import deepcopy
from typing import Dict, Iterable, List, Mapping

import numpy as np
import pretty_midi

from basic_pitch.constants import CONTOURS_BINS_PER_SEMITONE
from basic_pitch.note_creation import NoteEvent
from basic_pitch.performance_backing import refine_backing
from basic_pitch.performance_bass_octaves import stabilize_bass
from basic_pitch.performance_brass import perform_brass
from basic_pitch.performance_chords import perform_chords, separate_ringing
from basic_pitch.performance_drums import perform_drums, trim_drum_tails
from basic_pitch.performance_horn import perform_horn
from basic_pitch.performance_overtones import perform_overtones
from basic_pitch.performance_pitch import perform_bass, perform_lead
from basic_pitch.performance_plucks import refine_plucks
from basic_pitch.performance_reed import remove_reed_bleed, separate_reed
from basic_pitch.performance_resonance import separate_resonance
from basic_pitch.performance_singing import refine_singing
from basic_pitch.performance_siren import perform_siren
from basic_pitch.performance_texture import perform_texture
from basic_pitch.performance_timbre import perform_noise, perform_other
from basic_pitch.performance_vocal_fx import perform_vocal_fx

RESOLUTION = 960


def _wide_wheel(part: pretty_midi.Instrument, bpm: float) -> None:
    """Set RPN 0,0 to an octave then deselect it. PrettyMIDI sorts simultaneous CCs by number."""
    tick = 60 / (bpm * RESOLUTION)
    for index, (cc, value) in enumerate(((101, 0), (100, 0), (6, 12), (38, 0), (101, 127), (100, 127))):
        part.control_changes.append(pretty_midi.ControlChange(cc, value, index * tick))
    part.control_changes.sort(key=lambda control: control.time)


def performance_events(part: pretty_midi.Instrument) -> List[NoteEvent]:
    """Rebuild note rows from the played track. CSV bends use Basic Pitch contour bins."""
    span = next((cc.value for cc in part.control_changes if cc.number == 6), 2)
    bends = sorted(part.pitch_bends, key=lambda bend: bend.time)
    times = [bend.time for bend in bends]
    events: List[NoteEvent] = []
    for note in sorted(part.notes, key=lambda n: n.start):
        start, end = bisect_left(times, note.start), bisect_left(times, note.end)
        offsets = [bend.pitch * span * CONTOURS_BINS_PER_SEMITONE / 8192 for bend in bends[start:end]]
        events.append((note.start, note.end, note.pitch, note.velocity / 127.0, offsets or None))
    return events


def _accompaniment(part: pretty_midi.Instrument, name: str, program: int, gain: float) -> pretty_midi.Instrument:
    backing = deepcopy(part)
    backing.name = name
    backing.program = program
    for note in backing.notes:
        note.velocity = max(1, round(note.velocity * gain))
    return backing


def _without_fragments(part: pretty_midi.Instrument, effect: pretty_midi.Instrument) -> pretty_midi.Instrument:
    """Keep lower accompaniment and notes that overlap the effect only briefly."""

    def fragment(note: pretty_midi.Note) -> bool:
        return any(
            note.pitch >= cue.pitch - 12
            and min(note.end, cue.end) - max(note.start, cue.start) >= 0.75 * (note.end - note.start)
            for cue in effect.notes
        )

    residual = deepcopy(part)
    residual.notes = [n for n in residual.notes if not fragment(n)]
    residual.pitch_bends = [
        b for b in residual.pitch_bends if b.pitch == 0 or any(n.start <= b.time <= n.end for n in residual.notes)
    ]
    return residual


def arrange(
    tracks: Mapping[str, pretty_midi.Instrument],
    audio: Mapping[str, np.ndarray],
    sample_rate: int,
    bpm: float,
    protected: Iterable[str] = (),
    tune_strength: float = 0.45,
) -> Dict[str, pretty_midi.Instrument]:
    """Return only replacements and extra parts. Never restore notes removed by the sound detector."""
    changes: Dict[str, pretty_midi.Instrument] = {}
    available = (tracks.keys() & audio.keys()) - set(protected)

    def add(key: str, part: pretty_midi.Instrument) -> None:
        while key in tracks or key in changes:
            key += "_fx"
        changes[key] = part

    if "drums" in available:
        drum = tracks["drums"]
        played = perform_drums(drum, audio["drums"], sample_rate, bpm)
        if played is drum:
            played = trim_drum_tails(drum)
        if played is not drum:
            changes["drums"] = played
        # A long sweep can migrate between stems as its spectrum changes.
        source = audio["drums"]
        if "vocals" in available and len(audio["vocals"]) == len(source):
            source = source + audio["vocals"]
        noise = perform_noise(source, sample_rate)
        if noise and noise.notes:
            _wide_wheel(noise, bpm)
            add("noise", noise)

    if "bass" in available and tracks["bass"].notes:
        bass = perform_bass(tracks["bass"], audio["bass"], sample_rate)
        if bass is tracks["bass"]:
            bass = stabilize_bass(bass, audio["bass"], sample_rate)
        if bass is not tracks["bass"] and bass.notes:
            changes["bass"] = bass

    if "guitar" in available and tracks["guitar"].notes:
        brass = perform_brass(tracks["guitar"], audio["guitar"], sample_rate)
        if brass is not tracks["guitar"]:
            changes["guitar"] = brass

    if "vocals" in available and tracks["vocals"].notes:
        residual, lead = perform_lead(tracks["vocals"], audio["vocals"], sample_rate)
        if lead and lead.notes:
            _wide_wheel(lead, bpm)
            add("lead", lead)
            changes["vocals"] = _accompaniment(residual, "Vocal cuts", 54, 0.83)
            # Short, infrequent plucks often double the lead in the separated guitar.
            if "guitar" in available and "guitar" not in changes and tracks["guitar"].notes:
                guitar = tracks["guitar"]
                duration = len(audio["guitar"]) / sample_rate
                if len(guitar.notes) < duration and np.median([n.end - n.start for n in guitar.notes]) < 0.25:
                    changes["guitar"] = _accompaniment(guitar, "Plucked echoes", 27, 0.69)
        else:
            vocal = perform_overtones(tracks["vocals"], audio["vocals"], sample_rate)
            if vocal is tracks["vocals"]:
                vocal = perform_vocal_fx(vocal, audio["vocals"], sample_rate)
                if vocal is not tracks["vocals"]:
                    _wide_wheel(vocal, bpm)
            if vocal is tracks["vocals"]:
                vocal = refine_singing(vocal, audio["vocals"], sample_rate, bpm, tune_strength)
            if vocal is not tracks["vocals"]:
                changes["vocals"] = vocal

    for key in ("piano", "guitar"):
        if key in available and key not in changes:
            source_part = tracks[key]
            if key == "guitar":
                # Chord consolidation can hide the sequence of partials that
                # identifies a single filtered sound.
                source_part, swells = separate_resonance(source_part, audio[key], sample_rate)
                if swells is not None:
                    add("resonance", swells)
            chords = perform_chords(source_part, audio[key], sample_rate)
            if chords is not tracks[key]:
                if key == "guitar":
                    chords, ringing = separate_ringing(chords, audio[key], sample_rate)
                    if ringing is not None:
                        add("ringing", ringing)
                changes[key] = chords

    if "other" in available:
        other, effects = perform_other(tracks["other"], audio["other"], sample_rate)
        if "airhorn" not in tracks or not tracks["airhorn"].notes:
            horn = perform_horn(audio["other"], sample_rate)
            if horn is not None:
                _wide_wheel(horn, bpm)
                add("horn", horn)
                other = _without_fragments(other, horn)
        siren = perform_siren(audio["other"], sample_rate)
        if siren is not None:
            _wide_wheel(siren, bpm)
            add("siren", siren)
            other = _without_fragments(other, siren)
        # Audio still contains any extracted effects. Their swells would move
        # the volume of the remaining backing part.
        if other is tracks["other"] and effects is None:
            other = perform_texture(other, audio["other"], sample_rate, bpm)
            other, reed = separate_reed(other, audio["other"], sample_rate, bpm)
            if reed is not None:
                add("reed", reed)
                if "guitar" in available:
                    guitar = changes.get("guitar", tracks["guitar"])
                    cleaned = remove_reed_bleed(guitar, reed, audio["guitar"], audio["other"], sample_rate)
                    if cleaned is not guitar:
                        changes["guitar"] = cleaned
            other = refine_backing(other, audio["other"], sample_rate, bpm)
        if other is not tracks["other"]:
            changes["other"] = other
        if effects and effects.notes:
            if effects.pitch_bends:
                _wide_wheel(effects, bpm)
            add("sweep", effects)
    if "guitar" in available and "other" in available:
        guitar = changes.get("guitar", tracks["guitar"])
        plucks = refine_plucks(guitar, audio["guitar"], sample_rate, bpm, other=audio["other"])
        if plucks is not guitar:
            changes["guitar"] = plucks
    return changes
