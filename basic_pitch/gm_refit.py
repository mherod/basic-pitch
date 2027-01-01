"""Bring a saved performance closer to its recording with nothing but stock General MIDI sounds.

The drums come first, because the bass is judged on top of them. Each new version of a part is played at
the loudness of its stem, alone and with every other part as it was. It stays only if it comes closer to
both the stem and the recording. The new tracks then go into a copy of the saved file, where no other
track and no tempo changes, and that file has to come closer as well when it is played.
"""

from copy import copy
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Callable, Dict, Iterator, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import pretty_midi

from basic_pitch import performance_evaluation as ev
from basic_pitch.gm_bass import fit_bass
from basic_pitch.gm_drums import fit_drums, play_song
from basic_pitch.kit_check import EDGES, KEPT, PLACES, band_error, objection
from basic_pitch.performance_file import MELODIC, check_file
from basic_pitch.performance_stems import measure_loudness, resample
from basic_pitch.resonances import RATE, TICK, band_rms, fold, new_song

Tracks = List[pretty_midi.Instrument]
_DRUMS = 9
# A kit with a synth patch for each low tone: squares for the body, and something struck for the ring.
_KITS = ((0, (80, 80, 11, 11, 11)), (25, (80, 80, 108, 108, 108)), (25, (80, 80, 80, 11)))
_BASSES = (38, 39)
_SHORT = 0.35  # dB
MIX = {"mix": PLACES["mix"]}  # A whole song has no stem to be judged against.


class _Place(NamedTuple):
    features: ev._Features
    bands: np.ndarray


def _hear(wave: np.ndarray) -> _Place:
    """Measure stereo audio. Sounds that differ between the sides must not cancel."""
    frames = len(wave) * 100 // RATE
    return _Place(ev._features(resample(fold(wave), RATE, ev._RATE), frames), band_rms(wave, EDGES, 4)[:frames])


def _compare(place: _Place, wave: np.ndarray) -> Dict[str, Any]:
    heard = _hear(wave)
    found = ev._measure(place.features, heard.features, 0, len(place.bands))
    return {**{key: found[key] for key in KEPT}, "band_error": band_error(place.bands, heard.bands)}


def _louder(wave: np.ndarray, change: float) -> np.ndarray:
    return np.asarray(wave * 10 ** (change / 20), dtype=np.float32)


class PartCheck:
    """Judge versions of one part against its stem, and in the recording over parts that never change."""

    def __init__(self, stem: np.ndarray, song: np.ndarray, rest: np.ndarray) -> None:
        self.places = {"stem": _hear(stem), "mix": _hear(song)}
        self.rest = rest
        self.lufs = measure_loudness(stem, RATE)

    def level(self, wave: np.ndarray) -> Tuple[np.ndarray, float]:
        """Return the part as loud as its stem, and how much was missing in dB."""
        short = self.lufs - measure_loudness(wave, RATE)
        return _louder(wave, short), short

    def score(self, wave: np.ndarray) -> Dict[str, Any]:
        """Measure a version that is as loud as the stem."""
        sounds = {"stem": wave, "mix": wave + self.rest}
        return {
            "lufs": round(self.lufs, 2),
            **{name: _compare(place, sounds[name]) for name, place in self.places.items()},
        }


class SongCheck:
    """Judge a whole performance against the recording, always at the recording's loudness."""

    def __init__(self, song: np.ndarray) -> None:
        self.place, self.lufs = _hear(song), measure_loudness(song, RATE)

    def score(self, wave: np.ndarray) -> Dict[str, Any]:
        level = self.lufs - measure_loudness(wave, RATE)
        return {"lufs": round(self.lufs, 2), "mix": _compare(self.place, _louder(wave, level))}


def set_level(tracks: Sequence[pretty_midi.Instrument], lufs: float, samples: int) -> np.ndarray:
    """Turn the channel volumes until the tracks are this loud together. Return how they sound.

    Where a volume has no room left, the notes are struck harder. Drums keep their velocities, because
    some of their hits are at the top already and the others would catch up with them.
    """
    wave = play_song(tracks, samples)
    for _ in range(3):
        short = lufs - measure_loudness(wave, RATE)
        if abs(short) < 0.1:
            break
        for track in tracks:
            volumes = [control for control in track.control_changes if control.number == 7]
            if not volumes:
                volumes = [pretty_midi.ControlChange(7, 100, 0.0)]
                track.control_changes += volumes
            change = 10 ** (short / 40)
            loudest = max(volume.value for volume in volumes) * change
            for volume in volumes:
                volume.value = int(np.clip(round(volume.value * change), 1, 127))
            if loudest > 127.5 and not track.is_drum:
                harder = min(loudest / 127, 127 / max(note.velocity for note in track.notes))
                for note in track.notes:
                    note.velocity = min(127, round(note.velocity * harder))
        wave = play_song(tracks, samples)
    return wave


def _drum_versions(stem: np.ndarray, room: int) -> Iterator[Tuple[str, Callable[[], Tracks]]]:
    for kit, programs in _KITS:
        name = f"Kit {kit} with patches {', '.join(map(str, programs))}"
        yield name, lambda kit=kit, programs=programs: fit_drums(stem, kit, programs, room)  # type: ignore[misc]


def _bass_versions(stem: np.ndarray, room: int) -> Iterator[Tuple[str, Callable[[], Tracks]]]:
    for program in _BASSES:
        yield f"Patch {program}", lambda program=program: fit_bass(stem, program, room)  # type: ignore[misc]


_VERSIONS = {"drums": _drum_versions, "bass": _bass_versions}


def try_versions(
    part: str, stem: np.ndarray, room: int, check: PartCheck, played: np.ndarray
) -> Tuple[Dict[str, Any], Optional[Tuple[Tracks, np.ndarray]]]:
    """Play every version of a part. Return the report, with the tracks and the sound of the best one."""
    levelled, too_quiet = check.level(played)
    before = check.score(levelled)
    report: Dict[str, Any] = {"before": before, "trials": [], "selected": None}
    best = np.inf
    winner = None
    for name, build in _VERSIONS[part](stem, room):
        try:
            tracks = build()
        except ValueError as error:
            report["trials"].append({"name": name, "accepted": False, "reason": str(error)})
            continue
        if not any(track.notes for track in tracks):
            report["trials"].append({"name": name, "accepted": False, "reason": "No notes were found"})
            continue
        wave, short = check.level(set_level(tracks, check.lufs, len(stem)))
        after = check.score(wave)
        reason = objection(before, after)
        if short > max(too_quiet, 0.0) + _SHORT:
            reason = "Cannot be as loud as the part that it replaces"
        report["trials"].append(
            {"name": name, "accepted": reason is None, "reason": reason, "after": after, "short_db": round(short, 2)}
        )
        cost = after["stem"]["band_error"] + after["mix"]["band_error"]
        if reason is None and cost < best:
            best, winner = cost, (tracks, wave)
            report["selected"] = name
    return report, winner


def replace_tracks(
    score: Path, names: Sequence[str], tracks: Sequence[pretty_midi.Instrument], output: Path
) -> Dict[str, Any]:
    """Copy a saved file with new tracks in place of the named ones. Every other message stays as it is.

    Messages keep their order within a tick. A player has to get the number of a setting before its value,
    and PrettyMIDI would sort them the other way round.
    """
    import mido

    old = mido.MidiFile(str(score))
    clock = pretty_midi.PrettyMIDI(str(score))
    listed = [track.name for track in old.tracks]
    if old.type != 1 or any(listed.count(name) != 1 for name in names):
        raise ValueError(f"{score.name} needs one track for each of these names: {', '.join(names)}")
    kept = [track for track in old.tracks if track.name not in names]
    if any(message.type == "set_tempo" for track in old.tracks if track.name in names for message in track):
        raise ValueError("A part with the tempo of the song cannot be replaced")
    used = {message.channel for track in kept for message in track if hasattr(message, "channel")}
    free = [channel for channel in range(16) if channel not in used and channel != _DRUMS]
    ordered = sorted((track for track in tracks if track.notes), key=lambda track: bool(track.is_drum))
    drums = sum(track.is_drum for track in ordered)
    if drums > (_DRUMS not in used) or len(ordered) - drums > len(free):
        raise ValueError("The song has no channels left for these tracks")
    with TemporaryDirectory() as scratch:
        path = Path(scratch) / "new.mid"
        new_song(ordered).write(str(path))
        written = [track for track in mido.MidiFile(str(path)).tracks if any(hasattr(m, "channel") for m in track)]
    added = []
    for track, instrument in zip(written, ordered):
        channel = _DRUMS if instrument.is_drum else free.pop(0)
        moved, now, sent = mido.MidiTrack(), 0, 0
        for message in track:
            now += message.time
            tick = max(sent, int(clock.time_to_tick(now * TICK)))
            changes = {"channel": channel} if hasattr(message, "channel") else {}
            moved.append(message.copy(time=tick - sent, **changes))
            sent = tick
        added.append(moved)
    old.tracks = [*kept, *added]
    old.save(str(output))
    if mido.MidiFile(str(output)).tracks[: len(kept)] != kept:
        raise ValueError("Saving the file changed a track that should stay as it is")
    expected = copy(clock)
    expected.instruments = [*(track for track in clock.instruments if track.name not in names), *ordered]
    known = check_file(score, clock)["problems"]
    problems = [problem for problem in check_file(output, expected)["problems"] if problem not in known]
    if problems:
        raise ValueError("; ".join(problems))
    return {"replaced": list(names), "added": [track.name for track in ordered], "kept": [t.name for t in kept]}


def standard_kit(score: Path, output: Path) -> bool:
    """Copy a file with the one drum kit that every player has. Return whether that changes anything."""
    import mido

    midi = mido.MidiFile(str(score))
    changed = False
    for message in (message for track in midi.tracks for message in track):
        if message.type == "program_change" and message.channel == _DRUMS and message.program:
            message.program, changed = 0, True
    midi.save(str(output))
    return changed


def refit(
    score: Path,
    owners: Mapping[str, Sequence[str]],
    stems: Mapping[str, np.ndarray],
    song: np.ndarray,
    play: Callable[[Path, Optional[Sequence[str]]], np.ndarray],
    output: Path,
) -> Dict[str, Any]:
    """Try new drums and then a new bass. Save the performance with the ones that hold up, if any do.

    Args:
        score: The saved performance.
        owners: The names of the tracks that came from each stem.
        stems: Stereo stems at 44.1 kHz, as long as the song and with its balance.
        song: The recording in the same form, as loud as the performance.
        play: Plays a saved file, or only some of its tracks, in the same form.
        output: The file to write. It is left out if the recording is no closer than before.
    """
    midi = pretty_midi.PrettyMIDI(str(score))
    melodic = {track.name for track in midi.instruments if track.notes and not track.is_drum}
    band = play(score, None)
    current = band
    names: List[str] = []
    tracks: Tracks = []
    report: Dict[str, Any] = {"parts": {}}
    for part in ("drums", "bass"):
        own = owners.get(part, ())
        if part not in stems or not own or measure_loudness(stems[part], RATE) <= -60:
            continue
        played = play(score, own)
        check = PartCheck(stems[part], song, current - played)
        room = MELODIC - len(melodic - set(own)) - sum(not track.is_drum for track in tracks)
        found, winner = try_versions(part, stems[part], room, check, played)
        report["parts"][part] = found
        if winner is not None:
            current = current - played + winner[1]
            names += own
            tracks += winner[0]
            found["tracks"] = [track.name for track in winner[0] if track.notes]
    whole = SongCheck(song)
    report.update(accepted=False, before=whole.score(band))
    if not tracks:
        return {**report, "reason": "No new part came closer both alone and in the mix"}
    try:
        report["file"] = replace_tracks(score, names, tracks, output)
    except ValueError as error:
        output.unlink(missing_ok=True)
        return {**report, "reason": str(error)}
    report["after"] = whole.score(play(output, None))
    report["reason"] = objection(report["before"], report["after"], MIX)
    report["accepted"] = report["reason"] is None
    if not report["accepted"]:
        output.unlink()
        return report
    with TemporaryDirectory() as scratch:
        plain = Path(scratch) / "plain.mid"
        if standard_kit(output, plain):
            report["standard_kit"] = whole.score(play(plain, None))
    return report
