"""Choose how a performance sounds by playing each option and comparing it with its stem.

Every choice here starts from notes that are already decided. A route is another way to
split the same singing between tracks. A sound is another General MIDI program, with the
expression or velocities that suit it. The full mix has a veto over both.

These are measurements. They narrow the options down, and a listener still has to agree.
"""

from concurrent.futures import ThreadPoolExecutor
from copy import copy
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pretty_midi
from pretty_midi import Instrument as Track
from pretty_midi import PrettyMIDI as Midi
from scipy import signal

from basic_pitch import performance_evaluation as ev
from basic_pitch import performance_stems as stems
from basic_pitch.kit_check import KitCheck, band_error, band_levels, levels_at, objection
from basic_pitch.performance_hits import RATE, audition_kits, compare_hits, hit_match, shape_velocities
from basic_pitch.performance_picks import shift_notes, sound_delay
from basic_pitch.performance_render import play_tracks
from basic_pitch.performance_voice import (
    VOICES,
    audition_voices,
    compare_voice,
    match_expression,
    voice_distance,
    voice_spectra,
)
from basic_pitch.pulse_kit import NoPulse, beat_clock, build_pulse_kit, find_pulse_kit, measure_delay
from basic_pitch.soundfont import Preset, remaining_generators, write_soundfont
from basic_pitch.source_instruments import InstrumentSamples, sample_instrument
from basic_pitch.source_kit import build_kit, lift_part
from basic_pitch.stem_identity import BOWED, STRINGS
from basic_pitch.vocal_slices import sample_voice

_VOLUME = 7
_LEGATO = 68
_PRESENCE = (1200, 4000)

_Option = Tuple[Dict[str, Any], Track]


def swap_tracks(midi: Midi, old: Sequence[str], new: Sequence[Track]) -> Midi:
    """Return a shallow copy with some tracks replaced where the first of them stood."""
    result = copy(midi)
    at = next((i for i, t in enumerate(midi.instruments) if t.name in old), len(midi.instruments))
    kept = [(i, t) for i, t in enumerate(midi.instruments) if t.name not in old]
    result.instruments = [t for i, t in kept if i < at] + list(new) + [t for i, t in kept if i >= at]
    return result


class MixCheck:
    """Compare full mixes with the recording, decoded once."""

    def __init__(self, source: Path) -> None:
        self.source = source
        self.wave = ev._decode(source)
        self.ref = ev._features(self.wave)

    def recording(self) -> np.ndarray:
        """Return the recording in mono at 32 kHz. The features need only half of that."""
        return ev._decode(self.source, RATE)

    def listen(self, midi: Midi, fonts: Sequence[Path] = ()) -> ev._Features:
        wave = stems.resample(play_tracks(midi, midi.instruments, RATE, fonts), RATE, ev._RATE)
        return ev._features(wave, len(self.ref.active))

    def measure(self, midi: Midi, fonts: Sequence[Path] = ()) -> Dict[str, Any]:
        return ev._measure(self.ref, self.listen(midi, fonts), 0, len(self.ref.active))


def _brief(scores: Mapping[str, Any]) -> Dict[str, Any]:
    """Keep the mix measurements that a choice depends on."""
    return {key: scores[key] for key in ("timing", "pitch", "coverage")}


def _harm(old: Mapping[str, Any], new: Mapping[str, Any], tolerance: float = 0.01) -> Optional[str]:
    """Name the first mix measurement that a change makes clearly worse."""
    for key, label in (("timing", "attack match"), ("pitch", "pitch match"), ("coverage", "sound coverage")):
        if old[key] is not None and (new[key] is None or new[key] < old[key] - tolerance):
            return f"Lower {label} in the full mix"
    return None


def _average(values: Sequence[Optional[float]]) -> float:
    return float(np.mean([value or 0.0 for value in values]))


def _same_voice(wave: np.ndarray, glides: Sequence[pretty_midi.Note], sung: Sequence[pretty_midi.Note]) -> bool:
    """Tell whether the glides have the singer's tone. Without enough evidence, assume they do not.

    A synth lead in the vocal stem keeps a spectrum of its own. Compare each glide with its
    nearest sung notes, and expect about the distance that the sung notes keep between
    themselves. Slides are louder and more open than an average syllable, so allow a fifth more.
    """
    spectra = voice_spectra(wave, len(wave) // (ev._RATE // 100))

    def tones(notes: Sequence[pretty_midi.Note]) -> np.ndarray:
        rows = []
        for note in notes:
            block = spectra[round(note.start * 100) : round(note.end * 100)]
            if len(block) >= 5 and block.max() > spectra.max() - 40:
                mean = block.mean(axis=0)
                mean = np.maximum(mean, mean.max() - 40)
                rows.append(mean - mean.mean())
        return np.array(rows)

    a, b = tones(glides), tones(sung)
    if not len(a) or len(b) < 12:
        return False

    def nearest(x: np.ndarray, skip: int) -> np.ndarray:
        distance = np.sqrt(np.mean((x[:, None] - b[None]) ** 2, axis=2))
        return np.asarray(np.sort(distance, axis=1)[:, skip : skip + 4].mean(axis=1))

    return bool(np.median(nearest(a, 0)) <= 1.2 * np.percentile(nearest(b, 1), 75))


def choose_route(item: stems.StemReference, midi: Midi, check: MixCheck) -> Tuple[str, List[Dict[str, Any]]]:
    """Play each way of splitting a stem, and choose the one closest to it alone and in the mix.

    A route without the separate lead cannot win unless the glides have the singer's own tone,
    and it follows them about as well. If they do, one voice should not change instrument in
    the middle of a phrase, so that route wins a near tie.
    """
    low = stems.resample(item.samples, item.rate, ev._RATE)
    ref = ev._features(low)
    count = len(ref.active)
    line = stems.track_melody(low, "melody")
    names = list(item.routes)
    leads = {track.name: track for route in item.routes.values() for key, track in route.items() if key != item.stem}
    cues = [note for track in leads.values() for note in track.notes]
    glides = np.zeros(count, dtype=bool)
    for note in cues:
        glides[round(note.start * 100) : round(note.end * 100)] = True
    main = item.routes[names[0]][item.stem]
    apart = [n for n in main.notes if not glides[round(n.start * 100) : round(n.end * 100)].any()]
    same = _same_voice(low, cues, apart)

    def audition(name: str) -> Dict[str, Any]:
        tracks = [track for track in item.routes[name].values() if track.notes]
        candidate = swap_tracks(midi, [n for n in item.after if n not in item.others], tracks)
        beside = [track for track in midi.instruments if track.name in item.others]
        wave = stems.resample(stems.play_stem(candidate, [*tracks, *beside], count), RATE, ev._RATE)
        scores = ev._measure(ref, ev._features(wave, count), 0, count)
        played = stems.track_melody(wave, "melody")
        contour = stems.compare_contours(line, played, np.ones(count, dtype=bool))
        slides = stems.compare_contours(line, played, glides)
        mix = _brief(check.measure(candidate))
        alone = [scores["timing"], scores["pitch"], scores["coverage"], stems.followed(contour)]
        return {
            "route": name,
            "tracks": [track.name for track in tracks],
            "stem": {k: scores[k] for k in ("timing", "pitch", "coverage", "missing_seconds")},
            "melody": contour,
            "glide_match": stems.followed(slides),
            "mix": mix,
            "score": round(0.6 * _average(alone) + 0.4 * _average([*mix.values()]), 4),
        }

    with ThreadPoolExecutor(3) as pool:
        trials = list(pool.map(audition, names))
    best = max(trial["glide_match"] for trial in trials)
    for trial in trials:
        trial["reason"] = ""
        if not set(leads) <= set(trial["tracks"]):
            if not same:
                trial["reason"] = "The glides may be another instrument"
            elif trial["glide_match"] < best - 0.1:
                trial["reason"] = "Loses the pitch of the glides"
        # The first route plays already. A gain in the stem does not make up for harm in the mix.
        trial["reason"] = trial["reason"] or _harm(trials[0]["mix"], trial["mix"]) or ""
    allowed = [trial for trial in trials if not trial["reason"]]

    def preference(trial: Dict[str, Any]) -> float:
        """Routes come in order of preference. A later one needs a clear lead."""
        whole = not set(leads) <= set(trial["tracks"])
        return float(trial["score"]) - (0.0 if whole else 0.005 * (1 + trials.index(trial)))

    chosen = max(allowed, key=preference)
    for trial in trials:
        trial["chosen"] = trial is chosen
        trial["reason"] = trial["reason"] or ("Closest to the stem and the mix" if trial is chosen else "Less close")
    return str(chosen["route"]), trials


def _above(part: np.ndarray, rest: np.ndarray, rate: int, edges: Tuple[float, float]) -> float:
    """Return how far a part stands above the others in one band, in dB."""
    band = signal.butter(2, (edges[0], min(edges[1], 0.45 * rate)), btype="bandpass", fs=rate, output="sos")
    a, b = (stems.loudness(signal.sosfilt(band, wave), rate) for wave in (part, rest))
    return a - b


def _set_volume(part: Track, volume: int) -> Track:
    result = copy(part)
    kept = [c for c in part.control_changes if c.number != _VOLUME]
    result.control_changes = [pretty_midi.ControlChange(_VOLUME, volume, 0.0), *kept]
    return result


def balance(
    part: Track, midi: Midi, item: stems.StemReference, backing: np.ndarray, fonts: Sequence[Path] = ()
) -> Tuple[Track, Dict[str, float]]:
    """Set a part as far above the others as its stem is above the rest of the recording.

    Backing is the sum of the other stems. Also report how far the part stands out from 1.2
    to 4 kHz, where words and attacks are clear.
    """
    rest = [t for t in midi.instruments if t.name not in item.after and t.notes]
    if not rest or not np.any(item.samples) or not np.any(backing):
        return part, {}
    edges = (40, 12000) if part.is_drum else (150, 6500)
    ours = play_tracks(midi, [_set_volume(part, 100)], RATE, fonts)
    theirs = play_tracks(midi, rest, RATE, fonts)
    change = _above(item.samples, backing, item.rate, edges) - _above(ours, theirs, RATE, edges)
    # A channel's level follows 40 log10(volume / 127), and starts at 100.
    volume = int(np.clip(round(100 * 10 ** (change / 40)), 40, 127))
    presence = _above(ours, theirs, RATE, _PRESENCE) + 40 * float(np.log10(volume / 100))
    return _set_volume(part, volume), {
        "volume": volume,
        "presence_above_rest_db": round(presence, 2),
        "recorded_presence_above_rest_db": round(_above(item.samples, backing, item.rate, _PRESENCE), 2),
    }


def _backing(references: Sequence[stems.StemReference], stem: str) -> np.ndarray:
    others = [r.samples for r in references if r.stem != stem]
    return np.sum(others, axis=0) if others else np.zeros(1)


def _voice_track(item: Optional[stems.StemReference], midi: Midi) -> Optional[Track]:
    """Find the sung line. Other automation, such as a vocal effect's, needs its own sound.

    A vocal stem without clear singing has no sung line, whatever its track is called.
    """
    if item is None or item.sung is False:
        return None
    for track in _own_tracks(item, midi):
        numbers = {c.number for c in track.control_changes}
        if not track.is_drum and track.program in VOICES and numbers <= {_VOLUME, 11, _LEGATO}:
            return track
    return None


def _drum_track(item: Optional[stems.StemReference], midi: Midi) -> Optional[Track]:
    return next((track for track in _own_tracks(item, midi) if track.is_drum), None)


def _own_tracks(item: Optional[stems.StemReference], midi: Midi) -> List[Track]:
    """List a sounding stem's tracks. Leave out a name that two tracks share."""
    if item is None or not np.any(item.samples):
        return []
    names = [track.name for track in midi.instruments]
    return [t for t in midi.instruments if t.name in item.after and t.notes and names.count(t.name) == 1]


def _settle(
    midi: Midi,
    name: str,
    options: Sequence[Tuple[Dict[str, Any], Track]],
    finish: Callable[[Dict[str, Any], Track], Tuple[Track, Optional[str]]],
    check: MixCheck,
    current: Dict[str, Any],
    target: str,
) -> Tuple[Midi, Dict[str, Any]]:
    """Keep the closest option that improves the part without harming the full mix."""
    settled = False
    for trial, candidate in options:
        trial.update(chosen=False, reason="Less close")
        if settled:
            continue
        candidate, reason = finish(trial, candidate)
        if reason is None:
            option = swap_tracks(midi, [name], [candidate])
            measured = trial["mix"] = trial.get("mix") or _brief(check.measure(option))
            reason = _harm(current, measured)
            if reason is None:
                midi, current, settled = option, measured, True
        trial.update(chosen=reason is None, reason=reason or f"Closest to the recorded {target}")
    return midi, current


def _hear_kit(
    wide: np.ndarray, ref: ev._Features, wave: np.ndarray, part: Track
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Compare a kit's hits with the recorded ones, and its attacks on their own.

    The attack measurements do not depend on the level of the part.
    """
    count = len(ref.active)
    timing = ev._measure(ref, ev._features(stems.resample(wave, RATE, ev._RATE), count), 0, count)["timing"]
    onsets = np.array([round(note.start * RATE) for note in part.notes])
    blocks = [np.concatenate([x[a : a + RATE // 33] for a in onsets]) for x in (wide, wave)]
    above = [stems.loudness(block, RATE) - stems.loudness(x, RATE) for block, x in zip(blocks, (wide, wave))]
    attacks = {"timing": timing, "above_part_db": round(above[1], 2), "recorded_above_part_db": round(above[0], 2)}
    return compare_hits(wide, wave, part), attacks


def _bowed_audio(item: stems.StemReference) -> np.ndarray:
    """Return the bowed phrases of a stem, and silence between them."""
    wave = stems.resample(item.samples, item.rate, ev._RATE)
    gate = np.zeros(len(wave), dtype=np.float32)
    for passage in item.passages:
        if passage.kind == "bowed":
            gate[round(passage.start * ev._RATE) : round(passage.end * ev._RATE)] = 1
    return np.asarray(wave * gate)


def _choose_strings(
    midi: Midi, references: Sequence[stems.StemReference], check: MixCheck
) -> Tuple[Midi, Optional[Dict[str, Any]]]:
    """Give every track of a bowed line the same sound, even if separation moved it between stems.

    The level of each track follows its own stem, but the sound has to suit all of them.
    """
    homes = [(t, item) for item in references for t in _own_tracks(item, midi) if t.name.startswith(BOWED)]
    if not homes:
        return midi, None
    names = [track.name for track, _ in homes]
    clips = [_bowed_audio(item) for _, item in homes]
    size = max(len(clip) for clip in clips)
    recorded = np.sum([np.pad(clip, (0, size - len(clip))) for clip in clips], axis=0)

    def play(*tracks: Track) -> np.ndarray:
        return stems.resample(play_tracks(midi, tracks, RATE), RATE, ev._RATE)

    def audition(program: int) -> Tuple[Dict[str, Any], List[Track]]:
        tracks = []
        for (track, _), clip in zip(homes, clips):
            candidate = copy(track)
            candidate.program = program
            tracks.append(match_expression(candidate, clip, play))
        scores = compare_voice(recorded, play(*tracks))
        return {"program": program, "sound": pretty_midi.program_to_instrument_name(program), **scores}, tracks

    with ThreadPoolExecutor(4) as pool:
        options = [option for option in pool.map(audition, STRINGS) if "tone_db" in option[0]]
    if not options:
        return midi, None
    # The ensemble comes first, so another sound has to be clearly closer.
    options.sort(key=lambda option: voice_distance(option[0]) + (0.3 if option[0]["program"] != STRINGS[0] else 0.0))
    current, settled = _brief(check.measure(midi)), False
    report = {"track": names[0], "tracks": names, "before": compare_voice(recorded, play(*(t for t, _ in homes)))}
    for trial, tracks in options:
        trial.update(chosen=False, reason="Less close")
        if settled:
            continue
        option = swap_tracks(midi, names, tracks)
        trial["mix"] = _brief(check.measure(option))
        reason = _harm(current, trial["mix"])
        if reason is None:
            midi, settled = option, True
        trial.update(chosen=settled, reason=reason or "Closest to the recorded strings")
    return midi, {**report, "mix_before": current, "trials": [t for t, _ in options]}


def choose_sounds(
    midi: Midi, references: Sequence[stems.StemReference], check: MixCheck
) -> Tuple[Midi, Dict[str, Any], Dict[str, List[Tuple[Dict[str, Any], Track]]]]:
    """Give the sung line, the strings and the drums the General MIDI sounds closest to their stems.

    Notes keep their pitch and time. Velocity, expression, volume and program can change. The
    original sound stays if no other is clearly closer. Also return every option by stem, so a
    listener can hear the ones that were not chosen.
    """
    by_stem = {item.stem: item for item in references}
    singer, drummer = _voice_track(by_stem.get("vocals"), midi), _drum_track(by_stem.get("drums"), midi)

    def recorded(stem: str, rate: int) -> np.ndarray:
        return stems.resample(by_stem[stem].samples, by_stem[stem].rate, rate)

    def sing(track: Track) -> np.ndarray:
        return stems.resample(play_tracks(midi, [track], RATE), RATE, ev._RATE)

    def strike(track: Track, rate: int = RATE) -> np.ndarray:
        return play_tracks(midi, [track], rate)

    with ThreadPoolExecutor(2) as pool:
        voices = pool.submit(audition_voices, singer, recorded("vocals", ev._RATE), sing) if singer else None
        kits = pool.submit(audition_kits, drummer, recorded("drums", RATE), strike) if drummer else None
        singing: List[_Option] = voices.result() if voices else []
        striking: List[_Option] = kits.result() if kits else []
    report: Dict[str, Any] = {}
    midi, bowed = _choose_strings(midi, references, check)
    if bowed:
        report["strings"] = bowed
    current = _brief(check.measure(midi)) if singing or striking else {}

    if singer and singing:
        backing = _backing(references, "vocals")
        old = compare_voice(recorded("vocals", ev._RATE), sing(singer))
        levels = balance(singer, midi, by_stem["vocals"], backing)[1]
        # The part has not been rebalanced yet. Report its level as it was.
        if levels:
            levels["presence_above_rest_db"] = round(
                levels["presence_above_rest_db"] - 40 * float(np.log10(levels.pop("volume") / 100)), 2
            )

        def phrase(trial: Dict[str, Any], candidate: Track) -> Tuple[Track, Optional[str]]:
            if old and voice_distance(trial) > voice_distance(old) - 0.5:
                return candidate, "No closer to the recorded voice"
            candidate, found = balance(candidate, midi, by_stem["vocals"], backing)
            trial.update(found)
            return candidate, None

        report["vocals"] = {"track": singer.name, "before": {**old, **levels}, "mix_before": current}
        midi, current = _settle(midi, singer.name, singing, phrase, check, current, "voice")
        report["vocals"]["trials"] = [trial for trial, _ in singing]

    if drummer and striking:
        wide, before = recorded("drums", RATE), drummer
        ref = ev._features(recorded("drums", ev._RATE))
        first, alone = _hear_kit(wide, ref, strike(before), before)

        def weigh(option: _Option) -> _Option:
            """Judge a kit at the level of the recorded one. A louder kit can pass for better timing."""
            trial, candidate = option
            candidate = shape_velocities(candidate, wide, strike(candidate))
            candidate, found = balance(candidate, midi, by_stem["drums"], _backing(references, "drums"))
            shaped, attacks = _hear_kit(wide, ref, strike(candidate), before)
            heard = _brief(check.measure(swap_tracks(midi, [before.name], [candidate])))
            score = _average([hit_match(shaped), *heard.values()])
            trial.update(found, shaped=shaped, attacks=attacks, mix=heard, score=round(score, 4))
            return trial, candidate

        def hit(trial: Dict[str, Any], candidate: Track) -> Tuple[Track, Optional[str]]:
            keys = ("tone_db", "decay_db", "level_db")
            if sum(trial["shaped"][k] for k in keys) >= 0.97 * sum(first[k] for k in keys):
                return candidate, "No closer to the recorded hits"
            if (trial["attacks"]["timing"] or 0) < (alone["timing"] or 0) - 0.02:
                return candidate, "Lower attack match against its stem"
            return candidate, None

        with ThreadPoolExecutor(3) as pool:
            striking = list(pool.map(weigh, striking))
        # The default kit wins a near tie.
        striking.sort(key=lambda option: -option[0]["score"] - (0.003 if option[0]["program"] == before.program else 0))
        report["drums"] = {"track": before.name, "before": {**first, "attacks": alone}, "mix_before": current}
        midi, _ = _settle(midi, before.name, striking, hit, check, current, "hits")
        report["drums"]["trials"] = [trial for trial, _ in striking]
    return midi, report, {"vocals": singing, "drums": striking}


def save_auditions(
    midi: Midi,
    options: Mapping[str, Sequence[Tuple[Dict[str, Any], Track]]],
    evidence: Mapping[str, stems.StemEvidence],
    folder: Path,
) -> List[Dict[str, str]]:
    """Write each sound that was not chosen as a solo, at the loudness of the stem's other auditions."""
    jobs = [
        (stem, trial, track)
        for stem in options
        if stem in evidence
        for trial, track in options[stem][:4]
        if not trial["chosen"]
    ]

    def save(job: Tuple[str, Dict[str, Any], Track]) -> Dict[str, str]:
        stem, trial, track = job
        name = f"{stem}-{trial['program']}.mp3"
        stems.encode_audition(play_tracks(midi, [track], RATE), RATE, evidence[stem].level_db, folder / name)
        return {"stem": stem, "sound": trial["sound"], "file": f"{folder.name}/{name}", "note": trial["reason"]}

    if jobs:
        folder.mkdir(exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        return list(pool.map(save, jobs))


def _settle_samples(midi: Midi, item: stems.StemReference, font: Path, check: MixCheck) -> Tuple[Midi, List[Any]]:
    """Fit sampled drum hits to their stem. Keep a change that is closer alone and no worse in the mix.

    A sampled kick holds its own ring, so a track that adds the ring can play it twice. A sample
    also has its attack a few milliseconds sooner or later than the kit it replaces.
    """
    ref = ev._features(stems.resample(item.samples, item.rate, ev._RATE))
    count = len(ref.active)

    def hear(version: Midi, names: Sequence[str]) -> ev._Features:
        tracks = [t for t in version.instruments if t.name in names and t.notes]
        return ev._features(stems.resample(stems.play_stem(version, tracks, count, [font]), RATE, ev._RATE), count)

    def scores(measured: Mapping[str, Any]) -> Dict[str, Any]:
        return {key: measured[key] for key in ("timing", "pitch", "coverage")}

    kit = next(t for t in midi.instruments if t.name in item.after and t.is_drum)
    late = sound_delay(kit, hear(midi, [kit.name]).attacks) - sound_delay(kit, ref.attacks)
    versions: List[Tuple[Dict[str, Any], str, List[Track]]] = []
    if any(t.name == "Kick tails" and t.notes for t in midi.instruments):
        versions.append(({"change": "Without the added kick ring"}, "Kick tails", []))
    if 0.002 <= abs(late) <= 0.015:
        change = {"change": "Start of each hit", "delay_ms": round(1000 * late, 1)}
        versions.append((change, kit.name, [shift_notes(kit, late)]))
    solo, mix = (scores(ev._measure(ref, hear(midi, item.after), 0, count)), scores(check.measure(midi, [font])))
    report = []
    for change, name, tracks in versions:
        candidate = swap_tracks(midi, [name], tracks)
        alone = scores(ev._measure(ref, hear(candidate, item.after), 0, count))
        trial: Dict[str, Any] = {**change, "stem": {"before": solo, "after": alone}}
        reason = None
        if _average(list(alone.values())) <= _average(list(solo.values())):
            reason = "No closer to its stem"
        else:
            whole = scores(check.measure(candidate, [font]))
            trial["mix"] = {"before": mix, "after": whole}
            reason = _harm(mix, whole)
            if reason is None:
                midi, solo, mix = candidate, alone, whole
        report.append(
            {**trial, "accepted": reason is None, "reason": reason or "Closer alone, and no worse in the mix"}
        )
    return midi, report


def _layer_hits(
    midi: Midi,
    item: stems.StemReference,
    wide: np.ndarray,
    backing: np.ndarray,
    font: Path,
    instruments: Sequence[Preset],
    check: MixCheck,
) -> Tuple[Midi, Dict[str, Any]]:
    """Try a kit with many layers, if a programmed kick lets each sound be heard alone.

    It plays its own part, with the hits found in the stem. It replaces the smaller kit in the
    font only if it is closer at the same loudness, alone and over the same other parts. Then it
    takes its level from the recording, if that is closer in the mix too.
    """
    old = next(t for t in midi.instruments if t.name in item.after and t.is_drum)
    try:
        kit = find_pulse_kit(wide, beat_clock(midi))
    except NoPulse as why:
        return midi, {"accepted": False, "reason": f"Not tried. {why}"}
    preset, part, layers = build_pulse_kit(kit, old)
    trial_font = font.with_name(f"{font.stem}-layers.sf2")
    # This version removes the extra kick ring but must keep every other sampled instrument.
    retained = [p for p in instruments if p.bank != 128 and p.name != "Kick tails"]
    if remaining_generators([*retained, preset]) < 0:
        return midi, {"accepted": False, "reason": "The extra drum layers would exceed the SoundFont limit"}
    write_soundfont(trial_font, "Basic Pitch source sounds", [*retained, preset])
    try:
        heard = KitCheck(item, midi, check.recording(), [font])
        delay = measure_delay(kit, wide, play_tracks(midi, [part], RATE, [trial_font]))
        part = shift_notes(part, delay)
        before = heard.score(midi, [font])
        # A sample holds its own ring, so a track that adds the ring would play it twice.
        names = [t.name for t in midi.instruments if t is old or t.name == "Kick tails"]
        level = stems.measure_loudness(heard.play(swap_tracks(midi, names, [part]), [trial_font]), RATE)
        volume = next((c.value for c in old.control_changes if c.number == _VOLUME), 100)
        volume = int(np.clip(round(volume * 10 ** ((before["lufs"] - level) / 40)), 1, 127))
        candidate = swap_tracks(midi, names, [_set_volume(part, volume)])
        after = heard.score(candidate, [trial_font])
        reason = objection(before, after)
        levels: Dict[str, Any] = {}
        if reason is None:
            trial_font.replace(font)
            placed, found = balance(_set_volume(part, volume), candidate, item, backing, [font])
            louder = swap_tracks(candidate, [part.name], [placed])
            own = heard.score(louder, [font])["mix"]
            if own["band_error"] < after["mix"]["band_error"] and own["timing"] >= after["mix"]["timing"] - 0.001:
                candidate, levels = louder, {"balanced": {**found, "mix": own}}
    finally:
        trial_font.unlink(missing_ok=True)
    return candidate if reason is None else midi, {
        **levels,
        "accepted": reason is None,
        "reason": reason or "Closer alone and in the mix, at the same loudness",
        "delay_ms": round(1000 * delay, 2),
        "layers": layers,
        "evidence": kit.report,
        "lufs": after["lufs"],
        **{place: {"before": before[place], "after": after[place]} for place in ("stem", "mix")},
    }


def _choose_samples(
    midi: Midi, tracks: List[Track], item: stems.StemReference, natural: List[Preset], focused: List[Preset]
) -> Tuple[bool, float, Dict[str, Any]]:
    """Compare the same notes twice. A sharper attack must not cost the part its sustain."""
    source = stems.resample(item.samples, item.rate, RATE)
    ref = ev._features(stems.resample(source, RATE, ev._RATE))
    count = len(ref.active)
    source = np.pad(source, (0, count * RATE // 100 - len(source)))
    top = min(RATE, item.rate) / 2
    bands, level = band_levels(source, top), stems.loudness(source, RATE)

    def listen(bank: List[Preset], path: Path) -> Tuple[Dict[str, Any], float]:
        write_soundfont(path, "Instrument check", bank)
        wave = stems.play_stem(midi, tracks, count, [path])
        features = ev._features(stems.resample(wave, RATE, ev._RATE), count)
        match: Dict[str, Any] = _brief(ev._measure(ref, features, 0, count))
        match["band_error"] = band_error(bands, levels_at(wave, level, top))
        return match, level - stems.loudness(wave, RATE)

    with TemporaryDirectory() as tmp:
        a, a_level = listen(natural, Path(tmp) / "natural.sf2")
        b, b_level = listen(focused, Path(tmp) / "focused.sf2")

    def score(found: Dict[str, Any]) -> float:
        return sum(value or 0.0 for value in _brief(found).values()) - float(found["band_error"])

    use = score(b) > score(a) + 0.01 and _harm(a, b, 0.02) is None
    return use, b_level if use else a_level, {"natural": a, "focused": b, "chosen": "focused" if use else "natural"}


_Recording = Callable[[stems.StemReference], Tuple[np.ndarray, int]]


def _sample_parts(
    midi: Midi,
    references: Sequence[stems.StemReference],
    singer: Optional[Track],
    presets: List[Preset],
    report: Dict[str, Any],
    recording: Optional[_Recording],
    compare: bool,
) -> Midi:
    """Give each instrument a program of its own. Never take a program from an unsampled track."""
    programs = [p.program for p in presets if p.bank == 0] + [t.program for t in midi.instruments if not t.is_drum]
    owners = [name for item in references for name in item.after]
    changes: Dict[str, Track] = {}
    levels: Dict[str, float] = {}
    for item in references:
        tracks = _own_tracks(item, midi)
        candidates = [
            t
            for t in tracks
            if not t.is_drum
            and t is not singer
            and not (item.stem == "vocals" and not item.sung and t.program in VOICES)
        ]
        if not candidates:
            continue
        samples, rate = recording(item) if recording else (item.samples, item.rate)
        entry = report.setdefault(item.stem, {})
        captured: List[InstrumentSamples] = []
        skipped: List[Dict[str, Any]] = []
        for part in candidates:
            # Keep the GM timbre when possible. Otherwise try its family first.
            free = (p for p in range(128) if p not in programs)
            program = int(part.program)
            if programs.count(program) > 1:
                program = min(free, key=lambda p: (p // 8 != part.program // 8, abs(p - part.program)), default=-1)
            try:
                if owners.count(part.name) != 1:
                    raise ValueError("More than one stem claims this track")
                if program < 0:
                    raise ValueError("No free program for this track")
                track = copy(part)
                track.program = program
                captured.append(sample_instrument(track, tracks, samples, rate, item.ignored))
            except ValueError as error:
                skipped.append({"track": part.name, "skipped": str(error)})
                continue
            programs.append(program)
            changes[part.name] = track
        del samples
        selected = [instrument.preset() for instrument in captured]
        group = [instrument.part for instrument in captured]
        if compare and group and len(group) == len(tracks) and len(item.samples) >= item.rate // 10:
            # A stem may hold several instruments. Hear them together and set their level only once.
            focused = [instrument.preset(focused=True) for instrument in captured]
            use, levels[item.stem], entry["comparison"] = _choose_samples(midi, group, item, selected, focused)
            if use:
                selected = focused
        presets.extend(selected)
        entry["instruments"] = [instrument.describe(p) for instrument, p in zip(captured, selected)] + skipped
        if group and "sound" not in entry:
            if "skipped" in entry:
                entry["voice_skipped"] = entry.pop("skipped")
            entry["sound"] = "Recorded notes from " + ", ".join(track.name for track in group)
            if len(group) == 1:
                entry.update(track=group[0].name, program=group[0].program)
    result = copy(midi)
    result.instruments = [changes.get(t.name, t) for t in midi.instruments]
    _level_instruments(result, levels, report)
    return result


def _level_instruments(midi: Midi, levels: Mapping[str, float], report: Dict[str, Any]) -> None:
    """Match the recorded balance across stems without changing expression or the main score."""
    if len(levels) < 2:
        return
    centre = float(np.median(list(levels.values())))
    for stem, difference in levels.items():
        scale = 10 ** (float(np.clip(difference - centre, -24, 12)) / 40)
        for info in report[stem]["instruments"]:
            if "program" not in info:
                continue
            track = next(t for t in midi.instruments if t.name == info["track"])
            # The track is our copy. Preserve the original automation, including silence.
            controls = list(track.control_changes)
            if not any(c.number == _VOLUME and c.time == 0 for c in controls):
                controls.insert(0, pretty_midi.ControlChange(_VOLUME, 100, 0))
            track.control_changes = [
                (
                    pretty_midi.ControlChange(_VOLUME, min(127, round(c.value * scale)), c.time)
                    if c.number == _VOLUME
                    else c
                )
                for c in controls
            ]
            info["volume"] = next(c.value for c in track.control_changes if c.number == _VOLUME)


def build_source_sounds(
    midi: Midi,
    references: Sequence[stems.StemReference],
    font: Path,
    check: Optional[MixCheck] = None,
    drums: Optional[np.ndarray] = None,
    recording: Optional[_Recording] = None,
) -> Tuple[Optional[Midi], Dict[str, Any]]:
    """Write a local instrument file whose sounds follow this recording, and return MIDI that plays it.

    The voice plays recorded slices. The kit samples individual hits. Every other instrument plays
    short notes from its stem. The optional recording reader supplies full-quality stereo,
    one stem at a time. Drums is the mono drum stem at 32 kHz. With a full mix check, fit
    the instrument levels and try a kit with more layers.
    """
    by_stem = {item.stem: item for item in references}
    presets: List[Preset] = []
    report: Dict[str, Any] = {}
    replaced: List[Tuple[str, Track]] = []
    singer, drummer = _voice_track(by_stem.get("vocals"), midi), _drum_track(by_stem.get("drums"), midi)
    if drummer:
        item = by_stem["drums"]
        if drums is None:
            drums = stems.resample(item.samples, item.rate, RATE)
        lifted = lift_part(drummer, drums)
        presets.append(build_kit(lifted, drums, RATE))
        replaced.append(("drums", lifted))
        report["drums"] = {
            "track": drummer.name,
            "sound": "Single hits sampled from the drum stem",
            "program": int(drummer.program),
        }
    vocal = by_stem.get("vocals")
    if vocal is not None and vocal.sung is False:
        report["vocals"] = {"skipped": "No clear singing in the vocal stem"}
    result = _sample_parts(midi, references, singer, presets, report, recording, check is not None)
    if singer and vocal is not None:
        # Build the largest preset last, when the other instruments' sizes and programs are known.
        used = {t.program for t in result.instruments if t is not singer and not t.is_drum}
        program = next((p for p in (singer.program, *VOICES, *range(128)) if p not in used), None)
        entry = report.setdefault("vocals", {"track": singer.name})
        try:
            if vocal.sung is None:
                raise ValueError("Nothing could confirm that this stem holds singing")
            if program is None:
                raise ValueError("No free program for the singer")
            samples, rate = recording(vocal) if recording else (vocal.samples, vocal.rate)
            voice, preset, slices = sample_voice(midi, singer, samples, rate, program, presets)
            del samples
            presets.append(preset)
            replaced.insert(0, ("vocals", voice))
            entry.update(track=singer.name, sound="Recorded vocal slices", program=int(program), slices=slices)
        except ValueError as error:
            entry["voice_skipped" if "sound" in entry else "skipped"] = str(error)
    if not presets:
        return None, report
    write_soundfont(font, "Basic Pitch source sounds", presets)
    for stem, track in replaced:
        if track.is_drum:
            wide = stems.resample(by_stem[stem].samples, by_stem[stem].rate, RATE)
            track = shape_velocities(track, wide, play_tracks(midi, [track], RATE, [font]))
        result = swap_tracks(result, [track.name], [track])
    for stem, track in replaced:
        track = next(t for t in result.instruments if t.name == track.name)
        track, levels = balance(track, result, by_stem[stem], _backing(references, stem), [font])
        report[stem].update(levels)
        result = swap_tracks(result, [track.name], [track])
    if drummer and drums is not None and check is not None:
        item, kit = by_stem["drums"], report["drums"]
        result, kit["fitted"] = _settle_samples(result, item, font, check)
        result, kit["layered"] = _layer_hits(result, item, drums, _backing(references, "drums"), font, presets, check)
        if kit["layered"]["accepted"]:
            kit["sound"] = "Layered hits sampled from the drum stem"
        # Either drum check can retire the extra kick ring. The small kit still needs its bank updated.
        if any(p.name == "Kick tails" for p in presets) and not any(t.name == "Kick tails" for t in result.instruments):
            if not kit["layered"]["accepted"]:
                write_soundfont(font, "Basic Pitch source sounds", [p for p in presets if p.name != "Kick tails"])
            kit["instruments"] = [i for i in kit.get("instruments", []) if i["track"] != "Kick tails"]
    return result, report


def measure_source_sounds(
    midi: Midi,
    references: Sequence[stems.StemReference],
    font: Path,
    evidence: Mapping[str, stems.StemEvidence],
    check: MixCheck,
) -> Dict[str, Any]:
    """Measure the local sounds in the same way as the General MIDI ones, and save solos beside the font."""
    result: Dict[str, Any] = {"mix": check.measure(midi, [font])}
    for number, item in enumerate(references):
        tracks = [t for t in midi.instruments if t.name in item.after and t.notes]
        if item.stem not in evidence or not tracks:
            continue
        low = stems.resample(item.samples, item.rate, ev._RATE)
        ref = ev._features(low)
        count = len(ref.active)
        wave = stems.play_stem(midi, tracks, count, [font])
        played = stems.resample(wave, RATE, ev._RATE)
        entry = ev._measure(ref, ev._features(played, count), 0, count)
        if item.stem == "bass" or (item.stem == "vocals" and item.sung is not False):
            role = "bass" if item.stem == "bass" else "melody"
            line, sung = (stems.track_melody(x, role) for x in (low, played))
            entry["melody"] = stems.compare_contours(line, sung, np.ones(count, dtype=bool))
            if role == "melody":
                entry["sound"] = compare_voice(low, played)
        elif item.stem == "drums":
            kit = next((t for t in tracks if t.is_drum), None)
            # A drum stem can hold only a sweep of noise, which plays on a melodic track.
            if kit is not None:
                entry["hits"] = compare_hits(stems.resample(item.samples, item.rate, RATE), wave, kit)
        # A custom stem name must not change the output directory or replace the full mix.
        safe = item.stem if re.fullmatch(r"(?!mix$)[a-z0-9_]+", item.stem) else f"stem-{number}"
        entry["file"] = f"{safe}-enhanced.mp3"
        result[item.stem if item.stem != "mix" else "stem/mix"] = entry
        stems.encode_audition(wave, RATE, evidence[item.stem].level_db, font.with_name(entry["file"]))
    return result
