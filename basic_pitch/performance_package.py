"""Export one portable listening session from a single performance transcription."""

from copy import copy
import json
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union
from zipfile import ZIP_DEFLATED, ZIP_STORED, BadZipFile, ZipFile

import numpy as np
import pretty_midi

from basic_pitch.bank_free import list_auditions, list_editions, rebuild
from basic_pitch.inference import save_note_events
from basic_pitch.performance import performance_events
from basic_pitch.performance_comparison import render_comparison, transcode_source
from basic_pitch.performance_corrections import correct_performance
from basic_pitch.performance_evaluation import _decode, _select, evaluate_audio
from basic_pitch.performance_file import release_keys, write_midi
from basic_pitch.performance_hits import RATE
from basic_pitch.performance_mixer import RATE as MIXER_RATE
from basic_pitch.performance_mixer import (
    Edition,
    list_parts,
    midi_edition,
    other_guitar,
    read_stem,
    save_mixer,
    stem_files,
)
from basic_pitch.performance_page import write_review_page
from basic_pitch.performance_probes import report_probes
from basic_pitch.performance_render import play_tracks, render_performances
from basic_pitch.performance_review import review_performance
from basic_pitch.performance_sounds import (
    MixCheck,
    build_source_sounds,
    choose_route,
    choose_sounds,
    measure_source_sounds,
    save_auditions,
    swap_tracks,
)
from basic_pitch.performance_stems import (
    StemEvidence,
    StemReference,
    compare_stems,
    encode_audition,
    loudness,
    renamed,
    resample,
)
from basic_pitch.performance_takes import check_riffs, takes_to_check
from basic_pitch.performance_trials import try_edits
from basic_pitch.sound_events import SoundEvent, save_sound_events
from basic_pitch.stems import StemTranscriptionResult, replay_result, riff_report
from basic_pitch.tempo_map import song_bpm

_FOLDERS = (PurePosixPath("."), PurePosixPath("parts"), PurePosixPath("stems"))


def _destination(source: Path, output: Path) -> Path:
    return output / (source.stem + "_basic_pitch")


def check_destinations(sources: Sequence[Union[Path, str]], output: Path, overwrite: bool) -> None:
    """Fail before separation if two inputs would write the same package or replace an input."""
    targets = [_destination(Path(source), output) for source in sources]
    if len({p.name.casefold() for p in targets}) != len(targets):
        raise ValueError("Choose inputs with distinct file stems for each performance package")
    inputs = [Path(source).resolve() for source in sources]
    for target in targets:
        if target.is_symlink() or (target.exists() and (not overwrite or not target.is_dir())):
            raise FileExistsError(f"Performance package already exists: {target}")
        if any(target.resolve() in source.parents for source in inputs):
            raise ValueError(f"An input is inside the output package: {target}")


def _obsolete(stage: Path, target: Path) -> List[Path]:
    """List files the previous run archived and this run no longer creates. Leave out any edited since."""
    obsolete: List[Path] = []
    try:
        with ZipFile(target / "package.zip") as archive:
            for entry in archive.infolist():
                file = target / entry.filename
                if PurePosixPath(entry.filename).parent not in _FOLDERS:
                    continue
                if (stage / entry.filename).exists() or file.is_symlink() or file.parent.is_symlink():
                    continue
                if file.is_file() and file.stat().st_size == entry.file_size:
                    if file.read_bytes() == archive.read(entry):
                        obsolete.append(file)
    except (BadZipFile, OSError):
        return []  # Without a readable archive, no file is known to be ours.
    return obsolete


def _publish(stage: Path, target: Path, overwrite: bool) -> None:
    """Publish only after both renders and the archive succeed. Preserve unrelated files on refresh."""
    if not target.exists():
        stage.rename(target)
        return
    if not overwrite or target.is_symlink():
        raise FileExistsError(f"Performance package already exists: {target}")
    files = [file for file in stage.rglob("*") if file.is_file()]
    for file in files:
        dest = target / file.relative_to(stage)
        folders = [folder for folder in dest.parents if target in folder.parents]
        if dest.is_dir() or any(f.is_symlink() or (f.exists() and not f.is_dir()) for f in folders):
            raise FileExistsError(f"Cannot write performance output: {dest}")
    obsolete = _obsolete(stage, target)
    for file in files:
        dest = target / file.relative_to(stage)
        dest.parent.mkdir(parents=True, exist_ok=True)
        file.replace(dest)
    for file in obsolete:
        file.unlink()
        print(f"Removed {file}, which the new arrangement no longer includes")


def _replay(
    parts: Mapping[str, StemTranscriptionResult], midi: pretty_midi.PrettyMIDI, names: Iterable[str]
) -> Dict[str, StemTranscriptionResult]:
    """Bring the results of changed tracks into line with the MIDI. Add a result for each new track."""
    played = {track.name: track for track in midi.instruments if track.name in set(names)}
    tempo = song_bpm(midi)
    known = {part.instrument.name for part in parts.values()}
    parts = dict(parts)
    for name in played.keys() - known:
        key = name.lower().replace(" ", "_")
        while key in parts:
            key += "_fx"
        parts[key] = StemTranscriptionResult(key, played[name], [])
    return {
        name: (
            replay_result(part, played[part.instrument.name], tempo)
            if part.instrument.notes and part.instrument.name in played
            else part
        )
        for name, part in parts.items()
    }


def _route(
    midi: pretty_midi.PrettyMIDI,
    parts: Mapping[str, StemTranscriptionResult],
    references: Sequence[StemReference],
    check: MixCheck,
) -> Tuple[pretty_midi.PrettyMIDI, Dict[str, StemTranscriptionResult], List[StemReference], Dict[str, Any]]:
    """Play the ways a stem can be split between tracks. Keep the closest."""
    parts = dict(parts)
    tempo = song_bpm(midi)
    chosen: List[StemReference] = []
    report: Dict[str, Any] = {}
    for item in references:
        if len(item.routes) > 1:
            print(f"Comparing {len(item.routes)} ways to play the {item.stem} stem...")
            name, trials = choose_route(item, midi, check)
            report[item.stem] = {"chosen": name, "trials": trials}
            tracks = {key: track for key, track in item.routes[name].items() if track.notes}
            for key in {key for route in item.routes.values() for key in route} - set(tracks):
                parts.pop(key, None)
            for key, track in tracks.items():
                result = parts.get(key, StemTranscriptionResult(key, track, []))
                parts[key] = replay_result(result, track, tempo)
            others = item.others
            midi = swap_tracks(midi, [n for n in item.after if n not in others], list(tracks.values()))
            item = renamed(item, [*(track.name for track in tracks.values()), *others])
        chosen.append(item)
    return midi, parts, chosen, report


def _evaluate(
    source: Path,
    stage: Path,
    references: Sequence[StemReference],
    before: pretty_midi.PrettyMIDI,
    after: pretty_midi.PrettyMIDI,
) -> Tuple[Dict[str, Any], Dict[str, StemEvidence]]:
    """Measure the staged renders, then every stem against all of its own tracks."""
    report = evaluate_audio(source, stage / "before.mp3", stage / "performance.mp3")
    if not references:
        return report, {}
    (stage / "stems").mkdir(exist_ok=True)
    report["stems"], evidence = compare_stems(references, before, after, stage / "stems")
    report["issues"] = _select(
        [*report["issues"], *(issue for stem in report["stems"].values() for issue in stem["issues"])]
    )
    return report, evidence


def _save_source_sounds(
    stage: Path,
    after: pretty_midi.PrettyMIDI,
    references: Sequence[StemReference],
    evidence: Mapping[str, StemEvidence],
    check: MixCheck,
    stems_dir: Optional[Path] = None,
) -> Tuple[List[Dict[str, str]], Optional[Edition]]:
    """Add a local instrument made from this recording. Nothing here goes into the ZIP."""
    folder = stage / "sounds"
    folder.mkdir(exist_ok=True)
    font = folder / "source-sounds.sf2"
    files = stem_files(stems_dir)

    def recording(item: StemReference) -> Tuple[np.ndarray, int]:
        path = files.get(item.stem.lower())
        return (read_stem(path), MIXER_RATE) if path else (item.samples, item.rate)

    file = files.get("drums")
    drums = resample(read_stem(file).mean(axis=1), MIXER_RATE, RATE) if file else None
    midi, parts = build_source_sounds(after, references, font, check, drums, recording)
    if midi is None:
        print("No instrument could use sounds from this recording")
        return [], None
    made = [item for item in references if "sound" in parts.get(item.stem, {})]
    report = {f"stem/{key}" if key in ("file", "measured") else key: value for key, value in parts.items()}
    report["file"] = write_midi(midi, folder / "source-sounds.mid")
    measured = measure_source_sounds(midi, made, font, evidence, check)
    report["measured"] = measured
    level = loudness(_decode(stage / "performance.mp3"), 16000)
    wave = play_tracks(midi, midi.instruments, 44100, [font], mono=False)
    encode_audition(wave, 44100, level, folder / "mix-enhanced.mp3")
    (folder / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    note = "Local only. Made from this recording"
    options = [{"stem": "mix", "sound": "Source sounds", "file": "sounds/mix-enhanced.mp3", "note": note}]
    labels = {}
    for item in made:
        stem = item.stem
        audition = measured.get(stem if stem != "mix" else "stem/mix", {}).get("file")
        if audition:
            options.append({"stem": stem, "sound": parts[stem]["sound"], "file": f"sounds/{audition}", "note": note})
        labels[stem] = "Sampled"
        if stem == "vocals" and "slices" in parts[stem]:
            labels[stem] = "Vocal slices"
        elif stem == "drums" and "track" in parts[stem]:
            labels[stem] = "Source hits"
    played = {track.name for track in midi.instruments if track.notes}
    tracks = {item.stem: [n for n in item.after if n in played] for item in references if item.stem in labels}
    return options, midi_edition(midi, tracks, labels, font, like="original")


def save_package(
    source: Path,
    output: Path,
    before: pretty_midi.PrettyMIDI,
    after: pretty_midi.PrettyMIDI,
    parts: Mapping[str, StemTranscriptionResult],
    riffs: Dict[str, Any],
    sample_rate: int,
    wav: bool,
    overwrite: bool,
    sounds: Optional[Sequence[SoundEvent]] = None,
    references: Sequence[StemReference] = (),
    corrections: bool = True,
    allow_pitch: bool = True,
    match_sounds: bool = True,
    source_sounds: bool = False,
    style: str = "default",
    stems_dir: Optional[Path] = None,
    studies: Optional[Mapping[str, Mapping[str, Any]]] = None,
    bank_free: bool = False,
) -> None:
    """Keep the source recording separate from the rendered comparison and its portable archive.

    The references hold the separated stems and the tracks made from each. They decide between
    ways to play a stem, choose sounds, and check every part alone. With corrections, small edits
    are tested as well, and the rock style adds other guitar and bass sounds to them. The mixer
    takes stereo stems from stems_dir. The studies go into the probe report with every edit that
    was tried. Every exported file describes the final performance. With bank_free, a local folder
    holds a General MIDI file with new drums and bass, and a synth version without samples.
    With source_sounds, the mixer also builds a stereo Live kit from the separated drums.
    """
    target = _destination(source, output)
    if not after.instruments:
        raise ValueError(f"No playable notes detected in {source.name}")
    for name, part in parts.items():
        if part.instrument.notes and ("/" in name or "\\" in name):
            raise ValueError(f"Invalid stem name: {name}")
    references = [item for item in references if np.any(item.samples)]
    with TemporaryDirectory(dir=output, prefix=".basic-pitch-") as tmp:
        stage = Path(tmp) / "package"
        (stage / "parts").mkdir(parents=True)
        choices: Dict[str, Any] = {}
        tried: Dict[str, Any] = {}
        check = MixCheck(source) if references else None
        if check is not None:
            after, parts, references, choices["routes"] = _route(after, parts, references, check)
        if check is not None and match_sounds:
            print("Comparing voice and drum sounds with their stems...")
            after, choices["sounds"], tried = choose_sounds(after, references, check)
            resounded = [n for choice in choices["sounds"].values() for n in choice.get("tracks", [choice["track"]])]
            parts = _replay(parts, after, resounded)
        # The right kit comes first. A corrected hit on the wrong kit can measure worse than a wrong hit.
        if check is not None and corrections:
            print("Looking for lost attacks, split notes and uneven drum hits...")
            after, references, choices["edits"] = try_edits(after, references, check, style)
            edited = [edit for edit in choices["edits"] if edit["accepted"]]
            parts = _replay(parts, after, [n for edit in edited for n in edit.get("tracks", [edit["track"]])])
        # The MIDI writer releases a held key when it is struck again. Use the same
        # notes for the review, mixer, and CSV without changing the caller's tracks.
        before = release_keys(before)
        played = release_keys(after)
        released = {new.name for old, new in zip(after.instruments, played.instruments) if old is not new}
        after = played
        # A display name alone must never create a new file in parts/.
        released.intersection_update(part.instrument.name for part in parts.values())
        if released:
            parts = _replay(parts, after, released)
        if released or any(choices.values()):
            riffs = riff_report(parts, after)
        # A louder arrangement must not make the unchanged bass and drums quieter in B than in A.
        render_performances(
            [
                (before, None, stage / "before.mp3"),
                (after, stage / "performance.wav" if wav else None, stage / "performance.mp3"),
            ],
            sample_rate,
        )
        print("Checking the timing and pitch of both renders against the recording...")
        evaluation, evidence = _evaluate(source, stage, references, before, after)
        origins = {item.stem: item.after for item in references}
        repeats = check_riffs(riffs["riffs"], after, origins, evidence) if evidence else riffs["riffs"]
        attempts: List[Dict[str, Any]] = []
        if corrections and evidence:
            after, attempts = correct_performance(
                source,
                before,
                after,
                evidence,
                stage,
                sample_rate,
                wav,
                allow_pitch=allow_pitch,
                takes=takes_to_check(repeats),
            )
        changed = {attempt["part"] for attempt in attempts if attempt["accepted"]}
        if changed:
            # The staged audio already plays the kept edits. Bring the measurements and parts into line.
            after = release_keys(after)
            evaluation, evidence = _evaluate(source, stage, references, before, after)
            parts = _replay(parts, after, changed)
            riffs = riff_report(parts, after)
            repeats = check_riffs(riffs["riffs"], after, origins, evidence)
        riffs = {**riffs, "riffs": repeats}

        saved = {
            name: write_midi(midi, stage / name) for name, midi in (("before.mid", before), ("performance.mid", after))
        }
        bpm = song_bpm(after)
        for name, part in parts.items():
            if not part.instrument.notes:
                continue
            # Each part keeps every tempo of the song, so that its bars line up with the full file.
            solo = copy(after)
            solo.instruments = [part.instrument]
            saved[f"parts/{name}.mid"] = write_midi(solo, stage / "parts" / f"{name}.mid")

        # Export the played velocities and wheel ranges, including unmodified tracks.
        events = [event for track in after.instruments for event in performance_events(track)]
        save_note_events(sorted(events, key=lambda e: (e[0], e[2])), stage / "performance.csv")
        if sounds is not None:
            save_sound_events(sounds, stage / "sound_events.csv")
        review = review_performance(before, after)
        review.update(
            bpm=bpm,
            resolution=after.resolution,
            notes=len(events),
            comparison_order=["before", "performance"],
            corrections={"enabled": corrections, "attempts": attempts},
            evaluation=evaluation,
            choices=choices,
            files=saved,
        )
        settings = {"corrections": corrections, "match_sounds": match_sounds, "style": style}
        probes = report_probes(review, studies or {}, settings)
        for name, data in (("riffs", riffs), ("review", review), ("probes", probes)):
            (stage / f"{name}.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        render_comparison(
            stage / "before.mp3",
            stage / "performance.mp3",
            stage / "comparison.mp3",
            review["starts"],
            review["duration"],
        )
        write_review_page(stage / "index.html", source.stem, review, repeats=repeats)
        # Archive only the generated performance. The local source copy, its stems and any
        # instrument made from them stay out of the ZIP.
        files = sorted(file for file in stage.rglob("*") if file.is_file())
        with ZipFile(stage / "package.zip", "x") as archive:
            for file in files:
                compression = ZIP_STORED if file.suffix == ".mp3" else ZIP_DEFLATED
                archive.write(file, file.relative_to(stage).as_posix(), compress_type=compression)
        transcode_source(source, stage / "source.mp3")
        for item in references:
            path = stage / "stems" / f"{item.stem}-source.mp3"
            encode_audition(item.samples, item.rate, evidence[item.stem].level_db, path)
        auditions = save_auditions(after, tried, evidence, stage / "sounds")
        mixes: List[Dict[str, Any]] = []
        # A listener can pick another sound for the same notes, whichever one measured better.
        guitar = next((item.after for item in references if item.stem == "guitar"), ())
        second = other_guitar(after, guitar, choices.get("edits", ()))
        others = dict([second]) if second else {}
        if check is not None and source_sounds:
            print("Building local sounds from this recording...")
            options, local_sounds = _save_source_sounds(stage, after, references, evidence, check, stems_dir)
            auditions += options
            others = {"sampled": local_sounds, **others} if local_sounds else others
        if references and bank_free:
            print("Rebuilding the drums and bass with stock sounds, and every part with a synth...")
            folder = stage / "bank-free"
            level = loudness(_decode(stage / "performance.mp3"), 16000)
            found = rebuild(stage / "performance.mid", references, stems_dir, source, folder, level_db=level)
            auditions += list_auditions(found, folder.name)
            others = {**list_editions(folder, found, list_parts(after, references)), **others}
        if references:
            print("Building a mixer with the original stems...")
            mixer = save_mixer(
                stage / "mixer",
                source.stem,
                after,
                references,
                stems_dir,
                others,
                live_kit=stage / "performance.mid" if source_sounds else None,
            )
            mixes = mixer["presets"]
        write_review_page(
            stage / "index.html",
            source.stem,
            review,
            repeats=repeats,
            local_source=True,
            auditions=auditions,
            mixes=mixes,
        )
        _publish(stage, target, overwrite)
    if attempts:
        kept = sum(attempt["accepted"] for attempt in attempts)
        print(f"Kept {kept} of {len(attempts)} corrections tested against the recording")
    for name, stem in evaluation.get("stems", {}).items():
        if stem["status"] == "ambiguous":
            print(f"Cannot judge the {name} stem. {'. '.join(stem['notes'])}")
    for name, found in saved.items():
        for problem in found["problems"]:
            print(f"Check {name}. {problem}")
    for issue in evaluation["issues"]:
        print(f"Check {issue['part']} at {issue['start']:.1f}s — {issue['reason']}")
    print(f"Saved {len(events)} notes at {bpm:g} BPM. Listen at {target / 'index.html'}")
    print(f"Saved performance package to {target / 'package.zip'}")
