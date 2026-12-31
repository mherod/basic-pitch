"""Export one portable listening session from a single performance transcription."""

import json
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union
from zipfile import ZIP_DEFLATED, ZIP_STORED, BadZipFile, ZipFile

import numpy as np
import pretty_midi

from basic_pitch.inference import save_note_events
from basic_pitch.performance import performance_events
from basic_pitch.performance_comparison import render_comparison, transcode_source
from basic_pitch.performance_corrections import correct_performance
from basic_pitch.performance_evaluation import Evidence, evaluate_audio, evaluate_parts
from basic_pitch.performance_page import write_review_page
from basic_pitch.performance_render import render_performances
from basic_pitch.performance_review import review_performance
from basic_pitch.sound_events import SoundEvent, save_sound_events
from basic_pitch.stems import StemTranscriptionResult, replay_result, riff_report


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
                if PurePosixPath(entry.filename).parent not in (PurePosixPath("."), PurePosixPath("parts")):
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
        if dest.parent.is_symlink() or (dest.parent.exists() and not dest.parent.is_dir()) or dest.is_dir():
            raise FileExistsError(f"Cannot write performance output: {dest}")
    obsolete = _obsolete(stage, target)
    for file in files:
        dest = target / file.relative_to(stage)
        dest.parent.mkdir(exist_ok=True)
        file.replace(dest)
    for file in obsolete:
        file.unlink()
        print(f"Removed {file}, which the new arrangement no longer includes")


def _evaluate(
    source: Path,
    stage: Path,
    references: Optional[Mapping[str, Tuple[np.ndarray, int]]],
    before: pretty_midi.PrettyMIDI,
    after: pretty_midi.PrettyMIDI,
) -> Tuple[Dict[str, Any], Evidence]:
    """Measure the staged renders, then each part with a comparable stem."""
    report = evaluate_audio(source, stage / "before.mp3", stage / "performance.mp3")
    return report, evaluate_parts(report, references, before, after) if references else {}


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
    references: Optional[Mapping[str, Tuple[np.ndarray, int]]] = None,
    corrections: bool = True,
    allow_pitch: bool = True,
) -> None:
    """Keep the source recording separate from the rendered comparison and its portable archive.

    With corrections, test small edits on the parts in references. Every exported file
    describes the final performance, including any edits that were kept.
    """
    target = _destination(source, output)
    if not after.instruments:
        raise ValueError(f"No playable notes detected in {source.name}")
    for name, part in parts.items():
        if part.instrument.notes and ("/" in name or "\\" in name):
            raise ValueError(f"Invalid stem name: {name}")
    with TemporaryDirectory(dir=output, prefix=".basic-pitch-") as tmp:
        stage = Path(tmp) / "package"
        (stage / "parts").mkdir(parents=True)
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
        attempts: List[Dict[str, Any]] = []
        if corrections and evidence:
            after, attempts = correct_performance(
                source, before, after, evidence, stage, sample_rate, wav, allow_pitch=allow_pitch
            )
        changed = {attempt["part"] for attempt in attempts if attempt["accepted"]}
        if changed:
            # The staged audio already plays the kept edits. Bring the measurements and parts into line.
            evaluation, _ = _evaluate(source, stage, references, before, after)
            played = {track.name: track for track in after.instruments}
            tempo = float(after.get_tempo_changes()[1][0])
            parts = {
                name: (
                    replay_result(part, played[part.instrument.name], tempo)
                    if part.instrument.notes and part.instrument.name in changed
                    else part
                )
                for name, part in parts.items()
            }
            riffs = riff_report(parts, after)

        before.write(str(stage / "before.mid"))
        after.write(str(stage / "performance.mid"))
        bpm = float(after.get_tempo_changes()[1][0])
        for name, part in parts.items():
            if not part.instrument.notes:
                continue
            solo = pretty_midi.PrettyMIDI(initial_tempo=bpm, resolution=after.resolution)
            solo.instruments.append(part.instrument)
            solo.write(str(stage / "parts" / f"{name}.mid"))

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
        )
        for name, data in (("riffs", riffs), ("review", review)):
            (stage / f"{name}.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        render_comparison(
            stage / "before.mp3",
            stage / "performance.mp3",
            stage / "comparison.mp3",
            review["starts"],
            review["duration"],
        )
        write_review_page(stage / "index.html", source.stem, review)
        # Archive only the generated performance. The local source copy and any
        # separately requested audio stems or sample banks stay out of the ZIP.
        files = sorted(file for file in stage.rglob("*") if file.is_file())
        with ZipFile(stage / "package.zip", "x") as archive:
            for file in files:
                compression = ZIP_STORED if file.suffix == ".mp3" else ZIP_DEFLATED
                archive.write(file, file.relative_to(stage).as_posix(), compress_type=compression)
        transcode_source(source, stage / "source.mp3")
        write_review_page(stage / "index.html", source.stem, review, local_source=True)
        _publish(stage, target, overwrite)
    if attempts:
        kept = sum(attempt["accepted"] for attempt in attempts)
        print(f"Kept {kept} of {len(attempts)} corrections tested against the recording")
    for issue in evaluation["issues"]:
        print(f"Check {issue['part']} at {issue['start']:.1f}s — {issue['reason']}")
    print(f"Saved {len(events)} notes at {bpm:g} BPM. Listen at {target / 'index.html'}")
    print(f"Saved performance package to {target / 'package.zip'}")
