"""Bring a saved performance closer to its recording without a soundfont made from it.

There are two answers, and they are not alike. ``general-midi.mid`` is the saved performance with new
drums and bass. It needs nothing but the sounds that every General MIDI player has. The files in
``synth`` are closer still, but only the player beside them can play them: they hold the pitch, level
and phase of sine waves and the level of filtered noise. Neither holds any audio.

A part stays as it was unless its new version comes closer, both to its stem and in the whole song.
"""

from argparse import ArgumentParser
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import pretty_midi

from basic_pitch import performance_evaluation as ev
from basic_pitch import synth_player
from basic_pitch.gm_refit import MIX, PartCheck, SongCheck, refit
from basic_pitch.kit_check import objection
from basic_pitch.performance_mixer import Edition, fit_length, stem_files, stereo_stem
from basic_pitch.performance_stems import StemReference, encode_audition, measure_loudness
from basic_pitch.resonances import RATE
from basic_pitch.saved_mixer import build_saved_mixer, file_edition, find_references, open_package, play_saved
from basic_pitch.saved_mixer import read_plan
from basic_pitch.stems import load_stems_from_dir
from basic_pitch.synth_score import change_level, write_synth

_SCORE = "performance.mid"
GENERAL_MIDI = "general-midi.mid"
SYNTH = "synth"
_SILENT = -60.0  # LUFS
_LEVEL_DB = -20.0
_ABOUT = """These MIDI files hold no General MIDI parts. Play them with the player in this folder:

    python synth_player.py drums.mid drums.wav
    python synth_player.py . song.wav

The player needs Python with mido, numpy, scipy and soundfile. It makes every sound from sine waves and
filtered noise. In any other MIDI player these files sound wrong. Use general-midi.mid there.
"""


def write_synths(
    stems: Mapping[str, np.ndarray], song: np.ndarray, heard: Dict[str, np.ndarray], folder: Path
) -> Dict[str, Any]:
    """Write a synth file for each stem, and keep those that come closer than what plays the part now.

    Args:
        stems: Stereo stems at 44.1 kHz, with the balance of the song.
        song: The recording in the same form.
        heard: How each part sounds now. Each synth part that is kept takes the place of its own.
        folder: The folder to create, with the player in it. It is left out if nothing is kept.
    """
    folder.mkdir()
    mix = np.sum(list(heard.values()), axis=0)
    whole = SongCheck(song)
    report: Dict[str, Any] = {"parts": {}, "before": whole.score(mix)}
    waves: Dict[str, np.ndarray] = {}
    for part, stem in stems.items():
        if measure_loudness(stem, RATE) > _SILENT:
            path = folder / f"{part}.mid"
            try:
                report["parts"][part] = write_synth(stem, part, path)
            except ValueError as error:
                report["parts"][part] = {"accepted": False, "reason": str(error)}
                continue
            wave = synth_player.render(path)
            short = measure_loudness(stem, RATE) - measure_loudness(wave, RATE)
            change_level(path, short)
            waves[part] = np.asarray(wave * 10 ** (short / 20), dtype=np.float32)
    # Drums cover the most, so they come first. A wrong part can also make the next one look wrong in the
    # mix. So whatever was refused gets another chance after something else has come closer.
    waiting = sorted(waves, key=lambda part: part != "drums")
    kept: List[str] = []
    tried = None
    while waiting and tried != len(kept):
        tried = len(kept)
        for part in list(waiting):
            check = PartCheck(stems[part], song, mix - heard[part])
            found = report["parts"][part]
            found["before"], found["after"] = check.score(check.level(heard[part])[0]), check.score(waves[part])
            found["reason"] = objection(found["before"], found["after"])
            found["accepted"] = found["reason"] is None
            if found["accepted"]:
                mix, heard[part] = mix - heard[part] + waves[part], waves[part]
                waiting.remove(part)
                kept.append(part)
    for part in waiting:
        (folder / f"{part}.mid").unlink()
    if not kept:
        folder.rmdir()
        return {**report, "accepted": False, "reason": "No part came closer both alone and in the mix"}
    # Judge the files as a listener gets them, together with the parts that they do not replace.
    rest = [wave for part, wave in heard.items() if part not in kept]
    report["after"] = whole.score(np.sum([synth_player.render_folder(folder), *rest], axis=0))
    report["reason"] = objection(report["before"], report["after"], MIX)
    report["accepted"] = report["reason"] is None
    if report["accepted"]:
        shutil.copyfile(synth_player.__file__, folder / "synth_player.py")
        (folder / "how to play.txt").write_text(_ABOUT, encoding="utf-8")
    else:
        shutil.rmtree(folder)
    return report


def rebuild(
    score: Path,
    references: Sequence[StemReference],
    stems_dir: Optional[Path],
    recording: Path,
    folder: Path,
    synth: bool = True,
    level_db: float = _LEVEL_DB,
) -> Dict[str, Any]:
    """Write the new files of a saved performance to a new folder, and return the report.

    Args:
        score: The saved performance, which stays as it is.
        references: The stems of the recording, with the tracks that came from each.
        stems_dir: Where the stereo stems are. Without their files the mono copies are used.
        recording: The recording, on the same clock as the performance.
        folder: The folder to create.
        synth: Write files for the synth player as well.
        level_db: Loudness of the MP3 files.
    """
    song = ev._decode(recording, RATE, channels=2)
    frames = len(song)

    def play(path: Path, names: Optional[Sequence[str]]) -> np.ndarray:
        return fit_length(play_saved(path, names), frames)

    # The stems and the recording share one gain, so each stem keeps its place in the song.
    gain = 10 ** ((measure_loudness(play(score, None), RATE) - measure_loudness(song, RATE)) / 20)
    song = song * gain
    files = stem_files(stems_dir)
    stems = {item.stem: stereo_stem(item, files, frames) * gain for item in references}
    folder.mkdir()
    owners = {item.stem: list(item.after) for item in references}
    found = refit(score, owners, stems, song, play, folder / GENERAL_MIDI)
    report: Dict[str, Any] = {"gain_db": round(20 * float(np.log10(gain)), 2), "general_midi": found}
    if synth:
        # Both answers start from the saved performance, so neither one depends on the other.
        silence = np.zeros((frames, 2), dtype=np.float32)
        heard = {part: play(score, owners[part]) if owners[part] else silence for part in stems}
        report[SYNTH] = write_synths(stems, song, heard, folder / SYNTH)
        if report[SYNTH]["accepted"]:
            encode_audition(np.sum(list(heard.values()), axis=0), RATE, level_db, folder / "synth.mp3")
    if found["accepted"]:
        owners.update({part: item["tracks"] for part, item in found["parts"].items() if item["selected"]})
        encode_audition(play(folder / GENERAL_MIDI, None), RATE, level_db, folder / "general-midi.mp3")
    report["tracks"] = owners
    text = json.dumps(report, indent=2, allow_nan=False)
    (folder / "report.json").write_text(text + "\n", encoding="utf-8")
    return report


def list_auditions(report: Mapping[str, Any], folder: str) -> List[Dict[str, str]]:
    """Describe the MP3 files for the review page, and say what each one needs."""
    found = []
    if report["general_midi"]["accepted"]:
        note = "New drums and bass for any General MIDI player"
        found.append({"stem": "mix", "sound": "Tuned MIDI", "file": f"{folder}/general-midi.mp3", "note": note})
    if report.get(SYNTH, {}).get("accepted"):
        note = "No samples. Needs the player in the synth folder"
        found.append({"stem": "mix", "sound": "Synth", "file": f"{folder}/synth.mp3", "note": note})
    return found


def list_editions(folder: Path, report: Mapping[str, Any], parts: Sequence[Mapping[str, Any]]) -> Dict[str, Edition]:
    """Offer what was kept as sources for the mixer.

    A fader can hold several stems. It gets a new source only if that covers all of them, so that
    nothing falls silent.
    """

    def share(stems: Sequence[str], names: Mapping[str, Sequence[str]]) -> Dict[str, List[str]]:
        whole = [part for part in parts if part.get("original") and set(part["original"]) <= set(stems)]
        return {part["key"]: [name for stem in part["original"] for name in names[stem]] for part in whole}

    def render(names: Sequence[str]) -> np.ndarray:
        return np.asarray(np.sum([synth_player.render(folder / SYNTH / f"{name}.mid") for name in names], axis=0))

    editions = {}
    found = report["general_midi"]
    if found["accepted"]:
        tracks = share([part for part, item in found["parts"].items() if item["selected"]], report["tracks"])
        if tracks:
            labels = dict.fromkeys(tracks, "Tuned MIDI")
            editions["tuned"] = file_edition(folder / GENERAL_MIDI, tracks, labels, like="original")
    if report.get(SYNTH, {}).get("accepted"):
        stems = [part for part, item in report[SYNTH]["parts"].items() if item["accepted"]]
        tracks = share(stems, {stem: [stem] for stem in stems})
        if tracks:
            editions["synth"] = Edition(render, tracks, dict.fromkeys(tracks, "Synth"), like="original")
    return editions


def rebuild_saved(
    saved: Path,
    stems_dir: Path,
    recording: Path,
    output: Path,
    synth: bool = True,
    mixer: bool = False,
    plan: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Do the same for a package, its ZIP or a MIDI file. The mixer offers the results beside everything else."""
    if output.exists():
        raise FileExistsError(f"{output} exists already")
    stems, rate = load_stems_from_dir(stems_dir)
    with TemporaryDirectory(dir=output.parent, prefix=".bank-free-") as scratch:
        (Path(scratch) / "package").mkdir()
        package = open_package(saved, Path(scratch) / "package")
        references = find_references(package, pretty_midi.PrettyMIDI(str(package / _SCORE)), stems, rate)
        folder = Path(scratch) / "new"
        report = rebuild(package / _SCORE, references, stems_dir, recording, folder, synth)
        if mixer:

            def offer(parts: Sequence[Mapping[str, Any]]) -> Dict[str, Edition]:
                return list_editions(folder, report, parts)

            build_saved_mixer(saved, stems_dir, folder / "mixer", plan, offer)
        folder.rename(output)
    return report


def main() -> None:
    parser = ArgumentParser(description="Bring a saved performance closer to its recording without a soundfont of it.")
    parser.add_argument("saved", type=Path, help="A package folder, its ZIP or a MIDI file.")
    parser.add_argument("--stems-dir", type=Path, required=True, help="Folder with the separated stems.")
    parser.add_argument("--recording", type=Path, required=True, help="The recording that the package was made from.")
    parser.add_argument("--output", type=Path, required=True, help="Folder to create for the new files.")
    parser.add_argument("--no-synth", action="store_true", help="Write the General MIDI file alone.")
    parser.add_argument("--mixer", action="store_true", help="Also build the mixer, with the new sounds in it.")
    parser.add_argument("--plan", type=Path, help="JSON file with the faders and other sounds of the mixer.")
    args = parser.parse_args()
    if args.plan and not args.mixer:
        parser.error("--plan describes a mixer, so it needs --mixer")
    try:
        plan = read_plan(args.plan) if args.plan else None
        report = rebuild_saved(
            args.saved, args.stems_dir, args.recording, args.output, not args.no_synth, args.mixer, plan
        )
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    found = report["general_midi"]
    for part, trials in found["parts"].items():
        print(f"{part.capitalize()}: {trials['selected'] or 'kept as it was'}")
    print(f"Saved {args.output / GENERAL_MIDI}" if found["accepted"] else f"No General MIDI file. {found['reason']}")
    if SYNTH in report:
        kept = [part for part, item in report[SYNTH]["parts"].items() if item["accepted"]]
        done = report[SYNTH]["accepted"]
        print(f"Saved synth parts: {', '.join(kept)}" if done else f"No synth files. {report[SYNTH]['reason']}")


if __name__ == "__main__":
    main()
