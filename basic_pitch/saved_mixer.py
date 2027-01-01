"""Build the mixer for a performance that was saved earlier, from its MIDI and the separated stems.

A mixer swaps whole parts, so each track has to belong to a stem. A package says so itself: first in
its mixer, then in its review, then by the names of the files in ``parts``. A lead that was split from
the vocal stem therefore leaves with the MIDI voice when the original vocals play. A track whose stem
is not known stops the build, since it could double a stem.

A plan can put several stems and tracks under one fader, and add other saved MIDI files with their own
instruments. It describes one recording, so keep it with the recording.
"""

from argparse import ArgumentParser
from dataclasses import replace
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
from zipfile import ZipFile

import numpy as np
import pretty_midi

from basic_pitch.note_creation import set_bend_range
from basic_pitch.performance import source_stems
from basic_pitch.performance_mixer import RATE, Edition, check_mixer, check_owners, list_parts, other_guitar, save_mixer
from basic_pitch.performance_render import check_renderer, play_file
from basic_pitch.performance_stems import StemReference, assign_stems
from basic_pitch.stem_identity import identify
from basic_pitch.stems import load_stems_from_dir

_SCORE = "performance.mid"
_KEPT = re.compile(r"performance\.mid|review\.json|mixer/balance\.json|parts/[a-z0-9_]+\.mid")
# Names that the arranger gives to split parts, for a MIDI file without its package.
_SPLIT = {
    "Gliding lead": "lead",
    "Vocal cuts": "vocals",
    "Plucked echoes": "guitar",
    "Low brass": "guitar",
    "Resonant swells": "resonance",
    "Ringing guitar": "ringing",
    "Filtered noise": "noise",
    "Horn slides": "horn",
    "Rising siren": "siren",
    "Reed lead": "reed",
    "Accelerating buzz": "sweep",
}


def open_package(saved: Path, folder: Path) -> Path:
    """Return a folder with the performance and what it says about itself. Take nothing else from an archive."""
    if saved.is_dir():
        if not (saved / _SCORE).is_file():
            raise ValueError(f"{saved} has no {_SCORE}")
        return saved
    if saved.suffix.lower() in (".mid", ".midi"):
        (folder / _SCORE).write_bytes(saved.read_bytes())
        return folder
    with ZipFile(saved) as archive:
        names = [name for name in archive.namelist() if _KEPT.fullmatch(name)]
        if names.count(_SCORE) != 1:
            raise ValueError(f"{saved.name} needs one {_SCORE} at its top level")
        for name in names:
            (folder / name).parent.mkdir(parents=True, exist_ok=True)
            (folder / name).write_bytes(archive.read(name))
    return folder


def _read_json(path: Path) -> Dict[str, Any]:
    return dict(json.loads(path.read_text(encoding="utf-8"))) if path.is_file() else {}


def find_references(
    package: Path, midi: pretty_midi.PrettyMIDI, stems: Mapping[str, np.ndarray], rate: int
) -> List[StemReference]:
    """Give every sounding track the stem it came from. Prefer what the package says over its file names."""
    mixer, review = _read_json(package / "mixer" / "balance.json"), _read_json(package / "review.json")
    recorded: Dict[str, str] = {}
    for parts in (
        {part: item.get("midi", {}).get("tracks", []) for part, item in mixer.get("parts", {}).items()},
        {stem: item["tracks"] for stem, item in review.get("evaluation", {}).get("stems", {}).items()},
    ):
        for stem, names in parts.items():
            for name in names:
                if stem in stems or stem == "unassigned":
                    recorded.setdefault(name, stem)
    files: Dict[str, str] = {}
    for path in sorted((package / "parts").glob("*.mid")):
        for track in pretty_midi.PrettyMIDI(str(path)).instruments:
            files.setdefault(track.name, path.stem)
    tracks: Dict[str, pretty_midi.Instrument] = {}
    sources: Dict[str, Tuple[str, ...]] = {}
    unknown = []
    for track in (track for track in midi.instruments if track.notes):
        name = track.name
        if recorded.get(name) == "unassigned":
            continue
        known = files.get(name) or _SPLIT.get(name) or ("drums" if track.is_drum else name.strip().lower())
        options = (recorded[name],) if name in recorded else source_stems(known)
        if not any(stem in stems for stem in options) and known in ("guitar", "piano", "resonance", "ringing"):
            # A separation into four stems keeps guitars and keys with the other instruments.
            options = ("other",)
        if not any(stem in stems for stem in options):
            unknown.append(name or "a track without a name")
        tracks[name], sources[name] = track, options
    if unknown:
        raise ValueError(f"Nothing says which stem these tracks came from. Name it in a plan: {', '.join(unknown)}")
    return assign_stems(stems, rate, {}, tracks, sources)


def open_score(path: Path) -> Tuple[Any, Dict[int, str]]:
    """Read a saved file with its messages in order. Return it with the name of each track that has notes."""
    import mido

    score = mido.MidiFile(str(path))
    sounding = {
        index: track.name
        for index, track in enumerate(score.tracks)
        if any(message.type == "note_on" and message.velocity for message in track)
    }
    if score.type != 1 or any(message.type == "set_tempo" for i in sounding for message in score.tracks[i]):
        raise ValueError(f"{path.name} needs a track for each instrument, and its tempo in a track without notes")
    return score, sounding


def play_saved(path: Path, names: Optional[Sequence[str]] = None, font: Optional[Path] = None) -> np.ndarray:
    """Play a saved file, or some of its tracks, in stereo. Every message keeps its tick and channel."""
    import mido
    import soundfile as sf

    score, sounding = open_score(path)
    kept = [
        track
        for index, track in enumerate(score.tracks)
        if names is None or index not in sounding or sounding[index] in names
    ]
    with TemporaryDirectory() as scratch:
        part, wave = Path(scratch) / "part.mid", Path(scratch) / "part.wav"
        mido.MidiFile(type=1, ticks_per_beat=score.ticks_per_beat, tracks=kept).save(str(part))
        play_file(part, wave, RATE, [check_renderer(False), *([font] if font else [])])
        return np.asarray(sf.read(str(wave), dtype="float32", always_2d=True)[0])


def file_edition(
    path: Path,
    tracks: Mapping[str, Sequence[str]],
    labels: Mapping[str, str],
    font: Optional[Path] = None,
    like: Optional[str] = None,
) -> Edition:
    """Offer tracks of a saved file as a source of the mixer, without writing the file again."""
    check_owners(tracks, list(open_score(path)[1].values()), whole=like is None)
    return Edition(lambda names: play_saved(path, names, font), tracks, labels, like)


def _read_score(path: Path) -> pretty_midi.PrettyMIDI:
    """Read a file for editing. PrettyMIDI sorts the messages in a tick, so give each bend range its own ticks."""
    midi = pretty_midi.PrettyMIDI(str(path))
    for track in midi.instruments:
        spans = [control.value for control in track.control_changes if control.number == 6]
        if spans:
            track.control_changes = [c for c in track.control_changes if c.number not in (6, 38, 100, 101)]
            set_bend_range(track, spans[-1], midi.tick_to_time(1))
    return midi


def read_plan(path: Path) -> Dict[str, Any]:
    """Read a plan. Its files are relative to it, and each mix has a base and the parts that differ from it."""
    plan: Dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    keys = [part["key"] for part in plan["parts"]]
    if len(set(keys)) != len(keys):
        raise ValueError("Two parts of the plan share a key")
    for edition in plan.get("editions", {}).values():
        edition.update({name: path.parent / edition[name] for name in ("midi", "font") if name in edition})
    for mix in plan.get("mixes", []):
        base, swaps = mix.pop("base"), mix.pop("swap", {})
        if swaps.keys() - set(keys):
            raise ValueError(f"{mix['name']} changes a part that the plan does not have")
        mix["parts"] = {key: swaps.get(key, base) for key in keys}
    return plan


def build_saved_mixer(
    saved: Path,
    stems_dir: Path,
    output: Path,
    plan: Optional[Mapping[str, Any]] = None,
    offer: Optional[Callable[[Sequence[Mapping[str, Any]]], Mapping[str, Edition]]] = None,
) -> Dict[str, Any]:
    """Build the mixer of a saved package, ZIP or MIDI file. Return what its page offers.

    ``offer`` gets the parts that the faders control, and returns more sources for them.
    """
    if output.exists():
        raise FileExistsError(f"{output} exists already")
    plan = plan or {}
    stems, rate = load_stems_from_dir(stems_dir)
    with TemporaryDirectory(dir=output.parent) as scratch:
        package = open_package(saved, Path(scratch))
        midi, review = _read_score(package / _SCORE), _read_json(package / "review.json")
        if "parts" in plan:
            references = assign_stems(stems, rate, {}, {}, {})
        else:
            references = find_references(package, midi, stems, rate)
        vocals = review.get("evaluation", {}).get("stems", {}).get("vocals", {})
        sung = vocals["role"] != "backing" if "role" in vocals else None
        if sung is None and "vocals" in stems:
            sung = identify({"vocals": stems["vocals"]}, rate).sung
        references = [replace(item, sung=sung) if item.stem == "vocals" else item for item in references]
        parts = plan.get("parts") or list_parts(midi, references)

        def version(path: Path, name: str, label: str, **options: Any) -> Edition:
            owned = {part["key"]: part[name] for part in parts if part.get(name)}
            return file_edition(path, owned, dict.fromkeys(owned, label), **options)

        editions = {"midi": version(package / _SCORE, "midi", "MIDI")}
        for name, item in plan.get("editions", {}).items():
            label = item.get("label", name.capitalize())
            editions[name] = version(item["midi"], name, label, font=item.get("font"), like=item.get("like"))
        guitar = next((part["midi"] for part in parts if part["key"] == "guitar"), ())
        found = other_guitar(midi, guitar, review.get("choices", {}).get("edits", ()))
        if found and found[0] not in editions:
            editions[found[0]] = found[1]
        if offer is not None:
            editions = {**offer(parts), **editions}
        options = {name: plan[name] for name in ("cues", "mixes", "note", "library") if name in plan}
        title = plan.get("title") or re.sub(r"_basic_pitch$", "", saved.resolve().stem)
        folder = Path(scratch) / "new"
        page = save_mixer(folder, title, midi, references, stems_dir, editions, parts, **options)
        problems = check_mixer(folder)
        if problems:
            raise ValueError("; ".join(problems))
        folder.rename(output)
    return page


def main() -> None:
    parser = ArgumentParser(description="Build or check the stem mixer of a performance that was saved earlier.")
    parser.add_argument("saved", type=Path, help="A package folder, its ZIP or a MIDI file. With --check, a mixer.")
    parser.add_argument("--stems-dir", type=Path, help="Folder with the separated stems of the recording.")
    parser.add_argument("--output", type=Path, help="Folder to create for the mixer. It holds the recording's stems.")
    parser.add_argument("--plan", type=Path, help="JSON file with faders, other saved sounds and mixes.")
    parser.add_argument("--check", action="store_true", help="Check a mixer that was built before. Change nothing.")
    args = parser.parse_args()
    if args.check:
        problems = check_mixer(args.saved)
        print("\n".join(problems) or "Every file, track owner, mix and passage is in order")
        raise SystemExit(bool(problems))
    if args.stems_dir is None or args.output is None:
        parser.error("Give --stems-dir and --output to build a mixer")
    try:
        plan = read_plan(args.plan) if args.plan else None
        page = build_saved_mixer(args.saved, args.stems_dir, args.output, plan)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Saved {args.output / 'index.html'} with {len(page['presets'])} mixes")


if __name__ == "__main__":
    main()
