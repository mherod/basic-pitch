"""Let a listener choose how each part of a song sounds, while it plays.

Each part has a source of its own: the separated stems, the MIDI, or another sound for the same
notes. Only the chosen source plays, so an original vocal replaces the MIDI voice and never
doubles it. For that, every stem and every track belongs to exactly one part. A listener can still
layer the sources of a part, and then they share its level.

A source that plays the whole song keeps its own balance. It gets one gain, set so that its band is
as loud as the MIDI band. A recorded voice therefore stands as far above either band as it does in
the recording. A source for single parts is as loud as the source that it stands in for.

The page plays every source on one audio clock and works without a server or a network. It holds
the recording's stems, so it stays beside the package and out of the ZIP.
"""

import base64
from copy import copy
from itertools import count
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence, Set, Tuple

import numpy as np
import pretty_midi
from pretty_midi import PrettyMIDI as Midi

from basic_pitch.performance_passages import find_cues, measure_levels
from basic_pitch.performance_picks import plain_guitar, rock_guitars
from basic_pitch.performance_render import check_renderer, play_file, play_tracks
from basic_pitch.performance_stems import StemReference, measure_loudness, resample
from basic_pitch.tempo_map import song_bpm

RATE = 44100
# A page opened from disk cannot read an audio file, but it can load a script. Each source is an
# MP3 inside one. Browsers drop different amounts from the start of an MP3, so every file opens
# with a click at a known place, which the page finds and discards.
MARK = 2048
LEAD = 8192
_TAIL = 4096
_SILENT = -60.0  # LUFS. A part this quiet cannot set a level.
_LABELS = {"other": "Other instruments", "unassigned": "Added effects"}
_GUITARS = {"rock": "rock guitar", "default": "default guitar"}
_BANK_FREE = {"tuned": "MIDI with tuned drums and bass", "synth": "Synth without samples"}
_DRIVEN = 0.25  # Drive guitar notes at least this long, in seconds.
_FILES = {"original": "original-vocals.mp3", "sampled": "source-voice.mp3"}


class Edition(NamedTuple):
    """One way to play the whole song, or only some of its parts.

    ``tracks`` names the tracks or stems of each part, and ``play`` returns stereo audio for a list
    of those names. An edition of the whole song keeps its own balance. One that stands in for
    single parts has ``like``, the source whose loudness it takes.
    """

    play: Callable[[Sequence[str]], np.ndarray]
    tracks: Mapping[str, Sequence[str]]
    labels: Mapping[str, str]
    like: Optional[str] = None


def check_owners(
    tracks: Mapping[str, Sequence[str]], sounding: Sequence[str], silent: Sequence[str] = (), whole: bool = True
) -> None:
    """Every track needs one part. With two it would sound twice, and with none it would be lost."""
    owners: Dict[str, str] = {}
    for part, names in tracks.items():
        for name in names:
            if owners.setdefault(name, part) != part:
                raise ValueError(f"{name} belongs to both {owners[name]} and {part}")
    lost = sorted(set(sounding) - owners.keys()) if whole else []
    if lost:
        raise ValueError(f"No part holds these tracks: {', '.join(lost)}")
    absent = sorted(owners.keys() - {*sounding, *silent})
    if absent:
        raise ValueError(f"No track has these names: {', '.join(absent)}")


def midi_edition(
    midi: Midi,
    tracks: Mapping[str, Sequence[str]],
    labels: Mapping[str, str],
    font: Optional[Path] = None,
    like: Optional[str] = None,
) -> Edition:
    """Play tracks of a song in memory. Instruments in the font replace General MIDI ones."""
    sounding = [track for track in midi.instruments if track.notes]
    check_owners(tracks, [track.name for track in sounding], whole=like is None)

    def play(names: Sequence[str]) -> np.ndarray:
        chosen = [track for track in sounding if track.name in names]
        return play_tracks(midi, chosen, RATE, [font] if font else [], mono=False)

    return Edition(play, tracks, labels, like)


def other_guitar(
    midi: Midi, names: Sequence[str], edits: Sequence[Mapping[str, Any]] = ()
) -> Optional[Tuple[str, Edition]]:
    """Return the guitar sound that was not kept, with the same notes. No score decides what can be heard."""
    own = [track for track in midi.instruments if track.name in names and track.notes and not track.is_drum]
    rock = [e for e in edits if e["edit"] == "Rock sounds" and e["accepted"] and e["track"] in names]
    if rock and "replaces" in rock[0]:
        source, label = "default", "Default MIDI"
        old = [track for track in own if track.name in rock[0]["sounds"]]
        new = [plain_guitar(old, pretty_midi.instrument_name_to_program(rock[0]["replaces"]))] if old else []
    elif rock or any(track.name.startswith("Driven guitar") for track in own):
        # Nothing says what these parts sounded like before.
        return None
    else:
        source, label = "rock", "Rock MIDI"
        old = [track for track in own if track.program in range(24, 32)][:1]
        new = rock_guitars(old[0], _DRIVEN) if old else []
    if not new:
        return None
    replaced = {track.name for track in old}
    song = copy(midi)
    song.instruments = [*(track for track in own if track.name not in replaced), *new]
    tracks = {"guitar": [track.name for track in song.instruments]}
    return source, midi_edition(song, tracks, {"guitar": label}, like="midi")


def fit_length(wave: np.ndarray, frames: int) -> np.ndarray:
    """Return finite stereo audio of a set length."""
    if wave.ndim == 1:
        wave = np.repeat(wave[:, None], 2, axis=1)
    wave = np.asarray(wave[:frames], dtype=np.float32)
    return np.pad(np.nan_to_num(wave), ((0, frames - len(wave)), (0, 0)))


def stem_files(folder: Optional[Path]) -> Dict[str, Path]:
    """Find the saved stems in a folder by name."""
    found = sorted(folder.iterdir()) if folder is not None and folder.is_dir() else []
    return {path.stem.lower(): path for path in found if path.suffix.lower() in (".wav", ".flac")}


def read_stem(path: Path) -> np.ndarray:
    """Read a stem at full quality. One channel plays on both sides."""
    import soundfile as sf

    wave, rate = sf.read(str(path), dtype="float32", always_2d=True)
    sides = [wave[:, 0], wave[:, min(1, wave.shape[1] - 1)]]
    return np.stack([resample(side, rate, RATE) if rate != RATE else side for side in sides], axis=1)


def stereo_stem(item: StemReference, files: Mapping[str, Path], frames: int) -> np.ndarray:
    """Return a stem from its file. Without the file, use the mono copy that was compared."""
    wave = read_stem(files[item.stem]) if item.stem in files else resample(item.samples, item.rate, RATE)
    return fit_length(wave, frames)


def _encode(wave: np.ndarray, output: str) -> bytes:
    command = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "f32le", "-ar", str(RATE), "-ac", "2", "-i", "-"]
    command += ["-codec:a", "libmp3lame", "-q:a", "2", "-f", "mp3", output]
    return subprocess.run(command, input=wave.astype("<f4").tobytes(), stdout=subprocess.PIPE, check=True).stdout


def name_files(parts: Sequence[str]) -> Dict[str, str]:
    """Give each part a plain file name of its own.

    A saved stem can have any name, such as "lead guitar" or one in another script. Those get a number
    that no other part uses.
    """
    plain = {part for part in parts if re.fullmatch(r"[a-z0-9_]+", part)}
    free = (name for name in (f"part_{number}" for number in count(1)) if name not in plain)
    return {part: part if part in plain else next(free) for part in parts}


def pack_track(folder: Path, key: str, wave: np.ndarray) -> Dict[str, Any]:
    """Write one source as a script. Return its name, its size and the gain that restores its level."""
    if not re.fullmatch(r"[a-z0-9_]+-[a-z]+", key):
        raise ValueError(f"Unexpected mixer track: {key}")
    peak = float(np.max(np.abs(wave)))
    if not np.isfinite(peak) or peak < 1e-7:
        raise ValueError(f"Silent mixer track: {key}")
    signal = np.zeros((LEAD + len(wave) + _TAIL, 2), dtype=np.float32)
    signal[MARK] = 0.85
    signal[LEAD : LEAD + len(wave)] = wave * (0.8 / peak)
    data = _encode(signal, "-")
    script = b'window.receiveStem("' + key.encode() + b'","' + base64.b64encode(data) + b'");\n'
    (folder / f"{key}.js").write_bytes(script)
    return {"id": key, "gain": round(peak / 0.8, 9), "bytes": len(data)}


def _save_mix(path: Path, wave: np.ndarray) -> Dict[str, Any]:
    """Write a full mix without changing its dynamics. Leave headroom for the MP3 decoder."""
    gain = min(0.92, 0.84 / max(float(np.max(np.abs(wave))), 1e-6))
    _encode(wave * gain, str(path))
    return {"file": path.name, "gain": round(gain, 4), "lufs": measure_loudness(wave * gain)}


def choose_mixes(parts: Mapping[str, Set[str]], voice: str = "Source voice", sung: bool = True) -> List[Dict[str, Any]]:
    """Describe useful starting mixes with the sources that exist.

    A mix that asks a part for a source it lacks is left out. Where the base of a mix has no version
    of a part, that part is silent, and ``missing`` names it so that the page can say so.
    """
    mixes: List[Dict[str, Any]] = []

    def add(key: str, name: str, base: str, **swaps: Optional[str]) -> None:
        if any(source not in (None, *parts.get(part, ())) for part, source in swaps.items()):
            return
        chosen = {part: swaps.get(part, base if base in options else None) for part, options in parts.items()}
        if any(chosen.values()) and all(mix["parts"] != chosen for mix in mixes):
            missing = [part for part, source in chosen.items() if source is None and part not in swaps]
            mixes.append({"key": key, "name": name, "parts": chosen, "missing": missing})

    lead = "vocals" if sung else "vocal effects"
    if len(parts) > 1 and "vocals" in parts:
        add("original", f"Original {lead} + MIDI band", "midi", vocals="original")
        add("sampled", f"{voice} + MIDI band", "midi", vocals="sampled")
        for source, guitar in _GUITARS.items():
            add(f"sampled-{source}", f"{voice} + {guitar} + MIDI band", "midi", vocals="sampled", guitar=source)
            name = f"Original {lead} + {guitar} + MIDI band"
            add(f"original-{source}", name, "midi", vocals="original", guitar=source)
        add("reverse", f"MIDI {lead} + original band", "original", vocals="midi")
    if len(parts) > 1 and "vocals" in parts and sung:
        add("rhythm", "Original vocals, drums and bass", "midi", vocals="original", drums="original", bass="original")
        add("instrumental", "MIDI instrumental", "midi", vocals=None)
    elif len(parts) > 1:
        add("rhythm", "Original drums and bass + MIDI band", "midi", drums="original", bass="original")
        add("keys", "Original other instruments + MIDI band", "midi", other="original")
        add("drums", "MIDI drums + original band", "original", drums="midi")
    add("midi", "All MIDI", "midi")
    for source, guitar in _GUITARS.items():
        add(source, f"All MIDI with {guitar}", "midi", guitar=source)
    sampled = {part: "sampled" for part, options in parts.items() if "sampled" in options}
    if sampled:
        add("sounds", "MIDI with sounds from the recording", "midi", **sampled)
    for source, name in _BANK_FREE.items():
        found = {part: source for part, options in parts.items() if source in options}
        if found:
            add(source, name, "midi", **found)
    add("source", "All original stems", "original")
    return mixes


def check_mixes(mixes: Sequence[Mapping[str, Any]], parts: Mapping[str, Set[str]]) -> None:
    """A mix must play what it says, and say what each part does."""
    seen: List[Any] = []
    for mix in mixes:
        if mix["parts"].keys() != parts.keys() or not any(mix["parts"].values()):
            raise ValueError(f"{mix['name']} must choose a source for these parts: {', '.join(parts)}")
        for part, source in mix["parts"].items():
            if source is not None and source not in parts[part]:
                raise ValueError(f"{mix['name']} needs the {source} version of {part}, which does not exist")
        if mix["key"] in seen or mix["parts"] in seen:
            raise ValueError(f"{mix['name']} repeats another mix")
        seen += [mix["key"], mix["parts"]]


def _envelope(wave: np.ndarray, points: int = 630) -> List[int]:
    points = min(points, max(1, len(wave) // 8))
    size = max(1, len(wave) // points // 8)
    power = np.mean(np.square(wave[: points * size * 8 : 8]).reshape(points, -1), axis=1)
    return [int(value) for value in np.round(100 * (power / max(float(power.max()), 1e-10)) ** 0.32)]


def _add_live_kit(folder: Path, score: Path, page: Dict[str, Any], balance: Dict[str, Any]) -> None:
    """Add an independent local drum choice. The ordinary performance and presets stay intact."""
    import soundfile as sf

    from basic_pitch.performance_live_kit import build_live_kit

    drums = next((row for row in page["rows"] if row["key"] == "drums"), None)
    if not drums or "original" not in drums["sources"] or "live-kit" in drums["sources"]:
        return
    print("Sampling stereo percussion at the recorded attacks...")
    kit = build_live_kit(folder, score, page)
    if not kit:
        print("Skipped Live kit. No usable kit for this recording.")
        return
    page["liveKit"] = kit["events"]
    root = folder / "Live kit"
    print(f"Saved Live kit with {kit['events']} stereo slices in mixer/Live kit")
    # Play the actual exported files. In a browser the audio stands in for the
    # sampler, which the native player can run directly from the same files.
    with TemporaryDirectory(dir=folder) as scratch:
        preview = Path(scratch) / "preview.wav"
        play_file(root / "Drums.mid", preview, RATE, [check_renderer(False), root / "Drums.sf2"])
        data, rate = sf.read(str(preview), dtype="float32", always_2d=True)
    if rate != RATE or data.shape[1] != 2 or not np.isfinite(data).all():
        raise ValueError("Invalid stereo Live kit render")
    wave = fit_length(data, page["frames"])
    loud = measure_loudness(wave)
    if loud <= -69:
        raise ValueError("Silent Live kit render")
    adjustment = kit["originalLUFS"] - loud
    if abs(adjustment) > 24:
        raise ValueError("Live kit render level too far from the drum stem")
    wave *= 10 ** (adjustment / 20)
    packed = pack_track(folder / "tracks", "drums-livekit", wave)
    drums["sources"]["live-kit"] = {**packed, "label": "Live kit"}
    balance["drums"]["live-kit"] = {
        "tracks": ["Drums - Live kit"],
        "input_lufs": round(loud, 1),
        "lufs": kit["originalLUFS"],
    }


def build_mixer(
    folder: Path,
    title: str,
    labels: Mapping[str, str],
    editions: Mapping[str, Edition],
    frames: int,
    cues: Sequence[Sequence[Any]],
    mixes: Optional[Sequence[Mapping[str, Any]]] = None,
    sung: bool = True,
    note: str = "",
    library: str = "",
    live_kit: Optional[Path] = None,
) -> Dict[str, Any]:
    """Write the mixer page, its sources and a few finished mixes. Return what the page offers.

    The labels list the parts in order. The ``midi`` edition sets every level, and ``original`` holds
    the stems. The band without vocals is a render of its own, so nothing of a replaced voice is in it.
    """
    for name, edition in editions.items():
        if not re.fullmatch(r"[a-z]+", name) or edition.tracks.keys() - labels.keys():
            raise ValueError(f"The {name} version needs a plain name, and a fader for each of its parts")
    if library and not re.fullmatch(r"(?:\.\./)*[^/\\:?#]+\.html", library):
        raise ValueError("Link to the list of songs with a relative path")
    tracks_dir = folder / "tracks"
    tracks_dir.mkdir(parents=True)
    main = editions["midi"]
    lead = "vocals" if sung and any(names for part, names in main.tracks.items() if part != "vocals") else None
    band = [part for part in labels if part != lead]

    def play(edition: Edition, parts: Sequence[str]) -> np.ndarray:
        names = [name for part in parts for name in edition.tracks.get(part, ())]
        return fit_length(edition.play(names), frames) if names else np.zeros((frames, 2), dtype=np.float32)

    backing = play(main, band)
    level = measure_loudness(backing)
    safe = name_files(list(labels))
    sources: Dict[str, Dict[str, Any]] = {part: {} for part in labels}
    balance: Dict[str, Dict[str, Any]] = {part: {} for part in labels}
    finished: Dict[str, Any] = {}
    sums: Dict[str, Any] = {}
    # The levels come from the MIDI, then from the stems, so these two go first.
    for name in sorted(editions, key=lambda name: (name != "midi", name != "original")):
        edition = editions[name]
        together, alone, change = None, np.zeros((frames, 2), dtype=np.float32), 0.0
        if edition.like is None:
            together = backing if name == "midi" else play(edition, band)
            own = level if name == "midi" else measure_loudness(together)
            change = float(np.clip(level - own, -32, 32)) if min(level, own) > _SILENT else 0.0
        for part in labels:
            if not edition.tracks.get(part):
                continue
            wave = play(edition, [part])
            loud = measure_loudness(wave)
            if part in band:
                alone += wave
            if edition.like is not None:
                levels = [balance[part][s]["lufs"] for s in (edition.like, "midi") if s in balance[part]]
                target = next((value for value in levels if value > _SILENT), loud)
                change = float(np.clip(target - loud, -24, 24))
            if np.max(np.abs(wave)) <= 1e-6:
                continue
            wave *= 10 ** (change / 20)
            packed = pack_track(tracks_dir, f"{safe[part]}-{name}", wave)
            sources[part][name] = {**packed, "label": edition.labels.get(part, name.capitalize())}
            balance[part][name] = {
                "tracks": list(edition.tracks[part]) if name != "original" else [],
                "input_lufs": round(loud, 1),
                "lufs": round(loud + change, 1),
            }
            if part == lead and name in _FILES:
                finished[name] = _save_mix(folder / _FILES[name], backing + wave)
        if together is not None:
            # The parts must add up to the band that was played in one piece.
            residual = float(np.sqrt(np.mean(np.square(alone - together))))
            difference = round(20 * float(np.log10(residual + 1e-9)), 1)
            sums[name] = {"change_db": round(change, 2), "parts_minus_band_dbfs": difference}
    if lead and balance.get(lead):
        finished["instrumental"] = _save_mix(folder / "instrumental.mp3", backing)
    rows: List[Dict[str, Any]] = [
        {"key": part, "label": labels[part], "sources": {name: found[name] for name in editions if name in found}}
        for part, found in sources.items()
        if found
    ]
    available = {row["key"]: set(row["sources"]) for row in rows}
    if mixes is None:
        voice = sources.get("vocals", {}).get("sampled", {}).get("label", "Source voice")
        mixes = choose_mixes(available, voice, sung)
    check_mixes(mixes, available)
    page = {
        # A downloaded file often ends in the ID of its video.
        "title": re.sub(r"\s+\[[A-Za-z0-9_-]{11}\]$", "", title),
        "rate": RATE,
        "frames": frames,
        "lead": LEAD,
        "marker": MARK,
        "waveform": _envelope(play(editions.get("original", main), list(labels))),
        "cues": [list(cue) for cue in cues],
        "rows": rows,
        "presets": [dict(mix) for mix in mixes],
        "files": [{"key": key, "file": mix["file"]} for key, mix in finished.items()],
        "note": note,
        "library": library,
    }
    # Record an explicit zero on refresh so a prior local bank cannot become
    # the drum part for a new score that has the same name and duration.
    page["liveKit"] = 0
    if live_kit is not None:
        try:
            _add_live_kit(folder, live_kit, page, balance)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            # A failed optional kit or playback check must not lose an otherwise usable performance.
            step = "preview" if page["liveKit"] else "bank"
            print(f"Skipped Live kit {step}: {error}")
    write_mixer_page(folder / "index.html", page)
    report = {
        "recording_to_midi_db": sums.get("original", {"change_db": 0.0})["change_db"],
        "band_lufs": round(level, 1),
        "band_tracks": [name for part in band for name in main.tracks.get(part, ())],
        "parts_minus_band_dbfs": sums["midi"]["parts_minus_band_dbfs"],
        "editions": sums,
        "parts": {part: found for part, found in balance.items() if found},
        "mixes": finished,
    }
    for name, data in (("mixer.json", page), ("balance.json", report)):
        (folder / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return page


def list_parts(midi: Midi, references: Sequence[StemReference]) -> List[Dict[str, Any]]:
    """Make one part for each stem, with the tracks that came from it. Loose tracks share a last part."""
    order = ("vocals", "guitar", "drums", "bass", "piano")
    stems = sorted((item.stem for item in references), key=lambda s: order.index(s) if s in order else len(order))
    home = {name: item.stem for item in reversed(references) for name in item.after}
    names = dict.fromkeys(track.name for track in midi.instruments if track.notes)
    unsung = any(item.stem == "vocals" and item.sung is False for item in references)
    labels = {**_LABELS, "vocals": "Vocal effects"} if unsung else _LABELS
    parts = []
    for key in (*stems, "unassigned"):
        tracks = [name for name in names if home.get(name, "unassigned") == key]
        if key in stems or tracks:
            label = labels.get(key, key.replace("_", " ").capitalize())
            parts.append({"key": key, "label": label, "original": [key] if key in stems else [], "midi": tracks})
    return parts


def save_mixer(
    folder: Path,
    title: str,
    midi: Midi,
    references: Sequence[StemReference],
    stems_dir: Optional[Path] = None,
    others: Optional[Mapping[str, Edition]] = None,
    parts: Optional[Sequence[Mapping[str, Any]]] = None,
    cues: Optional[Sequence[Sequence[Any]]] = None,
    **options: Any,
) -> Dict[str, Any]:
    """Build the mixer for a performance and the stems that it was compared with.

    Each part has a ``key``, a ``label``, the ``original`` stems and the ``midi`` tracks that one fader
    controls. Without parts, every stem gets a fader of its own. An edition in ``others`` adds a sound,
    or replaces the ``midi`` one.
    """
    frames = max(round(len(item.samples) * RATE / item.rate) for item in references)
    by_stem = {item.stem: item for item in references}
    parts = parts or list_parts(midi, references)
    labels = {part["key"]: part["label"] for part in parts}
    stems, tracks = ({part["key"]: part.get(name, []) for part in parts} for name in ("original", "midi"))
    audible = [stem for stem, item in by_stem.items() if np.any(item.samples)]
    check_owners(stems, audible, silent=list(by_stem))
    files = stem_files(stems_dir)
    levels: Dict[str, np.ndarray] = {}

    def play(names: Sequence[str]) -> np.ndarray:
        total = np.zeros((frames, 2), dtype=np.float32)
        for name in names:
            wave = stereo_stem(by_stem[name], files, frames)
            levels[name] = measure_levels(wave, RATE)
            total += wave
        return total

    editions = {"original": Edition(play, stems, dict.fromkeys(labels, "Original"))}
    if "midi" not in (others or {}):
        editions["midi"] = midi_edition(midi, tracks, dict.fromkeys(labels, "MIDI"))
    editions.update(others or {})
    sung = "vocals" not in by_stem or by_stem["vocals"].sung is not False
    if cues is None:
        play(audible)
        cues = find_cues(levels, song_bpm(midi), frames / RATE, sung)
    return build_mixer(folder, title, labels, editions, frames, cues, sung=sung, **options)


def write_mixer_page(output: Path, page: Mapping[str, Any]) -> None:
    """Fill the mixer template. No string in the data can end its script element."""
    template = Path(__file__).with_name("mixer.html").read_text(encoding="utf-8")
    data = json.dumps(page, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    output.write_text(template.replace("__SESSION__", data), encoding="utf-8")


def check_mixer(folder: Path) -> List[str]:
    """List what is wrong with a saved mixer: a lost file, a track in two parts or a mix that cannot play."""
    page = json.loads((folder / "mixer.json").read_text(encoding="utf-8"))
    balance = json.loads((folder / "balance.json").read_text(encoding="utf-8"))
    problems: List[str] = []
    if page.get("liveKit"):
        from basic_pitch.performance_live_kit import check_live_kit

        try:
            check_live_kit(folder, page)
        except (OSError, ValueError, EOFError, LookupError) as error:
            problems.append(f"Live kit: {str(error) or 'invalid MIDI'}")
    for source in (source for row in page["rows"] for source in row["sources"].values()):
        file = folder / "tracks" / f"{source['id']}.js"
        if not file.is_file() or file.stat().st_size < source["bytes"] * 4 // 3:
            problems.append(f"{file.name} is missing or cut short")
    problems += [f"{item['file']} is missing" for item in page["files"] if not (folder / item["file"]).is_file()]
    owners: Dict[Tuple[str, str], str] = {}
    for part, found in balance["parts"].items():
        for source, details in found.items():
            for name in details["tracks"]:
                if owners.setdefault((source, name), part) != part:
                    problems.append(f"{name} plays in both {owners[source, name]} and {part}")
    try:
        check_mixes(page["presets"], {row["key"]: set(row["sources"]) for row in page["rows"]})
    except ValueError as error:
        problems.append(str(error))
    seconds = page["frames"] / page["rate"]
    problems += [f"{label} is outside the song" for a, b, label in page["cues"] if not 0 <= a < b <= seconds + 0.01]
    return problems
