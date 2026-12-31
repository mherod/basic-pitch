"""Let a listener choose how each part of a song sounds, while it plays.

Each part has a source of its own: the separated stem, the MIDI, or an instrument made from the
recording. Only the chosen source plays, so an original vocal replaces the MIDI voice and never
doubles it. The MIDI parts keep the levels of the performance. The stems share one gain, set so
that the recorded band is as loud as the MIDI band. A voice therefore stands as far above either
band as it does in the recording.

The page plays every source on one audio clock and works without a server or a network. It holds
the recording's stems, so it stays beside the package and out of the ZIP.
"""

import base64
import json
from pathlib import Path
import re
import subprocess
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Set

import numpy as np
from pretty_midi import Instrument as Track
from pretty_midi import PrettyMIDI as Midi

from basic_pitch.performance_render import play_tracks
from basic_pitch.performance_stems import StemReference, resample

RATE = 44100
# A page opened from disk cannot read an audio file, but it can load a script. Each source is an
# MP3 inside one. Browsers drop different amounts from the start of an MP3, so every file opens
# with a click at a known place, which the page finds and discards.
MARK = 2048
LEAD = 8192
_TAIL = 4096
_SILENT = -60.0  # LUFS. A part this quiet cannot set a level.
_LABELS = {"other": "Other instruments", "unassigned": "Added effects"}


class SourceSounds(NamedTuple):
    """Instruments made from the recording: MIDI that plays them, their file, and a label by stem."""

    midi: Midi
    font: Path
    labels: Mapping[str, str]


def measure_loudness(wave: np.ndarray) -> float:
    """Return the integrated loudness of stereo audio at 44.1 kHz, in LUFS."""
    command = ["ffmpeg", "-hide_banner", "-nostdin", "-f", "f32le", "-ar", str(RATE), "-ac", "2", "-i", "-"]
    command += ["-af", "ebur128=framelog=verbose", "-f", "null", "-"]
    sound = np.ascontiguousarray(wave, dtype="<f4").tobytes()
    result = subprocess.run(command, input=sound, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    found = re.findall(rb"I:\s+(-?[\d.]+|-inf|nan) LUFS", result.stderr)
    value = float(found[-1]) if found else -70.0
    return value if np.isfinite(value) else -70.0


def _fit(wave: np.ndarray, frames: int) -> np.ndarray:
    """Return finite stereo audio of a set length."""
    if wave.ndim == 1:
        wave = np.repeat(wave[:, None], 2, axis=1)
    wave = np.asarray(wave[:frames], dtype=np.float32)
    return np.pad(np.nan_to_num(wave), ((0, frames - len(wave)), (0, 0)))


def _original(item: StemReference, folder: Optional[Path], frames: int) -> np.ndarray:
    """Read the stem in stereo if its file is still there. Otherwise use the mono copy that was compared."""
    import soundfile as sf

    files = sorted(folder.iterdir()) if folder is not None and folder.is_dir() else []
    for path in files:
        if path.stem.lower() == item.stem and path.suffix.lower() in (".wav", ".flac"):
            wave, rate = sf.read(str(path), dtype="float32", always_2d=True)
            if wave.shape[1] == 2:
                if rate != RATE:
                    wave = np.stack([resample(wave[:, i], rate, RATE) for i in (0, 1)], axis=1)
                return _fit(wave, frames)
    return _fit(resample(item.samples, item.rate, RATE), frames)


def _encode(wave: np.ndarray, output: str) -> bytes:
    command = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "f32le", "-ar", str(RATE), "-ac", "2", "-i", "-"]
    command += ["-codec:a", "libmp3lame", "-q:a", "2", "-f", "mp3", output]
    return subprocess.run(command, input=wave.astype("<f4").tobytes(), stdout=subprocess.PIPE, check=True).stdout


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


def choose_mixes(parts: Mapping[str, Set[str]], voice: str = "Source voice") -> List[Dict[str, Any]]:
    """Describe useful starting mixes with the sources that exist. A part without the source stays silent."""
    mixes: List[Dict[str, Any]] = []

    def add(key: str, name: str, base: str, **swaps: Optional[str]) -> None:
        if any(source not in (None, *parts.get(part, ())) for part, source in swaps.items()):
            return
        chosen = {part: swaps.get(part, base if base in options else None) for part, options in parts.items()}
        if any(chosen.values()) and all(mix["parts"] != chosen for mix in mixes):
            mixes.append({"key": key, "name": name, "parts": chosen})

    if len(parts) > 1 and "vocals" in parts:
        add("original", "Original vocals + MIDI band", "midi", vocals="original")
        add("sampled", f"{voice} + MIDI band", "midi", vocals="sampled")
        add("reverse", "MIDI vocals + original band", "original", vocals="midi")
        add("rhythm", "Original vocals, drums and bass", "midi", vocals="original", drums="original", bass="original")
        add("instrumental", "MIDI instrumental", "midi", vocals=None)
    add("midi", "All MIDI", "midi")
    sampled = {part: "sampled" for part, options in parts.items() if "sampled" in options}
    if sampled:
        add("sounds", "MIDI with sounds from the recording", "midi", **sampled)
    add("source", "All original stems", "original")
    return mixes


def _envelope(wave: np.ndarray, points: int = 630) -> List[int]:
    points = min(points, max(1, len(wave) // 8))
    size = max(1, len(wave) // points // 8)
    power = np.mean(np.square(wave[: points * size * 8 : 8]).reshape(points, -1), axis=1)
    return [int(value) for value in np.round(100 * (power / max(float(power.max()), 1e-10)) ** 0.32)]


def _passages(waves: Sequence[np.ndarray], seconds: float) -> List[List[Any]]:
    """Find a loud passage in each section of the song, listening for one part at a time."""
    width = min(8.0, seconds / 4)
    count = 5 if seconds > 60 else 3
    found = []
    for i in range(count):
        wave = waves[i % len(waves)]
        starts = np.arange(seconds * i / count, seconds * (i + 1) / count - width + 0.01, 0.25)
        if len(starts):
            power = [np.mean(wave[round(a * RATE) : round((a + width) * RATE) : 101] ** 2) for a in starts]
            start = float(starts[int(np.argmax(power))])
            found.append([round(start, 3), round(min(start + width, seconds), 3), f"Passage {i + 1}"])
    return found


def _group(midi: Midi, references: Sequence[StemReference]) -> Dict[str, List[Track]]:
    """Give every sounding track one part. A track that no stem claims gets a part with the rest of them."""
    home: Dict[str, str] = {}
    for item in references:
        for name in item.after:
            home.setdefault(name, item.stem)
    parts: Dict[str, List[Track]] = {item.stem: [] for item in references}
    for track in midi.instruments:
        if track.notes:
            parts.setdefault(home.get(track.name, "unassigned"), []).append(track)
    return parts


def save_mixer(
    folder: Path,
    title: str,
    midi: Midi,
    references: Sequence[StemReference],
    stems_dir: Optional[Path] = None,
    sounds: Optional[SourceSounds] = None,
) -> Dict[str, Any]:
    """Write the mixer page, its sources and a few finished mixes. Return what the page offers.

    The band without vocals is a render of its own, so nothing of the replaced voice is left in it.
    """
    frames = max(round(len(item.samples) * RATE / item.rate) for item in references)
    parts = _group(midi, references)
    band = [track for part, tracks in parts.items() if part != "vocals" for track in tracks]
    tracks_dir = folder / "tracks"
    tracks_dir.mkdir(parents=True)

    def play(tracks: Sequence[Track], source: Optional[SourceSounds] = None) -> np.ndarray:
        if source is None:
            return _fit(play_tracks(midi, tracks, RATE, mono=False), frames)
        return _fit(play_tracks(source.midi, tracks, RATE, [source.font], mono=False), frames)

    originals = {item.stem: item for item in references if np.any(item.samples)}
    recorded = np.zeros((frames, 2), dtype=np.float32)
    whole = np.zeros((frames, 2), dtype=np.float32)
    for part, item in originals.items():
        wave = _original(item, stems_dir, frames)
        whole += wave
        if part != "vocals" or not band:
            recorded += wave
    backing = play(band) if band else play(parts.get("vocals", []))
    levels = [measure_loudness(wave) for wave in (backing, recorded)]
    change = float(np.clip(levels[0] - levels[1], -32, 32)) if min(levels) > _SILENT else 0.0
    del recorded

    rows: List[Dict[str, Any]] = []
    balance: Dict[str, Any] = {}
    mixes: Dict[str, Any] = {}
    alone = np.zeros((frames, 2), dtype=np.float32)
    order = [part for part in ("vocals", "guitar", "drums", "bass", "piano") if part in parts]
    for index, part in enumerate((*order, *(part for part in parts if part not in order))):
        # A saved stem can have any name, such as "lead guitar" or one in another script.
        safe = part if re.fullmatch(r"[a-z0-9_]+", part) else f"part_{index + 1}"
        waves: Dict[str, np.ndarray] = {}
        label = _LABELS.get(part, part.replace("_", " ").capitalize())
        names = {"original": "Original", "midi": "MIDI"}
        measured = {}
        if part in originals:
            waves["original"] = _original(originals[part], stems_dir, frames)
            measured["original"] = measure_loudness(waves["original"])
            waves["original"] *= 10 ** (change / 20)
        if parts[part]:
            waves["midi"] = play(parts[part])
            measured["midi"] = measure_loudness(waves["midi"])
            if part != "vocals":
                alone += waves["midi"]
        if sounds is not None and part in sounds.labels:
            played = {track.name for track in parts[part]}
            waves["sampled"] = play([t for t in sounds.midi.instruments if t.name in played], sounds)
            measured["sampled"] = measure_loudness(waves["sampled"])
            names["sampled"] = sounds.labels[part]
            target = measured.get("original", -70.0) + change
            target = target if measured.get("original", -70.0) > _SILENT else measured.get("midi", target)
            waves["sampled"] *= 10 ** (float(np.clip(target - measured["sampled"], -24, 24)) / 20)
        waves = {source: wave for source, wave in waves.items() if np.max(np.abs(wave)) > 1e-6}
        if not waves:
            continue
        sources = {
            source: {**pack_track(tracks_dir, f"{safe}-{source}", wave), "label": names[source]}
            for source, wave in waves.items()
        }
        rows.append({"key": part, "label": label, "sources": sources})
        balance[part] = {
            source: {
                "tracks": [track.name for track in parts[part]] if source != "original" else [],
                "input_lufs": round(measured[source], 1),
                "lufs": round(measure_loudness(wave), 1),
            }
            for source, wave in waves.items()
        }
        if part == "vocals" and band:
            for source, name in (("original", "original-vocals.mp3"), ("sampled", "source-voice.mp3")):
                if source in waves:
                    mixes[source] = _save_mix(folder / name, backing + waves[source])
    if "vocals" in balance and band:
        mixes["instrumental"] = _save_mix(folder / "instrumental.mp3", backing)
    voice = sounds.labels.get("vocals", "") if sounds is not None else ""
    presets = choose_mixes({row["key"]: set(row["sources"]) for row in rows}, voice or "Source voice")
    seconds = frames / RATE
    page = {
        # A downloaded file often ends in the ID of its video.
        "title": re.sub(r"\s+\[[A-Za-z0-9_-]{11}\]$", "", title),
        "rate": RATE,
        "frames": frames,
        "lead": LEAD,
        "marker": MARK,
        "waveform": _envelope(whole),
        "cues": _passages([whole], seconds),
        "rows": rows,
        "presets": presets,
        "files": [{"key": key, "file": mix["file"]} for key, mix in mixes.items()],
    }
    write_mixer_page(folder / "index.html", page)
    residual = float(np.sqrt(np.mean(np.square(alone - backing)))) if band else 0.0
    report = {
        "recording_to_midi_db": round(change, 2),
        "band_lufs": round(levels[0], 1),
        "band_tracks": [track.name for track in band],
        # The parts must add up to the band that was rendered in one piece.
        "parts_minus_band_dbfs": round(20 * float(np.log10(residual + 1e-9)), 1),
        "parts": balance,
        "mixes": mixes,
    }
    for name, data in (("mixer.json", page), ("balance.json", report)):
        (folder / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return page


def write_mixer_page(output: Path, page: Mapping[str, Any]) -> None:
    """Fill the mixer template. No string in the data can end its script element."""
    template = Path(__file__).with_name("mixer.html").read_text(encoding="utf-8")
    data = json.dumps(page, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    output.write_text(template.replace("__SESSION__", data), encoding="utf-8")
