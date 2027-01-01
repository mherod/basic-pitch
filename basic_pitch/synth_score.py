"""Write a separated stem as MIDI for sine waves and filtered noise, so that it needs no sample of anything.

The low part of the sound becomes tones that follow their own pitch, level and phase. What lies above
them becomes noise in eight bands, each with its own level. All of this is MIDI: notes, bends and
controllers that an editor can change. Only ``synth_player.py`` knows how to play it, so a file says in
each track what its sound is, and no General MIDI file is ever written here.
"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import pretty_midi

from basic_pitch.resonances import BEND_RANGE, RATE, band_rms, find_tones, new_song, side_share, write_tone
from basic_pitch.synth_player import MARKER

_EDGES = {
    "drums": (25, 78, 130, 183, 238, 322, 382, 483, 622, 810, 1020, 1330),
    "bass": (25, 106, 189, 257, 344, 456, 647, 968),
}
_OTHER = (38, 127, 193, 264, 346, 431, 539, 660, 799, 965, 1175, 1430, 1750, 2160, 2690)
_CONTROLS = (16, 17, 18, 19, 80, 81, 82, 83)
_TOP = 17100
_NOISE_RATE = 400
# The same wave on both sides plays once, in the middle. Anything wider gets tones for each side, since
# parts of it can cancel in the middle.
_NARROW = 0.1
_CHANNELS = [channel for channel in range(16) if channel != 9]


def thin_curve(codes: Sequence[int]) -> Iterator[Tuple[int, int]]:
    """Leave out the points that a straight line comes within one of. Silence stays exactly silent.

    The point before a sudden rise stays as well. Without it the line to the attack would fade in.
    """
    if not len(codes):
        return
    first = 0
    yield 0, int(codes[0])
    low, high = -np.inf, np.inf
    for index in range(1, len(codes)):
        change, steps = int(codes[index]) - int(codes[first]), index - first
        if not low <= change / steps <= high:
            first = index - 1
            yield first, int(codes[first])
            low, high = -np.inf, np.inf
            change, steps = int(codes[index]) - int(codes[first]), 1
        slack = 1 if codes[index] else 0
        low, high = max(low, (change - slack) / steps), min(high, (change + slack) / steps)
    if len(codes) > 1:
        yield len(codes) - 1, int(codes[-1])


def _write_noise(stem: np.ndarray, lowest: float) -> Optional[Tuple[pretty_midi.Instrument, Dict[str, Any]]]:
    """Follow the level of eight bands above the tones, and how far each one spreads over the sides."""
    edges = np.round(np.geomspace(lowest, _TOP, len(_CONTROLS) + 1)).astype(int).tolist()
    levels = band_rms(stem, edges, 3, _NOISE_RATE)
    side = band_rms((stem[:, 0] - stem[:, 1]) / 2, edges, 3, _NOISE_RATE)
    spread = np.linalg.norm(side, axis=0) / (np.linalg.norm(levels, axis=0) + 1e-7)
    part = pretty_midi.Instrument(0, is_drum=True, name="Noise")
    bands = []
    for index, number in enumerate(_CONTROLS):
        peak = float(levels[:, index].max())
        if peak < 1e-5:
            continue
        codes = np.round(127 * np.sqrt(levels[:, index] / peak)).astype(int)
        codes[codes < 6] = 0
        for step, code in thin_curve(codes.tolist()):
            part.control_changes.append(pretty_midi.ControlChange(number, code, step / _NOISE_RATE))
        bands.append([number, edges[index], edges[index + 1], peak, round(float(min(spread[index], 0.84)), 4)])
    return (part, {"mode": "noise", "bands": bands}) if bands else None


def _note(about: Dict[str, Any]) -> Any:
    import mido

    return mido.MetaMessage("text", text=MARKER + json.dumps(about, separators=(",", ":")), time=0)


def write_synth(stem: np.ndarray, part: str, path: Path) -> Dict[str, Any]:
    """Write a stereo stem at 44.1 kHz as a synth MIDI file. Return how many tones and notes it has."""
    import mido

    if stem.ndim != 2 or stem.shape[1] != 2 or len(stem) < RATE // 2 or not np.isfinite(stem).all():
        raise ValueError("A synth part needs at least half a second of stereo sound")
    if np.max(np.abs(stem)) < 1e-5:
        raise ValueError("A silent stem has nothing to play")
    edges, rate = _EDGES.get(part, _OTHER), 200 if part in _EDGES else 400
    sides: Tuple[Optional[int], ...] = (None,) if side_share(stem) < _NARROW else (0, 1)
    tracks: List[pretty_midi.Instrument] = []
    about: List[Dict[str, Any]] = []
    for side in sides:
        for tone in find_tones(stem.mean(axis=1) if side is None else stem[:, side], edges, rate):
            tone.name = f"{part.capitalize()} {tone.name.lower()}" + ("" if side is None else (" left", " right")[side])
            tracks.append(write_tone(tone, 80))
            about.append({"mode": "tone", "span": BEND_RANGE, "peak": float(tone.level.max()), "side": side})
    tones = len(tracks)
    noise = _write_noise(stem, edges[-1])
    if noise is not None:
        noise[0].name = f"{part.capitalize()} noise"
        tracks.append(noise[0])
        about.append(noise[1])
    if not tracks:
        raise ValueError("Nothing in this stem can be followed")
    with TemporaryDirectory() as scratch:
        plain = Path(scratch) / "plain.mid"
        new_song(tracks).write(str(plain))
        midi = mido.MidiFile(str(plain))
    midi.tracks[0].insert(0, _note({"frames": len(stem)}))
    for index, (track, description) in enumerate(zip(midi.tracks[1:], about)):
        # One port has fifteen channels for tones. The noise takes the channel that is left.
        port, channel = divmod(index, len(_CHANNELS)) if index < tones else (0, 9)
        for message in track:
            if hasattr(message, "channel"):
                message.channel = _CHANNELS[channel] if index < tones else channel
        track.insert(0, mido.MetaMessage("midi_port", port=port, time=0))
        track.insert(1, _note(description))
    midi.save(str(path))
    return {"tones": tones, "noise": noise is not None, "notes": sum(len(track.notes) for track in tracks)}


def change_level(path: Path, change: float) -> None:
    """Make a synth file louder by a number of dB. Its levels are in the descriptions of its tracks."""
    import mido

    midi = mido.MidiFile(str(path))
    for track in midi.tracks:
        for index, message in enumerate(track):
            if message.type != "text" or not message.text.startswith(MARKER):
                continue
            about = json.loads(message.text[len(MARKER) :])
            if "peak" in about:
                about["peak"] *= 10 ** (change / 20)
            for band in about.get("bands", []):
                band[3] *= 10 ** (change / 20)
            track[index] = _note(about)
    midi.save(str(path))
