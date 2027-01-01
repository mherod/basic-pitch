"""Play the synth MIDI files of Basic Pitch. They use no samples and no soundfont.

Each track says what plays it: a sine wave that follows its bends, expression and phase, or noise in
several bands that follow their controllers. Another MIDI player does not know this and will sound wrong.

    python synth_player.py drums.mid drums.wav
    python synth_player.py . song.wav            plays every part in a folder together

This file works on its own. It needs Python 3.8 or later with mido, numpy, scipy and soundfile.
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import signal

RATE = 44100
MARKER = "BasicPitchSynth1 "
_LONGEST = 3600 * RATE
_FADE = 0.0016

Curve = np.ndarray  # Rows of time in seconds and value.
Lane = Dict[str, Any]


def _clock(midi: Any) -> Tuple[List[float], List[float], float]:
    """Return ticks and seconds of every tempo change, and the seconds in a tick after the last one."""
    changes = {0: 500000}
    for track in midi.tracks:
        now = 0
        for message in track:
            now += message.time
            if message.type == "set_tempo":
                changes[now] = message.tempo
    ticks, seconds, step = [0.0], [0.0], 0.0
    for tick, tempo in sorted(changes.items()):
        seconds.append(seconds[-1] + (tick - ticks[-1]) * step)
        ticks.append(float(tick))
        step = tempo / 1e6 / midi.ticks_per_beat
    return ticks, seconds, step


def read_lanes(path: Path) -> Tuple[int, List[Tuple[Dict[str, Any], Lane]]]:
    """Return the length of the song in samples, and the description and the events of each track."""
    import mido

    midi = mido.MidiFile(str(path))
    ticks, seconds, step = _clock(midi)
    frames: Optional[int] = None
    lanes = []
    for track in midi.tracks:
        about: Optional[Dict[str, Any]] = None
        now = 0
        held: Dict[int, Tuple[float, int]] = {}
        lane: Lane = {"notes": [], "bends": [], "controls": {}}
        for message in track:
            now += message.time
            time = float(np.interp(now, ticks, seconds)) + max(0.0, now - ticks[-1]) * step
            if message.type == "text" and message.text.startswith(MARKER):
                found = json.loads(message.text[len(MARKER) :])
                if "frames" in found:
                    frames = int(found["frames"])
                else:
                    about = found
            elif message.type == "pitchwheel":
                lane["bends"].append((time, message.pitch))
            elif message.type == "control_change":
                lane["controls"].setdefault(message.control, []).append((time, message.value))
            elif message.type == "note_on" and message.velocity:
                held[message.note] = (time, message.velocity)
            elif message.type in ("note_on", "note_off") and message.note in held:
                start, velocity = held.pop(message.note)
                lane["notes"].append((start, time, message.note, velocity))
        if about is not None:
            lanes.append((about, lane))
    if frames is None or not 0 < frames <= _LONGEST or not lanes:
        raise ValueError(f"{Path(path).name} does not describe its synth. Choose a file made for this player")
    return frames, lanes


def _curve(points: List[Tuple[float, int]]) -> Curve:
    return np.array(points, dtype=float).reshape(-1, 2)


def _within(curve: Curve, start: float, stop: float) -> Curve:
    """Return the points that belong to a note, or the last one before it."""
    first, last = np.searchsorted(curve[:, 0], [start - 1e-6, stop - 1e-6])
    return curve[first:last] if last > first else curve[max(0, first - 1) : first]


def _add_tone(out: np.ndarray, about: Dict[str, Any], lane: Lane) -> None:
    bends = _curve(lane["bends"])
    levels, phases = (_curve(lane["controls"].get(number, [])) for number in (11, 12))
    for start, stop, key, velocity in lane["notes"]:
        first, last = max(0, round(start * RATE)), min(len(out), round(stop * RATE))
        if last <= first:
            continue
        time = np.arange(first, last) / RATE
        pitch = np.full(len(time), float(key))
        bend, level, phase = (_within(curve, start, stop) for curve in (bends, levels, phases))
        if len(bend):
            pitch += about["span"] * np.interp(time, bend[:, 0], bend[:, 1]) / 8192
        turn = 2 * np.pi * np.cumsum(440 * 2 ** ((pitch - 69) / 12)) / RATE
        if len(phase):
            turn += np.interp(time, phase[:, 0], np.unwrap(2 * np.pi * phase[:, 1] / 127)) - turn[0]
        wave = np.sqrt(2) * about["peak"] * (velocity / 127) ** 2 * np.sin(turn)
        if len(level):
            wave *= (np.interp(time, level[:, 0], level[:, 1]) / 127) ** 2
        fade = min(round(_FADE * RATE), len(wave) // 2)
        if fade:
            ramp = np.sin(np.linspace(0, np.pi / 2, fade)) ** 2
            wave[:fade] *= ramp
            wave[-fade:] *= ramp[::-1]
        if about.get("side") is None:
            out[first:last] += wave.astype(np.float32)[:, None]
        else:
            out[first:last, int(about["side"])] += wave.astype(np.float32)


def _add_noise(out: np.ndarray, about: Dict[str, Any], lane: Lane) -> None:
    """Add noise in each band. The seed is fixed, so a file always sounds the same."""
    random = np.random.default_rng(93871)
    for number, low, high, peak, width in about["bands"]:
        points = _curve(lane["controls"].get(int(number), []))
        if not len(points):
            continue
        band = signal.butter(4, [low, high], btype="bandpass", fs=RATE, output="sos")
        response = np.abs(signal.sosfreqz(band, worN=4096)[1])
        peak = peak / np.sqrt(np.mean(response**2))
        state = np.zeros((len(band), 2, 2))
        for first in range(0, len(out), 4 * RATE):
            time = np.arange(first, min(first + 4 * RATE, len(out))) / RATE
            level = (np.interp(time, points[:, 0], points[:, 1], left=0, right=0) / 127) ** 2 * peak
            noise, state = signal.sosfilt(band, random.standard_normal((len(time), 2)), axis=0, zi=state)
            middle, side = noise[:, 0] * np.sqrt(1 - width**2), noise[:, 1] * width
            out[first : first + len(time), 0] += (middle + side) * level
            out[first : first + len(time), 1] += (middle - side) * level


def render(path: Path) -> np.ndarray:
    """Play one file in stereo at 44.1 kHz."""
    frames, lanes = read_lanes(path)
    out = np.zeros((frames, 2), dtype=np.float32)
    for about, lane in lanes:
        if about["mode"] == "tone":
            _add_tone(out, about, lane)
        elif about["mode"] == "noise":
            _add_noise(out, about, lane)
        else:
            raise ValueError(f"{Path(path).name} needs a newer player")
    return out


def render_folder(folder: Path) -> np.ndarray:
    """Play every part in a folder together. They hold their own levels."""
    files = sorted(file for file in Path(folder).iterdir() if file.suffix.lower() == ".mid")
    if not files:
        raise ValueError(f"{folder} holds no MIDI files")
    mix = render(files[0])
    for file in files[1:]:
        part = render(file)
        if len(part) != len(mix):
            raise ValueError(f"{file.name} belongs to another song")
        mix += part
    return mix


def main() -> None:
    import soundfile as sf

    parser = argparse.ArgumentParser(description="Play the synth MIDI files of Basic Pitch without any samples.")
    parser.add_argument("midi", type=Path, help="A synth MIDI file, or a folder of them to play together.")
    parser.add_argument("output", type=Path, help="New WAV file.")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".wav" or args.output.exists():
        parser.error("Choose a new file name that ends in .wav")
    try:
        sound = render_folder(args.midi) if args.midi.is_dir() else render(args.midi)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    sf.write(str(args.output), sound, RATE, subtype="FLOAT")


if __name__ == "__main__":
    main()
