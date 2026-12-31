"""Render the exported MIDI with a General MIDI soundfont, including drums and channel controls."""

from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Optional, Sequence, Tuple

import numpy as np
import pretty_midi


def check_renderer(mp3: bool) -> Path:
    for tool in (("fluidsynth", "ffmpeg") if mp3 else ("fluidsynth",)):
        if not shutil.which(tool):
            raise RuntimeError(f"Install {tool} on PATH for performance audio, or request MIDI alone.")
    font = Path(pretty_midi.__file__).with_name("TimGM6mb.sf2")
    if not font.is_file():
        raise FileNotFoundError(f"Missing pretty_midi's General MIDI soundfont: {font}")
    return font


def render_performance(
    midi: pretty_midi.PrettyMIDI,
    sample_rate: int,
    wav: Optional[Path] = None,
    mp3: Optional[Path] = None,
) -> None:
    """Play the same serialized MIDI as the DAW export. Keep the synth's release tail."""
    render_performances([(midi, wav, mp3)], sample_rate)


def render_performances(
    versions: Sequence[Tuple[pretty_midi.PrettyMIDI, Optional[Path], Optional[Path]]], sample_rate: int
) -> None:
    """Render ``(midi, wav, mp3)`` versions with one gain, so parts they share stay equally loud."""
    import soundfile as sf

    versions = [version for version in versions if version[1] is not None or version[2] is not None]
    if not versions:
        return
    font = check_renderer(any(mp3 is not None for _, _, mp3 in versions))
    with tempfile.TemporaryDirectory() as scratch:
        raws = []
        peak = 0.0
        for index, (midi, _, _) in enumerate(versions):
            mid = Path(scratch) / f"performance_{index}.mid"
            raw = Path(scratch) / f"render_{index}.wav"
            midi.write(str(mid))
            subprocess.run(
                [
                    "fluidsynth",
                    "-ni",
                    "-q",
                    "-F",
                    str(raw),
                    "-T",
                    "wav",
                    "-O",
                    "float",
                    "-r",
                    str(sample_rate),
                    "-g",
                    "0.65",
                    "-R",
                    "1",
                    "-C",
                    "0",
                    str(font),
                    str(mid),
                ],
                check=True,
            )
            peak = max([peak, *(float(np.max(np.abs(block))) for block in sf.blocks(str(raw), blocksize=65536))])
            raws.append(raw)
        # Floating point preserves transients above full scale. Leave headroom for encoding
        # and cap the boost so a mostly silent recording cannot amplify background noise.
        gain = min(2.0, 0.84 / max(peak, 1e-6))
        for raw, (_, wav, mp3) in zip(raws, versions):
            if wav is not None:
                with sf.SoundFile(str(wav), "w", samplerate=sample_rate, channels=2, subtype="PCM_24") as out:
                    for block in sf.blocks(str(raw), blocksize=65536):
                        out.write(block * gain)
            if mp3 is not None:
                encoded = raw.with_suffix(".mp3")
                subprocess.run(
                    [
                        "ffmpeg",
                        "-nostdin",
                        "-v",
                        "error",
                        "-i",
                        str(raw),
                        "-af",
                        f"volume={gain}",
                        "-codec:a",
                        "libmp3lame",
                        "-q:a",
                        "0",
                        str(encoded),
                    ],
                    check=True,
                )
                shutil.copyfile(encoded, mp3)
