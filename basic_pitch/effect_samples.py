"""Save individually triggered sound effects from the recording as a portable sampler bank."""

import csv
import re
import shutil
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pretty_midi
from scipy.io import wavfile


@dataclass(frozen=True)
class EffectClip:
    """A mono excerpt and its original position in the recording, in seconds."""

    label: str
    start: float
    end: float
    audio: np.ndarray
    sample_rate: int
    confidence: float
    stem: str


def _pcm(clip: EffectClip) -> np.ndarray:
    """Preserve the recording's dynamics and taper each cut over at most 3 ms."""
    samples = clip.audio.astype(np.float64, copy=True)
    fade = min(round(0.003 * clip.sample_rate), len(samples) // 4)
    ramp = np.linspace(0, 1, fade)
    samples[:fade] *= ramp
    samples[-fade:] *= ramp[::-1]
    return np.rint(samples.clip(-1, 1) * 32767).astype("<i2")


def _chunk(name: bytes, data: bytes) -> bytes:
    """All chunks in this 16-bit mono bank have even lengths."""
    return struct.pack("<4sI", name, len(data)) + data


def _soundfont(samples: bytes, headers: bytes, first_key: int, count: int) -> bytes:
    """SoundFont 2.01, bank 0 preset 0. One instrument holds one non-looping zone per clip."""
    pack = struct.pack
    info = _chunk(b"ifil", pack("<HH", 2, 1)) + _chunk(b"isng", b"EMU8000\0") + _chunk(b"INAM", b"Effects\0")
    # The terminal record in each table gives the end index of the preceding record.
    presets = pack("<20sHHHIII", b"Effects", 0, 0, 0, 0, 0, 0) + pack("<20sHHHIII", b"EOP", 0, 0, 1, 0, 0, 0)
    instruments = pack("<20sH20sH", b"Effects", 0, b"EOI", count)
    bags = b"".join(pack("<HH", 2 * i, 0) for i in range(count + 1))
    # Each zone has a keyRange (43) and a sampleID (53). The sample header's root
    # key equals its trigger key, so every excerpt plays at the recorded pitch.
    zones = b"".join(pack("<HBBHH", 43, key, key, 53, key - first_key) for key in range(first_key, first_key + count))
    tables = b"".join(
        [
            _chunk(b"phdr", presets),
            _chunk(b"pbag", pack("<4H", 0, 0, 1, 0)),
            _chunk(b"pmod", bytes(10)),
            _chunk(b"pgen", pack("<4H", 41, 0, 0, 0)),  # instrument 0
            _chunk(b"inst", instruments),
            _chunk(b"ibag", bags),
            _chunk(b"imod", bytes(10)),
            _chunk(b"igen", zones + bytes(4)),
            _chunk(b"shdr", headers + b"EOS" + bytes(43)),
        ]
    )
    return _chunk(
        b"RIFF",
        b"sfbk"
        + _chunk(b"LIST", b"INFO" + info)
        + _chunk(b"LIST", b"sdta" + _chunk(b"smpl", samples))
        + _chunk(b"LIST", b"pdta" + tables),
    )


def save_effect_samples(directory: Path, clips: Sequence[EffectClip], midi_tempo: float) -> None:
    """Save WAV, SFZ and SF2 files with matching MIDI triggers and cue times.

    Up to 128 excerpts receive separate keys, even when the label repeats. Empty
    input writes nothing. An existing directory is never replaced.
    """
    if not clips:
        return
    if len(clips) > 128:
        raise ValueError("A sampler bank can address at most 128 effect clips")
    if not np.isfinite(midi_tempo) or midi_tempo <= 0:
        raise ValueError("MIDI tempo must be positive and finite")
    for clip in clips:
        if (
            not np.isfinite([clip.start, clip.end, clip.confidence]).all()
            or not 0 <= clip.start < clip.end
            or not 0 <= clip.confidence <= 1
            or not 400 <= clip.sample_rate <= 50000
            or clip.audio.ndim != 1
            or len(clip.audio) < 48
            or not np.isfinite(clip.audio).all()
            or abs(len(clip.audio) - (clip.end - clip.start) * clip.sample_rate) > 1.001
        ):
            raise ValueError(f"Invalid mono effect clip for {clip.label!r} at {clip.start}s")

    first_key = min(60, 128 - len(clips))
    midi = pretty_midi.PrettyMIDI(initial_tempo=midi_tempo, resolution=960)
    instrument = pretty_midi.Instrument(program=0, name="Effects")
    midi.instruments.append(instrument)
    samples = bytearray()
    headers = bytearray()
    directory.mkdir(parents=True, exist_ok=False)
    try:
        (directory / "Samples").mkdir()
        with (directory / "cues.csv").open("w", encoding="utf-8", newline="") as sheet, (
            directory / "Effects.sfz"
        ).open("w", encoding="ascii") as sfz:
            cues = csv.writer(sheet)
            cues.writerow(["start_time_s", "end_time_s", "label", "stem", "confidence", "midi_key", "sample"])
            sfz.write("<group> loop_mode=one_shot\n")
            for key, clip in enumerate(sorted(clips, key=lambda c: c.start), first_key):
                label = re.sub("[^A-Za-z0-9_-]+", "-", clip.label).strip("-")[:40] or "effect"
                name = f"{key:03d}-{label}"
                path = f"Samples/{name}.wav"
                pcm = _pcm(clip)
                wavfile.write(directory / path, clip.sample_rate, pcm)
                cues.writerow([clip.start, clip.end, clip.label, clip.stem, clip.confidence, key, path])
                sfz.write(f"<region> key={key} sample={path}\n")
                instrument.notes.append(pretty_midi.Note(127, key, clip.start, clip.end))

                start = len(samples) // 2
                end = start + len(pcm)
                headers.extend(
                    struct.pack(
                        "<20sIIIIIBbHH",
                        name.encode("ascii")[:19],
                        start,
                        end,
                        start + 8,
                        end - 8,
                        clip.sample_rate,
                        key,
                        0,
                        0,
                        1,
                    )
                )
                samples.extend(pcm.tobytes())
                samples.extend(bytes(46 * 2))  # SoundFont requires 46 silent samples after each waveform.

        midi.write(str(directory / "Effects.mid"))
        (directory / "Effects.sf2").write_bytes(_soundfont(bytes(samples), bytes(headers), first_key, len(clips)))
    except Exception:
        shutil.rmtree(directory, ignore_errors=True)
        raise
