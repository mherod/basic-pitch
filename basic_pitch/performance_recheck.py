"""Compare two saved performances against the same recording without transcribing again."""

import argparse
import json
from pathlib import Path
from subprocess import CalledProcessError
from tempfile import TemporaryDirectory
from typing import Optional, Sequence

import pretty_midi

from basic_pitch.performance_evaluation import evaluate_audio
from basic_pitch.performance_render import render_performance

_MIDI = {".mid", ".midi"}


def _playback(path: Path, wav: Path) -> Path:
    if path.suffix.lower() not in _MIDI:
        return path
    try:
        performance = pretty_midi.PrettyMIDI(str(path))
    except (OSError, EOFError, ValueError, KeyError, IndexError) as exc:
        raise ValueError(f"Cannot read MIDI file {path}") from exc
    render_performance(performance, 44100, wav=wav)
    return wav


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Compare two existing performances against the same local recording without running inference."
    )
    parser.add_argument("source", type=Path, help="Original audio recording")
    parser.add_argument("before", type=Path, help="Earlier audio render or MIDI file (MIDI requires FluidSynth)")
    parser.add_argument("after", type=Path, help="Revised audio render or MIDI file")
    parser.add_argument("-o", "--output", type=Path, help="Write a new JSON file instead of printing to stdout")
    args = parser.parse_args(argv)
    for path in (args.source, args.before, args.after):
        if not path.is_file():
            parser.error(f"Expected a local file at {path}")
    if args.source.suffix.lower() in _MIDI:
        parser.error("Use the original audio recording as the source")
    if args.output and args.output.exists():
        parser.error(f"Output already exists at {args.output}")

    try:
        with TemporaryDirectory() as scratch:
            before = _playback(args.before, Path(scratch) / "before.wav")
            after = _playback(args.after, Path(scratch) / "after.wav")
            report = evaluate_audio(args.source, before, after)
        data = json.dumps(report, indent=2, allow_nan=False)
        if args.output:
            with args.output.open("x", encoding="utf-8") as output:
                print(data, file=output)
        else:
            print(data)
    except (CalledProcessError, OSError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
