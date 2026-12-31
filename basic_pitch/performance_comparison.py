"""Create portable previews from the source recording and the two MIDI renders."""

import math
from pathlib import Path
import shutil
import subprocess
from typing import List, Sequence


def _encode(args: Sequence[str], output: Path) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-n",
            *args,
            "-codec:a",
            "libmp3lame",
            "-q:a",
            "0",
            str(output.resolve()),
        ],
        check=True,
    )


def transcode_source(source: Path, output: Path) -> None:
    """Preserve an existing MP3 without encoding it a second time."""
    if source.suffix.lower() == ".mp3":
        with source.open("rb") as original, output.open("xb") as copy:
            shutil.copyfileobj(original, copy)
    else:
        # Decoded lossy sources can peak above full scale. Leave headroom
        # for the second codec without limiting or shifting the waveform.
        _encode(["-i", str(source.resolve()), "-map", "0:a:0", "-vn", "-af", "volume=-3dB"], output)


def render_comparison(before: Path, after: Path, output: Path, starts: Sequence[float], duration: float) -> None:
    """Play each passage twice, with 200 ms within each pair and 500 ms after it."""
    if not 1 <= len(starts) <= 5 or any(not math.isfinite(t) or t < 0 for t in starts):
        raise ValueError("Choose one to five nonnegative, finite start times")
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Comparison duration must be positive and finite")

    # Seek to each passage independently. Padding keeps both versions in sync
    # even when one MIDI performance ends before the requested passage.
    inputs = []
    filters: List[str] = []
    fade_in, fade_out = min(0.012, duration / 4), min(0.06, duration / 4)
    for start in starts:
        for source, gap in ((before, 0.2), (after, 0.5)):
            index = len(filters)
            inputs.extend(["-ss", str(start), "-t", str(duration), "-i", str(source.resolve())])
            filters.append(
                f"[{index}:a:0]asetpts=PTS-STARTPTS,aformat=sample_rates=44100:channel_layouts=stereo,"
                f"apad=whole_dur={duration},atrim=duration={duration},"
                f"afade=t=in:d={fade_in},afade=t=out:st={duration - fade_out}:d={fade_out},"
                f"apad=pad_dur={gap}[a{index}]"
            )
    labels = "".join(f"[a{i}]" for i in range(len(filters)))
    graph = ";".join(filters + [f"{labels}concat=n={len(filters)}:v=0:a=1[mix]"])
    _encode([*inputs, "-filter_complex", graph, "-map", "[mix]"], output)
