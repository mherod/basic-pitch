"""Check audible order and timing of the real encoded comparisons."""

from pathlib import Path
import shutil
from typing import List

import numpy as np
import pytest
import soundfile as sf

from basic_pitch.performance_comparison import render_comparison, transcode_source


def test_source_mp3_is_copied_losslessly(tmp_path: Path) -> None:
    source = tmp_path / "singer's track.MP3"
    source.write_bytes(b"original bytes")
    output = tmp_path / "source.mp3"
    transcode_source(source, output)
    assert output.read_bytes() == source.read_bytes()
    with pytest.raises(FileExistsError):
        transcode_source(source, output)


@pytest.mark.parametrize("starts,duration", [([], 1), ([0] * 6, 1), ([-1], 1), ([np.nan], 1), ([0], 0), ([0], np.inf)])
def test_invalid_window(tmp_path: Path, starts: List[float], duration: float) -> None:
    with pytest.raises(ValueError):
        render_comparison(tmp_path / "a", tmp_path / "b", tmp_path / "out", starts, duration)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="optional MP3 renderer")
def test_source_conversion_leaves_headroom(tmp_path: Path) -> None:
    tone = np.sin(2 * np.pi * 220 * np.arange(22050) / 22050)
    source = tmp_path / "test.wav"
    sf.write(str(source), tone, 22050)
    transcode_source(source, tmp_path / "source.mp3")
    audio, rate = sf.read(str(tmp_path / "source.mp3"))
    assert rate == 22050 and len(tone) == len(audio)
    assert np.std(audio) == pytest.approx(0.5, abs=0.03)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="optional MP3 renderer")
def test_play_pairs_with_short_and_missing_tails(tmp_path: Path) -> None:
    # A short sound in the left channel represents the initial render. A longer
    # sound on the right identifies the revision, even near the end of the file.
    rng = np.random.default_rng(22)
    for i, size in enumerate((2205, 22050)):
        signal = np.zeros((size, 2))
        signal[:, i] = rng.normal(0, 0.1, size)
        wav = tmp_path / f"test's {i}.wav"
        sf.write(str(wav), signal, 22050)
        transcode_source(wav, wav.with_suffix(".mp3"))
    output = tmp_path / "comparison.mp3"
    render_comparison(tmp_path / "test's 0.mp3", tmp_path / "test's 1.mp3", output, [0, 0.6], 0.2)
    audio, rate = sf.read(str(output))
    assert len(audio) / rate == pytest.approx(2.2, abs=0.001)

    def level(time: float, channel: int) -> float:
        return float(np.std(audio[round(time * rate) : round((time + 0.03) * rate), channel]))

    assert level(0.03, 0) > 0.03
    assert level(0.15, 0) < 0.001
    assert level(0.44, 1) > 0.03
    assert level(1.13, 0) < 0.001
    assert level(1.54, 1) > 0.03
    for gap in (0.3, 0.8, 1.4, 1.9):
        assert max(level(gap, 0), level(gap, 1)) < 0.001
