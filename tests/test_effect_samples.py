"""Exercise the effect sampler with diagnostic tones and exact timestamps."""

import csv
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import numpy as np
import pretty_midi
import pytest
from scipy.io import wavfile

from basic_pitch.effect_samples import EffectClip, save_effect_samples


def _clip(start: float, frequency: int, rate: int = 22050) -> EffectClip:
    audio = 0.5 * np.cos(np.arange(rate // 5) * (2 * np.pi * frequency / rate))
    return EffectClip("ring", start, start + 0.2, audio, rate, 0.9, "other")


def test_sampler_uses_recorded_timing_and_one_key_per_copy(tmp_path: Path) -> None:
    out = tmp_path / "bank"
    early = _clip(0.231, 440)
    late = replace(_clip(0.318, 660, 44100), label="../ring/name")
    source = early.audio.copy()
    save_effect_samples(out, [late, early], 156)
    np.testing.assert_array_equal(source, early.audio)
    midi = pretty_midi.PrettyMIDI(str(out / "Effects.mid"))
    assert midi.get_tempo_changes()[1][0] == pytest.approx(156, abs=0.001)
    with (out / "cues.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [row["label"] for row in rows] == [early.label, late.label]
    assert [row["stem"] for row in rows] == ["other", "other"]
    mapping = (out / "Effects.sfz").read_text()
    notes = sorted(midi.instruments[0].notes, key=lambda n: n.start)
    assert [n.pitch for n in notes] == [60, 61]
    for row, note, clip in zip(rows, notes, [early, late]):
        assert int(row["midi_key"]) == note.pitch
        assert note.start == pytest.approx(clip.start, abs=0.001)
        assert note.end == pytest.approx(clip.end, abs=0.001)
        assert f"key={note.pitch} sample={row['sample']}" in mapping
        assert (out / row["sample"]).parent == out / "Samples"
        rate, audio = wavfile.read(out / row["sample"])
        assert rate == clip.sample_rate
        assert len(audio) == len(clip.audio)
        assert audio[0] == audio[-1] == 0
        np.testing.assert_allclose(audio[200:-200] / 32767, clip.audio[200:-200], atol=0.00002)
    assert (out / "Effects.sf2").read_bytes()[8:12] == b"sfbk"


def test_export_preserves_existing_files_and_rejects_invalid_clips(tmp_path: Path) -> None:
    out = tmp_path / "bank"
    clip = _clip(0.35, 500)
    save_effect_samples(out, [], 120)
    assert not out.exists()
    for invalid in [replace(clip, end=1.9), replace(clip, audio=clip.audio[None, :]), replace(clip, start=np.nan)]:
        with pytest.raises(ValueError):
            save_effect_samples(out, [invalid], 120)
    with pytest.raises(ValueError, match="128"):
        save_effect_samples(out, [clip] * 129, 120)
    assert not out.exists()
    out.mkdir()
    (out / "Effects.mid").write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        save_effect_samples(out, [clip], 120)
    assert (out / "Effects.mid").read_bytes() == b"keep"


def test_sampler_full_key_range(tmp_path: Path) -> None:
    out = tmp_path / "bank"
    clip = _clip(0.5, 660)
    save_effect_samples(out, [clip] * 128, 120)
    midi = pretty_midi.PrettyMIDI(str(out / "Effects.mid"))
    assert sorted(n.pitch for n in midi.instruments[0].notes) == list(range(128))


@pytest.mark.skipif(not shutil.which("fluidsynth"), reason="FluidSynth is optional")
def test_soundfont_renders_the_original_clips(tmp_path: Path) -> None:
    out = tmp_path / "bank"
    clips = [_clip(0.18, 440), _clip(0.61, 730, 44100)]
    save_effect_samples(out, clips, 120)
    render = tmp_path / "render.wav"
    subprocess.run(
        [
            "fluidsynth",
            "-ni",
            "-q",
            "-R",
            "0",
            "-C",
            "0",
            "-r",
            "44100",
            "-F",
            str(render),
            str(out / "Effects.sf2"),
            str(out / "Effects.mid"),
        ],
        check=True,
    )
    rate, stereo = wavfile.read(render)
    mono = stereo.mean(axis=1)
    for clip, frequency in zip(clips, [440, 730]):
        first = round(rate * clip.start)
        excerpt = mono[first : first + round(0.2 * rate)]
        spectrum = np.abs(np.fft.rfft(excerpt))
        assert np.argmax(spectrum) * rate / len(excerpt) == pytest.approx(frequency, abs=5)
        assert np.std(excerpt) > 100 * np.std(mono[first - 1500 : first])
