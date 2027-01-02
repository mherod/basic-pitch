"""Check the stereo drum triggers without needing recorded music or a separation model."""

import base64
import json
from pathlib import Path
import shutil
from typing import Any, Dict, List, Tuple
from unittest.mock import Mock

import mido
import numpy as np
import pytest

from basic_pitch import performance_live_kit as kit
from basic_pitch import performance_mixer as mixer
from basic_pitch import soundfont

needs_audio = pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("fluidsynth")), reason="Needs FFmpeg and FluidSynth"
)
TIMES = [0.131, 0.213, 0.419, 0.579, 0.761, 0.812, 1.129, 1.318]


def pulses(rate: int) -> np.ndarray:
    wave = np.zeros((rate * 2, 2), dtype=np.float32)
    rng = np.random.default_rng(11)
    for index, time in enumerate(TIMES):
        start = round(rate * time)
        wave[start : start + 720, index % 2] = rng.normal(0, 0.08, 720) * np.hanning(720)
    return wave


def conductor() -> mido.MidiFile:
    score = mido.MidiFile(type=1, ticks_per_beat=960)
    track = score.add_track()
    track.append(mido.MetaMessage("set_tempo", tempo=490000))
    track.append(mido.MetaMessage("time_signature", numerator=3, denominator=4))
    track.append(mido.MetaMessage("set_tempo", tempo=760000, time=1337))
    return score


@pytest.mark.parametrize("rate", [44100, 48000])
def test_hit_times_survive_tempo_changes_rolls_and_rests(tmp_path: Path, rate: int) -> None:
    wave = pulses(rate)
    saved = kit.write_kit(tmp_path, wave, rate, conductor())
    assert saved is not None and saved["events"] == len(TIMES)
    midi = mido.MidiFile(str(tmp_path / "Drums.mid"))
    assert [m.tempo for m in midi.tracks[0] if m.type == "set_tempo"] == [490000, 760000]
    assert [m.numerator for m in midi.tracks[0] if m.type == "time_signature"] == [3]
    now = 0.0
    starts = []
    keys = set()
    for event in midi:
        now += event.time
        if event.type == "note_on" and event.velocity:
            assert event.channel == 9
            starts.append(now)
            keys.add((event.note, event.velocity))
    assert len(keys) == len(TIMES)
    assert starts == pytest.approx(TIMES, abs=0.012)
    assert midi.length < 1.5
    assert (tmp_path / "Drums.sf2").read_bytes()[8:12] == b"sfbk"


def test_no_clicks_at_slice_and_processing_boundaries() -> None:
    rate = 44100
    wave = np.tile(pulses(rate), (4, 1))
    wave[:, 1] = 0.0
    actual = kit.clarify(wave, None, rate)
    np.testing.assert_allclose(actual, kit._block(wave, None, rate), atol=0.00005)
    assert not actual[:, 1].any()
    wave[:] = [0.25, -0.125]
    _, position = kit._clock(conductor(), rate)
    cuts = [(t, 2) for t in (0, 10601, 21882, 32007, 48220)]
    slices = kit._slices(wave, cuts, position, rate)[2]
    rebuilt = np.zeros_like(wave)
    for (at, _), (_, _, _, piece) in zip(cuts, slices):
        frame = position(at)[1]
        rebuilt[frame : frame + len(piece)] += piece
    np.testing.assert_allclose(rebuilt[500:-500], wave[500:-500], atol=0.004)


def inputs(folder: Path) -> Tuple[Path, Dict[str, Any]]:
    score = folder / "test.mid"
    conductor().save(str(score))
    tracks = folder / "tracks"
    tracks.mkdir()
    wave = pulses(mixer.RATE)
    data = mixer.pack_track(tracks, "drums-original", wave)
    page = {
        "rate": mixer.RATE,
        "frames": len(wave),
        "marker": mixer.MARK,
        "lead": mixer.LEAD,
        "rows": [{"key": "drums", "sources": {"original": data}}],
    }
    return score, page


@needs_audio
def test_web_and_native_stems_make_identical_banks_and_a_real_stereo_preview(tmp_path: Path) -> None:
    score, page = inputs(tmp_path)
    balance: Dict[str, Any] = {"drums": {}}
    mixer._add_live_kit(tmp_path, score, page, balance)
    folder = tmp_path / "Live kit"
    assert page["liveKit"] == len(TIMES)
    sources = page["rows"][0]["sources"]
    assert sources["live-kit"]["label"] == "Live kit"
    preview = kit._unpack(tmp_path, page, sources["live-kit"])
    assert preview.shape == (mixer.RATE * 2, 2)
    # Alternate the active channel and check the actual rendered timestamps.
    for index, time in enumerate(TIMES):
        start = round(time * mixer.RATE)
        block = np.abs(preview[start : start + 1200])
        left, right = block.max(axis=0)
        assert max(left, right) > 0.02
        assert (left > right) == (index % 2 == 0)
    assert abs(preview[int(mixer.RATE * 1.7) :]).max() < 0.001
    assert kit.build_live_kit(tmp_path, score, page) is None
    native = tmp_path / "native"
    (native / "tracks").mkdir(parents=True)
    (native / "mixer.json").write_text(json.dumps(page))
    wrapper = (tmp_path / "tracks" / "drums-original.js").read_text()
    (native / "tracks" / "drums-original.mp3").write_bytes(base64.b64decode(wrapper.split('"')[3], validate=True))
    assert kit.build_live_kit(native, score)
    for name in ("kit.json", "Drums.mid", "Drums.sf2"):
        assert (native / "Live kit" / name).read_bytes() == (folder / name).read_bytes()


@needs_audio
@pytest.mark.parametrize("failure", ["bank", "preview"])
def test_mixer_keeps_working_when_optional_kit_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    score = tmp_path / "score.mid"
    conductor().save(str(score))
    folder = tmp_path / "mixer"
    wave = pulses(mixer.RATE)
    edition = mixer.Edition(lambda names: wave.copy(), {"drums": ["Drums"]}, {})
    if failure == "bank":
        monkeypatch.setattr(kit, "build_live_kit", Mock(side_effect=OSError("out of room")))
    else:
        monkeypatch.setattr(mixer, "play_file", Mock(side_effect=RuntimeError("render failed")))
    page = mixer.build_mixer(
        folder,
        "Test",
        {"drums": "Drums"},
        {"midi": edition, "original": edition},
        len(wave),
        [],
        sung=False,
        live_kit=score,
    )
    assert set(page["rows"][0]["sources"]) == {"original", "midi"}
    assert mixer.check_mixer(folder) == []
    root = folder / "Live kit"
    if failure == "bank":
        assert page["liveKit"] == 0 and not root.exists()
        return
    # If only the preview failed, a native sampler can still play the complete kit.
    assert page["liveKit"] == len(TIMES)
    meta = root / "kit.json"
    original = meta.read_text()
    meta.write_text(json.dumps({**json.loads(original), "events": 99}))
    assert "kit.json" in mixer.check_mixer(folder)[0]
    meta.write_text(original)
    midi = root / "Drums.mid"
    data = midi.read_bytes()
    conductor().save(str(midi))
    assert "Drums.mid" in mixer.check_mixer(folder)[0]
    midi.write_bytes(data)
    sf2 = root / "Drums.sf2"
    sf2.write_bytes(sf2.read_bytes()[:-1])
    assert "Drums.sf2" in mixer.check_mixer(folder)[0]
    sf2.rename(root / "elsewhere.sf2")
    assert "Drums.sf2" in mixer.check_mixer(folder)[0]


@needs_audio
def test_bad_audio_and_failed_bank_writer_cannot_publish_a_partial_kit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    score, page = inputs(tmp_path)
    wrapper = tmp_path / "tracks" / "drums-original.js"
    original = wrapper.read_bytes()
    wrapper.write_bytes(original + b"extra()")
    with pytest.raises(ValueError, match="wrapper"):
        kit.build_live_kit(tmp_path, score, page)
    wrapper.write_bytes(original)
    monkeypatch.setattr(soundfont, "write_soundfont", Mock(side_effect=OSError("out of room")))
    with pytest.raises(OSError, match="out of room"):
        kit.build_live_kit(tmp_path, score, page)
    assert not (tmp_path / "Live kit").exists()
    assert set(tmp_path.iterdir()) == {score, wrapper.parent}


def test_unsupported_or_silent_drums_leave_other_sources_alone(tmp_path: Path) -> None:
    assert kit.attacks(np.zeros((44100, 2), dtype=np.float32), 44100) == []
    score = tmp_path / "absent.mid"
    cases: List[Tuple[int, int, Dict[str, Any]]] = [
        (44100, 88200, {}),
        (16000, 32000, {"original": {}}),
        (48000, 200, {"original": {}}),
    ]
    for rate, frames, original in cases:
        page = {"rate": rate, "frames": frames, "rows": [{"key": "drums", "sources": original}]}
        assert kit.build_live_kit(tmp_path, score, page) is None
    assert not list(tmp_path.iterdir())
