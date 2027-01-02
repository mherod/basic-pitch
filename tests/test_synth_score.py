"""A stem becomes MIDI for sine waves and noise, and its own small player turns that into the same sound again."""

import json
from pathlib import Path
import shutil
import subprocess
import sys
from typing import List

import mido
import numpy as np
import pytest
from scipy import signal
import soundfile as sf

from basic_pitch import synth_player
from basic_pitch.kit_check import EDGES, band_error
from basic_pitch.performance_file import write_midi
from basic_pitch.resonances import RATE, band_rms, side_share
from basic_pitch.synth_score import change_level, thin_curve, write_synth
from performance_synth import line, melody, song


def _stereo(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return np.stack([left, right], axis=1).astype(np.float32)


def _burst(at: float, seconds: float, hz: float = 83.0, length: float = 0.18) -> np.ndarray:
    wave = np.zeros(round(seconds * RATE))
    time = np.arange(round(length * RATE)) / RATE
    first = round(at * RATE)
    wave[first : first + len(time)] = 0.12 * np.sin(2 * np.pi * hz * time) * np.hanning(len(time))
    return wave


def _peak(wave: np.ndarray, start: float, end: float) -> float:
    return float(np.abs(wave[round(start * RATE) : round(end * RATE)]).max())


def _error(stem: np.ndarray, played: np.ndarray) -> float:
    return band_error(band_rms(stem, EDGES, 4), band_rms(played, EDGES, 4))


def test_each_side_keeps_its_own_notes_and_its_rests(tmp_path: Path) -> None:
    stem = _stereo(_burst(0.15, 1.4), _burst(0.72, 1.4))
    path = tmp_path / "bass.mid"
    write_synth(stem, "bass", path)
    played = synth_player.render(path)
    assert played.shape == stem.shape and np.isfinite(played).all()
    assert _peak(played[:, 0], 0.15, 0.33) > 0.06 and _peak(played[:, 1], 0.72, 0.9) > 0.06
    assert _peak(played[:, 1], 0, 0.6) < 0.004 and _peak(played[:, 0], 0.6, 1.4) < 0.004
    assert _peak(played, 0.45, 0.6) < 1e-4
    # The notes really play the sound. They are not there for show.
    midi = mido.MidiFile(str(path))
    for message in (message for track in midi.tracks for message in track if message.type == "note_on"):
        message.velocity //= 2
    midi.save(str(path))
    assert np.linalg.norm(synth_player.render(path)) < 0.34 * np.linalg.norm(played)


@pytest.mark.parametrize("part", ["bass", "guitar"])
def test_sides_that_are_out_of_phase_do_not_cancel(tmp_path: Path, part: str) -> None:
    tone = _burst(0.2, 1.5, 160.0, 1.0)
    write_synth(_stereo(tone, -tone), part, tmp_path / "wide.mid")
    played = synth_player.render(tmp_path / "wide.mid")
    assert np.linalg.norm(played) == pytest.approx(np.sqrt(2) * np.linalg.norm(tone), rel=0.1)
    assert side_share(played) > 0.95


def test_a_slide_keeps_its_pitch_level_and_phase(tmp_path: Path) -> None:
    time = np.arange(3 * RATE) / RATE
    hz = np.interp(time, [0.5, 1.5, 2.5], [70, 98, 62])
    level = np.interp(time, [0.3, 0.35, 1.0, 2.6, 2.7], [0, 0.3, 0.15, 0.25, 0])
    tone = level * np.sin(2 * np.pi * np.cumsum(hz) / RATE)
    stem = _stereo(tone, tone)
    write_synth(stem, "bass", tmp_path / "slide.mid")
    played = synth_player.render(tmp_path / "slide.mid")
    assert np.corrcoef(played[:, 0], tone)[0, 1] > 0.97
    assert _error(stem, played) < 0.1


def test_noise_starts_at_its_attack_and_never_changes(tmp_path: Path) -> None:
    hit = np.zeros((RATE, 2))
    hit[RATE // 2 : RATE // 2 + 1500] = np.random.default_rng(7).normal(0, 0.05, (1500, 2))
    bright = signal.sosfilt(signal.butter(4, 3000, "highpass", fs=RATE, output="sos"), hit, axis=0)
    path = tmp_path / "hat.mid"
    write_synth(bright.astype(np.float32), "drums", path)
    played = synth_player.render(path)
    assert _peak(played, 0, 0.48) < 1e-4
    assert _peak(played, 0.5, 0.53) > 0.02
    assert np.array_equal(played, synth_player.render(path))


def test_a_curve_loses_only_the_points_that_a_line_replaces() -> None:
    codes = [0] * 40 + [90, 127, 120, 111, 101, 90, 80, 70, 60, 50, 40, 30, 20, 10] + [0] * 30 + [64] * 20
    kept = list(thin_curve(codes))
    steps, values = zip(*kept)
    drawn = np.interp(np.arange(len(codes)), steps, values)
    assert np.abs(drawn - codes).max() <= 1.0 and len(kept) < len(codes) / 4
    assert not drawn[:40].any() and not drawn[54:84].any()
    assert list(thin_curve([])) == [] and list(thin_curve([5])) == [(0, 5)]


def test_every_track_says_what_it_needs(tmp_path: Path) -> None:
    """Other players must be able to tell that this is no General MIDI file. No two lanes share their bends."""
    time = np.arange(2 * RATE) / RATE
    hums = (80, 160, 230, 300, 390, 480, 600, 730, 880, 1060)
    tones = np.sum([0.02 * np.sin(2 * np.pi * hz * time) for hz in hums], axis=0)
    noise = np.random.default_rng(3).normal(0, 0.02, len(time))
    path = tmp_path / "other.mid"
    found = write_synth(_stereo(tones + noise, tones - noise), "other", path)
    assert found["tones"] > 15 and found["noise"]
    lanes: List[List[int]] = []
    for track in mido.MidiFile(str(path)).tracks[1:]:
        port = next(message.port for message in track if message.type == "midi_port")
        about = next(json.loads(m.text.split(" ", 1)[1]) for m in track if m.type == "text")
        channels = {message.channel for message in track if hasattr(message, "channel")}
        assert len(channels) == 1 and (channels == {9}) == (about["mode"] == "noise")
        assert not any(message.type == "sysex" for message in track)
        lanes.append([port, *channels])
        ranges = [(m.control, m.value) for m in track if m.type == "control_change" and m.control in (6, 38, 100, 101)]
        if about["mode"] == "tone":
            assert ranges == [(101, 0), (100, 0), (6, 12), (38, 0), (101, 127), (100, 127)]
    assert len({tuple(lane) for lane in lanes}) == len(lanes) == found["tones"] + 1


def test_a_level_changes_without_touching_the_notes(tmp_path: Path) -> None:
    path = tmp_path / "drums.mid"
    hits = _burst(0.3, 2.0) + np.random.default_rng(5).normal(0, 0.02, 2 * RATE)
    write_synth(_stereo(hits, hits), "drums", path)
    quiet, before = synth_player.render(path), mido.MidiFile(str(path))
    change_level(path, 6.0)
    assert np.allclose(synth_player.render(path), quiet * 10 ** (6 / 20), atol=1e-5)
    for old, new in zip(before.tracks, mido.MidiFile(str(path)).tracks):
        assert [message for message in old if message.type != "text"] == [m for m in new if m.type != "text"]


def test_the_player_follows_the_tempo_of_the_file(tmp_path: Path) -> None:
    path = tmp_path / "bass.mid"
    write_synth(_stereo(_burst(1.0, 2.0), _burst(1.0, 2.0)), "bass", path)
    midi = mido.MidiFile(str(path))
    assert next(message for message in midi.tracks[0] if message.type == "set_tempo").tempo == 500000
    for message in midi.tracks[0]:
        if message.type == "set_tempo":
            message.tempo = 250000
    midi.save(str(path))
    played = synth_player.render(path)
    assert _peak(played, 0.5, 0.6) > 0.05 and _peak(played, 0.95, 2.0) < 1e-4


def test_only_usable_sound_and_usable_files_are_taken(tmp_path: Path) -> None:
    path = tmp_path / "none.mid"
    silent = np.zeros((RATE, 2), dtype=np.float32)
    broken = silent.copy()
    broken[5] = np.nan
    for stem, reason in ((silent, "silent"), (silent[:500], "half a second"), (silent[:, 0], "stereo"), (broken, "")):
        with pytest.raises(ValueError, match=reason):
            write_synth(stem, "drums", path)
    assert not path.exists()
    write_midi(song(line("Lead", melody(4))), path)
    with pytest.raises(ValueError, match="does not describe its synth"):
        synth_player.render(path)
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="no MIDI files"):
        synth_player.render_folder(tmp_path / "empty")


def test_the_player_works_without_this_library(tmp_path: Path) -> None:
    shutil.copyfile(synth_player.__file__, tmp_path / "synth_player.py")
    assert "basic_pitch" not in (tmp_path / "synth_player.py").read_text()
    for part, at in (("bass", 0.2), ("drums", 0.7)):
        write_synth(_stereo(_burst(at, 1.2), _burst(at, 1.2)), part, tmp_path / f"{part}.mid")
    command = [sys.executable, "synth_player.py", ".", "song.wav"]
    subprocess.run(command, cwd=tmp_path, check=True, capture_output=True)
    wave, rate = sf.read(str(tmp_path / "song.wav"), dtype="float32")
    assert rate == RATE and np.array_equal(wave, synth_player.render_folder(tmp_path))
    assert min(_peak(wave, 0.2, 0.38), _peak(wave, 0.7, 0.88)) > 0.06
    again = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)
    assert again.returncode and "new file name" in again.stderr
