"""Drums and bass are fitted to stock sounds, and only what comes closer goes into the saved file. All synthetic."""

import json
from pathlib import Path
import shutil
from typing import Any, Dict, List, Sequence, Tuple

import mido
import numpy as np
import pretty_midi
import pytest
from scipy import signal
import soundfile as sf

from basic_pitch import gm_drums, gm_refit
from basic_pitch.bank_free import GENERAL_MIDI, SYNTH, list_auditions, list_editions, rebuild_saved, write_synths
from basic_pitch.gm_bass import fit_bass, is_wide, read_bass
from basic_pitch.gm_drums import hear_kit, match_hits, write_hits
from basic_pitch.gm_refit import refit, replace_tracks, set_level, standard_kit
from basic_pitch.performance_file import write_midi
from basic_pitch.performance_stems import measure_loudness
from basic_pitch.resonances import RATE, Tone, band_rms, find_gates, fold, new_song, write_tone
from basic_pitch.saved_mixer import play_saved
from performance_synth import beat, line, melody, play, song

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="Needs FFmpeg")
needs_synth = pytest.mark.skipif(not shutil.which("fluidsynth"), reason="Needs FluidSynth")


@pytest.fixture
def small_synth(monkeypatch: pytest.MonkeyPatch) -> None:
    """Play trial tracks without a soundfont."""
    monkeypatch.setattr(gm_drums, "play_tracks", play)


def _stereo(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return np.stack([left, right], axis=1).astype(np.float32)


def _saw(notes: Sequence[Tuple[float, float, float, float]], seconds: float) -> np.ndarray:
    """Play ``(start, end, first key, last key)`` with six harmonics."""
    wave = np.zeros(round(seconds * RATE))
    for start, end, first, last in notes:
        time = np.arange(round((end - start) * RATE)) / RATE
        keys = np.interp(time, [0.1, max(0.11, end - start - 0.1)], [first, last])
        turn = 2 * np.pi * np.cumsum(440 * 2 ** ((keys - 69) / 12)) / RATE
        tone = np.sum([np.sin(n * turn) / n for n in range(1, 7)], axis=0)
        at = round(start * RATE)
        wave[at : at + len(time)] = 0.15 * tone * np.minimum(1, np.minimum(time, time[::-1]) / 0.006)
    return wave


def test_stereo_folds_into_mono_without_losing_a_side() -> None:
    time = np.arange(RATE) / RATE
    tone = (0.3 * np.sin(2 * np.pi * 110 * time)).astype(np.float32)
    for right in (tone, -tone, 0 * tone, tone / 2):
        both = _stereo(tone, right)
        inside = slice(2000, -2000)
        assert np.sqrt(np.mean(fold(both)[inside] ** 2)) == pytest.approx(np.sqrt(np.mean(both[inside] ** 2)), rel=0.02)
    assert np.array_equal(fold(tone), tone)


def test_a_double_hit_stays_double_and_a_steady_tone_stays_one() -> None:
    time = np.arange(200) / 200
    hits = np.where(time < 0.2, 0, np.exp(-(time - 0.2) / 0.03)) + np.where(
        time < 0.34, 0, np.exp(-(time - 0.34) / 0.03)
    )
    gates = find_gates(hits, 200)
    assert [first / 200 for first, _ in gates] == pytest.approx([0.2, 0.34], abs=0.011)
    assert len(find_gates(np.where((time > 0.1) & (time < 0.9), 1 + 0.1 * np.sin(40 * time), 0), 200)) == 1


def test_a_bend_range_is_chosen_before_it_is_set(tmp_path: Path) -> None:
    steps = np.arange(100)
    tone = Tone("Tone 1", 0, np.linspace(100, 70, 100), np.full(100, 0.05), 100, [(0, 30), (50, 90)], 0.0 * steps)
    new_song([write_tone(tone, 80, np.full(100, 0.5))]).write(str(tmp_path / "tone.mid"))
    sent = [m for m in mido.MidiFile(str(tmp_path / "tone.mid")).tracks[1] if m.type == "control_change"]
    chosen = [(m.control, m.value) for m in sent if m.control in (6, 38, 100, 101)]
    assert chosen == [(101, 0), (100, 0), (6, 12), (38, 0), (101, 127), (100, 127)]


def test_hits_are_found_once_and_a_tail_is_not_another_hit(small_synth: None) -> None:
    drums = beat(3)
    wave = gm_drums.play_song([drums], 7 * RATE)
    levels = band_rms(wave, gm_drums._EDGES)
    hits = match_hits(levels, hear_kit(0))
    for keys in ((35, 36), (38, 40)):
        wanted = [note.start for note in drums.notes if note.pitch in keys]
        found = [hit.step / 100 for hit in hits if hit.key in keys]
        assert found == pytest.approx(wanted, abs=0.021)
    starts = np.array([note.start for note in drums.notes])
    assert all(np.abs(starts - hit.step / 100).min() < 0.021 for hit in hits)
    assert match_hits(np.zeros_like(levels), hear_kit(0)) == []
    written = write_hits(hits, 0)
    by_key: Dict[int, List[pretty_midi.Note]] = {}
    for note in written.notes:
        by_key.setdefault(note.pitch, []).append(note)
    assert all(a.end < b.start for notes in by_key.values() for a, b in zip(notes, notes[1:]))


def test_a_bass_is_followed_in_its_own_octave_through_a_slide() -> None:
    # The fundamental of the first note is weaker than its overtone, as in many recordings.
    seconds = 4.0
    wave = _saw([(0.2, 1.0, 28, 28), (1.2, 2.2, 33, 36), (2.4, 2.8, 40, 40), (2.82, 3.4, 43, 43)], seconds)
    first = slice(round(0.2 * RATE), RATE)
    thin = signal.sosfilt(signal.butter(1, 70, "highpass", fs=RATE, output="sos"), wave)
    wave[first] = thin[first]
    read = read_bass(wave.astype(np.float32))
    assert [phrase.key for phrase in read.phrases][0] == 28 and {40, 43} <= {phrase.key for phrase in read.phrases}
    assert read.pitch[170] == pytest.approx(34.5, abs=0.5) and read.pitch[210] == pytest.approx(36, abs=0.3)
    assert read.level[105:115].max() < 0.05 * read.level.max()
    with pytest.raises(ValueError, match="Nothing sounds"):
        read_bass(np.zeros(RATE, dtype=np.float32))


def test_a_wide_bass_keeps_what_each_side_plays(small_synth: None) -> None:
    left, right = _saw([(0.2, 0.9, 33, 33)], 2.0), _saw([(1.1, 1.8, 40, 40)], 2.0)
    wide, narrow = _stereo(left, right), _stereo(left + right, left + right)
    assert is_wide(wide) and not is_wide(narrow) and not is_wide(_stereo(left, 0 * left))
    assert is_wide(_stereo(left, -left))
    tracks = fit_bass(wide, 38)
    assert [(track.name, {note.pitch for note in track.notes}) for track in tracks] == [
        ("Bass left", {33}),
        ("Bass right", {40}),
    ]
    sides = [[c.value for c in track.control_changes if c.number == 10] for track in tracks]
    assert sides == [[0], [127]]
    assert len(fit_bass(wide, 38, room=1)) == len(fit_bass(narrow, 38)) == 1


@needs_ffmpeg
def test_a_part_gets_louder_by_its_velocity_when_its_volume_is_full(small_synth: None) -> None:
    def level(track: pretty_midi.Instrument) -> float:
        return measure_loudness(gm_drums.play_song([track], 5 * RATE), RATE)

    soft = line("Bass", [(50, 0.1, 2.0), (52, 2.1, 4.5)])
    start = level(soft)
    set_level([soft], start + 6.0, 5 * RATE)
    assert level(soft) == pytest.approx(start + 6.0, abs=0.3)
    assert [c.value for c in soft.control_changes if c.number == 7] == [127] and soft.notes[0].velocity > 100
    hits = beat(2)
    velocities = [note.velocity for note in hits.notes]
    set_level([hits], level(hits) + 12.0, 5 * RATE)
    assert [note.velocity for note in hits.notes] == velocities


def _score(path: Path, *extra: pretty_midi.Instrument) -> mido.MidiFile:
    """Save a performance with a tempo change and a setting that PrettyMIDI would sort wrongly."""
    write_midi(
        song(line("Vocals", melody(8)), line("Bass", [(40, 0.0, 0.5), (43, 2.0, 2.5)], 33), *extra, beat(2)), path
    )
    saved = mido.MidiFile(str(path))
    saved.tracks[0].insert(1, mido.MetaMessage("set_tempo", tempo=400000, time=2000))
    channel = next(m.channel for m in saved.tracks[1] if m.type == "note_on")
    for control, value in ((6, 12), (100, 0), (101, 0)):
        saved.tracks[1].insert(1, mido.Message("control_change", channel=channel, control=control, value=value))
    saved.save(str(path))
    return mido.MidiFile(str(path))


def test_new_tracks_land_on_time_and_change_nothing_else(tmp_path: Path) -> None:
    old = _score(tmp_path / "old.mid")
    new = line("Drum tone 1", [(50, 0.0, 0.1), (51, 1.313, 1.5), (52, 3.777, 3.9)], 80)
    found = replace_tracks(tmp_path / "old.mid", ["Drums"], [beat(1, 25), new], tmp_path / "new.mid")
    assert found == {"replaced": ["Drums"], "added": ["Drum tone 1", "Drums"], "kept": ["", "Vocals", "Bass"]}
    written = mido.MidiFile(str(tmp_path / "new.mid"))
    assert written.type == 1 and written.tracks[:3] == old.tracks[:3]
    channels = [{m.channel for m in track if hasattr(m, "channel")} for track in written.tracks[1:]]
    assert all(len(found) == 1 for found in channels) and len(set.union(*channels)) == 4 and channels[-1] == {9}
    read = pretty_midi.PrettyMIDI(str(tmp_path / "new.mid"))
    tone = next(track for track in read.instruments if track.name == "Drum tone 1")
    assert [note.start for note in tone.notes] == pytest.approx([0.0, 1.313, 3.777], abs=0.001)
    assert next(track for track in read.instruments if track.is_drum).program == 25


def test_a_file_without_room_or_without_the_part_is_left_alone(tmp_path: Path) -> None:
    others = [line(f"Part {i}", melody(4)) for i in range(12)]
    _score(tmp_path / "old.mid", *others)
    new = [line(f"Tone {i}", melody(4)) for i in range(2)]
    with pytest.raises(ValueError, match="no channels left"):
        replace_tracks(tmp_path / "old.mid", ["Drums"], new, tmp_path / "new.mid")
    replace_tracks(tmp_path / "old.mid", ["Drums", "Bass"], new, tmp_path / "new.mid")
    with pytest.raises(ValueError, match="one track for each of these names: Choir"):
        replace_tracks(tmp_path / "old.mid", ["Choir"], new, tmp_path / "other.mid")
    assert not (tmp_path / "other.mid").exists()


def test_the_standard_kit_changes_only_the_kit(tmp_path: Path) -> None:
    write_midi(song(line("Lead", melody(4), 25), beat(1, 25)), tmp_path / "old.mid")
    assert standard_kit(tmp_path / "old.mid", tmp_path / "plain.mid")
    old, new = (pretty_midi.PrettyMIDI(str(tmp_path / f"{name}.mid")) for name in ("old", "plain"))
    assert [track.program for track in new.instruments] == [25, 0] and old.instruments[1].program == 25
    assert [len(track.notes) for track in new.instruments] == [len(track.notes) for track in old.instruments]
    assert not standard_kit(tmp_path / "plain.mid", tmp_path / "again.mid")


@needs_ffmpeg
def test_the_bass_is_judged_on_top_of_the_new_drums(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, small_synth: None
) -> None:
    """Every trial sees the parts that are in the song by then, and a worse one never replaces anything."""
    tune, kick, low = line("Vocals", melody(8)), beat(2, 25), line("Bass", [(36, i, i + 0.8) for i in range(4)], 81)
    flat = line("Bass", [(41, i + 0.2, i + 0.9) for i in range(4)], 81)
    score = tmp_path / "old.mid"
    write_midi(song(tune, line("Bass", [(36, i, i + 0.8) for i in range(4)], 54), beat(2, 0)), score)
    size = 5 * RATE
    stems = {name: gm_drums.play_song([part], size) for name, part in (("drums", kick), ("bass", low))}
    recording = stems["drums"] + stems["bass"] + gm_drums.play_song([tune], size)

    def versions(name: str, *tracks: pretty_midi.Instrument) -> Any:
        return lambda stem, room: iter([(f"{name} {i}", lambda track=track: [track]) for i, track in enumerate(tracks)])

    def play_file(path: Path, names: Any) -> np.ndarray:
        midi = pretty_midi.PrettyMIDI(str(path))
        return gm_drums.play_song([t for t in midi.instruments if names is None or t.name in names], size)

    rests = []
    check = gm_refit.PartCheck

    def watch(stem: np.ndarray, whole: np.ndarray, rest: np.ndarray) -> gm_refit.PartCheck:
        rests.append(rest)
        return check(stem, whole, rest)

    monkeypatch.setattr(gm_refit, "PartCheck", watch)
    monkeypatch.setattr(gm_refit, "_VERSIONS", {"drums": versions("Kit", kick), "bass": versions("Bass", flat, low)})
    owners = {"vocals": ["Vocals"], "bass": ["Bass"], "drums": ["Drums"]}
    found = refit(score, owners, stems, recording, play_file, tmp_path / "new.mid")
    assert found["accepted"], found
    assert found["parts"]["drums"]["selected"] == "Kit 0" and found["parts"]["bass"]["selected"] == "Bass 1"
    assert found["parts"]["bass"]["trials"][0]["reason"] and found["after"]["mix"]["band_error"] < 0.05
    with_drums = stems["drums"] * np.linalg.norm(stems["drums"]) / np.linalg.norm(stems["drums"])
    voice = gm_drums.play_song([tune], size)
    assert np.allclose(rests[1], with_drums + voice, atol=0.01)
    assert "standard_kit" in found
    # Without a better version nothing is written.
    monkeypatch.setattr(gm_refit, "_VERSIONS", {"drums": versions("Kit"), "bass": versions("Bass", flat)})
    found = refit(score, owners, stems, recording, play_file, tmp_path / "none.mid")
    assert not found["accepted"] and "No new part" in found["reason"] and not (tmp_path / "none.mid").exists()


@needs_ffmpeg
def test_a_synth_part_that_is_no_closer_is_left_out(tmp_path: Path) -> None:
    stem = _stereo(_saw([(0.2, 1.8, 36, 36)], 2.0), _saw([(0.2, 1.8, 36, 36)], 2.0))
    heard = {"bass": stem.copy(), "drums": np.zeros_like(stem)}
    found = write_synths({"bass": stem, "drums": 0 * stem}, stem, heard, tmp_path / "synth")
    assert not found["accepted"] and found["parts"]["bass"]["reason"].startswith("No closer")
    assert "drums" not in found["parts"] and not (tmp_path / "synth").exists()


@needs_ffmpeg
def test_a_refused_part_is_heard_again_once_its_neighbours_are_right(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def tone(key: int) -> np.ndarray:
        wave = _saw([(0.2, 1.8, key, key)], 2.0)
        return _stereo(wave, wave)

    stems = {"bass": tone(36), "vocals": tone(60), "drums": tone(45)}
    answers = iter([None, "No closer", None, None, None])
    monkeypatch.setattr("basic_pitch.bank_free.objection", lambda *_: next(answers))
    heard = {part: np.zeros_like(wave) for part, wave in stems.items()}
    found = write_synths(stems, np.sum(list(stems.values()), axis=0), heard, tmp_path / "synth")
    # Drums went first. The bass was refused on top of them, and accepted after the voice.
    assert found["accepted"] and all(item["accepted"] for item in found["parts"].values())
    assert found["after"]["mix"]["band_error"] < 0.15 and next(answers, "used") == "used"
    assert len(list((tmp_path / "synth").glob("*.mid"))) == 3


def test_a_fader_gets_a_new_sound_only_if_nothing_falls_silent(tmp_path: Path) -> None:
    write_midi(song(line("Vocals", melody(4)), line("Bass", melody(4)), beat(1)), tmp_path / GENERAL_MIDI)
    parts = [
        {"key": "effects", "original": ["vocals", "other"]},
        {"key": "rhythm", "original": ["bass", "drums"]},
        {"key": "extra", "original": []},
    ]
    chosen = {"drums": {"selected": "Kit 0"}, "bass": {"selected": "Patch 38"}}
    report: Dict[str, Any] = {
        "general_midi": {"accepted": True, "parts": chosen},
        "tracks": {"vocals": ["Vocals"], "bass": ["Bass"], "drums": ["Drums"]},
        SYNTH: {"accepted": True, "parts": {"vocals": {"accepted": True}, "other": {"accepted": False}}},
    }
    editions = list_editions(tmp_path, report, parts)
    assert {name: dict(edition.tracks) for name, edition in editions.items()} == {
        "tuned": {"rhythm": ["Bass", "Drums"]}
    }
    report[SYNTH]["parts"]["other"]["accepted"] = True
    assert list_editions(tmp_path, report, parts)["synth"].tracks == {"effects": ["vocals", "other"]}
    assert [item["file"] for item in list_auditions(report, "new")] == ["new/general-midi.mp3", "new/synth.mp3"]
    assert "player" in list_auditions(report, "new")[1]["note"]
    chosen["bass"]["selected"] = ""
    del report[SYNTH]
    assert list_editions(tmp_path, report, parts) == {}


def _recorded(seconds: float) -> Dict[str, np.ndarray]:
    """Make stems that no stock sound matches: a deep falling kick with soft noise hits, and a sliding bass."""
    time = np.arange(round(0.4 * RATE)) / RATE
    kick = 0.5 * np.exp(-time / 0.12) * np.sin(2 * np.pi * np.cumsum(48 + 50 * np.exp(-time / 0.03)) / RATE)
    bright = signal.butter(4, 6000, "highpass", fs=RATE, output="sos")
    noise = signal.sosfilt(bright, np.random.default_rng(1).normal(0, 0.12, len(time)))
    hat = noise * np.exp(-time / 0.02)
    kick = kick * np.minimum(1, time / 0.005) + 0.7 * noise * np.exp(-time / 0.004)
    drums = np.zeros(round(seconds * RATE))
    for step in range(round(seconds * 4) - 4):
        at = round((0.1 + 0.25 * step) * RATE)
        drums[at : at + len(time)] += hat if step % 2 else kick
    bass = _saw([(0.1 + i, 0.9 + i, 33 + i % 3, 33 + i % 3 + i % 2) for i in range(int(seconds) - 1)], seconds)
    return {"drums": _stereo(drums, drums), "bass": _stereo(bass, bass)}


@needs_ffmpeg
@needs_synth
def test_one_command_writes_both_answers_and_keeps_the_rest(tmp_path: Path) -> None:
    seconds = 9.0
    drums = pretty_midi.Instrument(0, is_drum=True, name="Drums")
    for step in range(round(seconds * 4) - 4):
        start = 0.1 + 0.25 * step + 0.012 * (step % 3 - 1)  # As far off as a transcription can be.
        drums.notes.append(pretty_midi.Note(100, 42 if step % 2 else 36, start, start + 0.1))
    bass = line("Bass", [(33 + i % 3, 0.1 + i, 0.9 + i) for i in range(int(seconds) - 1)], 33)
    (tmp_path / "saved").mkdir()
    score = tmp_path / "saved" / "performance.mid"
    write_midi(song(line("Vocals", melody(12)), bass, drums), score)
    stems = _recorded(seconds)
    voice = play_saved(score, ["Vocals"])[: len(stems["drums"])]
    stems["vocals"] = np.pad(voice, ((0, len(stems["drums"]) - len(voice)), (0, 0)))
    (tmp_path / "stems").mkdir()
    for name, wave in stems.items():
        sf.write(str(tmp_path / "stems" / f"{name}.wav"), wave, RATE, subtype="FLOAT")
    sf.write(str(tmp_path / "song.wav"), np.sum(list(stems.values()), axis=0), RATE, subtype="FLOAT")
    out = tmp_path / "out"
    report = rebuild_saved(tmp_path / "saved", tmp_path / "stems", tmp_path / "song.wav", out, mixer=True)
    assert json.loads((out / "report.json").read_text()) == report
    found = report["general_midi"]
    assert found["accepted"] and found["parts"]["drums"]["selected"], found
    assert found["after"]["mix"]["band_error"] < found["before"]["mix"]["band_error"] - 0.05
    old, new = mido.MidiFile(str(score)), mido.MidiFile(str(out / GENERAL_MIDI))
    assert new.tracks[:2] == old.tracks[:2] and not any(m.type == "text" for track in new.tracks for m in track)
    # The voice is the sound of the saved file, so no synth can come closer to it.
    synth = report[SYNTH]
    assert synth["accepted"] and {part for part, item in synth["parts"].items() if item["accepted"]} == {
        "drums",
        "bass",
    }
    assert all(item["after"]["stem"]["band_error"] < 0.15 for item in synth["parts"].values() if item["accepted"])
    assert sorted(path.name for path in (out / SYNTH).iterdir()) == [
        "bass.mid",
        "drums.mid",
        "how to play.txt",
        "synth_player.py",
    ]
    page = json.loads((out / "mixer" / "mixer.json").read_text())
    sources = {row["key"]: list(row["sources"]) for row in page["rows"]}
    assert {"tuned", "synth"} <= set(sources["drums"]) and sources["vocals"] == ["original", "midi"]
    assert {"tuned", "synth"} <= {mix["key"] for mix in page["presets"]}
    assert sorted(path.name for path in tmp_path.iterdir()) == ["out", "saved", "song.wav", "stems"]
    with pytest.raises(FileExistsError):
        rebuild_saved(tmp_path / "saved", tmp_path / "stems", tmp_path / "song.wav", out)
