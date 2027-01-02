"""A saved performance says which stem each track came from, in one way or another. All sounds are synthetic."""

import json
from pathlib import Path
import shutil
from typing import Any, Dict, List, Mapping, Sequence
from zipfile import ZipFile

import mido
import numpy as np
import pretty_midi
import pytest
import soundfile as sf

from basic_pitch import performance_mixer, saved_mixer
from basic_pitch.performance_file import write_midi
from basic_pitch.performance_mixer import RATE
from basic_pitch.saved_mixer import build_saved_mixer, file_edition, find_references, open_package, read_plan
from basic_pitch.soundfont import Preset, Zone, place_layers, write_soundfont
from performance_synth import beat, fit, line, melody, play, song

SECONDS = 6.0
STEMS = ("vocals", "guitar", "other", "bass", "drums")
needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="Needs FFmpeg")
needs_synth = pytest.mark.skipif(not shutil.which("fluidsynth"), reason="Needs FluidSynth")


def _performance() -> pretty_midi.PrettyMIDI:
    """Split the vocal stem and the guitar stem, as the arranger does."""
    return song(
        line("Vocals", melody(8), 53),
        line("Gliding lead", [(76, 1.0, 1.9), (79, 3.0, 3.9)], 81),
        line("Guitar", [(52, 0.5 * i, 0.5 * i + 0.3) for i in range(1, 10)], 25),
        line("Plucked echoes", [(64, 0.25 + i, 0.5 + i) for i in range(5)], 24),
        line("Bass", [(40, 0.2 + i, 0.9 + i) for i in range(5)], 33),
        beat(2),
    )


def _stems(names: Sequence[str] = STEMS) -> Dict[str, np.ndarray]:
    return {name: np.full(6 * 22050, 0.1, dtype=np.float32) for name in names}


def _save(folder: Path, midi: pretty_midi.PrettyMIDI, parts: Mapping[str, str]) -> Path:
    """Write a package without any record of its stems, as older versions did."""
    (folder / "parts").mkdir(parents=True)
    write_midi(midi, folder / "performance.mid")
    for track in midi.instruments:
        if track.name in parts:
            write_midi(song(track), folder / "parts" / f"{parts[track.name]}.mid")
    return folder


def _review(role: str) -> str:
    """Say whether the vocal stem is sung, and nothing about its tracks."""
    return json.dumps({"evaluation": {"stems": {"vocals": {"role": role, "tracks": []}}}})


def _owners(package: Path, stems: Sequence[str] = STEMS) -> Dict[str, List[str]]:
    midi = pretty_midi.PrettyMIDI(str(package / "performance.mid"))
    return {item.stem: sorted(item.after) for item in find_references(package, midi, _stems(stems), 22050)}


def test_part_files_say_which_stem_a_split_part_left(tmp_path: Path) -> None:
    parts = {"Vocals": "vocals", "Gliding lead": "lead", "Plucked echoes": "guitar", "Guitar": "guitar"}
    package = _save(tmp_path, _performance(), {**parts, "Bass": "bass", "Drums": "drums"})
    assert _owners(package) == {
        "vocals": ["Gliding lead", "Vocals"],
        "guitar": ["Guitar", "Plucked echoes"],
        "other": [],
        "bass": ["Bass"],
        "drums": ["Drums"],
    }
    # Four stems keep the guitars with the other instruments.
    assert _owners(package, ("vocals", "other", "bass", "drums"))["other"] == ["Guitar", "Plucked echoes"]


def test_what_a_package_says_comes_before_its_file_names(tmp_path: Path) -> None:
    package = _save(tmp_path, _performance(), {"Gliding lead": "lead", "Plucked echoes": "guitar"})
    review = {"evaluation": {"stems": {"other": {"tracks": ["Gliding lead", "Plucked echoes"]}}}}
    (package / "review.json").write_text(json.dumps(review))
    assert _owners(package)["other"] == ["Gliding lead", "Plucked echoes"]
    (package / "mixer").mkdir()
    balance = {"parts": {"bass": {"midi": {"tracks": ["Plucked echoes"]}}, "drums": {"original": {"tracks": []}}}}
    (package / "mixer" / "balance.json").write_text(json.dumps(balance))
    owners = _owners(package)
    assert owners["other"] == ["Gliding lead"] and owners["bass"] == ["Bass", "Plucked echoes"]


def test_a_midi_file_alone_uses_the_names_of_split_parts(tmp_path: Path) -> None:
    owners = _owners(_save(tmp_path / "a", _performance(), {}))
    assert owners["vocals"] == ["Gliding lead", "Vocals"] and owners["guitar"] == ["Guitar", "Plucked echoes"]
    strange = song(line("Vocals", melody(8)), line("Theremin", melody(8)), line("Kazoo", melody(8)))
    with pytest.raises(ValueError, match="Theremin, Kazoo"):
        _owners(_save(tmp_path / "b", strange, {}))


def test_an_archive_gives_only_the_files_that_are_needed(tmp_path: Path) -> None:
    package = _save(tmp_path / "package", _performance(), {"Gliding lead": "lead"})
    with ZipFile(tmp_path / "song.zip", "w") as archive:
        archive.write(package / "performance.mid", "performance.mid")
        archive.write(package / "parts" / "lead.mid", "parts/lead.mid")
        for name in ("../escape.mid", "parts/../../escape.mid", "/escape.mid", "index.html", "parts/LEAD 2.mid"):
            archive.writestr(name, b"no")
    (tmp_path / "out").mkdir()
    folder = open_package(tmp_path / "song.zip", tmp_path / "out")
    assert sorted(str(p.relative_to(folder)) for p in folder.rglob("*.*")) == ["parts/lead.mid", "performance.mid"]
    assert not list(tmp_path.glob("escape*"))
    with ZipFile(tmp_path / "other.zip", "w") as archive:
        archive.write(package / "performance.mid", "nested/performance.mid")
    with pytest.raises(ValueError, match="top level"):
        open_package(tmp_path / "other.zip", tmp_path / "out")


def test_a_saved_file_plays_without_a_change(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Ticks, channels, controllers and tempo changes must all survive, whichever tracks play."""
    score = tmp_path / "score.mid"
    write_midi(_performance(), score)
    wanted = mido.MidiFile(str(score))
    wanted.tracks[0].insert(1, mido.MetaMessage("set_tempo", tempo=480000, time=1000))
    channel = wanted.tracks[1][-2].channel
    wanted.tracks[1].insert(3, mido.Message("control_change", channel=channel, control=7, value=61))
    wanted.save(str(score))
    heard: List[mido.MidiFile] = []

    def listen(part: Path, output: Path, *_: Any) -> None:
        heard.append(mido.MidiFile(str(part)))
        sf.write(str(output), np.zeros((100, 2)), RATE)

    monkeypatch.setattr(saved_mixer, "play_file", listen)
    monkeypatch.setattr(saved_mixer, "check_renderer", lambda mp3: Path("gm.sf2"))
    tracks = {"vocals": ["Vocals", "Gliding lead"], "band": ["Guitar", "Plucked echoes", "Bass", "Drums"]}
    edition = file_edition(score, tracks, {})
    assert edition.play(["Gliding lead", "Drums"]).shape == (100, 2)
    assert heard[0].ticks_per_beat == wanted.ticks_per_beat
    kept = [track for track in wanted.tracks if track.name in ("Gliding lead", "Drums")]
    assert [list(track) for track in heard[0].tracks] == [list(wanted.tracks[0]), *map(list, kept)]
    with pytest.raises(ValueError, match="No part holds these tracks: Gliding lead"):
        file_edition(score, {**tracks, "vocals": ["Vocals"]}, {})


def test_a_bend_range_set_in_one_tick_survives_an_edit(tmp_path: Path) -> None:
    """PrettyMIDI would sort these messages by number, and a synth would then keep two semitones."""
    score = tmp_path / "score.mid"
    write_midi(song(line("Lead", melody(4), 81)), score)
    file = mido.MidiFile(str(score))
    channel = next(message.channel for message in file.tracks[1] if message.type == "note_on")
    for control, value in ((6, 12), (100, 0), (101, 0)):
        file.tracks[1].insert(1, mido.Message("control_change", channel=channel, control=control, value=value))
    file.save(str(score))
    midi = saved_mixer._read_score(score)
    assert write_midi(midi, tmp_path / "again.mid")["tracks"][0]["bend_range"] == 12


def _fake_synth(monkeypatch: pytest.MonkeyPatch) -> None:
    def play_file(part: Path, output: Path, rate: int, fonts: Sequence[Path]) -> None:
        midi = pretty_midi.PrettyMIDI(str(part))
        wave = play(midi, midi.instruments, rate)
        sf.write(str(output), np.stack([wave, wave], axis=1), rate, subtype="FLOAT")

    monkeypatch.setattr(saved_mixer, "play_file", play_file)
    monkeypatch.setattr(saved_mixer, "check_renderer", lambda mp3: Path("gm.sf2"))
    monkeypatch.setattr(performance_mixer, "play_tracks", play)


def _write_stems(folder: Path, midi: pretty_midi.PrettyMIDI, owners: Mapping[str, Sequence[str]]) -> Path:
    folder.mkdir()
    for stem, names in owners.items():
        wave = fit(play(midi, [track for track in midi.instruments if track.name in names], RATE), SECONDS, RATE)
        sf.write(str(folder / f"{stem}.wav"), np.stack([wave, wave], axis=1), RATE, subtype="FLOAT")
    return folder


OWNERS = {
    "vocals": ("Vocals", "Gliding lead"),
    "guitar": ("Guitar", "Plucked echoes"),
    "bass": ("Bass",),
    "drums": ("Drums",),
}


@needs_ffmpeg
def test_an_old_package_gets_a_mixer_that_doubles_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_synth(monkeypatch)
    midi = _performance()
    names = {"Vocals": "vocals", "Gliding lead": "lead", "Plucked echoes": "guitar"}
    package = _save(tmp_path / "source_basic_pitch", midi, names)
    (package / "review.json").write_text(_review("melody"))
    stems = _write_stems(tmp_path / "stems", midi, OWNERS)
    page = build_saved_mixer(package, stems, tmp_path / "mixer")
    assert page["title"] == "source" and (tmp_path / "mixer" / "index.html").is_file()
    balance = json.loads((tmp_path / "mixer" / "balance.json").read_text())
    assert {part: tuple(item["midi"]["tracks"]) for part, item in balance["parts"].items()} == OWNERS
    assert balance["band_tracks"] == ["Guitar", "Plucked echoes", "Drums", "Bass"]
    guitar = next(row for row in page["rows"] if row["key"] == "guitar")
    assert list(guitar["sources"]) == ["original", "midi", "rock"]
    assert balance["parts"]["guitar"]["rock"]["tracks"].count("Plucked echoes") == 1
    assert sorted(path.name for path in tmp_path.iterdir()) == ["mixer", "source_basic_pitch", "stems"]
    with pytest.raises(FileExistsError):
        build_saved_mixer(package, stems, tmp_path / "mixer")


@needs_ffmpeg
def test_a_plan_groups_parts_and_adds_saved_sounds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_synth(monkeypatch)
    midi = _performance()
    package = _save(tmp_path / "package", midi, {})
    (package / "review.json").write_text(_review("backing"))
    stems = _write_stems(tmp_path / "stems", midi, OWNERS)
    write_midi(song(line("Siren", [(70, 1.0, 4.0)], 81)), tmp_path / "siren.mid")
    plan: Dict[str, Any] = {
        "title": "Two faders",
        "note": "The effects fader holds the voice and the guitar.",
        "parts": [
            {"key": "effects", "label": "Effects", "original": ["vocals", "guitar"], "sampled": ["Siren"]},
            {"key": "rhythm", "label": "Rhythm", "original": ["bass", "drums"], "midi": ["Bass", "Drums"]},
        ],
        "editions": {"sampled": {"midi": "siren.mid", "label": "Siren", "like": "original"}},
        "mixes": [{"key": "siren", "name": "Siren + MIDI rhythm", "base": "midi", "swap": {"effects": "sampled"}}],
    }
    plan["parts"][0]["midi"] = ["Vocals", "Gliding lead", "Guitar", "Plucked echoes"]
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    page = build_saved_mixer(package, stems, tmp_path / "mixer", read_plan(path))
    assert page["title"] == "Two faders" and page["note"].startswith("The effects fader")
    assert [(row["label"], list(row["sources"])) for row in page["rows"]] == [
        ("Effects", ["original", "midi", "sampled"]),
        ("Rhythm", ["original", "midi"]),
    ]
    assert page["presets"][0]["parts"] == {"effects": "sampled", "rhythm": "midi"}
    plan["parts"][1]["midi"] = ["Bass"]
    path.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="No part holds these tracks: Drums"):
        build_saved_mixer(package, stems, tmp_path / "lost", read_plan(path))
    assert not (tmp_path / "lost").exists()
    plan["mixes"][0]["swap"] = {"choir": "midi"}
    path.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="does not have"):
        read_plan(path)


def test_every_layer_of_a_key_keeps_a_trigger_of_its_own() -> None:
    for count in (1, 3, 127, 128, 221, 409):
        layers = place_layers({49: count, 38: 200, 36: 3})
        triggers = [(key, velocity) for key, (a, b) in layers[49] for velocity in range(a, b + 1)]
        assert len(layers[49]) == count and all(a <= b for _, (a, b) in layers[49])
        assert len(set(triggers)) == len(triggers) and {velocity for _, velocity in triggers} == set(range(1, 128))
        used = [{key for key, _ in found} for found in layers.values()]
        assert sum(map(len, used)) == len(set.union(*used)) and layers[49][0][0] == 49
        assert (len({key for key, _ in layers[49]}) == 1) == (count <= 127)
    # A loud layer never plays below a soft one on the same key.
    assert [velocities for _, velocities in place_layers({49: 3})[49]] == [(1, 42), (43, 84), (85, 127)]
    full = {key: 127 for key in range(126)}
    assert len({key for key, _ in place_layers({**full, 126: 200})[126]}) == 2
    with pytest.raises(ValueError, match="keys that are free"):
        place_layers({**full, 126: 200, 127: 200})


@needs_synth
def test_layers_on_spare_keys_sound_at_their_recorded_pitch(tmp_path: Path) -> None:
    from basic_pitch.performance_render import play_tracks

    count, rate = 200, 32000
    layers = place_layers({49: count})[49]
    time = np.arange(3200) / rate
    tones = [0.4 * np.sin(2 * np.pi * (400 + 10 * i) * time) for i in range(count)]
    zones = [Zone(tone, rate, key, (key, key), velocities) for tone, (key, velocities) in zip(tones, layers)]
    write_soundfont(tmp_path / "hits.sf2", "Hits", [Preset("Hits", 128, 0, zones)])
    part = pretty_midi.Instrument(0, is_drum=True, name="Drums")
    chosen = (0, 1, 99, 198, 199)
    for i, layer in enumerate(chosen):
        key, (_, velocity) = layers[layer]
        part.notes.append(pretty_midi.Note(velocity, key, 0.5 * i + 0.1, 0.5 * i + 0.3))
    wave = play_tracks(song(part), [part], rate, [tmp_path / "hits.sf2"])
    for i, layer in enumerate(chosen):
        clip = wave[round((0.5 * i + 0.11) * rate) :][:2400]
        found = np.argmax(np.abs(np.fft.rfft(clip * np.hanning(len(clip)), 32000)))
        assert found == pytest.approx(400 + 10 * layer, abs=4)
