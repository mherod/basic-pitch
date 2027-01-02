"""Exercise the CLI and Python snapshot using real MIDI files and stubbed audio tools."""

from copy import copy
import csv
import json
from pathlib import Path
import shutil
from typing import Any, Dict, List, Tuple
from unittest.mock import Mock
from zipfile import ZipFile

import numpy as np
import pretty_midi
import pytest
import soundfile as sf

from basic_pitch import performance_evaluation as ev
from basic_pitch.inference import Model
from basic_pitch.performance_package import _publish, check_destinations, save_package
from basic_pitch.performance_render import render_performance
from basic_pitch.performance_stems import StemEvidence, StemReference
from basic_pitch.predict import main
from basic_pitch.stems import StemTranscriptionResult, merge_stem_instruments, predict_multitrack, riff_report
from performance_synth import beat, line, melody, play, song


def _part(name: str, key: int) -> pretty_midi.Instrument:
    part = pretty_midi.Instrument(0, is_drum=name == "Drums", name=name)
    part.notes.append(pretty_midi.Note(91, key, 0.1, 0.5))
    return part


@pytest.fixture
def pipeline(monkeypatch: pytest.MonkeyPatch) -> Mock:
    tools = Mock()
    tools.separate.return_value = ({name: np.zeros(22050) for name in ("bass", "vocals", "drums")}, 22050)
    raw = pretty_midi.PrettyMIDI()
    raw.instruments.append(_part("Raw", 55))
    tools.infer.return_value = ({}, raw, [(0.1, 0.5, 55, 0.5, None)])
    tools.arrange.return_value = {"bass": _part("Bass", 40), "drums": _part("Drums", 36), "vocals": _part("Vocals", 64)}
    tools.arrange.return_value["bass"].pitch_bends.append(pretty_midi.PitchBend(505, 0.13))
    monkeypatch.setattr("basic_pitch.stems.separate_stems", tools.separate)
    monkeypatch.setattr("basic_pitch.stems.predict_from_audio", tools.infer)
    monkeypatch.setattr("basic_pitch.stems.transcribe_drums_audio", Mock(return_value=_part("Drums", 38)))
    monkeypatch.setattr("basic_pitch.performance.arrange", tools.arrange)
    return tools


def test_first_pass_is_an_independent_snapshot(pipeline: Mock) -> None:
    def edit_snapshot(midi: pretty_midi.PrettyMIDI) -> None:
        assert midi.resolution == 960
        assert sorted(part.notes[0].pitch for part in midi.instruments) == [36, 40, 55]
        for part in midi.instruments:
            part.notes.clear()

    snapshot = Mock(side_effect=edit_snapshot)
    _, final = predict_multitrack(
        "example.wav",
        model_or_model_path=Mock(spec=Model),
        performance=True,
        midi_tempo=120,
        auto_tune_strength=0,
        on_first_pass=snapshot,
    )
    snapshot.assert_called_once()
    pipeline.arrange.assert_called_once()
    assert sorted(part.notes[0].pitch for part in final.instruments) == [36, 40, 64]


def test_package_from_one_separation(tmp_path: Path, pipeline: Mock, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "Singer's session.mp3"
    source.write_bytes(b"local recording")
    target = tmp_path / "Singer's session_basic_pitch"
    args = [
        "basic-pitch",
        "--performance-package",
        "--midi-tempo",
        "120",
        "--tune-strength",
        "0",
        str(tmp_path),
        str(source),
    ]
    monkeypatch.setattr("sys.argv", args)
    monkeypatch.setattr("basic_pitch.predict.Model", Mock(return_value=Mock(spec=Model)))
    monkeypatch.setattr("basic_pitch.performance_render.check_renderer", Mock())
    pipeline.render.side_effect = lambda versions, rate: [mp3.write_bytes(b"render") for _, _, mp3 in versions]
    pipeline.compare.side_effect = lambda before, after, out, starts, duration: out.write_bytes(b"pairs")
    pipeline.evaluate.return_value = {
        "before": {"timing": 0.3},
        "after": {"timing": 0.7},
        "issues": [{"start": 0.0, "duration": 0.5, "part": "Full mix", "reason": "Check the attacks"}],
    }
    monkeypatch.setattr("basic_pitch.performance_package.evaluate_audio", pipeline.evaluate)
    monkeypatch.setattr("basic_pitch.performance_package.render_performances", pipeline.render)
    monkeypatch.setattr("basic_pitch.performance_package.render_comparison", pipeline.compare)
    main()
    pipeline.separate.assert_called_once()
    assert pipeline.separate.call_args.kwargs["demucs_model_name"] == "htdemucs_6s"
    assert pipeline.infer.call_count == 2  # Once per pitched stem.
    pipeline.render.assert_called_once()  # Both versions together, so they share a gain.
    assert [mp3.name for _, _, mp3 in pipeline.render.call_args.args[0]] == ["before.mp3", "performance.mp3"]
    pipeline.evaluate.assert_called_once()
    ref, first, final = pipeline.evaluate.call_args.args
    assert (ref, first.name, final.name) == (source, "before.mp3", "performance.mp3")
    pipeline.compare.assert_called_once()
    report = json.loads((target / "review.json").read_text())
    assert report["evaluation"] == pipeline.evaluate.return_value
    assert report["corrections"] == {"enabled": True, "attempts": []}
    assert report["choices"] == {} and not (target / "sounds").exists()  # Silent stems decide nothing.
    assert 'src="source.mp3"' in (target / "index.html").read_text()
    assert report["notes"] == 3 and report["bpm"] == 120
    assert report["tracks"]["Vocals"]["changed"] and not report["tracks"]["Bass"]["changed"]
    assert (target / "source.mp3").read_bytes() == source.read_bytes()
    assert not (tmp_path / "Singer's session_basic_pitch.mid").exists()
    with (target / "performance.csv").open() as file:
        assert len(list(csv.reader(file))) == 4
    before, after = [pretty_midi.PrettyMIDI(str(target / file)) for file in ("before.mid", "performance.mid")]
    for midi in (before, after):
        bass = next(part for part in midi.instruments if part.name == "Bass")
        assert bass.notes[0].pitch == 40 and bass.pitch_bends[0].pitch == 505
        assert next(part for part in midi.instruments if part.is_drum).notes[0].pitch == 36
    for part in after.instruments:
        solo = pretty_midi.PrettyMIDI(str(target / "parts" / f"{part.name.lower()}.mid"))
        assert solo.resolution == after.resolution == 960
        assert solo.instruments[0].notes[0].pitch == part.notes[0].pitch
    with ZipFile(target / "package.zip") as archive:
        assert "source.mp3" not in archive.namelist()
        assert b"source.mp3" not in archive.read("index.html")
        assert b"Check the attacks" in archive.read("index.html")
        for name in (
            "performance.mid",
            "performance.mp3",
            "parts/bass.mid",
            "comparison.mp3",
            "riffs.json",
            "review.json",
        ):
            assert archive.read(name) == (target / name).read_bytes()

    # A failed refresh must leave the existing package available for playback.
    args.insert(1, "--overwrite")
    pipeline.compare.side_effect = RuntimeError("preview failed")
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2 and pipeline.compare.call_count == 2
    assert (target / "comparison.mp3").read_bytes() == b"pairs"
    assert not list(tmp_path.glob(".basic-pitch-*"))


def test_repeated_keys_match_in_the_score_and_review(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "keys.mp3"
    source.write_bytes(b"local recording")
    part = line("Piano", [(60, 0.5, 1.2), (60, 1.0, 1.3), (60, 1.0, 1.6)], 0)
    score = song(part)
    parts = {"piano": StemTranscriptionResult("piano", part, [])}
    tools = "basic_pitch.performance_package."
    render = Mock(side_effect=lambda versions, rate: [mp3.write_bytes(b"render") for _, _, mp3 in versions])
    monkeypatch.setattr(tools + "render_performances", render)
    monkeypatch.setattr(tools + "render_comparison", lambda a, b, out, *cues: out.write_bytes(b"pairs"))
    monkeypatch.setattr(tools + "evaluate_audio", lambda *args: {"before": {}, "after": {}, "issues": []})
    save_package(source, tmp_path, score, score, parts, riff_report(parts, score), 44100, False, False)
    folder = tmp_path / "keys_basic_pitch"
    with (folder / "performance.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == json.loads((folder / "review.json").read_text())["notes"] == 2
    assert [float(row["end_time_s"]) for row in rows] == [1.0, 1.6]
    for filename in ("before.mid", "performance.mid", "parts/piano.mid"):
        (saved,) = pretty_midi.PrettyMIDI(str(folder / filename)).instruments
        assert [note.end for note in saved.notes] == pytest.approx([1.0, 1.6], abs=0.002)
    for version, _, _ in render.call_args.args[0]:
        assert [note.end for note in version.instruments[0].notes] == [1.0, 1.6]
    assert [note.end for note in part.notes] == [1.2, 1.3, 1.6]


def _verse(delay: float = 0.0) -> pretty_midi.Instrument:
    """Sing one phrase three times, so the riff report has a repeat to locate."""
    part = pretty_midi.Instrument(53, name="Vocals")
    for i, key in enumerate((60, 64, 67, 62, 65, 69, 64, 67) * 3):
        part.notes.append(pretty_midi.Note(90, key, 0.5 * i + delay, 0.5 * i + delay + 0.3))
    return part


@pytest.mark.parametrize(
    "flags, accepted, allow_pitch",
    [([], True, True), (["--tune-strength", "0"], True, False), ([], False, True), (["--no-corrections"], None, None)],
)
def test_every_export_follows_the_kept_corrections(
    tmp_path: Path, pipeline: Mock, monkeypatch: pytest.MonkeyPatch, flags: List[str], accepted: Any, allow_pitch: Any
) -> None:
    late, fixed = _verse(0.06), _verse()
    attempt = dict(part="Vocals", kind="timing", start=0.0, duration=12.0, amount=-60, accepted=accepted, reason="Test")
    first = pretty_midi.PrettyMIDI()
    first.instruments.append(_verse())
    pipeline.infer.return_value = ({}, first, [])
    pipeline.arrange.return_value["vocals"] = late
    pipeline.separate.return_value[0]["vocals"] = np.full(22050, 0.1)
    silent = ev._features(np.zeros(13 * ev._RATE))
    evidence = {"vocals": StemEvidence(silent, silent, silent, ("Vocals",))}

    def render(versions: Any, rate: int) -> None:
        for _, _, mp3 in versions:
            mp3.write_bytes(b"arranged")

    def evaluate(source: Path, before: Path, after: Path) -> Dict[str, Any]:
        timing = 0.9 if after.read_bytes() == b"corrected" else 0.3
        return {"before": {"timing": 0.9}, "after": {"timing": timing}, "issues": []}

    def correct(
        source: Path, before: Any, after: Any, found: Any, stage: Path, rate: int, wav: bool, **options: Any
    ) -> Tuple[pretty_midi.PrettyMIDI, List[Dict[str, Any]]]:
        assert found is evidence and options == {"allow_pitch": allow_pitch, "takes": []}
        if not accepted:
            return after, [attempt]
        (stage / "performance.mp3").write_bytes(b"corrected")
        final = copy(after)
        final.instruments = [fixed if part is late else part for part in after.instruments]
        return final, [attempt]

    tools = "basic_pitch.performance_package."
    stem = dict(role="melody", status="compared", tracks=["Vocals"], notes=[], leakage_seconds=0.0, issues=[])
    stem.update(before={}, after={}, auditions={})
    parts, corrections = Mock(return_value=({"vocals": stem}, evidence)), Mock(side_effect=correct)
    monkeypatch.setattr(tools + "render_performances", render)
    monkeypatch.setattr(tools + "render_comparison", lambda a, b, out, *cues: out.write_bytes(b"pairs"))
    monkeypatch.setattr(tools + "evaluate_audio", evaluate)
    monkeypatch.setattr(tools + "compare_stems", parts)
    monkeypatch.setattr(tools + "correct_performance", corrections)
    monkeypatch.setattr(tools + "MixCheck", Mock())
    monkeypatch.setattr(tools + "encode_audition", lambda wave, rate, level, out: out.write_bytes(b"stem"))
    monkeypatch.setattr(tools + "save_mixer", Mock(return_value={"presets": []}))
    monkeypatch.setattr(tools + "try_edits", lambda midi, references, check, style: (midi, references, []))
    monkeypatch.setattr("basic_pitch.performance_render.check_renderer", Mock())
    monkeypatch.setattr("basic_pitch.predict.Model", Mock(return_value=Mock(spec=Model)))
    monkeypatch.setattr("basic_pitch.stems.librosa.load", Mock(return_value=(np.zeros(22050), 22050)))
    monkeypatch.setattr("basic_pitch.stems.estimate_tonality", Mock(return_value=None))
    source = tmp_path / "song.mp3"
    source.write_bytes(b"local recording")
    command = ["basic-pitch", "--performance-package", "--no-sound-matching", "--midi-tempo", "120", *flags]
    monkeypatch.setattr("sys.argv", [*command, str(tmp_path), str(source)])
    main()

    enabled = accepted is not None
    played = fixed if accepted else late
    starts = [note.start for note in played.notes]
    target = tmp_path / "song_basic_pitch"
    assert corrections.call_count == enabled
    assert parts.call_count == (2 if accepted else 1)
    (reference,), _, final, _ = parts.call_args.args
    assert next(p for p in final.instruments if p.name == "Vocals") is played
    assert (reference.stem, reference.before, reference.after) == ("vocals", ("Vocals",), ("Vocals",))
    report = json.loads((target / "review.json").read_text())
    assert report["corrections"] == {"enabled": enabled, "attempts": [attempt] if enabled else []}
    assert report["evaluation"]["after"]["timing"] == (0.9 if accepted else 0.3)
    # The first pass was on time, so only the uncorrected arrangement differs from it.
    assert report["tracks"]["Vocals"]["changed"] == (not accepted)
    for name in ("performance.mid", "parts/vocals.mid"):
        midi = pretty_midi.PrettyMIDI(str(target / name))
        vocals = next(part for part in midi.instruments if part.name == "Vocals")
        assert [note.start for note in vocals.notes] == pytest.approx(starts, abs=0.001)
    assert pretty_midi.PrettyMIDI(str(target / "parts" / "bass.mid")).instruments[0].notes[0].pitch == 40
    with (target / "performance.csv").open() as file:
        rows = [row for row in csv.reader(file) if row[2].isdigit() and int(row[2]) >= 60]
    assert [float(row[0]) for row in rows] == pytest.approx(starts, abs=0.001)
    riffs = json.loads((target / "riffs.json").read_text())["riffs"]
    assert riffs and all(min(abs(start - s) for s in starts) < 0.001 for riff in riffs for start in riff["starts"])
    assert all(riff["stem"] == "vocals" and len(riff["takes"]) == len(riff["starts"]) for riff in riffs)
    assert (target / "stems" / "vocals-source.mp3").read_bytes() == b"stem"
    with ZipFile(target / "package.zip") as archive:
        assert archive.read("performance.mp3") == (b"corrected" if accepted else b"arranged")
        assert "stems/vocals-source.mp3" not in archive.namelist()


@pytest.mark.skipif(not shutil.which("fluidsynth") or not shutil.which("ffmpeg"), reason="Needs the GM renderer")
@pytest.mark.parametrize("delay, key, allow_pitch, kept", [(0.07, 69, True, 1), (0, 70, True, 1), (0, 70, False, 0)])
def test_real_renders_correct_a_known_error(
    tmp_path: Path, delay: float, key: int, allow_pitch: bool, kept: int
) -> None:
    def song(late: float, pitch: int) -> Dict[str, StemTranscriptionResult]:
        vocals = pretty_midi.Instrument(53, name="Vocals")
        for at in (0.2, 0.85, 1.31, 2.02, 2.64):
            vocals.notes.append(pretty_midi.Note(100, pitch, at + late, at + late + 0.22))
        parts = {"vocals": vocals, "bass": _part("Bass", 40)}
        return {name: StemTranscriptionResult(name, part, []) for name, part in parts.items()}

    original, wrong = song(0, 69), song(delay, key)
    before, after = [merge_stem_instruments(list(parts.values()), 120, resolution=960) for parts in (original, wrong)]
    solo = pretty_midi.PrettyMIDI(resolution=960)
    solo.instruments.append(original["vocals"].instrument)
    render_performance(before, 22050, mp3=tmp_path / "song.mp3")
    render_performance(solo, 22050, wav=tmp_path / "vocals.wav")
    stem, rate = sf.read(str(tmp_path / "vocals.wav"), dtype="float32")
    save_package(
        tmp_path / "song.mp3",
        tmp_path,
        before,
        after,
        wrong,
        riff_report(wrong, after),
        22050,
        True,
        False,
        references=[StemReference("vocals", stem.mean(axis=1), rate, ("Vocals",), ("Vocals",))],
        allow_pitch=allow_pitch,
        match_sounds=False,
    )
    target = tmp_path / "song_basic_pitch"
    review = json.loads((target / "review.json").read_text())
    assert sum(attempt["accepted"] for attempt in review["corrections"]["attempts"]) == kept, review["corrections"]
    expected = original if kept else wrong
    for name in ("performance.mid", "parts/vocals.mid"):
        vocals = pretty_midi.PrettyMIDI(str(target / name)).instruments[0]
        assert [note.pitch for note in vocals.notes] == [note.pitch for note in expected["vocals"].instrument.notes]
        assert vocals.notes[0].start == pytest.approx(0.2, abs=0.011)
    # Correcting the only difference makes both exported renders identical, including the measurements.
    same = (target / "performance.mp3").read_bytes() == (target / "before.mp3").read_bytes()
    measured = review["evaluation"]["stems"]["vocals"]
    assert same == (measured["before"] == measured["after"]) == bool(kept)
    assert (target / "performance.wav").exists() and "Correction pass" in (target / "index.html").read_text()


@pytest.mark.skipif(not shutil.which("fluidsynth") or not shutil.which("ffmpeg"), reason="Needs the GM renderer")
def test_recorded_audio_and_its_sounds_stay_out_of_the_archive(tmp_path: Path) -> None:
    rate = 44100
    vocals, drums = line("Vocals", melody()), beat(4)
    recorded = {"vocals": play(song(line("", melody(), 81)), [line("", melody(), 81)], rate)}
    recorded["drums"] = play(song(beat(4, 16)), [beat(4, 16)], rate)
    size = min(map(len, recorded.values()))
    sf.write(str(tmp_path / "song.wav"), sum(wave[:size] for wave in recorded.values()), rate)
    results = {name: StemTranscriptionResult(name, part, []) for name, part in (("vocals", vocals), ("drums", drums))}
    midi = merge_stem_instruments(list(results.values()), 120, resolution=960)
    save_package(
        tmp_path / "song.wav",
        tmp_path,
        midi,
        midi,
        results,
        riff_report(results, midi),
        22050,
        False,
        False,
        references=[
            StemReference(name, wave[:size], rate, (name.capitalize(),), (name.capitalize(),), sung=name == "vocals")
            for name, wave in recorded.items()
        ],
        corrections=False,
        source_sounds=True,
        bank_free=True,
    )
    target = tmp_path / "song_basic_pitch"
    local = {file.relative_to(target).as_posix() for file in target.rglob("*") if file.is_file()}
    private = {"source.mp3", "stems/vocals-source.mp3", "stems/drums-source.mp3"}
    private |= {f"sounds/{name}" for name in ("source-sounds.sf2", "source-sounds.mid", "report.json")}
    private |= {f"sounds/{name}-enhanced.mp3" for name in ("mix", "vocals", "drums")}
    private |= {f"mixer/{name}" for name in ("index.html", "original-vocals.mp3", "tracks/vocals-original.js")}
    private |= {f"mixer/Live kit/{name}" for name in ("Drums.mid", "Drums.sf2", "kit.json")}
    private.add("mixer/tracks/drums-livekit.js")
    private |= {
        f"bank-free/{name}" for name in ("report.json", "synth/drums.mid", "synth/synth_player.py", "synth.mp3")
    }
    assert private <= local
    with ZipFile(target / "package.zip") as archive:
        names = set(archive.namelist())
        shared = archive.read("index.html").decode()
    assert {"stems/vocals-midi.mp3", "stems/drums-before.mp3", "review.json"} <= names
    assert not names & private and not any(name.startswith(("sounds/", "mixer/", "bank-free/")) for name in names)
    assert "-source.mp3" not in shared and "sounds/" not in shared and 'id="trial"' not in shared
    assert "mixer/" not in shared
    page = (target / "index.html").read_text()
    assert "stems/vocals-source.mp3" in page and "sounds/mix-enhanced.mp3" in page
    assert "bank-free/synth.mp3" in page and "mixer/index.html#" in page
    mixer = json.loads((target / "mixer" / "mixer.json").read_text())
    mixes = {mix["key"]: mix for mix in mixer["presets"]}
    assert "synth" in mixes
    assert mixes["sampled"]["name"] == "Vocal slices + MIDI band"
    assert mixes["sounds"]["parts"]["vocals"] == "sampled"
    metadata = json.loads((target / "mixer" / "Live kit" / "kit.json").read_text())
    assert mixer["liveKit"] == metadata["events"] >= 3
    drums_row = next(row for row in mixer["rows"] if row["key"] == "drums")
    assert drums_row["sources"]["live-kit"]["label"] == "Live kit"
    assert {"original", "midi", "sampled"} <= drums_row["sources"].keys()
    assert metadata["source"] == drums_row["sources"]["original"]["id"]
    assert "drums-livekit" in (target / "mixer" / "index.html").read_text()
    assert "Live kit" not in shared
    row = next(row for row in mixer["rows"] if row["key"] == "vocals")
    assert row["sources"]["sampled"]["label"] == "Vocal slices"
    assert (target / "mixer" / "tracks" / "vocals-sampled.js").is_file()
    report = json.loads((target / "sounds" / "report.json").read_text())
    sampler = pretty_midi.PrettyMIDI(str(target / "sounds" / "source-sounds.mid"))
    singer = next(t for t in sampler.instruments if t.name == "Vocals")
    assert len(singer.notes) == report["vocals"]["slices"]["samples"] == len(vocals.notes)
    assert not singer.pitch_bends
    assert 'href="mixer/index.html#original">Original vocals + MIDI band</a>' in page
    probes = json.loads((target / "probes.json").read_text())
    outcomes = {probe["probe"]: probe["outcome"] for probe in probes["probes"]}
    assert outcomes["Drum kit"] == "kept" and outcomes["Struck notes"] == "not run" and "probes.json" in names
    # Another sound was chosen by its stem. The portable MIDI still uses channel 10 and the same hits.
    review = json.loads((target / "review.json").read_text())
    assert set(review["choices"]["sounds"]) == {"vocals", "drums"}
    final = pretty_midi.PrettyMIDI(str(target / "performance.mid"))
    kit = next(track for track in final.instruments if track.is_drum)
    assert kit.program == next(t["program"] for t in review["choices"]["sounds"]["drums"]["trials"] if t["chosen"])
    assert sorted(n.start for n in kit.notes) == pytest.approx(sorted(n.start for n in drums.notes), abs=0.001)
    solo = pretty_midi.PrettyMIDI(str(target / "parts" / "drums.mid")).instruments[0]
    assert solo.is_drum and solo.program == kit.program


@pytest.mark.skipif(not shutil.which("fluidsynth") or not shutil.which("ffmpeg"), reason="Needs the GM renderer")
def test_source_sounds_without_a_voice_or_kit_reach_the_workshop(tmp_path: Path) -> None:
    rate = 22050
    piano = line("Piano", [(60, 0.2, 1.3), (64, 1.4, 2.5), (67, 2.7, 4)], 0)
    bass = line("Bass", [(36, 0.3, 1.5), (43, 2.2, 4)], 33)
    parts = {"piano": piano, "bass": bass}
    recorded = {name: play(song(part), [part], rate) for name, part in parts.items()}
    source = tmp_path / "song.wav"
    sf.write(str(source), sum(recorded.values()), rate)
    stems = tmp_path / "input-stems"
    stems.mkdir()
    # A stereo file for the piano and just the reference for the bass.
    sf.write(str(stems / "piano.wav"), np.column_stack([recorded["piano"], 0.6 * recorded["piano"]]), rate)
    results = {name: StemTranscriptionResult(name, part, []) for name, part in parts.items()}
    midi = merge_stem_instruments(list(results.values()), 120, resolution=960)
    save_package(
        source,
        tmp_path,
        midi,
        midi,
        results,
        riff_report(results, midi),
        rate,
        False,
        False,
        references=[
            StemReference(name, recorded[name], rate, (part.name,), (part.name,)) for name, part in parts.items()
        ],
        corrections=False,
        match_sounds=False,
        source_sounds=True,
        stems_dir=stems,
    )
    target = tmp_path / "song_basic_pitch"
    mixer = json.loads((target / "mixer" / "mixer.json").read_text())
    mixes = {mix["key"]: mix["parts"] for mix in mixer["presets"]}
    assert mixes["sounds"] == {part: "sampled" for part in parts}
    assert mixer["liveKit"] == 0
    assert not (target / "mixer" / "Live kit").exists()
    balance = json.loads((target / "mixer" / "balance.json").read_text())
    sounds = json.loads((target / "sounds" / "report.json").read_text())
    assert sounds["file"]["problems"] == []
    assert (target / "sounds" / "source-sounds.sf2").is_file()
    assert (target / "sounds" / "source-sounds.mid").is_file()
    for name, part in parts.items():
        assert balance["parts"][name]["sampled"]["tracks"] == [part.name]
        assert (target / "mixer" / "tracks" / f"{name}-sampled.js").is_file()
        assert (target / "sounds" / sounds["measured"][name]["file"]).is_file()
        assert f"sounds/{name}-enhanced.mp3" in (target / "index.html").read_text()
        info = sounds[name]["instruments"][0]
        comparison = sounds[name]["comparison"]
        assert comparison["chosen"] in ("natural", "focused") and "band_error" in comparison["focused"]
        assert info["zones"] == (2 if name == "piano" else 1) * info["samples"]
        assert info["rate"] == (44100 if name == "piano" else rate)
    with ZipFile(target / "package.zip") as shared:
        assert not any(name.startswith(("sounds/", "mixer/")) for name in shared.namelist())


@pytest.mark.parametrize("option", ["--no-corrections", "--no-sound-matching", "--source-sounds", "--bank-free"])
def test_package_options_need_a_package(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], option: str
) -> None:
    monkeypatch.setattr("sys.argv", ["basic-pitch", "--performance", option, "out", "song.mp3"])
    with pytest.raises(SystemExit):
        main()
    assert f"{option} requires --performance-package" in capsys.readouterr().err


@pytest.mark.parametrize("extracted", ["resonance", "ringing"])
def test_split_guitar_is_compared_together_with_its_extracted_track(pipeline: Mock, extracted: str) -> None:
    pipeline.separate.return_value = ({"guitar": np.zeros(22050)}, 22050)
    for changes, tracks in (({}, ("Raw",)), ({extracted: _part("Extracted", 67)}, ("Raw", "Extracted"))):
        pipeline.arrange.return_value = changes
        reference = Mock()
        predict_multitrack(
            "example.wav",
            model_or_model_path=Mock(spec=Model),
            performance=True,
            midi_tempo=120,
            auto_tune_strength=0,
            on_reference=reference,
        )
        reference.assert_called_once()
        item = reference.call_args.args[0]
        assert (item.stem, item.before, item.after) == ("guitar", tracks[:1], tracks)


def test_refresh_removes_only_its_own_obsolete_files(tmp_path: Path) -> None:
    stage, target = tmp_path / "stage", tmp_path / "song_basic_pitch"
    outside = tmp_path / "outside.mid"
    outside.write_bytes(b"first")
    for folder in (stage, target):
        (folder / "parts").mkdir(parents=True)
    generated = ["performance.wav", "parts/bass.mid", "parts/reed.mid", "parts/edited.mid"]
    with ZipFile(target / "package.zip", "x") as archive:
        for name in generated:
            (target / name).write_bytes(b"first")
            archive.writestr(name, b"first")
        archive.writestr("../outside.mid", b"first")
    (target / "parts" / "edited.mid").write_bytes(b"mixed")
    (target / "parts" / "mine.mid").write_bytes(b"first")
    (stage / "parts" / "bass.mid").write_bytes(b"second")
    with ZipFile(stage / "package.zip", "x") as archive:
        archive.write(stage / "parts" / "bass.mid", "parts/bass.mid")
    _publish(stage, target, True)
    assert sorted(file.name for file in (target / "parts").iterdir()) == ["bass.mid", "edited.mid", "mine.mid"]
    assert (target / "parts" / "bass.mid").read_bytes() == b"second"
    assert not (target / "performance.wav").exists()
    assert outside.exists()

    # Without a readable record of the previous run, keep everything.
    (target / "package.zip").write_bytes(b"damaged")
    (stage / "performance.mid").write_bytes(b"third")
    _publish(stage, target, True)
    assert len(list((target / "parts").iterdir())) == 3 and (target / "performance.mid").exists()


def test_collisions_and_inputs_inside_destination(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        check_destinations(["one/sample.wav", "two/Sample.mp3"], tmp_path, True)
    target = tmp_path / "sample_basic_pitch"
    target.mkdir()
    with pytest.raises(FileExistsError):
        check_destinations(["sample.wav"], tmp_path, False)
    with pytest.raises(ValueError):
        check_destinations(["sample.wav", target / "source.mp3"], tmp_path, True)
