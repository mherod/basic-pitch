"""Exercise the CLI and Python snapshot using real MIDI files and stubbed audio tools."""

import csv
import json
from pathlib import Path
from unittest.mock import Mock
from zipfile import ZipFile

import numpy as np
import pretty_midi
import pytest

from basic_pitch.inference import Model
from basic_pitch.performance_package import _publish, check_destinations
from basic_pitch.predict import main
from basic_pitch.stems import predict_multitrack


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
        "parts": {},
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


@pytest.mark.parametrize("extracted", ["resonance", "ringing"])
def test_split_guitar_is_not_compared_with_its_whole_stem(pipeline: Mock, extracted: str) -> None:
    pipeline.separate.return_value = ({"guitar": np.zeros(22050)}, 22050)
    for changes, comparisons in (({}, 1), ({extracted: _part("Extracted", 67)}, 0)):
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
        assert reference.call_count == comparisons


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
