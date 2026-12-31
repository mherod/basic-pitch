"""Integration checks for the recording-to-performance path."""

import csv
import json
from pathlib import Path
import shutil
from unittest.mock import Mock, patch

import mido
import numpy as np
import pretty_midi
import pytest
import soundfile as sf

from basic_pitch.inference import Model
from basic_pitch.performance import arrange
from basic_pitch.performance_render import check_renderer, render_performance, render_performances
from basic_pitch.predict import main
from basic_pitch.stems import predict_multitrack, predict_multitrack_and_save


def _part(name: str = "Vocals") -> pretty_midi.Instrument:
    part = pretty_midi.Instrument(53, name=name)
    part.notes.append(pretty_midi.Note(93, 65, 0.1, 0.43))
    return part


def test_performance_cli_and_stem_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "tone.wav"
    sf.write(str(path), np.zeros(22050), 22050)
    raw = pretty_midi.PrettyMIDI()
    raw.instruments.append(_part())
    lead = _part("Gliding lead")
    lead.program = 81
    lead.pitch_bends.extend([pretty_midi.PitchBend(-4096, 0.1), pretty_midi.PitchBend(0, 0.43)])
    empty = pretty_midi.Instrument(53, name="Vocals")
    args = [
        "basic-pitch",
        "--performance",
        "--save-stem-midis",
        "--save-note-events",
        "--review-riffs",
        "--midi-tempo",
        "117",
        "--tune-strength",
        "0",
        str(tmp_path),
        str(path),
    ]
    with patch("sys.argv", args), patch("basic_pitch.predict.Model", return_value=Mock(spec=Model)):
        with patch("basic_pitch.stems.separate_stems", return_value=({"vocals": np.zeros(22050)}, 22050)) as split:
            with patch("basic_pitch.stems.predict_from_audio", return_value=({}, raw, [(0.1, 0.43, 65, 0.4, None)])):
                with patch("basic_pitch.performance.perform_lead", return_value=(empty, lead)):
                    main()
    assert split.call_args.kwargs["demucs_model_name"] == "htdemucs_6s"
    assert split.call_args.kwargs["shifts"] == 0
    assert not (tmp_path / "tone_vocals_basic_pitch.mid").exists()
    for file in ("tone_basic_pitch.mid", "tone_lead_basic_pitch.mid"):
        midi = mido.MidiFile(tmp_path / file)
        assert midi.ticks_per_beat == 960
        assert len(midi.tracks) == 2
        tr = midi.tracks[1]
        assert tr.name == "Gliding lead"
        assert [(m.control, m.value) for m in tr if m.type == "control_change"] == [
            (101, 0),
            (100, 0),
            (6, 12),
            (38, 0),
            (101, 127),
            (100, 127),
        ]
        assert [m.pitch for m in tr if m.type == "pitchwheel"] == [-4096, 0]
        assert [m.program for m in tr if m.type == "program_change"] == [81]
    with (tmp_path / "tone_basic_pitch.csv").open() as f:
        rows = list(csv.reader(f))
    assert len(rows) == 2
    assert list(map(float, rows[1])) == pytest.approx([0.1, 0.43, 65, 93, -18])
    assert json.loads((tmp_path / "tone_riffs.json").read_text())["bpm"] == pytest.approx(117)


def test_protected_stems_cannot_reintroduce_effects() -> None:
    data = {"vocals": np.ones(48000), "other": np.ones(48000)}
    with patch("basic_pitch.performance.perform_lead") as lead, patch("basic_pitch.performance.perform_other") as other:
        assert not arrange({key: _part(key) for key in data}, data, 24000, 135, protected=data)
        lead.assert_not_called()
        other.assert_not_called()


def test_explicit_tempo_and_disabled_drums(tmp_path: Path) -> None:
    sf.write(str(tmp_path / "drums.wav"), np.zeros(22050), 22050)
    with patch("basic_pitch.performance_drums.refine_tempo") as refine:
        parts, midi = predict_multitrack(
            "unused.wav",
            model_or_model_path=Mock(spec=Model),
            stems_dir=tmp_path,
            performance=True,
            midi_tempo=119.2,
            auto_tune_strength=0,
            include_drums=False,
        )
        refine.assert_not_called()
    assert not parts and not midi.instruments
    assert midi.get_tempo_changes()[1][0] == pytest.approx(119.2)


def test_render_switch_requires_performance() -> None:
    with patch("sys.argv", ["basic-pitch", "--render-mp3", "out", "unused.wav"]), pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code != 0


def test_render_dependencies_and_overwrite(tmp_path: Path) -> None:
    with patch("shutil.which", return_value=None), pytest.raises(RuntimeError, match="fluidsynth"):
        check_renderer(True)
    preview = tmp_path / "example_basic_pitch.mp3"
    preview.write_bytes(b"keep")
    with patch("basic_pitch.performance_render.check_renderer"), pytest.raises(FileExistsError):
        predict_multitrack_and_save(
            ["example.wav"], tmp_path, True, False, False, Mock(spec=Model), performance=True, render_mp3=True
        )
    assert preview.read_bytes() == b"keep"


@pytest.mark.skipif(not (shutil.which("fluidsynth") and shutil.which("ffmpeg")), reason="optional render tools")
def test_render_plays_gm_percussion(tmp_path: Path) -> None:
    midi = pretty_midi.PrettyMIDI()
    drums = pretty_midi.Instrument(0, is_drum=True)
    drums.notes.append(pretty_midi.Note(115, 38, 0.25, 0.32))
    midi.instruments.append(drums)
    wav, mp3 = tmp_path / "kit.wav", tmp_path / "kit.mp3"
    render_performance(midi, 22050, wav, mp3)
    samples, rate = sf.read(str(wav))
    assert rate == 22050 and samples.shape[1] == 2
    assert np.max(np.abs(samples)) < 1
    assert np.std(samples[6000:7700]) > 0.001
    assert np.std(samples[:4000]) < 0.0001
    assert mp3.stat().st_size > 1000


@pytest.mark.skipif(not shutil.which("fluidsynth"), reason="optional render tool")
def test_versions_keep_shared_parts_equally_loud(tmp_path: Path) -> None:
    drums = pretty_midi.Instrument(0, is_drum=True)
    drums.notes.append(pretty_midi.Note(70, 38, 0.1, 0.2))
    chords = [pretty_midi.Instrument(program) for program in (30, 61, 81)]
    for chord in chords:
        chord.notes = [pretty_midi.Note(127, pitch, 1.5, 2.5) for pitch in (48, 52, 55, 60, 64, 67)]
    before, after = pretty_midi.PrettyMIDI(), pretty_midi.PrettyMIDI()
    before.instruments.append(drums)
    after.instruments.extend([drums, *chords])
    alone, first, final = (tmp_path / name for name in ("alone.wav", "first.wav", "final.wav"))
    render_performance(before, 22050, alone)
    render_performances([(before, first, None), (after, final, None)], 22050)
    solo, a, b = (np.abs(sf.read(str(path))[0][:22050]).max() for path in (alone, first, final))
    assert a == pytest.approx(b, rel=0.01)
    # The loud chords set the level of both versions. On its own, A would play louder.
    assert solo > 1.2 * a
    assert np.abs(sf.read(str(final))[0]).max() == pytest.approx(0.84, abs=0.01)
