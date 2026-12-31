"""Short effects should keep their own timing and leave overlapping instruments alone."""

import csv
from pathlib import Path
from typing import List
import sys
from unittest.mock import Mock, patch

import numpy as np
import pretty_midi
import pytest
from scipy.io import wavfile

from basic_pitch import predict
from basic_pitch.effect_detection import detect_isolated_effects, matches_effect
from basic_pitch.effect_midi import render_effects
from basic_pitch.inference import Model
from basic_pitch.note_creation import NoteEvent, note_events_to_midi
from basic_pitch.sound_events import MODEL_N_CLASSES, SoundEventModel
from basic_pitch.stems import (
    DEFAULT_STEM_PROFILES,
    StemTranscriptionResult,
    _restore_picking,
    predict_multitrack_and_save,
)

SR = 22050


def _tagger() -> Mock:
    scores = np.zeros((10, MODEL_N_CLASSES), dtype=np.float32)
    scores[1, 84] = 0.98
    model = Mock(spec=SoundEventModel)
    model.predict.return_value = scores
    return model


def _calls() -> np.ndarray:
    x = np.zeros(SR * 5, dtype=np.float32)
    t = np.arange(SR) / SR
    # A chirp, a shorter copy and an unrelated burst in the same register.
    burst = 0.25 * np.sin(2 * np.pi * (800 * t + 200 * t**2))
    x[SR // 2 : SR // 2 + SR] = burst
    x[2 * SR : 2 * SR + SR // 2] = burst[: SR // 2]
    x[3 * SR : 4 * SR] = burst[::-1]
    return x


def test_repeated_short_call_has_its_own_end_and_no_double_count_across_stems() -> None:
    x = _calls()
    model = _tagger()
    clips = detect_isolated_effects({"other": x, "vocals": x, "drums": x}, SR, ["whinny", "telephone"], model)
    assert model.predict.call_count == 2
    assert [c.label for c in clips] == ["whinny", "whinny"]
    assert [c.start for c in clips] == pytest.approx([0.5, 2.0], abs=0.05)
    assert [c.end for c in clips] == pytest.approx([1.5, 2.5], abs=0.05)
    assert matches_effect(clips[0], 0.514, 0.58, 80)
    assert not matches_effect(clips[0], 0.514, 0.58, 48)
    assert not matches_effect(clips[0], 0.2, 0.58, 80)


def test_tagged_silence_and_continuous_tones_are_not_clips() -> None:
    model = _tagger()
    for x in [np.zeros(5 * SR), np.sin(np.arange(5 * SR) * 0.7)]:
        assert detect_isolated_effects({"vocals": x}, SR, ["whinny"], model) == []


def test_telephone_needs_evidence_of_ringing() -> None:
    model = _tagger()
    scores = model.predict.return_value
    scores[1, 383] = 0.99
    assert not detect_isolated_effects({"other": _calls()}, SR, ["telephone"], model)
    scores[1, 385] = 0.92
    assert len(detect_isolated_effects({"other": _calls()}, SR, ["telephone"], model)) == 2


@pytest.mark.parametrize("lo,hi", [(800, 800), (650, 890)])
def test_telephone_clip_keeps_a_quiet_fundamental_without_the_bass(lo: int, hi: int) -> None:
    model = _tagger()
    model.predict.return_value[1, 383:386] = 0.99
    t = np.arange(SR) / SR
    phase = 2 * np.pi * np.cumsum(np.where(np.sin(2 * np.pi * 11 * t) > 0, lo, hi)) / SR
    x = np.zeros(SR * 5, dtype=np.float32)
    x[SR // 2 : SR // 2 + SR] = 0.24 * np.sin(phase) + 0.52 * np.sin(2 * phase)
    x += 0.2 * np.sin(2 * np.pi * 70 * np.arange(len(x)) / SR)
    (clip,) = detect_isolated_effects({"other": x}, SR, ["telephone"], model)
    assert [clip.start, clip.end] == pytest.approx([0.5, 1.5], abs=0.05)
    power = np.abs(np.fft.rfft(clip.audio)) ** 2
    hz = np.fft.rfftfreq(len(clip.audio), 1 / SR)
    fundamental, harmonic = (power[(hz > a) & (hz < b)].sum() for a, b in [(600, 950), (1250, 1850)])
    assert fundamental / harmonic == pytest.approx((0.24 / 0.52) ** 2, rel=0.35)
    assert power[hz < 100].sum() < 0.001 * harmonic
    part = render_effects("telephone", [clip])
    pitches = [part.notes[0].pitch + b.pitch * 12 / 8192 for b in part.pitch_bends[:-1]]
    expected = [69 + 12 * np.log2(f / 440) for f in (lo, hi)]
    assert np.percentile(pitches, [15, 85]) == pytest.approx(expected, abs=0.5)


def test_weak_detection_does_not_seed_more_effects() -> None:
    model = _tagger()
    model.predict.return_value[1, 84] = 0.86
    assert len(detect_isolated_effects({"vocals": _calls()}, SR, ["whinny"], model)) == 1


def test_multitrack_exports_one_cue_per_call_and_retains_concurrent_notes(tmp_path: Path) -> None:
    wavfile.write(tmp_path / "vocals.wav", SR, _calls())
    events: List[NoteEvent] = [(0.514, 0.58, 80, 0.75, None), (0.514, 0.58, 48, 0.8, None)]
    part = note_events_to_midi(events, instrument_name="Vocals")
    model = Mock(spec=Model)
    with patch("basic_pitch.stems.SoundEventModel", return_value=_tagger()), patch(
        "basic_pitch.stems.predict_from_audio", return_value=({}, part, events)
    ), patch("basic_pitch.stems.resolve_subdivision") as tempo:
        predict_multitrack_and_save(
            ["track.wav"],
            tmp_path,
            True,
            False,
            True,
            model,
            stems_dir=tmp_path,
            sound_labels=["whinny", "whinny"],
            midi_tempo=91,
            refine_rhythm=True,
            save_effect_samples=True,
        )
        tempo.assert_not_called()
    midi = pretty_midi.PrettyMIDI(str(tmp_path / "track_basic_pitch.mid"))
    assert [t.name for t in midi.instruments] == ["Vocals", "Horse Whinny"]
    assert [n.pitch for n in midi.instruments[0].notes] == [48]
    assert midi.get_tempo_changes()[1][0] == pytest.approx(91, abs=0.01)
    bank = tmp_path / "track_effects"
    with (tmp_path / "track_sound_events.csv").open() as f:
        assert [r["label"] for r in csv.DictReader(f)] == ["whinny", "whinny"]
    with (tmp_path / "track_basic_pitch.csv").open() as f:
        assert len(list(csv.DictReader(f))) == sum(len(i.notes) for i in midi.instruments)
    assert (bank / "Effects.sf2").exists() and len(list((bank / "Samples").glob("*.wav"))) == 2


def test_pick_export_checks_octaves_and_held_pitch_wheels() -> None:
    instrument = pretty_midi.Instrument(program=27, name="Guitar")
    instrument.pitch_bends = [pretty_midi.PitchBend(340, 0.5), pretty_midi.PitchBend(0, 1.4)]
    piano = pretty_midi.Instrument(program=0)
    piano.notes.append(pretty_midi.Note(80, 67, 1.5, 1.8))
    results = {
        "guitar": StemTranscriptionResult("guitar", instrument, []),
        "piano": StemTranscriptionResult("piano", piano, []),
    }
    audio = {"guitar": _calls(), "piano": _calls()}
    proposed = [(s, s + 0.08, 55, 0.7, None) for s in (0.9, 1.6, 2.1)]
    with patch("basic_pitch.stems.recover_picks", return_value=proposed):
        _restore_picking(results, audio, SR, 130, DEFAULT_STEM_PROFILES["guitar"])
    assert [n.start for n in instrument.notes] == [2.1]
    assert [n[0] for n in results["guitar"].note_events] == [2.1]


@pytest.mark.parametrize("option", ["--save-effect-samples", "--refine-rhythm", "--refine-picking", "--detect-sound"])
def test_effect_options_require_their_input(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], option: str
) -> None:
    args = [option, "whinny"] if option == "--detect-sound" else [option]
    monkeypatch.setattr(sys, "argv", ["basic-pitch", *args, "out", "song.wav"])
    with pytest.raises(SystemExit):
        predict.main()
    assert option + " requires" in capsys.readouterr().err
