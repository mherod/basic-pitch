"""Closed-loop checks against known audio, including rollback after a solo win."""

from pathlib import Path
import shutil
from typing import Any, Dict, Tuple
from unittest.mock import Mock

import numpy as np
import pretty_midi
import pytest

from basic_pitch import performance_corrections as corrections
from basic_pitch import performance_evaluation as ev
from basic_pitch.performance_render import render_performances
from basic_pitch.performance_stems import StemEvidence, StemReference, compare_stems


def _midi(delay: float = 0, pitch: int = 69) -> pretty_midi.PrettyMIDI:
    midi = pretty_midi.PrettyMIDI(resolution=960)
    part = pretty_midi.Instrument(program=53, name="Vocals")
    for at in (0.2, 0.85, 1.31, 2.02, 2.64):
        part.notes.append(pretty_midi.Note(100, pitch, at + delay, at + delay + 0.22))
    midi.instruments.append(part)
    return midi


def _signal(delay: float = 0, pitch: int = 69) -> np.ndarray:
    samples = np.zeros(3 * ev._RATE, dtype=np.float32)
    for note in _midi(delay, pitch).instruments[0].notes:
        start = round(note.start * ev._RATE)
        t = np.arange(round((note.end - note.start) * ev._RATE)) / ev._RATE
        samples[start : start + len(t)] = np.sin(2 * np.pi * pretty_midi.note_number_to_hz(pitch) * t)
    return samples


def _pair() -> Tuple[ev._Features, ev._Features]:
    return ev._features(_signal()), ev._features(_signal(0.06))


def _evidence(
    ref: ev._Features, played: ev._Features, stem: str = "vocals", tracks: Tuple[str, ...] = ("Vocals",), **more: Any
) -> Dict[str, StemEvidence]:
    return {stem: StemEvidence(ref, ref, played, tracks, **more)}


def test_only_directional_supported_edits_are_tried() -> None:
    original, late = _pair()
    transpose = ev._features(_signal(pitch=68))
    for audio, pitch_enabled, expected in (
        (original, True, []),
        (late, True, [-60]),
        (transpose, True, [1]),
        (transpose, False, []),
        (ev._features(_signal(pitch=73)), True, []),
    ):
        trials = corrections._proposals(_evidence(original, audio), pitch_enabled)
        assert [trial["amount"] for trial in trials] == expected
    long = ev._features(np.tile(_signal(), 15))
    moved = ev._features(np.tile(_signal(0.06), 15))
    trials = corrections._proposals(_evidence(long, moved), True)
    assert len(trials) == 12
    starts = sorted(t["start"] for t in trials)
    assert all(b - a >= 3.19 for a, b in zip(starts, starts[1:]))


def test_doubtful_stems_and_drums_are_left_alone() -> None:
    original, late = _pair()
    assert not corrections._proposals(_evidence(original, late, ambiguous=True), True)
    assert not corrections._proposals(_evidence(original, late, "drums", ("Drums",)), True)
    # Leaked frames were blanked, so nothing in them can suggest an edit.
    blank = ev._features(np.zeros(3 * ev._RATE))
    assert not corrections._proposals(_evidence(blank, late), True)


def test_a_take_that_stands_out_is_tried_in_its_own_window() -> None:
    ref = ev._features(np.tile(_signal(), 4))
    # Only the third take is late. Its window starts between two regular ones.
    played = ev._features(np.concatenate([_signal(), _signal(), _signal(0.06), _signal()]))
    take = {"stem": "vocals", "start": 6.0, "duration": 3.0}
    trials = corrections._proposals(_evidence(ref, played), True, [take])
    assert (trials[0]["start"], trials[0]["duration"], trials[0]["amount"]) == (5.9, 3.2, -60)
    # A take that already matches the recording gets no edit, even if its peers differ.
    assert not corrections._proposals(_evidence(ref, ref), True, [take])


def test_solo_tie_skips_mix_and_preserves_input(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    ref, late = _pair()
    midi = _midi(0.06)
    solo = Mock(return_value=late)
    render = Mock()
    monkeypatch.setattr(corrections, "solo_features", solo)
    monkeypatch.setattr(corrections, "render_performances", render)
    final, checks = corrections.correct_performance(
        tmp_path / "source", _midi(), midi, _evidence(ref, late), tmp_path, 44100, False
    )
    assert final is midi and not checks[0]["accepted"]
    assert midi.instruments[0].notes[0].start == pytest.approx(0.26)
    assert solo.call_args.args[0].instruments[0].notes[0].start == pytest.approx(0.2)
    render.assert_not_called()


def test_only_one_track_of_a_split_stem_can_move(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The stem holds every track, so an offset cannot be blamed on one of two that sound together."""
    ref, late = _pair()
    lead = pretty_midi.Instrument(81, name="Gliding lead")
    lead.notes = [pretty_midi.Note(90, 72, 1.0, 1.3)]
    evidence = _evidence(ref, late, tracks=("Vocals", "Gliding lead"))
    solo = Mock(return_value=late)
    monkeypatch.setattr(corrections, "solo_features", solo)
    midi = _midi(0.06)
    midi.instruments.append(lead)
    _, checks = corrections.correct_performance(tmp_path, _midi(), midi, evidence, tmp_path, 44100, False)
    assert [check["reason"] for check in checks] == ["Several parts play here"] and not solo.called
    # When the other track rests, both still play in the trial.
    lead.notes[0].start, lead.notes[0].end = 5.0, 5.4
    _, checks = corrections.correct_performance(tmp_path, _midi(), midi, evidence, tmp_path, 44100, False)
    assert checks[0]["part"] == "Vocals" and checks[0]["stem"] == "vocals"
    assert [track.name for track in solo.call_args.args[0].instruments] == ["Vocals", "Gliding lead"]
    assert solo.call_args.args[1] is evidence["vocals"]


def test_edits_that_cannot_be_made_leave_the_renders_for_others(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    ref = ev._features(np.tile(_signal(), 15))
    late = ev._features(np.tile(_signal(0.06), 15))
    midi = _midi(0.06)
    part = midi.instruments[0]
    part.notes = [pretty_midi.Note(100, 69, n.start + 3 * i, n.end + 3 * i) for i in range(15) for n in part.notes]
    edits = Mock(side_effect=[None, None, None, *[part] * 9])
    solo = Mock(return_value=late)
    monkeypatch.setattr(corrections, "edit_phrase", edits)
    monkeypatch.setattr(corrections, "solo_features", solo)
    _, checks = corrections.correct_performance(tmp_path, midi, midi, _evidence(ref, late), tmp_path, 44100, False)
    assert [check["reason"] for check in checks[:3]] == ["No safe phrase boundary"] * 3
    assert len(checks) == 7 and solo.call_count == 4


def test_improved_timing_with_damaged_pitch_is_rejected() -> None:
    ref, late = _pair()
    wrong_pitch = ev._features(_signal(pitch=70))
    trial = dict(kind="timing", start=0, duration=3, amount=-60)
    reason = corrections._check(trial, ref, late, wrong_pitch, mix=False)
    assert reason and "worse" in reason


@pytest.mark.parametrize("passing_mix", [False, True])
def test_only_winning_pair_replaces_audio(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, passing_mix: bool) -> None:
    ref, late = _pair()
    after = _midi(0.06)
    before = _midi()
    stage = tmp_path / "package"
    stage.mkdir()
    files = ["before.mp3", "performance.mp3", "performance.wav"]
    for file in files:
        (stage / file).write_bytes(b"baseline")
    decoded = iter([_signal(), _signal(0.06), _signal(0 if passing_mix else 0.1)])
    monkeypatch.setattr(ev, "_decode", lambda path: next(decoded))
    monkeypatch.setattr(corrections, "solo_features", Mock(return_value=ref))

    def pair(versions: Any, rate: int) -> None:
        assert rate == 44100 and versions[0][0] is before
        assert versions[1][0].instruments[0].notes[0].start == pytest.approx(0.2)
        for _, wav, mp3 in versions:
            assert mp3.parent != stage
            mp3.write_bytes(b"trial")
            if wav:
                wav.write_bytes(b"trial")

    monkeypatch.setattr(corrections, "render_performances", pair)
    final, checks = corrections.correct_performance(
        tmp_path / "source", before, after, _evidence(ref, late), stage, 44100, True
    )
    assert checks[0]["accepted"] == passing_mix
    assert (final is after) == (not passing_mix)
    assert "mix_after" in checks[0]
    assert after.instruments[0].notes[0].start == pytest.approx(0.26)
    assert list(tmp_path.iterdir()) == [stage]
    assert all((stage / file).read_bytes() == (b"trial" if passing_mix else b"baseline") for file in files)


def test_later_rejection_preserves_the_first_winner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The second edit must build on the first, even when the mix later vetoes it."""
    stage = tmp_path / "package"
    stage.mkdir()
    midi = _midi(0.06)
    for n in _midi(0.06).instruments[0].notes:
        n.start += 3.2
        n.end += 3.2
        midi.instruments[0].notes.append(n)

    def passage(a: float, b: float) -> np.ndarray:
        return np.concatenate([_signal(a), np.zeros(ev._RATE // 5), _signal(b), np.zeros(ev._RATE // 5)])

    source, initial = passage(0, 0), passage(0.06, 0.06)
    winner, worse = passage(0, 0.06), passage(0, 0.1)
    ref = ev._features(source)
    monkeypatch.setattr(ev, "_decode", Mock(side_effect=[source, initial, winner, worse]))
    monkeypatch.setattr(corrections, "solo_features", Mock(side_effect=[ev._features(winner), ref]))
    candidates = []

    def render(versions: Any, rate: int) -> None:
        notes = versions[1][0].instruments[0].notes
        candidates.append((notes[0].start, notes[5].start))
        for _, _, mp3 in versions:
            mp3.write_bytes(bytes([len(candidates)]))

    monkeypatch.setattr(corrections, "render_performances", render)
    result, attempts = corrections.correct_performance(
        tmp_path / "ref", midi, midi, _evidence(ref, ev._features(initial)), stage, 44100, False
    )
    assert [t["accepted"] for t in attempts] == [True, False]
    assert "mix" in attempts[1]["reason"]
    assert candidates[0] == pytest.approx((0.2, 3.46))
    assert candidates[1] == pytest.approx((0.2, 3.4))
    assert [n.start for n in result.instruments[0].notes[::5]] == pytest.approx(candidates[0])
    assert all((stage / f).read_bytes() == bytes([1]) for f in ("before.mp3", "performance.mp3"))


@pytest.mark.skipif(not shutil.which("fluidsynth") or not shutil.which("ffmpeg"), reason="Needs the GM renderer")
@pytest.mark.parametrize("delay, pitch", [(0.07, 69), (0.0, 70)])
def test_renderer_recovers_known_error(tmp_path: Path, delay: float, pitch: int) -> None:
    stage = tmp_path / "package"
    stage.mkdir()
    source = tmp_path / "reference.wav"
    original, wrong = _midi(), _midi(delay, pitch)
    render_performances([(original, source, stage / "before.mp3"), (wrong, None, stage / "performance.mp3")], 22050)
    stem = StemReference("vocals", ev._decode(source), ev._RATE, ("Vocals",), ("Vocals",))
    _, evidence = compare_stems([stem], original, wrong)
    final, checks = corrections.correct_performance(source, original, wrong, evidence, stage, 22050, False)
    assert len(checks) == 1 and checks[0]["accepted"], checks
    assert final is not wrong
    assert all(n.pitch == 69 for n in final.instruments[0].notes)
    assert final.instruments[0].notes[0].start == pytest.approx(0.2, abs=0.011)
    assert (stage / "performance.mp3").read_bytes() == (stage / "before.mp3").read_bytes()
