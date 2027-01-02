"""A repeating piano part can corroborate a local attack, but cannot replace one."""

import json
from pathlib import Path
from typing import Dict, List, Tuple
from unittest.mock import Mock, patch

import numpy as np
import pretty_midi
import pytest

from basic_pitch.constants import AUDIO_SAMPLE_RATE as SR, N_FREQ_BINS_NOTES
from basic_pitch.inference import Model
from basic_pitch.note_creation import MIDI_OFFSET, NoteEvent, model_frames_to_time, note_events_to_midi
from basic_pitch.piano_loop import review_piano_loop
from basic_pitch.stems import predict_multitrack_and_save

TARGET = 60 + 6
MISSING = 4 * 4.0 + 6 * 0.25 + 0.04


def _fixture(
    cycles: int = 10,
    first_offset: float = 0.04,
    intro_seconds: int = 0,
    outro_seconds: int = 0,
) -> Tuple[List[NoteEvent], np.ndarray, Dict[str, np.ndarray]]:
    """Identical cycles of diagnostic tones, with one dropped decoder event."""
    total_seconds = intro_seconds + cycles * 4 + outro_seconds
    audio = np.zeros(total_seconds * SR, dtype=np.float32)
    times = model_frames_to_time(total_seconds * 87)
    output = {name: np.zeros((len(times), N_FREQ_BINS_NOTES), dtype=np.float32) for name in ("onset", "note")}
    events: List[NoteEvent] = []
    local = np.arange(round(0.18 * SR)) / SR
    missing_time = intro_seconds + 4 * 4.0 + 6 * 0.25 + first_offset
    for cycle in range(cycles):
        for step in range(16):
            pitch = 60 + step
            start = intro_seconds + cycle * 4.0 + step * 0.25 + first_offset
            i = round(start * SR)
            hz = 440 * 2 ** ((pitch - 69) / 12)
            audio[i : i + len(local)] = 0.4 * np.sin(2 * np.pi * hz * local) * np.exp(-9 * local)
            frame = int(np.argmin(np.abs(times - start)))
            output["onset"][frame, pitch - MIDI_OFFSET] = 0.8
            missing = abs(start - missing_time) < 1e-9
            output["note"][frame : frame + 12, pitch - MIDI_OFFSET] = 0.22 if missing else 0.7
            if not missing:
                events.append((start, start + 0.14, pitch, 0.7, None))
    return events, audio, output


def test_a_distinct_intro_and_outro_are_left_alone() -> None:
    events, audio, output = _fixture(intro_seconds=8, outro_seconds=8)
    local = np.arange(round(0.9 * SR)) / SR
    own = []
    # The loop has other notes at these beats. Neither part may borrow them.
    for start, pitch in ((1.04, 50), (3.04, 53), (5.54, 57), (49.04, 45), (51.54, 52), (54.04, 48)):
        i = round(start * SR)
        audio[i : i + len(local)] += (
            0.4 * np.sin(2 * np.pi * 440 * 2 ** ((pitch - 69) / 12) * local) * np.exp(-3 * local)
        )
        own.append((start, start + 0.8, pitch, 0.7, None))
    loop = review_piano_loop(sorted([*events, *own]), audio, output, 120, refine=True)
    assert loop is not None
    (check,) = loop.checks
    assert check.applied and check.pitch == TARGET and check.start == pytest.approx(8 + MISSING, abs=0.015)


@pytest.mark.parametrize("refine", [False, True])
def test_recover_a_locally_supported_attack_only_in_refine_mode(refine: bool) -> None:
    events, audio, output = _fixture()
    original = list(events)
    loop = review_piano_loop(events, audio, output, 120, refine=refine)
    assert loop is not None and len(loop.starts) == 10
    assert loop.duration == pytest.approx(4.0, abs=0.002)
    assert loop.beats == 8
    (check,) = loop.checks
    assert check.pitch == TARGET and check.support == 9
    assert check.start == pytest.approx(MISSING, abs=0.015)
    assert check.end > check.start + 0.06
    assert check.similarity > 0.95 and check.onset == pytest.approx(0.8)
    assert check.applied == refine
    assert events == original


def test_duplicate_attacks_in_one_copy_do_not_inflate_support() -> None:
    events, audio, output = _fixture()
    event = next(e for e in events if e[2] == TARGET)
    events.append((event[0] + 0.015, event[1], TARGET, 0.6, None))
    loop = review_piano_loop(events[::-1], audio, output, 120, refine=True)
    assert loop is not None
    assert [a.support for a in loop.anchors if a.pitch == TARGET] == [9]

    # Eight independent copies plus a duplicate fall short of the 85% threshold.
    events = [e for e in events if e[2] != TARGET or e[0] < 36]
    loop = review_piano_loop(events, audio, output, 120, refine=True)
    assert loop is not None and not any(a.pitch == TARGET for a in loop.anchors)


def test_alternating_halves_use_the_full_period() -> None:
    events, audio, output = _fixture()
    # Timing repeats every four seconds but the waveform repeats every eight.
    audio.reshape(10, -1)[1::2] *= -1
    second: List[NoteEvent] = [(s + 40, e + 40, pitch, amp, bend) for s, e, pitch, amp, bend in events]
    doubled = {name: np.tile(values, (2, 1)) for name, values in output.items()}
    loop = review_piano_loop(events + second, np.tile(audio, 2), doubled, 120)
    assert loop is not None and loop.beats == 16
    assert len(loop.starts) == 10 and loop.duration == pytest.approx(8.0, abs=0.002)


@pytest.mark.parametrize("case", ["silence", "other_pitch", "weak_onset", "weak_frames", "already_held"])
def test_repetition_cannot_override_local_evidence(case: str) -> None:
    events, audio, output = _fixture()
    i, j = round(MISSING * SR), round((MISSING + 0.18) * SR)
    if case == "silence":
        audio[i:j] = 0
    elif case == "other_pitch":
        audio[i:j] = 0.4 * np.sin(2 * np.pi * 440 * np.arange(j - i) / SR)
    elif case == "already_held":
        events.append((MISSING - 0.11, MISSING + 0.11, TARGET, 0.8, None))
    else:
        key = "note" if case == "weak_frames" else "onset"
        output[key][:, TARGET - MIDI_OFFSET] *= 0.05
    loop = review_piano_loop(events, audio, output, 120, refine=True)
    assert loop is not None
    assert not any(check.applied for check in loop.checks)


@pytest.mark.parametrize(
    "passes,first_offset,intro_seconds,outro_seconds",
    [
        (8, 0.04, 0, 0),
        (8, 0.06, 0, 0),
        (10, 0.04, 0, 0),
        (10, 0.06, 0, 20),
        (8, 0.06, 2, 0),
        (8, 0.06, 2, 20),
    ],
)
def test_final_pass_included_with_opening_rest_and_missing_closing_attacks(
    passes: int,
    first_offset: float,
    intro_seconds: int,
    outro_seconds: int,
) -> None:
    events, audio, output = _fixture(
        cycles=passes,
        first_offset=first_offset,
        intro_seconds=intro_seconds,
        outro_seconds=outro_seconds,
    )
    closing = {intro_seconds + (passes - 1) * 4.0 + step * 0.25 + first_offset for step in (14, 15)}
    events = [e for e in events if not any(abs(e[0] - t) < 1e-6 for t in closing)]
    loop = review_piano_loop(events, audio, output, 120, refine=True)
    assert loop is not None and len(loop.starts) == passes
    applied = [(c.pitch, c.start) for c in loop.checks if c.applied]
    assert len(applied) == 3
    for step in (14, 15):
        expected_start = intro_seconds + (passes - 1) * 4.0 + step * 0.25 + first_offset
        assert any(pitch == 60 + step and abs(start - expected_start) < 0.015 for pitch, start in applied)


@pytest.mark.parametrize("silent", [False, True])
@pytest.mark.parametrize("wobble", [0.0, 0.012])
@pytest.mark.parametrize("intro_seconds,dropped", [(0, 0), (0, 4), (4, 4), (0, 9)])
def test_first_beat_attack_is_checked_across_the_restart(
    intro_seconds: int, dropped: int, wobble: float, silent: bool
) -> None:
    events, audio, output = _fixture(first_offset=0.0, intro_seconds=intro_seconds)
    at = intro_seconds + dropped * 4.0
    frame = int(np.argmin(np.abs(model_frames_to_time(len(output["note"])) - at)))
    output["note"][frame : frame + 12, 60 - MIDI_OFFSET] = 0.22
    if silent:
        audio[round(at * SR) : round((at + 0.18) * SR)] = 0
    # Decode the first beat alternately early and late, so its attacks straddle the restart.
    events = [
        (max(0.0, s + (wobble if round((s - intro_seconds) / 4) % 2 else -wobble)), e, pitch, amp, bend)
        for s, e, pitch, amp, bend in events
        if pitch != 60 or abs(s - at) > 1e-6
    ]
    loop = review_piano_loop(events, audio, output, 120, refine=True)
    assert loop is not None and len(loop.starts) == 10
    assert [a.support for a in loop.anchors if a.pitch == 60] == [9]
    applied = [c.start for c in loop.checks if c.applied and c.pitch == 60]
    assert applied == ([] if silent else [pytest.approx(at, abs=0.015)])
    assert {c.pitch for c in loop.checks if c.applied} <= {60, TARGET}


@pytest.mark.parametrize("mode", ["off", "review", "refine", "held_bend", "new_bend"])
def test_saved_piano_matches_report(tmp_path: Path, mode: str) -> None:
    events, audio, output = _fixture()
    output["contour"] = np.repeat(output["note"], 3, axis=1)
    source = note_events_to_midi(events, instrument_name="Keys")
    if mode.endswith("_bend"):
        offset = -0.05 if mode == "held_bend" else 0.05
        source.instruments[0].pitch_bends.append(pretty_midi.PitchBend(120, MISSING + offset))
    expected = len(events) + int(mode == "refine")
    with patch("basic_pitch.stems.load_stems_from_dir", return_value=({"piano": audio}, SR)), patch(
        "basic_pitch.stems.predict_from_audio", return_value=(output, source, events)
    ):
        predict_multitrack_and_save(
            ["test.wav"],
            tmp_path,
            save_midi=True,
            sonify_midi=False,
            save_notes=True,
            model_or_model_path=Mock(spec=Model),
            stems_dir=tmp_path,
            midi_tempo=120,
            review_riffs=mode == "review",
            refine_riffs=mode not in ("off", "review"),
        )
    saved = pretty_midi.PrettyMIDI(str(tmp_path / "test_basic_pitch.mid"))
    assert len(saved.instruments[0].notes) == expected
    assert len((tmp_path / "test_basic_pitch.csv").read_text().splitlines()) == expected + 1
    report = tmp_path / "test_riffs.json"
    if mode == "off":
        assert not report.exists()
    else:
        loop = json.loads(report.read_text())["piano_loop"]
        assert loop["track"] == "Keys"
        (check,) = loop["checks"]
        assert check["applied"] == (mode == "refine")
