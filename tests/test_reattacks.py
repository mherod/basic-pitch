"""Protect audible pulses, bends, and the original note boundaries."""

from pathlib import Path
from typing import List, Optional, Tuple
from unittest.mock import Mock, patch

import numpy as np
import pytest
from scipy.io import wavfile

from basic_pitch.constants import AUDIO_SAMPLE_RATE as SR
from basic_pitch.inference import Model
from basic_pitch.note_creation import NoteEvent, note_events_to_midi
from basic_pitch.reattacks import check_drum_tempo, join_reattacks
from basic_pitch.stems import predict_multitrack


def _pulse(bpm: float = 100, sr: int = SR, phase: float = 0.037) -> Tuple[np.ndarray, List[NoteEvent]]:
    """One phase reversal per sixteenth. The middle of a pulse has no attack."""
    time = np.arange(3 * sr) / sr
    period = 15 / bpm
    origin = 1 + phase
    audio = 0.4 * np.sin(2 * np.pi * 110 * time) * (-1.0) ** np.floor((time - origin) / period)
    cut = origin + period / 2
    # Reverse the decoder order and insert an overlapping note on another key.
    events: List[NoteEvent] = [
        (cut, origin + period, 45, 0.75, [1, 0]),
        (origin + 0.01, cut - 0.01, 58, 0.9, None),
        (origin, cut, 45, 0.7, [0, 1]),
    ]
    return audio.astype(np.float32), events


@pytest.mark.parametrize("bpm,sr,phase", [(98, SR, 0.01), (120, 44100, 0.092), (80, SR, 0.17), (99, SR, 0.910832447)])
def test_merge_only_the_split_pair(bpm: float, sr: int, phase: float) -> None:
    audio, events = _pulse(bpm, sr, phase)
    inst = note_events_to_midi(events, reset_pitch_bends=True, pitch_bend_range_semitones=6).instruments[0]
    bends = [(b.time, b.pitch) for b in inst.pitch_bends]
    controls = list(inst.control_changes)
    joined = join_reattacks(events, inst, audio, sr, bpm)
    assert joined == [events[1], (events[2][0], events[0][1], 45, 0.7, [0, 1, 1, 0])]
    assert len(inst.notes) == 2
    assert inst.notes[0].velocity == round(0.7 * 127)
    assert inst.notes[0].start == events[2][0] and inst.notes[0].end == events[0][1]
    assert bends and [(b.time, b.pitch) for b in inst.pitch_bends] == bends
    assert controls and inst.control_changes == controls
    assert events[2][4] == [0, 1]


@pytest.mark.parametrize(
    "case", ["silence", "sustain", "gap", "overlap", "phase", "accent", "velocity", "drum", "short"]
)
def test_abstain_on_uncertain_or_real_attacks(case: str) -> None:
    audio, events = _pulse()
    start, end, pitch, amp, bends = events[0]
    if case == "silence":
        audio.fill(0)
    elif case == "sustain":
        audio = 0.4 * np.sin(2 * np.pi * 110 * np.arange(3 * SR) / SR)
    elif case in ("gap", "overlap"):
        events[0] = (start + (0.005 if case == "gap" else -0.005), end, pitch, amp, bends)
    elif case in ("phase", "accent"):
        audio[round(start * SR) :] *= -1 if case == "phase" else 0.4
    elif case == "velocity":
        events[0] = (start, end, pitch, 0.35, bends)
    elif case == "short":
        audio = audio[: round(end * SR)]
    inst = note_events_to_midi(events).instruments[0]
    inst.is_drum = case == "drum"
    original = [(n.start, n.end) for n in inst.notes]
    assert join_reattacks(events, inst, audio, SR, 100) == events
    assert [(n.start, n.end) for n in inst.notes] == original


def _drums() -> np.ndarray:
    audio = np.zeros(SR * 15, dtype=np.float32)
    for start in np.arange(0.1, 14.9, 0.6):
        i = round(start * SR)
        audio[i : i + 512] = np.hanning(512)
    return audio


def test_tempo_check_requires_repeating_drum_evidence() -> None:
    drum = _drums()
    assert check_drum_tempo(drum, SR, 133) == pytest.approx(100, abs=0.15)
    for audio in (drum[:SR], np.zeros_like(drum), np.random.default_rng(2).normal(size=len(drum))):
        assert check_drum_tempo(audio, SR, 133) == 133
    for bpm in (100, 200):
        assert check_drum_tempo(drum, SR, bpm) == bpm


@pytest.mark.parametrize("explicit,enabled,expected", [(None, True, 100), (None, False, 133), (133, True, 133)])
def test_tempo_and_join_controls(tmp_path: Path, explicit: Optional[float], enabled: bool, expected: float) -> None:
    audio, events = _pulse()
    wavfile.write(tmp_path / "guitar.wav", SR, audio)
    wavfile.write(tmp_path / "drums.wav", SR, _drums())
    with patch("basic_pitch.stems.estimate_tempo", return_value=133), patch(
        "basic_pitch.stems.predict_from_audio", return_value=({}, note_events_to_midi(events), events)
    ):
        parts, midi = predict_multitrack(
            tmp_path / "guitar.wav",
            model_or_model_path=Mock(spec=Model),
            stems_dir=tmp_path,
            include_drums=False,
            midi_tempo=explicit,
            refine_reattacks=enabled,
        )
    assert midi.get_tempo_changes()[1][0] == pytest.approx(expected, abs=0.15)
    assert len(midi.instruments[0].notes) == len(parts["guitar"].note_events) == (2 if expected == 100 else 3)
