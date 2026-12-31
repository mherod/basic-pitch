#!/usr/bin/env python
# encoding: utf-8
#
# Copyright 2022 Spotify AB
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import pathlib
from typing import Dict, List

import mido
import numpy as np
import pretty_midi
import pytest

from basic_pitch.constants import AUDIO_SAMPLE_RATE, FFT_HOP, N_FREQ_BINS_CONTOURS, N_FREQ_BINS_NOTES
from basic_pitch.note_creation import (
    apply_audio_velocity,
    apply_rms_gate,
    drop_overlapping_pitch_bends,
    filter_monophonic_notes,
    get_infered_onsets,
    get_pitch_bends,
    midi_pitch_to_contour_bin,
    note_events_to_midi,
)


def test_drop_overlapping_pitch_bends() -> None:
    # events are: (start, end, pitch, amplitude, pitch_bend)
    note_events_with_pitch_bends = [
        (0.0, 0.1, 60, 1.0, None),
        (2.0, 2.1, 62, 1.0, [0, 1, 2]),  # οverlaps w next
        (2.0, 2.1, 64, 1.0, [0, 1, 2]),  # overlaps w prev
        (1.0, 1.1, 65, 1.0, [0, 1, 2]),
        (1.1, 1.2, 67, 1.0, [0, 1, 2]),
        (3.0, 3.2, 69, 1.0, [0, 1, 2]),  # overlaps w next
        (3.1, 3.3, 71, 1.0, [0, 1, 2]),  # overlaps w prev
        (5.0, 5.1, 72, 1.0, [0, 1, 2]),  # overlaps w next
        (5.0, 5.2, 74, 1.0, [0, 1, 2]),  # overlaps w prev
        (4.0, 4.2, 76, 1.0, [0, 1, 2]),  # overlaps w next
        (4.1, 4.2, 77, 1.0, [0, 1, 2]),  # overlaps w prev
    ]
    expected = [
        (0.0, 0.1, 60, 1.0, None),
        (2.0, 2.1, 62, 1.0, None),  # overlaps w next
        (2.0, 2.1, 64, 1.0, None),  # overlaps w prev
        (1.0, 1.1, 65, 1.0, [0, 1, 2]),
        (1.1, 1.2, 67, 1.0, [0, 1, 2]),
        (3.0, 3.2, 69, 1.0, None),  # overlaps w next
        (3.1, 3.3, 71, 1.0, None),  # overlaps w prev
        (5.0, 5.1, 72, 1.0, None),  # overlaps w next
        (5.0, 5.2, 74, 1.0, None),  # overlaps w prev
        (4.0, 4.2, 76, 1.0, None),  # overlaps w next
        (4.1, 4.2, 77, 1.0, None),  # overlaps w prev
    ]
    result = drop_overlapping_pitch_bends(note_events_with_pitch_bends)
    assert sorted(result) == sorted(expected)


def test_get_infered_onsets_zero_input_no_nan() -> None:
    onsets = np.zeros((20, N_FREQ_BINS_NOTES), dtype=np.float32)
    frames = np.zeros((20, N_FREQ_BINS_NOTES), dtype=np.float32)
    result = get_infered_onsets(onsets, frames)
    assert not np.any(np.isnan(result))
    assert np.all(result == 0.0)


def test_apply_rms_gate_suppresses_silent_bleed() -> None:
    sr = AUDIO_SAMPLE_RATE
    # 1s quiet bleed (-60 dB) followed by 1s active sine tone
    t = np.linspace(0.0, 1.0, sr, endpoint=False, dtype=np.float32)
    quiet = (1e-3 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    loud = (0.5 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    audio = np.concatenate([quiet, loud])

    n_frames = int(audio.size // FFT_HOP)
    model_output = {
        "note": np.ones((n_frames, N_FREQ_BINS_NOTES), dtype=np.float32),
        "onset": np.ones((n_frames, N_FREQ_BINS_NOTES), dtype=np.float32),
        "contour": np.ones((n_frames, N_FREQ_BINS_CONTOURS), dtype=np.float32),
    }

    gated = apply_rms_gate(model_output, audio, rms_gate_db=-30.0)
    # First half (well before boundary) should be silenced; second half stays active
    assert np.all(gated["note"][: n_frames // 3] == 0.0)
    assert np.all(gated["onset"][: n_frames // 3] == 0.0)
    assert np.all(gated["note"][(2 * n_frames) // 3 :] == 1.0)
    # Original input dict should not be mutated
    assert np.all(model_output["note"] == 1.0)


def test_apply_audio_velocity_tracks_dynamics() -> None:
    sr = AUDIO_SAMPLE_RATE
    t = np.linspace(0.0, 1.0, sr, endpoint=False, dtype=np.float32)
    soft = (0.05 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    loud = (0.8 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    audio = np.concatenate([soft, loud])

    events = [
        (0.1, 0.8, 69, 0.6, None),
        (1.1, 1.8, 69, 0.6, None),
    ]
    scaled = apply_audio_velocity(events, audio, sample_rate=sr)
    assert scaled[1][3] > scaled[0][3]


def test_filter_monophonic_notes_suppresses_octave_and_trims() -> None:
    events = [
        (0.0, 1.0, 48, 0.9, [0, 0, 0, 0]),
        (0.0, 1.0, 60, 0.5, [0, 0, 0, 0]),  # octave ghost -> suppressed
        (0.5, 1.2, 50, 0.8, [0, 0, 0]),  # overlaps first note -> trims first note to 0.5
    ]
    cleaned = filter_monophonic_notes(events)
    assert len(cleaned) == 2
    assert cleaned[0][2] == 48
    assert cleaned[0][1] == 0.5
    assert cleaned[1][2] == 50
    assert cleaned[1][0] == 0.5


def test_smooth_pitch_bends_and_midi_rpn_reset() -> None:
    n_frames = 12
    contours = np.zeros((n_frames, N_FREQ_BINS_CONTOURS), dtype=np.float32)
    center = int(round(float(midi_pitch_to_contour_bin(60))))
    for t in range(n_frames):
        # Smooth peak near center + 1 bin, with a single-frame outlier spike at t=5
        peak = center + (10 if t == 5 else 1)
        contours[t, peak - 1] = 0.4
        contours[t, peak] = 1.0
        contours[t, peak + 1] = 0.6

    smoothed = get_pitch_bends(contours, [(0, n_frames, 60, 0.8)], smooth=True)
    bends = smoothed[0][4]
    assert bends is not None
    # Single-frame outlier at t=5 should be rejected by median filter
    assert max(abs(float(b) - 1.0) for b in bends) < 0.5

    pm = note_events_to_midi(
        [(0.0, 0.5, 60, 0.8, bends), (0.6, 1.0, 62, 0.8, None)],
        midi_tempo=136.0,
        instrument_program=53,
        instrument_name="Vocals",
        pitch_bend_range_semitones=6,
        reset_pitch_bends=True,
    )
    inst = pm.instruments[0]
    assert inst.program == 53
    assert inst.name == "Vocals"
    # Pitch bend reset to 0 at end of first note
    assert inst.pitch_bends[-1].pitch == 0
    assert inst.pitch_bends[-1].time == 0.5
    # Standard RPN 0,0 Pitch Bend Sensitivity = 6 semitones emitted
    cc_pairs = [(cc.number, cc.value) for cc in inst.control_changes]
    assert (101, 0) in cc_pairs
    assert (100, 0) in cc_pairs
    assert (6, 6) in cc_pairs


def _heard(midi: pretty_midi.PrettyMIDI, path: pathlib.Path) -> List[List[float]]:
    """Save the file and read it back as a synth does. List the pitches that each note holds, in semitones."""
    midi.write(str(path))
    selected, span, wheel = {100: 127, 101: 127}, 2, 0
    playing: Dict[int, List[float]] = {}
    heard: List[List[float]] = []
    for message in mido.MidiFile(path).tracks[1]:
        if message.time:
            for key, pitches in playing.items():
                pitch = round(key + wheel * span / 8192, 2)
                if pitches[-1:] != [pitch]:
                    pitches.append(pitch)
        if message.type == "pitchwheel":
            wheel = message.pitch
        elif message.type == "control_change" and message.control in selected:
            selected[message.control] = message.value
        elif message.type == "control_change" and message.control == 6 and set(selected.values()) == {0}:
            span = message.value
        elif message.type == "note_on" and message.velocity:
            playing[message.note] = []
            heard.append(playing[message.note])
        elif message.type in ("note_on", "note_off"):
            playing.pop(message.note, None)
    return heard


@pytest.mark.parametrize("tempo", [40.0, 86.0, 240.0])
@pytest.mark.parametrize("span", [1, 7, 14, 24])
def test_the_saved_file_keeps_the_pitch_wheel_range(tmp_path: pathlib.Path, span: int, tempo: float) -> None:
    # Bends are in thirds of a semitone. Slide up by half of the range, then almost all of it.
    slide = [0.0, 1.5 * span, 2.7 * span]
    events = [(0.5, 1.0, 40, 0.8, slide), (1.2, 1.5, 45, 0.8, None)]
    midi = note_events_to_midi(events, midi_tempo=tempo, pitch_bend_range_semitones=span, reset_pitch_bends=True)
    first, second = _heard(midi, tmp_path / "slide.mid")
    assert first == pytest.approx([40, 40 + 0.5 * span], abs=0.02)
    assert second == [45]
    controls = [m for m in mido.MidiFile(tmp_path / "slide.mid").tracks[1] if m.type == "control_change"]
    assert [(m.control, m.value) for m in controls] == [(101, 0), (100, 0), (6, span), (38, 0), (101, 127), (100, 127)]
    assert all(m.time == 1 for m in controls[1:])


@pytest.mark.parametrize("start", [0.0, 0.004])
def test_a_bent_note_at_the_start_waits_for_the_pitch_wheel_range(tmp_path: pathlib.Path, start: float) -> None:
    events = [(start, 0.6, 52, 0.8, [-36, -18, 0]), (0.7, 1.0, 40, 0.8, None)]
    midi = note_events_to_midi(events, midi_tempo=86, pitch_bend_range_semitones=14, reset_pitch_bends=True)
    slide, plain = _heard(midi, tmp_path / "start.mid")
    assert slide == pytest.approx([40, 46], abs=0.02) and plain == [40]
    assert midi.instruments[0].notes[0].start < 0.011 and midi.instruments[0].notes[0].end == 0.6


def test_a_plain_note_at_the_start_is_not_moved() -> None:
    events = [(0.0, 0.5, 52, 0.8, None), (0.6, 1.0, 40, 0.8, [0, 36])]
    midi = note_events_to_midi(events, midi_tempo=86, pitch_bend_range_semitones=14)
    assert midi.instruments[0].notes[0].start == 0


@pytest.mark.parametrize("span", [2, 14])
@pytest.mark.parametrize("bend", [-3, 3])
def test_a_bend_does_not_leak_into_the_next_note(tmp_path: pathlib.Path, bend: int, span: int) -> None:
    # Messages at one tick are sorted by value, so a sharp ending could replace the reset.
    events = [(0.5, 1.0, 60, 0.8, [bend] * 3), (1.0, 1.4, 62, 0.8, None), (1.4, 2.0, 64, 0.8, [-bend] * 3)]
    midi = note_events_to_midi(events, pitch_bend_range_semitones=span, reset_pitch_bends=True)
    assert _heard(midi, tmp_path / "next.mid") == [[60 + bend / 3], [62], [64 - bend / 3]]


def test_a_range_beyond_two_octaves_is_written_as_it_is_played(tmp_path: pathlib.Path) -> None:
    midi = note_events_to_midi([(0.5, 1.0, 40, 0.8, [36] * 3)], pitch_bend_range_semitones=48)
    assert _heard(midi, tmp_path / "wide.mid") == [[pytest.approx(52, abs=0.02)]]
