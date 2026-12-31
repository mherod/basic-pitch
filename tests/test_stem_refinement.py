"""Synthetic pitch and articulation regressions for the stem transcription path."""

from pathlib import Path
from typing import List

import numpy as np
import pytest
from scipy.io import wavfile

from basic_pitch import ONNX_PRESENT, FilenameSuffix, build_icassp_2022_model_path
from basic_pitch.constants import AUDIO_SAMPLE_RATE, N_FREQ_BINS_CONTOURS
from basic_pitch.note_creation import NoteEvent, get_pitch_bends, refine_monophonic_line
from basic_pitch.stems import predict_multitrack


def tone(hz: float, seconds: float = 0.3) -> np.ndarray:
    time = np.arange(round(seconds * AUDIO_SAMPLE_RATE)) / AUDIO_SAMPLE_RATE
    return (0.5 * np.sin(2 * np.pi * hz * time)).astype(np.float32)


@pytest.mark.parametrize("pitch", [21, 60, 108])
@pytest.mark.parametrize("smooth", [False, True])
def test_three_bin_groups_and_gated_frames(pitch: int, smooth: bool) -> None:
    contours = np.zeros((24, N_FREQ_BINS_CONTOURS), dtype=np.float32)
    for i in range(3):
        contours[6 * i : 6 * i + 6, 3 * (pitch - 21) + i] = 1
    bends = get_pitch_bends(contours, [(0, 24, pitch, 0.9)], smooth=smooth, contour_bin_offset=1)[0][4]
    assert bends is not None
    np.testing.assert_allclose([bends[i] for i in (2, 8, 14, 20)], [-1, 0, 1, 0])


def test_legacy_contours_keep_their_reference() -> None:
    contours = np.zeros((5, N_FREQ_BINS_CONTOURS), dtype=np.float32)
    contours[:, 3 * (60 - 21)] = 1
    assert get_pitch_bends(contours, [(0, 5, 60, 0.9)])[0][4] == [0] * 5


@pytest.mark.skipif(not ONNX_PRESENT, reason="Needs the ONNX extra")
def test_stem_bends_follow_known_frequencies(tmp_path: Path) -> None:
    # Feed the actual model: centring both the test input and decoder with
    # the same helper would let the original one-bin bias go unnoticed.
    offsets = [-33, 0, 33]
    audio = np.concatenate([tone(440 * 2 ** (cents / 1200), 1.3) for cents in offsets])
    wavfile.write(tmp_path / "vocals.wav", AUDIO_SAMPLE_RATE, audio)
    _, midi = predict_multitrack(
        tmp_path / "vocals.wav",
        model_or_model_path=build_icassp_2022_model_path(FilenameSuffix.onnx),
        stems_dir=tmp_path,
        midi_tempo=120,
    )
    inst = midi.instruments[0]
    for i, cents in enumerate(offsets):
        start = 1.3 * i
        assert any(n.pitch == 69 and n.start < start + 0.7 < n.end for n in inst.notes)
        measured = [p.pitch * 200 / 8192 for p in inst.pitch_bends if start + 0.3 < p.time < start + 1.0]
        assert measured and np.median(measured) == pytest.approx(cents, abs=8)


def test_harmonic_blip_needs_waveform_evidence() -> None:
    notes: List[NoteEvent] = [(0, 0.1, 57, 0.7, None), (0.1, 0.2, 81, 0.9, [1]), (0.2, 0.3, 57, 0.8, None)]
    sustained = tone(220)
    result = refine_monophonic_line(notes, sustained)
    assert result == [(0, 0.3, 57, 0.9, None)]
    real_jump = np.concatenate([tone(220, 0.1), tone(880, 0.1), tone(220, 0.1)])
    assert refine_monophonic_line(notes, real_jump) == notes
    assert refine_monophonic_line(notes, np.zeros_like(sustained)) == notes
    assert notes[1][2] == 81


def test_consecutive_harmonics_require_independent_support() -> None:
    notes: List[NoteEvent] = [
        (0, 0.1, 57, 0.8, None),
        (0.1, 0.2, 88, 0.7, None),
        (0.2, 0.3, 64, 0.7, None),
        (0.3, 0.4, 57, 0.8, None),
    ]
    assert refine_monophonic_line(notes, tone(220, 0.4)) == [(0, 0.4, 57, 0.8, None)]
    changed = np.concatenate([tone(220, 0.2), tone(330, 0.1), tone(220, 0.1)])
    assert [n[2] for n in refine_monophonic_line(notes, changed)] == [57, 64, 57]


def test_gapless_sustain_preserves_bends_and_distinct_attacks() -> None:
    notes: List[NoteEvent] = [(0, 0.1, 69, 0.8, [0, 1]), (0.1, 0.2, 69, 0.7, [2, 1])]
    signal = tone(440, 0.2)
    assert refine_monophonic_line(notes, signal) == [(0, 0.2, 69, 0.8, [0, 1, 2, 1])]
    for scale in (0.2, -1.0):
        attack = signal.copy()
        attack[len(attack) // 2 :] *= scale
        assert refine_monophonic_line(notes, attack) == notes
    separated = [notes[0], (0.11, 0.2, 69, 0.7, [2, 1])]
    assert refine_monophonic_line(separated, signal) == separated
