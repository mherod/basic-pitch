"""A mix-referenced gate must reject bleed without losing sparse instruments."""

from pathlib import Path
from typing import Dict

import numpy as np
import numpy.typing as npt
import pytest
from scipy.io import wavfile

from basic_pitch import ONNX_PRESENT, FilenameSuffix, build_icassp_2022_model_path
from basic_pitch.constants import AUDIO_SAMPLE_RATE
from basic_pitch.inference import Model
from basic_pitch.note_creation import apply_rms_gate
from basic_pitch.stems import predict_multitrack


def activations(frames: int) -> Dict[str, npt.NDArray[np.float32]]:
    return {key: np.ones((frames, 2), dtype=np.float32) for key in ("note", "onset", "contour")}


def test_bleed_cannot_set_its_own_floor() -> None:
    output = activations(100)
    bleed = np.full(22050, 0.0005, dtype=np.float32)
    original = bleed.copy()
    assert apply_rms_gate(output, bleed, -30)["note"].all()
    assert not apply_rms_gate(output, bleed, None, minimum_rms=0.003)["note"].any()
    gated = apply_rms_gate(output, bleed, -30, minimum_rms=0.003)
    for name in ("note", "onset"):
        assert not gated[name].any()
    assert gated["contour"].all()
    for values in output.values():
        assert values.all()
    np.testing.assert_array_equal(bleed, original)


def test_sparse_attack_survives_silent_reference() -> None:
    output = activations(101)
    # With a hop equal to the RMS window only frame 50 has energy.
    audio = np.zeros(100 * 2048, dtype=np.float32)
    audio[50 * 2048 - 1024 : 50 * 2048 + 1024] = 0.02
    for floor in (None, 0.0):
        legacy = apply_rms_gate(output, audio, -30, hop_length=2048, minimum_rms=floor)
        assert not legacy["note"].any()
    gated = apply_rms_gate(output, audio, -30, hop_length=2048, minimum_rms=0.003)
    for name in ("note", "onset"):
        np.testing.assert_array_equal(np.flatnonzero(gated[name][:, 0]), np.arange(48, 53))


def test_stricter_threshold_wins_before_padding() -> None:
    output = activations(11)
    audio = np.full(10 * 2048, 0.02, dtype=np.float32)
    audio[5 * 2048 - 1024 : 5 * 2048 + 1024] = 0.5
    for relative, minimum in ((-20, 0.001), (-40, 0.05)):
        gated = apply_rms_gate(output, audio, relative, hop_length=2048, dilate_frames=1, minimum_rms=minimum)
        np.testing.assert_array_equal(np.flatnonzero(gated["note"][:, 0]), [4, 5, 6])


@pytest.mark.parametrize("floor", [-1.0, float("nan"), float("inf")])
def test_invalid_minimum_rms(floor: float) -> None:
    with pytest.raises(ValueError, match="minimum_rms"):
        apply_rms_gate(activations(2), np.ones(2048), -30, minimum_rms=floor)


@pytest.mark.skipif(not ONNX_PRESENT, reason="Needs the ONNX extra")
def test_multitrack_rejects_bleed_at_different_master_gains(tmp_path: Path) -> None:
    model = Model(build_icassp_2022_model_path(FilenameSuffix.onnx))
    time = np.arange(AUDIO_SAMPLE_RATE) / AUDIO_SAMPLE_RATE
    mix = tmp_path / "guitar.wav"
    for gain in (0.5, 0.05):
        lead = (gain * np.sin(2 * np.pi * 440 * time)).astype(np.float32)
        quiet = (gain * 0.02 * np.sin(2 * np.pi * 220 * time)).astype(np.float32)
        wavfile.write(mix, AUDIO_SAMPLE_RATE, lead)
        wavfile.write(tmp_path / "other.wav", AUDIO_SAMPLE_RATE, quiet)
        wavfile.write(tmp_path / "piano.wav", AUDIO_SAMPLE_RATE, lead * 0.001)

        parts, midi = predict_multitrack(mix, model, stems_dir=tmp_path, midi_tempo=120)
        assert not parts["piano"].note_events
        assert {inst.name for inst in midi.instruments} == {"Guitar", "Other"}
        for part, pitch in (("guitar", 69), ("other", 57)):
            assert any(n.pitch == pitch and n.start < 0.5 < n.end for n in parts[part].instrument.notes)

    # The decoder normalizes even the faint copy into a playable note without the shared floor.
    legacy, _ = predict_multitrack(mix, model, stems_dir=tmp_path, midi_tempo=120, stem_floor_db=None)
    assert any(n.pitch == 69 and n.start < 0.5 < n.end for n in legacy["piano"].instrument.notes)
