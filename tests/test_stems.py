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
import tempfile

import numpy as np
import pretty_midi
import pytest
from scipy.io import wavfile
import soundfile as sf

from basic_pitch import ICASSP_2022_MODEL_PATH
from basic_pitch.drums import (
    DRUM_SAMPLE_RATE,
    GM_CLAP,
    GM_CLOSED_HIHAT,
    GM_KICK,
    GM_SNARE,
    transcribe_drums_audio,
)
from basic_pitch.inference import estimate_tempo
from basic_pitch.stems import (
    StemTranscriptionResult,
    load_stems_from_dir,
    merge_stem_instruments,
    predict_multitrack,
)

RESOURCES_PATH = pathlib.Path(__file__).parent / "resources"


def _synthesize_drum_pattern(duration_s: float = 4.0, sr: int = DRUM_SAMPLE_RATE) -> np.ndarray:
    """Create a synthetic kick / clap / hi-hat drum track at 120 BPM."""
    rng = np.random.default_rng(42)
    y = np.zeros(int(duration_s * sr), dtype=np.float32)

    def _add_hit(start_s: float, sig: np.ndarray) -> None:
        idx = int(round(start_s * sr))
        end = min(y.size, idx + sig.size)
        if end > idx:
            y[idx:end] += sig[: end - idx]

    # Kick: 65 Hz exponential-decay thump every 0.5s (120 BPM)
    t_k = np.linspace(0.0, 0.14, int(0.14 * sr), endpoint=False)
    kick_sig = (0.9 * np.sin(2.0 * np.pi * (65.0 + 40.0 * np.exp(-35.0 * t_k)) * t_k) * np.exp(-22.0 * t_k)).astype(
        np.float32
    )
    for beat in np.arange(0.25, duration_s - 0.25, 0.5):
        _add_hit(float(beat), kick_sig)

    # Clap/snare: band-limited noise burst around 1500 Hz on beats 2 & 4
    t_s = np.linspace(0.0, 0.09, int(0.09 * sr), endpoint=False)
    clap_sig = (
        0.55 * np.sin(2.0 * np.pi * 1500.0 * t_s) * rng.normal(0.0, 1.0, t_s.size) * np.exp(-35.0 * t_s)
    ).astype(np.float32)
    for beat in np.arange(0.75, duration_s - 0.25, 1.0):
        _add_hit(float(beat), clap_sig)

    # Closed hi-hat: crisp 8 kHz noise burst every 0.25s
    t_h = np.linspace(0.0, 0.04, int(0.04 * sr), endpoint=False)
    hat_sig = (0.35 * np.sin(2.0 * np.pi * 8000.0 * t_h) * rng.normal(0.0, 1.0, t_h.size) * np.exp(-70.0 * t_h)).astype(
        np.float32
    )
    for step in np.arange(0.25, duration_s - 0.15, 0.25):
        _add_hit(float(step), hat_sig)

    return np.clip(y, -1.0, 1.0)


def test_transcribe_drums_audio_silence() -> None:
    silence = np.zeros(DRUM_SAMPLE_RATE * 2, dtype=np.float32)
    inst = transcribe_drums_audio(silence, sample_rate=DRUM_SAMPLE_RATE)
    assert inst.is_drum is True
    assert inst.name == "Drums"
    assert len(inst.notes) == 0


def test_transcribe_drums_audio_detects_multiband_hits() -> None:
    drums_wave = _synthesize_drum_pattern()
    inst = transcribe_drums_audio(drums_wave, sample_rate=DRUM_SAMPLE_RATE)
    pitches = {n.pitch for n in inst.notes}
    assert inst.is_drum is True
    assert GM_KICK in pitches
    assert (GM_SNARE in pitches) or (GM_CLAP in pitches)
    assert GM_CLOSED_HIHAT in pitches
    assert all(1 <= n.velocity <= 127 for n in inst.notes)


def test_estimate_tempo_fallback_and_click() -> None:
    silence = np.zeros(DRUM_SAMPLE_RATE * 2, dtype=np.float32)
    assert estimate_tempo(silence, DRUM_SAMPLE_RATE) == 120.0

    drums_wave = _synthesize_drum_pattern(duration_s=8.0)
    bpm = estimate_tempo(drums_wave, DRUM_SAMPLE_RATE)
    assert 100.0 <= bpm <= 140.0


def test_merge_stem_instruments_ordering_and_non_empty() -> None:
    drums_inst = pretty_midi.Instrument(program=0, is_drum=True, name="Drums")
    drums_inst.notes.append(pretty_midi.Note(100, GM_KICK, 0.0, 0.1))
    vocals_inst = pretty_midi.Instrument(program=53, is_drum=False, name="Vocals")
    vocals_inst.notes.append(pretty_midi.Note(90, 64, 0.5, 1.0))
    empty_bass = pretty_midi.Instrument(program=38, is_drum=False, name="Bass")

    merged = merge_stem_instruments(
        [
            StemTranscriptionResult("drums", drums_inst, []),
            StemTranscriptionResult("bass", empty_bass, []),
            StemTranscriptionResult("vocals", vocals_inst, []),
        ],
        midi_tempo=136.0,
    )
    assert [inst.name for inst in merged.instruments] == ["Vocals", "Drums"]
    assert merged.instruments[1].is_drum is True


def test_saved_stems_can_be_wav_or_flac(tmp_path: pathlib.Path) -> None:
    tone = 0.5 * np.sin(np.arange(4410) / 10)
    sf.write(str(tmp_path / "bass.wav"), tone, 44100)
    sf.write(str(tmp_path / "Guitar.flac"), np.stack([tone, tone], axis=1), 44100)
    (tmp_path / "notes.txt").write_text("not a stem")
    stems, rate = load_stems_from_dir(tmp_path, 44100)
    assert rate == 44100 and set(stems) == {"bass", "guitar"}
    assert np.allclose(stems["guitar"], stems["bass"], atol=1e-3)
    sf.write(str(tmp_path / "bass.flac"), tone, 44100)
    with pytest.raises(ValueError, match="Two files hold the bass stem"):
        load_stems_from_dir(tmp_path)


def test_predict_multitrack_from_preseparated_stems_dir() -> None:
    test_vocal_path = RESOURCES_PATH / "vocadito_10.wav"
    with tempfile.TemporaryDirectory() as tmpdir:
        stems_dir = pathlib.Path(tmpdir)
        # Copy vocals stem and create a synthetic drums stem
        (stems_dir / "vocals.wav").write_bytes(test_vocal_path.read_bytes())
        drums_wave = _synthesize_drum_pattern(duration_s=4.0)
        wavfile.write(stems_dir / "drums.wav", DRUM_SAMPLE_RATE, (drums_wave * 32767).astype(np.int16))

        loaded, _ = load_stems_from_dir(stems_dir)
        assert set(loaded.keys()) == {"vocals", "drums"}

        results, merged_midi = predict_multitrack(
            test_vocal_path,
            model_or_model_path=ICASSP_2022_MODEL_PATH,
            stems_dir=stems_dir,
            midi_tempo=128.0,
            auto_tempo=False,
        )
        assert set(results.keys()) == {"vocals", "drums"}
        assert len(merged_midi.instruments) == 2
        assert [inst.name for inst in merged_midi.instruments] == ["Vocals", "Drums"]
        assert len(merged_midi.instruments[0].notes) > 0
        assert len(merged_midi.instruments[1].notes) > 0
        assert merged_midi.instruments[1].is_drum is True
