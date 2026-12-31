"""Check the performance drum pass without recording-specific fixtures."""

from typing import Tuple

import numpy as np
import pretty_midi
import pytest

from basic_pitch.performance_drums import perform_drums, refine_tempo, trim_drum_tails


def _loop(rate: int, tempo: float, single_voice: bool = False) -> Tuple[pretty_midi.Instrument, np.ndarray]:
    part = pretty_midi.Instrument(0, is_drum=True, name="Kit")
    audio = np.zeros(23 * rate, dtype=np.float32)
    t = np.arange(round(0.085 * rate)) / rate
    kick = (np.sin(2 * np.pi * 70 * t) + 0.52 * np.sin(2 * np.pi * 280 * t)) * np.exp(-30 * t)
    drum = np.sin(2 * np.pi * 580 * t) * np.exp(-42 * t)
    snap = np.random.default_rng(12).normal(size=len(t)) * 0.15
    snare = (np.sin(2 * np.pi * 310 * t) + snap) * np.exp(-50 * t)
    for i in range(36):
        time = 0.177 + 60 * i / tempo
        index = round(time * rate)
        sound = kick if single_voice else (kick, drum, snare)[i % 3]
        audio[index : index + len(t)] = sound
        if not single_voice and i % 3 == 2:
            offset = round((time + 0.065) * rate)
            audio[offset : offset + len(t)] += snare
        for pitch in (36, 38, 42):
            start = time + (0.047 if pitch == 36 and sound is kick else 0)
            part.notes.append(pretty_midi.Note(95, pitch, start, start + 0.080))
    return part, audio


@pytest.mark.parametrize("rate", [22050, 44100])
@pytest.mark.parametrize("tempo", [112.0, 146.4])
def test_lock_nearby_grid(rate: int, tempo: float) -> None:
    _, audio = _loop(rate, tempo, single_voice=True)
    assert refine_tempo(audio, rate, tempo * 1.017) == pytest.approx(tempo, abs=0.025)


@pytest.mark.parametrize("rate", [22050, 44100])
def test_revoice_attacks_and_resolve_late_kicks(rate: int) -> None:
    source, audio = _loop(rate, 120)
    source.notes.append(pretty_midi.Note(76, 46, 1.48, 1.59))
    before = repr(source.notes)
    result = perform_drums(source, audio, rate, 120)
    assert result is not source and result.is_drum and result.name == source.name
    assert repr(source.notes) == before
    assert [n.start for n in result.notes if n.pitch == 46] == [1.48]
    assert [n.start for n in result.notes if n.pitch == 36] == pytest.approx(
        [0.177 + 1.5 * i for i in range(12)], abs=0.010
    )
    assert sum(n.pitch == 62 for n in result.notes) == 12
    assert sum(n.pitch == 38 for n in result.notes) == 24
    assert all(n.start < n.end and 0 < n.velocity <= 127 for n in result.notes)


def test_leave_unconfirmed_or_single_sample_material_alone() -> None:
    source, audio = _loop(22050, 120, single_voice=True)
    assert perform_drums(source, audio, 22050, 120) is source
    for weak in (np.zeros_like(audio), audio[:22050], np.random.default_rng(4).normal(size=len(audio))):
        assert refine_tempo(weak, 22050, 121) == 121
        assert perform_drums(source, weak, 22050, 120) is source
    source, audio = _loop(22050, 120)
    assert perform_drums(source, audio, 22050, 115) is source
    source.notes = [n for n in source.notes if n.pitch == 38]
    assert perform_drums(source, audio, 22050, 120) is source


def test_recover_only_audible_strokes_in_a_build() -> None:
    rate = 22050
    source, audio = _loop(rate, 120)
    time = np.arange(round(0.080 * rate)) / rate
    snare = np.exp(-40 * time) * (np.sin(2 * np.pi * 300 * time) + 0.24 * np.sin(2 * np.pi * 3500 * time))
    first = 19.177
    for slot in (0, 1, 2, 4):
        start = first + slot * 0.125
        pos = round(start * rate)
        audio[pos : pos + len(time)] = (1 if slot in (0, 4) else 0.4) * snare
    for slot, pitch in [(0, 38), (1, 42), (3, 42), (4, 38)]:
        start = first + slot * 0.125
        source.notes.append(pretty_midi.Note(82, pitch, start, start + 0.06))
    result = perform_drums(source, audio, rate, 120)
    assert [n.start for n in result.notes if n.start >= first - 0.03 and n.pitch == 38] == pytest.approx(
        [first + slot * 0.125 for slot in (0, 1, 2, 4)], abs=0.010
    )
    assert [n.start for n in result.notes if n.start >= first - 0.03 and n.pitch == 42] == [first + 0.375]
    for pitch in {n.pitch for n in result.notes}:
        strokes = [n for n in result.notes if n.pitch == pitch]
        assert all(a.end <= b.start for a, b in zip(strokes, strokes[1:]))


def test_trim_overlapping_hats_preserves_other_keys_and_input() -> None:
    part = pretty_midi.Instrument(0, is_drum=True)
    part.notes = [
        pretty_midi.Note(70, 46, 0.20, 0.47),
        pretty_midi.Note(80, 42, 0.15, 0.24),
        pretty_midi.Note(70, 46, 0.10, 0.31),
    ]
    result = trim_drum_tails(part)
    assert [n.end for n in result.notes] == [0.47, 0.24, 0.20]
    assert part.notes[2].end == 0.31
    assert trim_drum_tails(result) is result
    part.is_drum = False
    assert trim_drum_tails(part) is part


@pytest.mark.parametrize("noise_decay", [16.0, 125.0])
def test_snare_rattle_distinguishes_resonant_snares_from_pitched_percussion(noise_decay: float) -> None:
    rate = 22050
    source, audio = _loop(rate, 120)
    t = np.arange(round(0.085 * rate)) / rate
    tone = np.sin(2 * np.pi * 185 * t) * np.exp(-28 * t)
    noise = np.random.default_rng(22).normal(size=len(t))
    # Equally bright attacks with different decays. Include one opposite
    # example so an isolated open hat cannot switch the whole part.
    for i in range(12):
        start = round((0.677 + 1.5 * i) * rate)
        decay = (125.0 if noise_decay < 30 else 16.0) if i == 0 else noise_decay
        audio[start : start + len(t)] = tone + 0.27 * noise * np.exp(-decay * t)
    result = perform_drums(source, audio, rate, 120)
    for i in range(1, 12):
        pitches = sorted(n.pitch for n in result.notes if abs(n.start - (0.677 + 1.5 * i)) < 0.02)
        assert pitches == ([38] if noise_decay < 30 else [48, 56])
