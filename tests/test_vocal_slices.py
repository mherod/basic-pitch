"""Recorded vocals must survive a MIDI round trip and actually follow note triggers."""

import json
from pathlib import Path
import shutil

import numpy as np
import pretty_midi
import pytest

from basic_pitch import soundfont as sf2
from basic_pitch.performance_file import write_midi
from basic_pitch.performance_render import play_tracks
from basic_pitch.performance_sounds import build_source_sounds
from basic_pitch.performance_stems import StemReference
from basic_pitch.tempo_map import Section, set_tempo_map
from basic_pitch.vocal_slices import sample_voice
from performance_synth import line, song


def _stereo(rate: int, duration: float) -> np.ndarray:
    time = np.arange(round(duration * rate)) / rate
    return np.column_stack((0.7 * np.sin(2 * np.pi * 380 * time), 0.23 * np.sin(2 * np.pi * 710 * time)))


def test_repeated_notes_trigger_their_own_stereo_sound_on_the_file_clock(tmp_path: Path) -> None:
    rate = 24000
    part = line("Singer", [(63, 0.1 + i * 0.06, 0.16 + i * 0.06) for i in range(165)])
    part.pitch_bends = [pretty_midi.PitchBend(1200, 0.2)]
    part.control_changes = [pretty_midi.ControlChange(11, 42, 0), pretty_midi.ControlChange(68, 127, 0)]
    other = line("Other", [(50, 1, 2)], part.program)
    midi = song(part, other)
    set_tempo_map(midi, [Section(0, 0, 120), Section(10, 5, 98)])
    stereo = _stereo(rate, 10.2)
    stereo *= np.linspace(0.12, 1.0, len(stereo))[:, None]
    original = stereo.copy()
    item = StemReference("vocals", stereo[::2, 0], rate // 2, ("Singer",), ("Singer",), sung=True)
    bank = tmp_path / "bank.sf2"
    sampled, report = build_source_sounds(midi, [item], bank, recording=lambda ref: (stereo, rate))
    assert sampled is not None and bank.is_file()
    mapping = json.loads(json.dumps(report, allow_nan=False))["vocals"]["slices"]
    assert mapping["channels"] == 2 and mapping["sample_rate"] == rate
    assert mapping["samples"] == len(part.notes)
    assert np.array_equal(stereo, original)
    assert len(part.pitch_bends) == 1 and all(n.pitch == 63 and n.velocity == 100 for n in part.notes)
    score = tmp_path / "bank.mid"
    assert not write_midi(sampled, score)["problems"]
    saved = pretty_midi.PrettyMIDI(str(score))
    voice, unchanged = saved.instruments
    assert voice.name == part.name and voice.program != other.program == unchanged.program
    assert not voice.pitch_bends and {c.number for c in voice.control_changes} == {7, 11, 91, 93}
    assert saved.get_tempo_changes()[1] == pytest.approx([120, 98], abs=0.01)
    triggers = sorted(voice.notes, key=lambda n: n.start)
    assert len({(n.pitch, n.velocity) for n in triggers}) == len(part.notes)
    assert {n.pitch for n in triggers} != {63} and all((n.pitch - 63) % 12 == 0 for n in triggers)
    assert min(n.velocity for n in triggers) >= 70
    for n, event in zip(triggers, mapping["events"]):
        assert n.pitch == event["key"] and n.velocity == event["velocity"]
        assert saved.time_to_tick(n.start) == event["start_tick"]
        assert saved.time_to_tick(n.end) == event["end_tick"]
        assert abs(n.start - event["original_start"]) < 0.03 or n.start == 0
    assert all(a.end <= b.start for a, b in zip(triggers, triggers[1:]))


def test_samples_keep_their_native_pitch_stereo_placement_and_relative_levels() -> None:
    rate = 16000
    audio = _stereo(rate, 5)
    audio[: rate * 2] *= 0.11
    part = line("Singer", [(60, 0.2 + 0.1 * i, 0.3 + 0.1 * i) for i in range(43)])
    voice, preset, info = sample_voice(song(part), part, audio, rate, 85)
    assert len(preset.zones) == 2 * len(voice.notes)
    for note in voice.notes:
        left, right = [z for z in preset.zones if z.root == note.pitch and z.velocities == (note.velocity,) * 2]
        assert [z.generators[sf2.PAN] for z in (left, right)] == [-500, 500]
        for zone in (left, right):
            assert zone.keys == (note.pitch, note.pitch) and zone.rate == rate
            assert zone.loop == (0, 0) and not zone.fader and np.max(np.abs(zone.samples)) <= 0.951
            assert zone.samples[0] == zone.samples[-1] == 0
        played = np.column_stack((left.samples, right.samples)) * (note.velocity / 127) ** 2 / info["gain"]
        start = round(note.start * rate)
        assert played[100:-100] == pytest.approx(audio[start + 100 : start + len(played) - 100], abs=1e-6)


@pytest.mark.skipif(not shutil.which("fluidsynth"), reason="Needs FluidSynth")
def test_muting_a_trigger_removes_only_that_word_and_rests_stay_quiet(tmp_path: Path) -> None:
    rate = 24000
    part = line("Lead", [(64, 0.35, 0.85), (64, 0.85, 1.35), (67, 3.8, 4.4)])
    audio = _stereo(rate, 5)
    midi = song(part)
    item = StemReference("vocals", audio.mean(axis=1), rate, (), ("Lead",), sung=True)
    bank = tmp_path / "source-sounds.sf2"
    result, report = build_source_sounds(midi, [item], bank)
    assert result is not None and report["vocals"]["slices"]["channels"] == 1
    voice = result.instruments[0]
    full = play_tracks(result, [voice], rate, [bank])
    del voice.notes[1]
    muted = play_tracks(result, [voice], rate, [bank])
    for at in (0.2, 0.6, 1.1, 4.0):
        window = slice(round(at * rate), round((at + 0.1) * rate))
        assert np.max(np.abs(full[window])) > 0.05
        if at == 1.1:
            assert np.max(np.abs(muted[window])) < 1e-4
        else:
            assert np.allclose(muted[window], full[window], atol=1e-4)
    assert np.max(np.abs(full[2 * rate : 3 * rate])) < 1e-4


def test_short_notes_and_coincident_attacks_do_not_stack_the_recording(tmp_path: Path) -> None:
    part = line("Singer", [(62, 0.2, 0.22), (60, 0.0, 0.01), (65, 0.0, 0.02), (66, 0.001, 0.01), (70, 1, 2)])
    midi = song(part)
    voice, preset, _ = sample_voice(midi, part, _stereo(16000, 0.21), 16000, 52)
    assert len(voice.notes) == 3 and all(n.end > n.start for n in voice.notes)
    assert len(part.notes) == 5
    sf2.write_soundfont(tmp_path / "short.sf2", "Test", [preset])
    assert not write_midi(song(voice), tmp_path / "short.mid")["problems"]


def test_a_pitch_gap_preserves_a_breathy_phrase_but_leaves_a_real_rest() -> None:
    rate = 16000
    part = line("Singer", [(62, 0.2, 0.6), (65, 1.8, 2.2), (65, 3.4, 3.8)])
    audio = _stereo(rate, 4)
    audio[round(0.6 * rate) : round(1.8 * rate)] *= 0.13
    audio[round(2.7 * rate) : round(3.1 * rate)] = 0
    voice, _, _ = sample_voice(song(part), part, audio, rate, 53)
    first, second, third = voice.notes
    assert second.start <= first.end <= second.start + 0.006
    assert 2.7 <= second.end < 2.9 and 3.0 < third.start <= 3.1


def test_a_crowded_bank_can_keep_the_vocal_attacks_in_mono(tmp_path: Path) -> None:
    rate = 16000
    part = line("Singer", [(60, 0.1, 0.4), (64, 0.4, 0.7)])
    audio = _stereo(rate, 1.0)
    # A plain zone uses four entries. Leave 15 free, enough for two mono captures.
    zone = sf2.Zone(np.zeros(64), rate, 60, (60, 60))
    bank = [sf2.Preset("Other", 0, 20, [zone] * 16380)]
    assert sf2.remaining_generators(bank) == 15
    voice, preset, report = sample_voice(song(part), part, audio, rate, 53, bank)
    assert report["channels"] == 1 and len(voice.notes) == len(preset.zones) == 2
    assert sf2.remaining_generators([*bank, preset]) == 3
    with pytest.raises(ValueError, match="Too many vocal attacks"):
        sample_voice(song(part), part, audio, rate, 53, [*bank, preset])
    with pytest.raises(ValueError, match="Too many instrument generators"):
        sf2.write_soundfont(tmp_path / "too-big.sf2", "Full", [*bank, preset, preset])


@pytest.mark.parametrize("wave", [np.zeros(16000), np.full(16000, np.nan), np.empty(0)])
def test_unusable_recording_keeps_the_ordinary_voice(tmp_path: Path, wave: np.ndarray) -> None:
    part = line("Singer", [(60, 0.2, 0.6)])
    reference = StemReference("vocals", np.ones(16000), 16000, (), ("Singer",), sung=True)
    bank = tmp_path / "none.sf2"
    result, report = build_source_sounds(song(part), [reference], bank, recording=lambda item: (wave, 16000))
    assert result is None and not bank.exists()
    assert "skipped" in report["vocals"] and "sound" not in report["vocals"]
