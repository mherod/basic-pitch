"""A sampled instrument should play the score, including subsequent edits, in its own timbre."""

from pathlib import Path
import shutil
from typing import Tuple

import numpy as np
import pretty_midi
import pytest

from basic_pitch import soundfont as sf2
from basic_pitch.performance_render import play_tracks
from basic_pitch.source_instruments import sample_instrument
from performance_synth import line, song

RATE = 32000


def _tone(key: int, length: float) -> np.ndarray:
    hz = float(pretty_midi.note_number_to_hz(key))
    return np.asarray(np.sin(2 * np.pi * hz * np.arange(round(length * RATE)) / RATE))


def _peak(wave: np.ndarray) -> float:
    spectrum = np.abs(np.fft.rfft(wave * np.hanning(len(wave)), n=4 * RATE))
    return float(np.argmax(spectrum) / 4)


@pytest.mark.parametrize("keys", [(45, 52), (48, 49), (60, 64)])
def test_each_side_of_a_chord_plays_only_its_note(keys: Tuple[int, int]) -> None:
    parts = [line(str(key), [(key, 0, 2)], 0) for key in keys]
    audio = _tone(keys[0], 2) + _tone(keys[1], 2)
    for i, part in enumerate(parts):
        preset = sample_instrument(part, parts, audio, RATE).preset()
        (zone,) = preset.zones
        assert _peak(zone.samples) == pytest.approx(pretty_midi.note_number_to_hz(keys[i]), abs=0.6)
        assert len(zone.samples) < RATE and zone.loop[1] > zone.loop[0] > 8
        spectrum = np.abs(np.fft.rfft(zone.samples * np.hanning(len(zone.samples)), n=RATE))
        other = round(pretty_midi.note_number_to_hz(keys[1 - i]))
        assert spectrum[other] < 0.12 * spectrum.max()


def test_stereo_dynamics_cover_every_key_and_velocity_and_keep_the_recorded_tone() -> None:
    part = line("Guitar", [(57, i * 0.25, (i + 1) * 0.25) for i in range(8)], 25)
    clips = []
    for i, note in enumerate(part.notes):
        note.velocity = 40 if i % 2 == 0 else 100
        clips.append(_tone(57, 0.25) + (0.05 if i % 2 == 0 else 0.65) * _tone(69, 0.25))
    wave = np.concatenate(clips)
    part.notes.append(pretty_midi.Note(60, 59, 3, 3.1))
    captured = sample_instrument(part, [part], np.column_stack([wave, 0.3 * wave]), RATE)
    preset = captured.preset()
    info = captured.describe(preset)
    assert info["nearest"] == 1 and info["samples"] == 2 and info["zones"] == 4
    sides = [z for z in preset.zones if z.generators[sf2.PAN] == -500]
    soft, loud = sides
    assert soft.velocities[0] == 1 and soft.velocities[1] + 1 == loud.velocities[0] and loud.velocities[1] == 127
    assert all(z.root == 57 and z.keys == (0, 127) for z in preset.zones)
    for left, right in zip(sides, preset.zones[1::2]):
        assert right.generators[sf2.PAN] == 500 and right.loop == left.loop
        np.testing.assert_allclose(right.samples, left.samples * 0.3, atol=1e-5)
    # The louder performance had a much stronger second harmonic.
    assert abs(np.fft.rfft(loud.samples, n=RATE)[440]) > 5 * abs(np.fft.rfft(soft.samples, n=RATE)[440])


@pytest.mark.skipif(not shutil.which("fluidsynth"), reason="Needs FluidSynth")
def test_the_player_bends_once_and_midi_edits_move_the_recording(tmp_path: Path) -> None:
    part = line("Sliding bass", [(57, 0, 1.8)], 38)
    part.control_changes = [
        pretty_midi.ControlChange(cc, value, i * 0.004)
        for i, (cc, value) in enumerate(((101, 0), (100, 0), (6, 12), (38, 0)))
    ]
    part.pitch_bends = [pretty_midi.PitchBend(4096, 0.02)]
    preset = sample_instrument(part, [part], _tone(63, 1.8), RATE).preset()
    (zone,) = preset.zones
    assert _peak(zone.samples) == pytest.approx(220, abs=0.7)
    font = tmp_path / "bent.sf2"
    sf2.write_soundfont(font, "Test", [preset])
    part.notes[0].start = 0.25
    for key in (57, 60):
        part.notes[0].pitch = key
        heard = play_tracks(song(part), [part], RATE, [font])
        assert np.max(np.abs(heard[: RATE // 5])) < 0.0001
        assert _peak(heard[RATE // 2 : RATE * 3 // 2]) == pytest.approx(pretty_midi.note_number_to_hz(key + 6), abs=1)


def test_ambiguous_notes_do_not_force_the_sampler_to_copy_a_phrase() -> None:
    part = line("Chimes", [(69, 0, 0.5), (69, 0.5, 1)], 10)
    audio = np.concatenate([_tone(67, 0.5), _tone(69, 0.5)])
    preset = sample_instrument(part, [part], audio, RATE, ignored=[(0, 0.5)]).preset()
    (zone,) = preset.zones
    assert len(zone.samples) <= RATE // 2 and _peak(zone.samples) == pytest.approx(440, abs=0.5)
