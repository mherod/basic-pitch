"""Performance decisions on synthetic stems with known contours."""

import numpy as np
import pretty_midi
import pytest
from scipy import signal

from basic_pitch.performance_timbre import perform_noise, perform_other


@pytest.mark.parametrize("rate", [22050, 44100])
@pytest.mark.parametrize("rising", [False, True])
def test_sweep_follows_filter_and_resets(rate: int, rising: bool) -> None:
    rng = np.random.default_rng(31)
    blocks = [
        signal.sosfilt(signal.butter(4, cutoff, fs=rate, output="sos"), rng.normal(0, 0.1, rate // 20))
        for cutoff in np.geomspace(9000, 1300, 60)
    ]
    audio = np.pad(np.concatenate(blocks), rate // 4)
    track = perform_noise(audio[::-1] if rising else audio, rate)
    assert track is not None and track.program == 122
    (note,) = track.notes
    assert 0.1 < note.start < 0.75 and 2.4 < note.end < 3.5
    bends = track.pitch_bends
    assert (bends[-2].pitch > bends[0].pitch) == rising
    assert all(-8192 <= b.pitch <= 8191 for b in bends)
    assert bends[-1].pitch == 0 and bends[-1].time == note.end
    controls = track.control_changes
    assert all(c.number == 11 and 0 <= c.value <= 127 for c in controls)
    assert len({c.value for c in controls}) > 5
    assert controls[-1].value == 127 and controls[-1].time == note.end


def test_no_effect_on_chords_rolls_and_stationary_hiss() -> None:
    rate = 22050
    rng = np.random.default_rng(44)
    t = np.arange(4 * rate) / rate
    noise = rng.normal(0, 0.12, len(t))
    chord = np.sum([0.1 * np.sin(2 * np.pi * hz * t) for hz in [220, 277, 330, 440]], axis=0)
    roll = noise * np.exp(-20 * (t % 0.1))
    track = pretty_midi.Instrument(program=0)
    for start in np.arange(0, 4, 0.25):
        for key in (57, 61, 64, 69):
            track.notes.append(pretty_midi.Note(100, key, start, start + 0.14))
    for audio in (np.zeros(0), np.zeros(rate * 3), noise[:100], chord, noise, roll, chord + roll):
        assert perform_noise(audio, rate) is None
        original, buzz = perform_other(track, audio, rate)
        assert original is track and buzz is None


@pytest.mark.parametrize("rate", [22050, 44100])
def test_buzz_separates_short_artifacts_only(rate: int) -> None:
    t = np.arange(4 * rate) / rate
    pulses = 0.55 + 0.45 * np.sin(2 * np.pi * (14 * t + 10 * t**2))
    audio = np.random.default_rng(52).normal(0, 0.2, len(t)) * pulses
    source = pretty_midi.Instrument(program=1)
    source.notes = [pretty_midi.Note(98, 55, 1, 1.1), pretty_midi.Note(100, 56, 1, 2)]
    source.control_changes.append(pretty_midi.ControlChange(7, 99, 0))
    clean, buzz = perform_other(source, audio, rate)
    assert buzz is not None and buzz.program == 81
    assert len(buzz.notes) == 1
    assert buzz.pitch_bends[0].pitch < 0 < buzz.pitch_bends[-2].pitch
    assert buzz.pitch_bends[-1].pitch == 0
    assert [n.pitch for n in clean.notes] == [56]
    assert clean.program == source.program and clean.control_changes[0].value == 99
    assert len(source.notes) == 2 and clean.notes[0] is not source.notes[1]


def test_reed_needs_repeated_bright_harmonic_stacks() -> None:
    rate = 22050
    source = pretty_midi.Instrument(program=0)
    phase = 2 * np.pi * 220 * np.arange(round(0.14 * rate)) / rate
    attack = 0.03 * (
        np.sin(phase) + 2 * np.sin(phase * 2) + 2 * np.sin(phase * 3) + 6 * np.sin(phase * 4) + 2 * np.sin(phase * 7)
    )
    audio = np.zeros(3 * rate)
    for i in range(9):
        start = 0.125 + i * 0.26
        pos = round(rate * start)
        audio[pos : pos + len(attack)] = attack
        for key in [57, 69, 76, 81]:
            source.notes.append(pretty_midi.Note(96, key, start, start + 0.14))
    clean, buzz = perform_other(source, audio, rate)
    assert buzz is None and clean.program == 64
    assert [n.pitch for n in clean.notes] == [57] * 9
    assert source.program == 0 and len(source.notes) == 36
    source.notes = [n for n in source.notes if n.pitch <= 69]
    unison, _ = perform_other(source, audio, rate)
    assert unison is source
