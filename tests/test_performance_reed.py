"""Require the lead and each local attack to be present in the supplied waveform."""

from typing import Tuple

import numpy as np
import pretty_midi
import pytest

from basic_pitch.performance_reed import remove_reed_bleed, separate_reed


def _loop(rate: int) -> Tuple[np.ndarray, pretty_midi.Instrument]:
    # An artificial test signal with alternating widths and light vibrato.
    t = np.arange(8 * rate) / rate
    pitches = [63, 67, 71, 64, 61, 70]
    times = [0.0, 1.3, 1.6, 3.7, 4.8, 5.6, 8.0]
    freq = np.empty_like(t)
    track = pretty_midi.Instrument(4, name="Other")
    for start, end, key in zip(times, times[1:], pitches):
        freq[(t >= start) & (t < end)] = pretty_midi.note_number_to_hz(key)
        track.notes.append(pretty_midi.Note(95, key, start, end))
    phase = 2 * np.pi * np.cumsum(freq * (1 + 0.017 * np.sin(2 * np.pi * 4 * t))) / rate
    return 0.1 * (np.sin(phase) + 0.6 * np.sin(3 * phase) + 0.45 * np.sin(5 * phase)), track


@pytest.mark.parametrize("rate", [22050, 44100])
def test_verify_repeated_melody_without_filling_muted_note(rate: int) -> None:
    section, track = _loop(rate)
    track.notes.append(pretty_midi.Note(72, 48, 0.1, 2.3))
    audio = np.tile(section, 4)
    audio[17 * rate : 20 * rate] = 0
    backing, lead = separate_reed(track, audio, rate, 120)
    assert lead and lead.program == 65
    assert [n.pitch for n in lead.notes if n.start < 7.9] == [63, 67, 71, 64, 61, 70]
    assert [n.pitch for n in backing.notes] == [48]
    assert any(n.start < 10 < n.end for n in lead.notes)
    assert not any(n.start < 18 < n.end for n in lead.notes)
    assert len(track.notes) == 7
    assert len(lead.pitch_bends) > len(lead.notes)
    assert all(a.end <= b.start for a, b in zip(lead.notes, lead.notes[1:]))


def test_reject_one_off_lead_or_featureless_audio() -> None:
    section, track = _loop(22050)
    for audio in (np.r_[section, np.zeros(3 * len(section))], np.zeros(4 * len(section))):
        assert separate_reed(track, audio, 22050, 120) == (track, None)


def test_keep_independent_guitar_attacks() -> None:
    lead = pretty_midi.Instrument(65)
    lead.notes.append(pretty_midi.Note(95, 64, 0, 1.5))
    part = pretty_midi.Instrument(25)
    part.notes = [pretty_midi.Note(68, 88, t, t + 0.12) for t in (0.2, 1.1, 1.8)]
    signal = np.full(20000, 0.05)
    signal[10000:14000] = 0.9
    result = remove_reed_bleed(part, lead, signal, np.ones_like(signal), 10000)
    assert [n.start for n in result.notes] == [1.1, 1.8]
    assert len(part.notes) == 3


def test_subdued_upper_partial_and_audible_pluck() -> None:
    lead = pretty_midi.Instrument(65)
    lead.notes.append(pretty_midi.Note(95, 66, 0, 1))
    part = pretty_midi.Instrument(25)
    part.notes = [pretty_midi.Note(80, 90, t, t + 0.1) for t in (0.1, 0.6)]
    quiet = np.full(10000, 0.015)
    quiet[5000:] = 0.03
    # Same ratio in both passages. The second note has audible energy of its own.
    result = remove_reed_bleed(part, lead, quiet, 6 * quiet, 10000)
    assert [n.start for n in result.notes] == [0.6]
