"""Check saved MIDI message by message, as a synth reads it."""

from pathlib import Path
from typing import List

import pretty_midi

from basic_pitch.note_creation import set_bend_range
from basic_pitch.performance_file import check_file, order_tracks, write_midi
from performance_synth import beat, line, song


def _band(voices: int, bent: bool = False) -> List[pretty_midi.Instrument]:
    """Put the drums second, where they push every later track one channel along."""
    tracks: List[pretty_midi.Instrument] = []
    for i in range(voices):
        part = line(f"Voice {i + 1}", [(48 + i, 0.5, 1.0), (50 + i, 1.0, 1.4)], i * 5)
        if bent:
            part.pitch_bends = [pretty_midi.PitchBend(4096, 0.6), pretty_midi.PitchBend(0, 1.4)]
            set_bend_range(part, 3 + i % 10, 1 / 1920)
        tracks.append(part)
    tracks.insert(1, beat(4))
    return tracks


def test_fifteen_voices_and_drums_each_keep_a_channel(tmp_path: Path) -> None:
    midi = song(*_band(15, bent=True))
    report = write_midi(midi, tmp_path / "band.mid")
    assert report["problems"] == [] and report["melodic_channels_free"] == 0
    assert report["tracks"][-1]["channel"] == 9 and len({track["channel"] for track in report["tracks"]}) == 16
    assert [t["bend_range"] for t in report["tracks"][:-1]] == [3 + i % 10 for i in range(15)]
    # The caller's own order stays as it was, and the file on its own shows why order matters.
    assert midi.instruments[1].is_drum
    midi.write(str(tmp_path / "unordered.mid"))
    assert check_file(tmp_path / "unordered.mid", midi)["problems"] == ["Voice 15 shares channel 1 with Voice 1"]


def test_a_sixteenth_voice_is_reported(tmp_path: Path) -> None:
    problems = write_midi(song(*_band(16)), tmp_path / "band.mid")["problems"]
    assert problems == ["Voice 16 shares channel 1 with Voice 1"]


def test_an_empty_track_takes_no_channel(tmp_path: Path) -> None:
    silent = pretty_midi.Instrument(0, name="Silent")
    midi = song(silent, *_band(15))
    assert [track.name for track in order_tracks(midi).instruments[:2]] == ["Voice 1", "Voice 2"]
    assert write_midi(midi, tmp_path / "band.mid")["problems"] == []


def test_a_range_that_arrives_too_late_or_not_at_all_is_reported(tmp_path: Path) -> None:
    part = line("Lead", [(60, 0.5, 1.0)], 81)
    part.pitch_bends = [pretty_midi.PitchBend(4096, 0.6)]
    # All in one tick, the writer puts the range before the messages that select it.
    part.control_changes = [pretty_midi.ControlChange(n, v, 0) for n, v in ((101, 0), (100, 0), (6, 12), (38, 0))]
    assert write_midi(song(part), tmp_path / "a.mid")["problems"] == ["Lead bends by 2 semitones instead of 12"]
    late = ((101, 0, 0.1), (100, 0, 0.2), (6, 12, 0.7))
    part.control_changes = [pretty_midi.ControlChange(*message) for message in late]
    assert write_midi(song(part), tmp_path / "b.mid")["problems"] == ["Lead bends before its range is set"]


def test_a_key_is_released_before_it_is_struck_again(tmp_path: Path) -> None:
    # The last two notes start together. A higher note may overlap both of its neighbours.
    part = line("Lead", [(60, 0.5, 1.012), (60, 1.0, 1.5), (64, 1.4, 2.6), (62, 2.0, 2.2), (62, 2.0, 2.5)], 81)
    midi = song(part)
    midi.write(str(tmp_path / "doubled.mid"))
    assert check_file(tmp_path / "doubled.mid", midi)["problems"] == ["Lead strikes 2 keys that still sound"]
    assert write_midi(midi, tmp_path / "clean.mid")["problems"] == []
    (clean,) = order_tracks(midi).instruments
    assert [(n.pitch, n.start, n.end) for n in clean.notes] == [
        (60, 0.5, 1.0),
        (60, 1.0, 1.5),
        (64, 1.4, 2.6),
        (62, 2.0, 2.5),
    ]
    # The performance in memory stays as it was.
    assert part.notes[0].end == 1.012 and len(part.notes) == 5


def test_a_lost_note_and_a_wrong_sound_are_reported(tmp_path: Path) -> None:
    midi = song(line("Lead", [(60, 0.5, 1.0), (62, 1.0, 1.5)], 81))
    midi.write(str(tmp_path / "a.mid"))
    other = song(line("Lead", [(60, 0.5, 1.0)], 80))
    found = check_file(tmp_path / "a.mid", other)["problems"]
    assert found == ["Lead has program 81 instead of 80", "Lead has 2 notes instead of 1"]
