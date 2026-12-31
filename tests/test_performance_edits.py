"""Phrase corrections must preserve the relationship between notes and channel data."""

from io import BytesIO

import pretty_midi as pm
import pytest

from basic_pitch.performance_edits import edit_phrase


def _part() -> pm.Instrument:
    part = pm.Instrument(53, name="Vocals")
    part.notes = [pm.Note(85, 65, t, t + 0.25) for t in (0.25, 1.0, 1.25, 1.75, 2.5)]
    part.control_changes = [pm.ControlChange(6, 2, 0)]
    for note in part.notes:
        part.control_changes.append(pm.ControlChange(11, 95, note.start))
        part.pitch_bends.extend([pm.PitchBend(-240, note.start), pm.PitchBend(0, note.end)])
    return part


@pytest.mark.parametrize("delta", [-50, 50])
def test_timing_moves_expression_and_bend_resets_including_legato(delta: int) -> None:
    source = _part()
    result = edit_phrase(source, 0.8, 1.5, shift_ms=delta)
    assert result is not None
    assert result.name == "Vocals" and result.program == 53
    assert len(result.notes) == len(source.notes)
    for i, note in enumerate(result.notes):
        old = source.notes[i]
        offset = delta / 1000 if 1 <= i <= 3 else 0
        assert note.start == pytest.approx(old.start + offset)
        assert note.end == pytest.approx(old.end + offset)
        assert (note.pitch, note.velocity) == (old.pitch, old.velocity)
        assert result.control_changes[i + 1].time == note.start
        assert result.pitch_bends[2 * i].time == note.start
        assert result.pitch_bends[2 * i + 1].time == note.end
    assert source.notes[1].start == source.pitch_bends[2].time == source.control_changes[2].time == 1
    assert result.control_changes[0].time == 0
    assert result.pitch_bends[3].time == result.pitch_bends[4].time

    midi = pm.PrettyMIDI(resolution=960)
    midi.instruments.append(result)
    data = BytesIO()
    midi.write(data)
    data.seek(0)
    restored = pm.PrettyMIDI(data).instruments[0]
    assert [n.start for n in restored.notes] == pytest.approx([n.start for n in result.notes])
    assert sorted((b.time, b.pitch) for b in restored.pitch_bends) == sorted(
        (b.time, b.pitch) for b in result.pitch_bends
    )


def test_cut_legato_group_and_unrelated_automation_stay_in_place() -> None:
    part = _part()
    part.control_changes.insert(4, pm.ControlChange(11, 88, 1.61))
    result = edit_phrase(part, 1.12, 1.0, shift_ms=-50)
    assert result is not None
    assert [n.start for n in result.notes] == [0.25, 1, 1.25, 1.7, 2.5]
    assert result.control_changes[4].time == 1.61
    assert result.pitch_bends[5].time == 1.5
    assert edit_phrase(part, 1.12, 0.55, shift_ms=-50) is None


def test_connected_notes_move_together_with_their_legato_switch() -> None:
    part = _part()
    part.notes[1].end = 1.262  # Notes 1 and 2 touch, so a synth can slide between them.
    joined = [pm.ControlChange(68, 127, 1.0), pm.ControlChange(68, 0, 1.5)]
    assert edit_phrase(part, 0.8, 1.5, shift_ms=-50) is None  # Without legato this is a chord.
    part.control_changes += joined
    result = edit_phrase(part, 0.8, 1.5, shift_ms=-50)
    assert result is not None
    assert [n.start for n in result.notes] == pytest.approx([0.25, 0.95, 1.2, 1.7, 2.5])
    assert [c.time for c in result.control_changes if c.number == 68] == pytest.approx([0.95, 1.45])
    # A long overlap is still a chord, even while legato is on.
    part.notes[1].end = 1.3
    assert edit_phrase(part, 0.8, 1.5, shift_ms=-50) is None


def test_a_phrase_can_move_over_the_expression_of_a_release() -> None:
    part = _part()
    part.control_changes.append(pm.ControlChange(11, 40, 0.97))  # A fade in the rest before note 1.
    result = edit_phrase(part, 0.8, 1.5, shift_ms=-50)
    assert result is not None and len(result.notes) == 5
    levels = {c.time: c.value for c in result.control_changes if c.number == 11}
    assert 0.97 not in levels and levels[0.95] == 95
    assert (0.97, 40) in [(c.time, c.value) for c in part.control_changes]


def test_pitch_change_is_local_and_bounds_are_atomic() -> None:
    part = _part()
    result = edit_phrase(part, 0.8, 1.5, semitones=-2)
    assert result is not None
    assert [n.pitch for n in result.notes] == [65, 63, 63, 63, 65]
    assert all(n.pitch == 65 for n in part.notes)
    result.notes[0].velocity = 1
    assert part.notes[0].velocity == 85
    part.notes[3].pitch = 127
    assert edit_phrase(part, 0.8, 1.5, semitones=1) is None
    assert part.notes[1].pitch == 65


def test_unsafe_and_ambiguous_moves_are_declined() -> None:
    part = _part()
    assert edit_phrase(part, 0, 3) is None
    assert edit_phrase(part, 0, 3, semitones=3) is None
    assert edit_phrase(part, 0, 3, shift_ms=90, semitones=-1) is None
    assert edit_phrase(part, 0, 3, shift_ms=151) is None
    assert edit_phrase(part, -0.25, 3, semitones=1) is None
    assert edit_phrase(part, 0, 0.2, semitones=1) is None
    part.is_drum = True
    assert edit_phrase(part, 0, 3, shift_ms=40) is None
    part.is_drum = False
    part.pitch_bends.append(pm.PitchBend(300, 1.72))
    assert edit_phrase(part, 0.8, 1.5, shift_ms=-50) is None
    part.pitch_bends.pop()
    part.control_changes.append(pm.ControlChange(64, 127, 1.4))
    assert edit_phrase(part, 0.8, 1.5, shift_ms=40) is None
    part.control_changes.pop()
    part.notes.append(pm.Note(92, 61, 0.95, 1.25))
    assert edit_phrase(part, 0.8, 1.5, semitones=1) is None
    assert edit_phrase(part, 0.8, 1.5, shift_ms=-50) is None


def test_active_pedal_and_controls_crossed_by_a_short_note() -> None:
    part = _part()
    part.control_changes.append(pm.ControlChange(64, 127, 0.28))
    assert edit_phrase(part, 0.8, 1.5, shift_ms=40) is None
    part.control_changes.append(pm.ControlChange(64, 0, 0.69))
    assert edit_phrase(part, 0.8, 1.5, shift_ms=40) is not None
    part.notes = [pm.Note(87, 57, 1.0, 1.04)]
    part.pitch_bends = [pm.PitchBend(0, 1.06)]
    part.control_changes = []
    assert edit_phrase(part, 0.8, 1.5, shift_ms=110) is None
