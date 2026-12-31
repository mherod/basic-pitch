"""Check comparison windows and statistics from standalone MIDI events."""

from copy import deepcopy
import json

import pretty_midi

from basic_pitch.performance_review import review_performance


def _midi(*parts: pretty_midi.Instrument) -> pretty_midi.PrettyMIDI:
    midi = pretty_midi.PrettyMIDI(resolution=960)
    midi.instruments.extend(parts)
    return midi


def test_compare_program_motion_and_fragments_across_tracks() -> None:
    pad = pretty_midi.Instrument(4, name="Pad")
    pad.notes = [pretty_midi.Note(95, 84, i, i + 0.1) for i in range(50)]
    before = _midi(pad)
    held = pretty_midi.Instrument(50, name="Pad")
    held.notes = [pretty_midi.Note(98, 84, 0, 50)]
    held.control_changes = [pretty_midi.ControlChange(11, i % 110, i / 200) for i in range(10000)]
    solo = pretty_midi.Instrument(111, name="Sweep")
    solo.notes = [pretty_midi.Note(85, 60, 28, 31)]
    solo.pitch_bends = [pretty_midi.PitchBend(6500, 29)]
    review = review_performance(before, _midi(held, solo))
    assert json.loads(json.dumps(review)) == review
    assert review["changed"]
    assert review["tracks"]["Sweep"]["before"] is None
    assert review["tracks"]["Pad"]["before"]["short_high_notes"] == 50
    assert review["tracks"]["Pad"]["after"]["control_changes"] == 10000
    starts = review["starts"]
    assert starts[0] == 0
    assert len(starts) == 5 and review["duration"] == 3.1
    assert all(b - a >= 3.1 for a, b in zip(starts, starts[1:]))
    assert 0 <= starts[0] and starts[-1] + 3.1 <= 50
    assert any("Sweep" in c["tracks"] and c["start"] <= 29 <= c["start"] + 3.1 for c in review["cues"])


def test_count_equal_but_moved_controls_without_highlighting_unchanged_drums() -> None:
    synth = pretty_midi.Instrument(50, name="Synth")
    synth.notes = [pretty_midi.Note(90, 66, 6, 10)]
    synth.control_changes = [pretty_midi.ControlChange(11, 35, 0), pretty_midi.ControlChange(11, 110, 8)]
    drums = pretty_midi.Instrument(0, is_drum=True, name="Drums")
    drums.notes = [pretty_midi.Note(120, 81, i, i + 0.04) for i in range(40)]
    before = _midi(drums, synth)
    after = deepcopy(before)
    after.instruments[1].control_changes[0].value = 110
    after.instruments[1].control_changes[1].time = 8.2
    review = review_performance(before, after)
    assert not review["tracks"]["Drums"]["changed"]
    assert review["tracks"]["Drums"]["after"]["short_high_notes"] == 0
    assert review["tracks"]["Synth"]["changed"]
    assert len(review["starts"]) == 1
    assert review["starts"][0] <= 8 <= review["starts"][0] + review["duration"]


def test_cue_a_changed_release_where_it_is_audible() -> None:
    pad = pretty_midi.Instrument(50, name="Pad")
    pad.notes = [pretty_midi.Note(90, 60, 0, 10)]
    held = deepcopy(pad)
    held.notes[0].end = 20
    for before, after in ((pad, held), (held, pad)):
        review = review_performance(_midi(before), _midi(after))
        assert review["tracks"]["Pad"]["changed"]
        # Both versions sound identical until one stops at 10 s.
        assert review["starts"][0] < 10 < review["starts"][0] + review["duration"]
        assert all(start + review["duration"] > 10 for start in review["starts"])
        assert all(cue["tracks"] == ["Pad"] for cue in review["cues"])


def test_empty_unchanged_short_duplicate_and_removed_instruments() -> None:
    empty = _midi()
    assert review_performance(empty, empty)["starts"] == [0]
    one = pretty_midi.Instrument(40)
    one.notes = [pretty_midi.Note(75, 56, 0, 0.35), pretty_midi.Note(97, 56, 0.2, 0.3)]
    unchanged = review_performance(_midi(one), _midi(deepcopy(one)))
    assert not unchanged["changed"] and unchanged["duration"] == 0.35
    report = review_performance(_midi(one, one), empty)
    assert report["starts"] == [0] and report["changed"]
    assert len(report["tracks"]) == 2
    assert all(t["before"]["same_pitch_overlaps"] == 1 and t["after"] is None for t in report["tracks"].values())


def test_repeated_hook_leaves_room_for_a_solo_program_change() -> None:
    hook = pretty_midi.Instrument(49, name="Hook")
    hook.notes = [pretty_midi.Note(83, 75, t, t + 1) for t in range(10, 120, 10)]
    solo = pretty_midi.Instrument(25, name="Solo")
    solo.notes = [pretty_midi.Note(80, 74, 0, 2)]
    after = _midi(hook, solo)
    before = deepcopy(after)
    before.instruments[1].program = 30
    for note in before.instruments[0].notes:
        note.pitch += 1
    cues = review_performance(before, after)["cues"]
    assert cues[0] == {"start": 0, "tracks": ["Solo"]}
    assert all(c["tracks"] == ["Hook"] for c in cues[1:])
