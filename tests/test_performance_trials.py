"""An edit stays only if it is closer to its stem and does no harm in the full mix."""

from copy import deepcopy
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pretty_midi
import pytest

from basic_pitch import performance_evaluation as ev
from basic_pitch import performance_sounds as sounds
from basic_pitch import performance_stems as stems
from basic_pitch import performance_trials as trial_module
from basic_pitch.performance_file import MELODIC
from basic_pitch.performance_hits import RATE
from basic_pitch.performance_page import _choices
from basic_pitch.performance_stems import StemReference
from basic_pitch.performance_trials import _MIX as MIX
from basic_pitch.performance_trials import Trials, _choose_phrases, _Edit, _Solo, _verdict, try_edits
from performance_synth import TONES, beat, fit, line, melody, play, song

SECONDS = 18.0
PHRASE = (45, 52, 57, 60, 57, 52, 48, 55)


class Check(sounds.MixCheck):
    """Stand in for the decoded recording."""

    def __init__(self, wave: np.ndarray) -> None:
        self.wide = wave
        self.wave = stems.resample(wave, RATE, ev._RATE)
        self.ref = ev._features(self.wave)

    def recording(self) -> np.ndarray:
        return self.wide


@pytest.fixture(autouse=True)
def synth(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(stems, "play_tracks", play)
    monkeypatch.setattr(sounds, "play_tracks", play)


def _solo(*tracks: pretty_midi.Instrument) -> np.ndarray:
    return fit(play(song(*tracks), tracks, RATE), SECONDS, RATE)


def _picks(name: str = "Guitar") -> pretty_midi.Instrument:
    keys = PHRASE * 9
    return line(name, [(key, 0.5 + 0.23 * i, 0.5 + 0.23 * i + 0.18) for i, key in enumerate(keys)], 81)


def _only(part: pretty_midi.Instrument, keep: Sequence[int]) -> pretty_midi.Instrument:
    result = deepcopy(part)
    result.notes = [note for i, note in enumerate(part.notes) if i in keep]
    return result


def _reference(stem: str, wave: np.ndarray, track: str, sung: Optional[bool] = None) -> StemReference:
    return StemReference(stem, wave, RATE, (track,), (track,), sung=sung)


def _run(
    midi: pretty_midi.PrettyMIDI, references: List[StemReference], recording: np.ndarray
) -> Tuple[Dict[str, pretty_midi.Instrument], Dict[str, StemReference], List[Dict[str, Any]]]:
    result, references, report = try_edits(midi, references, Check(recording))
    return {t.name: t for t in result.instruments}, {r.stem: r for r in references}, report


def _named(report: Sequence[Dict[str, Any]], name: str) -> List[Dict[str, Any]]:
    return [edit for edit in report if edit["edit"] == name]


LOST = (18, 19, 20, 37, 38, 39)


def test_picks_that_moved_to_another_stem_return_to_their_own_track() -> None:
    whole = _picks()
    kept = [i for i in range(len(whole.notes)) if i not in LOST]
    piano = line("Piano", [(72, 0.5, 0.6)], 85)
    guitar_stem, piano_stem = _solo(_only(whole, kept)), _solo(piano, _only(whole, LOST))
    midi = song(_only(whole, kept), piano)
    references = [_reference("guitar", guitar_stem, "Guitar"), _reference("piano", piano_stem, "Piano")]
    tracks, after, report = _run(midi, references, guitar_stem + piano_stem)
    (edit,) = _named(report, "Recovered attacks")
    assert edit["accepted"] and edit["added"] == len(LOST) and edit["track"] == "Guitar"
    assert edit["mix"]["after"]["timing"] > edit["mix"]["before"]["timing"]
    assert [n.pitch for n in tracks["Guitar"].notes] == [n.pitch for n in whole.notes]
    assert len(tracks["Piano"].notes) == 1 and len(midi.instruments[0].notes) == len(kept)
    # Neither stem now counts those picks as extra or missing.
    assert len(after["piano"].ignored) == len(after["guitar"].ignored) == len(LOST)


@pytest.mark.parametrize("sung, added", [(True, 0), (None, 0), (False, len(LOST))])
def test_notes_are_never_added_to_a_singer(sung: Optional[bool], added: int) -> None:
    whole = _picks("Vocals")
    part = _only(whole, [i for i in range(len(whole.notes)) if i not in LOST])
    wave = _solo(whole)
    tracks, _, _ = _run(song(part), [_reference("vocals", wave, "Vocals", sung)], wave)
    assert len(tracks["Vocals"].notes) == len(part.notes) + added


def test_a_sound_that_is_missing_from_the_recording_is_refused() -> None:
    """A separator can add a sound that the recording does not have. The stem alone would accept it."""
    whole = _picks()
    part = _only(whole, [i for i in range(len(whole.notes)) if i not in LOST])
    tune = line("Vocals", melody(34), 53)
    references = [_reference("guitar", _solo(whole), "Guitar"), _reference("vocals", _solo(tune), "Vocals", True)]
    tracks, after, report = _run(song(part, tune), references, _solo(part, tune))
    (edit,) = _named(report, "Recovered attacks")
    assert not edit["accepted"] and "full mix" in edit["reason"]
    assert edit["stem"]["after"]["timing"] > edit["stem"]["before"]["timing"]
    assert len(tracks["Guitar"].notes) == len(part.notes) and after["guitar"].ignored == ()


def test_drum_hits_follow_the_stem_and_keep_their_channel() -> None:
    played = beat(8)
    for note in played.notes:
        if note.pitch == 42 and note.velocity != 88:  # A snare would hide the hat that it covers.
            note.start += 0.016
            note.end += 0.016
    wave = _solo(played)
    tracks, _, report = _run(song(beat(8)), [_reference("drums", wave, "Drums")], wave)
    edits = {edit["edit"]: edit for edit in report}
    assert edits["Hit times"]["accepted"] and edits["Hit times"]["stem"]["after"]["timing"] > 0.97
    assert tracks["Drums"].is_drum and len(tracks["Drums"].notes) == len(played.notes)
    order = [sorted((n.pitch, round(n.start, 4)) for n in part.notes) for part in (tracks["Drums"], played)]
    assert [p for p, _ in order[0]] == [p for p, _ in order[1]]
    assert np.allclose([t for _, t in order[0]], [t for _, t in order[1]], atol=0.005)


def test_a_split_bass_pulse_becomes_one_note_that_swells() -> None:
    beats = [0.5 * i for i in range(1, 34)]
    pumping = line("Bass", [(41, t, t + 0.42) for t in beats], 38)
    for t in beats:
        pumping.control_changes += [
            pretty_midi.ControlChange(11, round(127 * 10 ** (-0.8 * (1 - step / 8))), t + step / 100)
            for step in range(9)
        ]
    pieces = [(41, t + a, t + b) for t in beats for a, b in ((0.0, 0.06), (0.06, 0.14), (0.14, 0.42))]
    split = line("Bass", pieces, 38)
    wave, drums = _solo(pumping), beat(8)
    references = [_reference("bass", wave, "Bass"), _reference("drums", _solo(drums), "Drums")]
    tracks, _, report = _run(song(split, drums), references, wave + _solo(drums))
    edit = next(edit for edit in report if edit["edit"] == "Joined pulses")
    assert edit["accepted"] and edit["joined"] >= 2 * (len(beats) - 2)
    assert edit["stem"]["after"]["timing"] > edit["stem"]["before"]["timing"] + 0.1
    assert len(tracks["Bass"].notes) == len(split.notes) - edit["joined"]


def test_new_sound_in_a_silent_passage_is_judged_by_how_much_of_it_matches() -> None:
    old = {"timing": 0.2, "pitch": 0.44, "coverage": 0.14, "loud": 0.1}
    fuller = {"timing": 0.6, "pitch": 0.37, "coverage": 0.71, "loud": 0.7}
    assert _verdict(old, fuller, False) is None
    wrong = {"timing": 0.6, "pitch": 0.08, "coverage": 0.71, "loud": 0.7}
    assert _verdict(old, wrong, False) == "Lower pitch match against its stem"
    # Where the part already sounded, a worse pitch is a worse pitch.
    heard = {**old, "coverage": 0.6, "loud": 0.6}
    assert _verdict(heard, fuller, False) == "Lower pitch match against its stem"


def test_a_good_performance_is_not_touched() -> None:
    drums, guitar = beat(8), _picks()
    references = [_reference("drums", _solo(drums), "Drums"), _reference("guitar", _solo(guitar), "Guitar")]
    midi = song(drums, guitar)
    result, _, report = try_edits(midi, references, Check(_solo(drums, guitar)))
    assert [t.notes for t in result.instruments] == [t.notes for t in midi.instruments]
    assert not any(edit["accepted"] for edit in report)


def test_late_and_split_picks_move_to_the_attacks_of_their_stem() -> None:
    whole = _picks()
    pieces = [(n.pitch, n.start + a, n.start + b) for n in whole.notes for a, b in ((0.03, 0.09), (0.09, 0.18))]
    wave = _solo(whole)
    tracks, _, report = _run(song(line("Guitar", pieces, 81)), [_reference("guitar", wave, "Guitar")], wave)
    (edit,) = _named(report, "Struck notes")
    assert edit["accepted"] and edit["joined"] == len(whole.notes)
    assert edit["stem"]["after"]["timing"] > edit["stem"]["before"]["timing"] + 0.2
    assert abs(edit["level_change_db"]) < 0.5
    assert [n.start for n in tracks["Guitar"].notes] == pytest.approx([n.start for n in whole.notes], abs=0.01)


def _version(name: str, accents: float, reason: Optional[str] = None) -> _Edit:
    trial = {"edit": "Struck notes", "track": name, "accents": accents}
    return _Edit([line(name, [(60, 0, 1)])], trial, np.ones(4, dtype=bool), reason)


def test_parts_that_only_agree_with_each_other_are_kept_together(monkeypatch: pytest.MonkeyPatch) -> None:
    """One part on the recorded clock can clash with a part that is still late."""
    trials = Trials(song(), Check(np.zeros(RATE)))
    monkeypatch.setattr(trials, "_mix", lambda edits: None if len(edits) > 1 else "Lower attack match in the full mix")
    kept = trials.keep([[_version("Guitar", 1.0)], [_version("Bass", 1.0)], [_version("Piano", 1.0, "Lower alone")]])
    assert [edit is not None for edit in kept] == [True, True, False]
    assert [edit["accepted"] for edit in trials.report] == [True, True, False]
    assert trials.report[0]["together"] == ["Guitar", "Bass"] and trials.report[2]["reason"] == "Lower alone"


def test_a_gentler_version_is_tried_when_the_mix_refuses_the_first(monkeypatch: pytest.MonkeyPatch) -> None:
    trials = Trials(song(), Check(np.zeros(RATE)))
    monkeypatch.setattr(trials, "_mix", lambda edits: None if edits[0].trial["accents"] < 1 else "Lower coverage")
    (kept,) = trials.keep([[_version("Guitar", 1.0), _version("Guitar", 0.5), _version("Guitar", 0.0)]])
    assert kept is not None and trials.report[0]["accents"] == 0.5
    monkeypatch.setattr(trials, "_mix", lambda edits: "Lower coverage")
    assert trials.keep([[_version("Guitar", 1.0), _version("Guitar", 0.5)]]) == [None]
    assert trials.report[-1]["reason"] == "Lower coverage" and trials.report[-1]["accents"] == 1.0


def test_a_phrase_in_the_wrong_octave_moves_and_the_rest_stays() -> None:
    keys = [40, 43, 45, 47] * 8
    right = line("Bass", [(key, 0.5 + 0.5 * i, 0.95 + 0.5 * i) for i, key in enumerate(keys)], 81)
    wrong = deepcopy(right)
    for note in wrong.notes[8:12]:
        note.pitch += 12
    wave = _solo(right)
    tracks, _, report = _run(song(wrong), [_reference("bass", wave, "Bass")], wave)
    (edit,) = _named(report, "Octave of the melody")
    assert edit["accepted"] and edit["changed"] == 4
    assert edit["stem"]["after"]["melody"] > edit["stem"]["before"]["melody"] + 0.5
    assert sorted((n.start, n.pitch) for n in tracks["Bass"].notes)[0][1] == 40
    assert [n.pitch for n in sorted(tracks["Bass"].notes, key=lambda n: n.start)] == keys


def test_bass_notes_below_the_usual_range_come_down_to_their_octave() -> None:
    """A tracker that stops at 30 Hz hears these notes as something else, so nothing would move them."""
    keys = [20, 21, 20, 25] * 8
    right = line("Bass", [(key, 0.5 + 0.5 * i, 0.95 + 0.5 * i) for i, key in enumerate(keys)], 53)
    wrong = deepcopy(right)
    for note in wrong.notes[8:16]:
        note.pitch += 12
    wave = _solo(right)
    tracks, _, report = _run(song(wrong), [_reference("bass", wave, "Bass")], wave)
    (edit,) = _named(report, "Octave of the melody")
    assert edit["accepted"] and edit["changed"] == 8
    assert [n.pitch for n in sorted(tracks["Bass"].notes, key=lambda n: n.start)] == keys


def test_phrases_that_cost_the_mix_a_little_are_offered_first_and_then_left_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Three phrases are better alone. In the mix one gains, one loses a little and one a lot."""
    old = line("Bass", [(45, 1.0 + 4 * i, 1.5 + 4 * i) for i in range(4)], 53)
    new = deepcopy(old)
    for note in new.notes[:3]:
        note.pitch -= 12
    mixes = iter([0.8, 0.82, 0.8, 0.785, 0.8, 0.7])
    monkeypatch.setattr(trial_module, "_verdict", lambda before, after, whole: None)
    monkeypatch.setattr(trial_module, "_score", lambda ref, heard, blocks: dict.fromkeys(MIX, next(mixes)))
    monkeypatch.setattr(_Solo, "measure", lambda self, heard, blocks: {})
    wave = _solo(old)
    solo = _Solo(("Bass",), ev._features(stems.resample(wave, RATE, ev._RATE)))
    versions = _choose_phrases(Trials(song(old), Check(wave)), solo, old, new)
    assert [[n.pitch for n in version.notes] for version in versions] == [[33, 33, 45, 45], [33, 45, 45, 45]]
    assert [n.pitch for n in old.notes] == [45] * 4


def test_an_octave_is_worth_a_small_loss_elsewhere_but_not_a_large_one() -> None:
    old = {"timing": 0.60, "pitch": 0.80, "coverage": 0.90, "melody": 0.55}
    assert _verdict(old, {"timing": 0.57, "pitch": 0.79, "coverage": 0.90, "melody": 0.75}, False) is None
    assert _verdict(old, {"timing": 0.40, "pitch": 0.79, "coverage": 0.90, "melody": 0.75}, False)
    # Nothing excuses the loss when the melody is no better.
    assert _verdict(old, {"timing": 0.57, "pitch": 0.79, "coverage": 0.99, "melody": 0.55}, False)


def _rock(style: str) -> Tuple[pretty_midi.PrettyMIDI, List[StemReference], Dict[str, Dict[str, Any]]]:
    """Record a bright guitar and a round bass. The arrangement plays both with a plain tone."""
    chords = [(key, 0.5 + 2 * i, 2.3 + 2 * i) for i in range(8) for key in (40, 47, 52)]
    guitar, bass = line("Guitar", chords, 81), line("Bass", [(33, 0.5 + i, 1.3 + i) for i in range(16)], 53)
    references = [_reference("guitar", _solo(guitar), "Guitar"), _reference("bass", _solo(bass), "Bass")]
    midi = song(line("Guitar", chords, 25), line("Bass", [(33, 0.5 + i, 1.3 + i) for i in range(16)], 38))
    result, after, report = try_edits(midi, references, Check(_solo(guitar, bass)), style)
    return result, after, {edit["track"]: edit for edit in _named(report, "Rock sounds")}


def test_rock_changes_a_sound_only_where_the_recording_agrees(monkeypatch: pytest.MonkeyPatch) -> None:
    for program in (26, 29, 30):
        monkeypatch.setitem(TONES, program, TONES[81])
    monkeypatch.setitem(TONES, 34, TONES[81])
    result, references, edits = _rock("rock")
    assert edits["Guitar"]["accepted"] and edits["Guitar"]["stem"]["after"]["tone"] > 0.95
    # A picked bass is too bright for this one.
    bass = edits["Bass"]["stem"]
    assert not edits["Bass"]["accepted"] and bass["after"]["tone"] < bass["before"]["tone"] - 0.05
    assert next(t for t in result.instruments if t.name == "Bass").program == 38
    guitars = [t for t in result.instruments if "guitar" in t.name.lower()]
    assert {t.program for t in guitars} == {26, 29, 30} and sum(len(t.notes) for t in guitars) == 24
    assert set(next(r for r in references if r.stem == "guitar").after) == {t.name for t in guitars}


def test_the_default_style_never_tries_rock_sounds() -> None:
    result, _, edits = _rock("default")
    assert not edits and [t.program for t in result.instruments] == [25, 38]
    with pytest.raises(ValueError, match="Unknown render style"):
        try_edits(song(), [], Check(np.zeros(RATE)), "jazz")


def test_an_edit_cannot_use_more_channels_than_midi_has() -> None:
    parts = [line(f"Part {i}", [(40 + i, 0, 1)]) for i in range(MELODIC)]
    trials = Trials(song(*parts), Check(np.zeros(RATE)))
    extra = _Edit([line("Extra", [(80, 0, 1)])], {}, np.ones(4, dtype=bool), None)
    assert trials._mix([extra]) == "No MIDI channel is free for another track"
    assert len(trials.midi.instruments) == MELODIC


def test_the_page_lists_kept_and_refused_edits() -> None:
    edits = [
        dict(edit="Recovered attacks", track="Guitar <1>", added=6, accepted=True, reason="Closer alone"),
        dict(edit="Hit times", track="Drums", added=0, removed=2, changed=5, accepted=False, reason="Lower"),
    ]
    page = _choices({"edits": edits}, [])
    assert "Guitar &lt;1&gt; · Recovered attacks" in page and "Closer alone. 6 added</td><td>Kept" in page
    assert "Lower. 2 removed, 5 changed</td><td>Not used" in page
