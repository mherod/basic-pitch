"""An edit stays only if it is closer to its stem and does no harm in the full mix."""

from copy import deepcopy
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pretty_midi
import pytest

from basic_pitch import performance_evaluation as ev
from basic_pitch import performance_sounds as sounds
from basic_pitch import performance_stems as stems
from basic_pitch.performance_hits import RATE
from basic_pitch.performance_page import _choices
from basic_pitch.performance_stems import StemReference
from basic_pitch.performance_trials import _verdict, try_edits
from performance_synth import beat, fit, line, melody, play, song

SECONDS = 18.0
PHRASE = (45, 52, 57, 60, 57, 52, 48, 55)


class Check(sounds.MixCheck):
    """Stand in for the decoded recording."""

    def __init__(self, wave: np.ndarray) -> None:
        self.wave = stems.resample(wave, RATE, ev._RATE)
        self.ref = ev._features(self.wave)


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


LOST = (18, 19, 20, 37, 38, 39)


def test_picks_that_moved_to_another_stem_return_to_their_own_track() -> None:
    whole = _picks()
    kept = [i for i in range(len(whole.notes)) if i not in LOST]
    piano = line("Piano", [(72, 0.5, 0.6)], 85)
    guitar_stem, piano_stem = _solo(_only(whole, kept)), _solo(piano, _only(whole, LOST))
    midi = song(_only(whole, kept), piano)
    references = [_reference("guitar", guitar_stem, "Guitar"), _reference("piano", piano_stem, "Piano")]
    tracks, after, report = _run(midi, references, guitar_stem + piano_stem)
    (edit,) = report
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
    tracks, after, (edit,) = _run(song(part, tune), references, _solo(part, tune))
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


def test_the_page_lists_kept_and_refused_edits() -> None:
    edits = [
        dict(edit="Recovered attacks", track="Guitar <1>", added=6, accepted=True, reason="Closer alone"),
        dict(edit="Hit times", track="Drums", added=0, removed=2, changed=5, accepted=False, reason="Lower"),
    ]
    page = _choices({"edits": edits}, [])
    assert "Guitar &lt;1&gt; · Recovered attacks" in page and "Closer alone. 6 added</td><td>Kept" in page
    assert "Lower. 2 removed, 5 changed</td><td>Not used" in page
