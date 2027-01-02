"""Routes and sounds are chosen by playing them. A real synth lead survives, and the full mix has a veto."""

from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Mapping, Tuple

import numpy as np
import pretty_midi
import pytest

from basic_pitch import performance_evaluation as ev
from basic_pitch import performance_sounds as sounds
from basic_pitch import performance_stems as stems
from basic_pitch.performance_hits import RATE
from basic_pitch.performance_package import _route
from basic_pitch.performance_stems import StemReference
from performance_synth import beat, fit, line, melody, play, song

SECONDS = 12.5


class Check:
    """Stand in for the decoded recording."""

    def __init__(self, wave: np.ndarray, veto: Tuple[int, ...] = ()) -> None:
        self.ref = ev._features(stems.resample(fit(wave, SECONDS, RATE), RATE, ev._RATE))
        self.veto = veto

    def measure(self, midi: pretty_midi.PrettyMIDI, fonts: Any = ()) -> Dict[str, Any]:
        count = len(self.ref.active)
        wave = stems.resample(fit(play(midi, midi.instruments, RATE), SECONDS, RATE), RATE, ev._RATE)
        result = ev._measure(self.ref, ev._features(wave, count), 0, count)
        if any(track.program in self.veto for track in midi.instruments):
            result["pitch"] -= 0.2
        return result


@pytest.fixture(autouse=True)
def synth(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(stems, "play_tracks", play)
    monkeypatch.setattr(sounds, "play_tracks", play)


def _solo(*tracks: pretty_midi.Instrument) -> np.ndarray:
    return fit(play(song(*tracks), tracks, RATE), SECONDS, RATE)


def _slides(program: int) -> pretty_midi.Instrument:
    """Slide up two semitones into three long notes, inside the range of the tune."""
    part = line("Gliding lead", [(67, 8.4 + 1.3 * i, 9.4 + 1.3 * i) for i in range(3)], program)
    for note in part.notes:
        for k in range(26):
            part.pitch_bends.append(pretty_midi.PitchBend(round(-8191 + k / 25 * 8191), note.start + 0.02 * k))
        part.pitch_bends.append(pretty_midi.PitchBend(0, note.end))
    return part


def _stem(recorded_program: int) -> Tuple[StemReference, pretty_midi.PrettyMIDI, Check]:
    """Sing a tune with program 52. The glides that follow use the singer's sound or another one."""
    sung, glides = line("Vocals", melody(), 52), _slides(81)
    recorded = _solo(sung, _slides(recorded_program))
    whole = deepcopy(sung)
    whole.notes += deepcopy(glides.notes)
    whole.pitch_bends = deepcopy(glides.pitch_bends)
    cuts = line("Vocal cuts", [(key, a, a + 0.08) for key, a, _ in melody()], 54)
    routes: Mapping[str, Mapping[str, pretty_midi.Instrument]] = {
        "Glides and singing": {"vocals": sung, "lead": glides},
        "Singing alone": {"vocals": whole},
        "Glides and vocal cuts": {"vocals": cuts, "lead": glides},
    }
    item = StemReference("vocals", recorded, RATE, ("Vocals",), ("Vocals", "Gliding lead"), routes=routes)
    return item, song(line("Bass", melody(4), 85), sung, glides), Check(recorded)


def test_a_real_synth_lead_keeps_its_own_track() -> None:
    item, midi, check = _stem(81)
    name, trials = sounds.choose_route(item, midi, check)  # type: ignore[arg-type]
    by_name = {trial["route"]: trial for trial in trials}
    assert name == "Glides and singing" and by_name[name]["chosen"]
    assert by_name["Singing alone"]["reason"] == "The glides may be another instrument"
    assert by_name["Glides and vocal cuts"]["score"] < by_name[name]["score"]
    assert by_name["Glides and vocal cuts"]["stem"]["coverage"] < by_name[name]["stem"]["coverage"]


def test_slides_in_the_singers_own_voice_stay_in_one_track() -> None:
    item, midi, check = _stem(52)
    name, trials = sounds.choose_route(item, midi, check)  # type: ignore[arg-type]
    assert name == "Singing alone"
    assert sum(trial["chosen"] for trial in trials) == 1 and len(trials) == 3


def test_a_better_solo_route_cannot_lower_the_full_mix_pitch() -> None:
    item, midi, _ = _stem(52)

    class NoLead(Check):
        def measure(self, midi: pretty_midi.PrettyMIDI, fonts: Any = ()) -> Dict[str, Any]:
            score = super().measure(midi, fonts)
            if not any(t.name == "Gliding lead" for t in midi.instruments):
                score["pitch"] -= 0.02
            return score

    name, trials = sounds.choose_route(item, midi, NoLead(item.samples))  # type: ignore[arg-type]
    assert name == "Glides and singing"
    assert trials[1]["reason"] == "Lower pitch match in the full mix"


def test_one_voice_must_still_follow_the_glides() -> None:
    item, midi, check = _stem(52)
    flat = deepcopy(item.routes["Singing alone"]["vocals"])
    flat.pitch_bends.clear()
    item = StemReference(
        "vocals", item.samples, RATE, item.before, item.after, routes={**item.routes, "Singing alone": {"vocals": flat}}
    )
    name, trials = sounds.choose_route(item, midi, check)  # type: ignore[arg-type]
    assert name == "Glides and singing"
    assert trials[1]["reason"] == "Loses the pitch of the glides"


def test_a_route_leaves_the_other_tracks_of_its_stem_alone() -> None:
    item, midi, _ = _stem(52)
    strings = line("Strings", melody(8), 48)
    midi.instruments.append(strings)
    recorded = fit(item.samples, SECONDS, RATE) + _solo(strings)
    item = StemReference("vocals", recorded, RATE, item.before, (*item.after, "Strings"), routes=item.routes)
    result, _, (chosen,), report = _route(midi, {}, [item], Check(recorded))  # type: ignore[arg-type]
    assert report["vocals"]["chosen"] == "Singing alone"
    assert [track.name for track in result.instruments] == ["Bass", "Vocals", "Strings"]
    assert chosen.after == ("Vocals", "Strings")


def test_a_drum_stem_without_a_kit_is_still_measured(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(stems, "encode_audition", lambda *_: None)
    sweep = line("Noise sweep", [(60, 1.0, 3.0), (60, 5.0, 7.0)], 122)
    recorded = _solo(sweep)
    item = StemReference("drums", recorded, RATE, (), ("Noise sweep",))
    silent = ev._features(np.zeros(1600))
    evidence = {"drums": stems.StemEvidence(silent, silent, silent, ("Noise sweep",))}
    found = sounds.measure_source_sounds(
        song(sweep), [item], tmp_path / "a.sf2", evidence, Check(recorded)  # type: ignore[arg-type]
    )
    assert found["drums"]["coverage"] > 0.9 and "hits" not in found["drums"]


def _recording(voice: int, kit: int) -> Tuple[List[StemReference], pretty_midi.PrettyMIDI, np.ndarray]:
    """Record a voice, drums and bass. The MIDI starts with the default voice and kit."""
    sung, bass = line("Vocals", melody(), voice), line("Bass", [(40, 0.2 + i, 0.9 + i) for i in range(11)], 85)
    parts = {"vocals": _solo(sung), "drums": _solo(beat(kit=kit)), "bass": _solo(bass)}
    names = {"vocals": ("Vocals",), "drums": ("Drums",), "bass": ("Bass",)}
    references = [StemReference(stem, wave, RATE, names[stem], names[stem]) for stem, wave in parts.items()]
    return references, song(line("Vocals", melody()), beat(), bass), np.sum(list(parts.values()), axis=0)


def _notes(midi: pretty_midi.PrettyMIDI, name: str) -> List[Tuple[int, float, float]]:
    track = next(track for track in midi.instruments if track.name == name)
    return sorted((n.pitch, n.start, n.end) for n in track.notes)


def test_voice_and_kit_follow_their_stems_and_notes_stay() -> None:
    references, midi, mix = _recording(85, 16)
    chosen, report, options = sounds.choose_sounds(midi, references, Check(mix))  # type: ignore[arg-type]
    programs = {track.name: track.program for track in chosen.instruments}
    assert programs == {"Vocals": 85, "Drums": 16, "Bass": 85}
    for name in programs:
        assert _notes(chosen, name) == _notes(midi, name)
    assert [track.program for track in midi.instruments] == [53, 0, 85]
    for stem, before in (("vocals", "tone_db"), ("drums", "decay_db")):
        trial = next(trial for trial in report[stem]["trials"] if trial["chosen"])
        assert trial[before] < report[stem]["before"][before] and trial["reason"].startswith("Closest")
        assert sum(trial["chosen"] for trial in report[stem]["trials"]) == 1
        # The report shows what the full mix gained or lost with the new sound.
        assert set(trial["mix"]) == set(report[stem]["mix_before"]) == {"timing", "pitch", "coverage"}
        assert len(options[stem]) == len(report[stem]["trials"])


def test_the_full_mix_vetoes_a_kit_and_the_next_one_is_tried() -> None:
    references, midi, mix = _recording(53, 16)
    # Each of these kits would lower the pitch match of the mix.
    check = Check(mix, veto=(8, 16, 24, 25))
    chosen, report, _ = sounds.choose_sounds(midi, references, check)  # type: ignore[arg-type]
    trials = report["drums"]["trials"]
    assert [t["reason"] for t in trials if t["program"] and "Closest" in t["reason"]] == []
    assert "Lower pitch match in the full mix" in {t["reason"] for t in trials}
    assert next(t for t in chosen.instruments if t.is_drum).program == 0


def test_a_kit_is_judged_by_its_hits_and_the_mix_at_the_recorded_level() -> None:
    references, midi, mix = _recording(53, 16)
    # A loud default kit must not win because its attacks fill more of the mix.
    midi.instruments[1].control_changes.append(pretty_midi.ControlChange(7, 127, 0))
    _, report, _ = sounds.choose_sounds(midi, references, Check(mix))  # type: ignore[arg-type]
    trials = report["drums"]["trials"]
    best = trials[0]
    assert best["program"] == 16 and best["chosen"]
    assert best["volume"] == pytest.approx(100, abs=6)
    assert [t["score"] for t in trials] == sorted((t["score"] for t in trials), reverse=True)
    assert set(best["mix"]) == {"timing", "pitch", "coverage"}
    # The attacks are reported on their own. They do not depend on the level.
    assert best["attacks"]["above_part_db"] == pytest.approx(best["attacks"]["recorded_above_part_db"], abs=1.5)
    assert best["attacks"]["timing"] > 0.9


@pytest.mark.parametrize("late", [0.007, -0.006, 0.0])
def test_sampled_hits_start_with_the_recorded_ones(late: float) -> None:
    recorded = beat()
    for note in recorded.notes:  # At this tempo the hits do not all fall on the same part of a 10 ms step.
        note.start, note.end = 0.9873 * note.start, 0.9873 * note.end
    kit = deepcopy(recorded)
    for note in kit.notes:
        note.start += late
        note.end += late
    bass = line("Bass", [(40, 0.2 + i, 0.9 + i) for i in range(11)], 85)
    item = StemReference("drums", _solo(recorded), RATE, ("Drums",), ("Drums",))
    check, midi = Check(_solo(recorded, bass)), song(kit, bass)
    result, report = sounds._settle_samples(midi, item, Path("none.sf2"), check)  # type: ignore[arg-type]
    assert [trial["accepted"] for trial in report] == ([True] if late else [])
    if late:
        assert report[0]["mix"]["after"]["timing"] > report[0]["mix"]["before"]["timing"]
    starts = [[n.start for n in track.notes] for track in (result.instruments[0], recorded)]
    assert starts[0] == pytest.approx(starts[1], abs=0.0025)
    # The portable MIDI and the other parts stay as they are.
    assert midi.instruments[0] is kit and result.instruments[1] is bass


@pytest.mark.parametrize("doubled", [True, False])
def test_a_ring_that_the_samples_hold_is_not_played_twice(doubled: bool) -> None:
    drums = beat()
    kicks = [note.start for note in drums.notes if note.pitch == 36]
    ring = line("Kick tails", [(47, t + 0.02, t + 0.22) for t in kicks], 54)
    item = StemReference(
        "drums", _solo(drums) if doubled else _solo(drums, ring), RATE, ("Drums",), ("Drums", "Kick tails")
    )
    check = Check(item.samples)
    result, report = sounds._settle_samples(song(drums, ring), item, Path("none.sf2"), check)  # type: ignore[arg-type]
    assert report[0]["accepted"] == doubled
    assert [track.name for track in result.instruments] == (["Drums"] if doubled else ["Drums", "Kick tails"])


def test_sounds_that_already_match_are_kept() -> None:
    references, midi, mix = _recording(53, 0)
    chosen, report, _ = sounds.choose_sounds(midi, references, Check(mix))  # type: ignore[arg-type]
    assert [track.program for track in chosen.instruments] == [53, 0, 85]
    assert not any(trial["chosen"] and trial["program"] for trial in report["drums"]["trials"])
    # Automation for another effect belongs to a sound of its own.
    midi.instruments[0].control_changes.append(pretty_midi.ControlChange(74, 90, 0))
    assert "vocals" not in sounds.choose_sounds(midi, references, Check(mix))[1]  # type: ignore[arg-type]


def test_balance_places_a_part_as_far_above_the_others_as_its_stem() -> None:
    references, midi, _ = _recording(53, 0)
    voice, backing = midi.instruments[0], references[1].samples + references[2].samples
    plain, found = sounds.balance(voice, midi, references[0], backing)
    louder = StemReference("vocals", 2 * references[0].samples, RATE, ("Vocals",), ("Vocals",))
    raised, _ = sounds.balance(voice, midi, louder, backing)
    levels = [c.value for part in (plain, raised) for c in part.control_changes if c.number == 7]
    assert found["volume"] == pytest.approx(100, abs=3)
    assert levels[1] / levels[0] == pytest.approx(min(127, 100 * 2**0.5) / 100, abs=0.05)
    assert not voice.control_changes


def test_only_unchosen_sounds_are_saved_beside_the_chosen_performance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    saved: Dict[str, float] = {}
    monkeypatch.setattr(stems, "encode_audition", lambda wave, rate, level, path: saved.update({path.name: level}))
    part = line("Vocals", melody(2))
    options = {
        "vocals": [
            ({"program": 85, "sound": "Lead 6 (voice)", "chosen": True, "reason": "Closest"}, part),
            ({"program": 52, "sound": "Choir Aahs", "chosen": False, "reason": "Less close"}, part),
        ],
        "drums": [],
    }
    empty = ev._features(np.zeros(1600))
    evidence = {"vocals": stems.StemEvidence(empty, empty, empty, ("Vocals",), level_db=-21.0)}
    result = sounds.save_auditions(song(part), options, evidence, tmp_path / "sounds")
    assert result == [{"stem": "vocals", "sound": "Choir Aahs", "file": "sounds/vocals-52.mp3", "note": "Less close"}]
    assert saved == {"vocals-52.mp3": -21.0}
