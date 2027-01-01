"""Each stem is compared with all of its own tracks. Leakage and doubtful stems never look like missing notes."""

from copy import deepcopy
from pathlib import Path
import shutil
from typing import Any, Dict, List, Tuple

import numpy as np
import pretty_midi
import pytest

from basic_pitch import performance_evaluation as ev
from basic_pitch import performance_stems as stems
from basic_pitch.performance_stems import StemEvidence, StemReference, assign_stems, compare_stems
from performance_synth import beat, fit, line, melody, play, song

RATE = 22050


@pytest.fixture(autouse=True)
def synth(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(stems, "play_tracks", play)


def _audio(*tracks: pretty_midi.Instrument, seconds: float = 8.5) -> np.ndarray:
    return fit(play(song(*tracks), tracks, RATE), seconds, RATE)


def _compare(
    audio: Dict[str, np.ndarray], tracks: Dict[str, List[pretty_midi.Instrument]]
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, StemEvidence]]:
    midi = song(*(track for parts in tracks.values() for track in parts))
    references = []
    for stem, wave in audio.items():
        names = tuple(track.name for track in tracks.get(stem, []))
        references.append(StemReference(stem, wave, RATE, names, names))
    return compare_stems(references, midi, midi)


def _tones(keys: List[int], levels: Tuple[float, ...]) -> np.ndarray:
    """Play one second of each key at 16 kHz, with the given level for each partial."""
    t = np.arange(ev._RATE) / ev._RATE
    shape = np.minimum(1, np.minimum(t, t[::-1]) / 0.02)
    roots = [440 * 2 ** ((key - 69) / 12) for key in keys]
    notes = [sum(a * np.sin(2 * np.pi * f * k * t) for k, a in enumerate(levels, start=1)) * shape for f in roots]
    return np.asarray(0.2 * np.concatenate(notes), dtype=np.float32)


def test_a_very_low_bass_is_followed_below_the_usual_range() -> None:
    keys = [20, 32, 18, 27, 20, 32]
    pitch, clear = stems.track_melody(_tones(keys, (1.0, 0.5, 0.3)), "bass")
    middle = np.concatenate([np.arange(100 * i + 20, 100 * i + 80) for i in range(len(keys))])
    assert clear[middle].mean() > 0.95
    assert np.all(np.abs(pitch[middle] - np.repeat(keys, 60)) < 0.5)


def test_a_bass_without_sound_below_the_usual_range_keeps_its_pitch() -> None:
    """A tone also repeats at twice its period. That alone is no lower note."""
    tones = _tones([23, 23, 30, 30], (1.0, 0.5, 0.3))
    # Two partials of 20 Hz that are not there, as if a filter had cut everything lower.
    tones[2 * ev._RATE :] = _tones([20, 20], (0.0, 1.0, 0.8))
    pitch, clear = stems.track_melody(tones, "bass")
    assert np.median(pitch[:200][clear[:200]]) == pytest.approx(23, abs=0.3)
    assert not np.any(clear & (pitch < 22))


def _glide() -> pretty_midi.Instrument:
    """Slide up an octave in each of four long notes."""
    lead = line("Gliding lead", [(72, 0.6 + 2 * i, 1.5 + 2 * i) for i in range(4)], 81)
    lead.control_changes.append(pretty_midi.ControlChange(6, 12, 0))
    for note in lead.notes:
        for k in range(46):
            bend = round(-8191 + min(1.0, k / 30) * 8191)
            lead.pitch_bends.append(pretty_midi.PitchBend(bend, note.start + 0.02 * k))
        lead.pitch_bends.append(pretty_midi.PitchBend(0, note.end))
    return lead


def test_a_split_stem_is_compared_with_all_of_its_tracks() -> None:
    lead = _glide()
    cuts = line("Vocal cuts", [(64, 1.7 + 2 * i, 2.4 + 2 * i) for i in range(4)])
    audio = {"vocals": _audio(cuts, lead)}
    together, _ = _compare(audio, {"vocals": [cuts, lead]})
    vocals = together["vocals"]
    assert vocals["tracks"] == ["Vocal cuts", "Gliding lead"] and vocals["status"] == "compared"
    assert vocals["after"]["coverage"] == 1 and not vocals["issues"]
    assert vocals["after"]["melody"]["within_50_cents"] > 0.97
    assert vocals["after"]["melody"]["slides_within_50_cents"] > 0.9
    assert vocals["after"]["leads"]["Gliding lead"]["within_50_cents"] > 0.9
    alone, _ = _compare(audio, {"vocals": [cuts]})
    assert alone["vocals"]["after"]["missing_seconds"] > 1
    assert any(issue["kind"] == "missing" for issue in alone["vocals"]["issues"])

    # The render includes bends, so flattening them shows up in the contour of the same notes.
    flat = deepcopy(lead)
    flat.pitch_bends.clear()
    steady, _ = _compare(audio, {"vocals": [cuts, flat]})
    assert steady["vocals"]["after"]["melody"]["slides_within_50_cents"] < 0.4
    assert steady["vocals"]["after"]["leads"]["Gliding lead"]["within_50_cents"] < 0.8


def test_a_solo_comparison_reveals_a_late_part_that_the_first_pass_had_on_time() -> None:
    right, late = line("Vocals", melody()), line("Vocals", melody())
    for note in late.notes:
        note.start += 0.08
        note.end += 0.08
    item = StemReference("vocals", _audio(right), RATE, ("Vocals",), ("Vocals",))
    reports, evidence = compare_stems([item], song(right), song(late))
    report = reports["vocals"]
    assert (report["before"]["lag_ms"], report["after"]["lag_ms"]) == (0, 80)
    assert report["issues"][0]["part"] == "Vocals" and report["issues"][0]["stem"] == "vocals"
    # A correction measures its trials against these frames, without playing the solos again.
    assert list(evidence) == ["vocals"] and len(evidence["vocals"].ref.active) == len(evidence["vocals"].after.active)


def test_a_fading_note_is_not_a_late_attack(monkeypatch: pytest.MonkeyPatch) -> None:
    early = line("Vocals", melody(4))
    item = StemReference("vocals", _audio(early), RATE, ("Vocals",), ("Vocals",))
    late = dict(kind="timing", start=4.8, duration=3.2, part="Vocals", reason="Attacks sound late", priority=1.0)
    compare = ev._compare
    monkeypatch.setattr(ev, "_compare", lambda *args: {**compare(*args), "issues": [late, {**late, "start": 1.6}]})
    reports, _ = compare_stems([item], song(early), song(early))
    assert [issue["start"] for issue in reports["vocals"]["issues"]] == [1.6]


def test_leakage_is_reported_but_not_missing() -> None:
    lead = line("Other", melody(), 81)
    riff = line("Guitar", [(52, 0.2 + 0.5 * i, 0.6 + 0.5 * i) for i in range(8)], 52)
    loud, own = _audio(lead), _audio(riff)
    quiet = own + 0.08 * loud
    reports, evidence = _compare({"other": loud, "guitar": quiet}, {"other": [lead], "guitar": [riff]})
    guitar = reports["guitar"]
    assert guitar["leakage_seconds"] > 2
    assert guitar["after"]["missing_seconds"] == 0 and not guitar["issues"]
    assert evidence["guitar"].hidden is not None and not evidence["guitar"].ref.active[600:].any()
    assert reports["other"]["leakage_seconds"] == 0

    # A quiet part of its own is not leakage, even while a louder one plays. No note here shares its harmonics.
    separate = own + 0.08 * _audio(line("Echo", [(61, start, end) for _, start, end in melody()], 52))
    reports, _ = _compare({"other": loud, "guitar": separate}, {"other": [lead], "guitar": [riff]})
    assert reports["guitar"]["leakage_seconds"] < 0.3
    assert reports["guitar"]["after"]["coverage"] < 0.8 < guitar["after"]["coverage"]


def test_doubtful_stems_are_ambiguous_and_raise_no_issues() -> None:
    bass, keys = line("Bass", melody(), 85), line("Piano", melody(4), 52)
    audio = {"bass": _audio(bass), "piano": 0.005 * _audio(line("Hiss", [(90, 0.3, 8.0)])), "guitar": _audio(keys)}
    reports, evidence = _compare(audio, {"bass": [bass], "piano": [keys]})
    assert reports["bass"]["status"] == "compared" and not evidence["bass"].ambiguous
    for stem, text in (("piano", "dB quieter"), ("guitar", "Nothing was transcribed")):
        assert reports[stem]["status"] == "ambiguous" and evidence[stem].ambiguous
        assert any(text in note for note in reports[stem]["notes"]) and not reports[stem]["issues"]
    # Two stems cannot both claim one track name.
    twice, _ = _compare({"bass": audio["bass"], "guitar": audio["bass"].copy()}, {"bass": [bass], "guitar": [bass]})
    assert all("same name" in item["notes"][0] for item in twice.values())


def test_a_melody_an_octave_away_is_found_although_its_pitch_class_matches() -> None:
    right = line("Vocals", melody())
    wrong = deepcopy(right)
    for note in wrong.notes[6:12]:
        note.pitch -= 12
    reports, _ = _compare({"vocals": _audio(right)}, {"vocals": [wrong]})
    vocals = reports["vocals"]
    assert vocals["after"]["pitch"] > 0.9
    assert 0.25 < vocals["after"]["melody"]["octave_errors"] < 0.45
    octaves = [issue for issue in vocals["issues"] if issue["kind"] == "octave"]
    assert octaves and all(1.5 <= issue["start"] <= 6.4 and issue["stem"] == "vocals" for issue in octaves)


def test_drums_report_missing_hits_instead_of_short_samples() -> None:
    drums = beat(4, 16)
    fewer = deepcopy(drums)
    fewer.program = 0  # Its samples fade sooner, which is not a missing hit.
    gone = [note for note in fewer.notes if note.pitch == 38 and 4 < note.start < 6]
    fewer.notes = [note for note in fewer.notes if note not in gone and note.start != gone[-1].start]
    reports, _ = _compare({"drums": _audio(drums)}, {"drums": [fewer]})
    report = reports["drums"]
    assert report["after"]["pitch"] is None and report["after"]["hits"]["decay_db"] > 1
    assert report["after"]["hits"]["missing"] == pytest.approx([gone[-1].start], abs=0.02)
    assert [issue["kind"] for issue in report["issues"]] == ["hit"]
    assert not _compare({"drums": _audio(drums)}, {"drums": [drums]})[0]["drums"]["after"]["hits"]["missing"]


def test_provenance_follows_effects_to_their_loudest_stem() -> None:
    noise = line("Noise sweep", [(60, 1.0, 2.0)], 122)
    vocals, drums, lead = line("Vocals", melody()), beat(4), line("Gliding lead", [(72, 3.0, 4.0)], 81)
    audio = {"vocals": 0.1 * _audio(noise), "drums": _audio(noise), "piano": np.zeros(RATE)}
    before = {"vocals": vocals, "drums": drums}
    after = {**before, "lead": lead, "noise": noise}
    sources = {"vocals": ("vocals",), "drums": ("drums",), "lead": ("vocals",), "noise": ("drums", "vocals")}
    routes = {"vocals": {"One way": {"vocals": vocals}}}
    found = {item.stem: item for item in assign_stems(audio, RATE, before, after, sources, routes)}
    assert found["vocals"].after == ("Vocals", "Gliding lead") and found["vocals"].before == ("Vocals",)
    assert found["drums"].after == ("Drums", "Noise sweep") and not found["drums"].ignored
    # The sweep also sounds in the vocal stem, so its notes do not count there.
    assert found["vocals"].ignored == ((1.0, 2.0),) and found["vocals"].routes == routes["vocals"]
    assert found["piano"].after == () and found["piano"].before == ()


def test_stems_of_different_lengths_can_be_added_up() -> None:
    audio = {"vocals": np.ones(RATE), "bass": np.ones(RATE - 441), "drums": np.ones(RATE + 7)}
    found = assign_stems(audio, RATE, {}, {}, {}, {})
    assert [item.stem for item in found] == list(audio)
    assert np.sum([item.samples for item in found], axis=0)[[0, -1]].tolist() == [3, 1]


def test_new_versions_are_measured_on_the_same_frames() -> None:
    lead = line("Other", melody(), 81)
    riff = line("Guitar", [(52, 0.2 + 0.5 * i, 0.6 + 0.5 * i) for i in range(8)], 52)
    audio = {"other": _audio(lead), "guitar": _audio(riff) + 0.08 * _audio(lead)}
    _, evidence = _compare(audio, {"other": [lead], "guitar": [riff]})
    again = stems.solo_features(song(lead, riff), evidence["guitar"])
    for old, new in zip(vars(evidence["guitar"].after).values(), vars(again).values()):
        assert np.allclose(old, new)
    assert isinstance(again, ev._Features)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="Auditions need FFmpeg")
def test_auditions_are_level_matched_and_named_by_version(tmp_path: Path) -> None:
    right, soft = line("Vocals", melody()), line("Vocals", melody())
    for note in soft.notes:
        note.velocity = 40
    folder = tmp_path / "stems"
    folder.mkdir()
    item = StemReference("vocals", _audio(right), RATE, ("Vocals",), ("Vocals",))
    reports, evidence = compare_stems([item], song(soft), song(right), folder)
    assert reports["vocals"]["auditions"] == {"before": "stems/vocals-before.mp3", "after": "stems/vocals-midi.mp3"}
    assert sorted(file.name for file in folder.iterdir()) == ["vocals-before.mp3", "vocals-midi.mp3"]
    levels = [stems.loudness(ev._decode(file), 16000) for file in sorted(folder.iterdir())]
    assert levels == pytest.approx([evidence["vocals"].level_db] * 2, abs=0.5)
