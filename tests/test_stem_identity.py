"""A stem is named before anything hears it. Its content decides whether it sings, and who plays it."""

from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple
from unittest.mock import Mock

import numpy as np
import pretty_midi
import pytest

from basic_pitch import performance_sounds as sounds
from basic_pitch import performance_stems as stems
from basic_pitch.performance import arrange, source_stems
from basic_pitch.performance_hits import RATE
from basic_pitch.performance_stems import StemReference
from basic_pitch.sound_events import FRAME_HOP_S, FRAME_WINDOW_S
from basic_pitch.stem_identity import Passage, StemContent, find_phrases, identify, separate_identities
from performance_synth import beat, fit, line, melody, play, song
from test_performance_sounds import SECONDS, Check

LOW = 8000
SPEECH, SINGING, CELLO, WIND = 0, 24, 188, 190
Spans = Sequence[Tuple[float, float, int]]


class Tagger:
    """Stand in for the tagging model. It knows what each stem holds from the length of its audio."""

    def __init__(self, heard: Mapping[int, Spans]) -> None:
        self.heard = heard

    def predict(self, audio: np.ndarray, rate: int) -> np.ndarray:
        scores = np.full((round(len(audio) / rate / FRAME_HOP_S), 521), 0.01, dtype=np.float32)
        centres = np.arange(len(scores)) * FRAME_HOP_S + FRAME_WINDOW_S / 2
        for start, end, kind in self.heard[len(audio)]:
            scores[(centres > start) & (centres < end), kind] = 0.8
        return scores


def _stems(**parts: Spans) -> Tuple[Dict[str, np.ndarray], Any]:
    """Sound each span of ``(start, end, class)``. Lengths differ slightly, so the tagger can tell stems apart."""
    audio, heard = {}, {}
    for i, (name, spans) in enumerate(parts.items()):
        times = np.arange(20 * LOW + i) / LOW
        wave = np.zeros(len(times), dtype=np.float32)
        for start, end, _ in spans:
            inside = (times >= start) & (times < end)
            wave[inside] = 0.2 * np.sin(2 * np.pi * 220 * times[inside])
        audio[name], heard[len(wave)] = wave, spans
    return audio, Tagger(heard)


def _kinds(content: StemContent, stem: str) -> List[str]:
    return [passage.kind for passage in content.passages[stem]]


def test_short_rests_stay_inside_a_phrase() -> None:
    audio, _ = _stems(other=[(1, 3, 0), (3.2, 5, 0), (8, 9, 0)])
    assert np.allclose(find_phrases(audio["other"], LOW), [(1, 5), (8, 9)], atol=0.06)
    assert find_phrases(np.zeros(LOW), LOW) == [] and find_phrases(np.zeros(3), LOW) == []


@pytest.mark.parametrize("kind", [SPEECH, SINGING])
def test_a_voice_is_heard_and_an_instrumental_is_not(kind: int) -> None:
    audio, model = _stems(vocals=[(1, 9, kind), (12, 18, 500)], other=[(1, 9, 500)])
    content = identify(audio, LOW, model)
    assert content.sung is True and _kinds(content, "vocals") == ["voice", "other"]
    audio, model = _stems(vocals=[(1, 9, WIND), (12, 18, 500)], other=[(1, 9, 500)])
    content = identify(audio, LOW, model)
    assert content.sung is False and _kinds(content, "vocals") == ["other", "other"]


def test_one_short_sample_does_not_make_an_instrumental_sung() -> None:
    audio, model = _stems(vocals=[(1, 2, SPEECH), (4, 19, 500)])
    audio["vocals"][: 3 * LOW] *= 0.5
    content = identify(audio, LOW, model)
    assert content.sung is False
    assert _kinds(content, "vocals") == ["voice", "other"]  # The sample itself is still a voice.


def test_a_bowed_line_is_followed_from_stem_to_stem() -> None:
    parts: Dict[str, Spans] = dict(
        vocals=[(2, 6, 500), (15, 17, 500)], other=[(6.5, 10, CELLO), (18.9, 19.5, 500)], guitar=[(1, 9, 500)]
    )
    audio, model = _stems(**parts)
    content = identify(audio, LOW, model)
    assert _kinds(content, "vocals") == ["bowed", "other"]
    assert _kinds(content, "other") == ["bowed", "other"] and _kinds(content, "guitar") == ["other"]
    # A singer who hands over to the strings is still a singer.
    audio, model = _stems(**{**parts, "vocals": [(2, 6, SINGING), (15, 17, 500)]})
    assert _kinds(identify(audio, LOW, model), "vocals") == ["voice", "other"]


def test_silence_needs_no_model_and_a_missing_model_decides_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    load = Mock(side_effect=OSError("offline"))
    monkeypatch.setattr("basic_pitch.stem_identity.SoundEventModel", load)
    assert identify({"vocals": np.zeros(LOW)}, LOW) == StemContent({}, False)
    load.assert_not_called()
    audio, _ = _stems(vocals=[(1, 9, SINGING)])
    assert identify(audio, LOW) == StemContent({}, None)
    load.assert_called_once()


def _handover() -> Tuple[Dict[str, pretty_midi.Instrument], Dict[str, np.ndarray], StemContent]:
    """Play one cello line. It starts in the vocal stem and moves to the other stem, next to an organ."""
    vocals = line("Vocals", [(50, 2, 4), (53, 4, 5.9), (72, 15, 16)], 53)
    other = line("Other", [(55, 6.5, 8), (55, 8.05, 9.9), (60, 15, 16)], 16)
    audio = {name: fit(play(song(part), [part], LOW), 20, LOW) for name, part in (("vocals", vocals), ("other", other))}
    passages = {
        "vocals": [Passage(2, 6, "bowed"), Passage(15, 16, "other")],
        "other": [Passage(6.5, 10, "bowed"), Passage(15, 16, "other")],
    }
    return {"vocals": vocals, "other": other}, audio, StemContent(passages, False)


def test_the_line_keeps_one_sound_and_each_track_keeps_its_stem() -> None:
    tracks, audio, content = _handover()
    tracks["vocals"].pitch_bends = [pretty_midi.PitchBend(900, 3), pretty_midi.PitchBend(0, 15.5)]
    changes = arrange(tracks, audio, LOW, 120, content=content, tune_strength=0)
    line_a, line_b = changes["strings_vocals"], changes["strings"]
    assert line_a.program == line_b.program == 48 and line_a.name != line_b.name
    assert [n.pitch for n in line_a.notes] == [50, 53] and [n.pitch for n in line_b.notes] == [55, 55]
    assert [b.time for b in line_a.pitch_bends] == [3]
    # The organ note that leaked into the vocal stem takes the organ's sound. No voice is left.
    assert changes["vocals_spill"].program == 16 and changes["vocals_spill"].notes[0].pitch == 72
    assert not changes["vocals"].notes and [n.pitch for n in changes["other"].notes] == [60]
    assert sum(len(part.notes) for part in changes.values()) == 6
    assert source_stems("strings") == ("other",) and source_stems("strings_guitar") == ("guitar",)
    assert source_stems("strings_vocals") == source_stems("vocals_spill") == ("vocals",)


def test_only_a_held_bow_joins_its_notes() -> None:
    part = line("Other", [(55, 2, 3), (55, 3.05, 4), (55, 6, 7), (55, 7.1, 8)], 16)
    held = line("", [(55, 2, 4), (55, 6, 7), (55, 7.1, 8)], 16)
    wave = fit(play(song(held), [held], LOW), 20, LOW)
    content = StemContent({"other": [Passage(2, 8, "bowed")]}, None)
    _, extra = separate_identities({"other": part}, {"other": wave}, LOW, content)
    assert [(n.start, n.end) for n in extra["strings"].notes] == [(2, 4), (6, 7), (7.1, 8)]
    assert [n.end for n in part.notes] == [3, 4, 7, 8]


def test_without_evidence_the_arrangement_does_not_change() -> None:
    tracks, audio, _ = _handover()
    plain = arrange(tracks, audio, LOW, 120, tune_strength=0)
    same = arrange(tracks, audio, LOW, 120, content=StemContent({}, None), tune_strength=0)
    assert {k: [(n.pitch, n.start) for n in v.notes] for k, v in plain.items()} == {
        k: [(n.pitch, n.start) for n in v.notes] for k, v in same.items()
    }


@pytest.fixture
def synth(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(stems, "play_tracks", play)
    monkeypatch.setattr(sounds, "play_tracks", play)


def _strings(recorded: int) -> Tuple[List[StemReference], pretty_midi.PrettyMIDI, np.ndarray]:
    keys = melody()
    halves = [("vocals", "Bowed strings in vocals", keys[:8]), ("other", "Bowed strings", keys[8:])]
    references, tracks, mix = [], [], np.zeros(round(SECONDS * RATE), dtype=np.float32)
    for stem, name, notes in halves:
        part = line(name, notes, recorded)
        wave = fit(play(song(part), [part], RATE), SECONDS, RATE)
        passages = (Passage(notes[0][1], notes[-1][2], "bowed"),)
        references.append(StemReference(stem, wave, RATE, (name,), (name,), sung=False, passages=passages))
        tracks.append(line(name, notes, 48))
        mix += wave
    return references, song(*tracks), mix


def test_both_halves_of_a_line_get_the_closest_sound(monkeypatch: pytest.MonkeyPatch, synth: None) -> None:
    monkeypatch.setattr(sounds, "STRINGS", (48, 81))
    references, midi, mix = _strings(81)
    chosen, report, _ = sounds.choose_sounds(midi, references, Check(mix))  # type: ignore[arg-type]
    assert [track.program for track in chosen.instruments] == [81, 81]
    assert [len(track.notes) for track in chosen.instruments] == [8, 8]
    assert report["strings"]["tracks"] == ["Bowed strings in vocals", "Bowed strings"] and "vocals" not in report
    veto = Check(mix, veto=(81,))
    chosen, report, _ = sounds.choose_sounds(midi, references, veto)  # type: ignore[arg-type]
    assert [track.program for track in chosen.instruments] == [48, 48]
    assert report["strings"]["trials"][0]["reason"] == "Lower pitch match in the full mix"


@pytest.mark.parametrize("sung,reason", [(False, "No clear singing"), (None, "Nothing could confirm")])
def test_no_synthetic_voice_without_evidence_of_singing(tmp_path: Path, synth: None, sung: Any, reason: str) -> None:
    part, drums = line("Vocals", melody()), beat()
    waves = {part.name: part, drums.name: drums}
    references = [
        StemReference(name.lower(), fit(play(song(t), [t], RATE), SECONDS, RATE), RATE, (name,), (name,), sung=sung)
        for name, t in waves.items()
    ]
    midi, report = sounds.build_source_sounds(song(part, drums), references, tmp_path / "sounds.sf2")
    assert reason in report["vocals"]["skipped"] and "sound" not in report["vocals"]
    assert midi is not None and "sampled" in report["drums"]["sound"]
    assert next(track for track in midi.instruments if track.name == "Vocals").program == 53


def test_an_unsung_vocal_stem_is_judged_as_backing(synth: None) -> None:
    references, midi, _ = _strings(48)
    report, _ = stems.compare_stems(references, midi, midi)
    assert report["vocals"]["role"] == "backing" and "melody" not in report["vocals"]["after"]
