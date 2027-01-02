"""Check tempo fitting on synthetic drums, with steady, wrong and changing tempos."""

from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple
from unittest.mock import Mock, patch

import numpy as np
import pretty_midi
import pytest
import soundfile as sf

from basic_pitch.inference import Model
from basic_pitch.performance_file import write_midi
from basic_pitch.stems import predict_multitrack
from basic_pitch.tempo_map import (
    Section,
    _join,
    beats_at,
    find_repeats,
    follow_tempo,
    lag_tempo,
    rescale,
    set_tempo_map,
    song_bpm,
    study_tempo,
)
from performance_synth import line, song

RATE = 22050


def _hit(kind: str) -> np.ndarray:
    t = np.arange(round(0.12 * RATE)) / RATE
    noise = np.random.default_rng(len(kind)).standard_normal(len(t))
    if kind == "kick":
        return np.asarray(np.sin(2 * np.pi * (55 * t + 3 * (1 - np.exp(-t * 40)))) * np.exp(-t * 22))
    if kind == "snare":
        return np.asarray(0.6 * noise * np.exp(-t * 35) + 0.4 * np.sin(2 * np.pi * 190 * t) * np.exp(-t * 30))
    return np.asarray(0.25 * noise * np.exp(-t * 90))


def _drums(passages: Sequence[Tuple[float, float]], jitter: float = 0.0) -> Tuple[np.ndarray, List[float]]:
    """Play a backbeat with eighth-note hats through passages of (BPM, seconds). Return the beat times too."""
    total = sum(seconds for _, seconds in passages)
    audio = np.zeros(round((total + 1) * RATE))
    random = np.random.default_rng(7)
    beats: List[float] = []
    start = 0.0
    for bpm, seconds in passages:
        for step in range(int(seconds * bpm / 30)):
            time = max(0.0, start + step * 30 / bpm + jitter * random.standard_normal())
            if step % 2 == 0:
                beats.append(start + step * 30 / bpm)
            for kind in ["hat"] + (["snare" if step % 4 == 2 else "kick"] if step % 2 == 0 else []):
                clip, at = _hit(kind), round(time * RATE)
                audio[at : at + len(clip)] += clip[: len(audio) - at]
        start += seconds
    return audio, beats


@pytest.mark.parametrize("given", [131.3, 129.2])
def test_a_steady_song_has_one_tempo(given: float) -> None:
    audio, _ = _drums([(131.3, 70)], jitter=0.004)
    sections, report = follow_tempo(audio, RATE, given)
    assert len(sections) == 1 and sections[0].bpm == pytest.approx(131.3, abs=0.03)
    assert sections[0].bpm == given if given == 131.3 else report["support"] > report["given_support"] + 0.1


def test_a_lasting_change_gets_its_own_tempo_and_keeps_the_beat() -> None:
    audio, beats = _drums([(131.3, 70.37), (132.2, 60)], jitter=0.003)
    sections, report = follow_tempo(audio, RATE, 129.2)
    assert report["sections"] == 2
    assert [sections[0].bpm, sections[-1].bpm] == pytest.approx([131.3, 132.2], abs=0.04)
    assert sections[-1].start == pytest.approx(70.4, abs=4)
    # Beats keep one distance from the grid, except inside the bar that joins the sections.
    heard = np.array([b for b in beats if not sections[1].start - 2 < b < sections[-1].start])
    offset = np.mod(beats_at(sections, heard) + 0.5, 1) - 0.5
    assert np.max(np.abs(offset - np.median(offset))) < 0.06


def test_aligned_tempo_change_starts_on_the_shared_beat() -> None:
    times = np.concatenate((np.arange(0, 60, 0.5), np.arange(60, 120, 0.625)))
    first = Section(0, 0, 120)
    joined = _join(times, np.ones_like(times), first, 96, 60)
    assert joined == [Section(120, 60, 96)]
    assert beats_at([first, *joined], times) == pytest.approx(np.arange(len(times)))


def test_noise_and_free_time_keep_the_estimate() -> None:
    noise = 0.1 * np.random.default_rng(3).standard_normal(60 * RATE)
    free = np.zeros(60 * RATE)
    for time in np.cumsum(np.random.default_rng(5).uniform(0.2, 0.9, 100)):
        at = round(time * RATE)
        free[at : at + 2646] += _hit("snare")[: max(0, len(free) - at)]
    for audio in (noise, free, np.zeros(60 * RATE), noise[: 5 * RATE]):
        assert follow_tempo(audio, RATE, 120.0)[0] == [Section(0.0, 0.0, 120.0)]


def test_each_stem_reports_its_own_repeat() -> None:
    random = np.random.default_rng(11)
    steps = np.repeat(2.0 ** (random.integers(-12, 12, 60) / 12), round(0.35 * RATE))
    phrase = np.sin(2 * np.pi * np.cumsum(330 * steps) / RATE)
    late = 0.011
    stems = {}
    for name, lag in (("other", 24.0), ("vocals", 24.0 + late)):
        audio = np.zeros(round(50 * RATE))
        audio[RATE : RATE + len(phrase)] += phrase
        at = round((1 + lag) * RATE)
        audio[at : at + len(phrase)] += 0.5 * phrase
        stems[name] = audio
    report = study_tempo(stems, RATE, 120.0)[1]
    lags = {name: found[0] for name, found in report["repeats"].items()}
    assert lags["other"]["lag"] == pytest.approx(24, abs=0.001)
    assert lags["vocals"]["lag"] - lags["other"]["lag"] == pytest.approx(late, abs=0.0005)
    assert lags["other"]["gain_db"] == pytest.approx((-6, -6), abs=0.6)
    assert find_repeats(np.zeros(30 * RATE), RATE) == []


def test_a_long_repeat_measures_the_tempo() -> None:
    audio, _ = _drums([(97.3, 90)])
    repeats = find_repeats(audio, RATE)
    assert lag_tempo(repeats, 97.35) == pytest.approx(97.3, abs=0.005)
    # A lag between two bar lines says nothing about the tempo.
    assert lag_tempo([repeats[0]._replace(lag=repeats[0].lag * 1.01)], 97.35) is None


def test_the_file_holds_every_tempo_and_no_note_moves(tmp_path: Path) -> None:
    sections = [Section(0.0, 0.0, 120.0), Section(40.0, 20.0, 118.0), Section(44.0, 20.0 + 240 / 118, 125.0)]
    part = line("Lead", [(60 + i % 12, i * 0.5, i * 0.5 + 0.4) for i in range(120)])
    midi = song(part, bpm=120)
    set_tempo_map(midi, sections)
    assert not write_midi(midi, tmp_path / "song.mid")["problems"]
    saved = pretty_midi.PrettyMIDI(str(tmp_path / "song.mid"))
    times, tempos = saved.get_tempo_changes()
    assert times == pytest.approx([s.start for s in sections], abs=0.002)
    assert tempos == pytest.approx([s.bpm for s in sections], abs=0.01)
    assert song_bpm(saved) == pytest.approx(125, abs=0.01)
    moved = [a.start - b.start for a, b in zip(saved.instruments[0].notes, part.notes)]
    assert np.max(np.abs(moved)) < 0.003


def test_a_performance_carries_the_tempo_change_from_saved_stems(tmp_path: Path) -> None:
    audio, _ = _drums([(131.3, 70.37), (132.2, 60)], jitter=0.003)
    sf.write(str(tmp_path / "drums.flac"), 0.5 * audio / np.abs(audio).max(), RATE)
    probes: Dict[str, Dict[str, Any]] = {}
    first: List[pretty_midi.PrettyMIDI] = []
    with patch("basic_pitch.stems.estimate_tempo", return_value=129.2):
        _, midi = predict_multitrack(
            tmp_path / "drums.flac",
            model_or_model_path=Mock(spec=Model),
            stems_dir=tmp_path,
            performance=True,
            on_first_pass=first.append,
            on_probe=probes.__setitem__,
        )
    assert [s["bpm"] for s in probes["tempo"]["sections"]][::2] == pytest.approx([131.3, 132.2], abs=0.04)
    for version in (midi, first[0]):
        assert version.get_tempo_changes()[1][[0, -1]] == pytest.approx([131.3, 132.2], abs=0.05)
    assert len(midi.instruments[0].notes) > 300


def test_half_time_applies_to_every_section() -> None:
    sections = [Section(0.0, 0.0, 172.0), Section(172.0, 60.0, 174.0)]
    assert rescale(sections, 172.0, 86.0) == [Section(0.0, 0.0, 86.0), Section(86.0, 60.0, 87.0)]
    assert rescale(sections[:1], 172.0, 172.1) == [Section(0.0, 0.0, 172.1)]
