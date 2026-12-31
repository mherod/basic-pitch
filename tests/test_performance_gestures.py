"""A siren and an echoing shot are single sounds, wherever separation puts their pieces."""

from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pretty_midi
import pytest

from basic_pitch import performance_evaluation as ev
from basic_pitch import performance_sounds as sounds
from basic_pitch import performance_stems as stems
from basic_pitch.performance_file import write_midi
from basic_pitch.performance_gestures import (
    RATE,
    Line,
    find_shots,
    find_sirens,
    play_lines,
    without_copies,
    without_pieces,
)
from basic_pitch.performance_stems import StemReference
from basic_pitch.performance_trials import try_edits
from performance_synth import line, play, song

WAY = ([0.0, 0.7, 1.6, 3.4, 4.6, 6.0], [70.0, 79.0, 81.5, 82.0, 72.0, 71.0])


def _tone(pitch: np.ndarray, partials: Sequence[float] = (1, 0.5, 0.35, 0.2)) -> np.ndarray:
    phase = np.cumsum(2 * np.pi * 440 * 2 ** ((pitch - 69) / 12) / RATE)
    wave = np.sum([a * np.sin(n * phase) for n, a in enumerate(partials, start=1)], axis=0)
    ends = np.minimum(np.arange(len(wave)), np.arange(len(wave))[::-1]) / (0.01 * RATE)
    return np.asarray(0.2 * wave * np.minimum(1, ends), dtype=np.float32)


def _put(size: float, *clips: Tuple[float, np.ndarray]) -> np.ndarray:
    result = np.zeros(round(size * RATE), dtype=np.float32)
    for at, clip in clips:
        result[round(at * RATE) :][: len(clip)] += clip
    return result


def _siren() -> np.ndarray:
    return _tone(np.interp(np.arange(6 * RATE) / RATE, *WAY))


def _horn(gain: float = 1.0) -> np.ndarray:
    t = np.arange(round(1.4 * RATE)) / RATE
    return np.asarray(1.4 * gain * _tone(62.5 + 6 * np.exp(-t * 9), (1, 0.8, 0.6, 0.5, 0.3)))


def _shot(gain: float = 1.0, top: float = 1300, low: float = 300, seconds: float = 0.13) -> np.ndarray:
    t = np.linspace(0, 1, round(seconds * RATE))
    return np.asarray(1.5 * gain * _tone(69 + 12 * np.log2((low + (top - low) * np.exp(-4 * t)) / 440), (1, 0.3)))


def _error(found: Line, start: float) -> float:
    times = found.start + np.arange(len(found.pitch)) * found.step
    return float(np.percentile(np.abs(found.pitch - np.interp(times - start, *WAY)), 90))


def test_a_siren_that_crosses_two_stems_is_one_line() -> None:
    whole = _siren()
    fade = np.interp(np.arange(len(whole)) / RATE, [2.0, 2.3], [1, 0]).astype(np.float32)
    vocals, other = _put(10, (2, whole * fade)), _put(10, (2, whole * (1 - fade)))
    (found,) = find_sirens(vocals + other, RATE)
    assert found.start == pytest.approx(2, abs=0.08) and found.end == pytest.approx(8, abs=0.08)
    assert _error(found, 2) < 0.4
    parts = [*find_sirens(vocals, RATE), *find_sirens(other, RATE)]
    assert all(part.end - part.start < 4.5 for part in parts)


def test_a_repeated_horn_does_not_break_the_siren_beneath_it() -> None:
    horns = [(0.3, _horn()), (5.2, _horn(1.3)), (10.0, _horn(0.8))]
    mix = _put(12, (3, _siren()), *horns)
    clean = without_copies(mix, RATE, [at + 0.004 for at, _ in horns], 1.4)
    rest = clean - _put(12, (3, _siren()))
    assert np.sqrt(np.mean(rest[round(5.2 * RATE) : round(6.6 * RATE)] ** 2)) < 0.12 * np.sqrt(np.mean(_horn() ** 2))
    before, after = find_sirens(mix, RATE), find_sirens(clean, RATE)
    assert len(after) == 1 and after[0].end - after[0].start > 5.8 and _error(after[0], 3) < 0.4
    assert not any(item.end - item.start > 5.8 and _error(item, 3) < 0.4 for item in before)
    # A sound that appears once is not a copy of anything.
    assert without_copies(mix, RATE, [5.2], 1.4) is mix


def test_a_melody_a_chord_and_a_held_note_are_no_siren() -> None:
    steps = np.repeat([64, 69, 72, 65, 60, 67, 72, 64, 57, 62], round(0.4 * RATE)).astype(float)
    slurred = np.convolve(np.pad(steps, 700, mode="edge"), np.ones(1401) / 1401, mode="valid")
    held = _tone(np.full(4 * RATE, 74.0))
    assert find_sirens(_put(6, (1, _tone(steps))), RATE) == []
    assert find_sirens(_put(6, (1, _tone(slurred))), RATE) == []
    assert find_sirens(_put(6, (1, held)), RATE) == []
    assert find_sirens(_put(6, (1, held + _tone(np.full(4 * RATE, 78.0)))), RATE) == []
    assert find_sirens(np.zeros(4 * RATE), RATE) == [] and find_sirens(np.zeros(10), RATE) == []


@pytest.mark.parametrize("rest, sirens", [(1.6, 0), (0.5, 0), (0.02, 1)])
def test_a_tune_that_slides_between_long_notes_is_no_siren(rest: float, sirens: int) -> None:
    times, keys, now = [], [], 0.0
    for key in (60, 67, 64, 72):
        times += [now, now + rest]
        keys += [key, key]
        now += rest + 0.8
    seconds = np.arange(round(times[-1] * RATE)) / RATE
    line = _tone(np.interp(seconds, times, keys))
    assert len(find_sirens(_put(times[-1] + 2, (1, line)), RATE)) == sirens


ECHOES = [(1.0, 1.0), (1.36, 0.7), (1.72, 0.5), (1.9, 0.8), (2.26, 0.35)]


@pytest.mark.parametrize("sample_rate", [RATE, 2 * RATE])
def test_every_echo_of_a_shot_keeps_its_time_level_and_fall(sample_rate: int) -> None:
    wave = _put(4, *((at, _shot(gain)) for at, gain in ECHOES))
    if sample_rate != RATE:
        wave = np.repeat(wave, 2)
    found = find_shots(wave, sample_rate)
    offsets = [item.start - at for item, (at, _) in zip(found, ECHOES)]
    assert len(found) == len(ECHOES) and np.ptp(offsets) < 0.004 and abs(offsets[0]) < 0.03
    levels = np.array([item.level.max() for item in found])
    assert np.allclose(levels - levels[0], [20 * np.log10(gain) for _, gain in ECHOES], atol=1.0)
    assert found[0].pitch[0] - found[0].pitch[-1] > 12 and np.all(np.diff(found[0].pitch) <= 0)


def test_single_shots_drums_and_tunes_have_no_echoes() -> None:
    assert find_shots(_put(4, (1.0, _shot()), (2.0, _shot())), RATE) == []
    drums = [(at, _shot(1, 700, 55)) for at in (0.5, 1.0, 1.5, 2.0, 2.5)]
    assert find_shots(_put(4, *drums), RATE) == []
    tune = [(0.3 * i, _tone(np.full(round(0.25 * RATE), float(key)))) for i, key in enumerate((84, 72, 60) * 4)]
    assert find_shots(_put(4, *tune), RATE) == []


def test_a_line_plays_back_at_its_pitch_with_a_range_that_a_synth_reads(tmp_path: Path) -> None:
    lines = find_sirens(_put(8, (1, _siren())), RATE)
    midi = song()
    track = play_lines("Long siren", 81, lines, 60 / (120 * midi.resolution))
    midi.instruments = [track]
    report = write_midi(midi, tmp_path / "siren.mid")
    assert report["problems"] == [] and report["tracks"][0]["bend_range"] == 7 and len(track.notes) == 1
    (heard,) = find_sirens(play(midi, [track], RATE), RATE)
    assert _error(heard, 1) < 0.5


def test_only_the_pieces_of_a_line_are_removed() -> None:
    found = Line(1.0, 0.02, np.interp(np.arange(300) * 0.02, *WAY), np.zeros(300))
    pieces = [(75, 1.3, 1.45), (81, 2.5, 2.65), (94, 3.0, 3.1), (72, 5.7, 5.9)]
    music = [(50, 1.3, 1.45), (76, 2.5, 2.65), (82, 3.0, 4.2), (71, 8.0, 8.2), (70, 0.6, 1.1)]
    part = line("Other", pieces + music)
    result = without_pieces(part, [found])
    assert sorted((n.pitch, n.start, n.end) for n in result.notes) == sorted(music)
    assert len(part.notes) == 9 and without_pieces(line("Other", music), [found]).name == "Other"
    drums = pretty_midi.Instrument(0, is_drum=True)
    drums.notes = [pretty_midi.Note(90, 75, 1.3, 1.45)]
    assert without_pieces(drums, [found]) is drums


class _Check(sounds.MixCheck):
    def __init__(self, wave: np.ndarray) -> None:
        self.wave = stems.resample(wave, RATE, ev._RATE)
        self.ref = ev._features(self.wave)


@pytest.mark.parametrize("sung, found", [(False, True), (True, False), (None, False)])
def test_the_siren_replaces_its_pieces_unless_the_stem_is_sung(
    monkeypatch: pytest.MonkeyPatch, sung: Optional[bool], found: bool
) -> None:
    monkeypatch.setattr(stems, "play_tracks", play)
    monkeypatch.setattr(sounds, "play_tracks", play)
    whole = _siren()
    fade = np.interp(np.arange(len(whole)) / RATE, [2.0, 2.3], [1, 0]).astype(np.float32)
    pad = line("Other", [(48, 0.2, 1.8), (52, 9.0, 11.0)], 85)
    backing = play(song(pad), [pad], RATE)
    vocals, other = _put(12, (2, whole * fade)), _put(12, (2, whole * (1 - fade)), (0, backing))
    times = np.arange(0, 5.9, 0.15)
    cuts = [(round(float(np.interp(t + 0.05, *WAY))), 2 + float(t), 2.1 + float(t)) for t in times]
    midi = song(line("Cuts", cuts[:14], 81), line("Other", cuts[14:] + [(48, 0.2, 1.8), (52, 9.0, 11.0)], 85))
    references: List[StemReference] = [
        StemReference("vocals", vocals, RATE, ("Cuts",), ("Cuts",), sung=sung),
        StemReference("other", other, RATE, ("Other",), ("Other",)),
    ]
    result, after, report = try_edits(midi, references, _Check(vocals + other))
    tracks = {track.name: track for track in result.instruments}
    kept = [edit for edit in report if edit["edit"] == "Siren in one line" and edit["accepted"]]
    if not found:
        assert len(tracks["Cuts"].notes) == 14
        return
    (edit,) = kept
    assert edit["tracks"] == ["Long siren", "Other", "Cuts"] and edit["removed"] == len(cuts)
    assert len(tracks["Long siren"].notes) == 1 and len(tracks["Other"].notes) == 2 and not tracks["Cuts"].notes
    assert after[1].after == ("Other", "Long siren")
    assert edit["mix"]["after"]["pitch"] > edit["mix"]["before"]["pitch"]
