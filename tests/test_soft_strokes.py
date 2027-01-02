"""Soft strokes are added only where the recording repeats them, and never in a rest."""

from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pretty_midi
import pytest
from scipy import signal

from basic_pitch import performance_evaluation as ev
from basic_pitch import performance_sounds as sounds
from basic_pitch import performance_stems as stems
from basic_pitch.kit_check import band_levels
from basic_pitch.performance_hits import RATE
from basic_pitch.performance_rings import swell_noise
from basic_pitch.performance_stems import StemReference
from basic_pitch.performance_trials import Trials, _add_strokes
from basic_pitch.soft_strokes import (
    NoStrokes,
    SoftStrokes,
    compare_detail,
    detail_objection,
    find_alone,
    find_key,
    find_soft_strokes,
    search_both,
)
from performance_synth import fit, line, melody, play, song

SECONDS = 24.0
PULSE = 0.337
REST = range(28, 36)  # Strokes that the player leaves out.


class Check(sounds.MixCheck):
    """Stand in for the decoded recording."""

    def __init__(self, wave: np.ndarray) -> None:
        self.wide = wave
        self.ref = ev._features(stems.resample(wave, RATE, ev._RATE))

    def recording(self) -> np.ndarray:
        return self.wide


def _play(
    midi: pretty_midi.PrettyMIDI, tracks: Sequence[pretty_midi.Instrument], rate: int, fonts: Sequence[Path] = ()
) -> np.ndarray:
    """Play a shaker as bright as a real one. The usual test synth makes every small sound dull."""
    dull, bright = [], []
    for track in tracks:
        dull.append(deepcopy(track))
        dull[-1].notes = [note for note in track.notes if not (track.is_drum and note.pitch == 82)]
        bright += [note for note in track.notes if track.is_drum and note.pitch == 82]
    wave = play(midi, dull, rate)
    wave = np.pad(wave, (0, max(0, round(SECONDS * rate) - len(wave))))
    shaker = _noise(82, 5000, 0.12) * np.exp(-np.arange(round(0.12 * RATE)) / RATE / 0.03)
    for note in bright:
        _add(wave, note.start, 0.1 * (note.velocity / 127) ** 2 * shaker)
    return wave


@pytest.fixture(autouse=True)
def synth(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(stems, "play_tracks", _play)
    monkeypatch.setattr(sounds, "play_tracks", _play)


def _noise(seed: int, edge: int, seconds: float) -> np.ndarray:
    wave = np.random.default_rng(seed).standard_normal(round(seconds * RATE))
    return np.asarray(signal.sosfilt(signal.butter(5, edge, btype="highpass", fs=RATE, output="sos"), wave))


def _add(wave: np.ndarray, time: float, sound: np.ndarray) -> float:
    at = round(time * RATE)
    wave[at : at + len(sound)] += sound[: len(wave) - at]
    return at / RATE


def _brush() -> Tuple[np.ndarray, List[float]]:
    """Make a soft brush that alternates between two levels, drifts a little and rests once."""
    wave = np.zeros(round(SECONDS * RATE))
    t = np.arange(RATE // 4) / RATE
    stroke = _noise(5, 5000, 0.25) * np.minimum(t / 0.009, 1) * np.exp(-28 * t)
    numbers = [i for i in range(1, 68) if i not in REST]
    times = [_add(wave, PULSE * i + 0.001 * np.sin(i), stroke * (0.03 if i % 2 else 0.022)) for i in numbers]
    return wave.astype(np.float32), times


def _kit() -> pretty_midi.Instrument:
    """Make kicks and snares that leave room between them."""
    part = pretty_midi.Instrument(0, is_drum=True, name="Drums")
    for bar in range(8):
        for key, time in ((36, 0.5), (38, 1.9)):
            part.notes.append(pretty_midi.Note(100, key, 2.8 * bar + time, 2.8 * bar + time + 0.1))
    return part


def _search(wave: np.ndarray, played: np.ndarray) -> SoftStrokes:
    heard, ours = band_levels(wave, 16000), band_levels(played, 16000)
    return find_soft_strokes(wave, find_alone(heard, ours), heard, ours)


def test_every_stroke_is_found_and_the_rest_stays_empty() -> None:
    wave, times = _brush()
    found = _search(wave, np.zeros_like(wave))
    assert len(found.strokes) == len(times) and len(found.report["phrases"]) == 2
    off = np.array([stroke.time for stroke in found.strokes]) - times
    assert np.ptp(off) < 0.001 and abs(off.mean()) < 0.012
    levels = [stroke.level for stroke in found.strokes]
    assert np.median(levels[::2]) / np.median(levels[1::2]) == pytest.approx(0.03 / 0.022, rel=0.1)
    # A quarter of the strokes that sound alone never shaped the waveform.
    assert len(found.held_out) == pytest.approx(len(times) / 4, abs=2)


def test_strokes_under_louder_hits_are_found_too() -> None:
    wave, times = _brush()
    kit = fit(play(song(_kit()), [_kit()], RATE), SECONDS, RATE)
    found = _search(wave + 0.5 * kit, 0.5 * kit)
    near = [min(abs(stroke.time - time) for stroke in found.strokes) for time in times]
    assert np.mean(np.array(near) < 0.015) > 0.9
    assert all(min(abs(stroke.time - time) for time in times) < 0.015 for stroke in found.strokes)


def test_silence_loose_noise_and_strokes_that_the_part_has_are_refused() -> None:
    wave, times = _brush()
    silent = np.zeros_like(wave)
    with pytest.raises(NoStrokes, match="Nothing sounds"):
        _search(silent, silent)
    with pytest.raises(NoStrokes, match="Too few high strokes sound alone"):
        _search(wave, wave)
    loose = np.zeros(len(wave))
    for i, time in enumerate(times):
        _add(loose, time, 0.03 * _noise(i, 8100, 0.1))
    with pytest.raises(NoStrokes, match="waveform"):
        _search(loose.astype(np.float32), silent)


def test_the_recording_is_searched_if_separation_lost_some_strokes() -> None:
    whole, times = _brush()
    stem, silent = whole.copy(), np.zeros_like(whole)
    for time in times[-9:]:
        at = round(time * RATE)
        stem[at - 200 : at + RATE // 4] *= 0.02
    heard, ours = band_levels(stem, 16000), band_levels(silent, 16000)
    frames = find_alone(heard, ours)
    found, source = search_both(stem, whole, frames, heard, ours)
    assert source is whole and len(found.strokes) == len(times)
    found, source = search_both(whole, 0 * whole, frames, heard, ours)
    assert source is whole
    with pytest.raises(NoStrokes):
        search_both(silent, silent, frames, heard, ours)


def test_every_kind_of_detail_can_veto_the_strokes() -> None:
    old = {"strokes": 0.9, "held_out": 0.9, "rests": 0.2, "heard": 1}
    new = {"strokes": 0.5, "held_out": 0.5, "rests": 0.2, "heard": 40}
    assert detail_objection(old, new) is None
    for change, told in (
        ({"heard": 1}, "can be heard"),
        ({"strokes": 0.9}, "at the soft strokes"),
        ({"held_out": 0.95}, "held out"),
        ({"rests": 0.3}, "between the strokes"),
    ):
        assert told in str(detail_objection(old, {**new, **change}))


def test_a_filled_rest_counts_against_a_part() -> None:
    wave, times = _brush()
    found, heard = _search(wave, np.zeros_like(wave)), band_levels(wave, 16000)
    right = compare_detail(found, heard, heard)
    assert right["heard"] == len(times) and right["rests"] == right["strokes"] == right["held_out"] == 0
    filled = wave.copy()
    for i in REST:
        _add(filled, PULSE * i, wave[round(times[0] * RATE) :][: RATE // 5])
    worse = compare_detail(found, heard, band_levels(filled, 16000))
    assert worse["rests"] > 0.01 and "between" in str(
        detail_objection({**right, "heard": 0, "strokes": 1, "held_out": 1}, worse)
    )


def _trial(part: pretty_midi.Instrument, stem: np.ndarray) -> Tuple[Dict[str, Any], pretty_midi.Instrument, Trials]:
    keys = line("Piano", melody(44), 53)
    for note in keys.notes:
        note.velocity = 40
    midi = song(part, keys)
    whole = stem + fit(play(midi, [keys], RATE), SECONDS, RATE)
    trials = Trials(midi, Check(whole))
    new = _add_strokes(trials, StemReference("drums", stem, RATE, ("Drums",), ("Drums",)), part, stem)
    return trials.report[0], new, trials


def test_strokes_join_the_kit_at_their_own_level() -> None:
    wave, times = _brush()
    part = _kit()
    stem = wave + fit(play(song(part), [part], RATE), SECONDS, RATE)
    edit, new, trials = _trial(part, stem)
    assert edit["edit"] == "Soft strokes" and edit["accepted"], edit["reason"]
    assert trials.midi.instruments[0] is new and new.is_drum and new.program == part.program
    hits = {(note.pitch, note.start, note.velocity) for note in part.notes}
    assert hits < {(note.pitch, note.start, note.velocity) for note in new.notes}
    added = sorted((n for n in new.notes if n.pitch not in (36, 38)), key=lambda n: n.start)
    assert len({note.pitch for note in added}) == 1
    # Synths square the velocity.
    loud, soft = (np.median([n.velocity for n in added if round(n.start / PULSE) % 2 == odd]) for odd in (1, 0))
    assert (loud / soft) ** 2 == pytest.approx(0.03 / 0.022, rel=0.1)
    assert not any(PULSE * REST[0] - 0.1 < n.start < PULSE * REST[-1] + 0.1 for n in added)
    assert 0.9 * len(times) <= len(added) <= len(times)
    assert edit["detail"]["after"]["heard"] > 0.7 * len(times)


def test_a_kit_without_missing_strokes_is_left_alone() -> None:
    part = _kit()
    stem = fit(play(song(part), [part], RATE), SECONDS, RATE)
    edit, new, trials = _trial(part, stem)
    assert new is part and not edit["accepted"] and edit["reason"].startswith("Not tried. ")
    assert trials.midi.instruments[0] is part


def test_missing_strokes_take_the_key_of_those_that_the_part_has() -> None:
    wave, times = _brush()
    part = _kit()
    half = deepcopy(part)
    half.notes += [pretty_midi.Note(60, 44, time, time + 0.1) for time in times[:20]]
    covered = tuple(times[:20])
    found = SoftStrokes(_search(wave, np.zeros_like(wave)).strokes, (), covered, {})
    assert find_key(found, half) == 44 and find_key(found, part) is None


def _swells(starts: Sequence[float]) -> np.ndarray:
    wave = np.zeros(round(SECONDS * RATE))
    t = np.arange(round(1.4 * RATE)) / RATE
    rise = _noise(72, 3100, 1.4) * np.minimum(t, 1.2) ** 3 * np.minimum(1, (1.4 - t) / 0.1)
    for i, start in enumerate(starts):
        _add(wave, start, 0.05 * (1 - 0.15 * i) * rise)
    return wave.astype(np.float32)


def test_slow_swells_need_copies_and_keep_their_levels() -> None:
    starts = (2.0, 7.0, 12.0, 17.0)
    wave = _swells(starts)
    silent = np.zeros_like(wave)
    track = swell_noise(wave, silent)
    assert track is not None and track.program == 119 and len(track.notes) == len(starts)
    assert all(start < note.start + 0.3 and note.end > start + 1.3 for start, note in zip(starts, track.notes))
    tops = [max(c.value for c in track.control_changes if note.start <= c.time < note.end) for note in track.notes]
    assert tops == sorted(tops, reverse=True) and tops[-1] < 0.9 * tops[0]
    first = [c.value for c in track.control_changes if c.time < track.notes[0].end]
    assert first[len(first) // 3] < 0.6 * max(first)
    assert swell_noise(_swells(starts[:1]), silent) is None
    assert swell_noise(wave, wave) is None and swell_noise(silent, silent) is None
