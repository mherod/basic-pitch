"""Programmed drums are rebuilt only where a kick repeats, and only if the result is closer alone and in the mix."""

from copy import deepcopy
from pathlib import Path
import shutil
from typing import Any, Dict, List, Tuple

import numpy as np
import pretty_midi
import pytest
from scipy import signal

from basic_pitch import performance_evaluation as ev
from basic_pitch import performance_sounds as sounds
from basic_pitch import performance_stems as stems
from basic_pitch.kit_check import KitCheck, band_error, band_levels, objection
from basic_pitch.performance_hits import RATE, audition_kits
from basic_pitch.performance_render import play_tracks
from basic_pitch.performance_stems import StemReference
from basic_pitch.performance_trials import Trials, _rebuild_drums
from basic_pitch.pulse_kit import (
    NoPulse,
    PulseKit,
    beat_clock,
    build_pulse_kit,
    find_pulse_kit,
    measure_delay,
    write_part,
)
from performance_synth import beat, fit, line, melody, play, song

BPM = 120
SECONDS = 24.0
STEP = 0.5
REST = range(16, 20)  # Beats without any drums.
QUIET = range(32, 40)  # Beats where the kick is duller and softer.


class Check(sounds.MixCheck):
    """Stand in for the decoded recording."""

    def __init__(self, wave: np.ndarray) -> None:
        self.wide = wave
        self.ref = ev._features(stems.resample(wave, RATE, ev._RATE))

    def recording(self) -> np.ndarray:
        return self.wide


@pytest.fixture(autouse=True)
def synth(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(stems, "play_tracks", play)
    monkeypatch.setattr(sounds, "play_tracks", play)


def _noise(seed: int, edges: Tuple[int, int], fade: float, seconds: float = 0.2) -> np.ndarray:
    wave = np.random.default_rng(seed).standard_normal(round(seconds * RATE))
    band = signal.sosfilt(signal.butter(4, edges, btype="bandpass", fs=RATE, output="sos"), wave)
    return np.asarray(band * np.exp(-np.arange(len(wave)) / RATE / fade))


def _kick(click: float = 0.35, seconds: float = 0.24) -> np.ndarray:
    t = np.arange(round(seconds * RATE)) / RATE
    body = np.sin(2 * np.pi * (52 * t + 5 * (1 - np.exp(-28 * t)))) * np.exp(-14 * t)
    body[:32] *= np.linspace(0, 1, 32)
    body[-320:] *= np.linspace(1, 0, 320)
    return np.asarray(body + click * np.pad(_noise(1, (900, 6000), 0.004, 0.02), (0, len(t) - round(0.02 * RATE))))


def _stem() -> Tuple[np.ndarray, Dict[str, List[float]]]:
    """Make a drum machine: a kick on each beat, a clap on every second one and a hat between."""
    wave = np.zeros(round(SECONDS * RATE))
    kick, dull, clap, hat = _kick(), 0.45 * _kick(0.0), 0.5 * _noise(2, (1200, 5000), 0.03), 0.3
    hat_wave = hat * _noise(3, (8000, 14000), 0.015, 0.1)
    placed: Dict[str, List[float]] = {"kick": [], "dull": [], "clap": [], "hat": []}

    def put(name: str, sound: np.ndarray, time: float) -> None:
        at = round(time * RATE)
        wave[at : at + len(sound)] += sound
        placed[name].append(at / RATE)

    for number in range(1, 46):
        if number in REST:
            continue
        late = 0.002 * np.cos(1.3 * number)
        quiet = number in QUIET
        put("dull" if quiet else "kick", dull if quiet else kick, STEP * number + late)
        if number % 2 == 0:
            put("clap", clap, STEP * number + late)
        put("hat", hat_wave, STEP * (number + 0.5))
    return wave.astype(np.float32), placed


@pytest.fixture(scope="module")
def machine() -> Tuple[np.ndarray, Dict[str, List[float]], PulseKit]:
    wave, placed = _stem()
    return wave, placed, find_pulse_kit(wave, beat_clock(song(beat(1), bpm=BPM)))


def test_kicks_come_out_of_the_stem_and_rests_stay_empty(machine: Tuple[Any, Any, PulseKit]) -> None:
    _, placed, kit = machine
    kicks = {key: [hit.time for hit in kit.hits if hit.key == key] for key in (35, 36)}
    assert len(kicks[36]) == len(placed["kick"]) and len(kicks[35]) == len(placed["dull"])
    for key, name in ((36, "kick"), (35, "dull")):
        # A kick may start a little after its first sample, but always by the same amount.
        off = np.array(kicks[key]) - placed[name]
        assert np.ptp(off) < 0.001 and abs(off.mean()) < 0.006
    times = np.array([hit.time for hit in kit.hits])
    assert not np.any((times > STEP * 16 - 0.01) & (times < STEP * 20 - 0.01))
    assert kit.report["kick_sounds"] == 2 and kit.report["similarity"] > 0.95 and kit.report["left_behind_db"] < -15


def test_sounds_under_a_kick_are_found_and_named(machine: Tuple[Any, Any, PulseKit]) -> None:
    _, placed, kit = machine
    others = [hit for hit in kit.hits if hit.key not in (35, 36)]
    for name, keys in (("clap", (37, 38, 39)), ("hat", (42, 46, 70))):
        found = np.array([hit.time for hit in others if hit.key in keys])
        near = [np.min(np.abs(found - time)) for time in placed[name]]
        assert np.mean(np.array(near) < 0.01) > 0.9, name
        assert len(found) <= 1.1 * len(placed[name]), name


def _clicks(times: np.ndarray, waves: List[np.ndarray]) -> np.ndarray:
    wave = np.zeros(round(SECONDS * RATE), dtype=np.float32)
    for i, time in enumerate(times):
        sound = waves[i % len(waves)]
        at = round(time * RATE)
        wave[at : at + len(sound)] += sound[: len(wave) - at]
    return wave


def test_stems_without_a_programmed_kick_are_refused() -> None:
    beats = beat_clock(song(beat(1), bpm=BPM))
    with pytest.raises(NoPulse, match="Too few low hits"):
        find_pulse_kit(np.zeros(RATE * 4, dtype=np.float32), beats)
    rng = np.random.default_rng(4)
    loose = 0.5 + np.cumsum(rng.uniform(0.3, 0.7, 40))
    with pytest.raises(NoPulse, match="beat"):
        find_pulse_kit(_clicks(loose, [_kick()]), beats)
    # A player's drum never gives the same wave twice.
    t = np.arange(round(0.2 * RATE)) / RATE
    played = [
        np.sin(2 * np.pi * rng.uniform(35, 105) * t + rng.uniform(0, 6)) * np.exp(-rng.uniform(8, 30) * t)
        for _ in range(40)
    ]
    with pytest.raises(NoPulse, match="share a waveform"):
        find_pulse_kit(_clicks(0.5 + 0.5 * np.arange(40), played), beats)


def test_the_general_midi_part_keeps_channel_time_and_level(machine: Tuple[Any, Any, PulseKit]) -> None:
    _, placed, kit = machine
    like = beat(1, 25)
    like.control_changes = [pretty_midi.ControlChange(7, 90, 0)]
    part = write_part(kit.hits, like)
    assert part.is_drum and part.program == 25 and part.name == "Drums" and part.control_changes == like.control_changes
    assert sorted(note.start for note in part.notes) == sorted(hit.time for hit in kit.hits)
    for key in {note.pitch for note in part.notes}:
        notes = sorted((n for n in part.notes if n.pitch == key), key=lambda n: n.start)
        assert all(a.end < b.start for a, b in zip(notes, notes[1:]))


def _play_zones(preset: Any, part: pretty_midi.Instrument, frames: int) -> np.ndarray:
    """Play one-shot samples as a synth does: the level follows the square of the velocity."""
    wave = np.zeros(frames)
    for note in part.notes:
        (zone,) = [
            z
            for z in preset.zones
            if z.keys[0] <= note.pitch <= z.keys[1] and z.velocities[0] <= note.velocity <= z.velocities[1]
        ]
        at = round(note.start * RATE)
        sound = zone.samples[: frames - at] * (note.velocity / 127) ** 2
        wave[at : at + len(sound)] += sound
    return wave


def test_layered_samples_play_the_stem_again_from_single_hits(machine: Tuple[Any, Any, PulseKit]) -> None:
    stem, _, kit = machine
    preset, part, layers = build_pulse_kit(kit, beat(1, 25))
    assert preset.bank == 128 and preset.program == 25 and sum(layers.values()) == len(preset.zones)
    assert len(preset.zones) < 0.5 * len(kit.hits)
    assert max(len(zone.samples) for zone in preset.zones) < 1.5 * RATE
    for key in {zone.root for zone in preset.zones}:
        edges = sorted(zone.velocities for zone in preset.zones if zone.root == key)
        assert edges[0][0] == 1 and all(a[1] + 1 == b[0] for a, b in zip(edges, edges[1:]))
    # No soft layer takes the headroom of the loudest one.
    peaks = [np.abs(zone.samples).max() for zone in preset.zones]
    assert max(peaks) <= 0.951 and max(peaks) < 1.8 * np.abs(preset.zones[0].samples).max() + 1
    played = _play_zones(preset, part, len(stem))
    gain = float(played @ stem / (played @ played))
    assert band_error(band_levels(stem, 16000), band_levels(gain * played, 16000)) < 0.15
    late = np.roll(played, 90)
    assert measure_delay(kit, stem, late) == pytest.approx(90 / RATE, abs=0.0005)


def _score(error: float = 0.3, **changes: Any) -> Dict[str, Any]:
    place = {"timing": 0.9, "coverage": 0.9, "missing_seconds": 0.1, "lag_ms": 0, "band_error": error}
    return {"lufs": -20.0, "stem": dict(place), "mix": dict(place), **changes}


def test_every_measurement_can_veto_a_kit() -> None:
    old, new = _score(0.3), _score(0.2)
    assert objection(old, new) is None
    assert "No closer" in str(objection(old, old))
    assert "loud" in str(objection(old, {**new, "lufs": -18.0}))
    for place, where in (("stem", "its stem"), ("mix", "full mix")):
        for change, told in (
            ({"band_error": 0.31}, "tone and level"),
            ({"timing": 0.88}, "attack match"),
            ({"coverage": 0.8}, "coverage"),
            ({"missing_seconds": 0.4}, "missing"),
            ({"lag_ms": 12}, "off the beat"),
        ):
            reason = str(objection(old, {**new, place: {**new[place], **change}}))
            assert told in reason and where in reason


def test_doubled_hits_and_filled_rests_raise_the_error_over_an_unchanged_band() -> None:
    drums, keys = beat(8, 16), line("Piano", melody(32), 85)
    midi = song(drums, keys)
    stem = play(midi, [drums], RATE)
    item = StemReference("drums", stem, RATE, ("Drums",), ("Drums",))
    check = KitCheck(item, midi, play(midi, [drums, keys], RATE))
    right = check.score(midi)
    assert right["stem"]["band_error"] < 0.05 and right["mix"]["band_error"] < 0.05
    doubled, filled = deepcopy(drums), deepcopy(drums)
    doubled.notes += [pretty_midi.Note(n.velocity, 38, n.start, n.end) for n in drums.notes if n.pitch == 36]
    filled.notes += [pretty_midi.Note(90, 42, 0.225 + 0.25 * i, 0.27 + 0.25 * i) for i in range(60)]
    for wrong in (doubled, filled):
        score = check.score(song(wrong, keys))
        assert all(score[place]["band_error"] > right[place]["band_error"] + 0.05 for place in ("stem", "mix"))
        assert objection(right, score) is not None


def _machine_part(snares: bool) -> pretty_midi.Instrument:
    """Make a steady kick with hats between. With ``snares``, each kick's ring was taken for one as well."""
    part = pretty_midi.Instrument(16, is_drum=True, name="Drums")
    for number in range(1, 45):
        if number in REST:
            continue
        time = STEP * number
        keys = [(36, time), (42, time + STEP / 2), *([(38, time + 0.09)] if snares else [])]
        part.notes += [pretty_midi.Note(100, key, at, at + 0.1) for key, at in keys]
    return part


def _trial(recorded: pretty_midi.Instrument, part: pretty_midi.Instrument) -> Tuple[Any, pretty_midi.Instrument]:
    keys = line("Piano", melody(44), 85)
    midi = song(part, keys)
    stem, whole = (fit(play(midi, tracks, RATE), SECONDS, RATE) for tracks in ([recorded], [recorded, keys]))
    item = StemReference("drums", stem, RATE, ("Drums",), ("Drums",))
    trials = Trials(midi, Check(whole))
    return trials, _rebuild_drums(trials, item, part, stem)


def test_snares_that_were_a_part_of_the_kick_are_removed() -> None:
    part = _machine_part(snares=True)
    trials, new = _trial(_machine_part(snares=False), part)
    (edit,) = trials.report
    assert edit["edit"] == "Repeated kick" and edit["accepted"], edit["reason"]
    assert edit["removed"] > 0 and not any(note.pitch in (37, 38, 40) for note in new.notes)
    assert new.is_drum and trials.midi.instruments[0] is new and len(part.notes) == 120
    for place in ("stem", "mix"):
        assert edit[place]["after"]["band_error"] < edit[place]["before"]["band_error"]


def test_a_right_part_and_a_stem_without_a_pulse_are_left_alone() -> None:
    part = _machine_part(snares=False)
    trials, new = _trial(part, part)
    assert new is part and not trials.report[0]["accepted"] and "No closer" in trials.report[0]["reason"]
    hats = deepcopy(part)
    hats.notes = [note for note in part.notes if note.pitch == 42]
    trials, new = _trial(hats, part)
    assert new is part and trials.report[0]["reason"].startswith("Not tried. ")


@pytest.mark.skipif(not shutil.which("fluidsynth"), reason="Needs FluidSynth")
def test_the_layered_kit_replaces_the_small_one_only_if_it_is_closer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(stems, "play_tracks", play_tracks)
    monkeypatch.setattr(sounds, "play_tracks", play_tracks)
    wave, placed = _stem()
    part = pretty_midi.Instrument(0, is_drum=True, name="Drums")
    for name, key in (("kick", 36), ("dull", 36), ("clap", 38), ("hat", 42)):
        part.notes += [pretty_midi.Note(90, key, time, time + 0.1) for time in placed[name]]
    keys = line("Piano", melody(40), 0)
    midi = song(part, keys)
    backing = fit(play_tracks(midi, [keys], RATE), SECONDS, RATE)
    wave = 0.2 * wave
    references = [
        StemReference("drums", wave, RATE, ("Drums",), ("Drums",)),
        StemReference("piano", backing, RATE, ("Piano",), ("Piano",)),
    ]
    font = tmp_path / "sounds.sf2"
    result, report = sounds.build_source_sounds(midi, references, font, Check(wave + backing), wave)
    layered = report["drums"]["layered"]
    assert layered["accepted"], layered["reason"]
    assert layered["stem"]["after"]["band_error"] < 0.2 and abs(layered["delay_ms"]) < 8
    assert result is not None and [track.name for track in result.instruments] == ["Drums", "Piano"]
    assert [path.name for path in tmp_path.iterdir()] == ["sounds.sf2"]
    # Without a repeated kick the small kit stays, and the report says why.
    loose = deepcopy(part)
    loose.notes = [note for note in part.notes if note.pitch == 42]
    hats = np.zeros_like(wave)
    for time in placed["hat"]:
        at = round(time * RATE)
        hats[at : at + 3200] += 0.06 * _noise(3, (8000, 14000), 0.015, 0.1)
    references[0] = StemReference("drums", hats, RATE, ("Drums",), ("Drums",))
    _, report = sounds.build_source_sounds(song(loose, keys), references, font, Check(hats + backing), hats)
    assert not report["drums"]["layered"]["accepted"] and "Not tried" in report["drums"]["layered"]["reason"]


TOMS = {41: 75.0, 43: 110.0, 45: 190.0, 48: 260.0}


def _toms(track: pretty_midi.Instrument, _: int = RATE) -> np.ndarray:
    """Play toms that differ in pitch and ring."""
    wave = np.zeros(round(13 * RATE), dtype=np.float32)
    t = np.arange(round(0.4 * RATE)) / RATE
    for note in track.notes:
        hertz = TOMS[note.pitch]
        at = round(note.start * RATE)
        wave[at : at + len(t)] += (note.velocity / 127) ** 2 * np.sin(2 * np.pi * hertz * t) * np.exp(-t * hertz / 12)
    return wave


@pytest.mark.parametrize("recorded", sorted(TOMS))
def test_a_kit_uses_the_closest_of_several_sounds(recorded: int) -> None:
    part = pretty_midi.Instrument(0, is_drum=True, name="Drums")
    part.notes = [pretty_midi.Note(90, 45, 0.5 + 0.5 * i, 0.6 + 0.5 * i) for i in range(20)]
    same = deepcopy(part)
    for note in same.notes:
        note.pitch = recorded
    ((_, best),) = audition_kits(part, _toms(same), _toms, [0])
    assert {note.pitch for note in best.notes} == {recorded}
    assert [note.start for note in best.notes] == [note.start for note in part.notes]


def test_bands_above_the_stems_own_range_are_left_out() -> None:
    assert band_levels(np.zeros(RATE, dtype=np.float32), 16000).shape == (100, 7)
    tone = np.sin(2 * np.pi * 12000 * np.arange(RATE) / RATE)
    full, cut = band_levels(tone, 16000), band_levels(tone, 11000)
    assert full[50].argmax() == 6 and full[50, 6] > 100 * max(1e-9, cut[50, 6])
