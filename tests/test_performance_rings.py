"""A tuned kick rings on, and a reversed hit swells into the beat. A drum kit does neither."""

from pathlib import Path
from typing import Callable, List, Sequence, Set, Tuple

import numpy as np
import pretty_midi
import pytest
from scipy import signal

from basic_pitch import performance_evaluation as ev
from basic_pitch import performance_sounds as sounds
from basic_pitch import performance_stems as stems
from basic_pitch.performance_file import write_midi
from basic_pitch.performance_hits import RATE
from basic_pitch.performance_rings import find_climbs, match_level, reverse_hits, ring_kicks
from basic_pitch.performance_stems import StemReference
from basic_pitch.performance_trials import try_edits
from performance_synth import beat, fit, line, play, song

SECONDS = 18.0
RING = 440 * 2 ** ((41.3 - 69) / 12)


def _add(wave: np.ndarray, times: Sequence[float], clip: Callable[[], np.ndarray], level: float = 1.0) -> np.ndarray:
    result = wave.astype(np.float64)
    for time in times:
        at, sound = round(time * RATE), clip()
        result[at : at + len(sound)] += level * sound[: len(result) - at]
    return result.astype(np.float32)


def _ring(seconds: float = 0.42) -> np.ndarray:
    t = np.arange(round(seconds * RATE)) / RATE
    fade = np.minimum(1, np.minimum(t, t[::-1]) / 0.02) * np.exp(-t * 3)
    return np.asarray(0.12 * np.sin(2 * np.pi * RING * t) * fade)


def _kit() -> Tuple[pretty_midi.Instrument, np.ndarray, List[float]]:
    kit = beat(8)
    return kit, fit(play(song(kit), [kit], RATE), SECONDS, RATE), [n.start for n in kit.notes if n.pitch == 36]


def test_kicks_that_ring_get_one_tuned_tail_each() -> None:
    kit, dry, kicks = _kit()
    stem = _add(dry, kicks, _ring)
    tails = ring_kicks(kit, stem, dry)
    assert tails is not None and {note.pitch for note in tails.notes} == {41}
    # Two kicks a quarter of a second apart leave no room to hear the first one ring.
    apart = [t for t, following in zip(kicks, [*kicks[1:], 99.0]) if following - t > 0.3]
    assert np.allclose([n.start for n in tails.notes], apart, atol=0.05)
    for note in tails.notes:
        assert 0.25 < note.end - note.start < 0.6
        assert all(note.end < kick for kick in kicks if kick > note.start + 0.1)
    cents = tails.pitch_bends[0].pitch / 4096
    assert cents == pytest.approx(0.3, abs=0.12)
    levels = [c.value for c in tails.control_changes if c.number == 11][:18]
    assert levels[-1] < max(levels)


def test_a_dry_kick_a_bass_note_or_a_few_rings_add_nothing() -> None:
    kit, dry, kicks = _kit()
    assert ring_kicks(kit, dry, dry) is None
    stem = _add(dry, kicks, _ring)
    # The kit already rings, the bass owns the pitch, or only a few kicks ring.
    assert ring_kicks(kit, stem, stem) is None
    assert ring_kicks(kit, stem, dry, _add(np.zeros_like(dry), kicks, _ring, 2.0)) is None
    assert ring_kicks(kit, _add(dry, kicks[:5], _ring), dry) is None
    assert ring_kicks(kit, np.zeros_like(dry), dry) is None
    assert ring_kicks(line("Bass", [(36, 1.0, 2.0)]), stem, dry) is None


def _swell(pitched: bool, seconds: float = 1.1) -> np.ndarray:
    """Turn a decaying hit around, with a fixed noise so that each copy has one waveform."""
    t = np.arange(round(seconds * RATE)) / RATE
    noise = np.random.default_rng(7).standard_normal(len(t))
    noise = signal.sosfilt(signal.butter(2, 1500, btype="highpass", fs=RATE, output="sos"), noise)
    tone = np.sin(2 * np.pi * 175 * t) + np.sin(2 * np.pi * 196 * t) if pitched else np.zeros(len(t))
    return np.asarray((0.12 * tone + 0.12 * noise) * np.exp(-4.5 * t))[::-1]


TURNS = (3.6, 7.6, 13.6)


def _place(stem: np.ndarray, pitched: bool, ends: Sequence[float] = TURNS) -> np.ndarray:
    return _add(stem, [end - 1.1 for end in ends], lambda: _swell(pitched))


@pytest.mark.parametrize("pitched, name, keys", [(True, "Reversed hits", {53, 55}), (False, "Reversed noise", {60})])
def test_a_reversed_hit_swells_up_to_the_beat(pitched: bool, name: str, keys: Set[int]) -> None:
    stem = _place(np.zeros(round(SECONDS * RATE)), pitched)
    (track,) = reverse_hits(stem)
    assert track.name == name and {note.pitch for note in track.notes} == keys
    ends = sorted({round(note.end, 3) for note in track.notes})
    assert np.allclose(ends, TURNS, atol=0.05)
    first = [c.value for c in track.control_changes if c.number == 11 and c.time < TURNS[0]]
    assert first == sorted(first) and first[-1] > 3 * first[0]


def test_single_swells_crescendos_and_plain_hits_are_not_reversed() -> None:
    _, dry, _ = _kit()
    empty = np.zeros(round(SECONDS * RATE))
    assert reverse_hits(dry) == [] and reverse_hits(empty) == []
    assert reverse_hits(_place(empty, True, TURNS[:1])) == []
    roll = line("Drums", [])
    roll.is_drum = True
    roll.notes = [
        pretty_midi.Note(20 + 3 * i, 38, s + 0.06 * i, s + 0.06 * i + 0.05) for s in (2, 6, 10) for i in range(30)
    ]
    assert reverse_hits(fit(play(song(roll), [roll], RATE), SECONDS, RATE)) == []
    # Hits that decay have no climb, even when every copy is the same.
    decays = _add(empty, TURNS, lambda: _swell(True)[::-1])
    assert find_climbs(decays) == []


def test_the_new_track_is_set_to_the_level_in_the_stem() -> None:
    track = line("Ring", [(41, t, t + 0.4) for t in range(1, 9)])
    alone = fit(play(song(track), [track], RATE), 10, RATE)
    match_level(track, 0.4 * alone, alone)
    (volume,) = [c.value for c in track.control_changes if c.number == 7]
    assert volume == round(100 * 0.4**0.5)
    match_level(track, 0.7 * alone, alone, whole=True)
    assert [c.value for c in track.control_changes if c.number == 7] == [round(100 * 0.7**0.5)]


def test_noise_is_not_measured_against_the_kick_that_follows_it() -> None:
    track = line("Reversed noise", [(60, end - 1.1, end) for end in TURNS], 119)
    hiss = _place(np.zeros(round(SECONDS * RATE)), False)
    t = np.arange(round(0.3 * RATE)) / RATE
    kicks = _add(np.zeros_like(hiss), [end - 0.05 for end in TURNS], lambda: 0.9 * np.sin(2 * np.pi * 60 * t))
    match_level(track, 0.4 * hiss + kicks, hiss)
    (volume,) = [c.value for c in track.control_changes if c.number == 7]
    assert volume == pytest.approx(100 * 0.4**0.5, abs=2)


class _Check(sounds.MixCheck):
    def __init__(self, wave: np.ndarray) -> None:
        self.wave = stems.resample(wave, RATE, ev._RATE)
        self.ref = ev._features(self.wave)


def test_tails_join_the_drum_stem_and_leave_the_kit_alone(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(stems, "play_tracks", play)
    monkeypatch.setattr(sounds, "play_tracks", play)
    kit, dry, kicks = _kit()
    stem = _add(_place(dry, True), kicks, _ring)
    midi = song(kit)
    result, (drums,), report = try_edits(
        midi, [StemReference("drums", stem, RATE, ("Drums",), ("Drums",))], _Check(stem)
    )
    edits = {edit["edit"]: edit for edit in report}
    assert edits["Kick tails"]["accepted"], edits["Kick tails"]["reason"]
    assert edits["Reversed hits"]["accepted"], edits["Reversed hits"]["reason"]
    assert drums.after == ("Drums", "Kick tails", "Reversed hits")
    tracks = {track.name: track for track in result.instruments}
    hits = [sorted((n.pitch, n.start) for n in track.notes) for track in (tracks["Drums"], kit)]
    assert [pitch for pitch, _ in hits[0]] == [pitch for pitch, _ in hits[1]]
    assert np.allclose([time for _, time in hits[0]], [time for _, time in hits[1]], atol=0.02)
    assert write_midi(result, tmp_path / "drums.mid")["problems"] == []
    assert edits["Kick tails"]["stem"]["after"]["coverage"] > edits["Kick tails"]["stem"]["before"]["coverage"] + 0.1
