"""Try the edits that the stems suggest, and keep only those that measurably help.

Each edit replaces one track. It plays alone against the stems it came from, then in the full
mix against the recording. It stays only if it is closer alone and the mix is no worse. An
edit that is refused leaves no trace in the performance, and the report says why.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pretty_midi
from pretty_midi import Instrument as Track
from pretty_midi import PrettyMIDI as Midi
from scipy import ndimage

from basic_pitch import performance_evaluation as ev
from basic_pitch import performance_gestures as gestures
from basic_pitch.drum_fills import match_fills
from basic_pitch.performance_attacks import Attack, add_attacks, recover_attacks, restore_pool
from basic_pitch.performance_file import MELODIC
from basic_pitch.performance_hits import RATE, _distance, compare_hits
from basic_pitch.performance_horn import perform_horn
from basic_pitch.performance_pulses import join_swells
from basic_pitch.performance_rings import match_level, reverse_hits, ring_kicks
from basic_pitch.performance_sounds import MixCheck, _average, _harm, _own_tracks, swap_tracks
from basic_pitch.performance_stems import StemReference, play_stem, renamed, resample
from basic_pitch.performance_strikes import (
    align_strikes,
    find_attacks,
    match_strikes,
    scale_strikes,
    settle_kicks,
    split_strikes,
    tally,
)

_MIX = ("timing", "pitch", "coverage")
_LABELS = {
    "timing": "attack match",
    "pitch": "pitch match",
    "coverage": "sound coverage",
    "loud": "coverage of loud passages",
    "hits": "hit match",
}

_Scores = Dict[str, Optional[float]]


def _crop(features: ev._Features, blocks: np.ndarray) -> ev._Features:
    """Keep some blocks of 40 ms, the step between two chroma frames."""
    blocks = np.pad(blocks[: len(features.chroma)], (0, max(0, len(features.chroma) - len(blocks))))
    frames = np.repeat(blocks, ev._PITCH_STEP)[: len(features.active)]
    chroma = features.chroma[blocks]
    return ev._Features(features.active[frames], features.prominent[frames], features.attacks[frames], chroma)


def _score(ref: ev._Features, played: ev._Features, blocks: np.ndarray) -> _Scores:
    """Measure only the given blocks."""
    ref = _crop(ref, blocks)
    found = ev._measure(ref, _crop(played, blocks), 0, len(ref.active))
    return {key: found[key] for key in _MIX}


def _differ(a: np.ndarray, b: np.ndarray, blocks: int) -> np.ndarray:
    """Mark blocks in which two renders at RATE differ, with 0.4 seconds on both sides."""
    size = ev._PITCH_STEP * RATE // 100
    gap = np.pad(b - a, (0, max(0, blocks * size - len(a))))[: blocks * size].reshape(blocks, size)
    level = np.sqrt(np.mean(gap**2, axis=1))
    marked = level > 0.02 * max(float(np.sqrt(np.mean(np.square(b)))), 1e-6)
    return np.asarray(ndimage.binary_dilation(marked, iterations=10))


def _verdict(old: Mapping[str, Optional[float]], new: Mapping[str, Optional[float]], whole: bool) -> Optional[str]:
    """Say why a version is no better alone, or return None. A short passage needs a larger gain."""
    gain, loss = (0.002, 0.01) if whole else (0.01, 0.02)
    lost = {key for key, value in old.items() if value is not None and (new[key] or 0.0) < value - loss}
    # A stray note that filled a dip or a tail adds coverage. Losing it is no harm while the
    # louder parts of the stem are still played.
    if "coverage" in lost and "loud" not in lost:
        lost.remove("coverage")
    # Pitch counts only where both sound. A passage that was mostly silent had little to get wrong,
    # so judge how much of it now sounds at a matching pitch.
    if "pitch" in lost and (new["coverage"] or 0.0) > 2 * (old["coverage"] or 0.0):
        matching = [(scores["coverage"] or 0.0) * (scores["pitch"] or 0.0) for scores in (old, new)]
        if matching[1] > matching[0] + gain:
            lost.remove("pitch")
    # The level and tone of each hit also depend on the kit, so allow them a little more.
    if "hits" in lost and (new["hits"] or 0.0) >= (old["hits"] or 0.0) - 2 * loss:
        lost.remove("hits")
    for key in old:
        if key in lost:
            return f"Lower {_LABELS[key]} against its stem"
    means = [_average([value for key, value in scores.items() if key != "loud"]) for scores in (old, new)]
    if means[1] < means[0] + gain:
        return "No clear gain against its stem"
    return None


@dataclass(frozen=True)
class _Solo:
    """The recording that a group of tracks must match. Drums also have attacks to listen to."""

    names: Tuple[str, ...]
    ref: ev._Features
    wide: Optional[np.ndarray] = None
    attacks: Sequence[float] = ()

    def _play(self, midi: Midi) -> np.ndarray:
        tracks = [track for track in midi.instruments if track.name in self.names and track.notes]
        return play_stem(midi, tracks, len(self.ref.active))

    def compare(self, old: Midi, new: Midi) -> Tuple[_Scores, _Scores, np.ndarray, Optional[str]]:
        """Measure two versions where they differ. Also return the blocks heard, and any objection.

        A repaired fill is lost in the average of a whole song. Unless the change is everywhere,
        listen only to the passages that it touches.
        """
        with ThreadPoolExecutor(2) as pool:
            waves = list(pool.map(self._play, (old, new)))
        blocks = _differ(waves[0], waves[1], len(self.ref.chroma))
        sounding = np.count_nonzero(_crop(self.ref, blocks).active)
        whole = bool(sounding > 0.5 * np.count_nonzero(self.ref.active))
        if whole:
            blocks = np.ones_like(blocks)
        before, after = (self._measure(wave, blocks) for wave in waves)
        return before, after, blocks, _verdict(before, after, whole)

    def _measure(self, wave: np.ndarray, blocks: np.ndarray) -> _Scores:
        played = ev._features(resample(wave, RATE, ev._RATE), len(self.ref.active))
        scores = _score(self.ref, played, blocks)
        loud = _crop(self.ref, blocks).prominent
        scores["loud"] = round(float(_crop(played, blocks).active[loud].mean()), 4) if loud.any() else None
        if self.wide is None:
            return scores
        del scores["pitch"]
        # Judge every version at the recording's own attacks, whichever hits it has.
        near = [time for time in self.attacks if blocks[min(len(blocks) - 1, int(time * 100) // ev._PITCH_STEP)]]
        probe = Track(0, is_drum=True)
        probe.notes = [pretty_midi.Note(100, 38, time, time + 0.05) for time in near]
        if near:
            scores["hits"] = round(max(0.0, 1 - _distance(compare_hits(self.wide, wave, probe)) / 30), 4)
        return scores


class Trials:
    """The performance so far, with the sound of the mix that the next edit must not harm."""

    def __init__(self, midi: Midi, check: MixCheck) -> None:
        self.midi = midi
        self.check = check
        self.heard: Optional[ev._Features] = None
        self.report: List[Dict[str, Any]] = []

    @property
    def tick(self) -> float:
        """The length of one MIDI tick in the saved file."""
        return 60 / float(self.midi.get_tempo_changes()[1][0] * self.midi.resolution)

    def attempt(self, name: str, solo: _Solo, new: Sequence[Track], details: Mapping[str, Any]) -> bool:
        """Play one edit alone and in the mix. Keep it if it helps alone and does no harm in the mix.

        The new tracks replace those with the same names, or join the performance.
        """
        names = [track.name for track in new]
        candidate = self.midi
        for track in new:
            candidate = swap_tracks(candidate, [track.name], [track])
        before, after, blocks, reason = solo.compare(self.midi, candidate)
        seconds = round(np.count_nonzero(blocks) * ev._PITCH_STEP / 100, 1)
        trial = {"edit": name, "track": names[0], **details, "seconds": seconds}
        if len(names) > 1:
            trial["tracks"] = names
        trial["stem"] = {"before": before, "after": after}
        voices = [sum(bool(t.notes) and not t.is_drum for t in midi.instruments) for midi in (self.midi, candidate)]
        if voices[1] > max(MELODIC, voices[0]):
            reason = "No MIDI channel is free for another track"
        if reason is None:
            if self.heard is None:
                self.heard = self.check.listen(self.midi)
            heard, ref = self.check.listen(candidate), self.check.ref
            # The average of a whole song would hide harm in the passage that a short edit changes.
            old_mix, new_mix = _score(ref, self.heard, blocks), _score(ref, heard, blocks)
            trial["mix"] = {"before": old_mix, "after": new_mix}
            reason = _harm(old_mix, new_mix)
            if reason is None and _average(list(new_mix.values())) < _average(list(old_mix.values())):
                reason = "Further from the recording in the full mix"
            if reason is None:
                self.midi, self.heard = candidate, heard
        accepted = reason is None
        self.report.append({**trial, "accepted": accepted, "reason": reason or "Closer alone, and no worse in the mix"})
        return accepted


def _heard_elsewhere(references: Sequence[StemReference], found: Sequence[Attack]) -> List[StemReference]:
    """Leave a recovered note out of a stem's comparison where its sound is in another stem."""
    spans: Dict[str, List[Tuple[float, float]]] = {item.stem: [] for item in references}
    for attack in found:
        start, end = attack.note.start, attack.note.end
        power = {}
        for item in references:
            clip = item.samples[round(start * item.rate) : round(min(end, start + 0.2) * item.rate)]
            if item.stem != "drums":
                power[item.stem] = float(np.mean(np.square(clip, dtype=np.float64))) if len(clip) else 0.0
        home = next((item.stem for item in references if attack.track in item.after), "")
        loudest = max(power, key=lambda stem: power[stem], default="")
        if home not in power or loudest == home:
            continue
        spans[loudest].append((start, end))
        if power[home] < 0.1 * power[loudest]:
            spans[home].append((start, end))
    return [replace(item, ignored=(*item.ignored, *spans[item.stem])) for item in references]


def _recover(trials: Trials, references: Sequence[StemReference]) -> List[StemReference]:
    """Add attacks that another stem or the separation swallowed, one track at a time."""
    references = list(references)
    # A singer's syllables are not picked notes, so they can neither match nor lend a pitch.
    stems = [r for r in references if r.stem != "drums" and (r.stem != "vocals" or r.sung is False)]
    tracks = [track for item in stems for track in _own_tracks(item, trials.midi) if not track.is_drum]
    if not tracks:
        return references
    names = {item.stem for item in stems}
    waves = {item.stem: resample(item.samples, item.rate, ev._RATE) for item in references}
    # What the other stems hold must not come back from the mix as a pitched attack.
    others = [wave for stem, wave in waves.items() if stem not in names]
    rest = np.sum(others, axis=0) if others else None
    pool = restore_pool(np.sum([waves[item.stem] for item in stems], axis=0), rest, trials.check.wave)
    found = recover_attacks(tracks, pool)
    if not found:
        return references
    solo = _Solo(tuple(track.name for track in tracks), ev._features(pool))
    for track in tracks:
        ours = [attack for attack in found if attack.track == track.name]
        details = {
            "added": len(ours),
            "times": [round(attack.note.start, 2) for attack in ours],
            "similarity": round(float(np.mean([attack.similarity for attack in ours])), 3) if ours else None,
        }
        if ours and trials.attempt("Recovered attacks", solo, [add_attacks(track, ours)], details):
            references = _heard_elsewhere(references, ours)
    return references


def _join_pulses(trials: Trials, references: Sequence[StemReference]) -> None:
    """Join the pieces of each bass swell that a decoder split."""
    item = next((r for r in references if r.stem == "bass"), None)
    tracks = [track for track in _own_tracks(item, trials.midi) if not track.is_drum]
    if item is None or not tracks:
        return
    solo = _Solo(tuple(track.name for track in tracks), ev._features(resample(item.samples, item.rate, ev._RATE)))
    for track in tracks:
        new = join_swells(track, item.samples, item.rate)
        if new is not track:
            trials.attempt("Joined pulses", solo, [new], {"joined": len(track.notes) - len(new.notes)})


def _trace_effects(trials: Trials, references: Sequence[StemReference]) -> List[StemReference]:
    """Play a long siren, or a shot with echoes, as one bent sound where a decoder left pieces of it."""
    references = list(references)
    other = next((r for r in references if r.stem == "other"), None)
    if other is None:
        return references
    # A separator moves an effect between these two stems. A singer's slides are no effect.
    group = [other, *(r for r in references if r.stem == "vocals" and r.sung is False)]
    clips = [resample(item.samples, item.rate, gestures.RATE) for item in group]
    size = max(len(clip) for clip in clips)
    effects = np.sum([np.pad(clip, (0, size - len(clip))) for clip in clips], axis=0)
    ref = ev._features(resample(effects, gestures.RATE, ev._RATE))
    horn = perform_horn(effects, gestures.RATE)
    if horn is not None:
        starts, seconds = [n.start for n in horn.notes], float(np.median([n.end - n.start for n in horn.notes]))
        effects = gestures.without_copies(effects, gestures.RATE, starts, seconds)
    target = resample(effects, gestures.RATE, RATE)
    for name, track_name, program, lines in (
        ("Siren in one line", "Long siren", 81, gestures.find_sirens(effects, gestures.RATE)),
        ("Shots and echoes", "Falling shots", 87, gestures.find_shots(effects, gestures.RATE)),
    ):
        if not lines:
            continue
        own = [track for item in group for track in _own_tracks(item, trials.midi) if not track.is_drum]
        effect = gestures.play_lines(track_name, program, lines, trials.tick)
        cleaned = [(track, gestures.without_pieces(track, lines)) for track in own]
        fewer = [new for old, new in cleaned if new is not old]
        frames = len(ref.active)
        stems = play_stem(trials.midi, own, frames)
        wide = np.pad(target, (0, max(0, len(stems) - len(target))))[: len(stems)]
        scale = float(np.sqrt(np.mean(np.square(stems)) / max(float(np.mean(np.square(wide))), 1e-12))) or 1.0
        match_level(effect, wide * scale, play_stem(trials.midi, [effect], frames), whole=True)
        removed = sum(len(old.notes) - len(new.notes) for old, new in cleaned)
        details = {"added": len(lines), "removed": removed, "times": [round(line.start, 2) for line in lines]}
        solo = _Solo((*(track.name for track in own), track_name), ref)
        if trials.attempt(name, solo, [effect, *fewer], details):
            references = [renamed(r, (*r.after, track_name)) if r is other else r for r in references]
            group = [r for r in references if r.stem in {item.stem for item in group}]
            other = next(r for r in group if r.stem == "other")
    return references


def _settle_drums(trials: Trials, references: Sequence[StemReference]) -> List[StemReference]:
    """Correct the times, labels, fills and levels of the drum hits, one kind of change at a time.

    Then add what no kit holds: the ring of a tuned kick, and hits that swell into the beat.
    """
    references = list(references)
    item = next((r for r in references if r.stem == "drums"), None)
    drums = [track for track in _own_tracks(item, trials.midi) if track.is_drum]
    if item is None or not drums:
        return references
    part = drums[0]
    wide = resample(item.samples, item.rate, RATE)
    ref = ev._features(resample(item.samples, item.rate, ev._RATE))
    solo = _Solo((part.name,), ref, wide, find_attacks(wide))
    edits: Sequence[Tuple[str, Callable[[Track], Track]]] = (
        ("Struck kicks", lambda track: settle_kicks(track, wide)),
        ("Hats under kicks", lambda track: split_strikes(track, wide)),
        ("Hit times", lambda track: align_strikes(track, wide, play_stem(trials.midi, [track], len(ref.active)))),
        ("Matching hits", lambda track: match_strikes(track, wide)),
        ("Repeated fills", lambda track: match_fills(track, wide)),
        ("Fading hits", lambda track: scale_strikes(track, wide)),
    )
    for name, edit in edits:
        new = edit(part)
        changes = tally(part, new)
        if any(changes.values()) and trials.attempt(name, solo, [new], changes):
            part = new
    bass = next((resample(r.samples, r.rate, RATE) for r in references if r.stem == "bass"), None)
    played = play_stem(trials.midi, [part], len(ref.active))
    # A new track must stand as far above the kit as its sound does in the stem.
    scale = float(np.sqrt(np.mean(np.square(played)) / np.mean(np.square(wide)))) if np.any(played) else 1.0
    tails = ring_kicks(part, wide, played, bass)
    names = item.after
    for name, extra in [("Kick tails", tails), *(("Reversed hits", track) for track in reverse_hits(wide))]:
        if extra is None:
            continue
        match_level(extra, wide * scale, play_stem(trials.midi, [extra], len(ref.active)))
        solo = replace(solo, names=(part.name, *names[len(item.after) :], extra.name))
        times = sorted({round(note.start, 2) for note in extra.notes})
        if trials.attempt(name, solo, [extra], {"added": len(times), "times": times}):
            names = (*names, extra.name)
    return [renamed(r, names) if r is item else r for r in references]


def try_edits(
    midi: Midi, references: Sequence[StemReference], check: MixCheck
) -> Tuple[Midi, List[StemReference], List[Dict[str, Any]]]:
    """Join split bass notes, recover lost attacks, trace effects and settle the drum hits.

    Return the performance, its stems and a report of every edit.
    """
    trials = Trials(midi, check)
    _join_pulses(trials, references)
    references = _recover(trials, references)
    references = _trace_effects(trials, references)
    references = _settle_drums(trials, references)
    return trials.midi, references, trials.report
