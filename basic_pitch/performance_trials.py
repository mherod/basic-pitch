"""Try the edits that the stems suggest, and keep only those that measurably help.

Each edit replaces one track. It plays alone against the stems it came from, then in the full
mix against the recording. It stays only if it is closer alone and the mix is no worse. An
edit that is refused leaves no trace in the performance, and the report says why.
"""

from concurrent.futures import ThreadPoolExecutor
from copy import copy
from dataclasses import dataclass, replace
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import pretty_midi
from pretty_midi import Instrument as Track
from pretty_midi import PrettyMIDI as Midi
from scipy import ndimage, signal

from basic_pitch import performance_evaluation as ev
from basic_pitch import performance_gestures as gestures
from basic_pitch.drum_fills import match_fills
from basic_pitch.kit_check import KitCheck, band_levels, levels_at, objection
from basic_pitch.performance_attacks import Attack, add_attacks, recover_attacks, restore_pool
from basic_pitch.performance_file import MELODIC
from basic_pitch.performance_hits import RATE, audition_kits, compare_hits, hit_match, shape_velocities
from basic_pitch.performance_horn import perform_horn
from basic_pitch.performance_picks import rock_guitars, settle_picks, shift_notes, sound_delay
from basic_pitch.performance_pulses import join_swells
from basic_pitch.performance_register import Line, find_harmony, settle_register, sing_harmony
from basic_pitch.performance_rings import match_level, reverse_hits, ring_kicks, swell_noise
from basic_pitch.performance_sounds import (
    MixCheck,
    _average,
    _harm,
    _own_tracks,
    _set_volume,
    _voice_track,
    swap_tracks,
)
from basic_pitch.performance_stems import (
    StemReference,
    compare_contours,
    followed,
    loudness,
    measure_loudness,
    play_stem,
    renamed,
    resample,
    track_melody,
)
from basic_pitch.performance_strikes import (
    align_strikes,
    find_attacks,
    match_strikes,
    scale_strikes,
    settle_kicks,
    split_strikes,
    tally,
)
from basic_pitch.pulse_kit import NoPulse, beat_clock, find_pulse_kit, write_part
from basic_pitch.soft_strokes import (
    KEYS,
    NoStrokes,
    compare_detail,
    detail_objection,
    find_alone,
    find_key,
    play_strokes,
    search_both,
)

_MIX = ("timing", "pitch", "coverage")
_LABELS = {
    "timing": "attack match",
    "pitch": "pitch match",
    "coverage": "sound coverage",
    "loud": "coverage of loud passages",
    "hits": "hit match",
    "melody": "melody match",
    "tone": "tone match",
}
_BANDS = (35, 80, 160, 315, 630, 1250, 2500, 5000, 9500, 15000)
_LATE = 0.1  # A soft bass can speak 90 ms after its note. A sound later than this is a swell.
_ACCENTS = (1.0, 0.5, 0.0)
_DRIVEN = (0.25, 0.35, 0.5, float("inf"))  # Drive guitar notes at least this long, in seconds.
STYLES = ("default", "rock")
# Every edit in the order it is tried, and what it looks for. The probe report lists all of them.
EDITS = {
    "Joined pulses": "Pieces of one bass swell that were transcribed as separate notes",
    "Octave of the melody": "Sung and bass notes an octave away from the melody in their stem",
    "Struck notes": "Picked and struck notes that start away from the attacks in their stem",
    "Recovered attacks": "Repeated picks that separation moved to another stem or made quieter",
    "Second voice": "A held harmony above the lead that the lead's own overtones cannot explain",
    "Rock sounds": "Muted and driven guitars and a picked bass for the same notes",
    "Siren in one line": "A long effect that was split between stems and notes",
    "Shots and echoes": "Short falling effects with quieter echoes",
    "Struck kicks": "Kick hits without a new attack, and kick bodies under other hits",
    "Hats under kicks": "Hats that sound at the same time as a louder kick",
    "Hit times": "Drum hits that sound early or late against the drum stem",
    "Matching hits": "Hits labelled differently from others with the same sound",
    "Repeated fills": "A fill that returns at another level",
    "Fading hits": "Hits whose level drifts from the recording",
    "Repeated kick": "A programmed kick that can be taken out of the stem to hear the rest of the kit",
    "Soft strokes": "A soft brush or shaker that repeats high above the kit",
    "Kick tails": "The held ring of a tuned kick",
    "Reversed hits": "Tones and noise that swell into a beat",
    "Noise swells": "Slow swells of a brush or cymbal that repeat",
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
    # The pitch match ignores octaves, and a lower note starts more softly. Neither is as plain to
    # hear as a note in the wrong octave.
    octave = (new.get("melody") or 0.0) - (old.get("melody") or 0.0)
    lost -= {key for key in lost if (old[key] or 0.0) - (new[key] or 0.0) < octave / 2}
    # The level and tone of each hit also depend on the kit, so allow them a little more.
    if "hits" in lost and (new["hits"] or 0.0) >= (old["hits"] or 0.0) - 2 * loss:
        lost.remove("hits")
    for key in old:
        if key in lost:
            return f"Lower {_LABELS[key]} against its stem"
    if "tone" in old and (new["tone"] or 0.0) < (old["tone"] or 0.0) + 0.002:
        return "No closer in tone to its stem"
    if _closeness(new) < _closeness(old) + gain:
        return "No clear gain against its stem"
    return None


def _closeness(scores: Mapping[str, Optional[float]]) -> float:
    return _average([value for key, value in scores.items() if key != "loud"])


def _worse(old: Mapping[str, Optional[float]], new: Mapping[str, Optional[float]]) -> Optional[str]:
    """Say how a change harms the full mix, or return None."""
    reason = _harm(old, new)
    if reason is None and _average(list(new.values())) < _average(list(old.values())):
        reason = "Further from the recording in the full mix"
    return reason


def _shares(wave: np.ndarray, rate: int) -> np.ndarray:
    """Return how a sound spreads over nine bands. The level cancels out, and so does the exact pitch."""
    frequency, power = signal.welch(wave, rate, nperseg=min(4096, len(wave)))
    bands = [float(power[(frequency >= a) & (frequency < b)].sum()) for a, b in zip(_BANDS, _BANDS[1:])]
    return np.asarray(np.sqrt(np.array(bands) / max(sum(bands), 1e-12)))


class _Heard(NamedTuple):
    """A render of a stem's tracks, with what can be measured before choosing a passage."""

    wave: np.ndarray
    features: ev._Features
    line: Optional[Line]


@dataclass(frozen=True)
class _Solo:
    """The recording that a group of tracks must match. Drums also have attacks to listen to.

    With a line, compare the melody in its own octave. With shares, compare the tone.
    """

    names: Tuple[str, ...]
    ref: ev._Features
    wide: Optional[np.ndarray] = None
    attacks: Sequence[float] = ()
    line: Optional[Line] = None
    role: str = "melody"
    shares: Optional[np.ndarray] = None

    def play(self, midi: Midi) -> np.ndarray:
        tracks = [track for track in midi.instruments if track.name in self.names and track.notes]
        return play_stem(midi, tracks, len(self.ref.active))

    def compare(
        self, old: Midi, new: Midi, wave: Optional[np.ndarray] = None
    ) -> Tuple[_Scores, _Scores, np.ndarray, Optional[str], float]:
        """Measure two versions where they differ. Also return the blocks heard, any objection and
        the change of level in dB, because a louder part can pass for a better one in the mix.

        A repaired fill is lost in the average of a whole song. Unless the change is everywhere,
        listen only to the passages that it touches. Pass the wave of the old version if it is known.
        """
        with ThreadPoolExecutor(2) as pool:
            waves = list(pool.map(self.play, (old, new) if wave is None else (new,)))
        waves = waves if wave is None else [wave, *waves]
        blocks = _differ(waves[0], waves[1], len(self.ref.chroma))
        sounding = np.count_nonzero(_crop(self.ref, blocks).active)
        whole = bool(sounding > 0.5 * np.count_nonzero(self.ref.active))
        if whole:
            blocks = np.ones_like(blocks)
        before, after = (self.measure(self.hear(sound), blocks) for sound in waves)
        change = loudness(waves[1], RATE) - loudness(waves[0], RATE)
        return before, after, blocks, _verdict(before, after, whole), round(change, 2)

    def hear(self, wave: np.ndarray) -> _Heard:
        low = resample(wave, RATE, ev._RATE)
        line = track_melody(low, self.role) if self.line is not None else None
        return _Heard(wave, ev._features(low, len(self.ref.active)), line)

    def measure(self, heard: _Heard, blocks: np.ndarray) -> _Scores:
        wave, played, line = heard
        scores = _score(self.ref, played, blocks)
        loud = _crop(self.ref, blocks).prominent
        scores["loud"] = round(float(_crop(played, blocks).active[loud].mean()), 4) if loud.any() else None
        if self.line is not None and line is not None:
            scores["melody"] = followed(compare_contours(self.line, line, np.repeat(blocks, ev._PITCH_STEP)))
        if self.shares is not None:
            scores["tone"] = round(float(np.dot(self.shares, _shares(wave, RATE))), 4)
        if self.wide is None:
            return scores
        del scores["pitch"]
        # Judge every version at the recording's own attacks, whichever hits it has.
        near = [time for time in self.attacks if blocks[min(len(blocks) - 1, int(time * 100) // ev._PITCH_STEP)]]
        probe = Track(0, is_drum=True)
        probe.notes = [pretty_midi.Note(100, 38, time, time + 0.05) for time in near]
        if near:
            scores["hits"] = hit_match(compare_hits(self.wide, wave, probe))
        return scores


@dataclass
class _Edit:
    """New tracks, the measurements so far, the blocks they change and any objection."""

    new: Sequence[Track]
    trial: Dict[str, Any]
    blocks: np.ndarray
    reason: Optional[str]


def _with(midi: Midi, tracks: Sequence[Track]) -> Midi:
    """Replace the tracks with the same names, and add the rest."""
    for track in tracks:
        midi = swap_tracks(midi, [track.name], [track])
    return midi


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

    def listen(self) -> ev._Features:
        """Return the full mix as it is now."""
        if self.heard is None:
            self.heard = self.check.listen(self.midi)
        return self.heard

    def attempt(self, name: str, solo: _Solo, new: Sequence[Track], details: Mapping[str, Any]) -> bool:
        """Play one edit alone and in the mix. Keep it if it helps alone and does no harm in the mix.

        The new tracks replace those with the same names, or join the performance.
        """
        return self.keep([[self.alone(name, solo, new, details)]])[0] is not None

    def alone(
        self,
        name: str,
        solo: _Solo,
        new: Sequence[Track],
        details: Mapping[str, Any],
        wave: Optional[np.ndarray] = None,
    ) -> _Edit:
        """Play one edit against its own stem. The wave is the stem's part as it is now, if known."""
        names = [track.name for track in new]
        before, after, blocks, reason, change = solo.compare(self.midi, _with(self.midi, new), wave)
        seconds = round(np.count_nonzero(blocks) * ev._PITCH_STEP / 100, 1)
        trial = {"edit": name, "track": names[0], **details, "seconds": seconds, "level_change_db": change}
        if len(names) > 1:
            trial["tracks"] = names
        trial["stem"] = {"before": before, "after": after}
        return _Edit(new, trial, blocks, reason)

    def keep(self, edits: Sequence[Sequence[_Edit]]) -> List[Optional[_Edit]]:
        """Play the edits that passed alone in the full mix. Report on each, and return those that stay.

        An edit is a list of versions, with the best one first. Try the best ones together. A part
        that moves onto the recording's clock on its own can clash with the parts that are still
        late. If they fail together, try each edit by itself, down to its last version.
        """
        ready = [versions[0] for versions in edits if versions[0].reason is None]
        together = len(ready) > 1 and self._mix(ready) is None
        kept: List[Optional[_Edit]] = []
        for versions in edits:
            chosen = versions[0] if together and versions[0].reason is None else None
            for version in versions if not together else ():
                version.reason = version.reason or self._mix([version])
                if version.reason is None:
                    chosen = version
                    break
            told = chosen or versions[0]
            if together and chosen:
                told.trial["together"] = [other.trial["track"] for other in ready]
            reason = told.reason or "Closer alone, and no worse in the mix"
            self.report.append({**told.trial, "accepted": chosen is not None, "reason": reason})
            kept.append(chosen)
        return kept

    def _mix(self, edits: Sequence[_Edit]) -> Optional[str]:
        """Put edits in the performance unless the full mix suffers. Then say how."""
        candidate = _with(self.midi, [track for edit in edits for track in edit.new])
        voices = [sum(bool(t.notes) and not t.is_drum for t in midi.instruments) for midi in (self.midi, candidate)]
        if voices[1] > max(MELODIC, voices[0]):
            return "No MIDI channel is free for another track"
        current, heard, ref = self.listen(), self.check.listen(candidate), self.check.ref
        # The average of a whole song would hide harm in the passage that a short edit changes.
        blocks = np.any([edit.blocks for edit in edits], axis=0)
        old, new = _score(ref, current, blocks), _score(ref, heard, blocks)
        for edit in edits:
            edit.trial["mix"] = {"before": old, "after": new}
        reason = _worse(old, new)
        if reason is None:
            self.midi, self.heard = candidate, heard
        return reason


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


def _louder(track: Track, change: float) -> Track:
    """Return the track louder by some dB, so that a new sound is not chosen for its level."""
    # A channel's level follows 40 log10(volume / 127), and starts at 100.
    volume = next((c.value for c in track.control_changes if c.number == 7), 100)
    return _set_volume(track, int(np.clip(round(volume * 10 ** (change / 40)), 1, 127)))


def _on_the_beat(midi: Midi, track: Track, level: float, frames: int) -> Tuple[Track, float]:
    """Start the notes earlier by the delay of their sound, and set a level. Return the delay in ms."""
    wave = play_stem(midi, [track], frames)
    delay = sound_delay(track, ev._features(resample(wave, RATE, ev._RATE), frames).attacks)
    timed = shift_notes(track, delay if abs(delay) < _LATE else 0.0)
    return _louder(timed, level - loudness(wave, RATE)), round(1000 * delay, 1)


def _settle_register(trials: Trials, references: Sequence[StemReference]) -> None:
    """Move sung and bass notes that play an octave away from their stem's melody.

    Play every move at once, then keep the phrases that are closer alone and no worse in the mix.
    """
    for item in references:
        if item.stem not in ("vocals", "bass") or item.stem == "vocals" and item.sung is False:
            continue
        tracks = [track for track in _own_tracks(item, trials.midi) if not track.is_drum]
        role = "bass" if item.stem == "bass" else "melody"
        low = resample(item.samples, item.rate, ev._RATE)
        line = track_melody(low, role) if tracks else (np.zeros(0), np.zeros(0, dtype=bool))
        solo = _Solo(tuple(track.name for track in tracks), ev._features(low), line=line, role=role)
        for track in tracks:
            new = settle_register(track, line)
            if new is track:
                continue
            versions = []
            # If no phrase passed, report on all of them.
            for version in _choose_phrases(trials, solo, track, new) or [new]:
                details = {"changed": len(_moved(track, version)), "proposed": len(_moved(track, new))}
                versions.append(trials.alone("Octave of the melody", solo, [version], details))
            trials.keep([versions])


def _moved(old: Track, new: Track) -> List[int]:
    """List the notes that have another pitch in the new version of a part."""
    return [i for i, (a, b) in enumerate(zip(old.notes, new.notes)) if a.pitch != b.pitch]


def _choose_phrases(trials: Trials, solo: _Solo, old: Track, new: Track) -> List[Track]:
    """Return the old part with the moved phrases that measure better alone, then with fewer of them.

    The mix of a few seconds also changes with whatever else plays there. So first allow each phrase
    a small loss in the mix, as the mix must still be no worse for all of them together. The second
    version has only the phrases that do no harm one by one.
    """
    phrases: List[List[int]] = []
    for i in sorted(_moved(old, new), key=lambda i: old.notes[i].start):
        if phrases and old.notes[i].start - old.notes[phrases[-1][-1]].end < 1:
            phrases[-1].append(i)
        else:
            phrases.append([i])
    candidate = _with(trials.midi, [new])
    alone = [solo.hear(solo.play(midi)) for midi in (trials.midi, candidate)]
    mixes = [trials.listen(), trials.check.listen(candidate)]
    results = [copy(old), copy(old)]
    for result in results:
        result.notes = list(old.notes)
    for phrase in phrases:
        blocks = np.zeros(len(solo.ref.chroma), dtype=bool)
        start, end = old.notes[phrase[0]].start - 0.2, max(old.notes[i].end for i in phrase) + 0.4
        blocks[max(0, int(start * 100) // ev._PITCH_STEP) : int(end * 100) // ev._PITCH_STEP + 1] = True
        before, after = (solo.measure(heard, blocks) for heard in alone)
        mix = [_score(trials.check.ref, heard, blocks) for heard in mixes]
        if _verdict(before, after, False) is not None:
            continue
        for result, harm in zip(results, (_harm(mix[0], mix[1], 0.03), _worse(mix[0], mix[1]))):
            for i in phrase if harm is None else ():
                result.notes[i] = new.notes[i]
    # The second version is a part of the first, so the number of notes tells them apart.
    sizes = [len(_moved(old, result)) for result in results]
    return [results[i] for i in range(2) if sizes[i] and sizes[i] not in sizes[:i]]


def _strike_notes(trials: Trials, references: Sequence[StemReference]) -> None:
    """Begin picked and struck notes at the attacks of their stem, all parts on the same clock."""
    edits = []
    for item in references:
        tracks = [track for track in _own_tracks(item, trials.midi) if not track.is_drum]
        # A singer connects syllables, so an attack inside a sung line is not a new note.
        if not tracks or item.stem == "vocals" and item.sung is not False:
            continue
        ref = ev._features(resample(item.samples, item.rate, ev._RATE))
        count = len(ref.active)
        solo = _Solo(tuple(track.name for track in tracks), ref)
        with ThreadPoolExecutor(3) as pool:
            waves = list(pool.map(lambda track: play_stem(trials.midi, [track], count), tracks))

        def audition(option: Tuple[float, bool]) -> Optional[_Edit]:
            changed, late, fewer = [], [], 0
            for old, wave in zip(tracks, waves):
                new = settle_picks(old, ref.attacks, *option)
                if new is not old:
                    fewer += len(old.notes) - len(new.notes)
                    new, delay = _on_the_beat(trials.midi, new, loudness(wave, RATE), count)
                    changed.append(new)
                    late.append(delay)
            if not changed:
                return None
            details = {"joined" if fewer > 0 else "added": abs(fewer), "sound_delay_ms": late, "accents": option[0]}
            return trials.alone("Struck notes", solo, changed, details, np.sum(waves, axis=0))

        # Full accents suit most parts. A bass that fades between them needs a smaller range.
        options = [
            (accent, renew) for renew in ((True, False) if item.stem == "bass" else (False,)) for accent in _ACCENTS
        ]
        with ThreadPoolExecutor(3) as pool:
            found = [edit for edit in pool.map(audition, options) if edit is not None]
        if found:
            order = sorted(found, key=lambda edit: -_closeness(edit.trial["stem"]["after"]))
            edits.append([edit for edit in order if edit.reason is None] or order[:1])
    trials.keep(edits)


def _add_harmony(trials: Trials, references: Sequence[StemReference]) -> List[StemReference]:
    """Give a second voice in the vocal stem its own track."""
    item = next((r for r in references if r.stem == "vocals" and r.sung is not False), None)
    tracks = [track for track in _own_tracks(item, trials.midi) if not track.is_drum]
    if item is None or not tracks:
        return list(references)
    lead = _voice_track(item, trials.midi) or tracks[0]
    low = resample(item.samples, item.rate, ev._RATE)
    extra = sing_harmony(lead, find_harmony(low, track_melody(low, "melody"), lead.notes))
    if extra is None or any(track.name == extra.name for track in trials.midi.instruments):
        return list(references)
    solo = _Solo((*(track.name for track in tracks), extra.name), ev._features(low))
    details = {"added": len(extra.notes), "times": [round(note.start, 2) for note in extra.notes]}
    if not trials.attempt("Second voice", solo, [extra], details):
        return list(references)
    return [renamed(r, (*r.after, extra.name)) if r is item else r for r in references]


def _play_rock(trials: Trials, references: Sequence[StemReference]) -> List[StemReference]:
    """Try muted and driven guitars with a picked bass. The notes stay as they are."""
    edits = []
    for item in references:
        family = {"guitar": range(24, 32), "bass": range(32, 40)}.get(item.stem, range(0))
        tracks = [track for track in _own_tracks(item, trials.midi) if not track.is_drum]
        track = next((track for track in tracks if track.program in family), None)
        if track is None:
            continue
        if item.stem == "guitar":
            options = [rock_guitars(track, hold) for hold in _DRIVEN]
        else:
            options = [[copy(track)]]
            options[0][0].program = 34
        ref = ev._features(resample(item.samples, item.rate, ev._RATE))
        size = len(ref.active) * RATE // 100
        wide = resample(item.samples, item.rate, RATE)[:size]
        names = {t.name for t in tracks} | {part.name for option in options for part in option}
        solo = _Solo(tuple(sorted(names)), ref, shares=_shares(wide, RATE))
        now, count = solo.play(trials.midi), len(ref.active)
        level = loudness(play_stem(trials.midi, [track], count), RATE)

        def delay(part: Track, program: int) -> float:
            same = copy(part)
            same.program = program
            return _on_the_beat(trials.midi, same, level, count)[1]

        def audition(option: List[Track]) -> _Edit:
            # Another sound can speak sooner or later. Keep each note as late as it sounds now. Curves
            # with a value every 10 ms cannot show a smaller difference, and it would blur a chord.
            late = [delay(part, part.program) - delay(part, track.program) for part in option]
            option = [shift_notes(part, ms / 1000 if 3 < abs(ms) < 30 else 0.0) for part, ms in zip(option, late)]
            gain = level - loudness(play_stem(trials.midi, option, count), RATE)
            sounds = {part.name: pretty_midi.program_to_instrument_name(part.program) for part in option}
            before = pretty_midi.program_to_instrument_name(track.program)
            details = {"sounds": sounds, "replaces": before, "sound_delay_ms": [round(ms, 1) for ms in late]}
            return trials.alone("Rock sounds", solo, [_louder(part, gain) for part in option], details, now)

        with ThreadPoolExecutor(3) as pool:
            found = list(pool.map(audition, options))
        # The options come with the most driven one first. If all are refused, report the closest in tone.
        closest = max(found, key=lambda edit: edit.trial["stem"]["after"]["tone"] or 0.0)
        edits.append([edit for edit in found if edit.reason is None] or [closest])
    result = list(references)
    for edit in trials.keep(edits):
        parts = [part.name for part in edit.new] if edit else []
        if len(parts) > 1:
            result = [renamed(r, (*r.after, *parts[1:])) if parts[0] in r.after else r for r in result]
    return result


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


def _rebuild_drums(trials: Trials, item: StemReference, part: Track, wide: np.ndarray) -> Track:
    """Write the drum part again around a programmed kick. Return it if it beats the settled part.

    The other edits correct one thing at a time, so none of them can repair a part that took the
    click of each kick for a snare. This one changes every hit at once, so it must also pass a
    stricter check of the whole kit at the same loudness.
    """
    midi, count = trials.midi, len(trials.check.ref.active)
    trial: Dict[str, Any] = {"edit": "Repeated kick", "track": part.name}

    def hear(track: Track, _: int = RATE) -> np.ndarray:
        return play_stem(midi, [track], count)

    try:
        kit = find_pulse_kit(wide, beat_clock(midi))
    except NoPulse as why:
        trials.report.append({**trial, "accepted": False, "reason": f"Not tried. {why}"})
        return part
    check = KitCheck(item, midi, trials.check.recording())
    old = check.score(midi)

    def finish(
        option: Tuple[Tuple[Dict[str, Any], Track], bool],
    ) -> Tuple[Track, Dict[str, Any], Dict[str, Any], Optional[str]]:
        (found, track), aligned = option
        track = shape_velocities(track, wide, hear(track), whole=True)
        if aligned:
            track = align_strikes(track, wide, hear(track))
        level = measure_loudness(check.play(_with(midi, [track])), RATE)
        track = _louder(track, old["lufs"] - level)
        new = check.score(_with(midi, [track]))
        return track, found, new, objection(old, new)

    options = audition_kits(write_part(kit.hits, part), wide, hear)[:2]
    # The hits are already on their own times, and a soft kick can lack the click that alignment follows.
    with ThreadPoolExecutor(2) as pool:
        versions = list(pool.map(finish, [(option, aligned) for option in options for aligned in (True, False)]))
    versions.sort(key=lambda v: (v[3] is not None, v[2]["stem"]["band_error"] + v[2]["mix"]["band_error"]))
    track, found, new, reason = versions[0]
    details = {"sound": found["sound"], **tally(part, track), "evidence": kit.report}
    return _keep_drums(trials, {**trial, **details}, part, track, (old, new), reason)


def _keep_drums(
    trials: Trials,
    trial: Mapping[str, Any],
    old: Track,
    new: Track,
    scores: Tuple[Mapping[str, Any], Mapping[str, Any]],
    reason: Optional[str],
) -> Track:
    """Report two checked versions of a drum part. Keep the new one unless there is a reason against it."""
    places = {place: {"before": scores[0][place], "after": scores[1][place]} for place in ("stem", "mix")}
    told = reason or "Closer alone and in the mix, at the same loudness"
    trials.report.append({**trial, "lufs": scores[1]["lufs"], **places, "accepted": reason is None, "reason": told})
    if reason is not None:
        return old
    trials.midi, trials.heard = _with(trials.midi, [new]), None
    return new


def _add_strokes(trials: Trials, item: StemReference, part: Track, wide: np.ndarray) -> Track:
    """Add a soft brush that repeats high above the kit. Return the part as it is if that is no closer.

    The usual measurements hardly notice such strokes. So they are also checked by themselves, and a rest
    that fills up counts against them.
    """
    midi, count = trials.midi, len(trials.check.ref.active)
    trial: Dict[str, Any] = {"edit": "Soft strokes", "track": part.name}

    def hear(track: Track) -> np.ndarray:
        return play_stem(midi, [track], count)

    stem = play_stem(midi, _own_tracks(item, midi), count)
    top, loud = item.rate / 2, loudness(wide, RATE)
    heard, before = band_levels(wide, top), levels_at(stem, loud, top)
    try:
        frames = find_alone(heard, before)
        song = trials.check.recording()
        best, source = search_both(wide, song, frames, heard, before)
    except NoStrokes as why:
        trials.report.append({**trial, "accepted": False, "reason": f"Not tried. {why}"})
        return part
    gain = 10 ** ((loudness(stem, RATE) - loud) / 20)
    old_detail, used = compare_detail(best, heard, before), find_key(best, part)
    options = []
    for key in KEYS:
        track = play_strokes(best.strokes, part, key, gain, wide, hear)
        played = play_stem(midi, [track, *(t for t in _own_tracks(item, midi) if t is not part)], count)
        detail = compare_detail(best, heard, levels_at(played, loud, top))
        # One texture should not change sound halfway, so the key that plays some of it already goes first.
        last = key != used or detail_objection(old_detail, detail) is not None
        options.append((last, detail["held_out"] + detail["strokes"], key, detail, track))
    _, _, key, detail, track = min(options, key=lambda option: option[:3])
    check = KitCheck(item, midi, song)
    old = check.score(midi)
    track = _louder(track, old["lufs"] - measure_loudness(check.play(_with(midi, [track])), RATE))
    scores = old, check.score(_with(midi, [track]))
    trial = {
        "edit": "Soft strokes",
        "track": part.name,
        "sound": KEYS[key],
        "source": "recording" if source is song else "stem",
        **tally(part, track),
        "evidence": best.report,
        "detail": {"before": old_detail, "after": detail},
    }
    reason = detail_objection(old_detail, detail) or objection(*scores)
    return _keep_drums(trials, trial, part, track, scores, reason)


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
    part = _rebuild_drums(trials, item, part, wide)
    part = _add_strokes(trials, item, part, wide)
    bass = next((resample(r.samples, r.rate, RATE) for r in references if r.stem == "bass"), None)
    played = play_stem(trials.midi, [part], len(ref.active))
    # A new track must stand as far above the kit as its sound does in the stem.
    scale = float(np.sqrt(np.mean(np.square(played)) / np.mean(np.square(wide)))) if np.any(played) else 1.0
    tails = ring_kicks(part, wide, played, bass)
    names = item.after
    extras = [("Kick tails", tails), *(("Reversed hits", track) for track in reverse_hits(wide))]
    for name, extra in [*extras, ("Noise swells", swell_noise(wide * scale, played))]:
        if extra is None:
            continue
        match_level(extra, wide * scale, play_stem(trials.midi, [extra], len(ref.active)))
        solo = replace(solo, names=(part.name, *names[len(item.after) :], extra.name))
        times = sorted({round(note.start, 2) for note in extra.notes})
        if trials.attempt(name, solo, [extra], {"added": len(times), "times": times}):
            names = (*names, extra.name)
    return [renamed(r, names) if r is item else r for r in references]


def try_edits(
    midi: Midi, references: Sequence[StemReference], check: MixCheck, style: str = "default"
) -> Tuple[Midi, List[StemReference], List[Dict[str, Any]]]:
    """Correct octaves and attacks, recover lost notes, trace effects and settle the drum hits.

    The rock style also tries other guitar and bass sounds for the same notes. Return the
    performance, its stems and a report of every edit.
    """
    if style not in STYLES:
        raise ValueError(f"Unknown render style: {style}")
    trials = Trials(midi, check)
    _join_pulses(trials, references)
    _settle_register(trials, references)
    _strike_notes(trials, references)
    references = _recover(trials, references)
    references = _add_harmony(trials, references)
    if style == "rock":
        references = _play_rock(trials, references)
    references = _trace_effects(trials, references)
    references = _settle_drums(trials, references)
    return trials.midi, references, trials.report
