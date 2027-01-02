"""Play a separated singing performance with one recorded sound per MIDI attack.

The score for the sampler uses a key and a velocity as an address. A SoundFont
zone plays that address at its original speed, including consonants, slides and
vibrato. The editable performance keeps the singer's pitches and dynamics.
"""

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from pretty_midi import ControlChange, Instrument, Note, PrettyMIDI

from basic_pitch import soundfont as sf2


@dataclass
class _Slice:
    note: Note
    start: int
    stop: int
    audio: np.ndarray
    peak: float
    key: int = 0
    velocity: int = 0


def _attacks(midi: PrettyMIDI, part: Instrument, duration: float) -> List[Note]:
    """A chord in the transcription still has just one onset in the recorded stem."""
    attacks: Dict[int, Note] = {}
    for note in sorted(part.notes, key=lambda n: (n.start, -n.velocity)):
        if not 0 <= note.start < min(note.end, duration):
            continue
        tick = int(midi.time_to_tick(note.start))
        if tick in attacks:
            old = attacks[tick]
            note = Note(old.velocity, old.pitch, old.start, max(old.end, note.end))
        attacks[tick] = note
    return list(attacks.values())


def _boundaries(midi: PrettyMIDI, notes: Sequence[Note], wave: np.ndarray, rate: int) -> List[Tuple[int, int]]:
    """Find quiet joins on the actual MIDI clock. Leave breaths at the edges of a phrase."""
    duration = len(wave) / rate

    def tick(seconds: float) -> int:
        return int(midi.time_to_tick(min(duration, max(0.0, seconds))))

    # Extend the tempo map once for a score built in memory. PrettyMIDI would otherwise
    # rebuild its entire lookup table at every successive cut.
    last = tick(duration)
    midi.tick_to_time(last)
    hop = max(1, round(0.001 * rate))
    energy = np.add.reduceat(np.einsum("ij,ij->i", wave, wave), np.arange(0, len(wave), hop))
    power = np.convolve(energy, np.ones(7), mode="same")
    # Look for a sustained drop in energy, so a single glottal pulse can't create a rest.
    level = np.convolve(energy, np.ones(45), mode="same")
    quiet = level < max(float(np.percentile(level, 99)) * 0.001, float(level.max()) * 0.0001)

    def cut(low: float, high: float, target: float) -> int:
        first, final = tick(low), tick(high)
        if first >= final:
            return tick(target)
        # Look no more finely than the millisecond energy measurement.
        step = max(1, round((final - first) * 0.001 / (high - low)))
        ticks = range(first, final + 1, step)
        times = np.array([midi.tick_to_time(t) for t in ticks])
        frames = np.minimum((times * rate / hop).astype(int), len(power) - 1)
        distance = (times - target) / max(0.015, (high - low) / 2)
        return ticks[int(np.argmin(np.log(power[frames] + 1e-7) + 0.85 * distance**2))]

    def pause(left: float, right: float) -> Tuple[int, int]:
        # The pitch tracker can lose a breathy phrase for a beat or two. Follow its
        # decay to a quiet place, but never let a note play through a long unscored gap.
        first = round((left + 0.20) * rate / hop)
        last = round((right - 0.15) * rate / hop)
        rest = np.flatnonzero(quiet[first:last])
        if len(rest) and (rest[-1] - rest[0]) * hop > 0.12 * rate:
            release = min(left + 0.95, (first + rest[0]) * hop / rate)
            attack = max(right - 0.85, (first + rest[-1]) * hop / rate)
            return cut(release, release + 0.055, release), cut(attack - 0.055, attack, attack)
        if right - left > 1.6:
            return cut(left + 0.26, left + 0.44, left + 0.36), cut(right - 0.32, right - 0.15, right - 0.22)
        join = cut(left + 0.20, right - 0.05, right - 0.18)
        return join, join

    starts = [tick(notes[0].start - 0.30)]
    ends = []
    for prev, note in zip(notes, notes[1:]):
        gap = note.start - prev.end
        if gap > 0.78:
            end, start = pause(prev.end, note.start)
        else:
            low = max(prev.start + 0.039, min(note.start - 0.027, prev.end - gap * 0.05))
            high = min(note.start + 0.024, note.end - 0.032)
            target = note.start - 0.004 - min(0.14, max(0.0, gap) * 0.55)
            start = end = cut(low, high, min(high, max(low, target))) if high > low else tick(note.start)
        # Leave room for the next trigger even on a coarse clock or a rapid run.
        index = len(starts)
        limit = tick(notes[index + 1].start) - 1 if index + 1 < len(notes) else last - 1
        starts.append(max(starts[-1] + 1, min(start, limit)))
        ends.append(max(starts[-2] + 1, min(end, starts[-1])))
    ends.append(max(starts[-1] + 1, tick(notes[-1].end + 0.63)))
    return list(zip(starts, ends))


def _address(slices: Sequence[_Slice]) -> float:
    """Give each capture a distinct trigger. Reserve high velocities for the louder ones.

    Both FluidSynth and Apple's sampler attenuate by velocity squared. Undo that
    in the PCM and keep one gain across the whole performance, including quiet words.
    """
    groups: Dict[int, List[_Slice]] = defaultdict(list)
    for clip in slices:
        groups[int(clip.note.pitch)].append(clip)
    spare = set(range(128)) - set(groups)
    available = [127] * 128
    gain = 0.64 / max(clip.peak for clip in slices)
    for pitch, takes in sorted(groups.items()):
        key = pitch
        for clip in sorted(takes, key=lambda c: -c.peak):
            if available[key] < 70 or clip.peak * gain * (127 / available[key]) ** 2 > 0.95:
                if spare:
                    # Prefer an unused octave. The root moves with the trigger, so the sound stays in tune.
                    key = min(spare, key=lambda k: ((k - pitch) % 12 != 0, abs(k - pitch), k))
                    spare.remove(key)
                else:
                    key = max(range(128), key=lambda k: available[k])
            clip.key, clip.velocity = key, available[key]
            available[key] -= 1
            gain = min(gain, 0.95 * (clip.velocity / 127) ** 2 / clip.peak)
    return gain


def sample_voice(
    midi: PrettyMIDI,
    part: Instrument,
    audio: np.ndarray,
    rate: int,
    program: int,
    instruments: Sequence[sf2.Preset] = (),
) -> Tuple[Instrument, sf2.Preset, Dict[str, Any]]:
    """Build a trigger track, its one-shot bank and the map back to the sung notes."""
    wave = np.asarray(audio, dtype=np.float32)
    if wave.ndim == 1:
        wave = wave[:, None]
    if wave.ndim != 2 or wave.shape[1] not in (1, 2) or rate <= 0 or not np.isfinite(wave).all():
        raise ValueError("A vocal sample needs finite mono or stereo audio")
    notes = _attacks(midi, part, len(wave) / rate)
    if not notes:
        raise ValueError("No vocal attacks inside the recording")
    # A mono slice adds attack and release to the four mandatory generators.
    # Stereo adds a pan on each side. Keep all the triggers if mono still fits.
    room = sf2.remaining_generators(instruments)
    if len(notes) * 6 > room:
        raise ValueError("Too many vocal attacks for one SoundFont")
    if len(notes) * 14 > room and wave.shape[1] == 2:
        wave = wave.mean(axis=1, keepdims=True)

    def frame(tick: int) -> int:
        return round(float(midi.tick_to_time(tick)) * rate)

    slices = []
    joins = _boundaries(midi, notes, wave, rate)
    for i, (note, (start, stop)) in enumerate(zip(notes, joins)):
        # Two successive uses of the same key cannot overlap in a MIDI file.
        repeated = i + 1 < len(notes) and notes[i + 1].pitch == note.pitch and stop == joins[i + 1][0]
        before = i > 0 and notes[i - 1].pitch == note.pitch and joins[i - 1][1] == start
        if not repeated:
            stop = int(midi.time_to_tick(midi.tick_to_time(stop) + 0.005))
            if i + 1 < len(joins):
                stop = min(stop, joins[i + 1][1])
        clip = wave[frame(start) : frame(stop)].copy()
        if len(clip) < 2:
            continue
        for side, same_key in ((clip, before), (clip[::-1], repeated)):
            fade = min(len(clip) // 2, round(rate * (0.0017 if same_key else 0.005)))
            side[:fade] *= (0.5 - 0.5 * np.cos(np.linspace(0, np.pi, fade)))[:, None]
        peak = float(np.max(np.abs(clip)))
        if peak > 1e-6:
            slices.append(_Slice(note, start, stop, clip, peak))
    if not slices:
        raise ValueError("No audible samples at the vocal attacks")

    gain = _address(slices)
    voice = Instrument(int(program), name=part.name)
    # Expression, bends and stereo placement are already in the samples.
    voice.control_changes = [ControlChange(k, v, 0) for k, v in ((7, 127), (11, 127), (91, 0), (93, 0))]
    events = []
    for i, take in enumerate(slices):
        if i + 1 < len(slices) and take.key == slices[i + 1].key:
            take.stop = min(take.stop, slices[i + 1].start)
        voice.notes.append(Note(take.velocity, take.key, midi.tick_to_time(take.start), midi.tick_to_time(take.stop)))
        events.append(
            dict(
                pitch=int(take.note.pitch),
                original_velocity=int(take.note.velocity),
                original_start=float(take.note.start),
                original_end=float(take.note.end),
                start_tick=take.start,
                end_tick=take.stop,
                key=take.key,
                velocity=take.velocity,
            )
        )
    zones = []
    for take in sorted(slices, key=lambda c: (c.key, c.velocity)):
        key, velocity = take.key, take.velocity
        take.audio *= gain * (127 / velocity) ** 2
        for channel, samples in enumerate(take.audio.T):
            generators = {sf2.RELEASE: sf2.timecents(0.008), sf2.ATTACK: -12000}
            if wave.shape[1] == 2:
                generators[sf2.PAN] = -500 if channel == 0 else 500
            if len(samples) < 48:
                samples = np.pad(samples, (0, 48 - len(samples)))
            zones.append(sf2.Zone(samples, rate, key, (key, key), (velocity, velocity), generators=generators))
    details = {
        "samples": len(slices),
        "channels": wave.shape[1],
        "sample_rate": int(rate),
        "gain": gain,
        "ticks_per_beat": int(midi.resolution),
        "events": events,
    }
    return voice, sf2.Preset("Vocal slices", 0, int(program), zones), details
