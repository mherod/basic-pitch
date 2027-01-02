"""Compare played drum hits with the recorded ones, and choose General MIDI sounds by the result.

An onset score can be high while the drums still sound wrong. This module listens to
each hit after its attack, in five bands from the kick's body to the cymbals. It
compares tone, decay and level. It never moves, adds or removes a hit.
"""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np
import pretty_midi
from scipy import ndimage, signal

RATE = 32000
_HOP = RATE // 200  # 5 ms
_SPAN = 50
_EARLY = 12
_BANDS = ((28, 130), (130, 420), (420, 1550), (1550, 5000), (5000, 12000))
_TOGETHER = 0.030

# Play one part from time zero and return mono audio at the requested rate.
Play = Callable[[pretty_midi.Instrument, int], np.ndarray]

# Kit programs shared by GS and XG players. A General MIDI player without them falls back to its standard kit.
KITS = {0: "Standard", 8: "Room", 16: "Power", 24: "Electronic", 25: "TR-808"}
NAMES = {
    35: "Acoustic bass drum",
    36: "Bass drum",
    37: "Side stick",
    38: "Acoustic snare",
    39: "Hand clap",
    40: "Electric snare",
    42: "Closed hi-hat",
    44: "Pedal hi-hat",
    46: "Open hi-hat",
    49: "Crash cymbal",
    51: "Ride cymbal",
    57: "Crash cymbal 2",
}
# Only exchange sounds with the same role, so the pattern still reads as the same groove.
_ALTERNATES: Dict[int, Tuple[int, ...]] = {
    35: (36,),
    36: (35,),
    37: (76, 75),
    38: (40,),
    42: (44,),
    45: (41, 43, 48),
    46: (49,),
    70: (69,),
}
# The band that best shows how hard each sound was struck.
_ROLE_BANDS = {35: (0, 1), 36: (0, 1), 37: (2, 3), 38: (1, 2, 3), 39: (2, 3), 40: (1, 2, 3), 45: (1, 2)}


@dataclass(frozen=True)
class Hits:
    """Strikes that start together, with their level in each band every 5 ms."""

    times: np.ndarray
    keys: Tuple[Tuple[int, ...], ...]
    lengths: np.ndarray  # Frames before the next strike.
    levels: np.ndarray  # (strike, band, frame) in dB


def _clusters(part: pretty_midi.Instrument) -> List[List[pretty_midi.Note]]:
    clusters: List[List[pretty_midi.Note]] = []
    for note in sorted(part.notes, key=lambda n: (n.start, n.pitch)):
        if clusters and note.start - clusters[-1][0].start < _TOGETHER:
            clusters[-1].append(note)
        else:
            clusters.append([note])
    return clusters


def _energy(wave: np.ndarray) -> np.ndarray:
    """Return the level of each band in dB every 5 ms."""
    count = max(1, len(wave) // _HOP)
    wave = np.pad(wave[: count * _HOP], (0, max(0, count * _HOP - len(wave))))
    result = np.empty((len(_BANDS), count))
    for i, band in enumerate(_BANDS):
        filtered = signal.sosfilt(signal.butter(3, band, btype="bandpass", fs=RATE, output="sos"), wave)
        result[i] = np.mean(filtered.reshape(-1, _HOP) ** 2, axis=1)
    return np.asarray(10 * np.log10(np.maximum(ndimage.uniform_filter1d(result, 3, axis=1), 1e-10)))


def measure_hits(wave: np.ndarray, part: pretty_midi.Instrument) -> Hits:
    """Listen to mono audio at RATE around every strike in the part."""
    clusters = _clusters(part)
    energy = _energy(wave)
    padded = np.pad(energy, ((0, 0), (0, _SPAN)), constant_values=-100.0)
    times = np.array([cluster[0].start for cluster in clusters])
    first = np.minimum(np.rint(times * 200).astype(int), energy.shape[1])
    gaps = np.diff(first, append=first[-1:] + _SPAN) if len(first) else first
    levels = padded[:, first[:, None] + np.arange(_SPAN)].transpose(1, 0, 2) if len(first) else np.empty((0, 5, _SPAN))
    keys = tuple(tuple(sorted({n.pitch for n in cluster})) for cluster in clusters)
    return Hits(times, keys, np.clip(gaps - 1, 1, _SPAN), levels)


def _differences(ref: Hits, played: Hits) -> Dict[str, np.ndarray]:
    """Score each strike in dB. Ignore one overall gain, and any band too quiet to hear."""
    frames = np.arange(_SPAN)
    valid = frames < ref.lengths[:, None]
    early = valid & (frames < _EARLY)
    late = valid & (frames >= _EARLY)
    top = ref.levels.max(axis=(1, 2), keepdims=True)
    ours = np.maximum(played.levels, played.levels.max(axis=(1, 2), keepdims=True) - 35)
    theirs = np.maximum(ref.levels, top - 35)
    gap = ours - theirs
    counts = np.maximum(early.sum(axis=1), 1)[:, None]
    bands = (gap * early[:, None]).sum(axis=2) / counts
    level = bands.mean(axis=1)
    tone = np.sqrt(np.mean((bands - level[:, None]) ** 2, axis=1))
    fade = (gap - bands[:, :, None]) * late[:, None]
    decay = np.sqrt((fade**2).sum(axis=(1, 2)) / np.maximum(5 * late.sum(axis=1), 1))
    decay[late.sum(axis=1) < 6] = np.nan
    return {"level": level, "tone": tone, "decay": decay, "bands": bands}


def _summary(scores: Dict[str, np.ndarray], chosen: np.ndarray, centre: float) -> Dict[str, float]:
    decays = scores["decay"][chosen]
    decays = decays[np.isfinite(decays)]
    return {
        "tone_db": round(float(np.mean(scores["tone"][chosen])), 2),
        "decay_db": round(float(np.mean(decays)), 2) if decays.size else 0.0,
        "level_db": round(float(np.sqrt(np.mean((scores["level"][chosen] - centre) ** 2))), 2),
    }


def _distance(summary: Dict[str, float]) -> float:
    return summary["tone_db"] + 0.6 * summary["decay_db"] + 0.4 * summary["level_db"]


def hit_match(summary: Dict[str, Any]) -> float:
    """Turn a comparison of hits into a score up to 1, so it can stand beside the mix scores."""
    return round(max(0.0, 1 - _distance(summary) / 30), 4) if summary else 0.0


def compare_hits(reference: np.ndarray, played: np.ndarray, part: pretty_midi.Instrument) -> Dict[str, Any]:
    """Compare every strike with the recording, in total and by sound.

    ``tone_db`` compares the balance of the bands in the first 60 ms, ``decay_db`` how they
    fade before the next strike, and ``level_db`` how the hits' relative loudness differs.
    """
    ref, ours = measure_hits(reference, part), measure_hits(played, part)
    if not len(ref.times):
        return {}
    scores = _differences(ref, ours)
    centre = float(np.median(scores["level"]))
    result: Dict[str, Any] = {"hits": len(ref.times), **_summary(scores, np.ones(len(ref.times), bool), centre)}
    sounds = {}
    for key in sorted({key for keys in ref.keys for key in keys}):
        chosen = np.array([key in keys for keys in ref.keys])
        name = NAMES.get(key, pretty_midi.note_number_to_drum_name(key) or str(key))
        sounds[name] = {"hits": int(chosen.sum()), **_summary(scores, chosen, centre)}
    result["sounds"] = sounds
    return result


def check_hits(reference: np.ndarray, part: pretty_midi.Instrument) -> Dict[str, List[float]]:
    """List clear recorded attacks without a hit, and hits without a fresh attack in their bands.

    These are listening suggestions. A quiet ghost note can look unsupported beside a loud strike.
    """
    energy = _energy(reference)
    rise = energy[:, 4:] - energy[:, :-4]
    rise = np.pad(rise, ((0, 0), (2, 2)))
    top = np.percentile(energy, 99, axis=1)[:, None]
    # Count only rises to a clearly audible level in at least two bands.
    after = np.concatenate([energy[:, 4:], np.repeat(energy[:, -1:], 4, axis=1)], axis=1)
    strength = ((rise > 9) & (after > top - 14)).sum(axis=0) * np.clip(rise, 0, 30).mean(axis=0)
    peaks = signal.find_peaks(strength, height=14, distance=12)[0] / 200
    starts = np.sort([n.start for n in part.notes])
    missing = [round(float(t), 3) for t in peaks if not starts.size or np.min(np.abs(starts - t)) > 0.05]
    unsupported = []
    for note in part.notes:
        k = min(energy.shape[1] - 1, round(note.start * 200))
        bands = list(_ROLE_BANDS.get(note.pitch, (3, 4)))
        window = rise[bands, max(0, k - 7) : k + 8]
        loud = energy[bands, k : k + 8].max(axis=1) - top[bands, 0]
        if window.size and window.max() < 2.5 and loud.max() < -12:
            unsupported.append(round(float(note.start), 3))
    return {"missing": missing, "unsupported": sorted(unsupported)}


def shape_velocities(
    part: pretty_midi.Instrument, reference: np.ndarray, played: np.ndarray, whole: bool = False
) -> pretty_midi.Instrument:
    """Strike each hit as hard as the recording suggests, within a narrow range.

    Compare each sound with its own typical level, so its place in the mix does not change. For a new
    part, compare with the whole kit instead. That also sets how loud each sound is beside the others.
    """
    ref, ours = measure_hits(reference, part), measure_hits(played, part)
    result = deepcopy(part)
    clusters = _clusters(result)
    changes: Dict[int, List[Tuple[pretty_midi.Note, float]]] = {}
    for i, cluster in enumerate(clusters):
        for note in cluster:
            bands = list(_ROLE_BANDS.get(note.pitch, (3, 4)))
            span = slice(0, min(_EARLY, int(ref.lengths[i])))
            a = 10 * np.log10(np.mean(10 ** (ref.levels[i, bands, span] / 10)) + 1e-12)
            b = 10 * np.log10(np.mean(10 ** (ours.levels[i, bands, span] / 10)) + 1e-12)
            changes.setdefault(note.pitch, []).append((note, float(a - b)))
    for pairs in [[pair for pairs in changes.values() for pair in pairs]] if whole else changes.values():
        centre = float(np.median([change for _, change in pairs]))
        for note, change in pairs:
            # A synth's level follows the square of velocity. Follow most of the difference, up to 9 dB.
            step = change - centre if whole else float(np.clip(0.75 * (change - centre), -9, 9))
            note.velocity = int(np.clip(round(note.velocity * 10 ** (step / 40)), 12 if whole else 20, 127))
    return result


def _swap(part: pretty_midi.Instrument, keys: Dict[int, int]) -> pretty_midi.Instrument:
    result = deepcopy(part)
    for note in result.notes:
        note.pitch = keys.get(note.pitch, note.pitch)
    return result


def audition_kits(
    part: pretty_midi.Instrument, reference: np.ndarray, play: Play, kits: Sequence[int] = tuple(KITS)
) -> List[Tuple[Dict[str, Any], pretty_midi.Instrument]]:
    """Play the hits with several General MIDI kits. Return them with the closest to the recording first.

    The first kit is the default, so another must be clearly closer to come before it. Within
    each kit, use an alternative for a sound if it is closer. Every hit keeps its time and role.
    The reference is the drum stem as mono audio at RATE.
    """
    if not part.is_drum or len(part.notes) < 8 or not np.any(reference):
        return []
    ref = measure_hits(reference, part)

    used = {note.pitch for note in part.notes}
    rounds = max(len(_ALTERNATES.get(key, ())) for key in used)

    def audition(option: Tuple[int, int]) -> Dict[str, np.ndarray]:
        """Play a kit as it is, then with the first alternative for every sound, then the next."""
        kit, turn = option
        trial = _swap(part, {key: others[turn - 1] for key, others in _ALTERNATES.items() if 0 < turn <= len(others)})
        trial.program = kit
        return _differences(ref, measure_hits(play(trial, RATE), part))

    options = [(kit, turn) for kit in kits for turn in range(rounds + 1)]
    with ThreadPoolExecutor(4) as pool:
        results = dict(zip(options, pool.map(audition, options)))

    everything = np.ones(len(ref.times), dtype=bool)
    ranked = []
    for index, kit in enumerate(kits):
        plain, *others = (results[kit, turn] for turn in range(rounds + 1))
        summary = _summary(plain, everything, float(np.median(plain["level"])))
        trial = {"program": kit, "sound": KITS.get(kit, f"Kit {kit}"), **summary}
        candidate = _use_alternates(part, ref, plain, others)
        candidate.program = kit
        ranked.append((_distance(summary) + (0.4 if index else 0.0), index, trial, candidate))
    return [(trial, candidate) for _, _, trial, candidate in sorted(ranked, key=lambda option: option[:2])]


def _use_alternates(
    part: pretty_midi.Instrument, ref: Hits, plain: Dict[str, np.ndarray], others: Sequence[Dict[str, np.ndarray]]
) -> pretty_midi.Instrument:
    """Exchange sounds within a kit. An open hat can hide a crash, so decide that per strike."""
    keys: Dict[int, int] = {}
    for key, alternates in _ALTERNATES.items():
        chosen = np.array([key in strike for strike in ref.keys])
        if key == 46 or np.count_nonzero(chosen) < 6:
            continue
        own, *rest = (
            _distance(_summary(s, chosen, float(np.median(s["level"])))) for s in (plain, *others[: len(alternates)])
        )
        if min(rest) < own - 0.4:
            keys[key] = alternates[int(np.argmin(rest))]
    result = _swap(part, keys)
    for strike in _crashes(ref, plain, others[0]) if others else ():
        for note in result.notes:
            if note.pitch == 46 and 0 <= note.start - ref.times[strike] < _TOGETHER:
                note.pitch = 49
                note.end = max(note.end, note.start + 0.5)
    return result


def _crashes(ref: Hits, plain: Dict[str, np.ndarray], other: Dict[str, np.ndarray]) -> List[int]:
    """Find bright, long hits. Require a slow fade in the recording and a closer match as a crash."""
    found = []
    hats = [i for i, keys in enumerate(ref.keys) if 46 in keys]
    typical = np.median([ref.levels[i, 4, :_EARLY].max() for i in hats]) if hats else 0.0
    for i in hats:
        length = int(ref.lengths[i])
        air = ref.levels[i, 3:, :length].mean(axis=0)
        if length < 40 or air[:_EARLY].max() - air[length - 10 : length].mean() > 9:
            continue
        if ref.levels[i, 4, :_EARLY].max() < typical + 1.5:
            continue
        a, b = (s["tone"][i] + 0.6 * np.nan_to_num(s["decay"][i]) for s in (plain, other))
        if b < a - 0.5:
            found.append(i)
    return found
