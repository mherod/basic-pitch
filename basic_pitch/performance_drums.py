"""Identify repeating drum samples in tightly timed, layered percussion."""

from copy import deepcopy
from typing import Dict, List, Set, Tuple

import numpy as np
import pretty_midi
from scipy.signal import butter, correlate, find_peaks, sosfilt

from basic_pitch.drums import GM_CLOSED_HIHAT, GM_KICK, GM_SNARE
from basic_pitch.rhythm_review import _grid

# Extra notes from the General MIDI percussion map.
_LOW_TOM, _HIGH_MID_TOM, _COWBELL, _MUTE_HIGH_CONGA = 45, 48, 56, 62


def _attacks(audio: np.ndarray, sample_rate: int) -> Tuple[np.ndarray, np.ndarray]:
    """Measure the click before the sub-bass swells. Keep close peaks for rolls."""
    empty = np.empty(0)
    if audio.ndim != 1 or sample_rate < 4000 or len(audio) < 10 * sample_rate or not np.isfinite(audio).all():
        return empty, empty
    band = butter(3, (190, 1750), btype="bandpass", fs=sample_rate, output="sos")
    y = sosfilt(band, audio)
    hop = round(0.002 * sample_rate)
    env = np.sqrt(np.mean(y[: len(y) // hop * hop].reshape(-1, hop) ** 2, axis=1))
    flux = np.maximum(env[5:] - env[:-5], 0)
    scale = float(np.percentile(flux, 99.97))
    if scale < 1e-5:
        return empty, empty
    peaks = find_peaks(flux, height=0.1 * scale, distance=round(0.041 * sample_rate / hop))[0]
    return (peaks + 3) * (hop / sample_rate), flux[peaks] / scale


def _pulse_attacks(times: np.ndarray, strength: np.ndarray, bpm: float) -> np.ndarray:
    """Exclude secondary strokes of fast rolls only while measuring the pulse."""
    strong = times[strength >= 0.22]
    return strong[np.diff(strong, prepend=-1.0) > min(0.085, 12 / bpm)]


def _phase(times: np.ndarray, period: float) -> Tuple[float, float]:
    pulse = np.exp(2j * np.pi * times / period).mean()
    return float(np.angle(pulse) * period / (2 * np.pi)), float(abs(pulse))


def refine_tempo(audio: np.ndarray, sample_rate: int, bpm: float) -> float:
    """Remove beat tracker frame rounding only when a nearby sixteenth grid holds up."""
    if not 40 <= bpm <= 240:
        return bpm
    times, strength = _attacks(audio, sample_rate)
    times = _pulse_attacks(times, strength, bpm)
    if len(times) < 20 or times[-1] - times[0] < 10:
        return bpm
    # _grid searches eighth notes. Doubling the candidate includes syncopated sixteenths.
    twice, score = _grid(times, 2 * bpm)
    if score < 0.80:
        return bpm
    period = 30 / twice
    phase, _ = _phase(times, period)
    slots = np.rint((times - phase) / period)
    close = np.abs(times - slots * period - phase) < 0.016
    if np.count_nonzero(close) < 0.75 * len(times):
        return bpm
    slope = np.polyfit(slots[close], times[close], 1)[0]
    tempo = float(15 / slope)
    # An integral BPM is common, but keep fractional values on long performances.
    if abs(round(tempo) - tempo) < 0.01 and abs(round(tempo) - tempo) * np.ptp(times) < 0.01 * tempo:
        tempo = float(round(tempo))
    return round(tempo, 3) if 40 <= tempo <= 240 else bpm


def _bands(clip: np.ndarray, sample_rate: int) -> np.ndarray:
    spectrum = np.abs(np.fft.rfft(clip)) ** 2
    bins = np.searchsorted(np.fft.rfftfreq(len(clip), 1 / sample_rate), [25, 130, 240, 420, 760, 1550, 6800])
    power = np.array([spectrum[a:b].sum() for a, b in zip(bins, bins[1:])])
    return np.asarray(10 * np.log10(power + 1e-12))


def _family(bands: np.ndarray) -> Tuple[int, ...]:
    """Separate low thump, broadband crack and short, pitched drum bodies."""
    sub, body, mid, knock, _, snap = bands
    if knock > max(body, mid) + 5 and knock > snap + 4:
        return (_MUTE_HIGH_CONGA,)
    if sub >= body - 5 and sub >= mid - 5:
        if mid > body - 7 and snap > mid - 21:
            return (GM_KICK, GM_SNARE)
        return (GM_KICK,)
    if body > mid + 6 and body > knock + 7:
        if snap < body - 23:
            return (_LOW_TOM,)
        return (_HIGH_MID_TOM, _COWBELL)
    if max(body, mid) > snap + 3 and snap > max(body, mid) - 23:
        return (GM_SNARE,)
    return ()


def _snare_decay(clip: np.ndarray, bands: np.ndarray, sample_rate: int) -> bool:
    """A resonant snare can resemble pitched percussion until the wires rattle."""
    body, mid = bands[1:3]
    if body < mid + 10:
        return False
    # Ignore the initial click. Test both energy and spectral spread, so a
    # ringing partial on its own cannot count as sustained broadband noise.
    tail = clip[round(0.040 * sample_rate) :]
    freq = np.fft.rfftfreq(len(tail), 1 / sample_rate)
    power = np.abs(np.fft.rfft(tail * np.hanning(len(tail)))) ** 2
    noise = power[(freq >= 1550) & (freq < 10000)]
    # Normalize for FFT length before comparing the decay with the full hit.
    level = 10 * np.log10(noise.sum() * (len(clip) / len(tail)) ** 2 + 1e-12)
    return bool(level > body - 26 and np.median(noise) > 0.25 * np.mean(noise))


def _repetitions(clips: List[np.ndarray], features: List[np.ndarray], sample_rate: int) -> List[int]:
    """Check phase agreement with examples near the median spectrum, allowing attack jitter."""
    if len(clips) < 6:
        return []
    spectrogram = np.stack(features)
    distance = np.sum(np.abs(spectrogram - np.median(spectrogram, axis=0)), axis=1)
    margin, width = round(0.01 * sample_rate), round(0.055 * sample_rate)
    examples = [clips[i][margin : margin + width] for i in np.argsort(distance)[:3]]
    matches = []
    for i, clip in enumerate(clips):
        for example in examples:
            scores = correlate(clip[: width + 2 * margin], example, mode="valid")
            pos = np.argmax(scores)
            norm = np.linalg.norm(clip[pos : pos + width]) * np.linalg.norm(example)
            if scores[pos] > 0.65 * norm:
                matches.append(i)
                break
    return matches if len(matches) >= max(6, 0.45 * len(clips)) else []


def _recover_builds(
    notes: List[pretty_midi.Note], audio: np.ndarray, sample_rate: int, phase: float, period: float
) -> List[pretty_midi.Note]:
    """Find quieter sixteenth strokes between snares, including hat-only detections."""
    starts = np.asarray([n.start for n in notes])
    anchors = sorted({round((n.start - phase) / period) for n in notes if n.pitch == GM_SNARE})
    # A build can fade below the snare detector threshold for up to two beats.
    slots = [i for a, b in zip(anchors, anchors[1:]) if 1 < b - a <= 8 for i in range(a + 1, b)]
    if not slots:
        return notes
    # Full-band energy finds quiet strokes buried under the previous snare's
    # midrange decay. A simultaneous bright attack distinguishes a fresh snap.
    hop = round(0.002 * sample_rate)
    frames = audio[: len(audio) // hop * hop].reshape(-1, hop)
    energy = np.sqrt(np.mean(frames**2, axis=1))
    bright = np.sqrt(np.mean(np.diff(frames, axis=1) ** 2, axis=1))
    rise = energy[3:] - energy[:-3]
    rise /= max(1e-6, float(np.percentile(rise, 99.97)))
    snap = bright[3:] - bright[:-3]
    threshold = max(1e-6, 0.045 * float(np.percentile(snap, 99.97)))
    remove: Set[int] = set()
    extra = []
    for slot in slots:
        center = round((phase + slot * period) * sample_rate / hop) - 3
        if center < 12 or center + 13 >= len(rise):
            continue
        pos = center - 8 + int(np.argmax(rise[center - 8 : center + 9]))
        if rise[pos] < 0.12 or np.max(snap[pos - 4 : pos + 5]) < threshold:
            continue
        t = (pos + 3) * hop / sample_rate
        lo, hi = np.searchsorted(starts, [t - 0.037, t + 0.037])
        if hi - lo > 1 or (hi > lo and notes[lo].pitch != GM_CLOSED_HIHAT):
            continue
        start = (pos + 3) * hop - round(0.01 * sample_rate)
        clip = audio[start : start + round(0.1 * sample_rate)]
        if len(clip) != round(0.1 * sample_rate) or _family(_bands(clip, sample_rate)) != (GM_SNARE,):
            continue
        remove.update(range(lo, hi))
        velocity = int(np.clip(35 + 74 * np.sqrt(rise[pos]), 40, 115))
        extra.append(pretty_midi.Note(velocity, GM_SNARE, t, t + 0.038))
    return sorted(extra + [n for j, n in enumerate(notes) if j not in remove], key=lambda n: n.start)


def perform_drums(
    instrument: pretty_midi.Instrument, audio: np.ndarray, sample_rate: int, bpm: float
) -> pretty_midi.Instrument:
    """Revoice repeated, over-labelled hits. Leave uncertain attacks and live material intact."""
    if not instrument.is_drum or len(instrument.notes) < 24 or sample_rate < 16000 or not 40 <= bpm <= 240:
        return instrument
    times, strength = _attacks(audio, sample_rate)
    strong = _pulse_attacks(times, strength, bpm)
    if len(strong) < 20:
        return instrument
    period = 15 / bpm
    phase, score = _phase(strong, period)
    if score < 0.80:
        return instrument

    # Work with the measured attacks, not a quantized copy. The grid only
    # vetoes weak secondary peaks such as the decay of a previous strike.
    groups: Dict[Tuple[int, ...], List[int]] = {}
    clips: Dict[int, np.ndarray] = {}
    features: Dict[int, np.ndarray] = {}
    for i, t in enumerate(times):
        error = abs((t - phase + period / 2) % period - period / 2)
        if error > 0.020 and strength[i] < 0.28:
            continue
        start = round((t - 0.010) * sample_rate)
        width = round(0.100 * sample_rate)
        if start < 0 or start + width > len(audio):
            continue
        clips[i] = audio[start : start + width]
        features[i] = _bands(clips[i], sample_rate)
        family = _family(features[i])
        if family:
            groups.setdefault(family, []).append(i)

    recognized: Dict[int, Tuple[int, ...]] = {}
    for family, indices in groups.items():
        matched = _repetitions([clips[i] for i in indices], [features[i] for i in indices], sample_rate)
        # Require agreement across matching waveforms. One coincident hat
        # should not change the voice of an entire pitched drum part.
        if family == (_HIGH_MID_TOM, _COWBELL) and matched:
            hits = [indices[j] for j in matched]
            if sum(_snare_decay(clips[i], features[i], sample_rate) for i in hits) >= 0.8 * len(hits):
                family = (GM_SNARE,)
        for j in matched:
            recognized[indices[j]] = family
    if len(set(recognized.values())) < 2 or len(recognized) < 0.5 * len(strong):
        return instrument

    result = deepcopy(instrument)
    notes = sorted(result.notes, key=lambda n: n.start)
    starts = np.array([n.start for n in notes])
    remove: Set[int] = set()
    added = []
    ambiguous = 0
    for i, family in sorted(recognized.items()):
        t = float(times[i])
        # Only a kick can arrive this late. Leave a second attack intact.
        end = t + 0.070 if GM_KICK in family else t + 0.023
        if i + 1 < len(times) and (i + 1 in recognized or strength[i + 1] >= 0.22):
            end = min(end, times[i + 1] - 0.018)
        lo, hi = np.searchsorted(starts, [t - 0.024, end])
        cluster = [
            j
            for j in range(lo, hi)
            if notes[j].pitch in (GM_KICK, GM_SNARE, GM_CLOSED_HIHAT)
            and (notes[j].pitch == GM_KICK or notes[j].start < t + 0.022)
        ]
        pitches = [notes[j].pitch for j in cluster]
        if len(pitches) != len(set(pitches)) or remove.intersection(cluster):
            continue
        delayed = any(notes[j].pitch == GM_KICK and notes[j].start - t > 0.025 for j in cluster)
        # A separate, matched snare strike may be absent from the detector
        # because its minimum spacing exceeds a fast roll's stroke interval.
        roll = family == (GM_SNARE,) and any(
            recognized.get(k) == family and abs(times[k] - t) < 0.095 for k in (i - 1, i + 1)
        )
        if len(cluster) < 2 and not delayed and not roll:
            continue
        if len(cluster) >= 2 or delayed:
            ambiguous += 1
        remove.update(cluster)
        velocity = int(np.clip(39 + 77 * np.sqrt(strength[i]), 35, 122))
        for pitch in family:
            level = velocity // 2 if pitch == _COWBELL else velocity
            added.append(pretty_midi.Note(level, pitch, t, t + (0.038 if roll else 0.070)))
    if ambiguous < 6 or len(remove) < max(12, len(notes) * 0.15):
        return instrument
    # Some bass tails cross the detector threshold again as their pitch
    # falls. Preserve even soft kicks if a fresh attack or a bass rise exists.
    bass = sosfilt(butter(3, 130, fs=sample_rate, output="sos"), audio)
    window = round(0.050 * sample_rate)
    for j, note in enumerate(notes):
        if note.pitch != GM_KICK or j in remove:
            continue
        pos = round(note.start * sample_rate)
        if pos < window or pos + 2 * window > len(bass):
            continue
        left, right = np.searchsorted(times, [note.start - 0.075, note.start + 0.030])
        if right > left:
            continue
        before, current, after = np.mean(bass[pos - window : pos + 2 * window].reshape(3, window) ** 2, axis=1)
        if before > current and after < 0.8 * current:
            remove.add(j)
    retained = [n for j, n in enumerate(notes) if j not in remove]
    result.notes = sorted(added + retained, key=lambda n: n.start)
    if (GM_SNARE,) in recognized.values():
        result.notes = _recover_builds(result.notes, audio, sample_rate, phase, period)
    return trim_drum_tails(result)


def trim_drum_tails(instrument: pretty_midi.Instrument) -> pretty_midi.Instrument:
    """End each drum note by its next attack. Keep clean and non-drum tracks intact."""
    if not instrument.is_drum:
        return instrument
    previous: Dict[int, int] = {}
    ends: Dict[int, float] = {}
    for i, note in sorted(enumerate(instrument.notes), key=lambda item: item[1].start):
        if note.pitch in previous:
            j = previous[note.pitch]
            prior = instrument.notes[j]
            if prior.start < note.start < prior.end:
                ends[j] = note.start
        previous[note.pitch] = i
    if not ends:
        return instrument
    result = deepcopy(instrument)
    for i, end in ends.items():
        result.notes[i].end = end
    return result
