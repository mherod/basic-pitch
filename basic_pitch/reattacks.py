"""Distinguish a split sustain from real rhythmic attacks on a polyphonic stem."""

from typing import List, Sequence

import librosa
import numpy as np
import pretty_midi
from scipy.signal import correlate

from basic_pitch.note_creation import NoteEvent


def check_drum_tempo(audio: np.ndarray, sample_rate: int, bpm: float) -> float:
    """Check an automatic tempo against strong repeating attacks in the drum stem."""
    if len(audio) < 8 * sample_rate or not 40 <= bpm <= 240:
        return bpm
    hop = round(sample_rate / 350)
    levels = librosa.feature.rms(y=audio, frame_length=2 * hop, hop_length=hop)[0]
    attacks = np.maximum(0, levels[3:] - levels[:-3])
    attacks -= np.mean(attacks)
    corr = correlate(attacks, attacks, method="fft")[len(attacks) - 1 :]
    if corr[0] < 1e-6:
        return bpm
    corr /= corr[0]
    # Keep the original half/double-time choice. Require strong evidence at
    # both one and two beats, allowing for the beat tracker's frame rounding.
    expected = 60 * sample_rate / (hop * bpm)
    lags = np.arange(round(expected / 1.5), round(expected * 1.5) + 1)
    support = np.minimum(corr[lags], np.maximum.reduce([corr[2 * lags + k] for k in (-1, 0, 1)]))
    best = int(np.argmax(support))
    original = np.max(support[np.abs(lags - expected) <= expected * 0.025])
    if support[best] < 0.45 or support[best] < original + 0.15:
        return bpm
    # Measure over several beats when possible. Rounding a single lag to a
    # whole analysis frame can move the grid by a full beat over a long song.
    lag = float(lags[best])
    if 16 * lag < len(corr):
        offsets = np.arange(-4, 5)
        long_lags = 8 * lags[best] + offsets
        peak = int(long_lags[np.argmax(corr[long_lags])])
        if corr[peak] > 0.4:
            lag = peak / 8
    measured = 60 * sample_rate / (hop * lag)
    return float(round(measured, 2)) if 40 <= measured <= 240 else bpm


def _sustained_pulse(
    audio: np.ndarray, sr: int, left: NoteEvent, right: NoteEvent, pulse: float, tuning_cents: float
) -> bool:
    """Look for two audible pulse boundaries surrounding a continuous tone."""
    join = right[0]
    hz = 440 * 2 ** ((left[2] - 69 + tuning_cents / 100) / 12)
    lag = round(sr / hz)
    radius = round(sr * 0.016)
    # Test eight successive subdivisions around the join. Insufficient context,
    # or too few cycles to measure periodicity, is reason to keep the attack.
    centre = round(4 * pulse * sr) + radius
    start = round(join * sr) - centre
    stop = start + 2 * centre
    if start < 0 or stop > len(audio) or lag < 2 or 2 * radius < 2.4 * lag:
        return False
    clip = audio[start:stop].astype(np.float64)

    # A quiet gap or a fresh accent can interrupt an otherwise periodic tone.
    power = np.cumsum(np.r_[0.0, clip**2])
    centres = centre + np.rint(sr * np.arange(-14, 15, 4) / 1000).astype(int)
    half = round(sr * 0.010)
    levels = (power[centres + half] - power[centres - half]) / (2 * half)
    if levels.min() < 1e-8 or levels.max() > levels.min() * 10 ** (2.3 / 10):
        return False
    # A phase reset can disappear in the average over a long window.
    before, after = clip[centre - lag : centre], clip[centre : centre + lag]
    if 2 * np.dot(before, after) < 0.8 * (np.dot(before, before) + np.dot(after, after)):
        return False

    # Normalised autocorrelation one period apart. Cumulative sums let us
    # compare hundreds of overlapping 32 ms windows without copying them.
    products = np.cumsum(np.r_[0.0, clip[:-lag] * clip[lag:]])

    def periodicity(times: np.ndarray) -> np.ndarray:
        a, b = times - radius, times + radius - lag
        energy = (power[b] - power[a]) + (power[b + lag] - power[a + lag])
        return 2 * (products[b] - products[a]) / (energy + 1e-12)

    continuity = periodicity(centres).min()
    if continuity < 0.85:
        return False

    # Rhythmic phase comes from the waveform, not the first detected note.
    # A phase reset makes periodicity dip at a real attack. Fold a short
    # neighbourhood so modest drift in the estimated tempo does not accumulate.
    offsets = np.arange(-4 * 32, 4 * 32).reshape(8, 32) / 32
    curves = periodicity(centre + np.rint(offsets * pulse * sr).astype(int))
    profile = curves.mean(axis=0)
    index = int(profile.argmin())
    if np.median(profile) - profile[index] < 0.10:
        return False
    if np.count_nonzero(np.median(curves, axis=1) - curves[:, index] >= 0.12) < 4:
        return False
    phase = index / 32
    if not 0.29 <= phase <= 0.71:
        return False
    edges = join + np.array([phase - 1, phase]) * pulse
    if np.max(np.abs(edges - [left[0], right[1]])) > 0.29 * pulse:
        return False
    around = edges[:, None] + np.arange(-2, 3) * 0.006
    dips = periodicity(np.rint(around * sr).astype(int) - start).min(axis=1)
    return bool(np.all(dips < continuity - 0.12))


def join_reattacks(
    events: Sequence[NoteEvent],
    instrument: pretty_midi.Instrument,
    audio: np.ndarray,
    sample_rate: int,
    bpm: float,
    tuning_cents: float = 0.0,
) -> List[NoteEvent]:
    """Join gapless pairs within one sixteenth note and update the corresponding MIDI notes in place."""
    if instrument.is_drum or not np.isfinite(bpm) or not 40 <= bpm <= 240:
        return list(events)
    pulse = 15.0 / bpm
    # Decoder events and MIDI notes need not have the same order. Preserve the
    # channel's original wheel and controller timeline even under other notes.
    notes = {(n.start, n.end, n.pitch): n for n in instrument.notes}
    if len(notes) != len(instrument.notes):
        return list(events)
    order = sorted(range(len(events)), key=lambda i: (events[i][2], events[i][0]))
    result = list(events)
    removed = set()
    for i, j in zip(order, order[1:]):
        a, b = events[i], events[j]
        if i in removed or a[2] != b[2] or a[1] != b[0]:
            continue
        if not 0.70 * pulse <= b[1] - a[0] <= 1.35 * pulse or min(a[1] - a[0], b[1] - b[0]) < 0.25 * pulse:
            continue
        if a[:3] not in notes or b[:3] not in notes or (a[4] is None) != (b[4] is None):
            continue
        if abs(notes[a[:3]].velocity - notes[b[:3]].velocity) > 20:
            continue
        if not _sustained_pulse(audio, sample_rate, a, b, pulse, tuning_cents):
            continue
        bends = list(a[4] or []) + list(b[4] or [])
        result[i] = (a[0], b[1], a[2], a[3], bends or None)
        notes[a[:3]].end = b[1]
        removed.add(j)
    if removed:
        discarded = {events[i][:3] for i in removed}
        instrument.notes = [n for n in instrument.notes if (n.start, n.end, n.pitch) not in discarded]
    return [event for i, event in enumerate(result) if i not in removed]
