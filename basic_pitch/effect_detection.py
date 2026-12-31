"""Locate short sampled effects on separated tracks before assigning MIDI notes."""

from typing import List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import signal

from basic_pitch.effect_samples import EffectClip
from basic_pitch.sound_events import FRAME_HOP_S, FRAME_WINDOW_S, SoundEventModel

# AudioSet classes "Neigh, whinny" and "Telephone". For telephone require
# corroboration from either "Telephone bell ringing" or "Ringtone".
ISOLATED_CLASSES = {"whinny": 84, "telephone": 383}


def _envelope(wave: np.ndarray, rate: int) -> np.ndarray:
    hop = round(rate * 0.01)
    frames = np.pad(wave, (0, -len(wave) % hop)).reshape(-1, hop)
    return np.sqrt(np.mean(frames**2, axis=1))


def _bounds(levels: np.ndarray, center: int) -> Optional[Tuple[int, int]]:
    """Follow a local burst through brief dips. Do not cut an arbitrary slice from continuous music."""
    first = max(0, center - 48)
    local = levels[first : center + 49]
    if not local.size:
        return None
    peak = float(np.percentile(local, 95))
    if peak < 1e-4:
        return None
    # Pick the sustained energy closest to the center of the classifier window.
    strong = np.flatnonzero(local >= 0.45 * peak) + first
    at = int(strong[np.argmin(np.abs(strong - center))])
    base = max(0, at - 355)
    quiet = base + np.flatnonzero(levels[base : at + 356] < peak * 0.055)
    gaps = quiet[np.flatnonzero(quiet[4:] - quiet[:-4] == 4)]
    before, after = gaps[gaps < at], gaps[gaps > at]
    left = max(0, int(before[-1]) + 2) if before.size else 0
    right = min(len(levels), int(after[0]) + 4) if after.size else len(levels)
    if not 16 <= right - left <= 350:
        return None
    return left, right


def _repeat_starts(wave: np.ndarray, rate: int, reference: EffectClip) -> List[Tuple[float, float]]:
    """Require waveform agreement across a substantial part of the attack, including its leading edge."""
    start = round(reference.start * rate)
    size = round(min(0.3, reference.end - reference.start) * rate)
    ref = wave[start : start + size]
    if size < 0.18 * rate or np.std(ref) < 1e-4:
        return []
    # A sustained tone has many interchangeable alignments and cannot identify a sample.
    auto = signal.correlate(ref, ref, mode="full", method="fft")[size - 1 :]
    if np.max(auto[round(0.025 * rate) :]) > 0.78 * auto[0]:
        return []
    corr = signal.correlate(wave, ref, mode="valid", method="fft")
    power = np.cumsum(np.r_[0.0, wave**2], dtype=np.float64)
    energy = power[size:] - power[:-size]
    corr /= np.sqrt(auto[0] * np.maximum(energy, auto[0] * 0.02))
    peaks = signal.find_peaks(np.r_[0, corr, 0], height=0.82, distance=size)[0] - 1
    return [(float(i / rate), min(1.0, float(corr[i]))) for i in peaks]


def _low_cut(audio: np.ndarray, rate: int, hz: float) -> np.ndarray:
    sos = signal.butter(4, np.clip(hz, 200, 1600), "highpass", fs=rate, output="sos")
    filtered: np.ndarray = signal.sosfiltfilt(sos, audio).astype(np.float32)
    return filtered


def _on_stem(name: str, audio: np.ndarray, rate: int, label: str, scores: np.ndarray) -> List[EffectClip]:
    column = scores[:, ISOLATED_CLASSES[label]]
    if label == "telephone":
        column = np.minimum(column, scores[:, 384:386].max(axis=1))
    seeds = np.flatnonzero(column >= 0.85)
    if not len(seeds):
        return []
    # Estimate a useful low cut from the loudest tagged window. This suppresses
    # overlapping bass and leaves room to follow a falling whinny.
    offset = int(np.argmax(column) * FRAME_HOP_S * rate)
    window = audio[offset : offset + int(FRAME_WINDOW_S * rate)]
    if len(window) < rate * 0.1:
        return []
    hz, psd = signal.welch(window, rate, nperseg=min(len(window), 2048))
    dominant = hz[np.argmax(psd)]
    wave = kept = _low_cut(audio, rate, dominant * (0.6 if label == "telephone" else 0.25))
    if label == "telephone":
        # The second harmonic of a ring can dominate. Locate bursts above it, but
        # keep a supported fundamental in the clip for pitch tracking and export.
        half = np.abs(hz - dominant / 2) <= 0.03 * dominant
        if np.any(half) and psd[half].max() > 0.06 * psd.max():
            kept = _low_cut(audio, rate, dominant * 0.3)
    levels = _envelope(wave, rate)
    hop = round(rate * 0.01)
    found: List[EffectClip] = []

    def add(center: float, confidence: float, onset: Optional[float] = None) -> None:
        bounds = _bounds(levels, round(center * rate / hop))
        if bounds is None:
            return
        left, right = bounds
        start, end = left * hop, min(len(wave), right * hop)
        if onset is not None and abs(start / rate - onset) > 0.065:
            return
        if any(c.start < end / rate and c.end > start / rate for c in found):
            return
        found.append(EffectClip(label, start / rate, end / rate, kept[start:end].copy(), rate, confidence, name))

    for i in sorted(seeds, key=lambda j: -column[j]):
        add(i * FRAME_HOP_S + FRAME_WINDOW_S / 2, float(column[i]))
    if found and found[0].confidence >= 0.9:
        for time, score in _repeat_starts(wave, rate, found[0]):
            add(time + 0.12, score, time)
    return found


def detect_isolated_effects(
    stems: Mapping[str, np.ndarray], rate: int, labels: Sequence[str], model: SoundEventModel
) -> List[EffectClip]:
    """Tag each likely stem once. The strongest source owns a sound shared between stems."""
    candidates = []
    for name in ("vocals", "other"):
        wave = stems.get(name)
        if wave is None or len(wave) < 0.16 * rate or np.max(np.abs(wave)) < 1e-4:
            continue
        scores = model.predict(wave, rate)
        for label in labels:
            candidates.extend(_on_stem(name, wave, rate, label, scores))
    chosen: List[EffectClip] = []
    for c in sorted(candidates, key=lambda x: -x.confidence):
        if not any(c.label == x.label and c.start < x.end and c.end > x.start for x in chosen):
            chosen.append(c)
    return sorted(chosen, key=lambda x: x.start)


def matches_effect(clip: EffectClip, start: float, end: float, pitch: int) -> bool:
    """Only suppress notes contained in the event whose pitch is prominent in the isolated recording."""
    if start < clip.start - 0.04 or end > clip.end + 0.055 or start >= clip.end or end <= clip.start:
        return False
    rate = clip.sample_rate
    a = max(0, round((start - clip.start - 0.012) * rate))
    b = min(len(clip.audio), round((end - clip.start + 0.012) * rate))
    x = clip.audio[a:b]
    if len(x) < 0.025 * rate:
        return False
    # One model note can cover both states of a trill. Inspect short frames so
    # the weaker of two alternating frequencies isn't masked by its neighbour.
    size = min(len(x), round(0.035 * rate))
    freq, _, stft = signal.stft(x, rate, nperseg=size, nfft=2 * size, padded=False, boundary=None)
    mag = np.abs(stft)
    target = 440.0 * 2 ** ((pitch - 69) / 12)
    near = np.abs(freq - target) <= max(0.034 * target, rate / size)
    peak = float(mag.max())
    if peak < 1e-5 or not np.any(near):
        return False
    strength = mag[near].max() / peak
    if strength >= 0.21:
        return True
    # In the rough part of a call the third harmonic can dominate the fundamental.
    # Require both components in the same short frame before removing a weak note.
    if clip.label == "whinny" and strength >= 0.12:
        third = np.abs(freq - 3 * target) <= 0.10 * target
        return bool(
            np.any(third) and np.any((mag[third].max(axis=0) >= 0.65 * peak) & (mag[near].max(axis=0) >= 0.12 * peak))
        )
    return False
