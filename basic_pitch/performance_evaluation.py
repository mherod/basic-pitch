"""Measure rendered performances against their recording on a shared timeline."""

from dataclasses import dataclass
from math import gcd
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pretty_midi
from scipy import ndimage, signal

from basic_pitch.performance_render import render_performance

_RATE = 16000
_HOP = _RATE // 100  # 10 ms. Positive lags mean playback is late.
_PITCH_STEP = 4
_WINDOW = 320
_MAX_LAG = 15


@dataclass
class _Features:
    active: np.ndarray
    prominent: np.ndarray
    attacks: np.ndarray
    chroma: np.ndarray


# The recorded part, then its solo in A and in B, by track name.
Evidence = Dict[str, Tuple[_Features, _Features, _Features]]


def _decode(path: Path) -> np.ndarray:
    """Use the same decoder for the original, including WebM, and both renders."""
    if not path.is_file():
        raise FileNotFoundError(path)
    proc = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-protocol_whitelist",
            "file,pipe",
            "-i",
            str(path.resolve()),
            "-map",
            "0:a:0",
            "-ac",
            "1",
            "-ar",
            str(_RATE),
            "-f",
            "f32le",
            "pipe:1",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if proc.returncode or not proc.stdout:
        raise ValueError(f"Cannot decode audio from {path.name}")
    return np.frombuffer(proc.stdout, dtype="<f4")


def _chroma(wave: np.ndarray, active: np.ndarray) -> np.ndarray:
    """Accumulate local spectral peaks by pitch class. Ignore octave and overall gain."""
    width, fft = 2048, 4096
    padded = np.pad(wave, (width // 2, width // 2 - 1))
    frames = np.lib.stride_tricks.sliding_window_view(padded, width)[:: _HOP * _PITCH_STEP]
    window = np.hanning(width).astype(np.float32)
    result = np.zeros((len(frames), 12))
    # Discard very low percussion and high, mostly unpitched noise. Broad
    # spectrum frames without distinct peaks supply no pitch evidence.
    for first in range(0, len(frames), 256):
        block = slice(first, first + 256)
        spectrum = np.abs(np.fft.rfft(frames[block] * window, n=fft))[:, :412]
        band = spectrum[:, 17:-1]
        peaks = (band > spectrum[:, 16:-2]) & (band >= spectrum[:, 18:])
        peaks &= band > np.maximum(7 * np.median(band, axis=1, keepdims=True), 0.12 * band.max(axis=1, keepdims=True))
        rows, bins = np.nonzero(peaks)
        bins += 17
        left, middle, right = np.log(spectrum[rows[:, None], bins[:, None] + np.arange(-1, 2)] + 1e-12).T
        shift = 0.5 * (left - right) / np.minimum(left - 2 * middle + right, -1e-9)
        pitch = 69 + 12 * np.log2((bins + shift) * _RATE / (fft * 440))
        base = np.floor(pitch).astype(int)
        weight = spectrum[rows, bins]
        np.add.at(result[block], (rows, base % 12), weight * (1 - (pitch - base)))
        np.add.at(result[block], (rows, (base + 1) % 12), weight * (pitch - base))
    result[~active[::_PITCH_STEP]] = 0
    result /= np.maximum(np.linalg.norm(result, axis=1, keepdims=True), 1e-12)
    return result


def _features(wave: np.ndarray, frames: Optional[int] = None) -> _Features:
    if wave.ndim != 1 or not wave.size or not np.isfinite(wave).all():
        raise ValueError("Expected finite mono audio")
    count = frames if frames is not None else (len(wave) + _HOP - 1) // _HOP
    # Do not truncate the reference when a render ends early, or penalize
    # FluidSynth's release after the recording ends.
    size = count * _HOP
    wave = np.pad(wave[:size], (0, max(0, size - len(wave))))

    def rms(samples: np.ndarray) -> np.ndarray:
        return np.asarray(np.sqrt(np.mean(samples.reshape(-1, _HOP) ** 2, axis=1)))

    level = rms(wave)
    reference = max(np.percentile(level, 95), 0.1 * level.max(), 1e-6)
    active = level > max(1e-6, reference * 0.045)
    attacks = np.zeros(count)
    # A change of note can be audible even if the total level stays flat.
    for band in ([45, 180], [180, 1550], [1550, 6500]):
        filtered = signal.sosfilt(signal.butter(2, band, btype="bandpass", fs=_RATE, output="sos"), wave)
        energy = ndimage.gaussian_filter1d(np.log1p(8 * rms(filtered) / reference), 1.1)
        attacks += np.maximum(0, np.diff(energy, prepend=energy[0]))
    # Require more than a quiet reverb tail or stem leakage to flag a gap.
    prominent = level > max(1e-6, reference * 0.2)
    return _Features(active, prominent, attacks, _chroma(wave, active))


def _timing(source: np.ndarray, render: np.ndarray) -> Tuple[Optional[float], Optional[int]]:
    """Use zero-lag agreement for comparison. Estimate lag separately, never realigning."""
    if len(source) < 2 * _MAX_LAG + 1:
        return None, None
    x, y = source - np.mean(source), render - np.mean(render)
    scale = np.sqrt(np.sum(x**2) * np.sum(y**2))
    if scale < 1e-7 or min(np.max(source), np.max(render)) < 0.03:
        return None, None
    mid = len(x) - 1
    corr = signal.correlate(y, x)[mid - _MAX_LAG : mid + _MAX_LAG + 1] / scale
    best = int(np.argmax(corr))
    others = corr[np.abs(np.arange(len(corr)) - best) >= 4]
    # Repeated beats and weak correlations can have several plausible offsets.
    clear = 0 < best < len(corr) - 1 and corr[best] >= 0.25 and corr[best] - others.max() >= 0.055
    if clear:
        # A single fortuitously aligned onset is not enough to suggest a shift.
        anchors = signal.find_peaks(source, distance=8, height=0.25 * source.max())[0] + best - _MAX_LAG
        anchors = anchors[(anchors >= 0) & (anchors < len(source))]
        nearby = ndimage.maximum_filter1d(render, 5)[anchors]
        clear = np.count_nonzero(nearby >= 0.2 * render.max()) >= 2
    lag = 10 * (best - _MAX_LAG) if clear else None
    return round(float(np.clip(corr[_MAX_LAG], 0, 1)), 4), lag


def _pitch_shift(x: np.ndarray, y: np.ndarray) -> Optional[int]:
    """Report a signed pitch-class difference only for consistent, exposed tones."""
    strong = (x.max(axis=1) >= 0.8) & (y.max(axis=1) >= 0.8)
    if strong.sum() < max(15, 0.5 * len(x)):
        return None
    votes = (y[strong].argmax(axis=1) - x[strong].argmax(axis=1)) % 12
    counts = np.bincount(votes, minlength=12)
    best = int(counts.argmax())
    if best == 6 or counts[best] < 0.8 * len(votes):
        return None
    return best if best < 6 else best - 12


def _measure(ref: _Features, candidate: _Features, start: int, stop: int) -> Dict[str, Any]:
    span = slice(start, stop)
    active = ref.active[span]
    heard = candidate.active[span]
    pitch_span = slice(start // _PITCH_STEP, (stop + _PITCH_STEP - 1) // _PITCH_STEP)
    x, y = ref.chroma[pitch_span], candidate.chroma[pitch_span]
    shared = x.any(axis=1) & y.any(axis=1)
    count = int(shared.sum())
    pitch = float(np.sum(x * y) / count) if count >= 5 else None
    timing, lag = _timing(ref.attacks[span], candidate.attacks[span])
    return {
        "timing": timing,
        "lag_ms": lag,
        "pitch": round(min(1.0, pitch), 4) if pitch is not None else None,
        "pitch_class_shift": _pitch_shift(x[shared], y[shared]),
        "pitch_seconds": round(count * _PITCH_STEP / 100, 2),
        "coverage": round(float(heard[active].mean()), 4) if active.any() else None,
        "missing_seconds": round(float(np.count_nonzero(ref.prominent[span] & ~heard)) / 100, 2),
        "extra_seconds": round(float(np.count_nonzero(~active & candidate.prominent[span])) / 100, 2),
    }


def _problem(old: Dict[str, Any], new: Dict[str, Any]) -> Tuple[float, str, str]:
    """Prioritize sustained differences and regressions over small score fluctuations."""
    options = [(0.0, "", "")]
    shift = new["pitch_class_shift"]
    if shift and new["pitch"] < 0.45:
        unit = "semitone" if abs(shift) == 1 else "semitones"
        options.append((1.8, "pitch", f"Dominant pitch classes differ by {shift:+d} {unit}"))
    for key, text in (("missing", "Recording audible, playback quiet"), ("extra", "Playback audible, recording quiet")):
        seconds = new[key + "_seconds"]
        if seconds >= 0.55:
            options.append((min(2, seconds), key, f"{text} for {seconds:g} s"))
    lag = new["lag_ms"]
    if lag is not None and abs(lag) >= 40:
        direction = "late" if lag > 0 else "early"
        options.append((0.55 + abs(lag) / 160, "timing", f"Attacks sound about {abs(lag)} ms {direction}"))
    for key, label in (("pitch", "Pitch classes"), ("timing", "Attacks")):
        if key == "timing" and lag is not None and abs(lag) >= 40:
            continue
        a, b = old[key], new[key]
        if b is None or (key == "pitch" and new["pitch_seconds"] < 0.6):
            continue
        if a is not None and a - b >= 0.16 and (key != "pitch" or old["pitch_seconds"] >= 0.6):
            options.append((0.7 + a - b, key, f"{label} match the recording less closely than in A"))
        if key == "pitch" and b < 0.45:
            options.append((1 - b, key, "Pitch classes differ from the recording"))
    return max(options)


def _compare(ref: _Features, before: _Features, after: _Features, part: str) -> Dict[str, Any]:
    length = len(ref.active)
    summary: Dict[str, Any] = {
        "before": _measure(ref, before, 0, length),
        "after": _measure(ref, after, 0, length),
    }
    windows = []
    last = max(0, length - _WINDOW)
    for start in sorted(set(range(0, last + 1, _WINDOW // 2)) | {last}):
        stop = min(length, start + _WINDOW)
        a, b = (_measure(ref, candidate, start, stop) for candidate in (before, after))
        score, kind, reason = _problem(a, b)
        if score:
            windows.append(
                dict(
                    start=start / 100,
                    duration=(stop - start) / 100,
                    part=part,
                    kind=kind,
                    reason=reason,
                    priority=round(score, 4),
                    before=a,
                    after=b,
                )
            )
    summary["issues"] = _select(windows)
    return summary


def _select(windows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Avoid adjacent duplicates and prefer a spread of problems and parts."""
    candidates = sorted(windows, key=lambda item: item["start"])
    chosen: List[Dict[str, Any]] = []
    while candidates and len(chosen) < 5:

        def rank(item: Dict[str, Any]) -> float:
            repeats = sum(c["part"] == item["part"] and c["kind"] == item["kind"] for c in chosen)
            return float(item["priority"]) * 0.55**repeats

        best = max(candidates, key=rank)
        chosen.append(best)
        candidates = [c for c in candidates if round(abs(c["start"] - best["start"]) * 100) >= _WINDOW]
    return chosen


def evaluate_audio(source: Path, before: Path, after: Path) -> Dict[str, Any]:
    """Compare local audio files, in seconds from the start of the recording."""
    reference = _features(_decode(source))
    frames = len(reference.active)
    result = _compare(reference, _features(_decode(before), frames), _features(_decode(after), frames), "Full mix")
    result["parts"] = {}
    return result


def _solo(midi: pretty_midi.PrettyMIDI, part: pretty_midi.Instrument, length: int) -> _Features:
    """Render exactly the track and controllers in the constant-tempo package."""
    solo = pretty_midi.PrettyMIDI(resolution=midi.resolution, initial_tempo=midi.get_tempo_changes()[1][0])
    solo.instruments.append(part)
    with TemporaryDirectory() as tmp:
        wav = Path(tmp) / "part.wav"
        render_performance(solo, 22050, wav=wav)
        return _features(_decode(wav), length)


def evaluate_parts(
    report: Dict[str, Any],
    references: Mapping[str, Tuple[np.ndarray, int]],
    before: pretty_midi.PrettyMIDI,
    after: pretty_midi.PrettyMIDI,
) -> Evidence:
    """Use the original separation to reveal problems masked by other instruments.

    Return the measured features of each compared part, so a correction can reuse them.
    """
    evidence: Evidence = {}
    windows = list(report["issues"])
    for name, (samples, rate) in references.items():
        old = [p for p in before.instruments if p.name == name]
        new = [p for p in after.instruments if p.name == name]
        if len(old) != 1 or len(new) != 1 or not np.any(samples):
            continue
        common = gcd(_RATE, rate)
        ref = _features(signal.resample_poly(samples, _RATE // common, rate // common))
        if not ref.active.any():
            continue
        a = _solo(before, old[0], len(ref.active))
        b = _solo(after, new[0], len(ref.active))
        evidence[name] = (ref, a, b)
        part = _compare(ref, a, b, name)
        report["parts"][name] = part
        windows.extend(part["issues"])
    report["issues"] = _select(windows)
    return evidence
