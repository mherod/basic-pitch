"""Choose passages worth looping from how loud each original part is over time.

A passage shows something that a change of source would change: a part that enters, a part with
little around it, or the full band. Nothing here knows the song.
"""

from typing import Any, Callable, List, Mapping, Tuple

import numpy as np

RATE = 10  # Levels per second.
_RANGE = 28.0  # A part this many dB below its loud moments counts as silent.
_FAINT = -54.0  # dBFS. A part that never gets louder has no passage of its own.
_GAP = 1.25  # Seconds between two passages.
_MOST = 12
_PHRASE = 58  # Tenths of a second. A guitar is judged over a whole phrase, not one chord.
_UNSUNG = {
    "First vocal": "Vocal effects",
    "Late vocal": "Late effects",
    "Exposed vocal": "Exposed effects",
    "Voice and band": "Effects and band",
}


def measure_levels(wave: np.ndarray, rate: int) -> np.ndarray:
    """Return the power of stereo audio every 0.1 s. Opposite channels must not cancel, so square them first."""
    step = rate // RATE
    count = len(wave) // step
    return np.asarray(np.mean(np.square(wave[: count * step]).reshape(count, -1), axis=1, dtype=np.float64))


def _smooth(values: np.ndarray, width: int) -> np.ndarray:
    return np.asarray(np.convolve(values, np.ones(width) / width, mode="same"))


def find_cues(levels: Mapping[str, np.ndarray], bpm: float, seconds: float, sung: bool = True) -> List[List[Any]]:
    """Return ``[start, end, label]`` passages of about four bars, in order and apart from each other."""
    length = float(np.clip(960 / bpm, 6, 10)) if 40 < bpm < 260 else 8.0
    if seconds < 60:
        length = min(length, seconds / 4)
        starts = [round(i * (seconds - length) / 2, 3) for i in range(3)]
        return [[a, round(min(a + length, seconds), 3), n] for a, n in zip(starts, ("Opening", "Middle", "Ending"))]
    size = min([int(seconds * RATE), *(len(power) for power in levels.values())])
    active = {}
    for part, power in levels.items():
        level = 10 * np.log10(_smooth(power[:size], 9) + 1e-12)
        top = float(np.quantile(level, 0.97))
        if top > _FAINT:
            active[part] = np.clip((level - top + _RANGE) / _RANGE, 0, 1)
    times = np.arange(size) / RATE
    found: List[Tuple[float, float, str]] = []

    def add(time: float, label: str, width: float = length) -> bool:
        start = round(float(np.clip(time, 0, seconds - width)), 3)
        end = round(min(start + width, seconds), 3)
        if len(found) >= _MOST or any(start < b + _GAP and end > a - _GAP for a, b, _ in found):
            return False
        found.append((start, end, label))
        return True

    def best(score: np.ndarray, label: str, span: Tuple[float, float], least: float, lead: float = 0.35) -> None:
        """Start a little before the highest score in a part of the song, if it is high enough."""
        fits = (times >= span[0] * seconds) & (times < span[1] * seconds) & (score >= least)
        for i in np.argsort(-np.where(fits, score, -np.inf), kind="stable")[: int(fits.sum())]:
            if add(float(times[i]) - lead * length, label):
                return

    def enters(part: str, allowed: Callable[[float, bool], bool], label: Callable[[bool], str]) -> None:
        """Find where a part starts for good after a rest."""
        level = active.get(part, np.zeros(size))
        for i in np.flatnonzero((level[1:] >= 0.45) & (level[:-1] < 0.45)) + 1:
            rested = i >= 35 and level[i - 35 : i - 4].mean() <= 0.16
            if not rested or i + 25 > size or level[i : i + 25].mean() < 0.54:
                continue
            back = bool(level[: i - 30].max() > 0.55)
            if allowed(float(times[i]), back) and add(float(times[i]) - 1.35, label(back)):
                return

    add(0, "Opening", min(4.0, length))
    add(seconds - length - 1, "Ending")
    voice = active.get("vocals")
    if voice is not None and np.any(voice > 0.5):
        add(max(5.25, float(times[np.argmax(voice > 0.5)]) - 0.35), "First vocal")
    enters("bass", lambda t, back: t <= 0.6 * seconds, lambda back: "Bass returns" if back else "Bass enters")
    enters("drums", lambda t, back: back and t >= 0.5 * seconds, lambda back: "Drums return")
    if "guitar" in active:
        guitar = _smooth(active["guitar"], _PHRASE)
        others = [active[part] for part in ("other", "bass", "drums") if part in active]
        band = _smooth(np.mean(others, axis=0), _PHRASE) if others else np.zeros(size)
        best(guitar, "Guitar detail", (0.08, 0.36), 0.47, 0.45)
        best(guitar - 0.37 * band, "Guitar in focus", (0.39, 0.90), 0.32, 0.45)
    if voice is not None:
        others = [active[part] for part in ("drums", "bass", "other") if part in active]
        if others:
            band = np.mean(others, axis=0)
            best(voice - 0.68 * band, "Exposed vocal", (0.18, 0.92), 0.44)
            best(voice + 0.55 * band, "Voice and band", (0.17, 0.68), 1.05)
        best(voice, "Late vocal", (0.77, 0.97), 0.74)
    if "other" in active:
        best(active["other"], "Keys and effects", (0.12, 0.81), 0.68)
    # A sparse song can leave long stretches without a passage.
    for label, target in (("Midpoint", 0.50), ("Second half", 0.72), ("Early passage", 0.26)):
        best(1 - np.abs(times / seconds - target), label, (target - 0.12, target + 0.12), 0.88)
    return [[start, end, label if sung else _UNSUNG.get(label, label)] for start, end, label in sorted(found)]
