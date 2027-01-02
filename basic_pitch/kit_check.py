"""Compare whole drum parts at one loudness, alone and over the rest of the song.

Attacks can line up while the drums sound wrong, and a louder kit can pass for a closer one. So every
version is heard at the same loudness, and its energy in seven bands is compared every 10 ms as well. That
shows a wrong sound, a doubled hit and a rest that was filled in. The other parts never change.
"""

from typing import Any, Dict, Mapping, NamedTuple, Optional, Sequence

import numpy as np
import pretty_midi

from basic_pitch import performance_evaluation as ev
from basic_pitch.performance_hits import RATE
from basic_pitch.performance_stems import StemReference, loudness, measure_loudness, play_stem, resample

_HOP = RATE // 100
EDGES = (27, 115, 260, 750, 2300, 5100, 8800, 16000)
KEPT = ("timing", "coverage", "missing_seconds", "lag_ms")
_SAME_LOUDNESS = 0.35
PLACES = {"stem": "against its stem", "mix": "in the full mix"}


def band_levels(wave: np.ndarray, top: float) -> np.ndarray:
    """Return the level in each band every 10 ms, as (frame, band). Leave out what lies above ``top`` Hz."""
    size = 4 * _HOP
    padded = np.pad(wave, (size // 2, size))
    views = np.lib.stride_tricks.sliding_window_view(padded, size)[::_HOP][: len(wave) // _HOP]
    window = np.hanning(size).astype(np.float32)
    edges = np.searchsorted(np.fft.rfftfreq(size, 1 / RATE), np.minimum(EDGES, top))
    result = np.zeros((len(views), len(EDGES) - 1), dtype=np.float32)
    for first in range(0, len(views), 1024):
        power = np.abs(np.fft.rfft(views[first : first + 1024] * window)) ** 2
        for band, (low, high) in enumerate(zip(edges, edges[1:])):
            result[first : first + 1024, band] = np.sqrt(power[:, low:high].sum(axis=1))
    return result


def levels_at(wave: np.ndarray, loud: float, top: float) -> np.ndarray:
    """Return the band levels that a sound would have at a given ``loudness``, in dB."""
    return band_levels(wave * 10 ** ((loud - loudness(wave, RATE)) / 20), top)


def band_error(recorded: np.ndarray, played: np.ndarray) -> float:
    """Return how far two sets of band levels differ. Nothing played scores 1, and less is closer."""
    a, b = (np.maximum(levels, 0) ** 0.65 for levels in (recorded, played))
    return round(float(np.sqrt(np.sum((a - b) ** 2) / max(float(np.sum(a**2)), 1e-10))), 4)


class _Place(NamedTuple):
    """A recording to compare with, and what was measured in it."""

    features: ev._Features
    bands: np.ndarray
    level: float
    top: float


class KitCheck:
    """Hear each version of a drum stem's tracks alone, and with the other parts as they are."""

    def __init__(
        self, item: StemReference, midi: pretty_midi.PrettyMIDI, song: np.ndarray, fonts: Sequence[Any] = ()
    ) -> None:
        """Song is the mono recording at 32 kHz. The fonts also play the other parts."""
        self.names = item.after
        stem = resample(item.samples, item.rate, RATE)
        self.frames = max(len(stem), len(song)) // _HOP
        others = [track for track in midi.instruments if track.name not in item.after and track.notes]
        self.rest = play_stem(midi, others, self.frames, fonts)
        self.places = {"stem": self._place(stem, item.rate / 2), "mix": self._place(song, RATE / 2)}

    def _place(self, wave: np.ndarray, top: float) -> _Place:
        wave = np.pad(wave, (0, max(0, self.frames * _HOP - len(wave))))[: self.frames * _HOP]
        features = ev._features(resample(wave, RATE, ev._RATE), self.frames)
        return _Place(features, band_levels(wave, top), loudness(wave, RATE), top)

    def play(self, midi: pretty_midi.PrettyMIDI, fonts: Sequence[Any] = ()) -> np.ndarray:
        tracks = [track for track in midi.instruments if track.name in self.names and track.notes]
        return play_stem(midi, tracks, self.frames, fonts)

    def score(self, midi: pretty_midi.PrettyMIDI, fonts: Sequence[Any] = ()) -> Dict[str, Any]:
        """Measure the stem's tracks as they are in this version."""
        wave = self.play(midi, fonts)
        result: Dict[str, Any] = {"lufs": round(measure_loudness(wave, RATE), 2)}
        for name, place in self.places.items():
            sound = wave if name == "stem" else wave + self.rest
            features = ev._features(resample(sound, RATE, ev._RATE), self.frames)
            found = ev._measure(place.features, features, 0, self.frames)
            error = band_error(place.bands, levels_at(sound, place.level, place.top))
            result[name] = {**{key: found[key] for key in KEPT}, "band_error": error}
        return result


def objection(old: Mapping[str, Any], new: Mapping[str, Any], places: Mapping[str, str] = PLACES) -> Optional[str]:
    """Say why one version is no better than another, or return None.

    It must be closer in its bands, alone and in the mix, and as good in everything else.
    """
    if abs(new["lufs"] - old["lufs"]) > _SAME_LOUDNESS:
        return "Cannot be as loud as the part that it replaces"
    for name, where in places.items():
        a, b = old[name], new[name]
        if b["band_error"] > a["band_error"] - 0.0001:
            return f"No closer in tone and level {where}"
        if (b["timing"] or 0.0) < (a["timing"] or 0.0) - 0.001:
            return f"Lower attack match {where}"
        if (b["coverage"] or 0.0) < (a["coverage"] or 0.0) - 0.005:
            return f"Lower sound coverage {where}"
        if b["missing_seconds"] > a["missing_seconds"] + 0.05:
            return f"More missing sound {where}"
        if abs(b["lag_ms"] or 0) > max(3, abs(a["lag_ms"] or 0)):
            return f"Further off the beat {where}"
    return None
