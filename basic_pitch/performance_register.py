"""Decide which octave a single voice is in, and find a second voice that sings above it.

A pitch tracker that follows the strongest partial jumps an octave when a singer opens a vowel. The
partials tell the truth: a tone of 330 Hz also has partials at 990 and 1650 Hz, which a tone of
660 Hz cannot make. So a jump is undone only when the melody around it and the partials both say so.

A second singer has partials of their own. Notes a third or a fourth above the lead share few
partials with it, so two of them that hold steady together are another voice, not an overtone.
"""

from copy import deepcopy
from typing import List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import pretty_midi
from scipy import ndimage

RATE = 16000
_HOP = 160  # 10 ms, as in the melody tracker.
_WIDTH = 2048
_FFT = 8192
_AROUND = 650  # Frames on each side that set the local register.
_AWAY = 8.25
_SUSTAINED = 300  # A voice that stays in another octave for three seconds has moved there.
_INTERVALS = (3, 4, 5, 7, 8, 9)
_TOGETHER = 50  # Shorter pairs are more often a chord that leaked from another stem.
# A lower tone is there if its first or third partial comes this close to the second, in dB. In the
# sung and played parts measured so far, 95% of true tones do.
_HEARD = -20

Line = Tuple[np.ndarray, np.ndarray]


class Harmony(NamedTuple):
    """One note of a second voice. The level is relative to the lead, in dB."""

    start: float
    end: float
    pitch: int
    level: float


def _spectra(wave: np.ndarray, frames: np.ndarray) -> np.ndarray:
    """Return spectra in dB around some 10 ms frames, as (frame, bin)."""
    padded = np.pad(wave, (_WIDTH // 2, _WIDTH)).astype(np.float32)
    index = np.clip(frames * _HOP, 0, len(padded) - _WIDTH)[:, None] + np.arange(_WIDTH)
    return np.asarray(20 * np.log10(np.abs(np.fft.rfft(padded[index] * np.hanning(_WIDTH), _FFT)) + 1e-6))


def _level(spectra: np.ndarray, hertz: float) -> np.ndarray:
    """Return the strongest level within 40 cents of a frequency, in every frame."""
    if hertz * 1.03 >= RATE / 2:
        return np.full(len(spectra), -120.0)
    low, high = (int(np.rint(hertz * ratio * _FFT / RATE)) for ratio in (0.977, 1.023))
    return np.asarray(spectra[:, max(1, low) : max(low + 1, high) + 1].max(axis=1))


def _runs(mask: np.ndarray) -> List[Tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(int), [0]])))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]


def local_register(line: Line) -> np.ndarray:
    """Return the usual pitch around each frame. A few wrong octaves do not move it."""
    pitch, clear = line
    if not clear.any():
        return np.zeros(len(pitch))
    anchors = np.arange(0, len(pitch), 50)
    centers = []
    for at in anchors:
        span = slice(max(0, at - _AROUND), at + _AROUND)
        heard = pitch[span][clear[span]]
        if not len(heard):
            centers.append(np.nan)
            continue
        votes = ndimage.gaussian_filter1d(np.bincount(np.clip(np.rint(heard), 0, 127).astype(int), None, 128) * 1.0, 3)
        near = heard[np.abs(heard - np.argmax(votes)) < 7]
        centers.append(float(np.median(near)) if len(near) else float(np.median(heard)))
    found = np.asarray(centers)
    known = np.isfinite(found)
    return np.asarray(np.interp(np.arange(len(pitch)), anchors[known], found[known]))


def settle_octaves(wave: np.ndarray, line: Line) -> Line:
    """Return a tracked melody without the octave jumps that its own partials contradict. Audio is at 16 kHz."""
    pitch, clear = line
    away = pitch - local_register(line)
    result = pitch.copy()
    for sign in (1, -1):
        jumped = clear & (sign * away > _AWAY) & (np.abs(sign * away - 12) < 4.6)
        for a, b in _runs(ndimage.binary_closing(jumped, iterations=3)):
            if not 4 <= b - a <= _SUSTAINED:
                continue
            spectra = _spectra(wave, np.linspace(a, b - 1, min(8, b - a)).astype(int))
            root = float(440 * 2 ** ((np.median(pitch[a:b]) - 69) / 12)) / (2 if sign > 0 else 1)
            # Partials that only the lower tone can make, beside one that both would share.
            alone = max(float(np.median(_level(spectra, root * k))) for k in (1, 3))
            heard = alone - float(np.median(_level(spectra, root * 2))) > _HEARD
            if heard == (sign > 0):
                result[a:b] -= 12 * sign
    return result, clear


def settle_register(track: pretty_midi.Instrument, line: Line) -> pretty_midi.Instrument:
    """Return the track with each note in the octave of the settled melody. Leave chords alone."""
    pitch, clear = line
    result = deepcopy(track)
    notes = sorted(result.notes, key=lambda n: n.start)
    changed = False
    for i, note in enumerate(notes):
        span = slice(round(note.start * 100) + 2, max(round(note.start * 100) + 5, round(note.end * 100) - 1))
        heard = pitch[span][clear[span]]
        if len(heard) < max(3, 0.5 * (span.stop - span.start)):
            continue
        near = notes[max(0, i - 3) : i] + notes[i + 1 : i + 4]
        if any(min(n.end, note.end) - max(n.start, note.start) > 0.4 * (note.end - note.start) for n in near):
            continue
        gap = float(np.median(heard)) - note.pitch
        shift = int(12 * np.rint(gap / 12))
        if abs(shift) == 12 and abs(gap - shift) < 0.8:
            note.pitch += shift
            changed = True
    return result if changed else track


def _second_voice(spectra: np.ndarray, lead: float) -> Optional[Tuple[int, np.ndarray, np.ndarray]]:
    """Find a pitch above the lead with steady partials of its own. Return it, its frames and level.

    One partial is enough where it is almost as strong as the lead and stands far above its surroundings.
    """
    root = 440 * 2 ** ((lead - 69) / 12)
    main = np.maximum(_level(spectra, root), _level(spectra, 2 * root))
    best: Optional[Tuple[int, np.ndarray, np.ndarray]] = None
    for interval in _INTERVALS:
        own = root * 2 ** (interval / 12)
        # Skip a partial that the lead also has, such as the third partial of a fifth.
        kept = [k for k in (1, 2, 3) if min(abs(12 * np.log2(own * k / (root * j))) for j in range(1, 10)) > 0.6]
        levels = np.array([_level(spectra, own * k) for k in kept])
        # A peak stands above the space on both sides of it. The slope of a stronger partial does not.
        sides = np.array([[_level(spectra, own * k * r) for r in (0.94, 1.06)] for k in kept]).max(axis=1)
        clear = (levels > sides + 6) & (levels > main - 20)
        strong = kept[0] == 1 and (levels[0] > sides[0] + 12) & (levels[0] > main - 14)
        steady = (clear.sum(axis=0) >= 2) | strong
        if steady.any() and (best is None or steady.sum() > best[1].sum()):
            best = int(np.rint(lead)) + interval, steady, levels.max(axis=0) - main
    return best


def find_harmony(wave: np.ndarray, line: Line, notes: Sequence[pretty_midi.Note]) -> List[Harmony]:
    """List the notes of a second voice that sounds together with sustained notes of the lead."""
    pitch, clear = line
    found: List[Harmony] = []
    for note in notes:
        a, b = round(note.start * 100) + 3, min(len(pitch), round(note.end * 100) - 2)
        if b - a < _TOGETHER or np.mean(clear[a:b]) < 0.4:
            continue
        frames = np.arange(a, b, 2)
        voice = _second_voice(_spectra(wave, frames), float(note.pitch))
        if voice is None:
            continue
        key, steady, level = voice
        for start, end in _runs(ndimage.binary_closing(steady, iterations=3)):
            if 2 * (end - start) >= _TOGETHER and steady[start:end].mean() >= 0.7:
                loud = float(np.median(level[start:end]))
                found.append(Harmony(frames[start] / 100, (frames[end - 1] + 2) / 100, key, round(loud, 1)))
    return found


def sing_harmony(
    lead: pretty_midi.Instrument, found: Sequence[Harmony], name: str = "Vocal harmony"
) -> Optional[pretty_midi.Instrument]:
    """Give the second voice a track of its own, with the sound and the expression of the lead."""
    if not found:
        return None
    result = pretty_midi.Instrument(lead.program, name=name)
    result.control_changes = [deepcopy(c) for c in lead.control_changes if c.number in (7, 10, 11, 91)]
    for item in found:
        near = min(lead.notes, key=lambda n: abs(n.start - item.start))
        velocity = int(np.clip(round(near.velocity * 10 ** (min(0.0, item.level) / 40)), 1, 127))
        result.notes.append(pretty_midi.Note(velocity, item.pitch, item.start, item.end))
    return result
