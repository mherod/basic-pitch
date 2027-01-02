"""Play a drum stem with the sounds of any General MIDI player, tuned and shaped like the recording.

A stock kit has one kick, and it rarely has the pitch or the fade of the one in a song. A plain synth
patch can have both. So the low tones of the drums each get a track with bends and expression. What they
leave over is mostly attacks. Those go to the percussion channel, as the stock hits whose measured sound
fits best, and expression shortens their tails.
"""

from typing import Dict, List, NamedTuple, Sequence, Tuple

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import pretty_midi
from scipy import ndimage, signal

from basic_pitch.performance_render import play_tracks
from basic_pitch.resonances import RATE, Tone, band_rms, find_tones, fold, new_song, write_tone

KEYS = range(35, 82)
TONE_EDGES = (25, 78, 128, 227, 351, 550)
_EDGES = np.array(
    [24, 62, 89, 115, 139, 178, 209, 249, 305, 367, 464, 607, 805, 1100, 1520, 2080, 2870, 3930, 5400, 7250]
    + [9220, 12700, 16400]
)
_BEFORE, _SPAN = 4, 43  # Steps of 10 ms before an attack, and in the whole sound of a hit.
_TEST_VELOCITY = 95
_POWER = 0.74
_LENGTH = 0.11
_LEAD = 0.003  # A stock synth patch sounds about this much after its note.
_PER_SECOND = 14.5
# Only one of these sounds at a time on a real kit.
_EXCLUSIVE = ({35, 36}, {42, 44, 46}, {38, 40})


class Hit(NamedTuple):
    step: int
    key: int
    level: float  # 1 is as loud as the test hit.


def play_song(tracks: Sequence[pretty_midi.Instrument], samples: int) -> np.ndarray:
    """Play tracks with the stock soundfont, in stereo and cut to a length."""
    wave = play_tracks(new_song(tracks), tracks, RATE, mono=False)[:samples]
    return np.pad(wave, ((0, samples - len(wave)), (0, 0)))


def hear_kit(kit: int) -> np.ndarray:
    """Measure how each percussion key of a kit sounds from just before its attack, as (key, time, band)."""
    part = pretty_midi.Instrument(kit, is_drum=True, name="Test")
    for index, key in enumerate(KEYS):
        part.notes.append(pretty_midi.Note(_TEST_VELOCITY, key, 0.1 + index, 0.1 + index + _LENGTH))
        part.control_changes.append(pretty_midi.ControlChange(120, 0, 0.96 + index))
    levels = band_rms(play_song([part], RATE * len(KEYS)), _EDGES)
    first = 10 - _BEFORE
    return np.stack([levels[100 * index + first : 100 * index + first + _SPAN] for index in range(len(KEYS))])


def _near_attacks(levels: np.ndarray) -> np.ndarray:
    """Mark the steps around each rise in any part of the spectrum, quiet ones included."""
    marks = np.zeros(len(levels), dtype=bool)
    for bands in (slice(0, 3), slice(3, 7), slice(7, 13), slice(13, None), slice(None)):
        level = np.linalg.norm(levels[:, bands], axis=1)
        floor = max(float(np.quantile(level, 0.995)) * 0.034, 1e-7)
        rise = level - np.concatenate([np.zeros(2), level[:-2]])
        marks[signal.find_peaks(rise, prominence=floor, height=floor * 0.55, distance=4)[0]] = True
    marks = ndimage.maximum_filter1d(marks, 6)
    marks[:3] = True
    return np.asarray(marks)


def match_hits(levels: np.ndarray, sounds: np.ndarray) -> List[Hit]:
    """Find the fewest stock hits that add up to these levels. Take the one that explains most, then the next.

    A hit has to start at an attack, so that a long tail is not filled with more hits.
    """
    weights = np.interp(np.arange(len(_EDGES) - 1), [0, 7, 21], [1.0, 1.2, 0.85])
    target, shapes = levels**_POWER * weights, sounds**_POWER * weights
    norms = np.sqrt(np.sum(shapes**2, axis=(1, 2)))
    audible = norms > 0.015
    units = (shapes / np.maximum(norms, 1e-6)[:, None, None]).astype(np.float32)
    count, span, _ = units.shape
    padded = np.pad(target, ((_BEFORE, span - _BEFORE), (0, 0))).astype(np.float32)
    views = sliding_window_view(padded, span, axis=0)[:-1].transpose(0, 2, 1)
    score = np.full((len(target), count), -np.inf, dtype=np.float32)
    near = np.flatnonzero(_near_attacks(levels))
    for first in range(0, len(near), 512):
        rows = near[first : first + 512]
        score[rows] = views[rows].reshape(len(rows), -1) @ units.reshape(count, -1).T
    score[:, ~audible] = -np.inf
    # How much one hit sounds like another that starts some steps later.
    overlap = np.zeros((count, 2 * span - 1, count), dtype=np.float32)
    for lag in range(span):
        shared = units[:, lag:].reshape(count, -1) @ units[:, : span - lag].reshape(count, -1).T
        overlap[:, span - 1 + lag], overlap[:, span - 1 - lag] = shared, shared.T
    keys = list(KEYS)
    same = np.array([[a == b or any({a, b} <= group for group in _EXCLUSIVE) for b in keys] for a in keys])
    best = score.max(axis=1)
    if not np.any(best > 1e-6):
        return []
    floor = 0.042 * float(np.quantile(best[best > 0], 0.995))
    found: List[Tuple[int, int]] = []
    amounts: List[float] = []
    while len(found) < _PER_SECOND * len(target) / 100:
        step = int(best.argmax())
        if best[step] < floor:
            break
        index = int(score[step].argmax())
        # Leave some room for another hit at the same moment. The levels are fitted again below.
        amount = float(best[step]) * 0.84
        first, last = max(0, step - span + 1), min(len(target), step + span)
        score[first:last] -= overlap[index, span - 1 + first - step : span - 1 + last - step] * amount
        block = slice(max(0, step - 5), step + 6)
        score[block] = np.where(same[index], -np.inf, score[block])
        best[first:last] = score[first:last].max(axis=1)
        found.append((step, index))
        amounts.append(amount)
    left = padded.copy()
    for (step, index), amount in zip(found, amounts):
        left[step : step + span] -= units[index] * amount
    for _ in range(4):
        for hit, (step, index) in enumerate(found):
            amount = max(0.0, amounts[hit] + float(np.sum(left[step : step + span] * units[index])))
            left[step : step + span] += units[index] * (amounts[hit] - amount)
            amounts[hit] = amount
    return sorted(
        Hit(step, keys[index], float((amount / norms[index]) ** (1 / _POWER)))
        for (step, index), amount in zip(found, amounts)
        if amount >= 0.56 * floor
    )


def write_hits(hits: Sequence[Hit], kit: int) -> pretty_midi.Instrument:
    """Write hits on the percussion channel. The loudest come close to full velocity."""
    part = pretty_midi.Instrument(kit, is_drum=True, name="Drum attacks")
    part.control_changes = [
        pretty_midi.ControlChange(number, value, 0.0) for number, value in ((7, 126), (91, 0), (93, 0))
    ]
    loud = float(np.quantile([hit.level for hit in hits], 0.995)) if hits else 1.0
    scale = 1.32 * min(2.4, 1.48 / max(loud, 1e-5))
    following: Dict[int, float] = {}
    for hit in sorted(hits, reverse=True):
        velocity = min(127, round(_TEST_VELOCITY * float(np.sqrt(hit.level * scale))))
        start = hit.step / 100
        end = min(start + _LENGTH, following.get(hit.key, np.inf) - 0.005)
        if velocity >= 12 and end - start >= 0.012:
            part.notes.append(pretty_midi.Note(velocity, hit.key, start, end))
            following[hit.key] = start
    part.notes.reverse()
    return part


def _play_attacks(levels: np.ndarray, kit: int, samples: int) -> List[pretty_midi.Instrument]:
    part = write_hits(match_hits(levels, hear_kit(kit)), kit)
    if not part.notes:
        return []
    played = band_rms(play_song([part], samples), _EDGES)
    weights = np.where(_EDGES[:-1] >= 570, 1.0, 0.07)
    wanted, heard = (np.linalg.norm(found * weights, axis=1) for found in (levels, played))
    quiet = float(np.quantile(wanted, 0.995)) * 0.005 + 1e-8
    change = ndimage.gaussian_filter1d((wanted + quiet) / (heard + quiet), 0.6) * 0.89
    codes = np.where(wanted < quiet, 0, np.round(127 * np.sqrt(np.clip(change, 0, 1)))).astype(int)
    sent = None
    for step, code in enumerate(codes.tolist()):
        if sent is None or abs(code - sent) > 2 or (code == 0 and sent):
            part.control_changes.append(pretty_midi.ControlChange(11, code, max(0.0, step / 100 - 0.005)))
            sent = code
    return [part]


def _tune_tone(tone: Tone, program: int, edges: Sequence[float], samples: int) -> pretty_midi.Instrument:
    """Write a tone for a synth patch. Play it once, and correct its expression by what was heard."""
    top = float(np.quantile(tone.level, 0.995))
    floor = max(1e-4, top * 0.021)
    levels = np.clip(tone.level / 0.12, 0, 1)
    heard = band_rms(play_song([write_tone(tone, program, levels, _LEAD)], samples), edges, 8, tone.rate)[:, 0]
    wanted = np.sqrt(ndimage.gaussian_filter1d(tone.level**2, 1.6))
    levels = np.clip(levels * np.clip((wanted + floor) / (heard[: len(wanted)] + floor), 0.24, 5) ** 0.96, 0, 1)
    return write_tone(tone, program, levels, _LEAD)


def fit_drums(stem: np.ndarray, kit: int, programs: Sequence[int], room: int = 5) -> List[pretty_midi.Instrument]:
    """Write a drum stem for a stock kit, and a synth patch for each low tone.

    The programs belong to the bands between ``TONE_EDGES``. There is room for this many tones, since each
    one needs a channel for its own bends. The quietest tones stay with the kit.
    """
    tones = [tone for tone in find_tones(fold(stem), TONE_EDGES) if tone.band < len(programs)]
    strongest = sorted(tones, key=lambda tone: -float(np.sum(tone.level**2)))[: max(0, room)]
    tracks: List[pretty_midi.Instrument] = []
    for tone in sorted(strongest, key=lambda tone: tone.band):
        tone.name = f"Drum tone {len(tracks) + 1}"
        edges = TONE_EDGES[tone.band : tone.band + 2]
        tracks.append(_tune_tone(tone, programs[tone.band], edges, len(stem)))
    levels = band_rms(stem, _EDGES)
    played = band_rms(play_song(tracks, len(stem)), _EDGES) if tracks else np.zeros_like(levels)
    left = np.sqrt(np.maximum(0, levels**2 - played**2))
    if tracks:
        # A stock kick under the tones would double their body.
        left[:, _EDGES[1:] < TONE_EDGES[-1]] *= 0.34
    return [*tracks, *_play_attacks(left, kit, len(stem))]
