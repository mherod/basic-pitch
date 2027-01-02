"""Keep short, deliberate silences silent, even when every other repeat plays through them."""

from copy import deepcopy
from typing import List, Sequence, Tuple

import numpy as np
import pretty_midi
from scipy import ndimage

Break = Tuple[float, float]

_HOP_S = 0.01
_DROP_DB = 30.0
_SHORTEST = 0.2
_LONGEST = 4.0
_EARLY = 0.06  # A detector can place an attack this far before the sound returns.


def find_breaks(audio: np.ndarray, sample_rate: int) -> List[Break]:
    """Find silences with louder music on both sides. Audio is the full mix, in mono.

    The level is compared with the music next to it, so a quiet intro or a slow fade is not a
    break, and neither is the silence before the first note or after the last.
    """
    hop = round(_HOP_S * sample_rate)
    count = len(audio) // hop
    if count < 100:
        return []
    power = np.mean(audio[: count * hop].astype(float).reshape(-1, hop) ** 2, axis=1)
    level = 10 * np.log10(power + 1e-10)
    if level.max() < -60:
        return []
    # The loudest tenth of each second. One click cannot make a quiet passage look loud.
    loud = ndimage.percentile_filter(level, 90, size=100, mode="nearest")
    quiet = level < ndimage.maximum_filter1d(loud, 201) - _DROP_DB
    edges = np.flatnonzero(np.diff(np.r_[0, quiet.astype(int), 0]))
    breaks = []
    for a, b in zip(edges[::2], edges[1::2]):
        if not _SHORTEST <= (b - a) * _HOP_S <= _LONGEST or a < 50 or b > count - 50:
            continue
        inside = float(np.percentile(level[a:b], 75))
        before, after = np.percentile(level[max(0, a - 100) : a], 75), np.percentile(level[b : b + 100], 75)
        if min(before, after) - inside >= _DROP_DB:
            # At 22.05 kHz a hop is a little shorter than 10 ms, and that adds up over a song.
            breaks.append((float(a * hop / sample_rate), float(b * hop / sample_rate)))
    return breaks


def clear_breaks(track: pretty_midi.Instrument, breaks: Sequence[Break]) -> pretty_midi.Instrument:
    """Remove attacks inside each break and end the notes held into it.

    A note that lasts beyond a break starts again when the sound returns. Return the original
    track if it already leaves every break empty.
    """
    result = deepcopy(track)
    for start, end in breaks:
        kept: List[pretty_midi.Note] = []
        for note in result.notes:
            inside = start + 0.02 <= note.start < end - _EARLY
            held = note.start < start + 0.02 and note.end > start + 0.02
            if not inside and not held:
                kept.append(note)
                continue
            if held:
                kept.append(pretty_midi.Note(note.velocity, note.pitch, note.start, max(start, note.start + 0.02)))
            if note.end > end + _EARLY and not track.is_drum:
                returns = any(n.pitch == note.pitch and abs(n.start - end) <= _EARLY for n in result.notes)
                if not returns:
                    kept.append(pretty_midi.Note(note.velocity, note.pitch, end, note.end))
        result.notes = kept

    def shape(notes: Sequence[pretty_midi.Note]) -> List[Tuple[float, float, int]]:
        return sorted((n.start, n.end, n.pitch) for n in notes)

    return track if shape(result.notes) == shape(track.notes) else result
