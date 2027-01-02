"""Tell what a separated stem really holds, so that one instrument keeps one sound.

Separation names its stems before it hears them. An instrumental still gets a vocal stem,
and a bowed line can move from there to another stem in the middle of a phrase. The audio
tagging model hears whether a phrase is a voice or bowed strings, whatever its stem is called.
"""

from copy import deepcopy
from typing import Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import pretty_midi

from basic_pitch.sound_events import FRAME_HOP_S, FRAME_WINDOW_S, SoundEventModel

# AudioSet classes. Speech includes rap and spoken samples. The model can hear yodelling and
# chant in a bowed line, so they do not count. Neither do plucked strings.
_VOICE = (0, 1, 2, 3, 24, 25, 29, 30, 31, 32, 249, 250)
_BOWED = (184, 185, 186, 188, 189)

# A sustained General MIDI ensemble first, then solo strings.
STRINGS = (48, 49, 42, 40)
BOWED = "Bowed strings"

_HOP = 0.05
_QUIET_DB = -50.0


class Passage(NamedTuple):
    """One phrase of a stem, and what the tagging model hears in it: ``voice``, ``bowed`` or ``other``."""

    start: float
    end: float
    kind: str


class StemContent(NamedTuple):
    """The phrases of each stem. ``sung`` is None if nothing could check the vocal stem."""

    passages: Dict[str, List[Passage]]
    sung: Optional[bool]


def find_phrases(audio: np.ndarray, rate: int) -> List[Tuple[float, float]]:
    """Find where a stem sounds. Short rests stay inside a phrase."""
    size = round(_HOP * rate)
    count = len(audio) // size
    if not count:
        return []
    level = 10 * np.log10(np.mean(audio[: count * size].reshape(count, size).astype(float) ** 2, axis=1) + 1e-12)
    active = level > max(_QUIET_DB, float(np.percentile(level, 98)) - 30)
    edges = np.flatnonzero(np.diff(np.r_[0, active.astype(int), 0]))
    phrases: List[List[float]] = []
    for start, end in edges.reshape(-1, 2) * size / rate:
        if phrases and start - phrases[-1][1] <= 0.4:
            phrases[-1][1] = end
        else:
            phrases.append([start, end])
    return [(float(start), float(end)) for start, end in phrases if end - start >= 0.3]


def _voice_share(audio: np.ndarray, rate: int, voice: np.ndarray) -> float:
    """Return the share of a stem's energy in frames where the model clearly hears a voice.

    Energy keeps faint artefacts in a nearly empty stem from counting as much as its music.
    """
    power = np.zeros(len(voice))
    for i in range(len(voice)):
        clip = audio[round(i * FRAME_HOP_S * rate) : round((i * FRAME_HOP_S + FRAME_WINDOW_S) * rate)]
        power[i] = np.mean(clip.astype(float) ** 2) if len(clip) else 0.0
    return float(power[voice > 0.3].sum() / power.sum()) if power.any() else 0.0


def _load_model() -> Optional[SoundEventModel]:
    try:
        return SoundEventModel()
    except (ImportError, OSError, ValueError) as error:
        print(f"Could not check the stems for singing. {error}")
        return None


def identify(stems: Mapping[str, np.ndarray], rate: int, model: Optional[SoundEventModel] = None) -> StemContent:
    """Classify each phrase of the vocal, guitar and other stems. Load the tagging model if none is given.

    A bowed line that leaves one stem usually enters another within a second. In a vocal stem
    without singing, a phrase that continues bowed strings in this way is bowed as well.
    """
    names = [name for name in ("vocals", "other", "guitar") if name in stems]
    phrases = {name: find_phrases(stems[name], rate) for name in names}
    if not any(phrases.values()):
        return StemContent({}, False if "vocals" in stems else None)
    model = model or _load_model()
    if model is None:
        return StemContent({}, None)
    sung: Optional[bool] = None
    passages: Dict[str, List[Passage]] = {}
    for name in names:
        if not phrases[name]:
            sung = False if name == "vocals" else sung
            continue
        scores = model.predict(stems[name], rate)
        voice, bowed = (scores[:, list(kinds)].max(axis=1) for kinds in (_VOICE, _BOWED))
        if name == "vocals":
            sung = _voice_share(stems[name], rate, voice) >= 0.08
        centres = np.arange(len(scores)) * FRAME_HOP_S + FRAME_WINDOW_S / 2
        found = []
        for start, end in phrases[name]:
            inside = (centres > start) & (centres < end)
            if not inside.any():
                inside = np.arange(len(centres)) == np.argmin(np.abs(centres - (start + end) / 2))
            spoken, strings = float(voice[inside].mean()), bowed[inside]
            kind = "other"
            if spoken >= 0.25 or (name == "vocals" and sung and spoken >= 0.05):
                kind = "voice"
            elif strings.mean() >= (0.15 if name == "vocals" and sung else 0.04) and strings.max() >= 0.2:
                kind = "bowed"
            found.append(Passage(start, end, kind))
        passages[name] = found
    if sung is False and "vocals" in passages:
        lines = [p for name in ("other", "guitar") for p in passages.get(name, []) if p.kind == "bowed"]
        passages["vocals"] = [
            p._replace(kind="bowed") if p.kind == "other" and _continues(p, lines) else p for p in passages["vocals"]
        ]
    return StemContent(passages, sung)


def _continues(phrase: Passage, others: Sequence[Passage]) -> bool:
    """Tell whether another stem hands its line to this phrase, takes it over, or shares most of it."""
    half = 0.5 * (phrase.end - phrase.start)
    return any(
        -0.5 <= phrase.start - p.end <= 1.2
        or -0.5 <= p.start - phrase.end <= 1.2
        or min(phrase.end, p.end) - max(phrase.start, p.start) >= half
        for p in others
    )


def _connect(notes: Sequence[pretty_midi.Note], audio: np.ndarray, rate: int) -> List[pretty_midi.Note]:
    """Join pieces of one bowed note where the recording carries on between them."""
    size = max(1, round(0.01 * rate))
    count = len(audio) // size
    level = 10 * np.log10(np.mean(audio[: count * size].reshape(count, size).astype(float) ** 2, axis=1) + 1e-12)
    joined: List[pretty_midi.Note] = []
    last: Dict[int, pretty_midi.Note] = {}
    for note in sorted(deepcopy(list(notes)), key=lambda n: n.start):
        before = last.get(note.pitch)
        if before is not None and note.start - before.end <= 0.15:
            a, b = round(before.end * rate / size), round(note.start * rate / size)
            around = level[max(0, a - 8) : b + 8]
            held = level[max(0, a - 2) : b + 3]
            if len(held) and held.min() > np.median(around) - 6 and held.max() < np.median(around) + 4:
                before.end = max(before.end, note.end)
                before.velocity = max(before.velocity, note.velocity)
                continue
        joined.append(note)
        last[note.pitch] = note
    return joined


def _within(note: pretty_midi.Note, passages: Sequence[Passage], kind: str) -> bool:
    centre = min(note.start + 0.1, (note.start + note.end) / 2)
    nearest = min(passages, key=lambda p: max(p.start - centre, centre - p.end), default=None)
    return nearest is not None and nearest.kind == kind


def _take(
    part: pretty_midi.Instrument, passages: Sequence[Passage], kind: str, name: str, program: int
) -> Tuple[pretty_midi.Instrument, pretty_midi.Instrument]:
    """Move the notes and bends of one kind of phrase to a new track."""
    kept, moved = deepcopy(part), pretty_midi.Instrument(program, name=name)
    moved.notes = [n for n in kept.notes if _within(n, passages, kind)]
    kept.notes = [n for n in kept.notes if not _within(n, passages, kind)]
    spans = [(n.start - 1e-6, n.end + 1e-6) for n in moved.notes]
    moved.pitch_bends = [b for b in kept.pitch_bends if any(a <= b.time <= z for a, z in spans)]
    taken = {id(b) for b in moved.pitch_bends}
    kept.pitch_bends = [b for b in kept.pitch_bends if id(b) not in taken]
    moved.control_changes = deepcopy(part.control_changes) if moved.pitch_bends else []
    return kept, moved


def separate_identities(
    tracks: Mapping[str, pretty_midi.Instrument], audio: Mapping[str, np.ndarray], rate: int, content: StemContent
) -> Tuple[Dict[str, pretty_midi.Instrument], Dict[str, pretty_midi.Instrument]]:
    """Give a bowed line its own tracks, and take other instruments out of an unsung vocal track.

    Each new track still comes from a single stem, so it can be compared with it. The bowed
    tracks share one sound. Return the reduced tracks, then the new ones.
    """
    reduced: Dict[str, pretty_midi.Instrument] = {}
    extra: Dict[str, pretty_midi.Instrument] = {}
    for stem in ("other", "vocals", "guitar"):
        passages = content.passages.get(stem, [])
        if stem not in tracks or not tracks[stem].notes or not passages:
            continue
        rest, bowed = _take(tracks[stem], passages, "bowed", BOWED, STRINGS[0])
        if bowed.notes:
            bowed.notes = _connect(bowed.notes, audio[stem], rate)
            bowed.name = BOWED if stem == "other" else f"{BOWED} in {stem}"
            extra["strings" if stem == "other" else f"strings_{stem}"] = bowed
            reduced[stem] = rest
        if stem == "vocals" and content.sung is False:
            host = tracks.get("other") or tracks.get("guitar")
            rest, spill = _take(rest, passages, "other", "Instrument in vocals", host.program if host else 4)
            if spill.notes:
                extra["vocals_spill"] = spill
                reduced[stem] = rest
    return reduced, extra
