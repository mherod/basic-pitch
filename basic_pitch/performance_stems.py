"""Compare each separated stem with a solo render of everything transcribed from it.

A stem can be split across several MIDI tracks. They play together here, since any one
of them alone would seem to miss notes. Each role needs its own checks: a melody has a
pitch contour, drums have hits, and a backing part has harmony and coverage.

Separation also leaves faint copies of other instruments in a stem. Those frames are
reported as leakage and never counted as missing notes.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from math import gcd
from pathlib import Path
import re
import subprocess
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import librosa
import numpy as np
import pretty_midi
from scipy import ndimage, signal

from basic_pitch import performance_evaluation as ev
from basic_pitch.performance_hits import RATE, check_hits, compare_hits
from basic_pitch.performance_pitch import _LEAD_RATE
from basic_pitch.performance_register import settle_octaves
from basic_pitch.performance_render import play_tracks
from basic_pitch.performance_voice import compare_voice, follow_pitch
from basic_pitch.stem_identity import Passage

_ROLES = {"vocals": "melody", "bass": "bass", "drums": "drums"}
_FAINT_DB = -30.0
_AUDITION_DB = -20.0
_FLOOR, _DEEP = 30.0, 18.0  # The lowest bass notes to follow, in Hz, usually and in a very low part.
_CUT_OFF = 24  # A part with this many frames at the usual floor goes below it.


@dataclass(frozen=True)
class StemReference:
    """One separated stem and the tracks made from it, before and after the arrangement."""

    stem: str
    samples: np.ndarray
    rate: int
    before: Tuple[str, ...]
    after: Tuple[str, ...]
    # Seconds in which another stem's track plays a sound that this stem shares.
    ignored: Tuple[Tuple[float, float], ...] = ()
    # Other ways to play this stem, as tracks by result name. The first is in the arrangement.
    routes: Mapping[str, Mapping[str, pretty_midi.Instrument]] = field(default_factory=dict)
    # Whether a vocal stem holds singing or speech. None means that nothing checked it.
    sung: Optional[bool] = None
    passages: Tuple[Passage, ...] = ()

    @property
    def others(self) -> Tuple[str, ...]:
        """Name the tracks that no route replaces, such as strings that share the stem with a voice."""
        split = {track.name for route in self.routes.values() for track in route.values()}
        return tuple(name for name in self.after if name not in split)


@dataclass
class StemEvidence:
    """Features of the stem and its two solo renders, with frames of leakage blanked in all three."""

    ref: ev._Features
    before: ev._Features
    after: ev._Features
    tracks: Tuple[str, ...]
    hidden: Optional[np.ndarray] = None
    ambiguous: bool = False
    level_db: float = _AUDITION_DB


def resample(samples: np.ndarray, rate: int, target: int) -> np.ndarray:
    common = gcd(rate, target)
    return np.asarray(signal.resample_poly(samples, target // common, rate // common), dtype=np.float32)


def loudness(wave: np.ndarray, rate: int) -> float:
    """Return the level of the sounding parts in dB, so silence cannot make a sparse part seem quiet."""
    body = signal.sosfilt(signal.butter(2, 60, btype="highpass", fs=rate, output="sos"), wave)
    size = rate // 20
    power = np.mean(body[: len(body) // size * size].reshape(-1, size) ** 2, axis=1)
    if not power.size or power.max() < 1e-10:
        return -120.0
    return float(10 * np.log10(np.mean(power[power > power.max() / 1000])))


def measure_loudness(wave: np.ndarray, rate: int = 44100) -> float:
    """Return the integrated loudness of mono or stereo audio in LUFS."""
    channels = str(wave.shape[1] if wave.ndim > 1 else 1)
    command = ["ffmpeg", "-hide_banner", "-nostdin", "-f", "f32le", "-ar", str(rate), "-ac", channels, "-i", "-"]
    command += ["-af", "ebur128=framelog=verbose", "-f", "null", "-"]
    sound = np.ascontiguousarray(wave, dtype="<f4").tobytes()
    result = subprocess.run(command, input=sound, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    found = re.findall(rb"I:\s+(-?[\d.]+|-inf|nan) LUFS", result.stderr)
    value = float(found[-1]) if found else -70.0
    return value if np.isfinite(value) else -70.0


def find_leakage(stems: Mapping[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Mark frames that quietly copy another stem. Audio is mono at 16 kHz. Frames last 10 ms.

    A leak follows the phase of the louder stem. A separate quiet part does not.
    """
    width, hop = 1024, 640
    window = np.hanning(width).astype(np.float32)
    spectra: Dict[str, np.ndarray] = {}
    for name, wave in stems.items():
        padded = np.pad(wave, (width // 2, width // 2))
        views = np.lib.stride_tricks.sliding_window_view(padded, width)[::hop]
        spectra[name] = np.fft.rfft(views * window).astype(np.complex64)

    def smooth(values: np.ndarray) -> np.ndarray:
        return np.asarray(ndimage.uniform_filter1d(values, 5, mode="nearest"))

    power = {name: smooth(np.sum(np.abs(x) ** 2, axis=1)) for name, x in spectra.items()}
    leaks = {name: np.zeros(len(x), dtype=bool) for name, x in spectra.items()}
    names = list(spectra)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            count = min(len(spectra[a]), len(spectra[b]))
            cross = np.sum(spectra[a][:count] * np.conj(spectra[b][:count]), axis=1)
            shared = np.hypot(smooth(cross.real), smooth(cross.imag))
            coherence = shared / np.sqrt(power[a][:count] * power[b][:count] + 1e-12)
            for quiet, loud in ((a, b), (b, a)):
                leaks[quiet][:count] |= (coherence > 0.4) & (power[quiet][:count] < power[loud][:count] / 16)
    return {name: np.repeat(leak, hop // ev._HOP) for name, leak in leaks.items()}


def _hide(features: ev._Features, hidden: np.ndarray) -> ev._Features:
    """Remove frames from every measurement, whichever version they belong to."""
    keep = ~hidden[: len(features.active)]
    chroma = features.chroma.copy()
    chroma[~keep[:: ev._PITCH_STEP]] = 0
    return ev._Features(features.active & keep, features.prominent & keep, features.attacks * keep, chroma)


def _follow(wave: np.ndarray, low: float, high: float, width: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the pitch every 10 ms, the frames where it is clear and the frames that are loud enough to hear."""
    count = len(wave) // ev._HOP
    padded = np.pad(wave, (width // 2, width // 2)).astype(np.float32)
    hertz = librosa.yin(padded, fmin=low, fmax=high, sr=ev._RATE, frame_length=width, hop_length=ev._HOP, center=False)[
        :count
    ]
    lag = np.rint(ev._RATE / hertz).astype(int)[:, None]
    index = np.arange(count)[:, None] * ev._HOP + np.arange(width // 4, 3 * width // 4) - lag // 2
    index = np.clip(index, 0, len(padded) - width)
    a, b = padded[index], padded[index + lag]
    periodic = 2 * np.sum(a * b, axis=1) / (np.sum(a**2 + b**2, axis=1) + 1e-9)
    energy = _power(wave, 3)
    loud = energy > max(1e-10, float(np.percentile(energy, 95)) / 250)
    return ndimage.median_filter(librosa.hz_to_midi(hertz), 5), (periodic > 0.8) & loud, loud


def _power(wave: np.ndarray, frames: int) -> np.ndarray:
    """Return the power every 10 ms, averaged over a number of frames."""
    count = len(wave) // ev._HOP
    power = np.mean(wave[: count * ev._HOP].reshape(-1, ev._HOP) ** 2, axis=1)
    return np.asarray(ndimage.uniform_filter1d(power, frames))


def _follow_deep(wave: np.ndarray, pitch: np.ndarray, clear: np.ndarray, loud: np.ndarray) -> np.ndarray:
    """Add the notes of a very low bass in place, and return the frames where the pitch is now clear.

    Any tone also repeats at twice its period, so a lower floor invites notes an octave too low. Use it
    only if an audible part keeps running into the usual floor, and only where there is sound below it.
    """
    floor = float(librosa.hz_to_midi(_FLOOR)) + 0.5
    below = signal.sosfiltfilt(signal.butter(4, _FLOOR, fs=ev._RATE, output="sos"), wave)
    there = _power(below, 11) > 0.1 * np.maximum(_power(wave, 11), 1e-12)
    stuck = pitch < floor
    if np.count_nonzero(loud & there & stuck) < _CUT_OFF:
        return clear
    deep, sure, _ = _follow(wave, _DEEP, 330, 2048)
    found = sure & there & (stuck | ~clear) & (deep < floor)
    pitch[found] = deep[found]
    return np.asarray(clear | found)


def track_melody(wave: np.ndarray, role: str) -> Tuple[np.ndarray, np.ndarray]:
    """Follow one voice every 10 ms. Return its pitch and the frames where the pitch is clear.

    Octaves that contradict both the melody around them and their own partials are corrected. A bass
    that goes below the usual range is followed there too.
    """
    if role != "bass":
        pitch, clear, _ = _follow(wave, 80, 1100, 1024)
        return settle_octaves(wave, (pitch, clear))
    low = signal.sosfiltfilt(signal.butter(4, 500, fs=ev._RATE, output="sos"), wave)
    pitch, clear, loud = _follow(low, _FLOOR, 330, 2048)
    return settle_octaves(wave, (pitch, _follow_deep(low, pitch, clear, loud)))


def followed(contour: Mapping[str, Any]) -> float:
    """Return the share of the clear recorded melody that plays within 50 cents. Silence is not a match."""
    return round((contour["within_50_cents"] or 0.0) * (contour["clear_pitch_coverage"] or 0.0), 4)


def compare_contours(
    x: Tuple[np.ndarray, np.ndarray], y: Tuple[np.ndarray, np.ndarray], keep: np.ndarray
) -> Dict[str, Any]:
    """Compare sounding pitches with their octave, bends and slides."""
    count = min(len(x[0]), len(y[0]), len(keep))
    sung = x[1][:count] & keep[:count]
    both = sung & y[1][:count]
    result: Dict[str, Any] = {
        "within_50_cents": None,
        "octave_errors": None,
        "slides_within_50_cents": None,
        "clear_pitch_coverage": round(float(np.mean(both[sung])), 4) if sung.any() else None,
        "seconds": round(np.count_nonzero(both) / 100, 2),
    }
    if np.count_nonzero(both) < 20:
        return result
    gap = y[0][:count] - x[0][:count]
    near = np.abs(gap) <= 0.5
    octave = (np.abs(gap) > 6) & (np.abs(gap - 12 * np.rint(gap / 12)) <= 0.5)
    result["within_50_cents"] = round(float(np.mean(near[both])), 4)
    result["octave_errors"] = round(float(np.mean(octave[both])), 4)
    # A slide moves at least half a semitone in 60 ms without jumping to a new register.
    move = np.abs(np.roll(x[0], -3)[:count] - np.roll(x[0], 3)[:count])
    slides = both & (move > 0.5) & (move < 4)
    if np.count_nonzero(slides) >= 20:
        result["slides_within_50_cents"] = round(float(np.mean(near[slides])), 4)
    return result


def _pitch_windows(
    x: Tuple[np.ndarray, np.ndarray], y: Tuple[np.ndarray, np.ndarray], keep: np.ndarray, part: str
) -> List[Dict[str, Any]]:
    """Find passages where a clear melody stays in the wrong octave, or on another note."""
    count = min(len(x[0]), len(y[0]), len(keep))
    both = x[1][:count] & y[1][:count] & keep[:count]
    gap = y[0][:count] - x[0][:count]
    octave = both & (np.abs(gap) > 6) & (np.abs(gap - 12 * np.rint(gap / 12)) <= 0.5)
    other = both & (np.abs(gap) > 0.7) & ~octave
    windows = []
    for start in range(0, max(1, count - ev._WINDOW // 2), ev._WINDOW // 2):
        span = slice(start, start + ev._WINDOW)
        for wrong, kind, text, least in (
            (octave, "octave", "Melody sounds an octave away", 0.6),
            (other, "contour", "Melody follows other pitches", 1.1),
        ):
            seconds = np.count_nonzero(wrong[span]) / 100
            if seconds >= least:
                windows.append(
                    dict(
                        start=start / 100,
                        duration=min(ev._WINDOW, count - start) / 100,
                        part=part,
                        kind=kind,
                        reason=f"{text} for {seconds:.1f} s",
                        priority=round(min(2.0, 0.4 + seconds), 4),
                    )
                )
    return windows


def _follow_leads(tracks: Sequence[pretty_midi.Instrument], samples: np.ndarray, rate: int) -> Dict[str, Any]:
    """Check the bends of single-voice parts split from a stem that also holds other notes."""
    leads = {}
    wave = resample(samples, rate, _LEAD_RATE)
    for track in tracks:
        offsets, sounding = follow_pitch(track, wave)
        if np.count_nonzero(sounding) >= 20:
            leads[track.name] = {
                "within_50_cents": round(float(np.mean(np.abs(offsets[sounding]) <= 0.5)), 4),
                "seconds": round(np.count_nonzero(sounding) / 100, 2),
            }
    return leads


def _tracks(midi: pretty_midi.PrettyMIDI, names: Sequence[str]) -> List[pretty_midi.Instrument]:
    """Find a stem's sounding tracks, its own before any that were split from it."""
    found = [track for track in midi.instruments if track.name in names and track.notes]
    return sorted(found, key=lambda track: names.index(track.name))


def play_stem(
    midi: pretty_midi.PrettyMIDI, tracks: Sequence[pretty_midi.Instrument], frames: int, fonts: Sequence[Path] = ()
) -> np.ndarray:
    """Play a stem's tracks alone at 32 kHz, cut or padded to the recording's length in 10 ms frames."""
    samples = frames * RATE // 100
    wave = play_tracks(midi, tracks, RATE, fonts)[:samples] if tracks else np.zeros(0, dtype=np.float32)
    return np.pad(wave, (0, samples - len(wave)))


def solo_features(midi: pretty_midi.PrettyMIDI, evidence: StemEvidence) -> ev._Features:
    """Measure a new version of a stem's tracks on the same frames as the earlier ones."""
    count = len(evidence.ref.active)
    wave = play_stem(midi, _tracks(midi, evidence.tracks), count)
    features = ev._features(resample(wave, RATE, ev._RATE), count)
    return features if evidence.hidden is None else _hide(features, evidence.hidden)


def encode_audition(wave: np.ndarray, rate: int, level_db: float, output: Path) -> None:
    """Write MP3 at a chosen loudness, so a comparison is not decided by volume. Never raise a peak above 0.98."""
    mono = wave.mean(axis=1) if wave.ndim > 1 else wave
    gain = 1.0
    if np.any(wave):
        gain = min(10 ** ((level_db - loudness(mono, rate)) / 20), 0.98 / float(np.abs(wave).max()))
    channels = str(wave.shape[1] if wave.ndim > 1 else 1)
    layout = ["-f", "f32le", "-ac", channels, "-ar", str(rate), "-i", "pipe:0"]
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-y", *layout, "-codec:a", "libmp3lame", "-q:a", "3", str(output)],
        input=(wave * gain).astype("<f4").tobytes(),
        check=True,
    )


def _shared_level(waves: Sequence[np.ndarray]) -> float:
    """Choose one loudness that every version can reach without clipping."""
    room = [loudness(wave, RATE) - 20 * np.log10(np.max(np.abs(wave)) + 1e-9) - 1.0 for wave in waves if np.any(wave)]
    return float(min([_AUDITION_DB, *room]))


def _compare_stem(
    item: StemReference,
    before: pretty_midi.PrettyMIDI,
    after: pretty_midi.PrettyMIDI,
    leak: np.ndarray,
    relative_db: float,
    clash: bool,
    auditions: Optional[Path],
) -> Tuple[Dict[str, Any], StemEvidence]:
    # Without singing, a vocal stem holds pieces of other instruments, and no single melody.
    role = "backing" if item.sung is False else _ROLES.get(item.stem, "backing")
    label = item.stem.capitalize()
    recorded = resample(item.samples, item.rate, RATE)
    low = resample(item.samples, item.rate, ev._RATE)
    ref = ev._features(low)
    count = len(ref.active)
    hidden = np.pad(leak[:count], (0, max(0, count - len(leak))))
    if role == "drums":
        hidden[:] = False  # Every other stem carries some drums, so a match says little about this one.
    active = max(1, int(np.count_nonzero(ref.active)))
    leaked = int(np.count_nonzero(hidden & ref.active))
    for start, end in item.ignored:
        hidden[max(0, round(start * 100)) : round(end * 100) + 10] = True

    versions = ((before, item.before), (after, item.after))
    solos = [play_stem(midi, _tracks(midi, names), count) for midi, names in versions]
    lows = [resample(wave, RATE, ev._RATE) for wave in solos]
    measured = [_hide(features, hidden) for features in (ref, *(ev._features(wave, count) for wave in lows))]
    if role == "drums":
        for features in measured:
            features.chroma[:] = 0
    compared = ev._compare(measured[0], measured[1], measured[2], label)
    # The fading end of a phrase can seem to move. Attacks need a note that starts there.
    starts = [note.start for midi, names in versions for track in _tracks(midi, names) for note in track.notes]
    windows = [
        w
        for w in compared["issues"]
        if w["kind"] != "timing" or any(w["start"] <= t < w["start"] + w["duration"] for t in starts)
    ]
    keep = ~hidden
    contours = []
    if role in ("melody", "bass"):
        lines = [track_melody(wave, role) for wave in (low, *lows)]
        contours = [compare_contours(lines[0], line, keep) for line in lines[1:]]
        if role == "melody":
            windows = windows + _pitch_windows(lines[0], lines[2], keep, label)
    for key, midi, names, wave, wide in (
        ("before", before, item.before, lows[0], solos[0]),
        ("after", after, item.after, lows[1], solos[1]),
    ):
        tracks = _tracks(midi, names)
        scores = compared[key]
        if not tracks:
            continue
        if role == "drums":
            for drums in [track for track in tracks if track.is_drum][:1]:
                scores["hits"] = {**compare_hits(recorded, wide, drums), **check_hits(recorded, drums)}
            continue
        if contours:
            scores["melody"] = contours[0 if key == "before" else 1]
        scores["sound"] = compare_voice(low, wave)
        if len(tracks) > 1:
            scores["leads"] = _follow_leads(tracks[1:], item.samples, item.rate)
    if role == "drums":
        # A short sample leaves a gap after every hit. Only a missing strike is a mistake.
        windows = [w for w in windows if w["kind"] == "timing"]
        for time in compared["after"].get("hits", {}).get("missing", []):
            reason = "Clear drum attack without a hit"
            start = max(0.0, round(time - 0.8, 2))
            windows.append(dict(start=start, duration=1.6, part=label, kind="hit", reason=reason, priority=0.9))

    notes = []
    if clash:
        notes.append("Another stem has a track with the same name")
    if leaked > 0.5 * active:
        notes.append("Most of this stem copies a louder one")
    if relative_db < _FAINT_DB:
        notes.append(f"This stem is {abs(relative_db):.0f} dB quieter than the loudest one")
    if not ref.active.any():
        notes = ["No sound in this stem"]
    elif not _tracks(after, item.after):
        notes.append("Nothing was transcribed from this stem")
    level = _shared_level([recorded, *solos])
    files = {}
    for version, name, wave in (("before", "before", solos[0]), ("after", "midi", solos[1])):
        if auditions is not None and np.any(wave):
            files[version] = f"{auditions.name}/{item.stem}-{name}.mp3"
            encode_audition(wave, RATE, level, auditions / f"{item.stem}-{name}.mp3")
    report = {
        "role": role,
        "auditions": files,
        "tracks": [t.name for t in _tracks(after, item.after)],
        "before_tracks": [t.name for t in _tracks(before, item.before)],
        "status": "ambiguous" if notes else "compared",
        "notes": notes,
        "level_db": round(relative_db, 1),
        "leakage_seconds": round(leaked / 100, 2),
        "before": compared["before"],
        "after": compared["after"],
        # A gap in an unreliable stem is not evidence about the MIDI.
        "issues": [] if notes else [{**window, "stem": item.stem} for window in ev._select(windows)],
    }
    evidence = StemEvidence(measured[0], measured[1], measured[2], item.after, hidden, bool(notes), level)
    return report, evidence


def compare_stems(
    references: Sequence[StemReference],
    before: pretty_midi.PrettyMIDI,
    after: pretty_midi.PrettyMIDI,
    auditions: Optional[Path] = None,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, StemEvidence]]:
    """Measure both versions of every stem's tracks against the original separation.

    Bends, expression and timing come from rendering the MIDI itself. Auditions, if
    requested, hold only those renders and share the loudness chosen for the stem.
    """
    if not references:
        return {}, {}
    leaks = find_leakage({item.stem: resample(item.samples, item.rate, ev._RATE) for item in references})
    levels = {item.stem: loudness(item.samples, item.rate) for item in references}
    top = max(levels.values())
    owners: Dict[str, List[str]] = {}
    for item in references:
        for name in set(item.after):
            owners.setdefault(name, []).append(item.stem)

    def compare(item: StemReference) -> Tuple[Dict[str, Any], StemEvidence]:
        clash = any(len(owners[name]) > 1 for name in item.after)
        return _compare_stem(item, before, after, leaks[item.stem], levels[item.stem] - top, clash, auditions)

    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(compare, references))
    names = [item.stem for item in references]
    return dict(zip(names, (r for r, _ in results))), dict(zip(names, (e for _, e in results)))


def assign_stems(
    stems: Mapping[str, np.ndarray],
    rate: int,
    before: Mapping[str, pretty_midi.Instrument],
    after: Mapping[str, pretty_midi.Instrument],
    sources: Mapping[str, Tuple[str, ...]],
    routes: Optional[Mapping[str, Mapping[str, Mapping[str, pretty_midi.Instrument]]]] = None,
) -> List[StemReference]:
    """Group tracks by the stem they came from. Keys name results, such as ``lead`` or ``vocals``.

    A sound can spread over two stems. Compare it where it is loudest, and leave its
    notes out of the other stem's comparison.
    """
    home: Dict[str, str] = {}
    for key, options in sources.items():
        part = after.get(key) or before.get(key)
        options = tuple(stem for stem in options if stem in stems)
        if part is None or not options:
            continue
        clips = [slice(round(n.start * rate), round(n.end * rate)) for n in part.notes] if len(options) > 1 else []
        energy = [sum(float(np.sum(stems[stem][clip].astype(float) ** 2)) for clip in clips) for stem in options]
        home[key] = options[int(np.argmax(energy))]
    result = []
    # Saved stems can differ by a few samples, and later steps add them up.
    size = max((len(samples) for samples in stems.values()), default=0)
    for stem, samples in stems.items():
        samples = np.pad(samples, (0, size - len(samples))) if len(samples) < size else samples
        # The stem's own track comes first. The others were split from it.
        keys = sorted((k for k, owner in home.items() if owner == stem), key=lambda k: k != stem)
        shared = [k for k in home if home[k] != stem and stem in sources[k] and k in after]
        result.append(
            StemReference(
                stem,
                samples,
                rate,
                tuple(before[k].name for k in keys if k in before and before[k].notes),
                tuple(after[k].name for k in keys if k in after and after[k].notes),
                tuple((n.start, n.end) for k in shared for n in after[k].notes),
                (routes or {}).get(stem, {}),
            )
        )
    return result


def renamed(item: StemReference, names: Sequence[str]) -> StemReference:
    """Describe the same stem after another route was chosen."""
    return replace(item, after=tuple(names), routes={})
