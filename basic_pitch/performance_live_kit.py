"""Build an optional, stereo MIDI drum part from the recording's separated attacks.

These are one-shot slices, including simultaneous percussion and room tails.
Their note numbers and velocities address the bank. The ordinary General MIDI
score stays separate, so the slices never replace editable kick/snare events.
"""

from __future__ import annotations

import base64
import json
import math
import re
import shutil
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import mido
import numpy as np
from scipy import ndimage, signal

from basic_pitch import soundfont as sf2
from basic_pitch.performance_stems import measure_loudness

# A slice holds its peak level, on/off ticks and the two channels of audio.
_Slice = Tuple[float, int, int, np.ndarray]
_Position = Callable[[int], Tuple[int, int]]

# Seven generators per channel. The SF2 instrument table has 16-bit offsets.
_MAX_HITS = 65535 // 14
_PPQ = 24000
_PROGRAM = 25


def _block(drums: np.ndarray, voice: Optional[np.ndarray], rate: int) -> np.ndarray:
    """One frame of gain per 3 ms, shared between channels."""
    fft = 1024
    hop = fft // 8

    def spectrum(x: np.ndarray) -> np.ndarray:
        return np.asarray(signal.stft(x.T, fs=rate, nperseg=fft, noverlap=fft - hop)[2])

    def power(x: np.ndarray) -> np.ndarray:
        return np.asarray((x.real**2 + x.imag**2).mean(axis=0))

    data = spectrum(drums)
    density = power(data)
    spill = power(spectrum(voice)) if voice is not None else np.zeros_like(density)
    hz = np.fft.rfftfreq(fft, 1 / rate)
    curve = np.zeros_like(density)
    for low, high, tilt, punch, reduction in (
        (0, 120, -0.4, 0.9, 0.0),
        (120, 410, -0.8, 1.8, 1.0),
        (410, 1600, 0.5, 3.4, 6.5),
        (1600, 5500, 1.4, 3.6, 5.0),
        (5500, 24000, 1.7, 2.3, 2.8),
    ):
        region = (hz >= low) & (hz < high)
        energy = density[region].sum(axis=0)
        fast = ndimage.gaussian_filter1d(energy, 1.05)
        # A causal reference keeps a second attack distinct from the previous tail.
        a = np.exp(-hop / (rate * 0.039))
        tail = signal.lfilter([1 - a], [1, -a], energy).astype("f")
        accent = np.clip((fast - tail * 1.15) / (fast + tail + 2e-9) * 1.75, 0, 1)
        attack = ndimage.maximum_filter1d(accent, 5, origin=1)
        voice_power = ndimage.gaussian_filter1d(spill[region].sum(axis=0), 4)
        leakage = voice_power / (3 * ndimage.gaussian_filter1d(energy, 4) + voice_power + 1e-9)
        curve[region] = tilt + attack * punch - reduction * leakage * (1 - 0.7 * attack)
    curve = ndimage.gaussian_filter(curve, (1.1, 1.9))
    data *= 10 ** (curve * 0.05)
    return np.asarray(signal.istft(data, fs=rate, nperseg=fft, noverlap=fft - hop)[1].T[: len(drums)])


def clarify(drums: np.ndarray, voice: Optional[np.ndarray], rate: int) -> np.ndarray:
    """Retain the lows and brighten attacks without boosting steady vocal bleed."""
    # Keep frame origins aligned. Overlap supplies the previous envelope for the
    # causal filter, and the future tail for the centered short-time transform.
    size, overlap = 7 * rate, 128 * 120
    size -= size % 128
    out = np.zeros_like(drums)
    for start in range(0, len(drums), size):
        left = max(start - overlap, 0)
        end = min(start + size, len(drums))
        span = slice(left, end + overlap)
        block = _block(drums[span], None if voice is None else voice[span], rate)
        out[start:end] = block[start - left : end - left]
    return out


def attacks(wave: np.ndarray, rate: int) -> List[Tuple[int, int]]:
    """Detect both quick rolls and isolated bass hits, independently of the beat grid."""
    hop = round(rate * 0.003)
    count = len(wave) // hop
    level = np.max(np.abs(wave)) if count else 0
    if level < 1e-5 or count < 10:
        return []
    slopes = []
    for lo, hi in [(30, 145), (145, 700), (700, 3400), (3400, 15800)]:
        sos = signal.butter(2, (lo, hi), "bandpass", fs=rate, output="sos").astype("f")
        x = signal.sosfilt(sos, wave, axis=0)
        curve = np.sqrt((x[: count * hop].reshape(count, -1) ** 2).mean(axis=-1))
        env = ndimage.gaussian_filter1d(curve, 1)
        norm = np.percentile(env, 98) + 0.005 * level
        slopes.append(np.maximum(0, env - np.pad(env[:-3], (3, 0))) / norm)
    rises = np.stack(slopes)
    flux = 0.68 * rises.max(axis=0) + 0.32 * rises.sum(axis=0)
    threshold = 0.054 + ndimage.uniform_filter1d(flux, 51) * 0.94
    peaks, _ = signal.find_peaks(flux, height=threshold, distance=13, prominence=0.046)
    # Leave room ahead of the attack for the fade. Never move a hit to a beat.
    hits = [(0, 1)]
    for peak in peaks:
        index = int(peak) * hop - round(rate * 0.011)
        if index - hits[-1][0] >= rate * 0.025 and len(wave) - index >= rate * 0.014:
            hits.append((index, int(np.argmax(rises[:, peak]))))
    return hits


def _clock(score: mido.MidiFile, rate: int) -> Tuple[mido.MidiFile, _Position]:
    """Carry the entire tempo map into the drum part, even across tempo changes."""
    song = mido.MidiFile(type=1, ticks_per_beat=_PPQ)
    conductor = song.add_track()
    tick, previous, time, tempo = 0, 0, 0.0, 500000
    seconds, ticks, tempos = [0.0], [0], [tempo]
    for event in mido.merge_tracks(score.tracks):
        tick += event.time
        if event.type not in ("time_signature", "set_tempo"):
            continue
        pos = round(tick * _PPQ / score.ticks_per_beat)
        conductor.append(event.copy(time=pos - previous))
        previous = pos
        if event.type == "set_tempo":
            time += mido.tick2second(pos - ticks[-1], _PPQ, tempo)
            tempo = event.tempo
            seconds.append(time)
            ticks.append(pos)
            tempos.append(tempo)
    frames = np.array(seconds) * rate
    scale = _PPQ * 1e6 / (np.array(tempos) * float(rate))

    def position(frame: int) -> Tuple[int, int]:
        i = np.searchsorted(frames, frame, side="right") - 1
        pos = round(ticks[i] + (frame - frames[i]) * scale[i])
        return pos, round(frames[i] + (pos - ticks[i]) / scale[i])

    return song, position


def _slices(
    wave: np.ndarray, hits: Sequence[Tuple[int, int]], position: _Position, rate: int
) -> Dict[int, List[_Slice]]:
    fade = round(rate * 0.006)
    ramp = (0.5 - 0.5 * np.cos(np.linspace(0, np.pi, fade))).astype("f")[:, None]
    short_ramp = ramp[::6]
    # Trim quiet gaps after the tail, not between attacks in a roll.
    floor = float(np.max(np.abs(wave))) * 0.001
    groups: Dict[int, List[_Slice]] = defaultdict(list)
    previous_end = 0
    for i, (first, family) in enumerate(hits):
        boundary = hits[i + 1][0] if i + 1 < len(hits) else len(wave)
        tick, frame = position(first)
        # The next attack can already be audible during the overlap. It must
        # never count as part of the current hit when looking for a quiet tail.
        active = np.flatnonzero(np.max(np.abs(wave[frame:boundary]), axis=1) > floor)
        if not len(active):
            continue
        last = min(len(wave), boundary + fade, frame + active[-1] + round(0.05 * rate))
        off, end = position(last)
        sample = wave[frame:end].copy()
        if len(sample) < 2 * fade:
            continue
        if previous_end > frame:
            sample[:fade] *= ramp
        elif frame > 0:
            # No preceding sample can supply the first few milliseconds.
            # Use a short de-click so the first attack after a rest stays sharp.
            sample[: len(short_ramp)] *= short_ramp
        sample[-fade:] *= 1 - ramp
        groups[family].append((float(np.max(np.abs(sample))), tick, off, sample))
        previous_end = frame + len(sample)
    return groups


def write_kit(root: Path, audio: np.ndarray, rate: int, score: mido.MidiFile) -> Optional[Dict[str, Any]]:
    """Give every slice a unique key/velocity pair in a local channel 10 bank."""
    hits = attacks(audio, rate)
    if not 3 <= len(hits) <= _MAX_HITS:
        return None
    song, position = _clock(score, rate)
    groups = _slices(audio, hits, position, rate)
    count = sum(map(len, groups.values()))
    if count < 3:
        return None
    track = song.add_track(name="Drums - Live kit")
    for control, value in ((7, 127), (11, 127), (91, 0), (93, 0)):
        track.append(mido.Message("control_change", channel=9, control=control, value=value))
    track.append(mido.Message("program_change", channel=9, program=_PROGRAM))
    # Keep related hits near one another on the piano roll. Rotate keys within
    # each group so adjacent releases can overlap. Assign the loudest sounds
    # the highest velocities to avoid clipping when compensating for velocity.
    address: Dict[int, List[_Slice]] = defaultdict(list)
    first = 24
    for _, group in sorted(groups.items()):
        width = 2 + int(80 * len(group) / count)
        for index, hit in enumerate(group):
            address[first + index % width].append(hit)
        first += width
    gain = min(4.0, 0.86 / float(np.max(np.abs(audio))))
    zones: List[sf2.Zone] = []
    scheduled: List[Tuple[int, int, int]] = []
    for key, sounds in sorted(address.items()):
        for index, (peak, start, end, sample) in enumerate(sorted(sounds, key=lambda hit: hit[:3], reverse=True)):
            vel = 127 - index
            gain = min(gain, 0.98 * (vel / 127) ** 2 / max(peak, 1e-8))
            scheduled.extend([(start, key, vel), (end, key, 0)])
    for key, sounds in sorted(address.items()):
        for index, (_, _, _, sample) in enumerate(sorted(sounds, key=lambda hit: hit[:3], reverse=True)):
            vel = 127 - index
            sample *= gain * (127 / vel) ** 2
            for channel, samples in enumerate(sample.T):
                options = {
                    sf2.PAN: -500 if channel == 0 else 500,
                    sf2.ATTACK: -32768,
                    sf2.RELEASE: sf2.timecents(0.008),
                }
                zones.append(sf2.Zone(samples, rate, key, (key, key), (vel, vel), generators=options))
    previous = 0
    for time, key, vel in sorted(scheduled):
        track.append(
            mido.Message("note_on" if vel else "note_off", note=key, velocity=vel, channel=9, time=time - previous)
        )
        previous = time
    song.save(root / "Drums.mid")
    sf2.write_soundfont(root / "Drums.sf2", "Live kit", [sf2.Preset("Live kit", 128, _PROGRAM, zones)])
    return {"events": count, "bankGain": gain}


def _width(y: np.ndarray) -> float:
    side = np.mean((y[:, 0] - y[:, 1]) ** 2, dtype=np.float64)
    return float(10 * np.log10(max(1e-12, side / max(1e-12, 4 * np.mean(y**2)))))


def check_live_kit(folder: Path, mixer: Mapping[str, Any]) -> None:
    """Check the local kit independently of the encoded drum preview."""
    root = folder / "Live kit"
    info = json.loads((root / "kit.json").read_text(encoding="utf-8"))
    count = mixer["liveKit"]
    sources = {row["key"]: row["sources"] for row in mixer["rows"]}
    if not (
        isinstance(info, dict)
        and info.get("version") == 1
        and type(count) is int
        and 3 <= count <= _MAX_HITS
        and info.get("events") == count
        and info.get("frames") == mixer["frames"]
        and info.get("rate") == mixer["rate"]
        and info.get("source") == sources.get("drums", {}).get("original", {}).get("id")
        and info.get("source")
    ):
        raise ValueError("kit.json does not match the mixer")
    bank = root / "Drums.sf2"
    with bank.open("rb") as stream:
        header = stream.read(12)
    size = int.from_bytes(header[4:8], "little")
    if header[:4] != b"RIFF" or header[8:] != b"sfbk" or size + 8 != bank.stat().st_size or size <= 4:
        raise ValueError("Drums.sf2 is invalid or cut short")
    midi = mido.MidiFile(str(root / "Drums.mid"))
    notes = [m for t in midi.tracks for m in t if m.type == "note_on" and m.velocity]
    keys = {(m.note, m.velocity) for m in notes if m.channel == 9}
    if len(notes) != count or len(keys) != count:
        raise ValueError("Drums.mid does not trigger each slice once on channel 10")


def _unpack(folder: Path, cfg: Mapping[str, Any], source: Mapping[str, Any]) -> np.ndarray:
    """Decode a mixer stem and remove encoder delay using the mixer's alignment marker.

    CLI packages use base64 wrappers. Native workshops store the same MP3 bytes on disk.
    Neither path evaluates script text.
    """
    key = source["id"]
    if not re.fullmatch(r"[a-z0-9_]+-[a-z]+", key):
        raise ValueError("Bad mixer track identifier")
    path = folder / "tracks" / (key + ".js")
    if path.exists():
        data = path.read_bytes().strip()
        prefix = f'window.receiveStem("{key}","'.encode("ascii")
        if not data.startswith(prefix) or not data.endswith(b'");'):
            raise ValueError(f"Bad audio wrapper for {key}")
        raw = base64.b64decode(data[len(prefix) : -3], validate=True)
    else:
        raw = path.with_suffix(".mp3").read_bytes()
    if not raw or len(raw) != source["bytes"]:
        raise ValueError(f"Truncated mixer track {key}")
    args = ["ffmpeg", "-nostdin", "-v", "error", "-f", "mp3", "-i", "-", "-ac", "2"]
    pcm = subprocess.check_output([*args, "-ar", str(cfg["rate"]), "-f", "f32le", "-"], input=raw)
    wave = np.frombuffer(pcm, dtype="<f4").reshape(-1, 2)
    marker = int(np.argmax(np.abs(wave[: cfg["lead"], 0])))
    first = marker + cfg["lead"] - cfg["marker"]
    audio = wave[first : first + cfg["frames"]] * source["gain"]
    if abs(wave[marker, 0]) < 0.25 or len(audio) != cfg["frames"] or not np.isfinite(audio).all():
        raise ValueError(f"Cannot align {key}")
    return np.asarray(audio)


def build_live_kit(
    folder: Path,
    score: Path,
    mixer: Optional[Mapping[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Write a complete stereo kit beside a mixer, or leave it untouched.

    Use the exact stems, level and alignment the listener hears. The conductor
    comes from the exported performance MIDI, even when its drum track is sparse.
    """
    target = folder / "Live kit"
    if target.exists() or target.is_symlink():
        return None
    cfg = mixer if mixer is not None else json.loads((folder / "mixer.json").read_text(encoding="utf-8"))
    rows = {row["key"]: row["sources"] for row in cfg["rows"]}
    sources = rows.get("drums", {})
    rate, frames = cfg["rate"], cfg["frames"]
    if "original" not in sources or rate not in (44100, 48000) or not rate <= frames <= rate * 600:
        return None
    # Leave room for the stereo bank, its floating point preview and the encoded mixer track.
    if shutil.disk_usage(folder).free < frames * 16 + (256 << 20):
        return None
    drums = _unpack(folder, cfg, sources["original"])
    if np.max(np.abs(drums)) < 1e-4:
        return None
    source = rows.get("vocals", {}).get("original")
    voice = _unpack(folder, cfg, source) if source else None
    result = clarify(drums, voice, rate)
    del voice
    before, after = measure_loudness(drums, rate), measure_loudness(result, rate)
    if min(before, after) <= -69 or not np.isfinite(result).all():
        return None
    # Stereo side energy relative to total power identifies mono replacement hits.
    stats = {"originalSideDB": _width(drums), "kitSideDB": _width(result)}
    if "sampled" in sources:
        stats["sampledSideDB"] = _width(_unpack(folder, cfg, sources["sampled"]))
    with tempfile.TemporaryDirectory(dir=folder) as scratch:
        root = Path(scratch) / "Live kit"
        root.mkdir()
        kit = write_kit(root, result, rate, mido.MidiFile(str(score)))
        if not kit:
            return None
        # SamplePlayback trims its sampler bus to 0.65 and uses full CC7 and CC11.
        gain = 10 ** (np.clip(before - after, -4, 4) / 20) / (kit["bankGain"] * 0.65)
        if not math.isfinite(gain) or not 0 < gain <= 8:
            return None
        metadata = dict(
            version=1,
            frames=frames,
            rate=rate,
            gain=float(gain),
            source=sources["original"]["id"],
            originalLUFS=before,
            kitLUFS=after,
            **kit,
            **stats,
        )
        (root / "kit.json").write_text(json.dumps(metadata, allow_nan=False, indent=2) + "\n", encoding="utf-8")
        root.rename(target)
    return metadata
