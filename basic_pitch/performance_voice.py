"""Play a sung line as connected phrases whose level and tone follow the recorded voice.

Most General MIDI voices start each note with a short peak that falls away within
about 150 ms. Played on every fragment of a melody, that peak sounds like a struck
bell. MIDI legato (CC68) moves a sounding voice to the next pitch without a new
attack, so it is used wherever the recorded voice carries on. Each consonant,
breath and rest in the recording keeps a fresh attack.

A sampled voice also fades at its own rate. Rendering the part once and comparing
it with the recording shows how much expression (CC11) each moment needs.
"""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np
import pretty_midi
from scipy import ndimage, signal

from basic_pitch.performance_pitch import _LEAD_RATE, _mono

# Play one part from time zero and return mono audio at RATE.
Play = Callable[[pretty_midi.Instrument], np.ndarray]

RATE = 16000
_HOP = 110
_STEP = _HOP / _LEAD_RATE
_LEGATO = 68
_EXPRESSION = 11
# A legato pair needs both notes held for an instant. A synth that ignores CC68
# then blends them for 12 ms instead of leaving a gap.
_OVERLAP = 0.012
_WHEEL = 2.0  # The General MIDI default, so no setup message is needed.
_FLOOR_DB = -32.0

# Sustained General MIDI voices, then a lead with a voice's tone. A choir's slow
# swell or a wind instrument's attack can still suit a particular singer better.
VOICES = (53, 52, 54, 85)


def _offsets(wave: np.ndarray, guide: np.ndarray) -> np.ndarray:
    """Measure each guided frame's distance from its note in semitones, using six harmonics together."""
    width, fft = 768, 4096
    padded = np.pad(wave, (width // 2, width // 2 - 1))
    frames = np.lib.stride_tricks.sliding_window_view(padded, width)[::_HOP][: len(guide)]
    window = np.hanning(width).astype(np.float32)
    detune = np.linspace(-1.5, 1.5, 31)
    harmonics = np.arange(1, 7)
    offsets = np.zeros(len(guide))
    rows = np.flatnonzero(guide)
    for first in range(0, len(rows), 1024):
        block = rows[first : first + 1024]
        spectrum = np.abs(np.fft.rfft(frames[block] * window, n=fft))
        hertz = 440 * 2 ** ((guide[block][:, None] + detune - 69) / 12)
        position = np.minimum(hertz[:, :, None] * harmonics * fft / _LEAD_RATE, spectrum.shape[1] - 2)
        left = position.astype(int)
        part = position - left
        index = np.arange(len(block))[:, None, None]
        partials = spectrum[index, left] * (1 - part) + spectrum[index, left + 1] * part
        # Compress each partial, so one resonance cannot decide the pitch alone.
        # Stay close to the decoded note unless the harmonics clearly moved away.
        score = (np.sqrt(partials) * 0.86**harmonics).sum(axis=2) * (1 - 0.03 * np.abs(detune))
        best = score.argmax(axis=1).clip(1, len(detune) - 2)
        here = np.arange(len(block))
        a, b, c = score[here, best - 1], score[here, best], score[here, best + 1]
        bend = np.clip(0.5 * (a - c) / np.minimum(a - 2 * b + c, -1e-9), -0.5, 0.5)
        offsets[block] = detune[best] + (detune[1] - detune[0]) * bend
    return offsets


def played_pitch(part: pretty_midi.Instrument, frames: int, step: float = 0.01) -> np.ndarray:
    """Return the sounding pitch of a single line in each frame, with its bends, or zero in a rest."""
    times = np.arange(frames) * step
    keys = np.zeros(frames)
    for note in part.notes:
        keys[int(np.ceil(note.start / step)) : int(np.ceil(note.end / step))] = note.pitch
    bends = sorted(part.pitch_bends, key=lambda b: b.time)
    if bends:
        span = next((c.value for c in part.control_changes if c.number == 6), _WHEEL)
        index = np.searchsorted([b.time for b in bends], times, side="right") - 1
        wheel = np.array([b.pitch for b in bends])[np.maximum(index, 0)] * span / 8192
        keys = np.where((keys > 0) & (index >= 0), keys + wheel, keys)
    return keys


def follow_pitch(part: pretty_midi.Instrument, wave: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Measure how far played pitches are from the nearest harmonic series in the recording.

    The audio is mono at 11.025 kHz. Return semitones and the frames that hold a note.
    """
    frames = (len(wave) + _HOP - 1) // _HOP
    pitch = played_pitch(part, frames, _STEP)
    guide = np.where((pitch > 28) & (pitch < 100), np.rint(pitch), 0).astype(int)
    if part.is_drum or not guide.any():
        return np.zeros(frames), np.zeros(frames, dtype=bool)
    return _offsets(wave, guide) + guide - pitch, guide > 0


def _levels(audio: np.ndarray, sample_rate: int, wave: np.ndarray, frames: int) -> Tuple[np.ndarray, np.ndarray]:
    """Follow the vowel's level, and separately the bright noise of consonants."""
    body = signal.sosfilt(signal.butter(3, (110, 2600), btype="bandpass", fs=_LEAD_RATE, output="sos"), wave)
    power = ndimage.uniform_filter1d(body.astype(float) ** 2, 220)[::_HOP][:frames]
    vowel = 10 * np.log10(np.maximum(power, 1e-12))
    if sample_rate < 16000:
        return vowel, np.full(frames, -120.0)
    hiss = signal.sosfilt(signal.butter(4, 4200, btype="highpass", fs=sample_rate, output="sos"), audio)
    energy = np.r_[0.0, np.cumsum(hiss.astype(float) ** 2)]
    edges = np.rint((np.arange(frames)[:, None] + [-0.8, 0.8]) * _STEP * sample_rate).astype(int).clip(0, len(hiss))
    noise = (energy[edges[:, 1]] - energy[edges[:, 0]]) / np.maximum(1, edges[:, 1] - edges[:, 0])
    return vowel, 10 * np.log10(np.maximum(noise, 1e-12))


def _connected(vowel: np.ndarray, noise: np.ndarray, left: float, right: float) -> bool:
    """Tell a pitch change inside one vowel from a consonant or a breath."""
    a, b = round(left / _STEP), round(right / _STEP)
    before, after = vowel[max(0, a - 9) : max(1, a - 1)], vowel[b + 2 : b + 10]
    if not before.size or not after.size:
        return False
    quieter = min(before.max(), after.max())
    if vowel[max(0, a - 3) : b + 5].min() < quieter - 5:
        return False
    # An unvoiced consonant can fill the gap in level with its own noise.
    hiss = noise[max(0, a - 4) : b + 5].max()
    around = np.r_[noise[max(0, a - 14) : max(1, a - 6)], noise[b + 7 : b + 15]]
    return not (around.size and hiss > np.median(around) + 9 and hiss > quieter - 16)


def _edges(phrases: List[List[pretty_midi.Note]], vowel: np.ndarray, noise: np.ndarray) -> None:
    """Start with the vowel, not after it, and hold the last vowel until it fades."""
    for i, phrase in enumerate(phrases):
        first, last = phrase[0], phrase[-1]
        previous = phrases[i - 1][-1].end if i else 0.0
        a = round(first.start / _STEP)
        peak = vowel[a : a + 18].max(initial=-120.0)
        k = a
        # Walk back through a rising vowel. Stop at a breath, a dip or a burst of noise.
        while k > max(0, a - 8) and vowel[k - 1] > peak - 9 and noise[k - 1] < vowel[k - 1] - 3:
            k -= 1
        first.start = min(first.start, max(previous + 0.015, k * _STEP - 0.01, 0.0))
        following = phrases[i + 1][0].start if i + 1 < len(phrases) else len(vowel) * _STEP
        b = round(last.end / _STEP)
        peak = vowel[max(0, b - 15) : b].max(initial=-120.0)
        k = b
        while k < min(len(vowel), b + 14) and vowel[k] > peak - 12:
            k += 1
        last.end = max(last.end, min(k * _STEP, following - 0.02))


def connect_voice(
    instrument: pretty_midi.Instrument, audio: np.ndarray, sample_rate: int, tune_strength: float = 0.45
) -> pretty_midi.Instrument:
    """Join the syllables that the recorded voice joins. Keep every note, pitch and real attack.

    Return the original instrument for another sound, or if the notes overlap.
    """
    notes = sorted(instrument.notes, key=lambda n: n.start)
    if instrument.program != 53 or len(notes) < 2 or any(c.number != _EXPRESSION for c in instrument.control_changes):
        return instrument
    wave = _mono(instrument, audio, sample_rate, _LEAD_RATE)
    if wave is None:
        return instrument
    frames = (len(wave) + _HOP - 1) // _HOP
    if notes[-1].start >= (frames - 2) * _STEP:
        return instrument
    vowel, noise = _levels(audio, sample_rate, wave, frames)
    phrases: List[List[pretty_midi.Note]] = []
    for note in map(deepcopy, notes):
        last = phrases[-1][-1] if phrases else None
        if last and note.start - last.end <= 0.055 and _connected(vowel, noise, last.end, note.start):
            phrases[-1].append(note)
        else:
            phrases.append([note])
    _edges(phrases, vowel, noise)
    guide = np.zeros(frames, dtype=int)
    for phrase in phrases:
        for i, note in enumerate(phrase):
            end = phrase[i + 1].start if i + 1 < len(phrase) else note.end
            guide[round(note.start / _STEP) : max(round(note.start / _STEP) + 1, round(end / _STEP))] = note.pitch
    offsets = _offsets(wave, guide)

    result = pretty_midi.Instrument(program=instrument.program, name=instrument.name)
    top = max(float(np.percentile(vowel[guide > 0], 97)), float(vowel.max()) - 9)
    for phrase in phrases:
        start, stop = phrase[0].start, phrase[-1].end
        first = round(start / _STEP)
        span = slice(first, max(first + 2, round(stop / _STEP)))
        peak = float(np.percentile(vowel[span], 90))
        # One struck velocity per phrase. The level inside it belongs to expression.
        velocity = int(np.clip(118 + 1.8 * (peak - top), 58, 118))
        if len(phrase) > 1:
            result.control_changes.append(pretty_midi.ControlChange(_LEGATO, 127, start))
            result.control_changes.append(pretty_midi.ControlChange(_LEGATO, 0, stop))
        for i, note in enumerate(phrase):
            note.velocity = velocity
            end = phrase[i + 1].start if i + 1 < len(phrase) else note.end
            a = round(note.start / _STEP)
            curve = offsets[a : max(a + 1, round(end / _STEP))]
            curve = ndimage.gaussian_filter1d(ndimage.median_filter(curve, 5, mode="nearest"), 1.6)
            # Correct the resting pitch, and keep most of the slides and vibrato around it.
            curve = (1.0 - tune_strength) * curve + tune_strength * 0.45 * (curve - np.median(curve))
            if i + 1 < len(phrase):
                # One key cannot sound twice. The first release would stop the second note.
                note.end = end + (_OVERLAP if phrase[i + 1].pitch != note.pitch else 0.0)
            for k in range(0, len(curve), 2):
                value = int(np.clip(round(curve[k] * 8192 / _WHEEL), -8192, 8191))
                result.pitch_bends.append(pretty_midi.PitchBend(value, min(note.start + k * _STEP, end)))
            result.notes.append(note)
        result.pitch_bends.append(pretty_midi.PitchBend(0, stop))
        level = ndimage.gaussian_filter1d(vowel[span], 1.0)
        for k in range(0, len(level), 2):
            time = max(start, min(stop, (first + k) * _STEP))
            result.control_changes.append(pretty_midi.ControlChange(_EXPRESSION, _expression(level[k] - peak), time))
    result.control_changes.sort(key=lambda c: c.time)
    return result


def _expression(decibels: float) -> int:
    """Channel expression follows 40 log10(value / 127)."""
    return int(np.clip(round(127 * 10 ** (min(0.0, decibels) / 40)), round(127 * 10 ** (_FLOOR_DB / 40)), 127))


def _track(wave: np.ndarray, frames: int) -> np.ndarray:
    """Measure the level of a voice's body every 10 ms in dB."""
    body = signal.sosfilt(signal.butter(3, (110, 3200), btype="bandpass", fs=RATE, output="sos"), wave)
    size = frames * RATE // 100
    body = np.pad(body[:size], (0, max(0, size - len(body)))).astype(float)
    power = ndimage.uniform_filter1d(body**2, round(0.016 * RATE))[:: RATE // 100]
    return np.asarray(10 * np.log10(np.maximum(power, 1e-9)))


def match_expression(
    part: pretty_midi.Instrument, reference: np.ndarray, play: Play, rounds: int = 2
) -> pretty_midi.Instrument:
    """Render the part and adjust expression until its level moves with the recorded voice.

    Only CC11 changes. The reference is mono audio at RATE, on the same clock as the part.
    """
    frames = (len(reference) + RATE // 100 - 1) // (RATE // 100)
    held = np.zeros(frames, dtype=bool)
    for note in part.notes:
        held[int(note.start * 100) : int(note.end * 100) + 1] = True
    if not held.any():
        return part
    target = _track(reference, frames)
    target = np.maximum(target, np.percentile(target[held], 97) + _FLOOR_DB - 2)
    # Shape the release too, but leave long rests free of controllers.
    near = np.flatnonzero(ndimage.binary_dilation(held, iterations=12))
    result = deepcopy(part)
    controls = [c for c in result.control_changes if c.number != _EXPRESSION]

    def shaped(gain: np.ndarray) -> np.ndarray:
        """Write the curve, and return the gain that the rounded and thinned events play."""
        values = [_expression(value) for value in gain]
        played = np.zeros(frames)
        events = []
        last = 0
        for i in near:
            if abs(values[i] - last) >= max(2, 0.03 * last):
                last = values[i]
                events.append(pretty_midi.ControlChange(_EXPRESSION, last, i / 100))
            played[i] = 40 * np.log10(last / 127)
        result.control_changes = sorted(controls + events, key=lambda c: c.time)
        return played

    played = shaped(np.zeros(frames))
    for _ in range(rounds):
        gain = ndimage.gaussian_filter1d(target - _track(play(result), frames) + played, 0.8)
        # Leave headroom for the loudest moments, and let a few very short peaks clip.
        gain -= np.percentile(gain[held], 92)
        played = shaped(np.clip(gain, _FLOOR_DB, 0))
    return result


def voice_spectra(wave: np.ndarray, frames: int) -> np.ndarray:
    """Measure 26 mel-spaced bands from 100 Hz to 7 kHz every 10 ms, in dB."""
    hop, width = RATE // 100, 1024
    size = frames * hop
    wave = np.pad(wave[:size], (0, max(0, size - len(wave))))
    padded = np.pad(wave, (width // 2, width // 2 - 1))
    views = np.lib.stride_tricks.sliding_window_view(padded, width)[::hop]
    mel = np.linspace(2595 * np.log10(1 + 100 / 700), 2595 * np.log10(1 + 7000 / 700), 28)
    centres = 700 * (10 ** (mel / 2595) - 1)
    freqs = np.fft.rfftfreq(width, 1 / RATE)
    bank = np.stack([np.interp(freqs, centres[i : i + 3], [0.0, 1.0, 0.0]) for i in range(26)], axis=1)
    window = np.hanning(width).astype(np.float32)
    result = np.empty((frames, 26))
    for first in range(0, frames, 2048):
        block = slice(first, first + 2048)
        result[block] = np.abs(np.fft.rfft(views[block] * window)) ** 2 @ bank
    result = ndimage.uniform_filter1d(result, 5, axis=0)
    return np.asarray(10 * np.log10(np.maximum(result, 1e-9)))


def compare_voice(reference: np.ndarray, played: np.ndarray) -> Dict[str, float]:
    """Compare two solo voices by level, attack shape and tone. Ignore overall gain.

    ``level_db`` is the spread of the difference in level. ``shape_db`` measures only
    its fast part, which includes struck attacks. ``tone_db`` compares the spectrum
    with the level removed. ``presence_db`` is the balance of 1.3-4.2 kHz against the
    body of the voice relative to the recording. A dull sound has a negative value.
    """
    frames = (len(reference) + RATE // 100 - 1) // (RATE // 100)
    x, y = _track(reference, frames), _track(played, frames)
    sounding = (x > np.percentile(x, 95) - 24) & (y > np.percentile(y, 95) - 30)
    if min(x.max(), y.max()) < -80 or np.count_nonzero(sounding) < 20:
        return {}
    ours, theirs = voice_spectra(played, frames), voice_spectra(reference, frames)
    difference = (y - x)[sounding]
    fast = (y - ndimage.uniform_filter1d(y, 25)) - (x - ndimage.uniform_filter1d(x, 25))
    tones = []
    presence = []
    for bands in (ours, theirs):
        bands = np.maximum(bands, bands.max(axis=1, keepdims=True) - 45)[sounding]
        tones.append(bands - bands.mean(axis=1, keepdims=True))
        presence.append(float(np.median(bands[:, 13:21].max(axis=1) - bands[:, 2:12].max(axis=1))))
    return {
        "level_db": round(float(np.std(difference)), 2),
        "shape_db": round(float(np.std(fast[sounding])), 2),
        "tone_db": round(float(np.sqrt(np.mean((tones[0] - tones[1]) ** 2, axis=1)).mean()), 2),
        "presence_db": round(presence[0] - presence[1], 2),
        "level_match": round(float(np.corrcoef(x[sounding], y[sounding])[0, 1]), 4),
    }


def voice_distance(scores: Dict[str, float]) -> float:
    """Weigh the timbre a listener notices first against how closely the level moves."""
    return scores["tone_db"] + scores["shape_db"] + 0.5 * scores["level_db"] + 0.25 * abs(scores["presence_db"])


def audition_voices(
    part: pretty_midi.Instrument, reference: np.ndarray, play: Play, programs: Sequence[int] = VOICES
) -> List[Tuple[Dict[str, Any], pretty_midi.Instrument]]:
    """Play the line with several General MIDI voices. Return them with the closest to the singer first.

    The first program is the default, so another must be clearly closer to come before it.
    """

    def audition(program: int) -> Tuple[Dict[str, float], pretty_midi.Instrument]:
        candidate = deepcopy(part)
        candidate.program = program
        candidate = match_expression(candidate, reference, play)
        return compare_voice(reference, play(candidate)), candidate

    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(audition, programs))
    options = []
    for i, (program, (scores, candidate)) in enumerate(zip(programs, results)):
        if scores:
            trial = {"program": program, "sound": pretty_midi.program_to_instrument_name(program), **scores}
            options.append((voice_distance(scores) + (0.3 if i else 0.0), i, trial, candidate))
    return [(trial, candidate) for _, _, trial, candidate in sorted(options, key=lambda option: option[:2])]
