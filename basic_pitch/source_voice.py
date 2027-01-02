"""Build an optional synthetic voice whose vowels follow the recorded singer.

The instrument holds a few steady vowels made from harmonic oscillators, and two
bands of filtered noise for breath and consonants. It contains no recorded audio.
Notes set the pitch, and controllers fade between the sounds. The notes can be moved
or rewritten, and the same vowels follow them.
"""

from copy import deepcopy
from typing import List, Tuple

import numpy as np
import pretty_midi
from scipy import ndimage, signal

from basic_pitch import soundfont as sf2
from basic_pitch.performance_voice import _LEGATO, _OVERLAP, played_pitch

_RATE = 24000
_HOP = _RATE // 100
_WIDTH, _FFT = 960, 4096
_VOWEL_CONTROLS = (16, 17, 18, 19, 20)
_NOISE_CONTROLS = (80, 81)
_NOISE_BANDS = ((1700, 4300), (4300, 10800))
_GRID = np.geomspace(90, 10500, 56)
_TOP = 10500.0


def _phrased(part: pretty_midi.Instrument, end: float) -> pretty_midi.Instrument:
    """Hold each note through the consonant that follows. The faders then shape both."""
    result = pretty_midi.Instrument(program=part.program, name=part.name)
    notes = sorted((deepcopy(n) for n in part.notes), key=lambda n: n.start)
    resets = []
    for i, note in enumerate(notes):
        previous = notes[i - 1].end if i else -1.0
        if note.start - previous > 0.02:
            note.start = max(0.0, previous + 0.02, note.start - 0.3)
        following = notes[i + 1].start if i + 1 < len(notes) else end
        joined = i + 1 < len(notes) and following - note.end < 1.0
        note.end = following + _OVERLAP if joined else min(note.end + 0.4, max(note.end, following - 0.33))
        note.velocity = 127
        if not joined:
            resets.append(note.end)
    result.notes = notes
    result.pitch_bends = [b for b in part.pitch_bends if b.pitch or any(n.start <= b.time < n.end for n in notes)]
    result.pitch_bends += [pretty_midi.PitchBend(0, time) for time in resets]
    result.pitch_bends.sort(key=lambda b: b.time)
    first = notes[0].start
    result.control_changes = [pretty_midi.ControlChange(_LEGATO, 127, max(0.0, first - 0.005))]
    return result


def _analyse(wave: np.ndarray, pitch: np.ndarray, sung: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Measure each frame's vowel as a smooth spectrum, and the noise beside its harmonics.

    Outside the sung notes, keep only unpitched sound. A pitch there would be an invented note.
    """
    # Judge periodicity from the first few harmonics. Breath can hide it higher up.
    low = signal.sosfiltfilt(signal.butter(3, 1800, fs=_RATE, output="sos"), wave)
    margin = (_WIDTH // 2, _WIDTH // 2 - 1 + _HOP)
    views, smooth = (np.lib.stride_tricks.sliding_window_view(np.pad(y, margin), _WIDTH)[::_HOP] for y in (wave, low))
    window = np.hanning(_WIDTH).astype(np.float32)
    body = signal.sosfiltfilt(signal.butter(2, 100, btype="highpass", fs=_RATE, output="sos"), wave)
    loudness = np.sqrt(ndimage.gaussian_filter1d(body**2, 0.005 * _RATE)[::_HOP])
    envelopes = np.zeros((len(pitch), len(_GRID)))
    noise = np.zeros((len(pitch), len(_NOISE_BANDS)))
    norm = 2 / window.sum()
    # Convert the power between harmonics to the variance of noise that fills a whole band.
    density = 2 / (_RATE * np.sum(window**2))
    for i in np.flatnonzero(pitch):
        spectrum = np.abs(np.fft.rfft(views[i] * window, n=_FFT))
        root = 440 * 2 ** ((pitch[i] - 69) / 12)
        # Follow the recorded pitch even where the played note stays steady.
        shifts = 2 ** (np.linspace(-0.8, 0.8, 17) / 12)
        near = np.rint(root * shifts[:, None] * np.arange(1, 7) * _FFT / _RATE).astype(int)
        # The highest harmonics of a very high note lie above the spectrum.
        root *= shifts[np.sqrt(spectrum[np.minimum(near, len(spectrum) - 1)]).sum(axis=1).argmax()]
        lag = int(round(_RATE / root))
        a, b = smooth[i][: _WIDTH - lag], smooth[i][lag:]
        periodic = 2 * np.dot(a, b) / (np.dot(a, a) + np.dot(b, b) + 1e-12)
        voiced = float(np.clip((periodic - 0.3) / 0.35, 0, 1))
        harmonics = root * np.arange(1, int(_TOP / root) + 1)
        radius = np.linspace(-0.2, 0.2, 7) * root
        peaks = spectrum[np.rint((harmonics[:, None] + radius) * _FFT / _RATE).astype(int)].max(axis=1)
        # Halfway between two harmonics, a steady vowel leaves only its breath.
        gaps = spectrum[np.rint((harmonics + 0.5 * root) * _FFT / _RATE).astype(int)] ** 2
        floor = ndimage.uniform_filter1d(gaps, 5)
        tones = np.sqrt(np.maximum(0, peaks**2 - 2 * floor)) * norm
        envelopes[i] = voiced * np.exp(np.interp(_GRID, harmonics, np.log(tones + 1e-7)))
        for k, (lo, hi) in enumerate(_NOISE_BANDS):
            inside = (harmonics >= lo) & (harmonics < hi)
            # A moving pitch smears into the gaps, so trust them less beside a clear vowel.
            noise[i, k] = (1 - 0.6 * voiced) * np.sqrt(np.mean(gaps[inside]) * density * (hi - lo))
        # The long window blurs attacks and loses power in fast slides. Restore the level of a short one.
        power = voiced**2 * np.sum(tones**2) / 2 + np.sum(noise[i] ** 2)
        gain = np.clip(loudness[i] / np.sqrt(power + 1e-12), 0.1, 2.5)
        envelopes[i] *= gain if sung[i] else 0.0
        noise[i] *= gain if sung[i] else gain * (1 - voiced)
    return envelopes, noise


def _vowels(envelopes: np.ndarray, count: int) -> Tuple[np.ndarray, np.ndarray]:
    """Factor the spectra into a few vowels and their changing levels. Both stay nonnegative."""
    level = np.linalg.norm(envelopes, axis=1)
    used = level > 0.03 * max(1e-9, float(np.percentile(level[level > 0], 95)))
    # Weight high frequencies up, since a vowel's identity lies above its loudest partials.
    tilt = (_GRID / 300) ** 0.6
    shapes = envelopes[used] * tilt / level[used, None]
    # Start from distinct spectra, for a repeatable result without random numbers.
    chosen = [int(np.argmax(shapes @ shapes.mean(axis=0) / np.linalg.norm(shapes, axis=1)))]
    unit = shapes / np.linalg.norm(shapes, axis=1, keepdims=True)
    while len(chosen) < count:
        similarity = (unit @ unit[chosen].T).max(axis=1)
        chosen.append(int(np.argsort(similarity)[len(similarity) // 50]))
    basis = shapes[chosen] + 1e-6
    weights = np.full((len(shapes), count), 1.0 / count)
    for _ in range(150):
        weights *= (shapes @ basis.T) / (weights @ basis @ basis.T + 1e-9)
        basis *= (weights.T @ shapes) / (weights.T @ weights @ basis + 1e-9)
    result = np.zeros((len(envelopes), count))
    result[used] = weights * level[used, None]
    return basis / tilt, result


def _tone(shape: np.ndarray, key: int) -> Tuple[np.ndarray, Tuple[int, int], int]:
    """Make a seamless loop of the vowel at one pitch. Every vowel shares the same phases, so they blend."""
    hertz = 440 * 2 ** ((key - 69) / 12)
    periods = np.arange(12, 60)
    lengths = periods * _RATE / hertz
    best = int(np.argmin(np.abs(lengths - np.rint(lengths)) / lengths))
    cycles, length = int(periods[best]), int(round(lengths[best]))
    root = cycles * _RATE / length
    harmonics = np.arange(1, int(_TOP * 0.95 / root) + 1)
    levels = np.exp(np.interp(harmonics * root, _GRID, np.log(shape + 1e-9)))
    phase = 1.75 * harmonics + 1.03 * harmonics * np.log(harmonics + 1)
    time = np.arange(length + 32) - 16
    wave = np.zeros(len(time))
    for harmonic, amount, start in zip(harmonics, levels, phase):
        wave += amount * np.sin(2 * np.pi * cycles * harmonic * time / length + start)
    return wave, (16, 16 + length), length


def build_voice(
    part: pretty_midi.Instrument, audio: np.ndarray, sample_rate: int, program: int
) -> Tuple[pretty_midi.Instrument, sf2.Preset]:
    """Return the line with its vowel controls, and the synthetic instrument that plays them.

    Start from a part already connected by connect_voice. Its pitches are kept.
    """
    common = np.gcd(sample_rate, _RATE)
    wave = signal.resample_poly(audio, _RATE // common, sample_rate // common).astype(np.float32)
    frames = (len(wave) + _HOP - 1) // _HOP
    voice = _phrased(part, len(audio) / sample_rate)
    pitch = played_pitch(voice, frames)
    if np.count_nonzero(pitch) < 100 or not np.any(wave):
        raise ValueError("Too little singing to shape a voice")
    sung = ndimage.binary_dilation(played_pitch(part, frames) > 0, iterations=12)
    envelopes, noise = _analyse(wave, pitch, sung)
    if np.count_nonzero(envelopes.any(axis=1)) < 100:
        raise ValueError("Too little singing to shape a voice")
    basis, weights = _vowels(envelopes, len(_VOWEL_CONTROLS))

    # Bring each fader's loudest passage to 127, then scale all sounds together.
    peaks = np.maximum(np.percentile(weights, 99.7, axis=0), 1e-6)
    noise_peaks = np.maximum(np.percentile(noise, 99.7, axis=0), 1e-6)
    keys = sorted({n.pitch for n in voice.notes})
    roots = list(range(keys[0] + 1, keys[-1] + 2, 3))
    tones = [(k, key, _tone(shape * peaks[k], key)) for key in roots for k, shape in enumerate(basis)]
    rng = np.random.default_rng(0)
    hiss = []
    for (lo, hi), amount in zip(_NOISE_BANDS, noise_peaks):
        burst = np.fft.rfft(rng.standard_normal(_RATE))
        freqs = np.fft.rfftfreq(_RATE, 1 / _RATE)
        # A spectrum shaped over the whole loop repeats without a seam.
        gain = 1 / (1 + (lo / np.maximum(freqs, 1)) ** 8) / (1 + (freqs / hi) ** 16)
        loop = np.fft.irfft(burst * np.sqrt(gain), n=_RATE)
        hiss.append(np.r_[loop[-16:], loop, loop[:16]] * amount / np.std(loop))
    levels = weights / peaks
    scale = 0.9 / max(*(np.abs(wave).max() for _, _, (wave, _, _) in tones), *(np.abs(h).max() for h in hiss))

    envelope = {sf2.ATTACK: sf2.timecents(0.008), sf2.RELEASE: sf2.timecents(0.05)}
    zones: List[sf2.Zone] = []
    for k, key, (tone, loop_points, _) in tones:
        low = 0 if key == roots[0] else key - 1
        high = 127 if key == roots[-1] else key + 1
        zones.append(
            sf2.Zone(
                tone * scale,
                _RATE,
                key,
                (low, high),
                loop=loop_points,
                fader=_VOWEL_CONTROLS[k],
                generators=envelope,
            )
        )
    for samples, fader in zip(hiss, _NOISE_CONTROLS):
        fixed = {**envelope, sf2.SCALE_TUNING: 0}
        zones.append(
            sf2.Zone(samples * scale, _RATE, 60, (0, 127), loop=(16, 16 + _RATE), fader=fader, generators=fixed)
        )

    controls = voice.control_changes
    for number, lane in zip(_VOWEL_CONTROLS + _NOISE_CONTROLS, np.concatenate([levels, noise / noise_peaks], axis=1).T):
        smooth = ndimage.gaussian_filter1d(lane, 0.5)
        values = np.rint(127 * np.sqrt(np.clip(smooth, 0, 1))).astype(int)
        values[pitch == 0] = 0
        last = -1
        for i, value in enumerate(values):
            # Skip changes below about a decibel.
            if last < 0 or abs(value - last) >= max(2, 0.06 * last) or (value == 0) != (last == 0):
                last = int(value)
                # Each fader takes about 8 ms to act.
                controls.append(pretty_midi.ControlChange(number, last, max(0.0, i / 100 - 0.008)))
    controls.sort(key=lambda c: c.time)
    voice.program = program
    return voice, sf2.Preset("Synthetic voice", 0, program, zones)
