#!/usr/bin/env python
# encoding: utf-8
#
# Copyright 2022 Spotify AB
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import pathlib
from collections import defaultdict
from typing import DefaultDict, Dict, List, Optional, Sequence, Tuple, Union
import mir_eval
import librosa
import numpy as np
import pretty_midi
import scipy
import scipy.ndimage
from scipy.io import wavfile

from basic_pitch.constants import (
    AUDIO_SAMPLE_RATE,
    ANNOTATIONS_N_SEMITONES,
    ANNOTATIONS_BASE_FREQUENCY,
    AUDIO_N_SAMPLES,
    ANNOT_N_FRAMES,
    CONTOURS_BINS_PER_SEMITONE,
    FFT_HOP,
    N_FREQ_BINS_CONTOURS,
)

MIDI_OFFSET = 21
SONIFY_FS = 3000
N_PITCH_BEND_TICKS = 8192
MAX_FREQ_IDX = 87

DEFAULT_MIN_NOTE_LEN = 11
ENERGY_TOLERANCE = 11
MAGIC_ALIGNMENT_OFFSET = 0.0018
MIDI_VELOCITY_SCALE = 127
PITCH_BEND_SCALE = 4096


NoteEvent = Tuple[float, float, int, float, Optional[Sequence[Union[int, float]]]]


def apply_rms_gate(
    output: Dict[str, np.ndarray],
    audio: np.ndarray,
    rms_gate_db: Optional[float],
    sample_rate: int = AUDIO_SAMPLE_RATE,
    hop_length: int = FFT_HOP,
    dilate_frames: int = 2,
    minimum_rms: Optional[float] = None,
) -> Dict[str, np.ndarray]:
    """Suppress note/onset activations below the stem or mix RMS floor.

    Because Basic Pitch's NormalizedLog layer min-max normalizes every 2-second window
    independently, silent or bleed-only sections (especially in separated stems) get
    amplified to full scale and produce false-positive notes. Gating against the track's
    95th-percentile RMS removes these hallucinations without affecting active passages.

    Args:
        output: Raw model output dictionary containing 'note', 'onset', and 'contour'.
        audio: Mono audio waveform corresponding to output.
        rms_gate_db: Relative threshold in dB below the 95th-percentile RMS, or None for the shared floor alone.
        sample_rate: Sample rate of audio.
        hop_length: STFT/CQT hop length matching model annotation frames.
        dilate_frames: Number of frames to expand active regions on each side so note
            attacks and releases near the gate boundary are preserved.
        minimum_rms: Optional lower bound in linear amplitude, measured against the
            mix so that quiet bleed cannot set its own threshold.

    Returns:
        A shallow-copied model output dictionary with gated 'note' and 'onset' arrays.
    """
    if minimum_rms is not None and (not np.isfinite(minimum_rms) or minimum_rms < 0):
        raise ValueError("minimum_rms must be finite and nonnegative")
    n_frames = output["note"].shape[0]
    if n_frames == 0:
        return {k: v.copy() for k, v in output.items()}

    rms = librosa.feature.rms(y=audio.astype(np.float32), frame_length=2048, hop_length=hop_length)[0]
    if rms.size == 0:
        active_mask = np.zeros(n_frames, dtype=bool)
    else:
        src_x = np.linspace(0.0, 1.0, num=rms.size)
        dst_x = np.linspace(0.0, 1.0, num=n_frames)
        rms_aligned = np.interp(dst_x, src_x, rms)
        ref_rms = float(np.percentile(rms_aligned, 95))
        if rms_gate_db is None:
            active_mask = rms_aligned >= (minimum_rms or 0.0)
        elif ref_rms < 1e-7:
            # A sparse instrument may be silent at the 95th percentile.
            active_mask = rms_aligned >= minimum_rms if minimum_rms else np.zeros(n_frames, dtype=bool)
        else:
            db = 20.0 * np.log10((rms_aligned + 1e-9) / ref_rms)
            active_mask = db >= rms_gate_db
            if minimum_rms is not None:
                active_mask &= rms_aligned >= minimum_rms
        if dilate_frames > 0 and np.any(active_mask):
            active_mask = scipy.ndimage.binary_dilation(active_mask, iterations=dilate_frames)

    mask = active_mask[:, np.newaxis].astype(output["note"].dtype)
    return {
        "note": output["note"] * mask,
        "onset": output["onset"] * mask,
        "contour": output["contour"],
    }


def apply_audio_velocity(
    note_events: Sequence[NoteEvent],
    audio: np.ndarray,
    sample_rate: int = AUDIO_SAMPLE_RATE,
    dynamic_range_db: float = 36.0,
    min_scale: float = 0.25,
) -> List[NoteEvent]:
    """Modulate note amplitudes using actual local audio loudness.

    Args:
        note_events: List of note events (start_s, end_s, pitch, amplitude, pitch_bends).
        audio: Mono audio waveform.
        sample_rate: Sample rate of audio.
        dynamic_range_db: Decibel span mapped from min_scale to 1.0.
        min_scale: Minimum velocity scale floor for quiet active notes.

    Returns:
        Updated list of note events with dynamics-aware amplitudes in [0, 1].
    """
    if not note_events or audio.size == 0:
        return list(note_events)

    rms = librosa.feature.rms(y=audio.astype(np.float32), frame_length=2048, hop_length=FFT_HOP)[0]
    ref_rms = float(np.percentile(rms, 95)) if rms.size > 0 else 0.0
    if ref_rms < 1e-7:
        return list(note_events)

    updated: List[NoteEvent] = []
    n_samples = audio.shape[0]
    for start_s, end_s, pitch, amplitude, pitch_bend in note_events:
        s_idx = max(0, min(n_samples - 1, int(round(start_s * sample_rate))))
        e_idx = max(s_idx + 1, min(n_samples, int(round(end_s * sample_rate))))
        seg = audio[s_idx:e_idx]
        seg_rms = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2))) if seg.size > 0 else 0.0
        db = 20.0 * np.log10((seg_rms + 1e-9) / ref_rms)
        loudness = float(np.clip((db + dynamic_range_db) / dynamic_range_db, 0.0, 1.0))
        loudness_scaled = min_scale + (1.0 - min_scale) * loudness
        blended = float(np.clip(0.35 * amplitude + 0.65 * loudness_scaled, 0.05, 1.0))
        updated.append((start_s, end_s, pitch, blended, pitch_bend))
    return updated


def filter_monophonic_notes(
    note_events: Sequence[NoteEvent],
    suppress_harmonics: bool = True,
    harmonic_ratio: float = 0.9,
    min_duration_s: float = 0.03,
) -> List[NoteEvent]:
    """Clean overlapping notes for monophonic stems such as bass or lead vocals.

    Suppresses weaker simultaneous octave (+12) and octave+fifth (+19) harmonic ghosts,
    then resolves remaining overlaps by keeping the stronger simultaneous onset or
    trimming an earlier note when a new note starts.
    """
    if len(note_events) <= 1:
        return list(note_events)

    sorted_events = sorted(note_events, key=lambda n: (n[0], -n[3]))

    if suppress_harmonics:
        keep = [True] * len(sorted_events)
        for i, (s_i, e_i, p_i, a_i, _) in enumerate(sorted_events):
            if not keep[i]:
                continue
            for j in range(i + 1, len(sorted_events)):
                s_j, e_j, p_j, a_j, _ = sorted_events[j]
                if s_j >= e_i:
                    break
                if not keep[j]:
                    continue
                overlap = min(e_i, e_j) - max(s_i, s_j)
                shortest = max(1e-6, min(e_i - s_i, e_j - s_j))
                if overlap / shortest < 0.5:
                    continue
                diff = p_j - p_i
                if diff in (12, 19, 24) and a_j <= a_i * harmonic_ratio:
                    keep[j] = False
                elif -diff in (12, 19, 24) and a_i <= a_j * harmonic_ratio:
                    keep[i] = False
                    break
        sorted_events = [ev for ev, k in zip(sorted_events, keep) if k]

    monophonic: List[NoteEvent] = []
    for ev in sorted_events:
        start_s, end_s, pitch, amp, pb = ev
        if not monophonic:
            monophonic.append(ev)
            continue

        prev_s, prev_e, prev_p, prev_a, prev_pb = monophonic[-1]
        if start_s >= prev_e:
            monophonic.append(ev)
            continue

        # Near-simultaneous attacks: keep the stronger note
        if start_s - prev_s < min_duration_s:
            if amp > prev_a:
                monophonic[-1] = ev
            continue

        # Trim the previous note so it hands off cleanly to the new note
        new_prev_end = start_s
        if new_prev_end - prev_s >= min_duration_s:
            trimmed_pb: Optional[Sequence[Union[int, float]]] = prev_pb
            if prev_pb and prev_e > prev_s:
                frac = (new_prev_end - prev_s) / (prev_e - prev_s)
                keep_n = max(1, int(round(len(prev_pb) * frac)))
                trimmed_pb = list(prev_pb[:keep_n])
            monophonic[-1] = (prev_s, new_prev_end, prev_p, prev_a, trimmed_pb)
            monophonic.append(ev)
        elif amp > prev_a:
            monophonic[-1] = ev

    return monophonic


def _periodicity(samples: np.ndarray, pitch: int, check_join: bool = False) -> float:
    """Normalised correlation one period apart, allowing up to half a semitone of drift."""
    period = AUDIO_SAMPLE_RATE / float(librosa.midi_to_hz(pitch))
    if len(samples) < 2.5 * period or np.mean(samples**2) < 1e-6:
        return 0.0
    centered = samples.astype(np.float64) - np.mean(samples)
    best = 0.0
    for lag in range(round(period * 0.972), round(period * 1.029) + 1):
        left, right = centered[:-lag], centered[lag:]
        energy = np.dot(left, left) + np.dot(right, right)
        correlation = float(2 * np.dot(left, right) / (energy + 1e-12))
        if check_join:
            # Require continuity at the actual boundary too. Over a longer window
            # a phase reset or level change can be hidden by steady cycles.
            mid = len(centered) // 2
            left, right = centered[mid - lag : mid], centered[mid : mid + lag]
            energy = np.dot(left, left) + np.dot(right, right)
            correlation = min(correlation, float(2 * np.dot(left, right) / (energy + 1e-12)))
        best = max(best, correlation)
    return best


def refine_monophonic_line(events: Sequence[NoteEvent], audio: np.ndarray) -> List[NoteEvent]:
    """Check short pitch excursions and gapless repetitions against the isolated 22.05 kHz waveform."""
    corrected = list(events)
    for i in range(1, len(events) - 1):
        start, end, pitch, amp, _ = events[i]
        # A pair of consecutive overtones can obscure the same sustained note.
        # Each correction must still be supported by its own waveform.
        prev, following = corrected[i - 1], events[i + 1]
        if end - start > 0.16 or start - prev[1] > 0.035 or following[0] - end > 0.035:
            continue
        # The melody can move by up to a fifth while the detector locks onto an overtone.
        if abs(prev[2] - following[2]) > 7 or min(abs(pitch - prev[2]), abs(pitch - following[2])) < 7:
            continue
        # Use only the interior of the suspect note, never the flanking notes.
        margin = 0.05 * (end - start)
        clip = audio[round((start + margin) * AUDIO_SAMPLE_RATE) : round((end - margin) * AUDIO_SAMPLE_RATE)]
        if len(clip) < 2.5 * AUDIO_SAMPLE_RATE / float(librosa.midi_to_hz(pitch)):
            continue
        support, neighbour = max((_periodicity(clip, p), p) for p in (prev[2], following[2]))
        if support >= 0.85 and support - _periodicity(clip, pitch) >= 0.20:
            # The old bend belongs to the rejected harmonic.
            corrected[i] = (start, end, neighbour, amp, None)

    result: List[NoteEvent] = []
    for note in corrected:
        start, end, pitch, amp, bends = note
        if result and result[-1][2] == pitch and abs(result[-1][1] - start) < 1e-6:
            prev_start, _, _, prev_amp, prev_bends = result[-1]
            # A real attack, a rest or a phase change interrupts a periodic waveform.
            radius = min(0.032, start - prev_start, end - start)
            clip = audio[round((start - radius) * AUDIO_SAMPLE_RATE) : round((start + radius) * AUDIO_SAMPLE_RATE)]
            if _periodicity(clip, pitch, check_join=True) > 0.97:
                merged_bends = None
                if prev_bends or bends:
                    left = list(prev_bends or [0] * max(1, round((start - prev_start) * AUDIO_SAMPLE_RATE / FFT_HOP)))
                    right = list(bends or [0] * max(1, round((end - start) * AUDIO_SAMPLE_RATE / FFT_HOP)))
                    merged_bends = left + right
                result[-1] = (prev_start, end, pitch, max(prev_amp, amp), merged_bends)
                continue
        result.append(note)
    return result


def steady_pitch_bends(
    events: Sequence[NoteEvent],
    tuning_cents: float,
    scale: Sequence[int],
    strength: float,
) -> List[NoteEvent]:
    """Damp small excursions around the recording's tuning without changing note numbers or rhythm."""
    if not 0 <= strength <= 1:
        raise ValueError("Tuning strength must be between 0 and 1")
    if not strength:
        return list(events)
    target = tuning_cents / 100.0
    tuned: List[NoteEvent] = []
    for event in events:
        start, end, pitch, amp, bends = event
        if not bends or len(bends) < 6 or end - start < 0.075 or (scale and pitch % 12 not in scale):
            tuned.append(event)
            continue
        # Contour values are in thirds of a semitone, independent of the instrument's wheel range.
        curve = np.asarray(bends, dtype=np.float64) / CONTOURS_BINS_PER_SEMITONE
        dt = (end - start) / (len(curve) - 1)
        residual = curve - target
        # Keep sustained detuning and broad slides. Let attacks and releases pass through.
        low, high = np.percentile(residual, [10, 90])
        if high - low > 0.75 or abs(np.median(residual)) > 0.4 or abs(curve[-1] - curve[0]) > 0.6:
            tuned.append(event)
            continue
        distance = np.minimum(np.arange(len(curve)), np.arange(len(curve))[::-1]) * dt
        weight = strength * np.minimum(distance / 0.025, 1.0)
        # Suppress fast jitter more strongly than slower vibrato. Fade correction
        # away as a bend approaches a deliberate semitone change.
        weight *= np.clip((0.6 - np.abs(residual)) / 0.25, 0.0, 1.0)
        smooth = scipy.ndimage.gaussian_filter1d(residual, sigma=0.012 / dt, mode="nearest")
        adjusted = curve + weight * (0.5 * smooth - residual)
        tuned.append((start, end, pitch, amp, (adjusted * CONTOURS_BINS_PER_SEMITONE).tolist()))
    return tuned


def model_output_to_notes(
    output: Dict[str, np.ndarray],
    onset_thresh: float,
    frame_thresh: float,
    infer_onsets: bool = True,
    min_note_len: int = 11,
    min_freq: Optional[float] = None,
    max_freq: Optional[float] = None,
    include_pitch_bends: bool = True,
    multiple_pitch_bends: bool = False,
    melodia_trick: bool = True,
    midi_tempo: float = 120,
    energy_tol: int = ENERGY_TOLERANCE,
    smooth_pitch_bends: bool = False,
    pitch_bend_range_semitones: int = 2,
    reset_pitch_bends: bool = False,
    instrument_program: int = 4,
    instrument_name: str = "",
    monophonic: bool = False,
    contour_bin_offset: int = 0,
) -> Tuple[pretty_midi.PrettyMIDI, List[NoteEvent]]:
    """Convert model output to MIDI

    Args:
        output: A dictionary with shape
            {
                'note': array of shape (n_times, n_freqs),
                'onset': array of shape (n_times, n_freqs),
                'contour': array of shape (n_times, 3*n_freqs)
            }
            representing the output of the basic pitch model.
        onset_thresh: Minimum amplitude of an onset activation to be considered an onset.
        frame_thresh: Minimum amplitude of a frame activation for a note to remain active.
        infer_onsets: If True, add additional onsets when there are large differences in frame amplitudes.
        min_note_len: The minimum allowed note length in frames.
        min_freq: Minimum allowed output frequency, in Hz. If None, all frequencies are used.
        max_freq: Maximum allowed output frequency, in Hz. If None, all frequencies are used.
        include_pitch_bends: If True, include pitch bends.
        multiple_pitch_bends: If True, allow overlapping notes in midi file to have pitch bends.
        melodia_trick: Use the melodia post-processing step.
        midi_tempo: Initial tempo in BPM for the resulting MIDI file.
        energy_tol: Maximum consecutive below-threshold frames bridged within a note.
        smooth_pitch_bends: Use parabolic sub-bin interpolation and smoothing for pitch bends.
        pitch_bend_range_semitones: Semitone range for MIDI pitch bend wheel (default 2).
        reset_pitch_bends: Emit a zero pitch-bend reset at the end of each bent note.
        instrument_program: General MIDI program number (default 4, Electric Piano 1).
        instrument_name: Track name assigned to the MIDI instrument.
        monophonic: If True, suppress harmonic ghosts and resolve note overlaps monophonically.
        contour_bin_offset: Index of the centre within each group of contour bins.

    Returns:
        midi : pretty_midi.PrettyMIDI object
        note_events: A list of note event tuples (start_time_s, end_time_s, pitch_midi, amplitude, pitch_bends)
    """
    frames = output["note"]
    onsets = output["onset"]
    contours = output["contour"]

    estimated_notes = output_to_notes_polyphonic(
        frames,
        onsets,
        onset_thresh=onset_thresh,
        frame_thresh=frame_thresh,
        infer_onsets=infer_onsets,
        min_note_len=min_note_len,
        min_freq=min_freq,
        max_freq=max_freq,
        melodia_trick=melodia_trick,
        energy_tol=energy_tol,
    )
    if include_pitch_bends:
        estimated_notes_with_pitch_bend = get_pitch_bends(
            contours, estimated_notes, smooth=smooth_pitch_bends, contour_bin_offset=contour_bin_offset
        )
    else:
        estimated_notes_with_pitch_bend = [(note[0], note[1], note[2], note[3], None) for note in estimated_notes]

    times_s = model_frames_to_time(contours.shape[0])
    estimated_notes_time_seconds: List[NoteEvent] = [
        (float(times_s[note[0]]), float(times_s[note[1]]), note[2], note[3], note[4])
        for note in estimated_notes_with_pitch_bend
    ]

    if monophonic:
        estimated_notes_time_seconds = filter_monophonic_notes(estimated_notes_time_seconds)

    return (
        note_events_to_midi(
            estimated_notes_time_seconds,
            multiple_pitch_bends=multiple_pitch_bends,
            midi_tempo=midi_tempo,
            instrument_program=instrument_program,
            instrument_name=instrument_name,
            pitch_bend_range_semitones=pitch_bend_range_semitones,
            reset_pitch_bends=reset_pitch_bends,
        ),
        estimated_notes_time_seconds,
    )


def sonify_midi(midi: pretty_midi.PrettyMIDI, save_path: Union[pathlib.Path, str], sr: Optional[int] = 44100) -> None:
    """Sonify a pretty_midi midi object and save to a file.

    Args:
        midi: A pretty_midi.PrettyMIDI object that will be sonified.
        save_path: Where to save the sonified midi.
        sr: Sample rate for rendering audio from midi.
    """
    y = midi.synthesize(sr)
    wavfile.write(save_path, sr, y)


def sonify_salience(
    gram: np.ndarray, semitone_resolution: float, save_path: Optional[str] = None, thresh: float = 0.2
) -> Tuple[np.ndarray, int]:
    """Sonify a salience matrix.

    Args:
        gram: A matrix of pitch salience values with range 0-1, with shape (n_freqs, n_times).
            The frequencies are logarithmically spaced.
        semitone_resolution: The number of bins per semitone in gram.
        save_path: Optional location to save the sonified salience.
        thresh: Salience values below thresh will not be sonified. Used to increase the speed of this function.

    Returns:
        A tuple of the sonified salience as an audio signal and the associated sample rate.
    """
    freqs = librosa.core.cqt_frequencies(
        n_bins=int(ANNOTATIONS_N_SEMITONES * semitone_resolution),
        fmin=ANNOTATIONS_BASE_FREQUENCY,
        bins_per_octave=int(12 * semitone_resolution),
    )
    # this function is slow - for speed, only sonify frequencies below
    # sonify_fs/2 Hz (e.g. 1000 Hz)
    max_freq_idx = np.where(freqs > SONIFY_FS / 2)[0][0]
    times = librosa.core.frames_to_time(
        np.arange(gram.shape[1]),
        sr=AUDIO_SAMPLE_RATE,
        hop_length=int(round(AUDIO_N_SAMPLES / ANNOT_N_FRAMES)),  # THIS IS THE CORRECT HOP!!
    )
    gram[gram < thresh] = 0
    y = mir_eval.sonify.time_frequency(gram[:max_freq_idx, :], freqs[:max_freq_idx], times, fs=SONIFY_FS)
    if save_path:
        y_resamp = librosa.resample(y, orig_sr=SONIFY_FS, target_sr=44100)
        wavfile.write(save_path, 44100, y_resamp)

    return y, SONIFY_FS


def midi_pitch_to_contour_bin(pitch_midi: int) -> np.ndarray:
    """Convert midi pitch to conrresponding index in contour matrix

    Args:
        pitch_midi: pitch in midi

    Returns:
        index in contour matrix

    """
    pitch_hz = librosa.midi_to_hz(pitch_midi)
    bin_idx: np.ndarray = 12.0 * CONTOURS_BINS_PER_SEMITONE * np.log2(pitch_hz / ANNOTATIONS_BASE_FREQUENCY)
    return bin_idx


def get_pitch_bends(
    contours: np.ndarray,
    note_events: List[Tuple[int, int, int, float]],
    n_bins_tolerance: int = 25,
    smooth: bool = False,
    contour_bin_offset: int = 0,
) -> List[Tuple[int, int, int, float, Optional[List[Union[int, float]]]]]:
    """Given note events and contours, estimate pitch bends per note.
    Pitch bends are represented as a sequence of evenly spaced midi pitch bend control units
    (in units of 1/3 semitones).
    The time stamps of each pitch bend can be inferred by computing an evenly spaced grid between
    the start and end times of each note event.

    Args:
        contours: Matrix of estimated pitch contours
        note_events: note event tuple
        n_bins_tolerance: Pitch bend estimation range. Defaults to 25.
        smooth: If True, apply parabolic sub-bin interpolation and light temporal smoothing
            to eliminate 33-cent staircase jumps and single-frame outliers.
        contour_bin_offset: Zero for legacy contours, one for the centre of a three-bin group.

    Returns:
        note events with pitch bends
    """
    if not 0 <= contour_bin_offset < CONTOURS_BINS_PER_SEMITONE:
        raise ValueError("Contour bin offset must be within one semitone")
    window_length = n_bins_tolerance * 2 + 1
    freq_gaussian = scipy.signal.windows.gaussian(window_length, std=5)
    note_events_with_pitch_bends: List[Tuple[int, int, int, float, Optional[List[Union[int, float]]]]] = []
    for start_idx, end_idx, pitch_midi, amplitude in note_events:
        freq_idx = int(np.round(midi_pitch_to_contour_bin(pitch_midi))) + contour_bin_offset
        freq_start_idx = np.max([freq_idx - n_bins_tolerance, 0])
        freq_end_idx = np.min([N_FREQ_BINS_CONTOURS, freq_idx + n_bins_tolerance + 1])

        pitch_bend_submatrix = (
            contours[start_idx:end_idx, freq_start_idx:freq_end_idx]
            * freq_gaussian[
                np.max([0, n_bins_tolerance - freq_idx]) : window_length
                - np.max([0, freq_idx - (N_FREQ_BINS_CONTOURS - n_bins_tolerance - 1)])
            ]
        )
        pb_shift = n_bins_tolerance - np.max([0, n_bins_tolerance - freq_idx])

        peak_indices = np.argmax(pitch_bend_submatrix, axis=1)
        if contour_bin_offset:
            # In a gated frame every bin ties. Argmax would bend all the way down.
            peak_indices[~np.any(pitch_bend_submatrix, axis=1)] = pb_shift
        if not smooth:
            bends: Optional[List[Union[int, float]]] = list(
                peak_indices - pb_shift
            )  # this is in units of 1/3 semitones
        else:
            n_t, n_f = pitch_bend_submatrix.shape
            refined = peak_indices.astype(np.float64)
            for t in range(n_t):
                k = int(peak_indices[t])
                if 0 < k < n_f - 1:
                    y0 = float(pitch_bend_submatrix[t, k - 1])
                    y1 = float(pitch_bend_submatrix[t, k])
                    y2 = float(pitch_bend_submatrix[t, k + 1])
                    denom = y0 - 2.0 * y1 + y2
                    if denom < -1e-9:
                        delta = 0.5 * (y0 - y2) / denom
                        refined[t] += float(np.clip(delta, -0.5, 0.5))
            offsets = refined - float(pb_shift)
            if offsets.size >= 3:
                offsets = scipy.ndimage.median_filter(offsets, size=3, mode="nearest")
                kernel = np.array([0.25, 0.5, 0.25], dtype=np.float64)
                offsets = np.convolve(np.pad(offsets, 1, mode="edge"), kernel, mode="valid")
            bends = [float(x) for x in offsets]

        note_events_with_pitch_bends.append((start_idx, end_idx, pitch_midi, amplitude, bends))
    return note_events_with_pitch_bends


def set_bend_range(part: pretty_midi.Instrument, semitones: int, tick: float) -> None:
    """Set the pitch wheel range with RPN 0,0, then deselect it. Send one message per MIDI tick.

    PrettyMIDI sorts controllers in one tick by number. That puts the range (6) before the
    messages that select it (101 and 100), and a synth keeps its range of two semitones. A bent
    note at the very start waits for the range, so that it cannot begin out of tune.

    Args:
        part: Track to change, with its notes and bends in place.
        semitones: Range in each direction.
        tick: Length of one MIDI tick in seconds, in the file that will be saved.
    """
    steps = ((101, 0), (100, 0), (6, semitones), (38, 0), (101, 127), (100, 127))
    part.control_changes.extend(pretty_midi.ControlChange(cc, value, i * tick) for i, (cc, value) in enumerate(steps))
    part.control_changes.sort(key=lambda control: control.time)
    ready = 3 * tick
    if any(bend.pitch and bend.time < ready for bend in part.pitch_bends):
        for bend in part.pitch_bends:
            bend.time = max(bend.time, ready)
        for note in part.notes:
            if note.start < ready < note.end:
                note.start = ready


def note_events_to_midi(
    note_events_with_pitch_bends: Sequence[NoteEvent],
    multiple_pitch_bends: bool = False,
    midi_tempo: float = 120,
    instrument_program: int = 4,
    instrument_name: str = "",
    pitch_bend_range_semitones: int = 2,
    reset_pitch_bends: bool = False,
) -> pretty_midi.PrettyMIDI:
    """Create a pretty_midi object from note events

    Args:
        note_events_with_pitch_bends : list of tuples
            [(start_time_seconds, end_time_seconds, pitch_midi, amplitude, pitch_bends)]
            where amplitude is a number between 0 and 1
        multiple_pitch_bends : If True, allow overlapping notes to have pitch bends
            Note: this will assign each pitch to its own midi instrument, as midi does not yet
            support per-note pitch bends
        midi_tempo : Initial tempo in BPM for the MIDI file.
        instrument_program : General MIDI program number (default 4, Electric Piano 1).
        instrument_name : Track name assigned to the MIDI instrument.
        pitch_bend_range_semitones : Pitch wheel range in semitones, from 1 to 24 (default 2). When != 2,
            writes standard MIDI RPN 0,0 Pitch Bend Sensitivity control changes.
        reset_pitch_bends : If True, emit a zero pitch-bend reset at the end of each bent note
            so subsequent unbent notes are not shifted out of tune.

    Returns:
        pretty_midi.PrettyMIDI() object

    """
    mid = pretty_midi.PrettyMIDI(initial_tempo=midi_tempo)
    events = list(note_events_with_pitch_bends)
    if not multiple_pitch_bends:
        events = drop_overlapping_pitch_bends(events)

    bend_range = int(np.clip(pitch_bend_range_semitones, 1, 24))
    pb_scale = N_PITCH_BEND_TICKS / float(bend_range)
    instruments: DefaultDict[int, pretty_midi.Instrument] = defaultdict(
        lambda: pretty_midi.Instrument(program=instrument_program, name=instrument_name)
    )
    # The bends of each instrument, with their MIDI tick and the start of their note.
    wheels: DefaultDict[int, List[Tuple[int, float, pretty_midi.PitchBend]]] = defaultdict(list)
    if not events:
        instruments[0]

    for start_time, end_time, note_number, amplitude, pitch_bend in events:
        channel = note_number if multiple_pitch_bends else 0
        instrument = instruments[channel]
        velocity = int(np.clip(np.round(MIDI_VELOCITY_SCALE * amplitude), 1, MIDI_VELOCITY_SCALE))
        note = pretty_midi.Note(
            velocity=velocity,
            pitch=note_number,
            start=start_time,
            end=end_time,
        )
        instrument.notes.append(note)
        if not pitch_bend:
            continue
        pitch_bend_times = np.linspace(start_time, end_time, len(pitch_bend))
        pitch_bend_midi_ticks = np.round(
            np.array(pitch_bend, dtype=np.float64) * pb_scale / CONTOURS_BINS_PER_SEMITONE
        ).astype(int)
        pitch_bend_midi_ticks[pitch_bend_midi_ticks > N_PITCH_BEND_TICKS - 1] = N_PITCH_BEND_TICKS - 1
        pitch_bend_midi_ticks[pitch_bend_midi_ticks < -N_PITCH_BEND_TICKS] = -N_PITCH_BEND_TICKS
        bends = [
            pretty_midi.PitchBend(int(value), float(at)) for at, value in zip(pitch_bend_times, pitch_bend_midi_ticks)
        ]
        if reset_pitch_bends:
            bends.append(pretty_midi.PitchBend(0, float(end_time)))
        wheels[channel] += [(mid.time_to_tick(bend.time), start_time, bend) for bend in bends]

    for channel, wheel in wheels.items():
        # PrettyMIDI sorts bends in one tick by value, so the end of a sharp note could replace its
        # own reset or the next note's first bend. Keep only the last one of each tick.
        wheel.sort(key=lambda item: item[:2])
        instruments[channel].pitch_bends = list({tick: bend for tick, _, bend in wheel}.values())
        if bend_range != 2:
            set_bend_range(instruments[channel], bend_range, mid.tick_to_time(1))

    mid.instruments.extend(instruments.values())

    return mid


def drop_overlapping_pitch_bends(
    note_events_with_pitch_bends: Sequence[NoteEvent],
) -> List[NoteEvent]:
    """Drop pitch bends from any notes that overlap in time with another note"""
    note_events = sorted(note_events_with_pitch_bends)
    for i in range(len(note_events) - 1):
        for j in range(i + 1, len(note_events)):
            if note_events[j][0] >= note_events[i][1]:  # start j > end i
                break
            note_events[i] = note_events[i][:-1] + (None,)  # last field is pitch bend
            note_events[j] = note_events[j][:-1] + (None,)

    return note_events


def get_infered_onsets(onsets: np.ndarray, frames: np.ndarray, n_diff: int = 2) -> np.ndarray:
    """Infer onsets from large changes in frame amplitudes.

    Args:
        onsets: Array of note onset predictions.
        frames: Audio frames.
        n_diff: Differences used to detect onsets.

    Returns:
        The maximum between the predicted onsets and its differences.
    """
    diffs = []
    for n in range(1, n_diff + 1):
        frames_appended = np.concatenate([np.zeros((n, frames.shape[1])), frames])
        diffs.append(frames_appended[n:, :] - frames_appended[:-n, :])
    frame_diff = np.min(diffs, axis=0)
    frame_diff[frame_diff < 0] = 0
    frame_diff[:n_diff, :] = 0
    frame_diff_max = np.max(frame_diff)
    if frame_diff_max > 0:
        frame_diff = np.max(onsets) * frame_diff / frame_diff_max  # rescale to have the same max as onsets

    max_onsets_diff: np.ndarray = np.max(
        [onsets, frame_diff], axis=0
    )  # use the max of the predicted onsets and the differences

    return max_onsets_diff


def constrain_frequency(
    onsets: np.ndarray, frames: np.ndarray, max_freq: Optional[float], min_freq: Optional[float]
) -> Tuple[np.ndarray, np.ndarray]:
    """Zero out activations above or below the max/min frequencies

    Args:
        onsets: Onset activation matrix (n_times, n_freqs)
        frames: Frame activation matrix (n_times, n_freqs)
        max_freq: The maximum frequency to keep.
        min_freq: the minimum frequency to keep.

    Returns:
       The onset and frame activation matrices, with frequencies outside the min and max
       frequency set to 0.
    """
    onsets = onsets.copy()
    frames = frames.copy()
    n_freqs = onsets.shape[1]
    min_freq_idx = 0
    max_freq_idx = n_freqs

    if min_freq is not None:
        min_freq_idx = max(0, min(n_freqs, int(np.round(librosa.hz_to_midi(min_freq) - MIDI_OFFSET))))
    if max_freq is not None:
        max_freq_idx = max(0, min(n_freqs, int(np.round(librosa.hz_to_midi(max_freq) - MIDI_OFFSET))))

    onsets[:, :min_freq_idx] = 0
    frames[:, :min_freq_idx] = 0
    onsets[:, max_freq_idx:] = 0
    frames[:, max_freq_idx:] = 0

    return onsets, frames


def model_frames_to_time(n_frames: int) -> np.ndarray:
    original_times = librosa.core.frames_to_time(
        np.arange(n_frames),
        sr=AUDIO_SAMPLE_RATE,
        hop_length=FFT_HOP,
    )
    window_numbers = np.floor(np.arange(n_frames) / ANNOT_N_FRAMES)
    window_offset = (FFT_HOP / AUDIO_SAMPLE_RATE) * (
        ANNOT_N_FRAMES - (AUDIO_N_SAMPLES / FFT_HOP)
    ) + MAGIC_ALIGNMENT_OFFSET
    times: np.ndarray = np.asarray(original_times - (window_offset * window_numbers))
    return times


def output_to_notes_polyphonic(
    frames: np.ndarray,
    onsets: np.ndarray,
    onset_thresh: float,
    frame_thresh: float,
    min_note_len: int,
    infer_onsets: bool,
    max_freq: Optional[float],
    min_freq: Optional[float],
    melodia_trick: bool = True,
    energy_tol: int = 11,
) -> List[Tuple[int, int, int, float]]:
    """Decode raw model output to polyphonic note events

    Args:
        frames: Frame activation matrix (n_times, n_freqs).
        onsets: Onset activation matrix (n_times, n_freqs).
        onset_thresh: Minimum amplitude of an onset activation to be considered an onset.
        frame_thresh: Minimum amplitude of a frame activation for a note to remain "on".
        min_note_len: Minimum allowed note length in frames.
        infer_onsets: If True, add additional onsets when there are large differences in frame amplitudes.
        max_freq: Maximum allowed output frequency, in Hz.
        min_freq: Minimum allowed output frequency, in Hz.
        melodia_trick : Whether to use the melodia trick to better detect notes.
        energy_tol: Drop notes below this energy.

    Returns:
        list of tuples [(start_time_frames, end_time_frames, pitch_midi, amplitude)]
        representing the note events, where amplitude is a number between 0 and 1
    """

    n_frames = frames.shape[0]

    onsets, frames = constrain_frequency(onsets, frames, max_freq, min_freq)
    # use onsets inferred from frames in addition to the predicted onsets
    if infer_onsets:
        onsets = get_infered_onsets(onsets, frames)

    peak_thresh_mat = np.zeros(onsets.shape)
    peaks = scipy.signal.argrelmax(onsets, axis=0)
    peak_thresh_mat[peaks] = onsets[peaks]

    onset_idx = np.where(peak_thresh_mat >= onset_thresh)
    onset_time_idx = onset_idx[0][::-1]  # sort to go backwards in time
    onset_freq_idx = onset_idx[1][::-1]  # sort to go backwards in time

    remaining_energy = np.zeros(frames.shape)
    remaining_energy[:, :] = frames[:, :]

    # loop over onsets
    note_events = []
    for note_start_idx, freq_idx in zip(onset_time_idx, onset_freq_idx):
        # if we're too close to the end of the audio, continue
        if note_start_idx >= n_frames - 1:
            continue

        # find time index at this frequency band where the frames drop below an energy threshold
        i = note_start_idx + 1
        k = 0  # number of frames since energy dropped below threshold
        while i < n_frames - 1 and k < energy_tol:
            if remaining_energy[i, freq_idx] < frame_thresh:
                k += 1
            else:
                k = 0
            i += 1

        i -= k  # go back to frame above threshold

        # if the note is too short, skip it
        if i - note_start_idx <= min_note_len:
            continue

        remaining_energy[note_start_idx:i, freq_idx] = 0
        if freq_idx < MAX_FREQ_IDX:
            remaining_energy[note_start_idx:i, freq_idx + 1] = 0
        if freq_idx > 0:
            remaining_energy[note_start_idx:i, freq_idx - 1] = 0

        # add the note
        amplitude = float(np.mean(frames[note_start_idx:i, freq_idx]))
        note_events.append(
            (
                int(note_start_idx),
                int(i),
                int(freq_idx + MIDI_OFFSET),
                amplitude,
            )
        )

    if melodia_trick:
        energy_shape = remaining_energy.shape

        while np.max(remaining_energy) > frame_thresh:
            i_mid, freq_idx = np.unravel_index(np.argmax(remaining_energy), energy_shape)
            remaining_energy[i_mid, freq_idx] = 0

            # forward pass
            i = i_mid + 1
            k = 0
            while i < n_frames - 1 and k < energy_tol:
                if remaining_energy[i, freq_idx] < frame_thresh:
                    k += 1
                else:
                    k = 0

                remaining_energy[i, freq_idx] = 0
                if freq_idx < MAX_FREQ_IDX:
                    remaining_energy[i, freq_idx + 1] = 0
                if freq_idx > 0:
                    remaining_energy[i, freq_idx - 1] = 0

                i += 1

            i_end = i - 1 - k  # go back to frame above threshold

            # backward pass
            i = i_mid - 1
            k = 0
            while i > 0 and k < energy_tol:
                if remaining_energy[i, freq_idx] < frame_thresh:
                    k += 1
                else:
                    k = 0

                remaining_energy[i, freq_idx] = 0
                if freq_idx < MAX_FREQ_IDX:
                    remaining_energy[i, freq_idx + 1] = 0
                if freq_idx > 0:
                    remaining_energy[i, freq_idx - 1] = 0

                i -= 1

            i_start = i + 1 + k  # go back to frame above threshold
            assert i_start >= 0, "{}".format(i_start)
            assert i_end < n_frames

            if i_end - i_start <= min_note_len:
                # note is too short, skip it
                continue

            # add the note
            amplitude = float(np.mean(frames[i_start:i_end, freq_idx]))
            note_events.append(
                (
                    int(i_start),
                    int(i_end),
                    int(freq_idx + MIDI_OFFSET),
                    amplitude,
                )
            )

    return note_events
