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

"""Lightweight multi-band onset transcriber for isolated drum stems."""

from dataclasses import dataclass
from typing import List, Tuple
import librosa
import numpy as np
import pretty_midi
import scipy.ndimage
import scipy.signal

# Standard General MIDI Percussion Key Map (Channel 10)
GM_KICK = 36
GM_SNARE = 38
GM_CLAP = 39
GM_CLOSED_HIHAT = 42
GM_OPEN_HIHAT = 46

DRUM_SAMPLE_RATE = 22050
DRUM_N_FFT = 1024
DRUM_HOP_LENGTH = 256


@dataclass(frozen=True)
class DrumTranscriptionConfig:
    """Tuning parameters for multi-band drum onset detection."""

    kick_threshold: float = 0.28
    snare_threshold: float = 0.34
    hihat_threshold: float = 0.28
    rms_gate_db: float = -34.0
    kick_min_ioi_s: float = 0.11
    snare_min_ioi_s: float = 0.095
    hihat_min_ioi_s: float = 0.065
    note_duration_s: float = 0.08
    open_hihat_duration_s: float = 0.24
    min_velocity: int = 35
    max_velocity: int = 122


def _band_flux_and_energy(
    mag: np.ndarray,
    freqs: np.ndarray,
    low_hz: float,
    high_hz: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute half-wave rectified log-spectral flux and RMS energy within a frequency band."""
    band_mask = (freqs >= low_hz) & (freqs <= high_hz)
    if not np.any(band_mask):
        n_frames = mag.shape[1]
        return np.zeros(n_frames, dtype=np.float32), np.zeros(n_frames, dtype=np.float32)

    band_mag = mag[band_mask, :]
    band_energy = np.sqrt(np.mean(band_mag**2, axis=0)).astype(np.float32)
    log_band = np.log1p(10.0 * band_mag)
    diff = np.diff(log_band, axis=1, prepend=log_band[:, :1])
    flux = np.mean(np.maximum(0.0, diff), axis=0).astype(np.float32)
    return flux, band_energy


def _pick_band_onsets(
    flux: np.ndarray,
    energy: np.ndarray,
    threshold: float,
    min_ioi_frames: int,
    active_mask: np.ndarray,
    local_window: int = 15,
) -> List[Tuple[int, float]]:
    """Detect onset frames and normalized strengths from a single band's flux envelope."""
    if flux.size == 0 or not np.any(active_mask):
        return []

    ref_flux = float(np.percentile(flux[active_mask], 98))
    ref_energy = float(np.percentile(energy[active_mask], 98))
    if ref_flux <= 1e-7 or ref_energy <= 1e-7:
        return []

    norm_flux = flux / ref_flux
    norm_energy = energy / ref_energy
    local_baseline = scipy.ndimage.median_filter(norm_flux, size=local_window, mode="nearest")
    novelty = np.maximum(0.0, norm_flux - local_baseline)

    peaks, _ = scipy.signal.find_peaks(
        novelty,
        height=threshold,
        distance=max(1, min_ioi_frames),
        prominence=threshold * 0.5,
    )

    hits: List[Tuple[int, float]] = []
    for frame_idx in peaks:
        idx = int(frame_idx)
        if not active_mask[idx]:
            continue
        # Require actual band energy at or immediately after the transient
        e_peak = float(np.max(norm_energy[idx : min(norm_energy.size, idx + 3)]))
        if e_peak < 0.12:
            continue
        strength = float(np.clip(0.5 * norm_flux[idx] + 0.5 * e_peak, 0.0, 1.5) / 1.5)
        hits.append((idx, strength))
    return hits


def _is_kick_tail(previous: int, idx: int, kick: np.ndarray, mid: np.ndarray, fps: float) -> bool:
    """Reject a short burst of spectral flux during an already decaying kick."""
    window = max(1, round(0.07 * fps))
    if idx - previous > 0.2 * fps or idx - previous < window or idx + window > kick.size:
        return False

    before = kick[idx - window : idx]
    after = kick[idx : idx + window]
    peak = np.max(after)
    # Require both falling low-band RMS and a weaker peak than the last
    # strike (~2 dB each). A local rebound or a new mid-band attack can
    # still signal a softer strike in a roll.
    return bool(
        np.mean(after**2) < 0.8**2 * np.mean(before**2)
        and peak < 0.8 * np.max(kick[previous : previous + window])
        and peak < 1.5 * np.min(before[-3:])
        and np.max(mid[idx : idx + window]) < 0.8 * np.max(mid[previous : previous + window])
    )


def transcribe_drums_audio(
    audio: np.ndarray,
    sample_rate: int = DRUM_SAMPLE_RATE,
    config: DrumTranscriptionConfig = DrumTranscriptionConfig(),
    instrument_name: str = "Drums",
) -> pretty_midi.Instrument:
    """Transcribe an isolated mono drum stem into a General MIDI drum instrument.

    Separates kick (30-130 Hz), snare/clap (220-2600 Hz), and hi-hat/shaker/guiro
    (5500-11000 Hz) hits using multi-band spectral flux with cross-band bleed suppression.

    Args:
        audio: Mono audio waveform of the isolated drum stem.
        sample_rate: Audio sample rate in Hz.
        config: Detection thresholds and timing constraints.
        instrument_name: Track name for the resulting PrettyMIDI Instrument.

    Returns:
        A PrettyMIDI Instrument with ``is_drum=True``.
    """
    drum_inst = pretty_midi.Instrument(program=0, is_drum=True, name=instrument_name)
    if audio.size == 0:
        return drum_inst

    y = audio.astype(np.float32)
    if sample_rate != DRUM_SAMPLE_RATE:
        y = librosa.resample(y, orig_sr=sample_rate, target_sr=DRUM_SAMPLE_RATE)
        sample_rate = DRUM_SAMPLE_RATE

    stft = librosa.stft(y, n_fft=DRUM_N_FFT, hop_length=DRUM_HOP_LENGTH)
    mag = np.abs(stft)
    freqs = librosa.fft_frequencies(sr=sample_rate, n_fft=DRUM_N_FFT)
    n_frames = mag.shape[1]
    if n_frames == 0:
        return drum_inst

    frame_times = librosa.frames_to_time(np.arange(n_frames), sr=sample_rate, hop_length=DRUM_HOP_LENGTH)
    fps = float(sample_rate) / float(DRUM_HOP_LENGTH)

    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=DRUM_HOP_LENGTH)[0]
    if rms.size != n_frames:
        rms = np.interp(np.linspace(0.0, 1.0, n_frames), np.linspace(0.0, 1.0, max(1, rms.size)), rms)
    ref_rms = float(np.percentile(rms, 95))
    if ref_rms < 1e-7:
        return drum_inst
    db = 20.0 * np.log10((rms + 1e-9) / ref_rms)
    active_mask = db >= config.rms_gate_db

    kick_flux, kick_energy = _band_flux_and_energy(mag, freqs, 30.0, 130.0)
    snare_body_flux, snare_body_energy = _band_flux_and_energy(mag, freqs, 180.0, 500.0)
    snare_snap_flux, snare_snap_energy = _band_flux_and_energy(mag, freqs, 700.0, 2800.0)
    mid_flux = 0.4 * snare_body_flux + 0.6 * snare_snap_flux
    mid_energy = 0.4 * snare_body_energy + 0.6 * snare_snap_energy
    hihat_flux, hihat_energy = _band_flux_and_energy(mag, freqs, 5500.0, min(11000.0, sample_rate * 0.49))

    def _to_velocity(strength: float) -> int:
        span = config.max_velocity - config.min_velocity
        return int(np.clip(round(config.min_velocity + span * np.sqrt(max(0.0, strength))), 1, 127))

    # 1. Kick hits (GM 36)
    kick_hits = _pick_band_onsets(
        kick_flux,
        kick_energy,
        threshold=config.kick_threshold,
        min_ioi_frames=int(round(config.kick_min_ioi_s * fps)),
        active_mask=active_mask,
    )
    previous_kick = None
    for idx, strength in kick_hits:
        if previous_kick is not None and _is_kick_tail(previous_kick, idx, kick_energy, mid_energy, fps):
            continue
        previous_kick = idx
        t = float(frame_times[idx])
        drum_inst.notes.append(
            pretty_midi.Note(
                velocity=_to_velocity(strength),
                pitch=GM_KICK,
                start=t,
                end=t + config.note_duration_s,
            )
        )

    # 2. Snare (GM 38) vs Hand Clap (GM 39)
    snare_hits = _pick_band_onsets(
        mid_flux,
        mid_energy,
        threshold=config.snare_threshold,
        min_ioi_frames=int(round(config.snare_min_ioi_s * fps)),
        active_mask=active_mask,
    )
    kick_ref = float(np.percentile(kick_energy[active_mask], 95)) + 1e-7
    mid_ref = float(np.percentile(mid_energy[active_mask], 95)) + 1e-7
    for idx, strength in snare_hits:
        # Suppress pure kick bleed when mid energy is tiny relative to simultaneous kick
        norm_k = float(kick_energy[idx]) / kick_ref
        norm_m = float(mid_energy[idx]) / mid_ref
        if norm_k > 0.6 and norm_m < 0.22 * norm_k:
            continue
        body_e = float(np.mean(snare_body_energy[idx : min(n_frames, idx + 3)]))
        snap_e = float(np.mean(snare_snap_energy[idx : min(n_frames, idx + 3)]))
        pitch = GM_CLAP if snap_e > 1.35 * (body_e + 1e-7) else GM_SNARE
        t = float(frame_times[idx])
        drum_inst.notes.append(
            pretty_midi.Note(
                velocity=_to_velocity(strength),
                pitch=pitch,
                start=t,
                end=t + config.note_duration_s,
            )
        )

    # 3. Closed Hi-Hat / Guiro / Shaker (GM 42) vs Open Hi-Hat (GM 46)
    hihat_hits = _pick_band_onsets(
        hihat_flux,
        hihat_energy,
        threshold=config.hihat_threshold,
        min_ioi_frames=int(round(config.hihat_min_ioi_s * fps)),
        active_mask=active_mask,
    )
    for idx, strength in hihat_hits:
        t = float(frame_times[idx])
        # Check if high-band energy sustains ~100ms after onset -> Open Hi-Hat
        peak_e = float(np.max(hihat_energy[idx : min(n_frames, idx + 3)])) + 1e-7
        tail_start = min(n_frames - 1, idx + 6)
        tail_end = min(n_frames, idx + 12)
        tail_e = float(np.mean(hihat_energy[tail_start:tail_end])) if tail_end > tail_start else 0.0
        is_open = (tail_e / peak_e) > 0.55 and strength > 0.35
        pitch = GM_OPEN_HIHAT if is_open else GM_CLOSED_HIHAT
        dur = config.open_hihat_duration_s if is_open else config.note_duration_s
        drum_inst.notes.append(
            pretty_midi.Note(
                velocity=_to_velocity(strength * 0.85),
                pitch=pitch,
                start=t,
                end=t + dur,
            )
        )

    drum_inst.notes.sort(key=lambda n: (n.start, n.pitch))
    return drum_inst
