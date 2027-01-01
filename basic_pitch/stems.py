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

"""Demucs stem separation and multi-track MIDI transcription pipeline."""

from copy import copy, deepcopy
from dataclasses import asdict, dataclass, replace
import json
import os
import pathlib
import tempfile
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import librosa
import numpy as np
import numpy.typing as npt
import pretty_midi

from basic_pitch import ICASSP_2022_MODEL_PATH
from basic_pitch.commandline_printing import (
    failed_to_save,
    file_saved_confirmation,
)
from basic_pitch.constants import AUDIO_SAMPLE_RATE, CONTOURS_BINS_PER_SEMITONE
from basic_pitch.drums import DrumTranscriptionConfig, transcribe_drums_audio
from basic_pitch.effect_detection import ISOLATED_CLASSES, detect_isolated_effects, matches_effect
from basic_pitch.effect_midi import render_effects
from basic_pitch.effect_samples import EffectClip, save_effect_samples as export_effect_samples
from basic_pitch.performance_file import write_midi
from basic_pitch.piano_loop import PianoLoop, review_piano_loop
from basic_pitch.picking import recover_picks
from basic_pitch.reattacks import check_drum_tempo, join_reattacks
from basic_pitch.rhythm_review import collapse_composite_hits, resolve_subdivision
from basic_pitch.riff_review import RiffReview, review_repeats
from basic_pitch.riffs import find_riffs
from basic_pitch.tempo_map import Section, set_tempo_map, song_bpm, study_tempo
from basic_pitch.tonality import Tonality, estimate_tonality
from basic_pitch.inference import (
    DEFAULT_MINIMUM_MIDI_TEMPO,
    DEFAULT_SONIFICATION_SAMPLERATE,
    Model,
    OutputExtensions,
    build_output_path,
    estimate_tempo,
    predict_from_audio,
    save_note_events,
)
import basic_pitch.note_creation as infer
from basic_pitch.sound_events import (
    SOUND_CLASSES,
    SoundEvent,
    SoundEventModel,
    add_repeats_from_stem,
    detect_sound_events,
    save_sound_events,
    sound_events_to_instrument,
)

if TYPE_CHECKING:
    from basic_pitch.performance_stems import StemReference

DEFAULT_DEMUCS_MODEL = "htdemucs"
DEFAULT_STEM_FLOOR_DB = -44.0
STEM_TRACK_ORDER = ("vocals", "other", "guitar", "piano", "bass", "drums")

# Demucs puts airhorns with the vocals, where they are written as false notes. Notes that start this close to a detected
# sound are taken to be part of it.
SOUND_STEM = "vocals"
SOUND_NOTE_MARGIN_S = 0.05


@dataclass(frozen=True)
class StemProfile:
    """Per-stem transcription configuration and General MIDI instrument mapping."""

    name: str
    instrument_name: str
    instrument_program: int
    onset_threshold: float
    frame_threshold: float
    minimum_note_length_ms: float
    energy_tolerance: int
    minimum_frequency: Optional[float]
    maximum_frequency: Optional[float]
    rms_gate_db: Optional[float] = -30.0
    monophonic: bool = False
    smooth_pitch_bends: bool = True
    reset_pitch_bends: bool = True
    use_audio_velocity: bool = True
    pitch_bend_range_semitones: int = 2
    # The bundled model's stride-three note head centres each note on the middle contour bin.
    contour_bin_offset: int = CONTOURS_BINS_PER_SEMITONE // 2


DEFAULT_STEM_PROFILES: Dict[str, StemProfile] = {
    "vocals": StemProfile(
        name="vocals",
        instrument_name="Vocals",
        instrument_program=53,  # Voice Oohs
        onset_threshold=0.40,
        frame_threshold=0.24,
        minimum_note_length_ms=55.0,
        energy_tolerance=5,
        minimum_frequency=75.0,
        maximum_frequency=2400.0,
        rms_gate_db=-28.0,
        monophonic=True,
        smooth_pitch_bends=True,
        reset_pitch_bends=True,
        use_audio_velocity=True,
    ),
    "bass": StemProfile(
        name="bass",
        instrument_name="Bass",
        instrument_program=38,  # Synth Bass 1
        onset_threshold=0.36,
        frame_threshold=0.22,
        minimum_note_length_ms=55.0,
        energy_tolerance=5,
        minimum_frequency=28.0,
        maximum_frequency=350.0,
        rms_gate_db=-28.0,
        monophonic=True,
        smooth_pitch_bends=True,
        reset_pitch_bends=True,
        use_audio_velocity=True,
    ),
    "other": StemProfile(
        name="other",
        instrument_name="Other",
        instrument_program=4,  # Electric Piano 1
        onset_threshold=0.40,
        frame_threshold=0.25,
        minimum_note_length_ms=50.0,
        energy_tolerance=4,
        minimum_frequency=65.0,
        maximum_frequency=3600.0,
        rms_gate_db=-28.0,
        monophonic=False,
        smooth_pitch_bends=True,
        reset_pitch_bends=True,
        use_audio_velocity=True,
    ),
    "guitar": StemProfile(
        name="guitar",
        instrument_name="Guitar",
        instrument_program=25,  # Acoustic Guitar (steel)
        onset_threshold=0.40,
        frame_threshold=0.24,
        minimum_note_length_ms=55.0,
        energy_tolerance=6,
        minimum_frequency=75.0,
        maximum_frequency=2600.0,
        rms_gate_db=-30.0,
        monophonic=False,
        smooth_pitch_bends=True,
        reset_pitch_bends=True,
        use_audio_velocity=True,
    ),
    "piano": StemProfile(
        name="piano",
        instrument_name="Piano",
        instrument_program=0,  # Acoustic Grand Piano
        onset_threshold=0.42,
        frame_threshold=0.25,
        minimum_note_length_ms=60.0,
        energy_tolerance=6,
        minimum_frequency=27.5,
        maximum_frequency=4200.0,
        rms_gate_db=-32.0,
        monophonic=False,
        smooth_pitch_bends=False,
        reset_pitch_bends=True,
        use_audio_velocity=True,
    ),
}


@dataclass
class StemTranscriptionResult:
    """Transcription result for a single separated stem."""

    stem_name: str
    instrument: pretty_midi.Instrument
    note_events: List[infer.NoteEvent]
    model_output: Optional[Dict[str, np.ndarray]] = None
    riffs: Tuple[RiffReview, ...] = ()
    tonality: Optional[Tonality] = None
    piano_loop: Optional[PianoLoop] = None
    effect_clips: Tuple[EffectClip, ...] = ()


def resolve_demucs_device(requested_device: str = "auto") -> str:
    """Choose the best available PyTorch compute device for Demucs."""
    if requested_device != "auto":
        return requested_device
    try:
        import torch
    except ImportError:
        return "cpu"

    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def separate_stems(
    audio_path: Union[pathlib.Path, str],
    demucs_model_name: str = DEFAULT_DEMUCS_MODEL,
    device: str = "auto",
    save_stems_dir: Optional[Union[pathlib.Path, str]] = None,
    shifts: int = 1,
) -> Tuple[Dict[str, npt.NDArray[np.float32]], int]:
    """Separate an audio file into mono stem waveforms using Demucs.

    Args:
        audio_path: Input audio file path (mp3, wav, webm, flac, etc.).
        demucs_model_name: Pretrained Demucs model identifier (e.g. ``htdemucs``, ``htdemucs_6s``).
        device: Torch device (``auto``, ``mps``, ``cuda``, or ``cpu``).
        save_stems_dir: Optional directory where stereo stem WAVs will be saved.
        shifts: Number of random time shifts to average. Zero disables random offsets.

    Returns:
        Tuple of ``(stems_mono_dict, sample_rate)`` where each value is a 1-D float32 numpy array.
    """
    try:
        import torch
        from demucs.apply import apply_model
        from demucs.pretrained import get_model
    except ImportError as exc:
        raise ImportError(
            "Demucs is required for stem separation. Install it with: pip install 'basic-pitch[stems]'"
        ) from exc

    resolved_device = resolve_demucs_device(device)
    print(f"Separating stems with Demucs ({demucs_model_name}) on {resolved_device}...")
    demucs_model = get_model(demucs_model_name)
    demucs_model.to(resolved_device)
    demucs_model.eval()
    target_sr = int(demucs_model.samplerate)
    audio_channels = int(demucs_model.audio_channels)

    wav_np, _ = librosa.load(str(audio_path), sr=target_sr, mono=False)
    if wav_np.ndim == 1:
        wav_np = np.stack([wav_np] * audio_channels, axis=0)
    elif wav_np.shape[0] == 1 and audio_channels == 2:
        wav_np = np.concatenate([wav_np, wav_np], axis=0)
    elif wav_np.shape[0] > audio_channels:
        wav_np = wav_np[:audio_channels, :]

    wav_tensor = torch.from_numpy(np.ascontiguousarray(wav_np, dtype=np.float32))
    ref = wav_tensor.mean(dim=0)
    ref_mean = ref.mean()
    ref_std = ref.std()
    normalized = (wav_tensor - ref_mean) / (ref_std + 1e-8)

    with torch.no_grad():
        sources = apply_model(
            demucs_model,
            normalized.unsqueeze(0),
            device=resolved_device,
            split=True,
            shifts=shifts,
            overlap=0.25,
            progress=True,
        )[0]
    sources = sources * (ref_std + 1e-8) + ref_mean
    sources_np = sources.cpu().numpy()

    stems_mono: Dict[str, npt.NDArray[np.float32]] = {}
    out_dir: Optional[pathlib.Path] = None
    if save_stems_dir is not None:
        import soundfile as sf

        basename, _ = os.path.splitext(os.path.basename(str(audio_path)))
        out_dir = pathlib.Path(save_stems_dir) / f"{basename}_stems"
        out_dir.mkdir(parents=True, exist_ok=True)
        for source_name, stereo_stem in zip(demucs_model.sources, sources_np):
            sf.write(str(out_dir / f"{source_name}.wav"), stereo_stem.T, target_sr)

    for source_name, stereo_stem in zip(demucs_model.sources, sources_np):
        stems_mono[str(source_name)] = np.mean(stereo_stem, axis=0).astype(np.float32)

    return stems_mono, target_sr


def load_stems_from_dir(
    stems_dir: Union[pathlib.Path, str],
    sample_rate: int = AUDIO_SAMPLE_RATE,
) -> Tuple[Dict[str, npt.NDArray[np.float32]], int]:
    """Load pre-separated WAV or FLAC stems (vocals.wav, bass.wav, other.flac, drums.flac, ...) from disk."""
    directory = pathlib.Path(stems_dir)
    if not directory.is_dir():
        raise ValueError(f"Stems directory does not exist: {directory}")

    stems: Dict[str, npt.NDArray[np.float32]] = {}
    for path in sorted(p for p in directory.iterdir() if p.suffix.lower() in (".wav", ".flac")):
        stem_name = path.stem.lower()
        if stem_name in stems:
            raise ValueError(f"Two files hold the {stem_name} stem in {directory}")
        audio, _ = librosa.load(str(path), sr=sample_rate, mono=True)
        stems[stem_name] = audio.astype(np.float32)

    if not stems:
        raise ValueError(f"No .wav or .flac stem files found in {directory}")
    return stems, sample_rate


def _stem_floor(stems: Mapping[str, npt.NDArray[np.float32]], sample_rate: int, db: float) -> float:
    """Use one reference for all parts, independent of the recording's master gain."""
    reference = 0.0
    block = round(0.1 * sample_rate)
    for audio in stems.values():
        if not audio.size:
            continue
        levels = librosa.feature.rms(y=audio, frame_length=block, hop_length=block)[0]
        # A recording of isolated strikes can be silent for over 95% of its length.
        # Limit how far a single transient can raise the reference in that case.
        reference = max(reference, float(np.percentile(levels, 95)), 0.1 * float(levels.max()))
    return float(reference * 10.0 ** (db / 20.0))


def merge_stem_instruments(
    stem_results: Sequence[StemTranscriptionResult],
    midi_tempo: float,
    include_empty: bool = False,
    resolution: int = 220,
) -> pretty_midi.PrettyMIDI:
    """Combine per-stem PrettyMIDI instruments into a single multi-track Format 1 MIDI."""
    merged = pretty_midi.PrettyMIDI(initial_tempo=midi_tempo, resolution=resolution)
    order_index = {name: i for i, name in enumerate(STEM_TRACK_ORDER)}
    ordered = sorted(stem_results, key=lambda r: (order_index.get(r.stem_name, 99), r.stem_name))
    for result in ordered:
        if include_empty or len(result.instrument.notes) > 0:
            merged.instruments.append(result.instrument)
    return merged


def remove_sound_from_result(
    result: StemTranscriptionResult, sound_events: Sequence[SoundEvent]
) -> StemTranscriptionResult:
    """Remove the notes that start during detected sounds, along with their pitch bends.

    A real note that starts at the same moment as a sound is removed too.
    """

    def is_sound(start: float) -> bool:
        return any(
            event.start_time_s - SOUND_NOTE_MARGIN_S <= start < event.end_time_s + SOUND_NOTE_MARGIN_S
            for event in sound_events
        )

    old = result.instrument
    kept = [note for note in old.notes if not is_sound(note.start)]
    removed = [note for note in old.notes if is_sound(note.start)]
    instrument = pretty_midi.Instrument(program=old.program, is_drum=old.is_drum, name=old.name)
    instrument.notes = kept
    instrument.control_changes = old.control_changes
    instrument.pitch_bends = [
        bend
        for bend in old.pitch_bends
        if any(note.start <= bend.time <= note.end for note in kept)
        or not any(note.start <= bend.time <= note.end for note in removed)
    ]
    return StemTranscriptionResult(
        stem_name=result.stem_name,
        instrument=instrument,
        note_events=[event for event in result.note_events if not is_sound(event[0])],
        model_output=result.model_output,
    )


def _remove_effect_notes(result: StemTranscriptionResult, clips: Sequence[EffectClip]) -> None:
    """Remove only the short notes supported by the tagged source, preserving shared channel automation."""
    removed = {
        (start, end, pitch)
        for start, end, pitch, _, _ in result.note_events
        if any(matches_effect(c, start, end, pitch) for c in clips)
    }
    if not removed:
        return
    result.note_events = [e for e in result.note_events if (e[0], e[1], e[2]) not in removed]
    result.instrument.notes = [n for n in result.instrument.notes if (n.start, n.end, n.pitch) not in removed]
    print(f"Moved {len(removed)} note detections from {result.instrument.name} to effect tracks")


def _wheel_active(wheel: Sequence[pretty_midi.PitchBend], start: float, end: float) -> bool:
    """A new note inherits the most recent wheel setting and every subsequent bend on this channel."""
    held = next((b.pitch for b in reversed(wheel) if b.time <= start), 0)
    return bool(held or any(b.pitch and start < b.time < end for b in wheel))


def _append_notes(result: StemTranscriptionResult, additions: List[infer.NoteEvent]) -> None:
    result.note_events.extend(additions)
    result.instrument.notes.extend(infer.note_events_to_midi(additions).instruments[0].notes)
    result.instrument.notes.sort(key=lambda n: (n.start, n.pitch))


def _restore_picking(
    results: Mapping[str, StemTranscriptionResult],
    stems: Mapping[str, np.ndarray],
    rate: int,
    tempo: float,
    profile: StemProfile,
) -> None:
    guitar = results["guitar"]
    wheel = sorted(guitar.instrument.pitch_bends, key=lambda b: b.time)
    others = [n for name in ("piano", "other") if name in results for n in results[name].instrument.notes]
    additions = []
    for event in recover_picks(stems, rate, guitar.note_events, tempo):
        start, end, pitch, _, _ = event
        if _wheel_active(wheel, start, end):
            continue
        if any(n.start < end and n.end > start and (n.pitch - pitch) % 12 == 0 for n in others):
            continue
        additions.append(event)
    if not additions:
        return
    if profile.use_audio_velocity:
        parts = [stems[name] for name in ("guitar", "piano", "other") if name in stems]
        additions = infer.apply_audio_velocity(additions, np.sum(parts, axis=0), sample_rate=rate)
    _append_notes(guitar, additions)
    print(f"Recovered {len(additions)} guitar attacks supported across stems")


def _review_piano(
    result: StemTranscriptionResult,
    audio: np.ndarray,
    profile: StemProfile,
    minimum_rms: Optional[float],
    tempo: float,
    refine: bool,
) -> None:
    """Review attacks from the original, gated piano predictions, preserving all existing MIDI events."""
    if result.model_output is None:
        return
    gated = infer.apply_rms_gate(result.model_output, audio, profile.rms_gate_db, minimum_rms=minimum_rms)
    loop = review_piano_loop(
        result.note_events,
        audio,
        gated,
        tempo,
        refine=refine,
        onset_threshold=profile.onset_threshold,
        frame_threshold=profile.frame_threshold,
        minimum_note_length_ms=profile.minimum_note_length_ms,
    )
    if loop is None:
        return

    additions: List[infer.NoteEvent] = []
    checks = []
    wheel = sorted(result.instrument.pitch_bends, key=lambda b: b.time)
    for check in loop.checks:
        if check.applied:
            if _wheel_active(wheel, check.start, check.end):
                check = replace(check, applied=False)
            else:
                additions.append((check.start, check.end, check.pitch, check.onset, None))
        checks.append(check)
    result.piano_loop = replace(loop, track=result.instrument.name, checks=tuple(checks))
    if additions:
        if profile.use_audio_velocity:
            additions = infer.apply_audio_velocity(additions, audio)
        _append_notes(result, additions)
        print(f"Restored {len(additions)} locally supported attacks across {len(loop.starts)} piano loops")


def predict_multitrack(
    audio_path: Union[pathlib.Path, str],
    model_or_model_path: Union[Model, pathlib.Path, str] = ICASSP_2022_MODEL_PATH,
    demucs_model: Optional[str] = None,
    demucs_device: str = "auto",
    stems_dir: Optional[Union[pathlib.Path, str]] = None,
    save_stems_dir: Optional[Union[pathlib.Path, str]] = None,
    include_drums: bool = True,
    drum_config: DrumTranscriptionConfig = DrumTranscriptionConfig(),
    stem_profiles: Optional[Mapping[str, StemProfile]] = None,
    midi_tempo: Optional[float] = None,
    auto_tempo: bool = True,
    melodia_trick: bool = True,
    pitch_bend_range_semitones: int = 2,
    sound_labels: Sequence[str] = (),
    sound_event_model: Optional[SoundEventModel] = None,
    auto_tune_strength: Optional[float] = None,
    review_riffs: bool = False,
    refine_riffs: bool = False,
    stem_floor_db: Optional[float] = DEFAULT_STEM_FLOOR_DB,
    refine_reattacks: bool = False,
    refine_rhythm: bool = False,
    refine_picking: bool = False,
    performance: bool = False,
    on_first_pass: Optional[Callable[[pretty_midi.PrettyMIDI], None]] = None,
    on_reference: Optional[Callable[["StemReference"], None]] = None,
    on_probe: Optional[Callable[[str, Dict[str, Any]], None]] = None,
) -> Tuple[Dict[str, StemTranscriptionResult], pretty_midi.PrettyMIDI]:
    """Separate an audio mix into stems and transcribe them into a multi-track MIDI.

    Args:
        audio_path: Source audio file path.
        model_or_model_path: Loaded Basic Pitch Model or path to serialized model.
        demucs_model: Demucs model name when separating stems.
        demucs_device: Compute device for Demucs (``auto``, ``mps``, ``cuda``, ``cpu``).
        stems_dir: Optional existing directory of pre-separated ``<stem>.wav`` files to reuse.
        save_stems_dir: Optional directory where Demucs stem WAVs will be saved.
        include_drums: If True, transcribe the ``drums`` stem onto GM Channel 10.
        drum_config: Multi-band drum detector configuration.
        stem_profiles: Optional mapping overriding default per-stem Basic Pitch profiles.
        midi_tempo: Explicit tempo in BPM. Ignored if ``auto_tempo=True`` and ``midi_tempo is None``.
        auto_tempo: Detect BPM automatically from the full mix when ``midi_tempo is None``.
        melodia_trick: Whether to apply the melodia trick during melodic stem decoding.
        pitch_bend_range_semitones: Pitch wheel range in semitones for melodic stems.
        sound_labels: Find ``airhorn`` in the mix or ``whinny`` and ``telephone`` on isolated stems.
        sound_event_model: Optional loaded model for ``sound_labels``. Loaded on demand when omitted.
        auto_tune_strength: Optional pitch stabilisation for monophonic stems, from 0 (off) to 1.
        review_riffs: Group similar passages and expose discrepancies on each melodic result.
        refine_riffs: Correct short pitch errors and recover piano attacks when repeats and local audio agree.
        stem_floor_db: Minimum melodic level in dB relative to the strongest stem. None disables this floor.
        refine_reattacks: Join false retriggers inside a measured pulse on polyphonic stems.
        refine_rhythm: Check automatic tempo and merge duplicate labels on recurring composite drum hits.
        refine_picking: Recover locally supported missing attacks in repeated guitar runs.
        performance: Use six stems by default, refine rhythm and riffs, and arrange measured
            glides, bass, percussion and transitions for high-resolution General MIDI playback.
        on_first_pass: In performance mode, receive a snapshot before melodic arrangement
            with the same refined bass and drums as the final mix.
        on_reference: In performance mode, receive every separated stem with the names of the tracks
            made from it. The callback must treat the samples as read-only.
        on_probe: In performance mode, receive the name and the evidence of each study of the recording.

    Returns:
        Tuple of ``(results_by_stem, merged_multitrack_midi)``. Detected sounds are included under their label.
    """
    if stem_floor_db is not None and (not np.isfinite(stem_floor_db) or stem_floor_db > 0):
        raise ValueError("Stem floor must be a finite, non-positive dB value")
    if auto_tune_strength is None:
        auto_tune_strength = 0.45 if performance else 0.0
    if performance:
        refine_riffs = refine_reattacks = refine_rhythm = refine_picking = True
    if not 0 <= auto_tune_strength <= 1:
        raise ValueError("Tuning strength must be between 0 and 1")
    model = model_or_model_path if isinstance(model_or_model_path, Model) else Model(model_or_model_path)

    detect_tempo = midi_tempo is None and auto_tempo
    sound_labels = tuple(dict.fromkeys(sound_labels))
    isolated = [label for label in sound_labels if label in ISOLATED_CLASSES]
    mix_labels = [label for label in sound_labels if label not in ISOLATED_CLASSES]
    if detect_tempo or mix_labels or auto_tune_strength:
        mix_audio, _ = librosa.load(str(audio_path), sr=AUDIO_SAMPLE_RATE, mono=True)
    tonality = estimate_tonality(mix_audio, AUDIO_SAMPLE_RATE) if auto_tune_strength else None
    if tonality:
        print(f"Estimated key: {tonality.key or 'uncertain'}, tuning: {tonality.tuning_cents:+.1f} cents")

    results: Dict[str, StemTranscriptionResult] = {}
    sound_events: List[SoundEvent] = []
    if sound_labels and sound_event_model is None:
        sound_event_model = SoundEventModel()
    if mix_labels and sound_event_model is not None:
        # The full mix comes first because separation can split one sound across several stems.
        print(f"Listening for sounds: {', '.join(mix_labels)}...")
        sound_events = detect_sound_events(mix_audio, AUDIO_SAMPLE_RATE, sound_event_model, mix_labels)

    if midi_tempo is not None:
        resolved_tempo = float(midi_tempo)
    elif detect_tempo:
        resolved_tempo = estimate_tempo(mix_audio, AUDIO_SAMPLE_RATE)
    else:
        resolved_tempo = float(DEFAULT_MINIMUM_MIDI_TEMPO)

    if stems_dir is not None:
        stems_audio, stems_sr = load_stems_from_dir(stems_dir)
    else:
        stems_audio, stems_sr = separate_stems(
            audio_path,
            demucs_model_name=demucs_model or ("htdemucs_6s" if performance else DEFAULT_DEMUCS_MODEL),
            device=demucs_device,
            save_stems_dir=save_stems_dir,
            shifts=0 if performance else 1,
        )

    tempo_map: List[Section] = []
    if detect_tempo:
        if refine_reattacks and "drums" in stems_audio:
            resolved_tempo = check_drum_tempo(stems_audio["drums"], stems_sr, resolved_tempo)
        if refine_rhythm and "drums" in stems_audio:
            resolved_tempo = resolve_subdivision(stems_audio["drums"], stems_sr, resolved_tempo)
        if performance and "drums" in stems_audio:
            from basic_pitch.performance_drums import refine_tempo

            resolved_tempo = refine_tempo(stems_audio["drums"], stems_sr, resolved_tempo)
        if performance:
            tempo_map, evidence = study_tempo(stems_audio, stems_sr, resolved_tempo)
            resolved_tempo = float(evidence["bpm"])
            if on_probe is not None:
                on_probe("tempo", evidence)
        print(f"Detected tempo: {resolved_tempo:.1f} BPM")

    if set(sound_labels).intersection(stems_audio):
        raise ValueError("An input stem already has the name of a requested effect track")
    clips: List[EffectClip] = []
    if isolated and sound_event_model is not None:
        clips = detect_isolated_effects(stems_audio, stems_sr, isolated, sound_event_model)
        for label in isolated:
            found = tuple(c for c in clips if c.label == label)
            instrument = render_effects(label, found)
            print(f"Found {len(found)} {label} event(s) in isolated stems")
            results[label] = StemTranscriptionResult(
                stem_name=label,
                instrument=instrument,
                note_events=[(n.start, n.end, n.pitch, n.velocity / 127.0, None) for n in instrument.notes],
                effect_clips=found,
            )
    for label in mix_labels:
        events = [event for event in sound_events if event.label == label]
        if SOUND_CLASSES[label].find_repeats and SOUND_STEM in stems_audio:
            events = add_repeats_from_stem(stems_audio[SOUND_STEM], stems_sr, events)
        sound_events = [event for event in sound_events if event.label != label] + events
        print(f"Found {len(events)} {label} event(s)")
        results[label] = StemTranscriptionResult(
            stem_name=label,
            instrument=sound_events_to_instrument(events, label),
            note_events=[
                (e.start_time_s, e.end_time_s, SOUND_CLASSES[label].midi_pitches[0], e.confidence, None) for e in events
            ],
        )

    minimum_rms = _stem_floor(stems_audio, stems_sr, stem_floor_db) if stem_floor_db is not None else None
    profiles: Dict[str, StemProfile] = dict(DEFAULT_STEM_PROFILES)
    if stem_profiles:
        profiles.update(stem_profiles)

    for stem_name, stem_wave in stems_audio.items():
        if stem_name == "drums":
            if not include_drums:
                continue
            print("Transcribing drums stem (GM Channel 10)...")
            drum_inst = transcribe_drums_audio(stem_wave, sample_rate=stems_sr, config=drum_config)
            if refine_rhythm:
                removed = collapse_composite_hits(drum_inst, stem_wave, stems_sr)
                print(f"Removed {removed} duplicate labels from composite drum hits")
            drum_events: List[infer.NoteEvent] = [
                (n.start, n.end, n.pitch, n.velocity / 127.0, None) for n in drum_inst.notes
            ]
            results["drums"] = StemTranscriptionResult(
                stem_name="drums",
                instrument=drum_inst,
                note_events=drum_events,
                model_output=None,
            )
            continue

        profile = profiles.get(
            stem_name,
            StemProfile(
                name=stem_name,
                instrument_name=stem_name.capitalize(),
                instrument_program=4,
                onset_threshold=0.40,
                frame_threshold=0.25,
                minimum_note_length_ms=55.0,
                energy_tolerance=5,
                minimum_frequency=None,
                maximum_frequency=None,
            ),
        )
        print(f"Transcribing {stem_name} stem ({profile.instrument_name})...")
        model_output, stem_midi, note_events = predict_from_audio(
            stem_wave,
            sample_rate=stems_sr,
            model_or_model_path=model,
            onset_threshold=profile.onset_threshold,
            frame_threshold=profile.frame_threshold,
            minimum_note_length=profile.minimum_note_length_ms,
            minimum_frequency=profile.minimum_frequency,
            maximum_frequency=profile.maximum_frequency,
            multiple_pitch_bends=False,
            melodia_trick=melodia_trick,
            midi_tempo=resolved_tempo,
            auto_tempo=False,
            energy_tolerance=profile.energy_tolerance,
            rms_gate_db=profile.rms_gate_db,
            minimum_rms=minimum_rms,
            use_audio_velocity=profile.use_audio_velocity,
            smooth_pitch_bends=profile.smooth_pitch_bends,
            pitch_bend_range_semitones=pitch_bend_range_semitones,
            reset_pitch_bends=profile.reset_pitch_bends,
            instrument_program=profile.instrument_program,
            instrument_name=profile.instrument_name,
            monophonic=profile.monophonic,
            contour_bin_offset=profile.contour_bin_offset,
            tonality=tonality,
            auto_tune_strength=auto_tune_strength,
        )
        inst = (
            stem_midi.instruments[0]
            if stem_midi.instruments
            else pretty_midi.Instrument(program=profile.instrument_program, name=profile.instrument_name)
        )
        if refine_reattacks and not profile.monophonic:
            before = len(note_events)
            note_events = join_reattacks(
                note_events, inst, stem_wave, stems_sr, resolved_tempo, tonality.tuning_cents if tonality else 0.0
            )
            if len(note_events) < before:
                print(f"Joined {before - len(note_events)} split notes on {inst.name}")
        results[stem_name] = StemTranscriptionResult(
            stem_name=stem_name,
            instrument=inst,
            note_events=note_events,
            model_output=model_output,
        )

    for source in sorted({c.stem for c in clips}):
        _remove_effect_notes(results[source], [c for c in clips if c.stem == source])

    if sound_events and SOUND_STEM in results:
        before = len(results[SOUND_STEM].instrument.notes)
        results[SOUND_STEM] = remove_sound_from_result(results[SOUND_STEM], sound_events)
        after = len(results[SOUND_STEM].instrument.notes)
        print(f"Removed {before - after} of {before} {SOUND_STEM} notes that were detected sounds")

    for name, result in results.items():
        if name not in stems_audio or result.instrument.is_drum:
            continue
        result.tonality = tonality
        if not (review_riffs or refine_riffs):
            continue
        stem_profile = profiles.get(name)
        mono = stem_profile is not None and stem_profile.monophonic
        riffs = find_riffs(result.note_events, resolved_tempo)
        audio = None
        if refine_riffs and mono and any(len(r.starts) >= 3 for r in riffs):
            audio = stems_audio[name]
            if stems_sr != AUDIO_SAMPLE_RATE:
                audio = librosa.resample(audio, orig_sr=stems_sr, target_sr=AUDIO_SAMPLE_RATE)
        reviewed, result.riffs = review_repeats(result.note_events, riffs, result.instrument.name, mono, audio)
        if name == "piano" and stem_profile is not None and not mono:
            piano = stems_audio[name]
            if stems_sr != AUDIO_SAMPLE_RATE:
                piano = librosa.resample(piano, orig_sr=stems_sr, target_sr=AUDIO_SAMPLE_RATE)
            _review_piano(result, piano, stem_profile, minimum_rms, resolved_tempo, refine_riffs)
        if any(v.applied for group in result.riffs for v in group.variations):
            result.note_events = reviewed
            result.instrument = infer.note_events_to_midi(
                reviewed,
                midi_tempo=resolved_tempo,
                instrument_program=result.instrument.program,
                instrument_name=result.instrument.name,
                pitch_bend_range_semitones=pitch_bend_range_semitones,
                reset_pitch_bends=bool(stem_profile and stem_profile.reset_pitch_bends),
            ).instruments[0]
    if refine_picking and "guitar" in results and not profiles["guitar"].monophonic:
        _restore_picking(results, stems_audio, stems_sr, resolved_tempo, profiles["guitar"])
    resolution = 220
    if performance:
        from basic_pitch.performance import RESOLUTION, arrange
        from basic_pitch.stem_identity import identify

        resolution = RESOLUTION
        content = identify({k: v for k, v in stems_audio.items() if k in results}, stems_sr, sound_event_model)
        if content.sung is False:
            print("No clear singing in the vocal stem. Its notes will not be played by a voice")
        protected = {clip.stem for clip in clips}
        # The loop review already verified individual piano attacks across repeats.
        if "piano" in results and results["piano"].piano_loop is not None:
            protected.add("piano")
        if sound_events:
            protected.add(SOUND_STEM)
        routes: Dict[str, Dict[str, Dict[str, pretty_midi.Instrument]]] = {}
        changes = arrange(
            {name: result.instrument for name, result in results.items()},
            stems_audio,
            stems_sr,
            resolved_tempo,
            protected,
            tune_strength=auto_tune_strength,
            routes=routes,
            content=content,
        )
        # Both renders share one inference, tempo, rhythm section and sound detections.
        first = {
            name: replace(part, instrument=changes[name]) if name in ("bass", "drums") and name in changes else part
            for name, part in results.items()
        }
        if on_first_pass is not None:
            rough = merge_stem_instruments(list(first.values()), resolved_tempo, resolution=resolution)
            if len(tempo_map) > 1:
                set_tempo_map(rough, tempo_map)
            on_first_pass(deepcopy(rough))
        if on_reference is not None:
            for reference in _references(stems_audio, stems_sr, first, changes, routes):
                on_reference(
                    replace(
                        reference,
                        sung=content.sung if reference.stem == "vocals" else None,
                        passages=tuple(content.passages.get(reference.stem, ())),
                    )
                )
        for name, part in changes.items():
            result = results.get(name, StemTranscriptionResult(name, part, [], tonality=tonality))
            results[name] = replay_result(result, part, resolved_tempo)
            print(f"Performance: {part.name} ({len(results[name].note_events)} notes)")
    merged_midi = merge_stem_instruments(list(results.values()), midi_tempo=resolved_tempo, resolution=resolution)
    if len(tempo_map) > 1:
        set_tempo_map(merged_midi, tempo_map)
    return results, merged_midi


def _references(
    stems: Mapping[str, npt.NDArray[np.float32]],
    rate: int,
    first: Mapping[str, StemTranscriptionResult],
    changes: Mapping[str, pretty_midi.Instrument],
    routes: Mapping[str, Mapping[str, Mapping[str, pretty_midi.Instrument]]],
) -> List["StemReference"]:
    """Record which stem each track came from, including effects and parts split between instruments."""
    from basic_pitch.performance import source_stems
    from basic_pitch.performance_stems import assign_stems

    before = {name: result.instrument for name, result in first.items()}
    sources: Dict[str, Tuple[str, ...]] = {}
    for name in (*before, *changes):
        if name in stems:
            sources[name] = (name,)
        elif name in changes:
            sources[name] = source_stems(name)
        else:
            # A detected sound comes from its isolated clips, or from the stem it was found in.
            sources[name] = tuple(dict.fromkeys(clip.stem for clip in first[name].effect_clips)) or (SOUND_STEM,)
    return assign_stems(stems, rate, before, {**before, **changes}, sources, routes)


def replay_result(result: StemTranscriptionResult, part: pretty_midi.Instrument, bpm: float) -> StemTranscriptionResult:
    """Describe the played gestures without applying a second pitch correction.

    An earlier review described the notes before they were split, renamed or moved.
    """
    from basic_pitch.performance import performance_events

    notes = performance_events(part)
    riffs = result.riffs
    if not part.is_drum:
        monophonic = result.stem_name in ("lead", "bass", "vocals")
        _, riffs = review_repeats(notes, find_riffs(notes, bpm), part.name, monophonic)
    return replace(result, instrument=part, note_events=notes, riffs=riffs)


def riff_report(results: Mapping[str, StemTranscriptionResult], midi: pretty_midi.PrettyMIDI) -> Dict[str, Any]:
    groups = [asdict(group) for result in results.values() for group in result.riffs]
    report: Dict[str, Any] = dict(riffs=groups, bpm=song_bpm(midi))
    piano = results.get("piano")
    if piano is not None and piano.piano_loop is not None:
        report["piano_loop"] = asdict(piano.piano_loop)
    tuning = next((r.tonality for r in results.values() if r.tonality), None)
    if tuning:
        report.update(key=tuning.key, tuning_cents=tuning.tuning_cents)
    return report


def _detected_sounds(results: Mapping[str, StemTranscriptionResult], labels: Sequence[str]) -> List[SoundEvent]:
    detected = [
        SoundEvent(c.start, c.end, c.label, c.confidence) for result in results.values() for c in result.effect_clips
    ]
    detected.extend(
        SoundEvent(start, end, label, confidence)
        for label in labels
        if label not in ISOLATED_CLASSES
        for start, end, _, confidence, _ in results[label].note_events
    )
    return sorted(detected)


def predict_multitrack_and_save(
    audio_path_list: Sequence[Union[pathlib.Path, str]],
    output_directory: Union[pathlib.Path, str],
    save_midi: bool,
    sonify_midi: bool,
    save_notes: bool,
    model_or_model_path: Union[Model, str, pathlib.Path],
    demucs_model: Optional[str] = None,
    demucs_device: str = "auto",
    stems_dir: Optional[Union[pathlib.Path, str]] = None,
    save_stems: bool = False,
    save_stem_midis: bool = False,
    include_drums: bool = True,
    midi_tempo: Optional[float] = None,
    auto_tempo: bool = True,
    melodia_trick: bool = True,
    sonification_samplerate: int = DEFAULT_SONIFICATION_SAMPLERATE,
    pitch_bend_range_semitones: int = 2,
    overwrite: bool = False,
    sound_labels: Sequence[str] = (),
    auto_tune_strength: Optional[float] = None,
    review_riffs: bool = False,
    refine_riffs: bool = False,
    stem_floor_db: Optional[float] = DEFAULT_STEM_FLOOR_DB,
    refine_reattacks: bool = False,
    refine_rhythm: bool = False,
    refine_picking: bool = False,
    save_effect_samples: bool = False,
    performance: bool = False,
    render_mp3: bool = False,
    performance_package: bool = False,
    corrections: bool = True,
    match_sounds: bool = True,
    source_sounds: bool = False,
    render_style: str = "default",
    bank_free: bool = False,
) -> None:
    """Save transcriptions. performance_package bundles an A/B review and implies performance and MP3.

    With corrections, the package keeps small timing and pitch edits that bring playback closer to
    the recording. A tuning strength of zero leaves pitches alone. With match_sounds, it plays the
    voice and drums with the General MIDI sounds closest to their stems. source_sounds adds a local
    folder of instruments made from this recording, which stays out of the ZIP. bank_free adds a
    local folder with new drums and bass for any General MIDI player, and with a synth version of
    every part. The rock render style also tries other guitar and bass sounds for the same notes.
    """
    if source_sounds and not performance_package:
        raise ValueError("Source sounds require a performance package")
    if bank_free and not performance_package:
        raise ValueError("A version without a soundfont requires a performance package")
    if render_style != "default" and not (performance_package and corrections):
        raise ValueError("A render style requires a performance package with corrections")
    out_dir = pathlib.Path(output_directory)
    if performance_package:
        from basic_pitch.performance_package import check_destinations, save_package

        performance = render_mp3 = True
        check_destinations(audio_path_list, out_dir, overwrite)
    if render_mp3 and not performance:
        raise ValueError("MP3 playback requires performance mode")
    if performance and (sonify_midi or render_mp3):
        from basic_pitch.performance_render import check_renderer, render_performance

        check_renderer(render_mp3)
    sound_labels = tuple(dict.fromkeys(sound_labels))
    if save_effect_samples and not set(sound_labels).intersection(ISOLATED_CLASSES):
        raise ValueError("Sample export requires telephone or whinny detection")
    model = model_or_model_path if isinstance(model_or_model_path, Model) else Model(model_or_model_path)
    sound_event_model = SoundEventModel() if sound_labels else None

    for audio_path in audio_path_list:
        print("")
        basename, _ = os.path.splitext(os.path.basename(str(audio_path)))
        review_path = out_dir / f"{basename}_riffs.json"
        mp3_path = out_dir / f"{basename}_basic_pitch.mp3" if render_mp3 else None
        if not performance_package and mp3_path is not None and mp3_path.exists() and not overwrite:
            raise FileExistsError(f"Performance preview already exists: {mp3_path}")
        sample_dir = out_dir / f"{basename}_effects"
        if save_effect_samples and sample_dir.exists():
            raise FileExistsError(f"Effect bank already exists: {sample_dir}")
        if not performance_package and (review_riffs or refine_riffs) and review_path.exists() and not overwrite:
            raise IOError(f"  🚨 {review_path} already exists and would be overwritten.")
        first_pass: List[pretty_midi.PrettyMIDI] = []
        references: List["StemReference"] = []
        studies: Dict[str, Dict[str, Any]] = {}
        # The mixer plays the separated stems in stereo, so keep their files until the package is done.
        scratch = tempfile.TemporaryDirectory() if performance_package and not (stems_dir or save_stems) else None
        stems_out = pathlib.Path(scratch.name) if scratch else out_dir if save_stems else None
        stem_results, merged_midi = predict_multitrack(
            pathlib.Path(audio_path),
            model_or_model_path=model,
            demucs_model=demucs_model,
            demucs_device=demucs_device,
            stems_dir=stems_dir,
            save_stems_dir=stems_out,
            include_drums=include_drums,
            midi_tempo=midi_tempo,
            auto_tempo=auto_tempo,
            melodia_trick=melodia_trick,
            pitch_bend_range_semitones=pitch_bend_range_semitones,
            sound_labels=sound_labels,
            sound_event_model=sound_event_model,
            auto_tune_strength=auto_tune_strength,
            review_riffs=review_riffs,
            refine_riffs=refine_riffs,
            stem_floor_db=stem_floor_db,
            refine_reattacks=refine_reattacks,
            refine_rhythm=refine_rhythm,
            refine_picking=refine_picking,
            performance=performance,
            on_first_pass=first_pass.append if performance_package else None,
            on_reference=references.append if performance_package else None,
            on_probe=studies.__setitem__ if performance_package else None,
        )

        if save_midi and not performance_package:
            midi_path = build_output_path(audio_path, out_dir, OutputExtensions.MIDI, overwrite=overwrite)
            try:
                for problem in write_midi(merged_midi, midi_path)["problems"]:
                    print(f"Check {midi_path.name}. {problem}")
                file_saved_confirmation(OutputExtensions.MIDI.name, midi_path)
            except Exception as e:
                failed_to_save(OutputExtensions.MIDI.name, midi_path)
                raise e

        if save_effect_samples:
            clips = [clip for result in stem_results.values() for clip in result.effect_clips]
            if clips:
                export_effect_samples(sample_dir, clips, song_bpm(merged_midi))
                print(f"Saved {len(clips)} effect samples to {sample_dir}")

        if performance_package:
            save_package(
                pathlib.Path(audio_path),
                out_dir,
                first_pass[0],
                merged_midi,
                stem_results,
                riff_report(stem_results, merged_midi),
                sonification_samplerate,
                sonify_midi,
                overwrite,
                _detected_sounds(stem_results, sound_labels) if sound_labels else None,
                references=references,
                corrections=corrections,
                allow_pitch=auto_tune_strength != 0,
                match_sounds=match_sounds,
                source_sounds=source_sounds,
                style=render_style,
                stems_dir=pathlib.Path(stems_dir) if stems_dir else (stems_out or out_dir) / f"{basename}_stems",
                studies=studies,
                bank_free=bank_free,
            )
            if scratch is not None:
                scratch.cleanup()
            continue

        if review_riffs or refine_riffs:
            review = riff_report(stem_results, merged_midi)
            review_path.write_text(json.dumps(review, indent=2) + "\n", encoding="utf-8")
            print(f"Saved {len(review['riffs'])} repeated phrases to {review_path}")

        if save_stem_midis:
            for stem_name, result in stem_results.items():
                if not result.instrument.notes:
                    continue
                stem_midi_path = out_dir / f"{basename}_{stem_name}_basic_pitch.mid"
                if stem_midi_path.exists() and not overwrite:
                    raise IOError(f"  🚨 {stem_midi_path} already exists and would be overwritten.")
                single_midi = copy(merged_midi)
                single_midi.instruments = [result.instrument]
                write_midi(single_midi, stem_midi_path)
                file_saved_confirmation(OutputExtensions.MIDI.name, stem_midi_path)

        if performance and (sonify_midi or render_mp3):
            wav_path = (
                build_output_path(audio_path, out_dir, OutputExtensions.MIDI_SONIFICATION, overwrite=overwrite)
                if sonify_midi
                else None
            )
            render_performance(merged_midi, sonification_samplerate, wav=wav_path, mp3=mp3_path)
            for path in (wav_path, mp3_path):
                if path is not None:
                    file_saved_confirmation(OutputExtensions.MIDI_SONIFICATION.name, path)
        elif sonify_midi:
            midi_sonify_path = build_output_path(
                audio_path, out_dir, OutputExtensions.MIDI_SONIFICATION, overwrite=overwrite
            )
            try:
                infer.sonify_midi(merged_midi, midi_sonify_path, sr=sonification_samplerate)
                file_saved_confirmation(OutputExtensions.MIDI_SONIFICATION.name, midi_sonify_path)
            except Exception as e:
                failed_to_save(OutputExtensions.MIDI_SONIFICATION.name, midi_sonify_path)
                raise e

        if save_notes:
            all_events: List[infer.NoteEvent] = []
            for result in stem_results.values():
                all_events.extend(result.note_events)
            all_events.sort(key=lambda e: (e[0], e[2]))
            note_events_path = build_output_path(audio_path, out_dir, OutputExtensions.NOTE_EVENTS, overwrite=overwrite)
            try:
                save_note_events(all_events, note_events_path)
                file_saved_confirmation(OutputExtensions.NOTE_EVENTS.name, note_events_path)
            except Exception as e:
                failed_to_save(OutputExtensions.NOTE_EVENTS.name, note_events_path)
                raise e

            if sound_labels:
                sound_events_path = out_dir / f"{basename}_sound_events.csv"
                if sound_events_path.exists() and not overwrite:
                    raise IOError(f"  🚨 {sound_events_path} already exists and would be overwritten.")
                save_sound_events(_detected_sounds(stem_results, sound_labels), sound_events_path)
                file_saved_confirmation(OutputExtensions.NOTE_EVENTS.name, sound_events_path)
