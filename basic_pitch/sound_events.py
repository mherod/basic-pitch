#!/usr/bin/env python
# encoding: utf-8
#
# Copyright 2026 Spotify AB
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
"""Detection of particular sounds, such as airhorns, as labelled and timed events.

The pitch model says which notes are sounding but not what made them. This module runs an
audio tagging model beside it and turns its per-frame class scores into events.
"""

import csv
import hashlib
import pathlib
import urllib.request
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple, Union

import librosa
import numpy as np
import numpy.typing as npt
import pretty_midi
import scipy.signal

# YAMNet, an AudioSet tagging model that takes a mono waveform. It is downloaded on first use.
MODEL_URL = "https://huggingface.co/audiomagic/yamnet-onnx/resolve/main/yamnet.onnx"
MODEL_SHA256 = "d3835ffbbd4a1bb3e777f0ca217b5007907f5171dd5d17c4236b95b2af8f908e"
MODEL_CACHE_PATH = pathlib.Path.home() / ".cache" / "basic_pitch" / "yamnet.onnx"
MODEL_SAMPLE_RATE = 16000
MODEL_N_CLASSES = 521

# Timing of the tagging model's frames: frame i covers [i * HOP, i * HOP + WINDOW] seconds.
FRAME_HOP_S = 0.48
FRAME_WINDOW_S = 0.96

# Repeats of a sampled sound are found by matching the attack of one clear example against the rest of the audio.
# A wrong example would be copied many times over, so only a very confident detection is used as one.
REPEAT_MIN_CONFIDENCE = 0.8
REPEAT_MIN_SIMILARITY = 0.7
REPEAT_MIN_SPACING_S = 0.07
ATTACK_LENGTH_S = 0.06
ATTACK_SEARCH_S = 0.6
ATTACK_RISE_S = 0.03
TONE_MIN_SIMILARITY = 0.5
MATCH_SAMPLE_RATE = 22050
MATCH_HOP = 128
MATCH_BINS_PER_OCTAVE = 48
MAX_GLIDE_BINS = 40

# A separated stem can reveal repeats that other instruments hide in the full mix. It is only trusted if it contains
# nearly all of the repeats already found there. Its matches should be clean, so they must also be closer.
STEM_MIN_EVENTS = 5
STEM_MIN_SHARE = 0.8
STEM_MIN_SIMILARITY = 0.75

MIDI_VELOCITY = 110
MIDI_BEND_RANGE_SEMITONES = 12
MIDI_BEND_STEP_S = 0.01
MIDI_BEND_MAX = 8191
MIDI_EXPRESSION = 11
MIDI_FADE_S = 0.04


class SoundClass(NamedTuple):
    """How to detect one kind of sound and write it to MIDI.

    Attributes:
        class_index: Index of the sound in the tagging model's output.
        threshold: Minimum score, between 0 and 1, for a frame to count as this sound.
        max_gap_s: Detections separated by no more than this are joined into one event.
        find_repeats: Whether to look for repeats of the clearest detection. This suits sounds that are usually
            samples, and finds quick stabs that are too short for the tagging model.
        midi_program: General MIDI program for the sound's track.
        midi_pitches: Notes played together for each event. They imitate the sound and are not estimated from the audio.
        midi_slide_semitones: How far above those notes the sound starts.
        midi_slide_decay_s: Time constant of the slide down to them.
        midi_max_note_s: Longest note to write, which keeps the sound punchy. Events keep their real length.
    """

    class_index: int
    threshold: float
    max_gap_s: float
    find_repeats: bool
    midi_program: int
    midi_pitches: Tuple[int, ...]
    midi_slide_semitones: float
    midi_slide_decay_s: float
    midi_max_note_s: float


# To support another sound, add its AudioSet class index and a threshold measured on real recordings.
# The airhorn threshold is provisional: it has not been measured yet.
SOUND_CLASSES: Dict[str, SoundClass] = {
    "airhorn": SoundClass(
        class_index=312,
        threshold=0.3,
        max_gap_s=0.48,
        find_repeats=True,
        # General MIDI has no airhorn. Synth Brass 1 in octaves, with the fast slide measured from a real one, is close.
        midi_program=62,
        midi_pitches=(62, 74),
        midi_slide_semitones=7.5,
        midi_slide_decay_s=0.09,
        midi_max_note_s=0.5,
    ),
}


class SoundEvent(NamedTuple):
    """One sound. Confidence is the model's score, or for a repeat its similarity to the clearest detection."""

    start_time_s: float
    end_time_s: float
    label: str
    confidence: float


def fetch_model(cache_path: pathlib.Path = MODEL_CACHE_PATH) -> pathlib.Path:
    """Return the path to the tagging model, downloading and checking it if it is not cached.

    Args:
        cache_path: Where the model is kept.

    Raises:
        ValueError: If the download is not the expected file.
    """
    if cache_path.exists():
        return cache_path

    print(f"Downloading the sound event model to {cache_path}...")
    with urllib.request.urlopen(MODEL_URL, timeout=60) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != MODEL_SHA256:
        raise ValueError(f"The sound event model downloaded from {MODEL_URL} does not match its expected checksum.")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    # Rename into place so an interrupted write never leaves a broken model in the cache.
    partial_path = cache_path.with_suffix(".partial")
    partial_path.write_bytes(data)
    partial_path.replace(cache_path)
    return cache_path


class SoundEventModel:
    """An audio tagging model that scores every AudioSet class about twice a second."""

    def __init__(self, model_path: Optional[Union[pathlib.Path, str]] = None):
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ImportError(
                "onnxruntime is required to detect sound events. Install it with: pip install 'basic-pitch[onnx]'"
            ) from exc
        path = model_path if model_path is not None else fetch_model()
        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])

    def predict(self, audio: npt.NDArray[np.float32], sample_rate: int) -> npt.NDArray[np.float32]:
        """Score a mono waveform.

        Args:
            audio: Mono audio waveform.
            sample_rate: Sample rate of audio.

        Returns:
            array (n_frames, n_classes) of scores between 0 and 1.
        """
        waveform = np.asarray(audio, dtype=np.float32)
        if waveform.size == 0:
            return np.zeros((0, MODEL_N_CLASSES), dtype=np.float32)
        if sample_rate != MODEL_SAMPLE_RATE:
            waveform = librosa.resample(waveform, orig_sr=sample_rate, target_sr=MODEL_SAMPLE_RATE)
        input_name = self.session.get_inputs()[0].name
        return np.asarray(self.session.run(None, {input_name: waveform})[0], dtype=np.float32)


def detect_sound_events(
    audio: npt.NDArray[np.float32],
    sample_rate: int,
    model: SoundEventModel,
    labels: Sequence[str] = ("airhorn",),
) -> List[SoundEvent]:
    """Find particular sounds in a mono waveform, such as a full mix or a separated stem.

    Args:
        audio: Mono audio waveform.
        sample_rate: Sample rate of audio.
        model: A loaded SoundEventModel.
        labels: Which sounds to look for. Each must be a key of SOUND_CLASSES.

    Raises:
        ValueError: If a label is not supported.

    Returns:
        Events for every requested sound, in time order.
    """
    unknown = [label for label in labels if label not in SOUND_CLASSES]
    if unknown:
        raise ValueError(f"Unknown sounds: {', '.join(unknown)}. Choose from: {', '.join(SOUND_CLASSES)}.")

    scores = model.predict(audio, sample_rate)
    duration_s = len(audio) / sample_rate
    events: List[SoundEvent] = []
    for label in labels:
        found = scores_to_events(scores, duration_s, label, SOUND_CLASSES[label])
        events.extend(add_repeats(audio, sample_rate, found) if SOUND_CLASSES[label].find_repeats else found)
    return sorted(events)


def add_repeats(
    audio: npt.NDArray[np.float32],
    sample_rate: int,
    sound_events: Sequence[SoundEvent],
    min_similarity: float = REPEAT_MIN_SIMILARITY,
) -> List[SoundEvent]:
    """Use the most confident event as an example, correct its start time, and add every repeat of it.

    Args:
        audio: Mono audio waveform.
        sample_rate: Sample rate of audio.
        sound_events: Detections of one kind of sound.
        min_similarity: How closely a repeat must match the example, up to 1.

    Returns:
        Events in time order. They are returned unchanged if none is confident enough to use as an example.
    """
    example = max(sound_events, key=lambda event: event.confidence, default=None)
    if example is None or example.confidence < REPEAT_MIN_CONFIDENCE:
        return list(sound_events)

    waveform = np.asarray(audio, dtype=np.float32)
    if sample_rate != MATCH_SAMPLE_RATE:
        waveform = librosa.resample(waveform, orig_sr=sample_rate, target_sr=MATCH_SAMPLE_RATE)
    # Fine pitch bins, so that a gliding pitch and its harmonics make a distinctive picture.
    magnitude = np.abs(
        librosa.cqt(
            waveform,
            sr=MATCH_SAMPLE_RATE,
            hop_length=MATCH_HOP,
            fmin=librosa.note_to_hz("C4"),
            n_bins=4 * MATCH_BINS_PER_OCTAVE,
            bins_per_octave=MATCH_BINS_PER_OCTAVE,
            filter_scale=0.35,
        )
    )
    spectrogram = np.log1p(200 * magnitude / max(float(np.percentile(magnitude, 99.5)), 1e-6))
    frame_rate = MATCH_SAMPLE_RATE / MATCH_HOP

    example_frame = _example_start(spectrogram, example, frame_rate)
    if example_frame is None:
        return list(sound_events)
    attack = spectrogram[:, example_frame : example_frame + int(ATTACK_LENGTH_S * frame_rate)]

    similarity = _similarity(spectrogram, attack)
    peaks, _ = scipy.signal.find_peaks(
        similarity, height=min_similarity, distance=max(1, int(REPEAT_MIN_SPACING_S * frame_rate))
    )
    peaks = peaks[np.abs(peaks - example_frame) >= attack.shape[1]]
    starts = np.sort(np.append(peaks, example_frame))

    repeats = []
    for i, start in enumerate(starts):
        limit = int(starts[i + 1]) if i + 1 < len(starts) else spectrogram.shape[1]
        if start == example_frame:
            end_s, confidence = min(example.end_time_s, limit / frame_rate), example.confidence
        else:
            end_s = _repeat_end(spectrogram, example_frame, int(start), limit, attack.shape[1]) / frame_rate
            confidence = min(1.0, float(similarity[start]))
        repeats.append(SoundEvent(float(start / frame_rate), float(end_s), example.label, confidence))

    # The matched times are more precise, so they replace any coarse detection of the same sound.
    others = [
        event
        for event in sound_events
        if event is not example
        and not any(r.start_time_s < event.end_time_s and event.start_time_s < r.end_time_s for r in repeats)
    ]
    return sorted(repeats + others)


def add_repeats_from_stem(
    stem_audio: npt.NDArray[np.float32], sample_rate: int, sound_events: Sequence[SoundEvent]
) -> List[SoundEvent]:
    """Add repeats that other instruments hide in the full mix but a separated stem reveals.

    Args:
        stem_audio: Mono waveform of the stem that may contain the sound.
        sample_rate: Sample rate of stem_audio.
        sound_events: Events of one kind of sound, found in the full mix.

    Returns:
        Events in time order. They are returned unchanged if the stem does not clearly contain the sound.
    """
    if len(sound_events) < STEM_MIN_EVENTS:
        return list(sound_events)
    example = max(sound_events, key=lambda event: event.confidence)
    in_stem = add_repeats(stem_audio, sample_rate, [example], STEM_MIN_SIMILARITY)

    mix_starts = np.array([event.start_time_s for event in sound_events])
    stem_starts = np.array([event.start_time_s for event in in_stem])
    apart = np.abs(mix_starts[:, np.newaxis] - stem_starts[np.newaxis, :])
    if np.mean(apart.min(axis=1) < REPEAT_MIN_SPACING_S) < STEM_MIN_SHARE:
        return list(sound_events)

    hidden = [event for event, gap in zip(in_stem, apart.min(axis=0)) if gap >= REPEAT_MIN_SPACING_S]
    events = sorted([*sound_events, *hidden])
    # An event found in the mix may have been running on through one that was hidden.
    return [
        event._replace(end_time_s=min(event.end_time_s, following.start_time_s))
        for event, following in zip(events, events[1:])
    ] + events[-1:]


def _example_start(spectrogram: npt.NDArray[np.float32], example: SoundEvent, frame_rate: float) -> Optional[int]:
    """Find the frame where an event really starts, or None if it has no clear start.

    The event's steady middle is followed backwards for as long as the same tone is heard at any nearby pitch, because
    an airhorn slides into its final pitch. Looking only for the biggest change nearby would often find a drum hit.
    """
    start, end = int(example.start_time_s * frame_rate), int(example.end_time_s * frame_rate)
    quarter = (end - start) // 4
    steady = np.median(spectrogram[:, start + quarter : max(end - quarter, start + quarter + 1)], axis=1)
    if steady.max() - steady.min() < 1e-6:
        return None

    earliest = max(0, start - int(ATTACK_SEARCH_S * frame_rate))
    columns = spectrogram[:, earliest : start + 2 * quarter]
    if columns.shape[1] == 0:
        return None
    alike = np.full(columns.shape[1], -1.0)
    for shift in range(-MAX_GLIDE_BINS, MAX_GLIDE_BINS + 1):
        tone = steady[max(0, -shift) : len(steady) - max(0, shift)]
        shifted = columns[max(0, shift) : len(steady) - max(0, -shift)]
        alike = np.maximum(alike, _column_correlation(shifted, tone))
    unlike = np.flatnonzero(scipy.signal.medfilt(alike, 5) < TONE_MIN_SIMILARITY)
    tone_start = earliest + (int(unlike[-1]) + 1 if unlike.size else 0)

    # The tone is recognisable just after it begins, so step back to the biggest rise beside it.
    first = max(0, tone_start - int(ATTACK_RISE_S * frame_rate))
    rise = np.maximum(0, np.diff(spectrogram[:, first : tone_start + 2], axis=1)).sum(axis=0)
    return first + int(rise.argmax()) if rise.size and rise.max() > 0 else None


def _column_correlation(columns: npt.NDArray[np.float32], tone: npt.NDArray[np.float32]) -> npt.NDArray[np.float64]:
    """Correlate every column with one tone. Results are between -1 and 1."""
    centred = (tone - tone.mean())[:, np.newaxis]
    centred_columns = columns - columns.mean(axis=0)
    norms = np.linalg.norm(centred) * np.linalg.norm(centred_columns, axis=0)
    return np.asarray((centred_columns * centred).sum(axis=0) / np.maximum(norms, 1e-6), dtype=np.float64)


def _similarity(spectrogram: npt.NDArray[np.float32], pattern: npt.NDArray[np.float32]) -> npt.NDArray[np.float64]:
    """Correlate a pattern with every position in a spectrogram. Results are between -1 and 1."""
    centred = pattern - pattern.mean()
    pattern_norm = np.linalg.norm(centred)
    products = scipy.signal.correlate(spectrogram, centred, mode="valid")[0]
    window = np.ones(pattern.shape[1])
    sums = np.convolve(spectrogram.sum(axis=0), window, mode="valid")
    squares = np.convolve((spectrogram**2).sum(axis=0), window, mode="valid")
    norms = np.sqrt(np.maximum(squares - sums**2 / pattern.size, 0))
    # The floor stops near-silence from matching by chance.
    return np.asarray(products / (pattern_norm * np.maximum(norms, 0.1 * pattern_norm)), dtype=np.float64)


def _repeat_end(
    spectrogram: npt.NDArray[np.float32], example_frame: int, start: int, limit: int, attack_frames: int
) -> int:
    """Follow a repeat for as long as it keeps sounding like the example, up to a frame limit."""
    length = min(limit - start, spectrogram.shape[1] - example_frame)
    for offset in range(attack_frames, length):
        column = spectrogram[:, start + offset : start + offset + 1]
        if _column_correlation(column, spectrogram[:, example_frame + offset])[0] < TONE_MIN_SIMILARITY:
            return start + offset
    return start + length


def scores_to_events(
    scores: npt.NDArray[np.float32],
    audio_duration_s: float,
    label: str,
    sound_class: SoundClass,
) -> List[SoundEvent]:
    """Convert per-frame class scores into events for one kind of sound.

    Frames overlap by half, so each one is taken to describe the middle half of its window. The first
    and last frames also cover the start and end of the audio.

    Args:
        scores: array (n_frames, n_classes) of scores between 0 and 1.
        audio_duration_s: Length of the audio, used to stop events running past its end.
        label: Name to give the events.
        sound_class: How to detect the sound.

    Returns:
        Events in time order. Confidence is the highest frame score within the event.
    """
    frame_scores = scores[:, sound_class.class_index]
    n_frames = len(frame_scores)
    margin = (FRAME_WINDOW_S - FRAME_HOP_S) / 2

    events: List[SoundEvent] = []
    for i in np.flatnonzero(frame_scores >= sound_class.threshold):
        start = 0.0 if i == 0 else i * FRAME_HOP_S + margin
        end = audio_duration_s if i == n_frames - 1 else (i + 1) * FRAME_HOP_S + margin
        end = min(end, audio_duration_s)
        if start >= end:
            continue
        confidence = float(frame_scores[i])
        # The small tolerance keeps rounding from splitting frames that touch.
        if events and start - events[-1].end_time_s <= sound_class.max_gap_s + 1e-6:
            previous = events[-1]
            events[-1] = previous._replace(end_time_s=end, confidence=max(previous.confidence, confidence))
        else:
            events.append(SoundEvent(start, end, label, confidence))
    return events


def sound_events_to_instrument(sound_events: Sequence[SoundEvent], label: str) -> pretty_midi.Instrument:
    """Write one kind of sound to a named MIDI track, as short hits that slide down in pitch.

    Args:
        sound_events: Events to write. Events with other labels are ignored.
        label: The sound to write. Must be a key of SOUND_CLASSES.
    """
    sound_class = SOUND_CLASSES[label]
    instrument = pretty_midi.Instrument(program=sound_class.midi_program, name=label.capitalize())
    # Widen the pitch wheel's range. Messages at the same tick are sorted by number when the file is written, which
    # would put the range (6) before the messages that select it (100 and 101), so each step has its own time.
    instrument.control_changes.extend(
        pretty_midi.ControlChange(number, value, time)
        for number, value, time in [
            (101, 0, 0.0),
            (100, 0, 0.0),
            (6, MIDI_BEND_RANGE_SEMITONES, 0.01),
            (38, 0, 0.01),
            (101, 127, 0.02),
            (100, 127, 0.02),
        ]
    )
    for event in sound_events:
        if event.label != label:
            continue
        length = min(event.end_time_s - event.start_time_s, sound_class.midi_max_note_s)
        for pitch in sound_class.midi_pitches:
            instrument.notes.append(
                pretty_midi.Note(MIDI_VELOCITY, pitch, event.start_time_s, event.start_time_s + length)
            )
        for offset in np.arange(0, length, MIDI_BEND_STEP_S):
            semitones = sound_class.midi_slide_semitones * np.exp(-offset / sound_class.midi_slide_decay_s)
            bend = int(round(MIDI_BEND_MAX * semitones / MIDI_BEND_RANGE_SEMITONES))
            instrument.pitch_bends.append(pretty_midi.PitchBend(bend, event.start_time_s + float(offset)))
        # Instruments ring on after a note ends, which blurs quick hits together, so each one is faded to silence.
        fade = min(MIDI_FADE_S, length / 2)
        for step in np.linspace(0, 1, 5):
            time = event.start_time_s + length - fade * (1 - float(step))
            instrument.control_changes.append(
                pretty_midi.ControlChange(MIDI_EXPRESSION, int(round(127 * (1 - step))), time)
            )
        instrument.control_changes.append(pretty_midi.ControlChange(MIDI_EXPRESSION, 127, event.start_time_s))
    return instrument


def save_sound_events(sound_events: Sequence[SoundEvent], save_path: Union[pathlib.Path, str]) -> None:
    """Save sound events to a csv file.

    Args:
        sound_events: The events to save.
        save_path: The location we're saving them to.
    """
    with open(save_path, "w", newline="") as fhandle:
        writer = csv.writer(fhandle)
        writer.writerow(SoundEvent._fields)
        for event in sound_events:
            writer.writerow(
                [f"{event.start_time_s:.3f}", f"{event.end_time_s:.3f}", event.label, f"{event.confidence:.3f}"]
            )
