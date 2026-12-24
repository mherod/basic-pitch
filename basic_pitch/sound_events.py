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
import pathlib
from typing import Dict, List, NamedTuple, Sequence, Union

import numpy as np
import numpy.typing as npt

# Timing of the tagging model's frames: frame i covers [i * HOP, i * HOP + WINDOW] seconds.
FRAME_HOP_S = 0.48
FRAME_WINDOW_S = 0.96


class SoundClass(NamedTuple):
    """How to detect one kind of sound.

    Attributes:
        class_index: Index of the sound in the tagging model's output.
        threshold: Minimum score, between 0 and 1, for a frame to count as this sound.
        max_gap_s: Detections separated by no more than this are joined into one event.
    """

    class_index: int
    threshold: float
    max_gap_s: float


# To support another sound, add its AudioSet class index and a threshold measured on real recordings.
# The airhorn threshold is provisional: it has not been measured yet.
SOUND_CLASSES: Dict[str, SoundClass] = {
    "airhorn": SoundClass(class_index=312, threshold=0.3, max_gap_s=0.48),
}


class SoundEvent(NamedTuple):
    start_time_s: float
    end_time_s: float
    label: str
    confidence: float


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
