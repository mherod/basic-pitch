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

import io
import pathlib
from typing import Any, Dict, List, Tuple

import numpy as np
import numpy.typing as npt
import pytest

from basic_pitch import sound_events
from basic_pitch.sound_events import SOUND_CLASSES, SoundEvent, SoundEventModel

AIRHORN = SOUND_CLASSES["airhorn"]
N_FRAMES = 10
# Ten frames, 0.48 s apart and 0.96 s long, end at 5.28 s.
DURATION_S = 5.28


def _scores(frames: Dict[int, float]) -> npt.NDArray[np.float32]:
    scores = np.zeros((N_FRAMES, sound_events.MODEL_N_CLASSES), dtype=np.float32)
    for frame, score in frames.items():
        scores[frame, AIRHORN.class_index] = score
    return scores


class FakeModel(SoundEventModel):
    def __init__(self, scores: npt.NDArray[np.float32]):
        self.scores = scores

    def predict(self, audio: npt.NDArray[np.float32], sample_rate: int) -> npt.NDArray[np.float32]:
        return self.scores


@pytest.mark.parametrize(
    "frames,duration_s,expected",
    [
        pytest.param({}, DURATION_S, [], id="nothing"),
        pytest.param({4: AIRHORN.threshold - 0.01}, DURATION_S, [], id="below threshold"),
        pytest.param({3: 0.6, 4: 0.9}, DURATION_S, [(1.68, 2.64, 0.9)], id="neighbours join"),
        pytest.param({2: 0.9, 4: 0.6}, DURATION_S, [(1.2, 2.64, 0.9)], id="one missed frame is bridged"),
        pytest.param({2: 0.9, 5: 0.6}, DURATION_S, [(1.2, 1.68, 0.9), (2.64, 3.12, 0.6)], id="two events"),
        pytest.param({0: 0.8, 9: 0.7}, DURATION_S, [(0.0, 0.72, 0.8), (4.56, 5.28, 0.7)], id="both edges"),
        pytest.param({9: 0.7}, 5.0, [(4.56, 5.0, 0.7)], id="clipped to the audio"),
        pytest.param({9: 0.7}, 4.5, [], id="only in padding"),
    ],
)
def test_scores_to_events(
    frames: Dict[int, float], duration_s: float, expected: List[Tuple[float, float, float]]
) -> None:
    events = sound_events.scores_to_events(_scores(frames), duration_s, "airhorn", AIRHORN)
    assert [e.label for e in events] == ["airhorn"] * len(expected)
    actual = np.array([(e.start_time_s, e.end_time_s, e.confidence) for e in events]).reshape(-1, 3)
    np.testing.assert_allclose(actual, np.array(expected).reshape(-1, 3), atol=1e-6)


def test_detect_sound_events_uses_the_audio_duration() -> None:
    sample_rate = 22050
    audio = np.zeros(5 * sample_rate, dtype=np.float32)
    events = sound_events.detect_sound_events(audio, sample_rate, FakeModel(_scores({9: 0.7})))
    assert len(events) == 1
    assert events[0].end_time_s == 5.0


def test_detect_sound_events_rejects_unknown_labels() -> None:
    with pytest.raises(ValueError, match="kazoo"):
        sound_events.detect_sound_events(np.zeros(10, dtype=np.float32), 16000, FakeModel(_scores({})), ["kazoo"])


def test_sound_events_to_instrument() -> None:
    events = [SoundEvent(1.0, 2.0, "airhorn", 0.9), SoundEvent(3.0, 4.0, "something else", 0.9)]
    instrument = sound_events.sound_events_to_instrument(events, "airhorn")
    assert instrument.name == "Airhorn"
    assert instrument.is_drum is False
    assert [(n.start, n.end, n.pitch) for n in instrument.notes] == [(1.0, 2.0, AIRHORN.midi_pitch)]


def test_save_sound_events(tmp_path: pathlib.Path) -> None:
    save_path = tmp_path / "events.csv"
    sound_events.save_sound_events([SoundEvent(1.68, 2.64, "airhorn", 0.9)], save_path)
    assert save_path.read_text().splitlines() == [
        "start_time_s,end_time_s,label,confidence",
        "1.680,2.640,airhorn,0.900",
    ]


def test_fetch_model_rejects_an_unexpected_download(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_urlopen(*args: Any, **kwargs: Any) -> io.BytesIO:
        return io.BytesIO(b"not the model")

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    cache_path = tmp_path / "cache" / "yamnet.onnx"
    with pytest.raises(ValueError, match="checksum"):
        sound_events.fetch_model(cache_path)
    assert not cache_path.exists()


def test_fetch_model_reuses_the_cached_file(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("should not download")

    monkeypatch.setattr("urllib.request.urlopen", fail)
    cache_path = tmp_path / "yamnet.onnx"
    cache_path.write_bytes(b"cached")
    assert sound_events.fetch_model(cache_path) == cache_path
