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
import sys
from typing import Any, Dict, List, Tuple

import mido
import numpy as np
import numpy.typing as npt
import pretty_midi
import pytest
from scipy.io import wavfile

from basic_pitch import predict, sound_events
from basic_pitch.note_creation import NoteEvent
from basic_pitch.sound_events import SOUND_CLASSES, SoundEvent, SoundEventModel
from basic_pitch.stems import StemTranscriptionResult, predict_multitrack, remove_sound_from_result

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


def _horn(length_s: float, sample_rate: int, slide_semitones: float) -> npt.NDArray[np.float64]:
    """A buzzy tone that slides for its first 0.2 s into 300 Hz, as an airhorn does."""
    t = np.arange(int(length_s * sample_rate)) / sample_rate
    frequency = 300 * 2 ** (slide_semitones / 12 * np.maximum(0, 1 - t / 0.2))
    phase = 2 * np.pi * np.cumsum(frequency) / sample_rate
    tone = np.sum([np.sin(k * phase) / k for k in range(1, 13)], axis=0)
    fade = np.minimum(1, np.minimum(t, t[::-1]) / 0.004)
    return np.asarray(0.2 * tone * fade, dtype=np.float64)


@pytest.mark.parametrize("sample_rate", [22050, 44100])
def test_quick_repeats_are_found_from_one_clear_example(sample_rate: int) -> None:
    long_blast, stabs = 3.0, [1.0, 1.16, 1.32, 1.43, 4.8]
    rng = np.random.default_rng(0)
    audio = rng.normal(0, 0.001, int(DURATION_S * sample_rate))

    def add(start_s: float, sound: npt.NDArray[np.float64]) -> None:
        start = int(start_s * sample_rate)
        audio[start : start + len(sound)] += sound

    add(long_blast, _horn(1.2, sample_rate, 7))
    for stab in stabs:
        add(stab, _horn(0.08, sample_rate, 7))
    # Sounds that must not match: a steady note, a note sliding the other way, and a drum hit beside the long blast.
    add(0.3, _horn(0.3, sample_rate, 0))
    add(2.0, _horn(0.3, sample_rate, -7))
    add(2.8, rng.normal(0, 0.3, int(0.05 * sample_rate)))

    # The tagging model only notices the long blast, and reports it late.
    model = FakeModel(_scores({6: 0.9, 7: 0.94}))
    events = sound_events.detect_sound_events(audio.astype(np.float32), sample_rate, model)

    starts = [e.start_time_s for e in events]
    assert len(starts) == len(stabs) + 1, starts
    np.testing.assert_allclose(starts, sorted(stabs + [long_blast]), atol=0.03)
    assert all(e.start_time_s < e.end_time_s for e in events)
    assert all(a.end_time_s <= b.start_time_s for a, b in zip(events, events[1:]))

    # A doubtful detection is not used as an example.
    doubtful = FakeModel(_scores({6: 0.5, 7: 0.6}))
    assert len(sound_events.detect_sound_events(audio.astype(np.float32), sample_rate, doubtful)) == 1


def test_sound_events_to_instrument() -> None:
    events = [
        SoundEvent(1.0, 1.1, "airhorn", 0.9),
        SoundEvent(2.0, 4.0, "airhorn", 0.9),
        SoundEvent(5.0, 6.0, "something else", 0.9),
    ]
    instrument = sound_events.sound_events_to_instrument(events, "airhorn")
    assert instrument.name == "Airhorn"
    assert instrument.is_drum is False
    # Quick stabs keep their length and long blasts are cut short.
    assert [(n.start, round(n.end, 6), n.pitch) for n in instrument.notes] == [
        (start, end, pitch)
        for start, end in [(1.0, 1.1), (2.0, 2.0 + AIRHORN.midi_max_note_s)]
        for pitch in AIRHORN.midi_pitches
    ]

    # Every hit starts high and slides down.
    for note in instrument.notes:
        bends = [b.pitch for b in instrument.pitch_bends if note.start <= b.time < note.end]
        assert bends[0] == round(8191 * AIRHORN.midi_slide_semitones / sound_events.MIDI_BEND_RANGE_SEMITONES)
        assert bends == sorted(bends, reverse=True)
        assert bends[-1] < bends[0] / 2


@pytest.mark.parametrize("tempo", [40.0, 136.0, 240.0])
def test_each_hit_starts_loud_and_ends_silent(tmp_path: pathlib.Path, tempo: float) -> None:
    midi = pretty_midi.PrettyMIDI(initial_tempo=tempo)
    # The second hit starts exactly when the first one ends.
    events = [SoundEvent(1.0, 1.08, "airhorn", 0.9), SoundEvent(1.08, 1.16, "airhorn", 0.9)]
    midi.instruments.append(sound_events.sound_events_to_instrument(events, "airhorn"))
    midi.write(str(tmp_path / "airhorn.mid"))
    volume, at_start = 127, []
    for message in mido.MidiFile(tmp_path / "airhorn.mid").tracks[1]:
        if message.type == "control_change" and message.control == sound_events.MIDI_EXPRESSION:
            volume = message.value
        elif message.type == "note_on" and message.velocity > 0:
            at_start.append(volume)
    assert at_start == [127] * 2 * len(AIRHORN.midi_pitches)
    assert volume == 0


@pytest.mark.parametrize("tempo", [40.0, 136.0, 240.0])
def test_the_saved_file_sets_the_pitch_wheel_range_before_using_it(tmp_path: pathlib.Path, tempo: float) -> None:
    midi = pretty_midi.PrettyMIDI(initial_tempo=tempo)
    midi.instruments.append(sound_events.sound_events_to_instrument([SoundEvent(1.0, 1.1, "airhorn", 0.9)], "airhorn"))
    midi.write(str(tmp_path / "airhorn.mid"))
    messages = mido.MidiFile(tmp_path / "airhorn.mid").tracks[1]
    controls = [(m.control, m.value) for m in messages if m.type == "control_change"]
    assert set(controls[:2]) == {(101, 0), (100, 0)}
    assert controls[2] == (6, sound_events.MIDI_BEND_RANGE_SEMITONES)
    types = [m.type for m in messages]
    assert types.index("pitchwheel") < types.index("note_on")


def test_a_stem_reveals_repeats_hidden_in_the_mix() -> None:
    sample_rate = 22050
    rng = np.random.default_rng(0)
    stem = rng.normal(0, 0.001, 8 * sample_rate).astype(np.float32)
    starts = [1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 3.0, 5.0, 5.2]
    for start in starts:
        horn = _horn(1.2 if start == 3.0 else 0.08, sample_rate, 7)
        stem[int(start * sample_rate) : int(start * sample_rate) + len(horn)] += horn.astype(np.float32)

    def event(start: float, length: float = 0.08) -> SoundEvent:
        return SoundEvent(start, start + length, "airhorn", 0.95 if start == 3.0 else 0.8)

    # The mix is missing 1.6 and 5.2, and hears 1.4 as running on through 1.6.
    known = [event(1.0), event(1.2), event(1.4, 0.4), event(1.8), event(2.0), event(3.0, 1.2), event(5.0)]
    events = sound_events.add_repeats_from_stem(stem, sample_rate, known)
    np.testing.assert_allclose([e.start_time_s for e in events], starts, atol=0.03)
    assert all(a.end_time_s <= b.start_time_s for a, b in zip(events, events[1:]))

    # A stem without the known repeats is not trusted, and neither is one that cannot be checked.
    unrelated = rng.normal(0, 0.1, 8 * sample_rate).astype(np.float32)
    assert sound_events.add_repeats_from_stem(unrelated, sample_rate, known) == known
    assert sound_events.add_repeats_from_stem(stem, sample_rate, known[-2:]) == known[-2:]
    assert sound_events.add_repeats_from_stem(stem, sample_rate, []) == []


def test_remove_sound_from_result() -> None:
    instrument = pretty_midi.Instrument(program=53, name="Vocals")
    times = [(0.5, 1.5), (1.0, 1.1), (2.0, 2.2), (2.2, 2.4)]
    instrument.notes = [pretty_midi.Note(90, 60 + i, start, end) for i, (start, end) in enumerate(times)]
    instrument.pitch_bends = [pretty_midi.PitchBend(i, time) for i, time in enumerate([0.6, 1.05, 2.1, 2.3, 3.0])]
    note_events: List[NoteEvent] = [(start, end, 60 + i, 0.7, None) for i, (start, end) in enumerate(times)]
    result = StemTranscriptionResult("vocals", instrument, note_events)

    cleaned = remove_sound_from_result(
        result, [SoundEvent(0.98, 1.1, "airhorn", 0.9), SoundEvent(2.0, 2.1, "airhorn", 0.9)]
    )

    # Notes that began before a sound, or well after it, are kept.
    assert [n.start for n in cleaned.instrument.notes] == [0.5, 2.2]
    assert [e[0] for e in cleaned.note_events] == [0.5, 2.2]
    assert [b.time for b in cleaned.instrument.pitch_bends] == [0.6, 1.05, 2.3, 3.0]
    assert (cleaned.instrument.name, cleaned.instrument.program) == ("Vocals", 53)
    assert len(result.instrument.notes) == 4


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


def test_predict_multitrack_adds_a_track_for_each_sound(tmp_path: pathlib.Path) -> None:
    sample_rate = 22050
    silence = np.zeros(6 * sample_rate, dtype=np.int16)
    mix_path = tmp_path / "mix.wav"
    stems_dir = tmp_path / "stems"
    stems_dir.mkdir()
    wavfile.write(mix_path, sample_rate, silence)
    wavfile.write(stems_dir / "drums.wav", sample_rate, silence)

    results, midi = predict_multitrack(
        mix_path,
        stems_dir=stems_dir,
        midi_tempo=120.0,
        sound_labels=["airhorn"],
        sound_event_model=FakeModel(_scores({3: 0.6, 4: 0.9})),
    )

    assert set(results) == {"airhorn", "drums"}
    assert [inst.name for inst in midi.instruments] == ["Airhorn"]
    ((start, end, pitch, confidence, bends),) = results["airhorn"].note_events
    np.testing.assert_allclose((start, end, confidence), (1.68, 2.64, 0.9), atol=1e-6)
    assert (pitch, bends) == (AIRHORN.midi_pitches[0], None)


def test_detect_sound_flag_requires_stems(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(sys, "argv", ["basic-pitch", "--detect-sound", "airhorn", "out", "song.mp3"])
    with pytest.raises(SystemExit):
        predict.main()
    assert "--detect-sound requires" in capsys.readouterr().err
