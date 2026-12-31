"""Coverage for recurring falling horn gestures on a polyphonic stem."""

import numpy as np
import pretty_midi
import pytest

from basic_pitch.performance import arrange
from basic_pitch.performance_horn import perform_horn


def _test_signal(rate: int, drop: float = 6, repeats: int = 3) -> np.ndarray:
    t = np.arange(rate) / rate
    hz = 380 * 2 ** ((drop / 12) * np.exp(-t * 12))
    phase = 2 * np.pi * np.cumsum(hz) / rate
    wave = 0.18 * np.sin(phase) + 0.11 * np.sin(2 * phase) + 0.07 * np.sin(3 * phase)
    gap = np.zeros(round(rate * 0.4))
    return np.concatenate([gap] + [np.concatenate([wave * 0.85**i, gap]) for i in range(repeats)]).astype(np.float32)


@pytest.mark.parametrize("rate", [22050, 44100])
def test_recovers_repeated_pitch_fall_and_hold(rate: int) -> None:
    horn = perform_horn(_test_signal(rate), rate)
    assert horn and horn.program == 62
    assert [n.start for n in horn.notes] == pytest.approx([0.4, 1.8, 3.2], abs=0.025)
    assert horn.notes[0].velocity > horn.notes[-1].velocity
    assert all(0.9 < n.end - n.start < 1.1 for n in horn.notes)
    assert horn.pitch_bends[0].pitch - horn.pitch_bends[40].pitch > 1800
    assert horn.pitch_bends[-1].pitch == 0


def test_no_horn_for_isolated_scoop_stationary_or_rising_tone() -> None:
    assert perform_horn(_test_signal(22050, repeats=1), 22050) is None
    assert perform_horn(_test_signal(22050, drop=0), 22050) is None
    assert perform_horn(_test_signal(22050, drop=-5), 22050) is None
    assert perform_horn(np.zeros(100), 22050) is None


def test_replaces_only_confined_fragments_and_respects_an_explicit_detector() -> None:
    src = pretty_midi.Instrument(4, name="Other")
    src.notes.extend(
        [pretty_midi.Note(97, 70, 0.45, 0.6), pretty_midi.Note(85, 64, 1.2, 1.65), pretty_midi.Note(81, 38, 0.55, 0.85)]
    )
    audio = {"other": _test_signal(22050)}
    changes = arrange({"other": src}, audio, 22050, 120)
    assert [n.pitch for n in changes["other"].notes] == [64, 38]
    assert len(changes["horn"].notes) == 3 and len(src.notes) == 3
    explicit = pretty_midi.Instrument(62, name="Airhorn")
    explicit.notes.append(pretty_midi.Note(105, 66, 0.4, 1.2))
    assert "horn" not in arrange({"other": src, "airhorn": explicit}, audio, 22050, 120)


def test_recovers_effects_even_when_note_decoder_misses_them() -> None:
    changes = arrange({"other": pretty_midi.Instrument(4)}, {"other": _test_signal(22050)}, 22050, 120)
    assert len(changes["horn"].notes) == 3
