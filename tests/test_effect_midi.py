"""Exercise pitch and dynamics from synthetic effects and read back their MIDI events."""

from pathlib import Path

import numpy as np
import pretty_midi
import pytest

from basic_pitch.effect_midi import render_effects
from basic_pitch.effect_samples import EffectClip

SR = 16000


def _clip(label: str, audio: np.ndarray, start: float = 0.2) -> EffectClip:
    return EffectClip(label, start, start + len(audio) / SR, audio, SR, 0.92, "other")


@pytest.mark.parametrize("lo,hi", [(650, 890), (1470, 1890)])
def test_ring_tracks_alternating_frequencies_even_with_stronger_second_harmonic(lo: int, hi: int) -> None:
    times = np.arange(SR) / SR
    phase = np.cumsum(np.where(np.sin(2 * np.pi * 11 * times) > 0, lo, hi)) * (2 * np.pi / SR)
    clip = _clip("telephone", 0.24 * np.sin(phase) + 0.52 * np.sin(2 * phase))
    part = render_effects("telephone", [clip])
    assert part.program == 80 and part.name == "Telephone"
    (note,) = part.notes
    assert note.start == clip.start and note.end == clip.end
    hz = np.array([440 * 2 ** ((note.pitch - 69 + b.pitch * 12 / 8192) / 12) for b in part.pitch_bends[:-1]])
    assert np.percentile(hz, [15, 85]) == pytest.approx([lo, hi], rel=0.02)
    assert np.count_nonzero(np.diff(hz > (hi + lo) / 2)) == pytest.approx(21, abs=1)


def test_whinny_tracks_rise_and_lower_harmonic_when_present(tmp_path: Path) -> None:
    seconds = np.arange(SR) / SR
    phase = 2 * np.pi * (800 * seconds + 160 * seconds**2)
    call = 0.44 * np.sin(phase) * (0.8 + 0.2 * np.cos(2 * np.pi * 9 * seconds))
    assert len(render_effects("whinny", [_clip("whinny", call)]).notes) == 1
    clip = _clip("whinny", call + 0.17 * np.sin(phase / 2) * (seconds > 0.4))
    part = render_effects("whinny", [clip])
    assert part.program == 72 and part.name == "Horse Whinny"
    main, lower = part.notes
    assert main.pitch - lower.pitch == 12
    assert lower.start - main.start == pytest.approx(0.4, abs=0.04)
    assert lower.end <= main.end
    assert part.pitch_bends[0].pitch < 0 < part.pitch_bends[-2].pitch
    assert len({cc.value for cc in part.control_changes if cc.number == 11}) > 6
    midi = pretty_midi.PrettyMIDI(initial_tempo=156)
    midi.instruments.append(part)
    path = str(tmp_path / "whinny.mid")
    midi.write(path)
    parsed = pretty_midi.PrettyMIDI(path).instruments[0]
    order = [(cc.number, cc.value) for cc in parsed.control_changes if cc.number != 11]
    assert order.index((101, 0)) < order.index((6, 12)) < order.index((101, 127))
    assert parsed.pitch_bends[-1].pitch == 0
    assert parsed.control_changes[-1].value == 127


@pytest.mark.parametrize("label", ["telephone", "whinny"])
def test_quiet_copy_stays_quieter_than_the_loud_one(label: str) -> None:
    seconds = np.arange(SR) / SR
    phase = 2 * np.pi * (800 * seconds + 160 * seconds**2)
    call = 0.44 * np.sin(phase) + 0.17 * np.sin(phase / 2)
    alone = render_effects(label, [_clip(label, call)])
    part = render_effects(label, [_clip(label, call), _clip(label, call / 4, 2.2)])
    loud = [n for n in part.notes if n.start < 2]
    quiet = [n for n in part.notes if n.start > 2]
    assert [n.velocity for n in loud] == [n.velocity for n in alone.notes]
    assert [n.pitch for n in quiet] == [n.pitch for n in loud]
    # Velocity follows the same square-root curve as expression.
    assert [n.velocity for n in quiet] == pytest.approx([n.velocity / 2 for n in loud], abs=1)


def test_untraced_clips_follow_loudness_and_never_become_note_offs() -> None:
    noise = np.random.default_rng(3).normal(size=SR) * 0.1
    clips = [_clip("telephone", a, s) for a, s in [(noise, 0.2), (noise / 4, 1.4), (np.zeros(SR), 2.6)]]
    clips.append(_clip("telephone", np.full(SR, np.nan), 3.8))
    velocities = [n.velocity for n in render_effects("telephone", clips).notes]
    assert velocities == [90, 45, 1, 1]


def test_fallback_and_touching_clips_have_no_stale_expression() -> None:
    weak = _clip("telephone", np.zeros(SR), 1.2)
    part = render_effects("telephone", [weak])
    assert part.program == 124 and not part.pitch_bends and len(part.notes) == 1
    first = _clip("telephone", np.sin(np.arange(SR) * 0.43))
    part = render_effects("telephone", [weak, first, first, _clip("whinny", weak.audio)])
    assert len(part.notes) == 2
    assert part.pitch_bends[-1].pitch == 0
    assert part.control_changes[-1].value == 127
