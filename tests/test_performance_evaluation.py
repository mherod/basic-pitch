"""Check the listener with controlled differences independent of the note decoder."""

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pretty_midi
import pytest
from scipy.io import wavfile

from basic_pitch import performance_evaluation as ev


def _bursts(hz: float = 440, rate: int = 16000) -> np.ndarray:
    wave = np.zeros(rate * 3, dtype=np.float32)
    t = np.arange(round(rate * 0.27)) / rate
    for start in (0.24, 0.64, 1.35, 1.84, 2.57):
        i = round(start * rate)
        wave[i : i + len(t)] = np.sin(2 * np.pi * hz * t) * np.exp(-3 * t)
    return wave


def _compare(x: np.ndarray, a: np.ndarray, b: np.ndarray) -> Dict[str, Any]:
    ref = ev._features(x)
    n = len(ref.active)
    result = ev._compare(ref, ev._features(a, n), ev._features(b, n), "Full mix")
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    return result


@pytest.mark.parametrize("delay", [-90, 60, 120])
def test_signed_lag_and_recheck(delay: int) -> None:
    original = _bursts()
    moved = np.roll(original, delay * 16)
    report = _compare(original, original, moved)
    assert report["before"]["timing"] == 1
    assert report["after"]["lag_ms"] == delay
    assert report["after"]["timing"] < 0.6
    assert report["issues"][0]["kind"] == "timing"
    assert ("early" if delay < 0 else "late") in report["issues"][0]["reason"]
    fixed = _compare(original, moved, 0.1 * original)
    assert fixed["after"]["lag_ms"] == 0
    assert fixed["after"]["timing"] > 0.99
    assert not fixed["issues"]


def test_pitch_change_can_hide_behind_matching_attacks() -> None:
    x = _bursts()
    report = _compare(x, _bursts(880), _bursts(466.16))
    assert report["before"]["pitch"] > 0.95
    assert report["before"]["pitch_class_shift"] == 0
    assert report["after"]["pitch"] < 0.1
    assert report["after"]["pitch_class_shift"] == 1
    assert report["after"]["timing"] > 0.95
    assert report["issues"][0]["kind"] == "pitch"
    assert "+1 semitone" in report["issues"][0]["reason"]


def test_shared_errors_are_still_reported_and_a_single_attack_is_ambiguous() -> None:
    x = _bursts()
    wrong = _bursts(415.3)
    issue = _compare(x, wrong, wrong)["issues"][0]
    assert issue["after"]["pitch_class_shift"] == -1
    assert issue["kind"] == "pitch"
    x[9000:] = 0
    report = _compare(x, x, np.roll(x, 960))
    assert report["after"]["lag_ms"] is None


def test_a_quiet_tail_is_not_a_missing_attack() -> None:
    x = _bursts()
    source = np.concatenate([x, x * 0.07])
    report = _compare(source, source, x)
    assert report["after"]["coverage"] < 1
    assert report["after"]["missing_seconds"] == 0
    assert not report["issues"]


def test_wrong_section_and_early_ending_are_located_without_double_counting() -> None:
    x = np.tile(_bursts(), 5)
    candidate = x.copy()
    candidate[48000:96000] = _bursts(493.88)
    result = _compare(x, x, candidate[:-48000])
    issues = sorted(result["issues"], key=lambda item: item["start"])
    assert any(i["kind"] == "pitch" and i["start"] <= 4.5 < i["start"] + i["duration"] for i in issues)
    assert any(i["kind"] == "missing" and i["start"] >= 10 for i in issues)
    assert all(a["start"] + a["duration"] <= b["start"] + 1e-6 for a, b in zip(issues, issues[1:]))
    assert result["after"]["coverage"] == pytest.approx(0.8, abs=0.01)
    assert _compare(x, x, np.concatenate((x, _bursts())))["issues"] == []


def test_silence_never_produces_a_perfect_match_or_a_lag() -> None:
    x = np.zeros(48000)
    result = _compare(x, x, x)
    assert not result["issues"]
    for key in ("timing", "lag_ms", "pitch", "coverage"):
        assert result["after"][key] is None
    assert _compare(x, x, _bursts())["issues"][0]["kind"] == "extra"
    assert _compare(_bursts(), _bursts(), x)["after"]["coverage"] == 0
    assert not _compare(x[:7], x[:7], x[:7])["issues"]
    with pytest.raises(ValueError):
        ev._features(np.array([np.nan]))


def test_duplicate_or_unmatched_parts_are_skipped() -> None:
    midi = pretty_midi.PrettyMIDI()
    midi.instruments = [pretty_midi.Instrument(0, name="Keys") for _ in range(2)]
    report: Dict[str, Any] = {"parts": {}, "issues": []}
    evidence = ev.evaluate_parts(report, {"Keys": (_bursts(), 16000), "Other": (_bursts(), 16000)}, midi, midi)
    assert report["parts"] == evidence == {}


def test_isolated_voice_reveals_a_late_part(monkeypatch: pytest.MonkeyPatch) -> None:
    midi = pretty_midi.PrettyMIDI()
    midi.instruments = [pretty_midi.Instrument(53, name="Vocals")]
    x = _bursts()
    first, late = ev._features(x), ev._features(np.roll(x, 1280))
    rendered = iter([first, late])
    monkeypatch.setattr(ev, "_solo", lambda *args: next(rendered))
    report: Dict[str, Any] = {"parts": {}, "issues": []}
    evidence = ev.evaluate_parts(report, {"Vocals": (_bursts(rate=22050), 22050)}, midi, midi)
    assert report["parts"]["Vocals"]["after"]["lag_ms"] == 80
    assert report["issues"][0]["part"] == "Vocals"
    # A correction measures its trials against these, without rendering the solos again.
    assert list(evidence) == ["Vocals"]
    ref, a, b = evidence["Vocals"]
    assert a is first and b is late and len(ref.active) == len(late.active)


def test_real_files_and_invalid_audio(tmp_path: Path) -> None:
    import shutil

    if not shutil.which("ffmpeg"):
        pytest.skip("File decoding requires FFmpeg")
    src, render = tmp_path / "source.wav", tmp_path / "output.wav"
    wavfile.write(src, 22050, _bursts(rate=22050))
    wavfile.write(render, 16000, np.roll(_bursts(), 960))
    report = ev.evaluate_audio(src, render, src)
    assert report["before"]["lag_ms"] == 60
    assert report["after"]["pitch"] == 1
    assert not report["issues"]
    src.write_bytes(b"unreadable")
    with pytest.raises(ValueError, match="Cannot decode"):
        ev.evaluate_audio(src, render, render)
