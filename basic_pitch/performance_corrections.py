"""Audition local MIDI edits. Publish only the versions verified against the recording."""

from copy import copy
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Dict, List, Mapping, Optional, Tuple

import pretty_midi

from basic_pitch import performance_evaluation as ev
from basic_pitch.performance_edits import edit_phrase
from basic_pitch.performance_render import render_performances

_Evidence = Tuple[ev._Features, ev._Features, ev._Features]
_Metrics = Dict[str, Any]
_MAX_TRIALS = 4


def _proposals(evidence: Mapping[str, _Evidence], allow_pitch: bool) -> List[_Metrics]:
    """Take the strongest non-overlapping, directional observations from the solo checks."""
    windows = []
    for name, (ref, _, played) in evidence.items():
        # Reuse the evaluator's time grid, including the last partial window.
        last = max(0, len(ref.active) - ev._WINDOW)
        for start in sorted(set(range(0, last + 1, ev._WINDOW // 2)) | {last}):
            end = min(len(ref.active), start + ev._WINDOW)
            scores = ev._measure(ref, played, start, end)
            lag, shift = scores["lag_ms"], scores["pitch_class_shift"]
            if allow_pitch and shift in (-2, -1, 1, 2) and scores["pitch"] < 0.45:
                # A few frames near a release can have a very low match.
                # Prefer the window with sustained evidence for the shift.
                priority = scores["pitch_seconds"] * (1.0 - scores["pitch"])
                kind, amount = "pitch", -shift
            elif lag and 40 <= abs(lag) <= 120 and scores["coverage"] and scores["coverage"] >= 0.35:
                kind, amount, priority = "timing", -lag, abs(lag) / 150
            else:
                continue
            windows.append(
                dict(
                    part=name,
                    start=start / 100,
                    duration=(end - start) / 100,
                    kind=kind,
                    amount=amount,
                    priority=priority,
                )
            )
    return ev._select(windows)[:_MAX_TRIALS]


def _guard(old: _Metrics, new: _Metrics, tolerance: float) -> bool:
    """Guard independent signals and do not reward suppressing hard-to-match notes."""
    for key in ("timing", "pitch", "coverage"):
        if old[key] is not None and (new[key] is None or new[key] < old[key] - tolerance):
            return False
    return bool(
        new["pitch_seconds"] >= old["pitch_seconds"] - 0.08
        and new["missing_seconds"] <= old["missing_seconds"] + 0.05
        and new["extra_seconds"] <= old["extra_seconds"] + 0.05
    )


def _check(trial: _Metrics, ref: ev._Features, old: ev._Features, new: ev._Features, *, mix: bool) -> Optional[str]:
    """Check the audible change locally and across the track against the last kept render."""
    start = round(trial["start"] * 100)
    end = round((trial["start"] + trial["duration"]) * 100)
    target = trial["kind"]
    label = "mix" if mix else "part"
    a, b = (ev._measure(ref, version, start, end) for version in (old, new))
    trial["mix_before" if mix else "before"] = a
    trial["mix_after" if mix else "after"] = b
    if a[target] is None or b[target] is None:
        return f"Too little evidence in the {label}"
    # Require a clear solo improvement. A part buried in the mix can have a
    # smaller effect there, but it must still be measurable and positive.
    if b[target] - a[target] < (0.001 if mix else 0.03):
        return f"No clear {target} improvement in the {label}"
    if not mix and target == "timing" and (b["lag_ms"] is None or abs(b["lag_ms"]) >= abs(trial["amount"])):
        return "Could not confirm a smaller timing offset"
    if not mix and target == "pitch" and b["pitch_class_shift"] != 0:
        return "Could not confirm the corrected pitch class"
    # Tolerate only small fluctuations caused by frame boundaries and encoding.
    if not _guard(a, b, 0.01):
        return f"Another measure got worse in the {label}"
    whole_a, whole_b = (ev._measure(ref, version, 0, len(ref.active)) for version in (old, new))
    if (
        not _guard(whole_a, whole_b, 0.001)
        or whole_a[target] is None
        or whole_b[target] is None
        or whole_b[target] < whole_a[target]
    ):
        return f"Overall agreement dropped in the {label}"
    return None


def correct_performance(
    source: Path,
    before: pretty_midi.PrettyMIDI,
    after: pretty_midi.PrettyMIDI,
    evidence: Mapping[str, _Evidence],
    stage: Path,
    sample_rate: int,
    wav: bool,
    *,
    allow_pitch: bool = True,
) -> Tuple[pretty_midi.PrettyMIDI, List[Dict[str, Any]]]:
    """Test at most four edits, leaving the input MIDI and rejected exports untouched.

    Stage holds an unpublished A/B pair. Each winning pair uses one shared gain.
    Always compare a candidate to the latest winner, never to the first pass.
    """
    attempts = _proposals(evidence, allow_pitch)
    solos = {name: b for name, (_, _, b) in evidence.items()}
    current = after
    mix_ref = mix = None
    for trial in attempts:
        name = trial["part"]
        trial["accepted"] = False
        positions = [i for i, p in enumerate(current.instruments) if p.name == name]
        if len(positions) != 1:
            trial["reason"] = "Ambiguous part"
            continue
        index = positions[0]
        pitch = trial["kind"] == "pitch"
        edited = edit_phrase(
            current.instruments[index],
            trial["start"],
            trial["duration"],
            shift_ms=0 if pitch else trial["amount"],
            semitones=trial["amount"] if pitch else 0,
        )
        if edited is None:
            trial["reason"] = "No safe phrase boundary"
            continue
        ref = evidence[name][0]
        print(f"Trying a {trial['kind']} correction on {name} at {trial['start']:.1f}s...")
        played = ev._solo(current, edited, len(ref.active))
        reason = _check(trial, ref, solos[name], played, mix=False)
        if reason:
            trial["reason"] = reason
            continue
        if mix_ref is None or mix is None:
            mix_ref = ev._features(ev._decode(source))
            mix = ev._features(ev._decode(stage / "performance.mp3"), len(mix_ref.active))
        candidate = copy(current)
        candidate.instruments = list(current.instruments)
        candidate.instruments[index] = edited
        with TemporaryDirectory(dir=stage.parent) as scratch:
            folder = Path(scratch)
            render_performances(
                [
                    (before, None, folder / "before.mp3"),
                    (candidate, folder / "performance.wav" if wav else None, folder / "performance.mp3"),
                ],
                sample_rate,
            )
            rendered = ev._features(ev._decode(folder / "performance.mp3"), len(mix_ref.active))
            reason = _check(trial, mix_ref, mix, rendered, mix=True)
            if reason:
                trial["reason"] = reason
                continue
            files = ["before.mp3", "performance.mp3"]
            if wav:
                files.append("performance.wav")
            for filename in files:
                (folder / filename).replace(stage / filename)
        current, mix, solos[name] = candidate, rendered, played
        trial.update(accepted=True, reason="Improved the part and the full mix")
    return current, attempts
