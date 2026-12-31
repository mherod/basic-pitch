"""Say what each probe of a recording looked for, what it proposed and why that was kept or refused.

The review holds these results in the shape that each step produces. This report puts all of
them in one list with one shape, so that a script can compare two runs or find what was missed.
A probe that ran and found nothing is in the list as well.
"""

from typing import Any, Dict, List, Mapping, Optional, Sequence

from basic_pitch.performance_trials import EDITS

VERSION = 1
_MIX = ("timing", "pitch", "coverage", "missing_seconds")
_ROCK = "Rock sounds"
_KNOWN = ("edit", "track", "tracks", "accepted", "reason", "stem", "mix")


def _result(accepted: bool, reason: str, tracks: Sequence[str], **measured: Any) -> Dict[str, Any]:
    """Describe one proposal. Leave out what was not measured, because a refusal ends a trial early."""
    result = {"accepted": accepted, "reason": reason, "tracks": list(tracks)}
    return {**result, **{key: value for key, value in measured.items() if value}}


def _probe(name: str, looks_for: str, ran: bool, proposals: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    if not ran:
        outcome = "not run"
    elif not proposals:
        outcome = "nothing proposed"
    else:
        outcome = "kept" if any(item["accepted"] for item in proposals) else "refused"
    return {"probe": name, "looks_for": looks_for, "outcome": outcome, "proposals": list(proposals)}


def _routes(routes: Mapping[str, Any]) -> List[Dict[str, Any]]:
    return [
        _result(
            trial["chosen"],
            trial["reason"],
            trial["tracks"],
            solo={"after": {**trial["stem"], "melody": trial["glide_match"]}},
            mix={"after": trial["mix"]},
            details={"stem": stem, "route": trial["route"], "score": trial["score"]},
        )
        for stem, choice in routes.items()
        for trial in choice["trials"]
    ]


def _sounds(choice: Optional[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    if not choice:
        return []
    skipped = ("chosen", "reason", "mix")
    return [
        _result(
            trial["chosen"],
            trial["reason"],
            choice.get("tracks", [choice["track"]]),
            solo={"before": choice["before"], "after": {k: v for k, v in trial.items() if k not in skipped}},
            mix={"before": choice["mix_before"], "after": trial["mix"]} if "mix" in trial else None,
        )
        for trial in choice["trials"]
    ]


def _edits(edits: Sequence[Mapping[str, Any]], name: str) -> List[Dict[str, Any]]:
    return [
        _result(
            edit["accepted"],
            edit["reason"],
            edit.get("tracks", [edit["track"]]),
            solo=edit.get("stem"),
            mix=edit.get("mix"),
            details={key: value for key, value in edit.items() if key not in _KNOWN},
        )
        for edit in edits
        if edit["edit"] == name
    ]


def _corrections(attempts: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    skipped = ("accepted", "reason", "part")
    return [
        _result(
            attempt["accepted"],
            attempt["reason"],
            [attempt["part"]],
            details={key: value for key, value in attempt.items() if key not in skipped},
        )
        for attempt in attempts
    ]


def report_probes(
    review: Mapping[str, Any], studies: Mapping[str, Mapping[str, Any]], settings: Mapping[str, Any]
) -> Dict[str, Any]:
    """Return the report as plain data. The studies are measurements that propose no edit themselves."""
    evaluation, choices = review["evaluation"], review["choices"]
    stems = evaluation.get("stems", {})
    corrected = bool(stems) and settings["corrections"]
    matched = bool(stems) and settings["match_sounds"]
    sounds = choices.get("sounds", {})
    edits = choices.get("edits", [])
    probes = [
        _probe(
            "Split of a stem",
            "The closest way to divide a stem between tracks",
            bool(stems),
            _routes(choices.get("routes", {})),
        ),
        *(
            _probe(name, looks_for, matched, _sounds(sounds.get(stem)))
            for stem, name, looks_for in (
                ("strings", "String sound", "The General MIDI strings closest to a bowed line"),
                ("vocals", "Voice sound", "The General MIDI voice closest to the singer"),
                ("drums", "Drum kit", "The kit closest to the recorded hits, at the level of the recording"),
            )
        ),
        *(
            _probe(name, looks_for, corrected and (name != _ROCK or settings["style"] == "rock"), _edits(edits, name))
            for name, looks_for in EDITS.items()
        ),
        _probe(
            "Passage corrections",
            "Phrases and repeats that play early, late or at another pitch",
            corrected,
            _corrections(review["corrections"]["attempts"]),
        ),
    ]
    return {
        "version": VERSION,
        "settings": dict(settings),
        "bpm": review["bpm"],
        "notes": review["notes"],
        "mix": {side: {key: evaluation[side].get(key) for key in _MIX} for side in ("before", "after")},
        "stems": {
            name: {
                "status": stem["status"],
                "tracks": stem["tracks"],
                "before": {key: stem["before"].get(key) for key in _MIX},
                "after": {key: stem["after"].get(key) for key in _MIX},
            }
            for name, stem in stems.items()
        },
        "studies": {name: dict(evidence) for name, evidence in studies.items()},
        "probes": probes,
        "files": review["files"],
    }
