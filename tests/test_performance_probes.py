"""The report lists every probe, also one that found nothing, and keeps the reason for each result."""

import json
from typing import Any, Dict

from basic_pitch.performance_probes import report_probes
from basic_pitch.performance_trials import EDITS

SCORES = {"timing": 0.5, "pitch": 0.6, "coverage": 0.9, "missing_seconds": 1.2, "lag_ms": 3}
SETTINGS = {"corrections": True, "match_sounds": True, "style": "default"}


def _review() -> Dict[str, Any]:
    better = {"before": {"timing": 0.4}, "after": {"timing": 0.7}}
    return {
        "bpm": 120.0,
        "notes": 9,
        "files": {"performance.mid": {"tracks": 2}},
        "corrections": {"enabled": True, "attempts": []},
        "evaluation": {
            "before": SCORES,
            "after": SCORES,
            "stems": {"guitar": {"status": "compared", "tracks": ["Guitar"], "before": SCORES, "after": SCORES}},
        },
        "choices": {
            "routes": {},
            "sounds": {
                "drums": {
                    "track": "Drums",
                    "before": {"level_db": 4.0},
                    "mix_before": {"timing": 0.65},
                    "trials": [
                        {"program": 16, "chosen": False, "reason": "Lower pitch", "mix": {"timing": 0.8}, "score": 0.7},
                        {"program": 0, "chosen": True, "reason": "Closest", "mix": {"timing": 0.7}, "score": 0.6},
                    ],
                }
            },
            "edits": [
                {
                    "edit": "Struck notes",
                    "track": "Guitar",
                    "accepted": True,
                    "reason": "Closer",
                    "joined": 3,
                    "stem": better,
                    "mix": better,
                },
                {"edit": "Struck notes", "track": "Piano", "accepted": False, "reason": "No gain", "stem": better},
                {"edit": "Hit times", "track": "Drums", "accepted": False, "reason": "Lower", "stem": better},
            ],
        },
    }


def test_each_probe_says_what_it_proposed_and_why_it_was_kept() -> None:
    report = report_probes(_review(), {"tempo": {"bpm": 120.0}}, SETTINGS)
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    probes = {probe["probe"]: probe for probe in report["probes"]}
    assert list(EDITS) == [name for name in probes if name in EDITS]
    struck = probes["Struck notes"]
    assert struck["outcome"] == "kept" and [p["tracks"] for p in struck["proposals"]] == [["Guitar"], ["Piano"]]
    assert struck["proposals"][0]["details"] == {"joined": 3}
    assert struck["proposals"][0]["mix"]["after"]["timing"] == 0.7
    # A part that failed alone was never played in the mix.
    assert "mix" not in struck["proposals"][1] and struck["proposals"][1]["reason"] == "No gain"
    assert probes["Hit times"]["outcome"] == "refused"
    assert probes["Siren in one line"]["outcome"] == "nothing proposed"
    kits = probes["Drum kit"]["proposals"]
    assert [(kit["solo"]["after"]["program"], kit["accepted"]) for kit in kits] == [(16, False), (0, True)]
    assert kits[1]["mix"] == {"before": {"timing": 0.65}, "after": {"timing": 0.7}}
    assert report["studies"]["tempo"]["bpm"] == 120.0
    assert report["mix"]["after"] == {key: value for key, value in SCORES.items() if key != "lag_ms"}
    assert report["stems"]["guitar"]["status"] == "compared"


def test_a_probe_that_did_not_run_is_not_reported_as_empty() -> None:
    outcomes = {p["probe"]: p["outcome"] for p in report_probes(_review(), {}, SETTINGS)["probes"]}
    assert outcomes["Rock sounds"] == "not run" and outcomes["Voice sound"] == "nothing proposed"
    rock = report_probes(_review(), {}, {**SETTINGS, "style": "rock"})
    assert {p["probe"]: p["outcome"] for p in rock["probes"]}["Rock sounds"] == "nothing proposed"
    review = _review()
    review["evaluation"]["stems"] = {}
    review["choices"] = {}
    assert {p["outcome"] for p in report_probes(review, {}, SETTINGS)["probes"]} == {"not run"}
