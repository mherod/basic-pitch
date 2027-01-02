"""Tests for the offline A/B player and escaped metadata."""

from pathlib import Path
from typing import Any, Dict

from basic_pitch.performance_page import write_review_page


def test_review_escapes_labels_and_uses_relative_links(tmp_path: Path) -> None:
    name = 'Lead </script><script>alert("x")</script>'
    path = tmp_path / "index.html"
    write_review_page(
        path,
        "Goin' <louder> & $cues",
        {
            "bpm": 138.0,
            "duration": 3.1,
            "changed": True,
            "tracks": {
                name: {"before": None, "after": {"notes": 12}, "changed": True},
                "Old": {"before": {"notes": 99}, "after": None, "changed": True},
                "Bass": {"before": {"notes": 1234}, "after": {"notes": 1234}, "changed": False},
            },
            "cues": [{"start": 62.3, "tracks": [name]}],
        },
    )
    page = path.read_text(encoding="utf-8")
    assert page.count("<script>") == 1 and name not in page
    assert page.count("Lead &lt;/script&gt;") == 2 and "Goin&#x27; &lt;louder&gt; &amp; $cues" in page
    assert "1,246 notes" in page and "138 BPM" in page
    assert "1:02.3" in page and 'data-time="62.3"' in page
    assert "Added" in page and "Removed" in page and "Same" in page
    assert 'src="performance.mp3"' in page and 'src="before.mp3"' in page
    assert 'href="comparison.mp3"' in page and 'href="performance.mid"' in page
    assert "source.mp3" not in page and "https:" not in page and str(tmp_path) not in page


def test_unchanged_performance_has_a_fallback_cue(tmp_path: Path) -> None:
    output = tmp_path / "index.html"
    write_review_page(
        output,
        "Same",
        {
            "bpm": 125.5,
            "duration": 0.5,
            "changed": False,
            "tracks": {},
            "cues": [{"start": 0.0, "tracks": []}],
        },
    )
    page = output.read_text(encoding="utf-8")
    assert "Both versions match" in page and "First passage" in page
    assert "0:00.0" in page and "125.5 BPM" in page
    assert "Correction pass" not in page


def test_evaluation_shows_playable_passages_and_local_source_only_when_requested(tmp_path: Path) -> None:
    output = tmp_path / "index.html"
    first = {"lag_ms": 45, "timing": 0.25, "pitch": None, "coverage": 0.91}
    final = {"lag_ms": -10, "timing": 0.6, "pitch": 0.82, "coverage": 0.95}
    label = 'Lead </script><script>alert("x")</script>'
    review = {
        "bpm": 120.0,
        "duration": 3.1,
        "changed": False,
        "tracks": {},
        "cues": [{"start": 0.0, "tracks": []}],
        "evaluation": {
            "before": first,
            "after": final,
            "stems": {
                label: {
                    "role": "backing",
                    "status": "compared",
                    "notes": [],
                    "leakage_seconds": 0.0,
                    "tracks": [label],
                    "before": first,
                    "after": {**final, "lag_ms": 0},
                }
            },
            "issues": [{"start": 63.2, "duration": 2.5, "reason": "Short <gap>", "part": label}] * 6,
        },
    }
    write_review_page(output, "Session", review)
    page = output.read_text(encoding="utf-8")
    assert "source.mp3" not in page and 'aria-controls="source"' not in page
    assert "45 ms late" in page and "10 ms early" in page and ">0 ms<" in page
    assert "0.25" in page and "0.82" in page and "95%" in page and "—" in page
    assert "None" not in page and label not in page and page.count("<script>") == 1
    assert page.count('data-time="63.2" data-duration="2.5" data-stem="mix"') == 5
    assert "Short &lt;gap&gt;" in page and "1:03.2" in page
    write_review_page(output, "Session", review, local_source=True)
    local = output.read_text(encoding="utf-8")
    assert 'aria-controls="source"' in local and 'src="source.mp3"' in local
    assert local.count("<audio ") == 3 and "https:" not in local


def test_empty_evaluation_has_no_invented_issue_cues(tmp_path: Path) -> None:
    output = tmp_path / "index.html"
    write_review_page(
        output,
        "Silence",
        {
            "bpm": 120.0,
            "duration": 3.1,
            "changed": False,
            "tracks": {},
            "cues": [{"start": 0.0, "tracks": []}],
            "evaluation": {"before": {}, "after": {}, "issues": []},
        },
    )
    page = output.read_text(encoding="utf-8")
    assert "No passages flagged" in page and page.count("data-time=") == 1
    assert "<details>" not in page and "source.mp3" not in page


def test_corrections_use_shared_player_without_publishing_rejected_audio(tmp_path: Path) -> None:
    output = tmp_path / "index.html"
    attempt = {
        "part": "Lead <1>",
        "kind": "timing",
        "start": 70.2,
        "duration": 3.2,
        "amount": -40,
        "accepted": True,
        "reason": "Closer attacks",
    }
    rejected = {
        **attempt,
        "kind": "pitch",
        "amount": 1,
        "accepted": False,
        "reason": "No gain </script><script>unsafe</script>",
        "start": 92.0,
        "before": {"pitch": 0.5},
        "after": {"pitch": 0.3},
    }
    review = {
        "bpm": 120,
        "duration": 3.1,
        "changed": True,
        "cues": [],
        "tracks": {},
        "corrections": {"enabled": True, "attempts": [attempt, rejected]},
    }
    for local in (False, True):
        write_review_page(output, "Session", review, local_source=local)
        page = output.read_text(encoding="utf-8")
        assert "<summary>Correction pass · 1 kept · 1 rejected</summary>" in page
        assert 'data-time="70.2" data-duration="3.2"' in page and "1:10.2" in page
        assert 'data-time="92.0" data-duration="3.2"' in page and "1:32.0" in page
        assert "Kept · Lead &lt;1&gt; · 40 ms earlier" in page and "Closer attacks" in page
        assert "Rejected · Lead &lt;1&gt; · 1 semitone higher" in page and "No gain &lt;" in page
        assert "Rejected edits are never included in playback" in page
        assert page.count("<script>") == 1 and page.count("<audio ") == (3 if local else 2)
        assert ("source.mp3" in page) == local


def test_corrections_distinguish_disabled_and_no_proposals(tmp_path: Path) -> None:
    output = tmp_path / "index.html"
    for enabled, status in ((False, "Off"), (True, "No changes proposed")):
        write_review_page(
            output,
            "Session",
            {
                "bpm": 120,
                "duration": 3.1,
                "changed": False,
                "cues": [{"start": 0, "tracks": []}],
                "tracks": {},
                "corrections": {"enabled": enabled, "attempts": []},
            },
        )
        page = output.read_text(encoding="utf-8")
        assert f"Correction pass · {status}" in page
        assert page.count("data-time=") == 1 and "<details" not in page


def _review() -> Dict[str, Any]:
    """Describe a song with a clear vocal stem, drums and a doubtful piano."""
    basic = {"lag_ms": 0, "timing": 0.5, "pitch": 0.6, "coverage": 0.7}
    stem = {"status": "compared", "notes": [], "leakage_seconds": 0.0}
    vocals = {
        **stem,
        "role": "melody",
        "tracks": ["Vocals", "Gliding <lead>"],
        "leakage_seconds": 4.2,
        "auditions": {"before": "stems/vocals-before.mp3", "after": "stems/vocals-midi.mp3"},
        "before": {**basic, "melody": {"within_50_cents": 0.61, "octave_errors": 0.12}, "sound": {"tone_db": 12.4}},
        "after": {**basic, "melody": {"within_50_cents": 0.83, "octave_errors": None}, "sound": {"tone_db": 7.5}},
    }
    drums = {
        **stem,
        "role": "drums",
        "tracks": ["Drums"],
        "auditions": {"after": "stems/drums-midi.mp3"},
        "before": {**basic, "pitch": None, "hits": {"decay_db": 8.8, "missing": []}},
        "after": {**basic, "pitch": None, "hits": {"decay_db": 6.1, "missing": [2.0, 9.5]}},
    }
    piano = {
        **stem,
        "role": "backing",
        "status": "ambiguous",
        "notes": ["This stem is 36 dB quieter than the loudest one"],
        "tracks": [],
        "auditions": {"before": "stems/piano-before.mp3"},
        "before": basic,
        "after": basic,
    }
    issue = {
        "start": 25.6,
        "duration": 3.2,
        "part": "Vocals",
        "stem": "vocals",
        "reason": "Melody sounds an octave away",
    }
    routes = [
        {"route": "Glides and singing", "chosen": False, "reason": "Less close"},
        {"route": "Singing alone", "chosen": True, "reason": "Closest to the stem and the mix"},
    ]
    kits = [{"sound": "Power", "chosen": True, "reason": "Closest to the recorded hits"}]
    return {
        "bpm": 115.0,
        "duration": 3.1,
        "changed": True,
        "tracks": {},
        "cues": [{"start": 4.0, "tracks": ["Vocals"]}],
        "evaluation": {
            "before": basic,
            "after": basic,
            "issues": [issue],
            "stems": {"vocals": vocals, "drums": drums, "piano": piano},
        },
        "choices": {"routes": {"vocals": {"trials": routes}}, "sounds": {"drums": {"trials": kits}}},
    }


def test_stems_can_be_heard_alone_and_doubt_is_stated(tmp_path: Path) -> None:
    output = tmp_path / "index.html"
    write_review_page(output, "Session", _review())
    page = output.read_text(encoding="utf-8")
    assert (
        'data-listen="vocals" data-before="stems/vocals-before.mp3" data-after="stems/vocals-midi.mp3">Vocals<' in page
    )
    assert 'data-listen="mix" data-before="before.mp3" data-after="performance.mp3">Full mix<' in page
    assert "data-source=" not in page and "-source.mp3" not in page
    assert "Piano · unclear" in page and "Cannot judge this stem. This stem is 36 dB quieter" in page
    # Each cue plays the part that it is about, and changes keep whatever is playing.
    assert 'data-time="25.6" data-duration="3.2" data-stem="vocals"' in page
    assert '<button data-time="4.0" aria-current' in page
    # The tracks from one stem are named together. Each role shows its own measurements.
    assert "Plays Vocals + Gliding &lt;lead&gt;. Ignored 4 s where another instrument leaks" in page
    assert "Melody within 50 cents</th><td>61%</td><td>83%" in page and "Tone difference</th><td>12.4 dB" in page
    assert "Wrong octave</th><td>12%</td><td><span" in page
    assert "Hit decay difference</th><td>8.8 dB</td><td>6.1 dB" in page and "2 clear attacks without a hit" in page
    drum_table = page.split("<summary>Drums</summary>")[1].split("</details>")[0]
    assert "Pitch match" not in drum_table and "Attack match" in drum_table
    write_review_page(output, "Session", _review(), local_source=True)
    assert 'data-source="stems/vocals-source.mp3"' in output.read_text(encoding="utf-8")


def test_choices_and_other_sounds_are_listed(tmp_path: Path) -> None:
    output = tmp_path / "index.html"
    write_review_page(output, "Session", _review())
    page = output.read_text(encoding="utf-8")
    assert page.index("Vocals · Singing alone") < page.index("Vocals · Glides and singing")
    assert "Drums · Power</th><td>Closest to the recorded hits</td><td>Chosen" in page
    assert 'id="trial"' not in page and "data-file=" not in page
    other = {"stem": "mix", "sound": "Source <sounds>", "file": "sounds/mix enhanced.mp3", "note": "Local only"}
    write_review_page(output, "Session", _review(), local_source=True, auditions=[other])
    page = output.read_text(encoding="utf-8")
    assert 'data-file="sounds/mix%20enhanced.mp3" data-stem="mix" data-label="Source &lt;sounds&gt;"' in page
    assert "Local only" in page and page.count("<audio ") == 4 and "<b>▶ &nbsp;Full mix</b>" in page


def test_each_take_of_a_phrase_is_a_cue_and_doubtful_groups_come_first(tmp_path: Path) -> None:
    def take(start: float, status: str) -> Dict[str, Any]:
        return {"start": start, "status": status, "source": 0.814, "played_peers": None}

    steady = {"track": "Bass", "stem": "bass", "duration": 4.0}
    steady["takes"] = [take(1.0, "consistent"), take(9.0, "varied")]
    doubtful = {"track": "Vocals", "stem": "vocals", "duration": 4.2}
    doubtful["takes"] = [take(39.7, "check"), take(60.1, "unclear")]
    output = tmp_path / "index.html"
    write_review_page(output, "Session", _review(), repeats=[steady, {"track": "Other"}, doubtful])
    page = output.read_text(encoding="utf-8")
    assert "Repeated phrases · 2 compared, 1 to check" in page
    assert page.index("Vocals · 2 takes of 4.2 s · 1 to check") < page.index("Bass · 2 takes of 4.0 s<")
    assert 'data-time="39.7" data-duration="4.2" data-stem="vocals"' in page
    assert "Differs from the other takes, but the recording repeats · recording 0.81" in page
    assert "The recording varies here" in page and "Too little evidence" in page and "None" not in page
