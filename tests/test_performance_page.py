"""Tests for the offline A/B player and escaped metadata."""

from pathlib import Path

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
            "parts": {label: {"before": first, "after": {**final, "lag_ms": 0}}},
            "issues": [{"start": 63.2, "duration": 2.5, "reason": "Short <gap>", "part": label}] * 6,
        },
    }
    write_review_page(output, "Session", review)
    page = output.read_text(encoding="utf-8")
    assert "source.mp3" not in page and 'aria-controls="source"' not in page
    assert "45 ms late" in page and "10 ms early" in page and ">0 ms<" in page
    assert "0.25" in page and "0.82" in page and "95%" in page and "—" in page
    assert "None" not in page and label not in page and page.count("<script>") == 1
    assert page.count('data-time="63.2" data-duration="2.5"') == 5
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
