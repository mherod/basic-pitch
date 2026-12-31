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
