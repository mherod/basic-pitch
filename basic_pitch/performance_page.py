"""Write a self-contained listening interface for the files in a performance package."""

from html import escape
from pathlib import Path
import re
from string import Template
from typing import Any, Dict, Optional


def _cue(start: float, tracks: str, duration: Optional[float] = None, part: str = "") -> str:
    minutes, tenths = divmod(round(start * 10), 600)
    label = f"{minutes}:{tenths / 10:04.1f}"
    window = f' data-duration="{float(duration)}"' if duration is not None else ""
    title = f"<em>{escape(part)}</em>" if part else ""
    return (
        f'<button data-time="{start}"{window} aria-current="false"><b>▶ &nbsp;{label}</b>'
        f'<span>{title}{escape(tracks or "First passage")}</span></button>'
    )


def _row(name: str, track: Dict[str, Any]) -> str:
    before, after = track["before"], track["after"]
    status = "Changed" if track["changed"] else "Same"
    if before is None or after is None:
        status = "Added" if after else "Removed"
    left = f'{before["notes"]:,}' if before else "—"
    right = f'{after["notes"]:,}' if after else "—"
    return f"<tr><th scope='row'>{escape(name)}</th><td>{left}</td><td>{right}</td><td>{status}</td></tr>"


def _metric(key: str, value: Optional[float]) -> str:
    if value is None:
        return '<span aria-label="Insufficient signal">—</span>'
    if key == "lag_ms":
        ms = round(value)
        if not ms:
            return "0 ms"
        return f"{abs(ms)} ms {'late' if ms > 0 else 'early'}"
    return f"{value:.0%}" if key == "coverage" else f"{value:.2f}"


def _metrics(name: str, comparison: Dict[str, Any]) -> str:
    rows = []
    for key, label in (
        ("lag_ms", "Attack offset"),
        ("timing", "Attack match"),
        ("pitch", "Pitch match"),
        ("coverage", "Sound coverage"),
    ):
        left = _metric(key, comparison["before"].get(key))
        right = _metric(key, comparison["after"].get(key))
        rows.append(f"<tr><th scope='row'>{label}</th><td>{left}</td><td>{right}</td></tr>")
    return (
        f'<table aria-label="{escape(name)} compared with the recording">'
        f"<thead><tr><th>{escape(name)}</th><th>A · First pass</th><th>B · Final</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table>"
    )


def _evaluation(data: Dict[str, Any]) -> str:
    issues = "".join(
        _cue(float(issue["start"]), issue["reason"], issue["duration"], issue["part"]) for issue in data["issues"][:5]
    )
    if not issues:
        issues = "<p>No passages flagged. Subtle differences may still be audible.</p>"
    parts = "".join(
        f"<details><summary>{escape(part)}</summary>{_metrics(part, comparison)}</details>"
        for part, comparison in data.get("parts", {}).items()
    )
    return f"""
<div class="grid evaluation">
<section class="cues"><h2>Passages to check</h2>
{issues}
<p>These are listening suggestions. Instrument sounds and mix levels can affect the results.</p>
</section>
<section><h2>Compared with the recording</h2>
{_metrics("Full mix", data)}
<p>Attack and pitch matches range from 0 to 1. Higher means closer to the recording.
The pitch check treats notes an octave apart as equivalent. Coverage shows how often the MIDI plays
when the recording has sound. A dash means there was too little evidence.</p>
{parts}
</section></div>"""


def _corrections(data: Dict[str, Any]) -> str:
    attempts = data["attempts"]
    if not attempts:
        status = "No changes proposed" if data["enabled"] else "Off"
        return f'<div class="corrections">Correction pass · {status}</div>'
    kept = sum(attempt["accepted"] for attempt in attempts)
    rows = []
    for attempt in attempts:
        amount = int(attempt["amount"])
        if attempt["kind"] == "timing":
            change = f"{abs(amount)} ms {'earlier' if amount < 0 else 'later'}"
        else:
            unit = "semitone" if abs(amount) == 1 else "semitones"
            change = f"{abs(amount)} {unit} {'lower' if amount < 0 else 'higher'}"
        status = "Kept" if attempt["accepted"] else "Rejected"
        label = f"{status} · {attempt['part']} · {change}"
        rows.append(_cue(float(attempt["start"]), attempt["reason"], attempt["duration"], label))
    return f"""
<details class="corrections cues">
<summary>Correction pass · {kept} kept · {len(attempts) - kept} rejected</summary>
<p>Select a time to hear that passage in the active version. A is the first pass and B is the final performance.
Rejected edits are never included in playback.</p>
{''.join(rows)}
</details>"""


def write_review_page(output: Path, title: str, review: Dict[str, Any], *, local_source: bool = False) -> None:
    """Keep user-supplied strings in escaped text nodes and all media URLs relative."""
    tracks = review["tracks"]
    notes = sum(part["after"]["notes"] for part in tracks.values() if part["after"])
    page = _PAGE.substitute(
        title=escape(re.sub(r"\s+\[[A-Za-z0-9_-]{11}\]$", "", title)),
        bpm=f'{review["bpm"]:.6g}',
        notes=f"{notes:,}",
        heading="Jump to a change" if review["changed"] else "Both versions match",
        source_tab='<button aria-pressed="false" aria-controls="source">Original</button>' if local_source else "",
        source_audio=(
            '<audio id="source" aria-label="Original" controls hidden preload="metadata" src="source.mp3"></audio>'
            if local_source
            else ""
        ),
        corrections=_corrections(review["corrections"]) if review.get("corrections") else "",
        evaluation=_evaluation(review["evaluation"]) if review.get("evaluation") else "",
        duration=float(review["duration"]),
        cues="".join(_cue(float(c["start"]), ", ".join(c["tracks"])) for c in review["cues"]),
        rows="".join(_row(name, track) for name, track in tracks.items()),
    )
    output.write_text(page, encoding="utf-8")


_PAGE = Template("""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>$title · Basic Pitch</title>
<style>
* {box-sizing:border-box}
body {margin:0; background:#f6f5f0; color:#17242c;
  font:16px/1.45 system-ui,sans-serif; font-variant-numeric:tabular-nums}
main {max-width:900px; margin:auto; padding:clamp(20px,5vw,56px) min(5%,44px)}
header,nav,.tabs {display:flex; align-items:center; gap:12px; flex-wrap:wrap}
header {justify-content:space-between; font-size:.84rem}
strong {letter-spacing:.13em; text-transform:uppercase}
strong::before {content:'▂▅▇▄▆▂'; margin-right:12px; color:#087969}
h1 {font-size:clamp(1.6rem,4vw,2.7rem); line-height:1.13; letter-spacing:-.04em; margin:22px 0 28px}
h2 {font-size:1.1rem; letter-spacing:-.02em; margin:0 0 12px}
h1,button,th,summary {overflow-wrap:anywhere}
a {color:#076759; text-underline-offset:4px}
a:hover {text-decoration-thickness:2px}
.player {background:#17242c; color:white; padding:20px; border-radius:18px; color-scheme:dark}
button {font:inherit; color:inherit; background:transparent; border:0; cursor:pointer; text-align:left}
.tabs {gap:6px}
.tabs button {border-radius:9px; padding:11px 15px; font-weight:600; font-size:.92rem; color:#d0dddf}
.tabs button:hover {background:#293942}
.tabs [aria-pressed=true],.tabs [aria-pressed=true]:hover {background:#acedd7; color:#15262c}
audio {margin-top:15px; width:100%; vertical-align:middle}
p {margin:12px 0 0; color:#c5d3d8; font-size:.86rem}
section {margin-top:28px}
.grid {display:grid; grid-template-columns:minmax(0,1fr) minmax(0,1.15fr); gap:32px}
.evaluation {border-bottom:1px solid #cad0cb; padding-bottom:22px}
.evaluation p,.corrections p {color:#526267; font-size:.83rem}
.cues em {display:block; font-style:normal; font-weight:650}
.corrections {padding:14px 0; font-size:.9rem; border-bottom:1px solid #cad0cb; color:#526267}
.corrections summary {cursor:pointer; font-weight:600; color:#076759}
.corrections em {color:#17242c}
.repeat {display:flex; gap:8px; align-items:center; margin-top:12px; font-size:.88rem; cursor:pointer}
.repeat input {margin:0; width:16px; height:16px; accent-color:#acedd7}
.repeat span {color:#acedd7; font-variant-numeric:tabular-nums}
.evaluation td:last-child {color:#096859; font-weight:700}
.evaluation summary {padding:10px 0; cursor:pointer; color:#076759; font-size:.9rem; font-weight:600}
.evaluation details {border-top:1px solid #d7dcd7}
.evaluation details:first-of-type {margin-top:14px}
.evaluation details[open] {padding-bottom:12px}
.cues button {display:grid; grid-template-columns:6.3em 1fr; width:100%; font-size:.9rem;
  border-radius:8px; padding:12px 8px; align-items:baseline}
.cues b {color:#096859}
.cues [aria-current=true],.cues button:hover {background:#d4f2e6}
.cues a {display:inline-block; margin:12px 8px 0; font-size:.9rem}
table {width:100%; border-collapse:collapse; font-size:.86rem}
th,td {padding:9px 4px; border-bottom:1px solid #d7dcd7; text-align:right}
th:first-child {text-align:left}
thead th,td:last-child {color:#526267; font-weight:500}
nav {margin-top:32px; border-top:1px solid #cad0cb; padding-top:18px; font-size:.88rem; gap:14px 22px}
nav a:first-child {font-weight:700}
@media (max-width:700px) {
  .grid {display:block}
  .player {padding:14px}
  .tabs {gap:3px; justify-content:space-between}
  .tabs button {font-size:.84rem; padding:12px 5px}
}
</style></head>
<body><main>
<header><strong>Basic Pitch</strong><span>$bpm BPM &nbsp;·&nbsp; $notes notes</span></header>
<h1>$title</h1>
<section class="player" aria-label="Compare performances">
<div class="tabs">
<button aria-pressed="false" aria-controls="before">A &nbsp; First pass</button>
<button aria-pressed="true" aria-controls="after">B &nbsp; Performance</button>
$source_tab
</div>
<audio id="before" aria-label="First pass" controls hidden preload="metadata" src="before.mp3"></audio>
<audio id="after" aria-label="Performance" controls preload="metadata" src="performance.mp3"></audio>
$source_audio
<label class="repeat"><input type="checkbox" id="repeat">Repeat selected passage <span id="selected"></span></label>
<p>Switch versions at the same point in the song. A and B share the same bass and drums.</p>
<p role="alert" hidden>Playback failed. Keep the audio files beside this page and extract the entire ZIP if needed.</p>
</section>
$corrections
$evaluation
<div class="grid"><section class="cues">
<h2>$heading</h2>
$cues
<a href="comparison.mp3">Play the clips in pairs, A then B ↗</a>
</section>
<section><h2>Notes by track</h2>
<table><thead><tr><th>Track</th><th>First pass</th><th>Final</th><th>Change</th></tr></thead>
<tbody>$rows</tbody></table></section></div>
<nav aria-label="Downloads">
<a href="performance.mid" download>Download MIDI ↓</a><a href="before.mid" download>First pass MIDI</a>
<a href="performance.csv" download>Note events</a>
<a href="riffs.json" download>Repeated phrases</a><a href="review.json" download>Review data</a>
</nav>
</main>
<script>
const tabs = document.querySelectorAll('.tabs button');
const cues = document.querySelectorAll('[data-time]');
const warning = document.querySelector('[role=alert]');
const repeat = document.getElementById('repeat');
const selected = document.getElementById('selected');
let passage = null;
let active = document.getElementById('after');
function highlight() {
  for (const cue of cues) {
    const offset = active.currentTime - Number(cue.dataset.time);
    const duration = Number(cue.dataset.duration) || $duration;
    cue.setAttribute('aria-current', String(offset >= 0 && offset < duration));
  }
}
function jump(time, play) {
  warning.hidden = true;
  active.currentTime = Math.min(time, active.duration || Infinity);
  highlight();
  if (play) active.play().catch(error => {
    if (error.name !== 'AbortError') warning.hidden = false;
  });
}
for (const tab of tabs) tab.onclick = () => {
  const next = document.getElementById(tab.getAttribute('aria-controls'));
  if (next === active) return;
  const previous = active;
  const playing = !previous.paused;
  previous.pause();
  previous.hidden = true;
  active = next;
  active.hidden = false;
  if (active.volume !== previous.volume) active.volume = previous.volume;
  active.muted = previous.muted;
  active.playbackRate = previous.playbackRate;
  for (const button of tabs) button.setAttribute('aria-pressed', String(button === tab));
  jump(previous.currentTime, playing);
};
for (const cue of cues) cue.onclick = () => {
  passage = {start: Number(cue.dataset.time), duration: Number(cue.dataset.duration) || $duration};
  selected.textContent = cue.querySelector('b').textContent.replace('▶', '').trim();
  jump(passage.start, true);
};
repeat.onchange = () => {
  if (!repeat.checked) return;
  if (!passage) Array.from(cues).find(cue => !cue.closest('details:not([open])'))?.click();
  else jump(passage.start, true);
};
for (const player of document.querySelectorAll('audio')) {
  player.ontimeupdate = () => {
    if (player !== active) return;
    if (passage && repeat.checked && !active.paused && active.currentTime >= passage.start + passage.duration) {
      jump(passage.start, true);
    } else highlight();
  };
  player.onended = () => {
    if (player === active && passage && repeat.checked && passage.start < player.duration) jump(passage.start, true);
  };
}
highlight();
</script>
</body></html>
""")
