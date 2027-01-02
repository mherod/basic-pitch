"""Write a self-contained listening interface for the files in a performance package."""

from html import escape
from pathlib import Path
import re
from string import Template
from typing import Any, Dict, List, Mapping, Optional, Sequence
from urllib.parse import quote

_TAKES = {
    "check": "Differs from the other takes, but the recording repeats",
    "varied": "The recording varies here",
    "consistent": "Consistent",
    "unclear": "Too little evidence",
}


def _cue(start: float, tracks: str, duration: Optional[float] = None, part: str = "", stem: str = "") -> str:
    minutes, tenths = divmod(round(start * 10), 600)
    label = f"{minutes}:{tenths / 10:04.1f}"
    window = f' data-duration="{float(duration)}"' if duration is not None else ""
    solo = f' data-stem="{escape(stem)}"' if stem else ""
    title = f"<em>{escape(part)}</em>" if part else ""
    return (
        f'<button data-time="{start}"{window}{solo} aria-current="false"><b>▶ &nbsp;{label}</b>'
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
    if key.endswith("_db"):
        return f"{value:.1f} dB"
    return f"{value:.2f}" if key in ("timing", "pitch") else f"{value:.0%}"


_BASIC = (
    ("", "lag_ms", "Attack offset"),
    ("", "timing", "Attack match"),
    ("", "pitch", "Pitch match"),
    ("", "coverage", "Sound coverage"),
)
_MELODY = (
    ("melody", "within_50_cents", "Melody within 50 cents"),
    ("melody", "slides_within_50_cents", "Slides within 50 cents"),
    ("melody", "octave_errors", "Wrong octave"),
)
_VOICE = (
    ("sound", "tone_db", "Tone difference"),
    ("sound", "shape_db", "Attack shape difference"),
    ("sound", "level_db", "Level difference"),
)
_DRUMS = (
    ("hits", "tone_db", "Hit tone difference"),
    ("hits", "decay_db", "Hit decay difference"),
    ("hits", "level_db", "Hit level difference"),
)
_ROWS = {"melody": _BASIC + _MELODY + _VOICE, "bass": _BASIC + _MELODY, "drums": _BASIC + _DRUMS}


def _metrics(name: str, comparison: Mapping[str, Any]) -> str:
    rows = []
    for group, key, label in _ROWS.get(comparison.get("role", ""), _BASIC):
        sides = [comparison[side].get(group, {}) if group else comparison[side] for side in ("before", "after")]
        if group and not any(key in side for side in sides) or comparison.get("role") == "drums" and key == "pitch":
            continue
        left, right = (_metric(key, side.get(key)) for side in sides)
        rows.append(f"<tr><th scope='row'>{label}</th><td>{left}</td><td>{right}</td></tr>")
    return (
        f'<table aria-label="{escape(name)} compared with the recording">'
        f"<thead><tr><th>{escape(name)}</th><th>A · First pass</th><th>B · Final</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table>"
    )


def _stem(name: str, data: Mapping[str, Any]) -> str:
    """Show one separated stem, the tracks made from it, and any doubt about the comparison."""
    label = name.capitalize()
    unclear = data["status"] == "ambiguous"
    tracks = " + ".join(data["tracks"]) or "No tracks"
    notes = []
    if unclear:
        notes.append(f"Cannot judge this stem. {'. '.join(data['notes'])}.")
    if data["leakage_seconds"] >= 1:
        notes.append(f"Ignored {data['leakage_seconds']:.0f} s where another instrument leaks into this stem.")
    if data["role"] == "drums":
        missing = len(data["after"].get("hits", {}).get("missing", ()))
        notes.append(f"{missing} clear attacks without a hit." if missing else "No clear attack is missing a hit.")
    return (
        f"<details><summary>{escape(label)}{' · unclear' if unclear else ''}</summary>"
        f"<p>Plays {escape(tracks)}. {escape(' '.join(notes))}</p>{_metrics(label, data)}</details>"
    )


def _trial(sound: str, note: str, file: str, stem: str) -> str:
    """Let the listener switch to a sound that is not in the performance, at the same point in the song."""
    return (
        f'<button data-file="{escape(quote(file))}" data-stem="{escape(stem)}" data-label="{escape(sound)}">'
        f"<b>▶ &nbsp;{escape('Full mix' if stem == 'mix' else stem.capitalize())}</b>"
        f"<span><em>{escape(sound)}</em>{escape(note)}</span></button>"
    )


def _choices(choices: Mapping[str, Any], auditions: Sequence[Mapping[str, str]]) -> str:
    """Explain how each stem was split and which sounds play it."""
    rows: List[str] = []
    for stem, choice in choices.get("routes", {}).items():
        for trial in sorted(choice["trials"], key=lambda t: not t["chosen"]):
            status = "Chosen" if trial["chosen"] else "Not used"
            rows.append(
                f"<tr><th scope='row'>{escape(stem.capitalize())} · {escape(trial['route'])}</th>"
                f"<td>{escape(trial['reason'])}</td><td>{status}</td></tr>"
            )
    for edit in choices.get("edits", []):
        parts = [f"{edit[key]} {key}" for key in ("added", "removed", "joined", "changed") if edit.get(key)]
        rows.append(
            f"<tr><th scope='row'>{escape(edit['track'])} · {escape(edit['edit'])}</th>"
            f"<td>{escape(edit['reason'])}. {', '.join(parts)}</td>"
            f"<td>{'Kept' if edit['accepted'] else 'Not used'}</td></tr>"
        )
    for stem, choice in choices.get("sounds", {}).items():
        for trial in choice["trials"]:
            status = "Chosen" if trial["chosen"] else "Not used"
            rows.append(
                f"<tr><th scope='row'>{escape(stem.capitalize())} · {escape(trial['sound'])}</th>"
                f"<td>{escape(trial['reason'])}</td><td>{status}</td></tr>"
            )
    if not rows and not auditions:
        return ""
    table = f"<table class='choices'><tbody>{''.join(rows)}</tbody></table>" if rows else ""
    listen = "".join(_trial(a["sound"], a["note"], a["file"], a["stem"]) for a in auditions)
    if listen:
        listen = f"<h3>Hear the other sounds</h3>{listen}"
    return f"""
<details class="corrections cues">
<summary>Parts, hits and sounds chosen by comparing each with its stem</summary>
<p>Measurements narrow these down. Your ears decide.</p>
{table}{listen}
</details>"""


def _repeats(groups: Sequence[Mapping[str, Any]]) -> str:
    """List each take of a repeated phrase, with the uncertain ones first."""
    checked = [group for group in groups if group.get("takes")]
    if not checked:
        return ""

    def doubts(group: Mapping[str, Any]) -> int:
        return sum(take["status"] == "check" for take in group["takes"])

    blocks = []
    for group in sorted(checked, key=lambda g: (-doubts(g), -len(g["takes"])))[:12]:
        rows = []
        for index, take in enumerate(group["takes"], start=1):
            scores = [
                f"{label} {take[key]:.2f}"
                for key, label in (("source", "recording"), ("played_peers", "other takes"))
                if take[key] is not None
            ]
            text = " · ".join([_TAKES[take["status"]], *scores])
            rows.append(_cue(float(take["start"]), text, group["duration"], f"Take {index}", group["stem"]))
        doubt = f" · {doubts(group)} to check" if doubts(group) else ""
        title = f"{group['track']} · {len(rows)} takes of {group['duration']:.1f} s{doubt}"
        blocks.append(f"<details><summary>{escape(title)}</summary>{''.join(rows)}</details>")
    return f"""
<details class="corrections cues">
<summary>Repeated phrases · {len(checked)} compared, {sum(map(doubts, checked))} to check</summary>
<p>Each take is compared with its own moment in the recording and with the other takes. 1 is an exact match.</p>
{''.join(blocks)}
</details>"""


def _chips(stems: Mapping[str, Any], local_source: bool) -> str:
    """Offer each stem's solo files beside the full mix."""
    chips = []
    for name, data in stems.items():
        files = dict(data.get("auditions", {}))
        if not files:
            continue
        if local_source:
            files["source"] = f"stems/{name}-source.mp3"
        links = "".join(f' data-{key}="{escape(quote(file))}"' for key, file in files.items())
        label = escape(name.capitalize() + (" · unclear" if data["status"] == "ambiguous" else ""))
        chips.append(f'<button aria-pressed="false" data-listen="{escape(name)}"{links}>{label}</button>')
    if not chips:
        return ""
    source = ' data-source="source.mp3"' if local_source else ""
    mix = (
        '<button aria-pressed="true" data-listen="mix" data-before="before.mp3" '
        f'data-after="performance.mp3"{source}>Full mix</button>'
    )
    return f'<div class="listen" role="group" aria-label="Listen to">{mix}{"".join(chips)}</div>'


def _mixer(mixes: Sequence[Mapping[str, Any]]) -> str:
    """Link to the mixer, opened on its first mixes."""
    if not mixes:
        return ""
    links = "".join(f'<a href="mixer/index.html#{escape(mix["key"])}">{escape(mix["name"])}</a>' for mix in mixes[:3])
    return f'<div class="mixer"><b>Mix the parts yourself</b>{links}</div>'


def _evaluation(data: Dict[str, Any]) -> str:
    issues = "".join(
        _cue(float(issue["start"]), issue["reason"], issue["duration"], issue["part"], issue.get("stem", "mix"))
        for issue in data["issues"][:5]
    )
    if not issues:
        issues = "<p>No passages flagged. Subtle differences may still be audible.</p>"
    parts = "".join(_stem(name, comparison) for name, comparison in data.get("stems", {}).items())
    if parts:
        parts = f"<h3>Each stem compared with its own tracks</h3>{parts}"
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
        rows.append(
            _cue(float(attempt["start"]), attempt["reason"], attempt["duration"], label, attempt.get("stem", ""))
        )
    return f"""
<details class="corrections cues">
<summary>Correction pass · {kept} kept · {len(attempts) - kept} rejected</summary>
<p>Select a time to hear that passage in the active version. A is the first pass and B is the final performance.
Rejected edits are never included in playback.</p>
{''.join(rows)}
</details>"""


def write_review_page(
    output: Path,
    title: str,
    review: Dict[str, Any],
    *,
    local_source: bool = False,
    repeats: Sequence[Mapping[str, Any]] = (),
    auditions: Sequence[Mapping[str, str]] = (),
    mixes: Sequence[Mapping[str, Any]] = (),
) -> None:
    """Keep user-supplied strings in escaped text nodes and all media URLs relative.

    The archived page never mentions the source audio, or sounds that are only saved locally.
    """
    tracks = review["tracks"]
    stems = (review.get("evaluation") or {}).get("stems", {})
    notes = sum(part["after"]["notes"] for part in tracks.values() if part["after"])
    page = _PAGE.substitute(
        title=escape(re.sub(r"\s+\[[A-Za-z0-9_-]{11}\]$", "", title)),
        bpm=f'{review["bpm"]:.6g}',
        notes=f"{notes:,}",
        heading="Jump to a change" if review["changed"] else "Both versions match",
        chips=_chips(stems, local_source),
        mixer=_mixer(mixes),
        choices=_choices(review.get("choices") or {}, auditions),
        repeats=_repeats(repeats),
        trial_tab='<button aria-pressed="false" aria-controls="trial" hidden></button>' if auditions else "",
        trial_audio=(
            '<audio id="trial" aria-label="Another sound" controls hidden preload="metadata"></audio>'
            if auditions
            else ""
        ),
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
.tabs button:disabled {opacity:.4; cursor:default; background:transparent}
[hidden] {display:none !important}
.listen {display:flex; flex-wrap:wrap; gap:6px; margin-bottom:12px; padding-bottom:12px;
  border-bottom:1px solid #35464f}
.listen button {border:1px solid #526267; border-radius:99px; padding:6px 13px; font-size:.84rem; color:#d0dddf}
.listen button:hover {background:#293942}
.listen [aria-pressed=true],.listen [aria-pressed=true]:hover {
  background:#e9f6ef; border-color:#e9f6ef; color:#15262c
}
.mixer {display:flex; flex-wrap:wrap; align-items:center; gap:6px; margin-top:14px; padding-top:14px;
  border-top:1px solid #35464f; font-size:.84rem}
.mixer b {margin-right:8px}
.mixer a {color:#acedd7; text-decoration:none; border:1px solid #526267; border-radius:99px; padding:6px 13px}
.mixer a:hover {background:#293942}
h3 {font-size:.92rem; margin:20px 0 6px}
.corrections details {border-top:1px solid #d7dcd7}
.corrections details summary {padding:10px 0}
.choices td {text-align:left}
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
$chips
<div class="tabs">
<button aria-pressed="false" aria-controls="before">A &nbsp; First pass</button>
<button aria-pressed="true" aria-controls="after">B &nbsp; Performance</button>
$source_tab
$trial_tab
</div>
<audio id="before" aria-label="First pass" controls hidden preload="metadata" src="before.mp3"></audio>
<audio id="after" aria-label="Performance" controls preload="metadata" src="performance.mp3"></audio>
$source_audio
$trial_audio
<label class="repeat"><input type="checkbox" id="repeat">Repeat selected passage <span id="selected"></span></label>
<p>Switch versions at the same point in the song. A and B share the same bass and drum hits.
B can use a different drum kit. A stem's solo versions are equally loud.</p>
<p role="alert" hidden>Playback failed. Keep the audio files beside this page and extract the entire ZIP if needed.</p>
$mixer
</section>
$corrections
$choices
$repeats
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
<a href="probes.json" download>Every check and edit</a>
</nav>
</main>
<script>
const tabs = Array.from(document.querySelectorAll('.tabs button'));
const chips = Array.from(document.querySelectorAll('[data-listen]'));
const players = document.querySelectorAll('audio');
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
const tabOf = player => tabs.find(tab => tab.getAttribute('aria-controls') === player.id);
function show(next) {
  if (next === active) return;
  const previous = active;
  previous.pause();
  previous.hidden = true;
  active = next;
  active.hidden = false;
  if (active.volume !== previous.volume) active.volume = previous.volume;
  active.muted = previous.muted;
  active.playbackRate = previous.playbackRate;
  for (const button of tabs) button.setAttribute('aria-pressed', String(button === tabOf(active)));
}
// Every version changes to the same stem, so the tabs still compare like with like.
function listen(name) {
  const chip = chips.find(button => button.dataset.listen === name);
  if (!chip || chip.getAttribute('aria-pressed') === 'true') return;
  active.pause();
  for (const player of players) {
    const file = chip.dataset[player.id];
    tabOf(player).disabled = !file;
    if (player.id === 'trial') tabOf(player).hidden = true;
    if (file) player.src = file;
    else player.removeAttribute('src');
  }
  for (const button of chips) button.setAttribute('aria-pressed', String(button === chip));
  if (tabOf(active).disabled) show(document.getElementById(chip.dataset.after ? 'after' : 'before'));
}
for (const tab of tabs) tab.onclick = () => {
  const time = active.currentTime;
  const playing = !active.paused;
  show(document.getElementById(tab.getAttribute('aria-controls')));
  jump(time, playing);
};
for (const chip of chips) chip.onclick = () => {
  const time = active.currentTime;
  const playing = !active.paused;
  listen(chip.dataset.listen);
  jump(time, playing);
};
for (const trial of document.querySelectorAll('[data-file]')) trial.onclick = () => {
  const time = active.currentTime;
  const player = document.getElementById('trial');
  listen(trial.dataset.stem);
  player.src = trial.dataset.file;
  tabOf(player).textContent = trial.dataset.label;
  tabOf(player).disabled = tabOf(player).hidden = false;
  show(player);
  jump(time, true);
};
for (const cue of cues) cue.onclick = () => {
  passage = {start: Number(cue.dataset.time), duration: Number(cue.dataset.duration) || $duration};
  selected.textContent = cue.querySelector('b').textContent.replace('▶', '').trim();
  listen(cue.dataset.stem);
  jump(passage.start, true);
};
repeat.onchange = () => {
  if (!repeat.checked) return;
  if (!passage) Array.from(cues).find(cue => !cue.closest('details:not([open])'))?.click();
  else jump(passage.start, true);
};
for (const player of players) {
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
