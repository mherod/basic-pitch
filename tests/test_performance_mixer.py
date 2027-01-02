"""Each part has one source at a time, on one clock, at the level it has in the song. All sounds are synthetic."""

import base64
from contextlib import contextmanager
import json
from pathlib import Path
import shutil
import subprocess
from typing import Any, Dict, Iterator, List, Mapping, Sequence, Tuple

import numpy as np
import pretty_midi
import pytest
import soundfile as sf
from scipy import signal

from basic_pitch import performance_mixer as mixer
from basic_pitch.performance_mixer import (
    LEAD,
    MARK,
    RATE,
    check_mixer,
    check_mixes,
    check_owners,
    choose_mixes,
    midi_edition,
    other_guitar,
    save_mixer,
)
from basic_pitch.performance_picks import plain_guitar, rock_guitars
from basic_pitch.performance_stems import StemReference, measure_loudness
from performance_synth import beat, fit, line, melody, play, song

SECONDS = 6.0
FRAMES = round(SECONDS * RATE)
needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="Needs FFmpeg")


def _decode(data: bytes) -> np.ndarray:
    command = ["ffmpeg", "-v", "error", "-f", "mp3", "-i", "-", "-f", "f32le", "-"]
    raw = subprocess.run(command, input=data, stdout=subprocess.PIPE, check=True).stdout
    return np.frombuffer(raw, dtype="<f4").reshape(-1, 2)


def _unpack(folder: Path, info: Mapping[str, Any], frames: int = FRAMES) -> np.ndarray:
    """Read a source as the page does: find the click, drop everything before the music, restore the level."""
    data = base64.b64decode((folder / "tracks" / f"{info['id']}.js").read_text().split('"')[3], validate=True)
    assert len(data) == info["bytes"]
    wave = _decode(data)
    start = int(np.argmax(np.abs(wave[:LEAD, 0]))) + LEAD - MARK
    return np.asarray(wave[start : start + frames] * info["gain"])


def _tracks() -> List[pretty_midi.Instrument]:
    lead = line("Lead vocal", melody(8), 53)
    harmony = line("Vocal harmony", [(key + 4, start, end) for key, start, end in melody(8)], 52)
    bass = line("Bass", [(40, 0.2 + i, 0.9 + i) for i in range(5)], 85)
    extra = line("Telephone", [(84, 2.0, 2.4)], 81)
    return [lead, harmony, bass, beat(2), extra]


def _build(tmp_path: Path, stems: bool = False, sounds: bool = False) -> Tuple[Path, Dict[str, Any], Dict[str, Any]]:
    midi = song(*_tracks())
    owners: Dict[str, Sequence[str]] = {
        "vocals": ("Lead vocal", "Vocal harmony"),
        "bass": ("Bass",),
        "drums": ("Drums",),
    }
    by_name = {track.name: track for track in midi.instruments}
    references, stems_dir = [], None
    for stem, names in owners.items():
        # The recording is louder than the MIDI, and its singer is quieter than the MIDI voice.
        gain = 0.8 if stem == "vocals" else 2.0
        wave = gain * fit(play(midi, [by_name[name] for name in names], RATE), SECONDS, RATE)
        references.append(StemReference(stem, wave, RATE, tuple(names), tuple(names)))
        if stems:
            stems_dir = tmp_path / "stems"
            stems_dir.mkdir(exist_ok=True)
            sf.write(str(stems_dir / f"{stem}.wav"), np.stack([wave, 0.5 * wave], axis=1), RATE, subtype="FLOAT")
    voice = {"vocals": owners["vocals"]}
    local = midi_edition(midi, voice, {"vocals": "Source voice"}, tmp_path / "x.sf2", like="original")
    folder = tmp_path / "mixer"
    page = save_mixer(folder, "Song", midi, references, stems_dir, {"sampled": local} if sounds else None)
    return folder, page, json.loads((folder / "balance.json").read_text())


@pytest.fixture(autouse=True)
def synth(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mixer, "play_tracks", play)


def _sources(page: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    return {row["key"]: row["sources"] for row in page["rows"]}


@needs_ffmpeg
def test_an_original_voice_replaces_every_midi_voice(tmp_path: Path) -> None:
    folder, page, balance = _build(tmp_path)
    assert balance["band_tracks"] == ["Drums", "Bass", "Telephone"]
    assert balance["parts_minus_band_dbfs"] < -90
    assert balance["parts"]["vocals"]["midi"]["tracks"] == ["Lead vocal", "Vocal harmony"]
    first = page["presets"][0]
    assert first["name"] == "Original vocals + MIDI band"
    assert first["parts"] == {"vocals": "original", "drums": "midi", "bass": "midi", "unassigned": "midi"}
    # The finished file is the band without a voice, plus the original voice, and nothing else.
    sources = _sources(page)
    parts = [_unpack(folder, sources[part][source]) for part, source in first["parts"].items()]
    mixed = _decode((folder / "original-vocals.mp3").read_bytes())[:FRAMES] / balance["mixes"]["original"]["gain"]
    assert np.std(np.sum(parts, axis=0) - mixed) < 0.03 * np.std(mixed)


@needs_ffmpeg
def test_stems_share_one_gain_and_midi_parts_keep_theirs(tmp_path: Path) -> None:
    folder, page, balance = _build(tmp_path)
    sources = _sources(page)
    midi = song(*_tracks())
    by_name = {track.name: track for track in midi.instruments}
    bass = fit(play(midi, [by_name["Bass"]], RATE), SECONDS, RATE)
    assert np.std(_unpack(folder, sources["bass"]["midi"])[:, 0]) == pytest.approx(np.std(bass), rel=0.02)
    gains = {
        part: np.std(_unpack(folder, sources[part]["original"])[:, 0]) / recorded
        for part, recorded in {
            "bass": 2.0 * np.std(bass),
            "drums": 2.0 * np.std(fit(play(midi, [by_name["Drums"]], RATE), SECONDS, RATE)),
        }.items()
    }
    change = 10 ** (balance["recording_to_midi_db"] / 20)
    assert list(gains.values()) == pytest.approx([change, change], rel=0.02)
    # The band is 6 dB louder in the recording, so its stems come down by about that much.
    assert balance["recording_to_midi_db"] == pytest.approx(-6, abs=1)
    voice = balance["parts"]["vocals"]
    assert voice["original"]["lufs"] < voice["midi"]["lufs"] - 5


@needs_ffmpeg
def test_stereo_stems_and_local_sounds_become_choices(tmp_path: Path) -> None:
    folder, page, balance = _build(tmp_path, stems=True, sounds=True)
    sources = _sources(page)
    wave = _unpack(folder, sources["vocals"]["original"])
    assert np.std(wave[:, 1]) == pytest.approx(0.5 * np.std(wave[:, 0]), rel=0.03)
    assert sources["vocals"]["sampled"]["label"] == "Source voice" and "sampled" not in sources["drums"]
    # A local sound stands as far above the band as the recorded voice does.
    voice = balance["parts"]["vocals"]
    assert voice["sampled"]["lufs"] == pytest.approx(voice["original"]["lufs"], abs=0.3)
    assert [mix["key"] for mix in page["presets"][:2]] == ["original", "sampled"]
    assert page["presets"][1]["name"] == "Source voice + MIDI band"


def test_an_automatic_filename_never_overwrites_a_named_stem() -> None:
    names = mixer.name_files(["Lead guitar", "part_1", "Гитара", "part_3", "bass"])
    assert names["part_1"] == "part_1" and names["part_3"] == "part_3" and names["bass"] == "bass"
    assert len(set(names.values())) == len(names) == 5


@needs_ffmpeg
def test_a_saved_stem_can_have_any_name(tmp_path: Path) -> None:
    midi = song(line("Lead guitar", melody(8), 30), line("Гитара", melody(8), 25))
    wave = fit(play(midi, midi.instruments[:1], RATE), SECONDS, RATE)
    references = [StemReference(n.lower(), wave, RATE, (n,), (n,)) for n in ("Lead guitar", "Гитара")]
    page = save_mixer(tmp_path / "mixer", "Song", midi, references)
    assert [row["label"] for row in page["rows"]] == ["Lead guitar", "Гитара"]
    files = {source["id"] for row in page["rows"] for source in row["sources"].values()}
    assert len(files) == 4 and all((tmp_path / "mixer" / "tracks" / f"{name}.js").exists() for name in files)


@needs_ffmpeg
def test_both_guitar_sounds_stay_selectable_with_the_same_notes(tmp_path: Path) -> None:
    """A score picks the sound in the performance. It does not decide what a listener can choose."""
    chords = [(key, 0.2 + i, 0.3 + i + 0.5 * (i % 2)) for i in range(5) for key in (52, 59, 64)]
    guitar = line("Guitar", chords, 25)
    guitar.control_changes = [pretty_midi.ControlChange(10, 40, 0), pretty_midi.ControlChange(7, 90, 0)]
    rock = rock_guitars(guitar, 0.25)
    sounds = {part.name: part.program for part in rock}
    edit = {"edit": "Rock sounds", "accepted": True, "track": "Guitar", "sounds": sounds}
    older, edit = edit, {**edit, "replaces": "Acoustic Guitar (steel)"}
    for tracks, edits, expected in ((rock, [edit], "default"), ([guitar], [], "rock")):
        midi = song(*tracks, line("Bass", [(40, 0.5, 4.5)], 33), line("Lead vocal", melody(8), 53))
        names = tuple(track.name for track in tracks)
        found = other_guitar(midi, names, edits)
        assert found is not None and found[0] == expected
        owners = {"guitar": names, "bass": ("Bass",), "vocals": ("Lead vocal",)}
        references = [
            StemReference(stem, fit(play(midi, tracks, RATE), SECONDS, RATE), RATE, owned, owned)
            for stem, owned in owners.items()
        ]
        page = save_mixer(tmp_path / expected, "Song", midi, references, None, dict([found]))
        assert list(_sources(page)["guitar"]) == ["original", "midi", expected]
        mixes = {mix["key"]: mix["parts"] for mix in page["presets"]}
        assert mixes[f"original-{expected}"] == {"vocals": "original", "guitar": expected, "bass": "midi"}
        balance = json.loads((tmp_path / expected / "balance.json").read_text())["parts"]["guitar"]
        assert balance[expected]["lufs"] == pytest.approx(balance["midi"]["lufs"], abs=0.2)
    # An older package does not say what its guitar played before, so it has no second sound to offer.
    assert other_guitar(song(*rock), list(sounds)) is None and other_guitar(song(*rock), list(sounds), [older]) is None
    plain = plain_guitar(rock, 25)
    assert [(note.pitch, note.start, note.end) for note in plain.notes] == chords
    assert {(control.number, control.value) for control in plain.control_changes} == {(10, 40), (7, 90)}


def test_a_mix_says_which_parts_it_leaves_out() -> None:
    parts = {"vocals": {"original", "midi"}, "piano": {"original"}, "bass": {"midi", "original"}}
    mixes = {mix["key"]: mix for mix in choose_mixes(parts)}
    assert mixes["original"]["missing"] == ["piano"] and mixes["source"]["missing"] == []
    # Leaving out the voice is what this mix is for. Leaving out the piano is not.
    assert mixes["instrumental"]["missing"] == ["piano"]
    for chosen, message in (
        (dict.fromkeys(parts, "midi"), "needs the midi version of piano"),
        ({"vocals": "midi"}, "must choose"),
        (dict.fromkeys(parts), "must choose"),
    ):
        with pytest.raises(ValueError, match=message):
            check_mixes([{"key": "a", "name": "A", "parts": chosen}], parts)
    with pytest.raises(ValueError, match="repeats"):
        check_mixes([mixes["source"], {**mixes["source"], "key": "again"}], parts)


def test_a_vocal_stem_without_singing_gets_instrumental_mixes() -> None:
    parts = {part: {"original", "midi"} for part in ("vocals", "drums", "bass", "other")}
    mixes = {mix["key"]: mix["name"] for mix in choose_mixes(parts, sung=False)}
    assert mixes["original"] == "Original vocal effects + MIDI band"
    assert mixes["keys"] == "Original other instruments + MIDI band" and mixes["drums"] == "MIDI drums + original band"
    assert "instrumental" not in mixes


def test_every_track_has_exactly_one_part() -> None:
    check_owners({"vocals": ["Vocals", "Gliding lead"], "bass": ["Bass"]}, ["Bass", "Vocals", "Gliding lead"])
    with pytest.raises(ValueError, match="Gliding lead belongs to both vocals and other"):
        check_owners({"vocals": ["Gliding lead"], "other": ["Gliding lead"]}, ["Gliding lead"])
    with pytest.raises(ValueError, match="No part holds these tracks: Gliding lead"):
        check_owners({"vocals": ["Vocals"]}, ["Vocals", "Gliding lead"])
    with pytest.raises(ValueError, match="No track has these names: Choir"):
        check_owners({"vocals": ["Choir"]}, ["Vocals"], whole=False)


@needs_ffmpeg
def test_one_fader_can_hold_several_stems_and_tracks(tmp_path: Path) -> None:
    midi = song(*_tracks())
    by_name = {track.name: fit(play(midi, [track], RATE), SECONDS, RATE) for track in midi.instruments}
    references = [
        StemReference(stem, by_name[name], RATE, (), ())
        for stem, name in (("vocals", "Lead vocal"), ("other", "Telephone"), ("bass", "Bass"), ("drums", "Drums"))
    ]
    effects = {"key": "effects", "label": "Effects", "original": ["vocals", "other"]}
    effects["midi"] = ["Lead vocal", "Telephone"]
    rhythm = {"key": "rhythm", "label": "Rhythm", "original": ["bass", "drums"]}
    rhythm["midi"] = ["Bass", "Drums", "Vocal harmony"]
    options: Dict[str, Any] = {"parts": [effects, rhythm], "cues": [[0.5, 2.5, "Start"]]}
    options["library"] = "../All songs.html"
    page = save_mixer(tmp_path / "mixer", "Song", midi, references, **options)
    assert [row["label"] for row in page["rows"]] == ["Effects", "Rhythm"] and page["cues"] == options["cues"]
    change = json.loads((tmp_path / "mixer" / "balance.json").read_text())["recording_to_midi_db"]
    found = _unpack(tmp_path / "mixer", page["rows"][0]["sources"]["original"])[:, 0]
    both = (by_name["Lead vocal"] + by_name["Telephone"]) * 10 ** (change / 20)
    assert np.std(found - both) < 0.03 * np.std(both)
    for link in ("https://example.com/a.html", "//example.com/a.html", "javascript:a.html"):
        with pytest.raises(ValueError, match="relative path"):
            save_mixer(tmp_path / "link", "Song", midi, references, **{**options, "library": link})
    rhythm["original"] = ["bass"]
    with pytest.raises(ValueError, match="No part holds these tracks: drums"):
        save_mixer(tmp_path / "lost", "Song", midi, references, **options)


@needs_ffmpeg
def test_a_check_finds_lost_files_and_doubled_tracks(tmp_path: Path) -> None:
    folder, page, balance = _build(tmp_path)
    assert check_mixer(folder) == []
    balance["parts"]["bass"]["midi"]["tracks"].append("Vocal harmony")
    (folder / "balance.json").write_text(json.dumps(balance))
    page["cues"].append([2.0, 90.0, "Encore"])
    page["presets"][0]["parts"]["bass"] = "sampled"
    (folder / "mixer.json").write_text(json.dumps(page))
    (folder / "original-vocals.mp3").unlink()
    (folder / "tracks" / "bass-midi.js").write_bytes(b"cut")
    problems = check_mixer(folder)
    assert len(problems) == 5
    for text in ("bass-midi.js", "original-vocals.mp3", "Vocal harmony plays in both", "sampled version", "Encore"):
        assert any(text in problem for problem in problems), text


def test_mixes_use_only_sources_that_exist() -> None:
    every = {part: {"original", "midi"} for part in ("vocals", "drums", "bass", "other")}
    mixes = {mix["key"]: mix["parts"] for mix in choose_mixes(every)}
    assert mixes["original"] == {**mixes["midi"], "vocals": "original"}
    assert mixes["reverse"] == {**mixes["source"], "vocals": "midi"}
    assert mixes["instrumental"] == {**mixes["midi"], "vocals": None}
    assert "sampled" not in mixes and "sounds" not in mixes
    assert [mix["key"] for mix in choose_mixes({"drums": {"original", "midi"}})] == ["midi", "source"]
    # A telephone that no stem holds is silent when every part comes from the recording.
    assert {m["key"]: m["parts"] for m in choose_mixes({**every, "unassigned": {"midi"}})}["source"][
        "unassigned"
    ] is None


@needs_ffmpeg
def test_the_click_removes_the_delay_of_the_encoder(tmp_path: Path) -> None:
    (tmp_path / "tracks").mkdir()
    wave = np.zeros((2 * RATE, 2), dtype=np.float32)
    wave[2206, 0], wave[-514, 1] = 0.57, 0.51
    info = mixer.pack_track(tmp_path / "tracks", "guitar-midi", wave)
    found = _unpack(tmp_path, info, len(wave))
    assert np.array_equal(np.argmax(np.abs(found), axis=0), np.argmax(wave, axis=0))
    assert np.max(np.abs(found[:500])) < 0.001
    for key, sound in (("../key", wave), ("guitar-midi", 0 * wave)):
        with pytest.raises(ValueError):
            mixer.pack_track(tmp_path / "tracks", key, sound)


@needs_ffmpeg
def test_loudness_keeps_a_known_difference() -> None:
    noise = 0.08 * np.random.default_rng(25).normal(size=(2 * RATE, 2)).astype(np.float32)
    assert measure_loudness(noise * 10 ** (-4.7 / 20)) - measure_loudness(noise) == pytest.approx(-4.7, abs=0.15)
    assert measure_loudness(np.zeros((2 * RATE, 2), dtype=np.float32)) <= -70


def test_a_title_cannot_end_the_script(tmp_path: Path) -> None:
    title = "</script><style>body{display:none}</style>"
    mixer.write_mixer_page(tmp_path / "index.html", {"title": title})
    page = (tmp_path / "index.html").read_text()
    assert title not in page and "\\u003c/script>" in page and "__SESSION__" not in page


@contextmanager
def _open(folder: Path, engine: str) -> Iterator[Any]:
    """Open the page of a mixer from disk. Skip the test without a browser, and fail it after a script error."""
    playwright = pytest.importorskip("playwright.sync_api")
    with playwright.sync_playwright() as runtime:
        try:
            browser = getattr(runtime, engine).launch()
        except playwright.Error as error:
            pytest.skip(f"No browser: {error}")
        page = browser.new_page(accept_downloads=True)
        errors: List[str] = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto((folder / "index.html").as_uri())
        yield page
        browser.close()
    assert not errors


def _wait(page: Any) -> None:
    """Wait until exactly the chosen sources play at their levels."""
    page.wait_for_function(
        """playbackError || (playing && !loading && scheduled.size === selected().length && selected().every(x => {
            const node = scheduled.get(x.key);
            return node?.info.id === x.info.id && Math.abs(node.vol.gain.value - x.level * x.info.gain) < .002;
        }))"""
    )
    assert not page.evaluate("playbackError"), page.evaluate("$('status').textContent")


def _check_export(page: Any, folder: Path, chosen: Sequence[Tuple[Mapping[str, Any], float]]) -> None:
    """Compare a WAV saved by the page with the sum of some sources at some levels."""
    with page.expect_download() as download:
        page.click("#save")
    download.value.save_as(str(folder.parent / "mix.wav"))
    wave, rate = sf.read(str(folder.parent / "mix.wav"), dtype="float32", always_2d=True)
    mixed = 0.92 * np.sum([level * _unpack(folder, source) for source, level in chosen], axis=0)
    mixed *= min(1.0, 0.96 / float(np.max(np.abs(mixed))))
    assert rate == RATE and wave.shape == mixed.shape
    lag = int(np.argmax(signal.correlate(wave[:, 0], mixed[:, 0], method="fft"))) - len(mixed) + 1
    assert lag == 0 and np.std(wave - mixed) < 0.02 * np.std(mixed)


@needs_ffmpeg
@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_a_browser_plays_every_source_on_one_clock(tmp_path: Path, engine: str) -> None:
    """Try every mix and compare an exported WAV with the sources."""
    folder, page_data, _ = _build(tmp_path, sounds=True)
    with _open(folder, engine) as page:
        for width in (320, 820, 1100):
            page.set_viewport_size({"width": width, "height": 800})
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), width
        choices = "[...document.querySelectorAll('[data-part=vocals] .choices button')].map(b => b.textContent)"
        assert page.evaluate(choices) == ["Original", "MIDI", "Source voice"]
        page.click("#play")
        _wait(page)
        assert page.evaluate("new Set([...scheduled.values()].map(node => node.start)).size") == 1
        page.click("#loop")
        for mix in page_data["presets"]:
            page.select_option("#preset", value=mix["key"])
            _wait(page)
            silent = [part for part, source in mix["parts"].items() if source is None]
            assert page.evaluate("rows.filter(r => level(r.key) === 0).map(r => r.key)") == silent
            assert page.is_visible("#missing") == bool(mix["missing"])
            assert ("Added effects" in str(page.text_content("#missing"))) == ("unassigned" in mix["missing"])
        page.click("#play")
        page.select_option("#preset", value="original")
        sources = _sources(page_data)
        _check_export(page, folder, [(sources[part][s], 1) for part, s in page_data["presets"][0]["parts"].items()])


@needs_ffmpeg
@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_layers_of_one_part_share_its_level_and_change_together(tmp_path: Path, engine: str) -> None:
    folder, page_data, _ = _build(tmp_path, sounds=True)
    sources = _sources(page_data)
    with _open(folder, engine) as page:

        def levels(part: str) -> Dict[str, float]:
            return {x["info"]["id"]: x["level"] for x in page.evaluate("selected()") if x["part"] == part}

        def press(part: str, button: str) -> None:
            page.click(f"[data-part={part}] {button}")

        def slide(target: str, value: int) -> None:
            page.locator(target).evaluate("(e, v) => {e.value = v; e.dispatchEvent(new Event('input'))}", value)

        # A part with one source has nothing to layer.
        assert not page.is_visible("[data-part=unassigned] .layer-toggle")
        press("vocals", ".layer-toggle")
        page.click("#layers-vocals .all-sources")
        press("drums", ".layer-toggle")
        press("drums", "[data-source=original]")
        voices = {sources["vocals"][s]["id"]: pytest.approx(1 / 3) for s in ("original", "midi", "sampled")}
        kits = {sources["drums"][s]["id"]: 0.5 for s in ("midi", "original")}
        assert levels("vocals") == voices and levels("drums") == kits
        assert page.input_value("#preset") == "custom"
        hidden = "[...document.querySelectorAll('.lane button,.layer-panel button,.layer-strip:not([hidden])')]"
        for width in (320, 375, 400, 600, 820, 960, 1100):
            page.set_viewport_size({"width": width, "height": 800})
            cut = f"{hidden}.filter(e => e.offsetWidth && (e.getBoundingClientRect().right > innerWidth + .5"
            cut += " || e.scrollWidth > e.clientWidth + 2)).map(e => e.outerHTML)"
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), width
            assert page.evaluate(cut) == [], width
        page.click("#play")
        _wait(page)
        # Every source starts at one time and one sample, and a removed one leaves the others alone.
        assert page.evaluate("new Set([...scheduled.values()].map(n => n.start + '/' + n.frame)).size") == 1
        press("vocals", "[data-source=sampled]")
        _wait(page)
        assert list(levels("vocals").values()) == [0.5, 0.5]
        press("vocals", "[data-source=sampled]")
        # A quick change of mind must not bring an old layer back.
        page.evaluate("for (let i = 0; i < 4; i++) ui.drums.options.original.click()")
        _wait(page)
        slide("#layers-vocals [data-layer=midi] input", -8)
        slide("[data-part=vocals] .fader input", -3)
        press("bass", ".mute")
        _wait(page)
        expected = {"original": 10 ** (-3 / 20) / 3, "midi": 10 ** (-11 / 20) / 3, "sampled": 10 ** (-3 / 20) / 3}
        assert levels("vocals") == {sources["vocals"][s]["id"]: pytest.approx(v) for s, v in expected.items()}
        page.click("#play")
        chosen = [(sources["vocals"][s], level) for s, level in expected.items()]
        chosen += [(sources["drums"][s], 0.5) for s in ("midi", "original")]
        _check_export(page, folder, [*chosen, (sources["unassigned"]["midi"], 1)])
        press("vocals", ".solo")
        assert all(bool(x["level"]) == (x["part"] == "vocals") for x in page.evaluate("selected()"))
        # The last layer stays, and turning layers off keeps the first one that was chosen.
        press("drums", "[data-source=midi]")
        press("drums", "[data-source=original]")
        assert list(levels("drums")) == [sources["drums"]["original"]["id"]]
        press("vocals", ".layer-toggle")
        assert list(levels("vocals")) == [sources["vocals"]["original"]["id"]]
        page.click("#reset")
        assert page.input_value("#preset") == page_data["presets"][0]["key"]
        assert page.evaluate("Object.values(state).every(s => !s.layers && !s.solo && !s.mute && s.db === 0)")
