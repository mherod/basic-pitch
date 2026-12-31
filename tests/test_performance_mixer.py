"""Each part has one source at a time, on one clock, at the level it has in the song. All sounds are synthetic."""

import base64
import json
from pathlib import Path
import shutil
import subprocess
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pretty_midi
import pytest
import soundfile as sf
from scipy import signal

from basic_pitch import performance_mixer as mixer
from basic_pitch.performance_mixer import LEAD, MARK, RATE, SourceSounds, choose_mixes, measure_loudness, save_mixer
from basic_pitch.performance_stems import StemReference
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
    local = SourceSounds(midi, tmp_path / "x.sf2", {"vocals": "Source voice"}) if sounds else None
    folder = tmp_path / "mixer"
    page = save_mixer(folder, "Song", midi, references, stems_dir, local)
    return folder, page, json.loads((folder / "balance.json").read_text())


@pytest.fixture(autouse=True)
def synth(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mixer, "play_tracks", play)


def _sources(page: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    return {row["key"]: row["sources"] for row in page["rows"]}


@needs_ffmpeg
def test_an_original_voice_replaces_every_midi_voice(tmp_path: Path) -> None:
    folder, page, balance = _build(tmp_path)
    assert balance["band_tracks"] == ["Bass", "Drums", "Telephone"]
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


@needs_ffmpeg
def test_a_saved_stem_can_have_any_name(tmp_path: Path) -> None:
    midi = song(line("Lead guitar", melody(8), 30), line("Гитара", melody(8), 25))
    wave = fit(play(midi, midi.instruments[:1], RATE), SECONDS, RATE)
    references = [StemReference(n.lower(), wave, RATE, (n,), (n,)) for n in ("Lead guitar", "Гитара")]
    page = save_mixer(tmp_path / "mixer", "Song", midi, references)
    assert [row["label"] for row in page["rows"]] == ["Lead guitar", "Гитара"]
    files = {source["id"] for row in page["rows"] for source in row["sources"].values()}
    assert len(files) == 4 and all((tmp_path / "mixer" / "tracks" / f"{name}.js").exists() for name in files)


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


@needs_ffmpeg
def test_a_browser_plays_every_source_on_one_clock(tmp_path: Path) -> None:
    """Open the page from disk, try every mix and compare an exported WAV with the sources."""
    playwright = pytest.importorskip("playwright.sync_api")
    folder, page_data, _ = _build(tmp_path, sounds=True)
    with playwright.sync_playwright() as runtime:
        try:
            browser = runtime.chromium.launch()
        except playwright.Error as error:
            pytest.skip(f"No browser: {error}")
        page = browser.new_page(accept_downloads=True)
        errors: List[str] = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto((folder / "index.html").as_uri())
        for width in (320, 820, 1100):
            page.set_viewport_size({"width": width, "height": 800})
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), width

        def ready() -> None:
            page.wait_for_function("playbackError || (playing && !loading && scheduled.size === rows.length)")
            assert not page.evaluate("playbackError"), page.evaluate("$('status').textContent")
            assert page.evaluate("selected().every(x => scheduled.get(x.key).info.id === x.info.id)")

        page.click("#play")
        ready()
        assert page.evaluate("new Set([...scheduled.values()].map(node => node.start)).size") == 1
        page.click("#loop")
        for mix in page_data["presets"]:
            page.select_option("#preset", value=mix["key"])
            ready()
            silent = [part for part, source in mix["parts"].items() if source is None]
            assert page.evaluate("rows.filter(r => level(r.key) === 0).map(r => r.key)") == silent
        page.click("#play")
        page.select_option("#preset", value="original")
        with page.expect_download() as download:
            page.click("#save")
        download.value.save_as(str(tmp_path / "mix.wav"))
        browser.close()
    assert not errors
    wave, rate = sf.read(str(tmp_path / "mix.wav"), dtype="float32", always_2d=True)
    sources = _sources(page_data)
    chosen = page_data["presets"][0]["parts"]
    mixed = 0.92 * np.sum([_unpack(folder, sources[part][source]) for part, source in chosen.items()], axis=0)
    mixed *= min(1.0, 0.96 / float(np.max(np.abs(mixed))))
    assert rate == RATE and wave.shape == mixed.shape
    lag = int(np.argmax(signal.correlate(wave[:, 0], mixed[:, 0], method="fft"))) - len(mixed) + 1
    assert lag == 0 and np.std(wave - mixed) < 0.02 * np.std(mixed)
