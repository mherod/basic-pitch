"""Local instruments follow the recording, but only MIDI notes can play them. A General MIDI player still works."""

import json
from pathlib import Path
import shutil
import struct
from typing import Dict, List, Tuple

import numpy as np
import pretty_midi
import pytest
from scipy import signal

from basic_pitch import performance_sounds as sounds
from basic_pitch import performance_stems as stems
from basic_pitch import soundfont as sf2
from basic_pitch.performance_hits import RATE, compare_hits
from basic_pitch.performance_render import play_tracks
from basic_pitch.performance_stems import StemReference
from basic_pitch.performance_voice import RATE as VOICE_RATE
from basic_pitch.performance_voice import compare_voice, connect_voice
from basic_pitch.source_kit import build_kit
from basic_pitch.source_voice import build_voice
from performance_synth import beat, fit, line, melody, play, song

rendered = pytest.mark.skipif(not shutil.which("fluidsynth"), reason="Needs FluidSynth")


def _chunks(data: bytes) -> Dict[bytes, bytes]:
    """Read the leaves of a RIFF file."""
    found: Dict[bytes, bytes] = {}
    position = 0
    while position < len(data):
        name, size = struct.unpack_from("<4sI", data, position)
        body = data[position + 8 : position + 8 + size]
        found.update(_chunks(body[4:]) if name in (b"RIFF", b"LIST") else {name: body})
        position += 8 + size + size % 2
    return found


def _tone(hertz: float, seconds: float = 0.5) -> np.ndarray:
    return 0.5 * np.sin(2 * np.pi * hertz * np.arange(round(seconds * RATE)) / RATE)


def test_a_bank_has_the_required_tables_and_rejects_empty_samples(tmp_path: Path) -> None:
    path = tmp_path / "test.sf2"
    zones = [sf2.Zone(_tone(440), RATE, 69, (0, 127), loop=(16, 816), fader=16)]
    drums = [sf2.Zone(_tone(100), RATE, 36, (36, 36), (1, 64)), sf2.Zone(_tone(200), RATE, 36, (36, 36), (65, 127))]
    sf2.write_soundfont(path, "Test", [sf2.Preset("Hits", 128, 0, drums), sf2.Preset("Tone", 0, 53, zones)])
    tables = _chunks(path.read_bytes())
    sizes = {b"phdr": 38, b"pbag": 4, b"pmod": 10, b"pgen": 4, b"inst": 22, b"ibag": 4, b"imod": 10, b"igen": 4}
    assert all(len(tables[name]) % size == 0 for name, size in {**sizes, b"shdr": 46}.items())
    assert len(tables[b"phdr"]) == 3 * 38 and len(tables[b"shdr"]) == 4 * 46 and len(tables[b"imod"]) == 2 * 10
    # Players look presets up in order, so bank 0 comes before the drum bank.
    assert [struct.unpack_from("<HH", tables[b"phdr"], 38 * i + 20) for i in range(2)] == [(53, 0), (0, 128)]
    with pytest.raises(ValueError, match="Invalid sample"):
        sf2.write_soundfont(path, "Test", [sf2.Preset("Bad", 0, 0, [sf2.Zone(np.zeros(8), RATE, 60, (0, 127))])])


@rendered
def test_a_bank_plays_its_pitch_layers_and_fader(tmp_path: Path) -> None:
    path = tmp_path / "test.sf2"
    # A whole number of cycles, so the loop is seamless.
    loop = np.sin(2 * np.pi * 11 * np.arange(16 + 800 + 48) / 800)
    zones = [sf2.Zone(0.5 * loop, RATE, 69, (0, 127), loop=(16, 816), fader=16)]
    sf2.write_soundfont(path, "Test", [sf2.Preset("Tone", 0, 53, zones)])
    part = line("Vocals", [(69, 0.1, 1.1), (81, 1.3, 2.3)])
    for note in part.notes:
        note.velocity = 127
    part.control_changes = [pretty_midi.ControlChange(16, value, t) for value, t in ((127, 0), (64, 0.6), (127, 1.2))]
    wave = play_tracks(song(part), [part], RATE, [path])
    for start, hertz in ((0.2, 440.0), (1.5, 880.0)):
        clip = wave[round(start * RATE) : round((start + 0.3) * RATE)] * np.hanning(round(0.3 * RATE))
        peak = np.argmax(np.abs(np.fft.rfft(clip, n=RATE)))
        assert peak == pytest.approx(hertz, abs=4)
    loud, soft = (np.std(wave[round(a * RATE) : round((a + 0.2) * RATE)]) for a in (0.3, 0.8))
    assert 20 * np.log10(soft / loud) == pytest.approx(40 * np.log10(64 / 127), abs=1.5)


def _singer(higher: int = 0) -> Tuple[pretty_midi.Instrument, np.ndarray]:
    """Sing a tune through two vowels, with breath in the gaps."""
    rate = 44100
    tune = [(key + higher, start, end) for key, start, end in melody()]
    part = line("Vocals", tune)
    source = play(song(line("Vocals", tune, 81)), [line("Vocals", tune, 81)], rate)
    wave = np.zeros(len(source))
    for i, note in enumerate(part.notes):
        clip = slice(round(note.start * rate), round((note.end + 0.02) * rate))
        for centre in ((700, 1200, 2600) if i % 2 else (320, 2200, 3000)):
            b, a = signal.iirpeak(centre, 4, fs=rate)
            wave[clip] += signal.lfilter(b, a, source[clip])
    noise = 0.004 * np.random.default_rng(2).standard_normal(len(wave))
    wave += signal.sosfilt(signal.butter(2, 3000, btype="highpass", fs=rate, output="sos"), noise)
    return connect_voice(part, wave, rate, 0.45), wave


@rendered
def test_the_synthetic_voice_follows_the_vowels_better_than_general_midi(tmp_path: Path) -> None:
    part, recorded = _singer()
    voice, preset = build_voice(part, recorded, 44100, 53)
    font = tmp_path / "voice.sf2"
    sf2.write_soundfont(font, "Voice", [preset])
    assert [n.pitch for n in voice.notes] == [n.pitch for n in part.notes]
    reference = stems.resample(recorded, 44100, VOICE_RATE)
    plain, shaped = (
        compare_voice(reference, fit(play_tracks(song(track), [track], VOICE_RATE, fonts), 9, VOICE_RATE))
        for track, fonts in ((part, []), (voice, [font]))
    )
    assert shaped["tone_db"] < 0.7 * plain["tone_db"]
    assert abs(shaped["presence_db"]) < 5 < abs(plain["presence_db"])


def test_a_very_high_voice_can_be_built() -> None:
    part, recorded = _singer(27)
    assert max(note.pitch for note in part.notes) == 99
    voice, preset = build_voice(part, recorded, 44100, 53)
    assert len(voice.notes) == len(part.notes) and preset.zones


def test_the_synthetic_voice_holds_no_recorded_audio() -> None:
    part, recorded = _singer()
    _, preset = build_voice(part, recorded, 44100, 53)
    assert preset.program == 53 and preset.bank == 0
    wave = signal.resample_poly(recorded, 80, 147)
    wave = wave / np.linalg.norm(wave)
    for zone in preset.zones[::7]:
        clip = zone.samples[:1200] - zone.samples[:1200].mean()
        energy = np.sqrt(np.maximum(np.convolve(wave**2, np.ones(len(clip)), "valid"), 1e-9))
        match = np.abs(signal.correlate(wave, clip / np.linalg.norm(clip), "valid", method="fft")) / energy
        assert match[energy > 0.2 * energy.max()].max() < 0.98
    with pytest.raises(ValueError, match="Too little singing"):
        build_voice(part, np.zeros_like(recorded), 44100, 53)


def test_a_kit_samples_single_hits_and_never_the_whole_stem() -> None:
    drums = beat()
    for i, note in enumerate(sorted(drums.notes, key=lambda n: n.start)):
        note.velocity = 70 + 7 * (i % 8)
    recorded = play(song(drums), [drums], 44100)
    preset = build_kit(drums, recorded, 44100)
    assert preset.bank == 128 and preset.program == 0
    by_key: Dict[int, List[sf2.Zone]] = {}
    for zone in preset.zones:
        by_key.setdefault(zone.root, []).append(zone)
        assert zone.keys == (zone.root, zone.root) and len(zone.samples) / zone.rate <= 0.4
        assert abs(zone.samples[0]) < 0.01 and abs(zone.samples[-1]) < 0.01
    assert sorted(by_key) == [36, 38, 42]
    for zones in by_key.values():
        # Layers cover every velocity once.
        edges = sorted(zone.velocities for zone in zones)
        assert edges[0][0] == 1 and edges[-1][1] == 127
        assert all(a[1] + 1 == b[0] for a, b in zip(edges, edges[1:]))
    with pytest.raises(ValueError):
        build_kit(drums, np.zeros(44100), 44100)


@rendered
def test_local_sounds_come_from_midi_and_fall_back_to_general_midi(tmp_path: Path) -> None:
    part, recorded = _singer()
    drums = beat(4, 16)
    hits = play(song(drums), [drums], 44100)
    size = min(len(hits), len(recorded))
    drums = beat(4)
    references = [
        StemReference("vocals", recorded[:size], 44100, ("Vocals",), ("Vocals",), sung=True),
        StemReference("drums", hits[:size], 44100, ("Drums",), ("Drums",)),
    ]
    midi = song(part, drums)
    font = tmp_path / "source-sounds.sf2"
    result, report = sounds.build_source_sounds(midi, references, font)
    assert result is not None and font.exists()
    assert "Recorded" in report["vocals"]["sound"] and "sampled" in report["drums"]["sound"]
    assert report["vocals"]["slices"]["samples"] == len(part.notes)
    voice, kit = result.instruments
    assert [n.pitch for n in voice.notes] == [n.pitch for n in part.notes]
    assert kit.is_drum and [(n.pitch, n.start) for n in kit.notes] == [(n.pitch, n.start) for n in drums.notes]
    wide = stems.resample(hits[:size], 44100, RATE)
    local, plain = (
        compare_hits(wide, play_tracks(result, [track], RATE, fonts), drums)
        for track, fonts in ((kit, [font]), (drums, []))
    )
    assert local["tone_db"] < plain["tone_db"] and local["decay_db"] < plain["decay_db"]
    # Without the font, the same MIDI plays General MIDI sounds. Without notes, the font is silent.
    assert np.abs(play_tracks(result, result.instruments, RATE)).max() > 0.01
    silent = pretty_midi.Instrument(voice.program, name="Vocals")
    silent.control_changes = voice.control_changes
    silent.notes = [pretty_midi.Note(1, 60, size / 44100, size / 44100 + 0.1)]
    assert np.abs(play_tracks(result, [silent], RATE, [font])[: size // 2]).max() < 1e-4


def test_piano_alone_builds_a_playable_bank_from_saved_midi(tmp_path: Path) -> None:
    keys = line("Piano", melody(), 0)
    item = StemReference("piano", play(song(keys), [keys], 44100), 44100, ("Piano",), ("Piano",))
    song(keys).write(str(tmp_path / "input.mid"))
    saved = pretty_midi.PrettyMIDI(str(tmp_path / "input.mid"))
    font = tmp_path / "keys.sf2"
    midi, report = sounds.build_source_sounds(saved, [item], font)
    assert midi is not None and font.is_file()
    info = json.loads(json.dumps(report, allow_nan=False))["piano"]["instruments"][0]
    assert info["roots"] == sorted({note.pitch for note in keys.notes})
    assert info["nearest"] == 0 and info["program"] == midi.instruments[0].program
    assert len(_chunks(font.read_bytes())[b"phdr"]) == 2 * 38


def test_silence_and_notes_outside_the_recording_do_not_invent_sounds(tmp_path: Path) -> None:
    keys = line("Piano", [(69, 1.0, 1.4)], 0)
    for wave in (np.zeros(2 * RATE), _tone(440)):
        item = StemReference("piano", wave, RATE, (), ("Piano",))
        midi, _ = sounds.build_source_sounds(song(keys), [item], tmp_path / "none.sf2")
        assert midi is None and not list(tmp_path.iterdir())


def test_instruments_in_an_unsung_vocal_stem_keep_their_own_sound(tmp_path: Path) -> None:
    strings = line("Bowed strings in vocals", [(57, 0.0, 0.5)], 48)
    item = StemReference("vocals", _tone(220), RATE, (), (strings.name,), sung=False)
    midi, report = sounds.build_source_sounds(song(strings), [item], tmp_path / "strings.sf2")
    assert midi is not None and report["vocals"]["instruments"][0]["track"] == strings.name
    assert "Synthetic" not in report["vocals"]["sound"] and "skipped" not in report["vocals"]


def test_a_removed_kick_ring_leaves_no_unused_preset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    kit = beat(2)
    ring = line("Kick tails", [(45, 0.12, 0.3)], 79)
    item = StemReference("drums", play(song(kit), [kit], RATE), RATE, (), (kit.name, ring.name))
    monkeypatch.setattr(sounds, "play_tracks", play)
    monkeypatch.setattr(sounds, "_settle_samples", lambda midi, *_: (sounds.swap_tracks(midi, [ring.name], []), []))
    monkeypatch.setattr(sounds, "_layer_hits", lambda midi, *_: (midi, {"accepted": False}))
    font = tmp_path / "kit.sf2"
    result, report = sounds.build_source_sounds(song(kit, ring), [item], font, check=object())  # type: ignore[arg-type]
    assert result is not None and [t.name for t in result.instruments] == [kit.name]
    assert not report["drums"]["instruments"]
    assert len(_chunks(font.read_bytes())[b"phdr"]) == 2 * 38


def test_split_instruments_keep_unique_sounds_without_taking_another_tracks_program(tmp_path: Path) -> None:
    left = line("Strings", [(57, 0, 0.5)], 48)
    right = line("Lead", [(69, 0.5, 1)], 48)
    plain = line("Added", [(53, 0, 1)], 48)
    source = song(left, right, plain)
    audio = np.concatenate([_tone(220), _tone(440)])
    item = StemReference("other", audio, RATE, (), ("Strings", "Lead"))
    font = tmp_path / "local.sf2"
    midi, report = sounds.build_source_sounds(source, [item], font)
    assert midi is not None and midi.instruments[-1] is plain
    programs = [int(t.program) for t in midi.instruments]
    assert len(set(programs)) == 3 and [t.program for t in source.instruments] == [48, 48, 48]
    assert [i["program"] for i in report["other"]["instruments"]] == programs[:2]
    assert [n.start for t in midi.instruments for n in t.notes] == [0, 0.5, 0]
    phdr = _chunks(font.read_bytes())[b"phdr"]
    assert [struct.unpack_from("<H", phdr, 38 * i + 20)[0] for i in range(2)] == sorted(programs[:2])
