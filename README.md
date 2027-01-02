![Basic Pitch Logo](https://user-images.githubusercontent.com/213293/167478083-de988de2-9137-4325-8a5f-ceeb51233753.png)



[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
![PyPI - Python Version](https://img.shields.io/pypi/pyversions/basic-pitch)
![Supported Platforms](https://img.shields.io/badge/platforms-macOS%20%7C%20Windows%20%7C%20Linux-green)

> [!NOTE]
> **Fork notice (`mherod/basic-pitch`):** This repository is a fork of [spotify/basic-pitch](https://github.com/spotify/basic-pitch) that adds **Demucs stem separation for multi-track MIDI**, **GM Channel 10 drum transcription**, **relative RMS noise gating**, **audio-driven velocity**, **smoothed pitch bends with RPN range & zero-reset**, **auto-tempo**, and **Python 3.11+ / `setuptools>=81` compatibility** (removing `resampy`/`pkg_resources`). These features are **fork-only** and are not in the upstream PyPI `basic-pitch` release — see [Fork Enhancements](#fork-enhancements) below.


Basic Pitch is a Python library for Automatic Music Transcription (AMT), using lightweight neural network developed by [Spotify's Audio Intelligence Lab](https://research.atspotify.com/audio-intelligence/). It's small, easy-to-use, `pip install`-able and `npm install`-able via its [sibling repo](https://github.com/spotify/basic-pitch-ts).

Basic Pitch may be simple, but it's is far from "basic"! `basic-pitch` is efficient and easy to use, and its multipitch support, its ability to generalize across instruments, and its note accuracy competes with much larger and more resource-hungry AMT systems.

Provide a compatible audio file and basic-pitch will generate a MIDI file, complete with pitch bends. Basic pitch is instrument-agnostic and supports polyphonic instruments, so you can freely enjoy transcription of all your favorite music, no matter what instrument is used.  Basic pitch works best on one instrument at a time.

## Fork Enhancements

> **Scope:** Everything in this section is **new functionality added in this fork (`mherod/basic-pitch`)** on branch `feat/multitrack-stems`. Upstream `basic-pitch` documentation begins at [Research Paper](#research-paper) below, and default single-track `predict()` behavior remains backwards-compatible with upstream tests.

Upstream Basic Pitch transcribes a mono mix onto a single `Electric Piano 1` track, which works best for solo instruments. On full commercial or percussion-heavy mixes, loud drums mask quieter bass/melody lines, `NormalizedLog` window normalization amplifies silent-section bleed, and overlapping parts cause `drop_overlapping_pitch_bends()` to strip pitch bends from leads and vocals.

This fork adds an end-to-end **multi-track stem pipeline** plus standalone post-processing upgrades:

```mermaid
flowchart LR
    Mix["Full Mix Audio (mp3, wav, flac, webm)"] --> Demucs["Demucs Stem Separation (htdemucs / htdemucs_6s)"]
    Demucs --> Melodic["Melodic Stems (Vocals, Bass, Other)"]
    Demucs --> Drums["Drums Stem"]
    Melodic --> BP["Basic Pitch + RMS Gate + Audio Velocity + Smooth Pitch Bends"]
    Drums --> DrumDet["Multi-Band Drum Onset Detector (Kick, Snare/Clap, Hi-Hat)"]
    BP --> Merge["Format 1 Multi-Track MIDI (Auto BPM + Named GM Tracks)"]
    DrumDet --> Merge
```

- **Demucs multi-track stem pipeline** ([basic_pitch/stems.py](basic_pitch/stems.py)): Splits full mixes in-process with Demucs (`htdemucs` by default; auto-selects Apple Silicon `mps`, `cuda`, or `cpu`), transcribes each melodic stem with tailored frequency bounds and thresholds, and merges them into a single named Standard MIDI Format 1 file with independent channels and GM instruments.
- **Multi-band GM drum transcription** ([basic_pitch/drums.py](basic_pitch/drums.py)): Transcribes isolated drum stems onto GM Channel 10 (`is_drum=True`) using log-spectral flux across kick (`36`), snare/hand clap (`38`/`39`), and closed/open hi-hat (`42`/`46`) bands with kick-bleed suppression.
  - A ringing kick can trigger a second detection when its tail cuts off. Within 200 ms of the last kick, the detector checks for a falling bass envelope and keeps hits with a fresh low- or mid-band attack.
- **Relative RMS noise gate** (`apply_rms_gate` in [basic_pitch/note_creation.py](basic_pitch/note_creation.py)): Suppresses activations where frame RMS drops below a configurable dB floor relative to the track's 95th-percentile RMS, eliminating `NormalizedLog` hallucinations on silent stem windows.
- **Articulation, dynamics, and pitch-bend upgrades** ([basic_pitch/note_creation.py](basic_pitch/note_creation.py), [basic_pitch/inference.py](basic_pitch/inference.py)):
  - Configurable `energy_tolerance` (`--energy-tolerance`) so fast staccato 16th-note passages aren't smeared together.
  - Audio-energy velocity scaling (`--audio-velocity`) so MIDI velocities follow real musical dynamics.
  - Monophonic cleanup (`filter_monophonic_notes`) for `vocals` and `bass` stems to drop simultaneous octave/fifth harmonic ghosts and preserve pitch bends without overlaps.
  - On monophonic stems, the decoder checks brief pitch jumps against the isolated waveform. It substitutes a neighbouring pitch only when the audio strongly favours it, and joins consecutive notes on the same key only when their waveforms line up across the boundary. Very soft re-attacks can still sound continuous.
  - Stem profiles use the middle of each three-bin contour group as the pitch-wheel centre for the bundled model. This removes a roughly 33-cent upward bias while retaining vibrato and slides. Set `StemProfile.contour_bin_offset=0` for a custom model that centres notes on the first bin. Single-track decoding keeps the original reference.
  - Parabolic sub-bin pitch-bend interpolation + temporal smoothing (`--smooth-pitch-bends`), zero pitch-bend reset at note end, and configurable `--pitch-bend-range` (emits standard MIDI RPN `0,0` Pitch Bend Sensitivity when `!= 2`).
  - Automatic BPM detection (`--auto-tempo` via `librosa.beat.beat_track`) and safe zero-division handling in `get_infered_onsets`.
- **Modern Python compatibility** ([pyproject.toml](pyproject.toml)): Removed the `resampy` dependency (replaced with `librosa.resample` in `sonify_salience`), fixing `ModuleNotFoundError: No module named 'pkg_resources'` under `setuptools>=81`.

### Fork Installation

These features are not in the published PyPI `basic-pitch` release. Install from a local checkout of this fork using the `[multitrack]` extra (ONNX runtime + Demucs + `soundfile`) or `[stems]` alongside your preferred runtime:

```bash
# Editable install with ONNX runtime and Demucs stem separation
pip install -e ".[multitrack]"

# Or run directly without a permanent environment via uv (Python 3.11)
uv run --no-project --python 3.11 \
  --with-editable ".[multitrack]" \
  basic-pitch --help
```

To use only the single-track post-processing improvements without installing Demucs/PyTorch:

```bash
pip install -e ".[onnx]"
```

### Make a performance and compare it with the first pass

Install this fork with `[multitrack]` and put FluidSynth and FFmpeg on your PATH. Run

```bash
mkdir -p out
basic-pitch --performance-package out song.webm
```

Open `out/song_basic_pitch/index.html` in a browser. Switch between the original
recording, A and B at the same point in the song. Jump to passages the audio
comparison flagged, or to one of up to five passages where the notes,
instrument or controllers changed. Both versions use the same separation, tuning,
tempo, bass and drums. A plays the melodic transcription after riff and attack
checks. B adds the expressive arrangement. If the two versions match, the page
indicates this and offers a single example. Select **Repeat selected passage**
to keep listening to the same section as you switch versions.

The same folder contains

- `performance.mid`, `performance.mp3` and individual MIDI files in `parts/`
- `before.mid`, `before.mp3` and `comparison.mp3`, which plays each excerpt A then B
- `stems/`, where each separated stem can be compared with its own MIDI. A and B
  are `<stem>-before.mp3` and `<stem>-midi.mp3`
- `performance.csv` with the played notes, `riffs.json` with every take of each
  repeated phrase and `review.json` with audio measurements, the routes and
  sounds that were tried, tested corrections, listening cues, track changes,
  short high notes and overlaps
- `probes.json`, a list of [every check and edit](#run-every-check-from-one-command)
  with its scores and the reason it was kept or refused
- `package.zip` with the offline player, MIDI, renders and reports. Extract the
  whole archive before opening the page. The ZIP player offers just A and B.
  Both use only the transcribed MIDI.

Some files stay on your computer and never go into the ZIP.

- `source.mp3` is a copy of the recording. Existing MP3s are copied unchanged.
  For other formats the encoder leaves 3 dB of headroom.
- `stems/<stem>-source.mp3` holds each separated stem.
- `sounds/` holds the other voices and drum kits that were tried, and any
  [sounds made from the recording](#build-local-sounds-from-the-recording).
- `mixer/` is a page that [plays original stems with the MIDI](#mix-original-stems-with-the-midi).

The command prefers the bundled ONNX model when available. You can override it
with `--model-path` or `--model-serialization`. Use `--stems-dir` to reuse stems
saved as WAV or FLAC, `--sonify-midi` to include a WAV, or `--overwrite` to
refresh an existing package.
A refresh removes files from the previous run that the new one no longer creates,
such as the MIDI for a track that has gone. It keeps files you added and any of
those old files you have edited. Local files such as `sounds/` also stay until
you delete them.

In Python, pass `performance_package=True` to `predict_multitrack_and_save`. For a
custom comparison, `predict_multitrack(..., performance=True, on_first_pass=callback)`
passes an independent PrettyMIDI snapshot to your callback before returning the
final arrangement.

### Run every check from one command

`--performance-package` runs every check without questions and works on any song.
Tempo, repeats, the owner of each part and all thresholds come from the audio. The
second command reuses stems, so it skips separation.

```bash
basic-pitch --performance-package --source-sounds out song.webm
basic-pitch --performance-package --source-sounds --overwrite --stems-dir stems out song.webm
```

`probes.json` lists each check, also one that found nothing. Its `outcome` is `kept`, `refused`, `nothing proposed` or `not run`. Each proposal
names its tracks and the reason for the result, with scores for the part alone and
in the full mix. A part that failed alone was never tried in the mix, so it has no
mix scores. `studies.tempo` holds the evidence for the tempo.

```bash
jq -r '.probes[] | [.outcome, .probe] | @tsv' out/song_basic_pitch/probes.json
```

[Performance probes](docs/performance-probes.md) describes every check, its tests
and what is still missing.

### Mix original stems with the MIDI

Open `mixer/index.html` in the package, or use its link on the review page. It
starts with the original vocals over the MIDI band. You can switch each part
between the original stem, its MIDI and any sound made from the recording while
the song plays. There are buttons for solo and mute, a fader for each part, and
presets for common mixes. **Save WAV** exports what you hear.

A part plays one source at a time, so the MIDI voice is gone when the original one
plays. To hear several together, such as the original drums under the MIDI kit, turn
on **Layer** for that part. Its sources then share the level of the part equally, and
each has a level of its own. The band is a render of its own without any vocal track. All the stems share
one gain, set so that the recorded band is as loud as the MIDI band, and the MIDI
parts keep their levels. The singer therefore keeps their distance from the band.
`balance.json` has the measured levels.

When the song has a guitar, you can also choose the guitar sound that the checks did
not keep. Both play the same notes. If nothing can play a part in the way that a
preset asks for, the page names the part that it leaves out. Passages to loop come
from changes in the level of each part, such as where the bass enters.

To build a mixer for a package that you saved earlier, give it the separated stems:

```bash
python -m basic_pitch.saved_mixer package.zip --stems-dir stems --output mixer
python -m basic_pitch.saved_mixer mixer --check
```

This also works with a package folder or a single MIDI file. It reads which stem each
track came from, so that a part split from the vocals leaves with the MIDI voice. If
nothing says where a track came from, the command stops and names the track. To put
several stems and tracks under one fader, or to add other saved MIDI files with their
own SoundFonts, describe them in a JSON file and pass it with `--plan`. Paths in the
plan are relative to it:

```json
{
  "title": "My song",
  "parts": [
    {"key": "effects", "label": "Effects", "original": ["vocals", "other"], "midi": ["Vocals", "Other"], "sampled": ["Siren"]},
    {"key": "rhythm", "label": "Rhythm", "original": ["bass", "drums"], "midi": ["Bass", "Drums"]}
  ],
  "editions": {"sampled": {"midi": "siren.mid", "font": "siren.sf2", "label": "Sampled", "like": "original"}},
  "mixes": [{"key": "siren", "name": "Sampled effects + MIDI rhythm", "base": "midi", "swap": {"effects": "sampled"}}]
}
```

An edition with `like` stands in for single parts, at the level of the source that it
names. One without it must hold every part, and keeps its own balance. Every stem and
every track needs exactly one fader.

The page needs no server or network. It contains the recording, so keep it private.

### Check playback against the recording

The package compares each rendered MP3 with the input audio on the original
timeline. It then [checks every stem](#check-each-stem-and-repeated-phrase)
alone, so strong drum hits cannot hide a late vocal. The evaluator flags up to
five passages in **Passages to check** and saves the measurements under
`evaluation` in `review.json`. These describe the final performance, after any
[corrections](#correct-passages-that-measure-better).

- **Attack match** measures how closely rises in three frequency bands line up.
  **Attack offset** searches up to 150 ms either way in 10 ms steps. A positive
  `lag_ms` means playback is late. Ambiguous offsets are left blank.
- **Pitch match** compares pitch classes in frames where both recordings have
  distinct spectral peaks. Octaves count as equivalent. A consistent difference
  on exposed tones can produce a signed semitone estimate. Instrument tone and
  overlapping harmonics can affect the result.
- **Sound coverage** counts how often playback has sound while the recording
  has sound. Stronger level differences can flag gaps or extra sounds. A short
  render counts as silence until the recording ends. A final synth release
  beyond the recording is ignored.

Match values range from 0 to 1. Use them as listening guides. They cannot
establish how many notes are correct. Missing measurements appear as JSON
`null`. The `stems` section holds the isolated comparisons.

To compare two saved versions without running separation or transcription,
pass local audio or MIDI candidates in A, B order. MIDI candidates use
FluidSynth. Omitting `-o` prints the report to standard output.

```bash
python -m basic_pitch.performance_recheck song.webm earlier.mid revised.mp3 -o comparison.json
```

### Check each stem and repeated phrase

Choose a stem at the top of the player to hear it alone. The recording, A and B
play at the same loudness and stay in time as you switch. A flagged passage opens
on the stem it concerns.

The package remembers which tracks came from each stem and plays them together.
If a vocal stem became a sung line and a gliding lead, both are compared with it.
No second separation is needed. Every render includes the bends, expression and
timing in the MIDI. Each kind of part has its own measurements, on top of attack,
pitch and coverage.

- **Vocals and bass** compare the melody in its own octave. They report how much
  of it stays within 50 cents, how well slides follow, and any octave errors.
  Vocals also compare tone, attack shape and level.
- **Other leads** split from a stem are followed one by one, under `leads`.
- **Drums** compare the tone, decay and level of each hit. They list clear attacks
  without a hit, and hits without an attack.
- **Backing parts** use harmony, attacks and coverage.

Separation leaves faint copies of loud instruments in other stems. Those moments
are measured as leakage and left out of every score, so they never count as
missing notes. A stem is marked **unclear** when it is mostly leakage, is very
quiet or shares a track name with another stem. Unclear stems can still be played,
but they never lead to a correction.

For repeated phrases, every take is compared with its own moment in the recording
and with the other takes. If the recorded takes agree and one played take does
not, it is marked for checking. If the singer or player varied that take, the
variation is kept. Repeated drum patterns are checked too. Results are under
**Repeated phrases** in the player and `takes` in `riffs.json`.

### Choose the closest voice and drum kit

The package tries more than one way to play the vocal and drum stems. It renders
each one, compares it with the stem, and rejects any that make the full mix less
accurate. The player lists every result with its reason under **Parts, hits
and sounds chosen by comparing each with its stem**.

- **Slides in a vocal stem** can be sung or come from a synth. The package plays
  the slides as a separate lead, as part of the singing, and both ways together.
  It drops the lead only if the slides have the singer's own tone and the
  singing still follows them.
- **The sung line** plays as connected phrases. Where the recorded vowel carries
  on, MIDI legato (CC68) changes the pitch without a new attack. Consonants and
  breaths keep theirs. CC11 follows the level of the recorded voice, and the part
  volume keeps it clear of the backing. The package then compares four General
  MIDI voices: Voice Oohs, Choir Aahs, Synth Choir and Lead 6.
- **The drums** keep every hit where it was, on channel 10. The package compares
  the Standard, Room, Power, Electronic and TR-808 kits, similar sounds within
  each kit, and the velocity of each hit. Every kit first gets the level of the
  drum stem, since a louder part can look better timed than it is. The kits other
  than Standard are common extensions of General MIDI. A player without them uses
  its standard kit.
- **Bowed lines** can move between stems. They get one string sound on every stem
  that they cross.

A sound tagging model listens to the vocal stem first. Without clear singing, the
package does not choose or build a voice for it.

These measurements narrow down the choice. They cannot tell you which one you
will like, so the page can play each alternative at the same loudness. Add
`--no-sound-matching` to keep the arranged voice and kit.

#### Build local sounds from the recording

Add `--source-sounds` to a performance package to build instruments for every
playable part with a usable stem. In Pitch Producer, **Build sounds from the
recording** requests this automatically for new workshops.

- Bass, guitar, piano, strings, leads and effects use short samples from their
  own stems. The sampler looks for clear examples of each note across the song,
  separates overlapping pitches and keeps soft and loud takes when available.
  It removes the recorded pitch bend so the MIDI wheel can play it once.
- For a stem made entirely of sampled instruments, the fork compares a natural
  sound with a more pronounced attack. It checks pitch, timing, coverage and
  tone against the recording. Tracks that share a stem get separate sounds
  and keep their balance as a group.
- **Vocal slices** use the separated singing in stereo when available.
  Each MIDI attack starts its own slice, so repeated pitches can sing
  different words. The sampler looks for quiet joins, keeps the consonants
  around a phrase and crossfades neighbouring slices. It preserves the
  singer's recorded pitch bends and expression.
- The drum kit holds a few short hits sampled from the drum stem. MIDI triggers
  every hit. The stem itself never plays underneath. If the samples speak a few
  milliseconds early or late, `source-sounds.mid` moves its hits to match.
  If the song has a programmed kick, a second kit with more layers is tried, and
  kept only if it is closer alone and in the full mix at the same loudness.
- **Live kit** adds a separate stereo drum choice automatically for recordings with
  a usable drum stem. It detects attacks in four frequency bands and keeps quick
  rolls, simultaneous hits and natural decay together. Each MIDI note triggers a
  slice. The note times follow the recording and the score carries the performance
  tempo map. The regular drum score stays available for editing individual hits.

To hear it, run `basic-pitch --performance-package --source-sounds out song.wav`
and choose **Live kit** on the Drums row of the local mixer. The browser plays
a render of the exported MIDI and SoundFont. Pitch Producer can play the pair
directly. In a sequencer, load `mixer/Live kit/Drums.sf2` and open
`mixer/Live kit/Drums.mid`. Keep the pitch and velocity of each trigger
intact. Together they select a slice on MIDI channel 10, percussion bank 128,
program 25 (zero-based). The local `kit.json` records the number of slices,
alignment and levels. None of these files go into the portable ZIP.

The extra kit needs space for its bank and preview. The writer accepts
recordings from one second to ten minutes and up to 4,681 stereo slices per
bank. If the stem is silent or the kit cannot be built, the remaining sounds
are still available.

In the mixer, choose **MIDI with sounds from the recording** for the whole
arrangement, or pick a source on each row. In a MIDI player, load
`sounds/source-sounds.sf2` and open `sounds/source-sounds.mid`. Each note
triggers its sample. Other instruments can share samples across nearby keys.
A track with no usable recording keeps its General MIDI sound.

For vocals, the sampler uses the key and velocity together to pick a specific
slice. A frequently repeated pitch can use extra keys without transposing
the audio. Moving a trigger moves that sound in time. Deleting it silences
that slice. Use `performance.mid` to edit the actual pitches and dynamics.

`sounds/report.json` lists the sampled keys, how often a neighbouring key
was used, the comparisons and the final MIDI programs. When the fork finds
singing, `vocals.slices.events` maps the original notes to sampler keys,
velocities and tick positions. The bank can contain recognisable words.
Keep it and the local previews private unless you have permission to share them.
The portable ZIP and the main performance remain independent of the bank.

#### Get closer without any samples

Add `--bank-free` to rebuild the performance without a SoundFont made from the
recording. There are two separate answers, in the local `bank-free` folder:

- `general-midi.mid` works in every General MIDI player. It has new drums and a new
  bass, and every other track stays as it is. Synth patches play the low tones of the
  drums with the pitch and fade of the recording, and percussion on channel 10 plays
  the attacks. The bass follows the slides and levels of its stem. If the bass plays
  something else on each side, it becomes two tracks. Drums come first, because the
  bass is judged on top of them.
- `synth` has a MIDI file for each part that the synth plays better, and
  `synth_player.py` to play them. These hold the pitch, level and phase of sine waves,
  and the level of filtered noise. **They are not General MIDI.** In another player
  they sound wrong. The player works without this library and uses no samples.

```bash
python synth_player.py . song.wav
```

Each part has to come closer to its stem and to the full mix at the same loudness, and
so does the saved file as a whole. Otherwise the earlier part stays. `report.json` has
every trial and its reason. The review page plays both answers, and the mixer offers
them as sources. To do the same for a package that you saved earlier, a ZIP or a MIDI
file, give it the stems and the recording:

```bash
python -m basic_pitch.bank_free package.zip --stems-dir stems --recording song.webm --output new --mixer
```

Keep the `synth` files private unless you have the right to share the recording. They
follow it closely.

### Recover notes and settle drum hits

Separation loses notes, and a note decoder can split them, move them or put them in
the wrong octave. The package proposes an edit for each of these and plays it. An
edit stays only if the part comes closer to its stem and the full mix is no further
from the recording. When edits to several parts agree only with each other, they
are also tried together.

| Edit | What it changes |
| --- | --- |
| Joined pulses | Joins the pieces of one bass swell, and starts a note again only at a new attack. |
| Octave of the melody | Moves sung and bass phrases that are an octave from the melody. A strong overtone alone is no reason to move. When a bass often reaches its lowest tracked note and has energy below it, the search continues down to 23 Hz. |
| Struck notes | Starts picked and struck notes at the attacks in their stem, and allows for the delay of their sound. |
| Recovered attacks | Restores repeated picks that moved to another stem or became quieter. It never adds notes to a singer. |
| Second voice | Gives a held harmony its own track when the overtones of the lead cannot explain it. |
| Siren in one line, Shots and echoes | Plays a long or falling effect as one bent note. |
| Struck kicks, Hats under kicks | Removes kicks without an attack and adds hits hidden under others. |
| Hit times, Matching hits | Follows the timing of each drum, and gives hits with the same sound the same label. |
| Repeated fills, Fading hits | Rebuilds a faint fill from its clear copies, and follows a fade. |
| Repeated kick | Takes a programmed kick out of the stem, then writes the whole kit again from what each hit sounds like alone. |
| Soft strokes, Noise swells | Adds a quiet brush or shaker, and slow noise, where the recording repeats them. A rest stays empty. |
| Kick tails, Reversed hits | Adds the ring of a tuned kick, and hits that swell into a beat. |

Before these edits, the package measures the tempo over the whole song. It checks
half and double time against the snares and writes lasting tempo changes to the
MIDI files. It plays bass slides as pitch bends, and keeps short full breaks
silent even when the other repeats play there. Each saved MIDI file is read back to
check its channels, bend ranges and overlapping notes.

#### Play rock guitars

General MIDI has several electric guitars. With `--render-style rock` the package
also tries muted picks, driven guitars on both sides for held chords, and a picked
bass. The notes stay the same. A new sound is used only if its tone is closer to
the stem and the full mix is no further away, so the package can keep the acoustic
guitar or the round bass. Nothing guesses the genre.

### Correct passages that measure better

When a stem other than the drums is consistently early, late or off pitch, the
package tries a small edit to B. It looks at up to twelve passages, starting with
the strongest evidence, and renders up to four edits. A take that differs from
its repeats is considered as a whole. An edit moves whole notes by 40 to 120 ms,
or by one or two semitones, together with their pitch bends and expression.
Phrases without a clean gap at each end are left alone, and so are unclear stems.

Each edit is rendered and measured again, first with everything else from its
stem and then in the full mix. It stays only if both come closer to the recording
and no other measure gets noticeably worse. Later edits are compared with the
last version kept. A is never edited.

The MIDI, parts, CSV, renders, repeated phrases and cues all describe the
corrected performance. The player lists each attempt under **Correction pass**,
and `corrections` in `review.json` gives the measurements and the reason it was
kept or rejected. Rejected edits are not included in any export.

Use `--no-corrections` to skip these and the edits to notes and drum hits above,
or `--tune-strength 0` to correct only the timing of passages. In Python, pass `corrections=False` to
`predict_multitrack_and_save`.

### Render a General MIDI performance

Install this fork with the `[multitrack]` extra. To transcribe a mix and hear the exported
MIDI, install FluidSynth and FFmpeg on your PATH, then run

```bash
mkdir -p out
basic-pitch --model-serialization onnx --performance --render-mp3 out song.webm
```

Open `out/song_basic_pitch.mid` in a DAW or play `out/song_basic_pitch.mp3`. The preview uses
the TimGM6mb soundfont bundled with pretty_midi. FluidSynth plays the exported notes,
drums, pitch wheels and expression controls, including a short release tail. No recording
samples are mixed into the preview. Omit `--render-mp3` for MIDI alone. Use `--sonify-midi`
for a stereo WAV, either alone or together with MP3. WebM decoding also needs FFmpeg.

The `--performance` option runs six-stem Demucs separation with random time shifts disabled.
Use `--demucs-model` to change the model or `--stems-dir` to reuse separated WAVs. It includes
gentle tuning, repeated phrase checks, reattack, picking and rhythm refinement. Explicit
`--midi-tempo` overrides tempo estimation. Set `--tune-strength 0` to disable tuning.

- When the percussion supports a stable grid, the fork refines the tempo and checks for
  duplicate drum labels, delayed kick attacks and fast snare builds.
- Repeated smooth pitch sweeps in the vocal stem can become a separate synth lead.
  The fork uses the measured pitch curve and the gaps between attacks. Where deep bass
  dominates, the isolated bass envelope controls note starts and releases. For a
  nearly pure bass tone in the octave above, the fork uses the low register of the
  GM ocarina to keep the bass soft while preserving its notes and bends.
- If the vocal melody breaks into many short notes, the fork follows the singer's
  harmonics across those splits. It keeps repeated syllables where the level dips,
  allows for the soft attack of the GM voice and follows the recording with CC11.
  `--tune-strength` controls how much of the measured pitch variation remains.
  When the audio and MIDI disagree too often, the original part stays in place.
- Changes in the noise spectrum and the rate of repeated pulses can produce separate
  effects tracks. Instrument choices are estimates. Check these tracks by ear.
- When swelling low notes dominate the guitar stem, the fork groups their harmonics
  into a low-brass part. It also checks the other stem for recurring horn slides and
  rising sirens. Each effect gets its own pitch bends. If `--detect-sound airhorn`
  already found horns, the fork skips automatic horn detection.
- For repeated piano and guitar chords, the fork checks whether a high note has a
  fresh attack or is part of a fading chord. It gives long, filtered guitar tones
  a separate track so their pitch and brightness can move independently.
- For short plucked parts with upper harmonics leaking from the backing, the
  fork compares triplets with straight sixteenths. It moves only clear attacks
  already close to the stronger pulse. On dense string parts it joins splits
  where the pitch continues uninterrupted and uses a faster string attack.
- When the same tone continues across many apparent attacks, the fork can play
  the backing part with soft strings and MIDI expression (CC11). For short vocal
  effects, it checks whether jumps between overtones come from one sliding voice.
- When a sustained synth pulses in sixteenths for two consecutive bars, the
  fork follows the recorded dynamics with faster CC11 changes on synth strings.
  It also follows pitch bends in repeated vocal samples. If several isolated
  swells share one harmonic series, it moves them to a separate track and
  uses CC74 to follow the changing brightness.
- When an exposed, reed-like melody recurs later, the fork checks the recording
  for each note and follows the lead's pitch and expression on an alto sax track.
  It also checks for high overtones leaking into the guitar stem. On bass parts
  with frequent octave jumps, it checks the low fundamental and joins fragments
  only where the audio continues across the split.
- MIDI uses 960 ticks per quarter note. Lead and effect tracks specify a ±12 semitone wheel
  using MIDI RPN 0. If your DAW ignores those messages, set those tracks to ±12 manually.
  Repeated vocal sweeps also use ±12. The sub-bass and resonant swells use ±2.

Add `--save-stem-midis --save-note-events --review-riffs` for individual parts, note events
and a phrase review of the arrangement. Telephone, whinny and airhorn detection still use
the separate `--detect-sound` options below. Existing CLI modes keep their original defaults.

The same arrangement is available from Python.

```python
from basic_pitch.stems import predict_multitrack
from basic_pitch.performance_render import render_performance
from pathlib import Path

parts, midi = predict_multitrack("song.webm", performance=True)
midi.write("song.mid")
render_performance(midi, 44100, mp3=Path("song.mp3"))
```

### Multi-Track CLI Quickstart (Fork)

Separate a full mix into stems and write a Format 1 multi-track MIDI (with auto-detected tempo and GM drum track):

```bash
basic-pitch --model-serialization onnx --separate-stems --overwrite \
  /path/to/output_dir /path/to/song.mp3
```

Typical console output:

```text
Detected tempo: 136.0 BPM
Separating stems with Demucs (htdemucs) on mps...
Transcribing drums stem (GM Channel 10)...
Transcribing bass stem (Bass)...
Transcribing other stem (Other)...
Transcribing vocals stem (Vocals)...

  Creating midi...
  💅 Saved to /path/to/output_dir/song_basic_pitch.mid
```

Useful workflow variations:

```bash
# Save separated stem WAVs and individual per-stem MIDIs alongside the merged multi-track MIDI
basic-pitch --model-serialization onnx --separate-stems --save-stems --save-stem-midis --overwrite \
  /path/to/output_dir /path/to/song.mp3

# Reuse previously separated <stem>.wav files (skips Demucs for fast re-transcription)
basic-pitch --model-serialization onnx --stems-dir /path/to/song_stems --overwrite \
  /path/to/output_dir /path/to/song.mp3

# Single-track mode with fork post-processing improvements (no Demucs required)
basic-pitch --model-serialization onnx --auto-tempo --rms-gate-db -30 \
  --energy-tolerance 5 --audio-velocity --smooth-pitch-bends --overwrite \
  /path/to/output_dir /path/to/solo_instrument.wav
```

### Detecting Particular Sounds (Fork, Experimental)

Basic Pitch finds notes but cannot tell what made them, so an airhorn is normally written as false notes on the vocal or "other" track. `--detect-sound airhorn` finds airhorns, gives them their own `Airhorn` track, and removes the false notes they caused on the `Vocals` track:

```bash
basic-pitch --model-serialization onnx --separate-stems --detect-sound airhorn --save-note-events --overwrite \
  /path/to/output_dir /path/to/song.mp3
```

With `--save-note-events`, the start, end and confidence of each sound are also saved to `<name>_sound_events.csv`. Detection ([basic_pitch/sound_events.py](basic_pitch/sound_events.py)) runs a pretrained [YAMNet](https://huggingface.co/audiomagic/yamnet-onnx) model over the full mix. The 16 MB model is downloaded and checksum-verified on first use, and needs `onnxruntime` (included in `[multitrack]`).

MIDI has no airhorn instrument, so the track imitates one: short brass hits in octaves that start high, slide down quickly and then stop dead. The instrument is Synth Brass 1 (program 62), and how close it sounds depends on what plays the file. For a real airhorn, put a sampler on the `Airhorn` track.

Airhorn limitations

- The model needs about a second of sound, so it misses quick stabs by itself. When it is at least 80% confident about one airhorn, the start of that blast is used to find every repeat of the same sample, first in the full mix and then in the vocal stem. Stabs in a song with no long, clear blast are still missed.
- An airhorn buried under other instruments, or a different airhorn sample from the clearest one, can be missed.
- Start times are accurate to a few hundredths of a second for matched repeats, and to roughly half a second otherwise.
- Accuracy has not been measured across a wide set of recordings.
- The notes always use the same pitch and slide, whatever the airhorn in the recording sounds like. Notes are cut to half a second at most. The CSV keeps the real length.
- Any `Vocals` note that starts during an airhorn, or within 0.05 seconds of one, is removed, including real singing. False notes on other tracks are not removed.

#### Separate a ringing telephone or horse whinny from the instruments

```sh
basic-pitch --model-serialization onnx --separate-stems --demucs-model htdemucs_6s \
  --detect-sound telephone --detect-sound whinny --save-note-events --save-effect-samples \
  output song.wav
```

The detector checks the **vocals** and **other** stems. It uses the strongest classifier
windows to locate bursts, then checks for shorter copies of a distinctive attack in the
same stem. Each occurrence ends when its own audio fades. A sound that spans both stems
gets one cue. Only notes inside the detected event with matching pitch evidence on its
source stem are removed. Separation can still leave traces on other tracks.

The main MIDI uses dedicated tracks with pitch bends and expression derived from the recording.
Note velocity keeps quieter occurrences quieter than the loudest one on the same track.
Keep the pitch-bend sensitivity messages when importing these parts. The sound events CSV
counts each occurrence once even when a whinny has a lower partial on a second MIDI note.
Scores describe classifier evidence or waveform similarity to a detected example.

For sampled playback, import `<name>_effects/Effects.mid` on a sampler loaded with
`Effects.sf2` (bank 0, preset 0) or `Effects.sfz`. Mute the corresponding effect tracks
on the main MIDI to avoid playing both versions. The bank contains only the detected
telephone and whinny sounds. Keep the `Samples` folder next to the SFZ. The cue sheet
maps each key to its stem, start, end and audio file. Each occurrence gets a separate key,
up to 128. Empty detections create no bank. Use a new directory for another export, since
even `--overwrite` leaves existing sample folders intact.

### Default Per-Stem Profiles (Fork)

Defined in `DEFAULT_STEM_PROFILES` ([basic_pitch/stems.py](basic_pitch/stems.py)) and `DrumTranscriptionConfig` ([basic_pitch/drums.py](basic_pitch/drums.py)):

| Stem | Track Name | GM Assignment | Freq Range (Hz) | Onset / Frame | Min Len / Energy Tol | RMS Gate | Monophonic |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `vocals` | `Vocals` | Program 53 (Voice Oohs) | `75–2400` | `0.40 / 0.24` | `55 ms / 5 frames` | `-28 dB` | Yes |
| `other` | `Other` | Program 4 (Electric Piano 1) | `65–3600` | `0.40 / 0.25` | `50 ms / 4 frames` | `-28 dB` | No |
| `bass` | `Bass` | Program 38 (Synth Bass 1) | `28–350` | `0.36 / 0.22` | `55 ms / 5 frames` | `-28 dB` | Yes |
| `guitar`* | `Guitar` | Program 25 (Steel Guitar) | `75–2600` | `0.40 / 0.24` | `55 ms / 6 frames` | `-30 dB` | No |
| `piano`* | `Piano` | Program 0 (Grand Piano) | `27.5–4200` | `0.42 / 0.25` | `60 ms / 6 frames` | `-32 dB` | No |
| `drums` | `Drums` | Channel 10 (`36, 38, 39, 42, 46`) | Multi-band | Multi-band flux | — | `-34 dB` | — |

\* `guitar` and `piano` stems are automatically used when `--demucs-model htdemucs_6s` is selected.

### New CLI Flags (Fork)

All upstream flags remain unchanged. This fork adds:

| Flag | Type / Values | Default | Purpose |
| --- | --- | --- | --- |
| `--separate-stems` | flag | `False` | Run Demucs stem separation and emit a multi-track Format 1 MIDI. |
| `--demucs-model` | string (`htdemucs`, `htdemucs_ft`, `htdemucs_6s`, ...) | `htdemucs` | Pretrained Demucs model used with `--separate-stems`. |
| `--demucs-device` | `auto \| mps \| cuda \| cpu` | `auto` | PyTorch compute device for Demucs separation. |
| `--stems-dir` | directory path | `None` | Reuse pre-separated `<stem>.wav` or `<stem>.flac` files instead of running Demucs. |
| `--save-stems` | flag | `False` | Save separated stereo stem WAVs to `<output_dir>/<name>_stems/`. |
| `--save-stem-midis` | flag | `False` | Also save individual `<name>_<stem>_basic_pitch.mid` files. |
| `--no-drums` | flag | `False` | Omit the GM Channel 10 drum track in multi-track mode. |
| `--no-corrections` | flag | off | Skip every measured edit to notes and drum hits. Requires `--performance-package`. |
| `--no-sound-matching` | flag | off | Keep the arranged voice and drum kit. Requires `--performance-package`. |
| `--source-sounds` | flag | off | Build a local bank for every available instrument, including recorded vocal slices, sampled drums and the stereo Live kit. Requires `--performance-package`. |
| `--bank-free` | flag | off | Also fit drums and bass to stock sounds, and write a synth version that needs no samples. Requires `--performance-package`. |
| `--render-style` | `default`, `rock` | `default` | Also try electric guitars and a picked bass for the same notes. Requires `--performance-package`. |
| `--detect-sound` | `airhorn`, `telephone`, `whinny` (repeatable) | none | Give each detected sound its own MIDI track. |
| `--save-effect-samples` | flag | off | Export detected telephone and whinny clips with sampler MIDI, WAV, SFZ, SF2 and CSV files. |
| `--refine-rhythm` | flag | off | Check automatic tempo against syncopated drums and collapse duplicate labels on recurring drum samples. |
| `--refine-picking` | flag | off | Check for missing sixteenth-note guitar attacks across stems. |
| `--auto-tempo` | flag | `False`\* | Estimate BPM automatically via `librosa.beat.beat_track`. (\*Enabled automatically in multi-track mode unless `--midi-tempo` is explicitly set.) |
| `--auto-tune` | flag | off | Estimate the mix tuning and key, then gently steady pitch bends on monophonic stems. Requires `--separate-stems` or `--stems-dir`. |
| `--tune-strength` | 0–1 | 0.45 with auto-tune | Set the amount directly. Zero disables correction. |
| `--review-riffs` | flag | off | Write repeat locations, pitch differences and piano loop checks to `<name>_riffs.json`. |
| `--refine-riffs` | flag | off | Correct short pitch errors and recover piano attacks when other copies and the local recording agree. Includes `--review-riffs`. |
| `--stem-floor-db` | dB ≤ 0 | `-44` | Suppress melodic leakage relative to the strongest stem in multitrack mode. |
| `--no-stem-floor` | flag | off | Use only the individual stem gates, as in previous versions. |
| `--refine-reattacks` | flag | off | Check the automatic tempo against the drums and join false same-key attacks within a pulse on polyphonic stems. |
| `--energy-tolerance` | int (frames) | `11` | Max consecutive below-threshold frames bridged within a note (lower values keep staccato notes crisp). |
| `--rms-gate-db` | float (dB) | `None` | Suppress note/onset activations when frame RMS is below this dB relative to the 95th percentile (e.g. `-30`). |
| `--audio-velocity` | flag | `False` | Modulate MIDI note velocities using local audio loudness. |
| `--smooth-pitch-bends` | flag | `False` | Apply parabolic sub-bin contour interpolation, smoothing, and end-of-note zero pitch-bend reset. |
| `--pitch-bend-range` | int (semitones) | `2` | MIDI pitch wheel range; emits RPN `0,0` Pitch Bend Sensitivity CCs when `!= 2`. |
| `--overwrite` | flag | `False` | Overwrite existing output files instead of raising `IOError`. |

### Check syncopated drums and rapid picking

```sh
basic-pitch --model-serialization onnx --stems-dir song_stems \
  --refine-rhythm --refine-picking --save-stem-midis output song.wav
```

`--refine-rhythm` checks for a repeated 3+3+2 pattern when the tempo tracker may have
followed the dotted pulse. It changes automatic tempo only when a faster eighth-note grid
fits the drum attacks much better. An explicit `--midi-tempo` takes precedence.
When most kicks coincide with a snare and sometimes a closed hat, the decoder also checks
whether the same waveform and transient recur together. A confirmed composite hit keeps
one kick trigger. Leave this option off if you want separate layered GM sounds.

`--refine-picking` requires a guitar stem and at least one of piano or other. It checks the
combined waveform for missing attacks in repeated picked runs. Matching passages, local
onsets and pitch support are all required. Existing notes, octave doubling and active pitch
bends can veto a proposed addition. Use `htdemucs_6s` when separating the recording yourself.
Both refinements are also available as `refine_rhythm=True` and `refine_picking=True` in
`predict_multitrack`. Isolated results expose `effect_clips` for custom samplers.

### Reduce stem leakage and false attacks

```sh
basic-pitch --model-serialization onnx --separate-stems --demucs-model htdemucs_6s \
  --auto-tune --refine-riffs --refine-reattacks output song.wav
```

An almost silent stem can produce loud MIDI notes when the model normalizes background spill.
The decoder now checks each melodic frame against both its own gate and a shared threshold.
It measures RMS in 100 ms blocks and uses the strongest stem's 95th percentile as a reference.
For sparse recordings, the reference stays within 20 dB of the loudest block. The default
threshold sits 44 dB below that reference. This assumes all stems share the same gain.
If a quiet instrument disappears, try `--stem-floor-db -55` or `--no-stem-floor`.
Drums contribute to the reference but keep their own detector.

With `--refine-reattacks`, the decoder checks for a regular sixteenth-note pulse near two
touching notes of the same pitch. It joins them only when the waveform continues through
the split and shows distinct attacks at the surrounding pulse boundaries. The first note's
velocity, the second note's end and the MIDI pitch-wheel timing are preserved. It skips rests,
drums and monophonic stems. Very soft attacks may still sound continuous. Leave this option
off for free timing or deliberate subdivisions within a pulse.

When this option is on, strong repeating drum attacks one and two beats apart can correct
an ambiguous tempo estimate. Set `--midi-tempo` to keep a known tempo. The decoder applies
the joins before comparing riffs and exporting notes. The CLI reports the number of joins.
Both multitrack Python entry points accept `stem_floor_db=-44.0` (or `None` to disable it)
and `refine_reattacks=True`. The single-track path is unchanged.

### Steadier vocals and bass

Run `basic-pitch --model-serialization onnx --separate-stems --auto-tune output song.mp3`.
The decoder estimates the tuning reference from spectral peaks in the full recording. If it can distinguish
a major or minor key, it leaves pitches outside that scale alone. When the key is ambiguous it uses the
chromatic scale. The decoder reduces fast pitch movement inside sustained notes while preserving attacks,
releases and wide slides. It never changes note numbers, rhythm or velocity. A single global key can miss
modulations. Try a lower `--tune-strength` if the result loses too much vibrato.

The same control is available as `predict_multitrack(..., auto_tune_strength=0.45)`.

### Compare repeated phrases

```sh
basic-pitch --model-serialization onnx --stems-dir song_stems --auto-tune --review-riffs output song.mp3
```

Use `--separate-stems` instead of `--stems-dir song_stems` for a new recording. The detector compares
groups of 8 or 16 beats on each melodic track. It allows small timing differences and rejects simple
repeated chords. It assumes a steady tempo and does not match transposed phrases. The sidecar lists
the start times and duration in seconds, similarity and possible variations for each group.

Two copies allow comparison. For pitch checks on vocals and bass, at least two **other** copies must
agree at the same point in the phrase. `--refine-riffs` checks short harmonic jumps against the isolated
waveform. Changes of one or two semitones require three other copies and a stronger periodic signal
at the proposed pitch. Notes longer than 200 ms are left alone. The report records both the original pitch and the suggested
pitch, the number of supporting copies and whether the decoder applied the correction.
In Python use `predict_multitrack(..., review_riffs=True)` or `refine_riffs=True`,
then inspect each result's `riffs` attribute.

#### Check a repeating piano part

Supply a `piano.wav` stem or use `--separate-stems --demucs-model htdemucs_6s`.
For a steady loop the detector compares the piano waveform across the recording at intervals of
8, 16, 32 and 64 beats. This lets it distinguish alternating halves of a longer phrase.
It needs at least eight full passes. A key struck at the same point in at least 85% of the
passes counts as an anchor. Each pass gets one vote per anchor.

`--review-riffs` leaves the MIDI unchanged. When the detector finds a loop, the optional
`piano_loop` field in the JSON and on the piano result lists the starts, anchors and possible
missed attacks. Each check gives the number of supporting passes, local waveform similarity,
onset strength and whether the decoder added the note.

`--refine-riffs` requires an onset and sustained pitch evidence in the target pass, a matching
fundamental frequency and a median waveform similarity of at least 0.85 to the supporting passes.
The local recording determines timing and duration. The decoder leaves existing piano notes
untouched and skips additions that would overlap the same key or pick up a pitch bend.

### Fork Programmatic API

```python
from basic_pitch import FilenameSuffix, build_icassp_2022_model_path
from basic_pitch.inference import Model
from basic_pitch.stems import predict_multitrack

model = Model(build_icassp_2022_model_path(FilenameSuffix.onnx))
stem_results, multitrack_midi = predict_multitrack(
    "song.mp3",
    model_or_model_path=model,
    demucs_model="htdemucs",
    include_drums=True,
    auto_tempo=True,
    pitch_bend_range_semitones=2,
)
multitrack_midi.write("song_multitrack.mid")
```

Additional public helpers added in this fork:
- `basic_pitch.stems.predict_multitrack_and_save`, `StemProfile`, `DEFAULT_STEM_PROFILES`, `separate_stems`, `load_stems_from_dir`, `merge_stem_instruments`
- `basic_pitch.drums.transcribe_drums_audio`, `DrumTranscriptionConfig`
- `basic_pitch.inference.predict_from_audio`, `run_inference_from_audio`, `estimate_tempo`, plus opt-in kwargs on `predict()` (`auto_tempo`, `energy_tolerance`, `rms_gate_db`, `use_audio_velocity`, `smooth_pitch_bends`, `pitch_bend_range_semitones`, `reset_pitch_bends`, `instrument_program`, `instrument_name`, `monophonic`)
- `basic_pitch.note_creation.apply_rms_gate`, `apply_audio_velocity`, `filter_monophonic_notes`

---

### Research Paper
This library was released in conjunction with Spotify's publication at [ICASSP 2022](https://2022.ieeeicassp.org/). You can read more about this research in the paper, [A Lightweight Instrument-Agnostic Model for Polyphonic Note Transcription and Multipitch Estimation](https://arxiv.org/abs/2203.09893).

If you use this library in academic research, consider citing it:
```bibtex
@inproceedings{2022_BittnerBRME_LightweightNoteTranscription_ICASSP,
  author= {Bittner, Rachel M. and Bosch, Juan Jos\'e and Rubinstein, David and Meseguer-Brocal, Gabriel and Ewert, Sebastian},
  title= {A Lightweight Instrument-Agnostic Model for Polyphonic Note Transcription and Multipitch Estimation},
  booktitle= {Proceedings of the IEEE International Conference on Acoustics, Speech, and Signal Processing (ICASSP)},
  address= {Singapore},
  year= 2022,
}
```

**Note that we have improved Basic Pitch beyond what was presented in this paper. Therefore, if you use the output of Basic Pitch in academic research,
we recommend that you cite the version of the code that was used.**

### Demo
If, for whatever reason, you're not yet completely inspired, or you're just like so totally over the general vibe and stuff, checkout our snappy demo website, [basicpitch.io](https://basicpitch.io), to experiment with our model on whatever music audio you provide!


## Installation

`basic-pitch` is available via PyPI. To install the current release:

    pip install basic-pitch

To update Basic Pitch to the latest version, add `--upgrade` to the above command.

#### Compatible Environments:
- MacOS, Windows and Ubuntu operating systems
- Python versions 3.7, 3.8, 3.9, 3.10, 3.11
- **For Mac M1 hardware, we currently only support python version 3.10. Otherwise, we suggest using a virtual machine.**


### Model Runtime

Basic Pitch comes with the original TensorFlow model and the TensorFlow model converted to [CoreML](https://developer.apple.com/documentation/coreml), [TensorFlowLite](https://www.tensorflow.org/lite), and [ONNX](https://onnx.ai/). By default, Basic Pitch will _not_ install TensorFlow as a dependency *unless you are using Python>=3.11*. Instead, by default, CoreML will be installed on MacOS, TensorFlowLite will be installed on Linux and ONNX will be installed on Windows. If you want to install TensorFlow along with the default model inference runtime, you can install TensorFlow via `pip install basic-pitch[tf]`.

## Usage

### Model Prediction

### Model Runtime

By default, Basic Pitch will attempt to load a model in the following order:

1. TensorFlow
2. CoreML
3. TensorFlowLite
4. ONNX

Additionally, the module variable ICASSP_2022_MODEL_PATH will default to the first available version in the list.

We will explain how to override this priority list below. Because all other model serializations were converted from TensorFlow, we recommend using TensorFlow when possible. N.B. Basic Pitch does not install TensorFlow by default to save the user time when installing and running Basic Pitch.

#### Command Line Tool

This library offers a command line tool interface. A basic prediction command will generate and save a MIDI file transcription of audio at the `<input-audio-path>` to the `<output-directory>`:

```bash
basic-pitch <output-directory> <input-audio-path>
```

For example: 
```
basic-pitch /output/directory/path /input/audio/path
```

To process more than one audio file at a time:

```bash
basic-pitch <output-directory> <input-audio-path-1> <input-audio-path-2> <input-audio-path-3>
```

Optionally, you may append any of the following flags to your prediction command to save additional formats of the prediction output to the `<output-directory>`:

- `--sonify-midi` to additionally save a `.wav` audio rendering of the MIDI file.
- `--save-model-outputs` to additionally save raw model outputs as an NPZ file.
- `--save-note-events` to additionally save the predicted note events as a CSV file.

If you want to use a non-default model type (e.g., use CoreML instead of TF), use the `--model-serialization` argument. The CLI will change the loaded model to the type you prefer.

To discover more parameter control, run:
```bash
basic-pitch --help
```

#### Programmatic

**predict()**

Import `basic-pitch` into your own Python code and run the [`predict`](basic_pitch/inference.py) functions directly, providing an `<input-audio-path>` and returning the model's prediction results:

```python
from basic_pitch.inference import predict
from basic_pitch import ICASSP_2022_MODEL_PATH

model_output, midi_data, note_events = predict(<input-audio-path>)
```

- `<minimum-frequency>` & `<maximum-frequency>` (*float*s) set the maximum and minimum allowed note frequency, in Hz, returned by the model. Pitch events with frequencies outside of this range will be excluded from the prediction results.
- `model_output` is the raw model inference output
- `midi_data` is the transcribed MIDI data derived from the `model_output`
- `note_events` is a list of note events derived from the `model_output`

Note: As mentioned previously, ICASSP_2022_MODEL_PATH will default to the runtime first supported in the list TensorFlow, CoreML, TensorFlowLite, ONNX.

**predict() in a loop**

To run prediction within a loop, you'll want to load the model yourself and provide `predict()` with the loaded model object itself to be used for repeated prediction calls, in order to avoid redundant and sluggish model loading.

```python
import tensorflow as tf

from basic_pitch.inference import predict, Model
from basic_pitch import ICASSP_2022_MODEL_PATH

basic_pitch_model = Model(ICASSP_2022_MODEL_PATH))

for x in range():
    ...
    model_output, midi_data, note_events = predict(
        <loop-x-input-audio-path>,
        basic_pitch_model,
    )
    ...
```

**predict_and_save()**

If you would like `basic-pitch` orchestrate the generation and saving of our various supported output file types, you may use [`predict_and_save`](basic_pitch/inference.py) instead of using [`predict`](basic_pitch/inference.py) directly:

```python
from basic_pitch.inference import predict_and_save

predict_and_save(
    <input-audio-path-list>,
    <output-directory>,
    <save-midi>,
    <sonify-midi>,
    <save-model-outputs>,
    <save-notes>,
    <model-path>
)
```

where:
   - `<input-audio-path-list>` & `<output-directory>`
        - directory paths for `basic-pitch` to read from/write to.
   - `<save-midi>`
        - *bool* to control generating and saving a MIDI file to the `<output-directory>`
   - `<sonify-midi>`
        - *bool* to control saving a WAV audio rendering of the MIDI file to the `<output-directory>`
   - `<save-model-outputs>`
        - *bool* to control saving the raw model output as a NPZ file to the `<output-directory>`
   - `<save-notes>`
        - *bool* to control saving predicted note events as a CSV file `<output-directory>`
   - `<model-path>`
        - *str* or *pathlib.Path* local path from where to load the model, can eg: use the path obtained with `from basic_pitch import ICASSP_2022_MODEL_PATH`




### Model Input

**Supported Audio Codecs**

   `basic-pitch` accepts all sound files that are compatible with its version of [`librosa`](https://librosa.org/doc/latest/index.html), including:

- `.mp3`
- `.ogg`
- `.wav`
- `.flac`
- `.m4a`

**Mono Channel Audio Only**

While you may use stereo audio as an input to our model, at prediction time, the channels of the input will be down-mixed to mono, and then analyzed and transcribed.

**File Size/Audio Length**

This model can process any size or length of audio, but processing of larger/longer audio files could be limited by your machine's available disk space. To process these files, we recommend streaming the audio of the file, processing windows of audio at a time.

**Sample Rate**

Input audio maybe be of any sample rate, however, all audio will be resampled to 22050 Hz before processing.

### VST

Thanks to DamRsn for developing this working VST version of basic-pitch! - https://github.com/DamRsn/NeuralNote


## Contributing

Contributions to `basic-pitch` are welcomed! See [CONTRIBUTING.md](CONTRIBUTING.md) for details.

## Copyright and License
`basic-pitch` is Copyright 2022 Spotify AB.

This software is licensed under the Apache License, Version 2.0 (the "Apache License"). You may choose either license to govern your use of this software only upon the condition that you accept all of the terms of either the Apache License.

You may obtain a copy of the Apache License at:

http://www.apache.org/licenses/LICENSE-2.0


Unless required by applicable law or agreed to in writing, software distributed under the Apache License or the GPL License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the Apache License for the specific language governing permissions and limitations under the Apache License.

