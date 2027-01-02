# Performance probes

`--performance-package` compares a transcription with its recording, proposes edits and keeps the
ones that measure closer. This page lists what it checks, how each check is tested and what is
still missing. [The README](../README.md#run-every-check-from-one-command) has the commands.

## How an edit is judged

1. The edit is played with everything else from its stem and compared with that stem, only in the
   passages that it changes.
2. If it is closer, it is played in the full mix and compared with the recording.
3. It stays if no mix measure falls clearly and their average does not fall.

Each result goes into `probes.json`. Refused edits are in no export. The checks compare sound with
sound, so they narrow the options down and a listener still has to agree.

All thresholds are general. The code holds no song names, cue times or recordings, and the tests
make their own sounds.

## Coverage

| Question | Module | Tests |
| --- | --- | --- |
| Is the tempo exact over the whole song, or half or double? | `tempo_review` | `test_tempo_review` |
| Does the tempo change for good, and does each stem repeat on its own clock? | `tempo_map` | `test_tempo_map` |
| Does anybody sing, and does a bowed line cross stems? | `stem_identity` | `test_stem_identity` |
| Is a vocal slide sung or a synth? | `performance_sounds` | `test_performance_sounds` |
| Is each part closer to its stem than before? | `performance_stems` | `test_performance_stems` |
| Does each repeat follow the recording and its peers? | `performance_takes` | `test_performance_takes` |
| Is a full break silent? | `silent_breaks` | `test_silent_breaks` |
| Does the bass slide? | `performance_slides` | `test_performance_slides` |
| Is one bass swell one note? | `performance_pulses` | `test_performance_pulses` |
| Is a note in the octave of the melody? | `performance_register` | `test_performance_register` |
| Does a bass go below the usual range? | `performance_stems` | `test_performance_stems` |
| Is there a second voice, or only an overtone? | `performance_register` | `test_performance_register` |
| Do struck notes start at the attacks, after the delay of their sound? | `performance_picks` | `test_performance_picks` |
| Did a pick move to another stem or get masked? | `performance_attacks` | `test_performance_attacks` |
| Is a siren or a falling shot one bent note? | `performance_gestures` | `test_performance_gestures` |
| Is a kick a new attack, and is a hit hidden under another? | `performance_strikes` | `test_performance_strikes` |
| Do hits with one sound share a label, a time and a level? | `performance_strikes` | `test_performance_strikes` |
| Did a fill return at another level? | `drum_fills` | `test_drum_fills` |
| Does a kick ring, or a hit swell into the beat? | `performance_rings` | `test_performance_rings` |
| Is the kick one programmed sample, and what sounds under it? | `pulse_kit` | `test_pulse_kit` |
| Does a soft brush or shaker repeat where the part is silent? | `soft_strokes` | `test_soft_strokes` |
| Does noise swell more than once without a note? | `performance_rings` | `test_soft_strokes` |
| Is a whole kit closer at the same loudness, band by band? | `kit_check` | `test_pulse_kit` |
| Which voice and kit are closest at the recorded level? | `performance_sounds` | `test_performance_sounds` |
| Which stock sounds add up to the drums, at which pitch and with which fade? | `gm_drums`, `resonances` | `test_bank_free` |
| What does a bass play on each side, with its slides and its level? | `gm_bass` | `test_bank_free` |
| Does a new part come closer, and does the saved file keep everything else? | `gm_refit` | `test_bank_free` |
| Can sine waves and noise play a stem without any sample? | `synth_score`, `synth_player` | `test_synth_score` |
| Do sampled hits speak early or late? | `performance_sounds` | `test_performance_sounds` |
| Do electric guitars or a picked bass suit the same notes? | `performance_trials` | `test_performance_trials` |
| Is an edit closer alone and in the mix? | `performance_trials` | `test_performance_trials` |
| Do saved files keep their channels and bend ranges? | `performance_file` | `test_performance_file` |
| Does the mixer keep one clock and the recorded balance? | `performance_mixer` | `test_performance_mixer` |
| Do layered sources of one part start together and share its level? | `performance_mixer` | `test_performance_mixer` |
| Can a listener still choose the guitar sound that was not kept? | `performance_mixer` | `test_performance_mixer` |
| Does each stem and track have one fader, and does a mix name what it leaves out? | `performance_mixer` | `test_performance_mixer` |
| Which passages show a change of sound? | `performance_passages` | `test_performance_passages` |
| Which stem did each track of an older package come from? | `saved_mixer` | `test_saved_mixer` |
| Are the files, owners, mixes and passages of a saved mixer in order? | `performance_mixer` | `test_performance_mixer` |
| Does a sampler key with over 127 layers keep them all? | `soundfont` | `test_saved_mixer` |

The mixer test opens the page in headless Chromium and WebKit browsers when Playwright is installed.
It plays every preset and compares an exported WAV with the sources. Without a browser, that test is
skipped.

The usual kit made from a recording has at most three layers for each key. A programmed kick allows
more, up to 39, because each sound can be heard alone once the kick is taken out.
`soundfont.place_layers` is for sampler studies with more than 127. It moves the trigger and the root
of a zone to an unused key together, so the sample keeps its pitch and the General MIDI part keeps
its real keys.

### When the whole drum part is written again

The other drum edits correct one thing at a time. They cannot repair a part that took the click of
each kick for a snare. `pulse_kit` does, but only for a drum machine or a sampled kick:

1. At least 20 low hits must rise out of silence and keep to the beat of the tempo map.
2. At least 90% of them must share the waveform of their own kick at the best lag.
3. The kicks are subtracted. If more than 35% of the low sound is left, the trial stops.
4. What is left is grouped by sound and named. Every hit keeps its own time and level, so a rest stays
   empty and a filtered section stays quiet.

`kit_check` then compares the new part with the settled one. Both play at the same loudness, within
0.35 LU, alone and over the same other parts. The error in seven bands must fall in both places. Attacks,
coverage, gaps and delay may not get worse in either. Of six local recordings with such a kick, this
kept the new part once. In the others the attacks, the coverage or the gaps got worse, so the settled
part stayed.

With `--source-sounds`, the same hits also make a kit with a layer for each clear difference in tone
or level. It has to pass the same check against the smaller kit.

### When soft strokes are added

A quiet brush hardly moves the usual measurements, so a missing one is easy to overlook and a false one
is easy to add. `soft_strokes` asks for more evidence:

1. High strokes that sound alone in the drum stem, where the part is silent, teach one waveform. Every
   fourth of them is held out.
2. That waveform is searched for in the stem and in the recording. The recording is used only if it
   confirms the strokes in the stem and has as many. A weak match needs a clear neighbour, and at least
   twelve strokes must be found.
3. The strokes take their own times and levels. If the part already plays some of them on one key, the
   others take that key too, as long as it passes the check.
4. The high bands must come closer at the strokes and at the ones held out. They may not get further away
   between the strokes, so a rest cannot fill up. The `kit_check` limits apply as well.

Slow noise swells need at least three copies with the same waveform, each missing from the part.

### When no sound may come from the recording

A kit sampled from the recording is the closest, but it cannot be shared and needs its SoundFont.
`--bank-free` looks for the best result without one, in two separate ways.

**With stock sounds.** `gm_drums` splits the low drums into five bands. The tone in each one becomes a
track with its own pitch and fade, played by a plain synth patch. The patch is played once, and its
expression is corrected by what was heard. Every percussion key of the kit is measured too. What the
tones leave over goes to the hits that explain most of it, and a hit has to start at a rise in the stem.
`gm_bass` follows one line through its slides, for each side if the two differ. `gm_refit` then decides:

1. A part plays as loudly as its stem, alone and over parts that do not change.
2. The error in seven bands has to fall in both places, and nothing else may get worse.
3. Drums are settled first, and the bass is judged on top of them.
4. The new tracks go into a copy of the saved file. Every other track and the tempo map stay as they were,
   message by message. That file is played again and has to pass as well.

If the chosen kit is not the standard one, the report also says how the file sounds with the standard kit.

**With a synth of its own.** `synth_score` follows the tones of any stem with their phase, and describes
the rest as noise in eight bands. Silence stays silent, and noise never fades in before its attack. Sides
that are out of phase get tones of their own, because they would cancel in the middle. `synth_player`
plays the files without samples. A part that is refused gets another chance after the others, since a
wrong neighbour can hide the gain. These files are never named or offered as General MIDI.

These are results for two dance instrumentals. The first number is the error in seven bands, where 0 is an
exact match, and the second is how well the attacks agree, where 1 is an exact match.

| Full mix | Saved performance | Stock sounds | Synth |
| --- | --- | --- | --- |
| First instrumental | 0.584, 0.80 | 0.377, 0.92 | 0.078, 0.99 |
| Second instrumental | 0.510, 0.70 | 0.286, 0.94 | 0.082, 0.98 |

## Tried and left out

- **Removing overtones from guitar and piano.** Taking out quiet notes that match the overtones of
  a lower note lowered the match in every combination that was tried.
- **Setting the kit level by its attacks.** This made attacks line up better and moved pitch and
  coverage further away. The loudness of the stem now sets the level, and attacks are reported.
- **A picked bass for every rock part.** It is tried, but its tone was further from every bass stem
  that was measured. The round bass stays unless the stem says otherwise.

## Still missing

- **Strokes with their own samples.** The package does not build sampled guitars, basses or strings,
  or cut each stroke to its measured render time. General MIDI sets a limit on tone and timing.
- **Alternate endings of a phrase.** Each attack is matched by its own sound, so a changed ending does
  not copy the usual one. Whole endings are not tried in another order.
- **Exposing a part by subtracting aligned repeats.** This is done for a repeated horn under a siren,
  but not for a piano answer or a second bass articulation.
- **Falling dub sounds under a long bass note.** A falling shot is found. A deep glide beneath it is
  only followed when the bass stem holds it as a slide.
- **An effect in two stems.** A siren that crosses from the vocal stem to the other instruments plays
  as one track and is compared with the second stem. The first stem then scores lower than it sounds.
- **Stereo.** The usual edits compare stems in mono, so the left and right strokes of a doubled guitar
  are not told apart. The mixer and `--bank-free` use stereo stems when they are available. Low drum tones
  that are a quarter of a cycle apart on the two sides can still cancel when the stock version is fitted.
- **Ringing treble with stock sounds.** Only the low drums get tones of their own. A long bright ring plays
  as the nearest percussion key. Guitars, voices and other parts keep the sounds of the saved performance.
- **A last balance over all parts.** Each new part takes the loudness of its stem. The levels are not
  adjusted again once every part is in place, and short sections are not checked one by one.
- **Hats that a snare covers.** A louder snare hides the evidence, so their timing is not corrected.
- **Notes that two bowed tracks share.** Both can keep the same note where a line crosses stems.
- **Unclear stems.** A stem that is mostly leakage is never used as evidence, so its part stays as it
  was transcribed.
- **Rolls and noise textures.** A bubble roll or filtered noise plays as the nearest General MIDI
  effect, without a check of each impulse.
