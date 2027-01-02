#!/usr/bin/env python
# encoding: utf-8
#
# Copyright 2022 Spotify AB
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import argparse
import math
import os
import pathlib
import traceback

from basic_pitch import (
    ICASSP_2022_MODEL_PATH,
    ONNX_PRESENT,
    FilenameSuffix,
    build_icassp_2022_model_path,
)
from basic_pitch.inference import Model
from basic_pitch.effect_detection import ISOLATED_CLASSES
from basic_pitch.sound_events import SOUND_CLASSES

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"


def main() -> None:
    """Handle command line arguments. Entrypoint for this script."""
    parser = argparse.ArgumentParser(description="Predict midi from audio.")
    parser.add_argument("output_dir", type=str, help="directory to save outputs")
    parser.add_argument(
        "audio_paths",
        type=str,
        nargs="+",
        help="Space separated paths to the input audio files.",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="path to the saved model directory. Defaults to a ICASSP 2022 model. "
        "The preferred model is determined by the first library available in "
        "[tensorflow, coreml, tensorflow-lite, onnx]",
    )
    parser.add_argument(
        "--model-serialization",
        type=str,
        choices=["tf", "coreml", "tflite", "onnx"],
        help="If used, --model-path is ignored and instead the model serialization type" "specified is used.",
    )
    parser.add_argument(
        "--save-midi",
        action="store_true",
        default=True,
        help="Create a MIDI file.",
    )
    parser.add_argument(
        "--sonify-midi",
        action="store_true",
        help="Create an audio .wav file which sonifies the MIDI outputs.",
    )
    parser.add_argument(
        "--save-model-outputs",
        action="store_true",
        help="Save the raw model output as an npz file.",
    )
    parser.add_argument(
        "--save-note-events",
        action="store_true",
        help="Save the predicted note events as a csv file.",
    )
    parser.add_argument(
        "--onset-threshold",
        type=float,
        default=0.5,
        help="The minimum likelihood for an onset to occur, between 0 and 1.",
    )
    parser.add_argument(
        "--frame-threshold",
        type=float,
        default=0.3,
        help="The minimum likelihood for a frame to sustain, between 0 and 1.",
    )
    parser.add_argument(
        "--minimum-note-length",
        type=float,
        default=127.70,
        help="The minimum allowed note length, in miliseconds.",
    )
    parser.add_argument(
        "--minimum-frequency",
        type=float,
        default=None,
        help="The minimum allowed note frequency, in Hz.",
    )
    parser.add_argument(
        "--maximum-frequency",
        type=float,
        default=None,
        help="The maximum allowed note frequency, in Hz.",
    )
    parser.add_argument(
        "--multiple-pitch-bends",
        action="store_true",
        help="Allow overlapping notes in midi file to have pitch bends. Note: this will map each "
        "pitch to its own instrument",
    )
    parser.add_argument(
        "--sonification-samplerate",
        type=int,
        default=44100,
        help="The samplerate for sonified audio files.",
    )
    parser.add_argument(
        "--midi-tempo",
        type=float,
        default=None,
        help="The tempo for the midi file (defaults to 120, or auto-detected with --auto-tempo / --separate-stems).",
    )
    parser.add_argument(
        "--auto-tempo",
        default=False,
        action="store_true",
        help="Automatically estimate tempo (BPM) from the input audio.",
    )
    parser.add_argument(
        "--energy-tolerance",
        type=int,
        default=11,
        help="Maximum consecutive below-threshold frames bridged within a note (default 11).",
    )
    parser.add_argument(
        "--rms-gate-db",
        type=float,
        default=None,
        help="Suppress note activations when frame RMS is below this many dB from the 95th percentile (e.g. -30).",
    )
    parser.add_argument(
        "--stem-floor-db",
        type=float,
        help="Minimum melodic level relative to the strongest stem (default -44 dB).",
    )
    parser.add_argument(
        "--no-stem-floor",
        action="store_true",
        help="Use only each stem's own RMS gate. Useful for very quiet instruments.",
    )
    parser.add_argument(
        "--audio-velocity",
        default=False,
        action="store_true",
        help="Scale MIDI note velocities using local audio loudness.",
    )
    parser.add_argument(
        "--smooth-pitch-bends",
        default=False,
        action="store_true",
        help="Use sub-bin parabolic interpolation, smoothing, and zero-reset for pitch bends.",
    )
    parser.add_argument(
        "--refine-reattacks",
        action="store_true",
        help="Join split notes on polyphonic stems when a single rhythmic pulse and continuous audio support them.",
    )
    parser.add_argument(
        "--review-riffs",
        action="store_true",
        help="Save matching phrases and possible pitch differences in a separate JSON report.",
    )
    parser.add_argument(
        "--refine-riffs",
        action="store_true",
        help="Use repeats and local audio to correct pitches and recover piano attacks. Includes --review-riffs.",
    )
    parser.add_argument(
        "--auto-tune",
        action="store_true",
        help="Gently stabilise monophonic stem pitch bends using the mix tuning and key.",
    )
    parser.add_argument(
        "--tune-strength",
        type=float,
        help="Set auto-tune strength from 0 to 1 (default 0.45 with --auto-tune). Implies --auto-tune.",
    )
    parser.add_argument(
        "--pitch-bend-range",
        type=int,
        default=2,
        help="Pitch bend wheel range in semitones (default 2; emits RPN 0,0 sensitivity when != 2).",
    )
    parser.add_argument(
        "--performance",
        action="store_true",
        help="Separate six stems or reuse --stems-dir, refine timing, and shape a General MIDI performance.",
    )
    parser.add_argument(
        "--performance-package",
        action="store_true",
        help="Run --performance, check both renders against the recording and save MIDI parts, a player and a ZIP.",
    )
    parser.add_argument(
        "--no-corrections",
        action="store_true",
        help="Leave the performance as arranged. By default, --performance-package keeps small timing and pitch edits "
        "that bring playback closer to the recording.",
    )
    parser.add_argument(
        "--no-sound-matching",
        action="store_true",
        help="Keep the arranged voice and drum kit. By default, --performance-package plays them with the General MIDI "
        "sounds closest to their stems.",
    )
    parser.add_argument(
        "--source-sounds",
        action="store_true",
        help="Sample instruments, recorded vocal slices, drum hits and a stereo Live kit from their stems. "
        "The local MIDI and sound bank stay out of the ZIP. Requires --performance-package.",
    )
    parser.add_argument(
        "--bank-free",
        action="store_true",
        help="Also fit the drums and bass to stock General MIDI sounds, and write every part for a small synth that "
        "needs no samples. Both stay in a local folder. Requires --performance-package.",
    )
    parser.add_argument(
        "--render-style",
        choices=("default", "rock"),
        default="default",
        help="Rock also tries muted and driven guitars and a picked bass on the same notes, and keeps each only if it "
        "is closer to the recording alone and in the mix. Requires --performance-package.",
    )
    parser.add_argument(
        "--render-mp3",
        action="store_true",
        help="Render the performance MIDI with FluidSynth and FFmpeg. Requires --performance.",
    )
    parser.add_argument(
        "--separate-stems",
        default=False,
        action="store_true",
        help="Separate audio into stems (vocals, bass, other, drums) via Demucs and create a multi-track MIDI.",
    )
    parser.add_argument(
        "--demucs-model",
        type=str,
        default=None,
        help="Demucs model (htdemucs by default, htdemucs_6s with --performance).",
    )
    parser.add_argument(
        "--demucs-device",
        type=str,
        default="auto",
        help="Compute device for Demucs: auto, mps, cuda, or cpu (default: auto).",
    )
    parser.add_argument(
        "--stems-dir",
        type=str,
        default=None,
        help="Reuse pre-separated <stem>.wav or <stem>.flac files from this directory instead of running Demucs.",
    )
    parser.add_argument(
        "--save-stems",
        default=False,
        action="store_true",
        help="Save separated stem WAV files alongside outputs when using --separate-stems.",
    )
    parser.add_argument(
        "--save-stem-midis",
        default=False,
        action="store_true",
        help="Also save an individual MIDI file for each separated stem.",
    )
    parser.add_argument(
        "--no-drums",
        default=False,
        action="store_true",
        help="Omit the GM drum track when using --separate-stems.",
    )
    parser.add_argument(
        "--detect-sound",
        action="append",
        choices=sorted(set(SOUND_CLASSES) | set(ISOLATED_CLASSES)),
        default=[],
        help="Find a sound in the mix or isolated stems and give it a MIDI track. Repeat for more sounds. "
        "Requires --separate-stems or --stems-dir. Downloads a 16 MB model on first use.",
    )
    parser.add_argument(
        "--save-effect-samples",
        action="store_true",
        help="Save detected telephone and whinny audio with matching sampler MIDI, WAVs, SFZ and SoundFont.",
    )
    parser.add_argument(
        "--refine-picking",
        action="store_true",
        help="Recover missed guitar attacks when repeated runs agree across separated stems.",
    )
    parser.add_argument(
        "--refine-rhythm",
        action="store_true",
        help="Check automatic tempo against subdivisions and collapse repeated composite drum triggers.",
    )
    parser.add_argument(
        "--overwrite",
        default=False,
        action="store_true",
        help="Overwrite existing output files instead of failing.",
    )
    parser.add_argument(
        "--debug-file",
        default=None,
        help="Optional file for debug output for inference.",
    )
    parser.add_argument(
        "--no-melodia",
        default=False,
        action="store_true",
        help="Skip the melodia trick.",
    )
    args = parser.parse_args()
    if args.performance_package:
        args.performance = True
        if args.model_serialization is None and args.model_path is None and ONNX_PRESENT:
            args.model_serialization = "onnx"
    for option in ("no_corrections", "no_sound_matching", "source_sounds", "bank_free"):
        if getattr(args, option) and not args.performance_package:
            parser.error(f"--{option.replace('_', '-')} requires --performance-package")
    if args.render_style != "default" and (args.no_corrections or not args.performance_package):
        parser.error("--render-style requires --performance-package with corrections")
    if args.render_mp3 and not args.performance:
        parser.error("--render-mp3 requires --performance")
    if args.performance and not args.stems_dir:
        args.separate_stems = True
    if args.refine_reattacks and not (args.separate_stems or args.stems_dir):
        parser.error("--refine-reattacks requires --separate-stems or --stems-dir")
    if args.no_stem_floor or args.stem_floor_db is not None:
        if not (args.separate_stems or args.stems_dir):
            parser.error("Stem level controls require --separate-stems or --stems-dir")
        if args.no_stem_floor and args.stem_floor_db is not None:
            parser.error("Choose either --no-stem-floor or --stem-floor-db")
        if args.stem_floor_db is not None and (not math.isfinite(args.stem_floor_db) or args.stem_floor_db > 0):
            parser.error("--stem-floor-db must be a finite, non-positive dB value")
    if (args.review_riffs or args.refine_riffs) and not (args.separate_stems or args.stems_dir):
        parser.error("Riff analysis requires --separate-stems or --stems-dir")
    if args.detect_sound and not (args.separate_stems or args.stems_dir):
        parser.error("--detect-sound requires --separate-stems or --stems-dir")
    if args.save_effect_samples and not set(args.detect_sound).intersection(ISOLATED_CLASSES):
        parser.error("--save-effect-samples requires --detect-sound telephone or --detect-sound whinny")
    if args.refine_rhythm and not (args.separate_stems or args.stems_dir):
        parser.error("--refine-rhythm requires --separate-stems or --stems-dir")
    if args.refine_picking and not (args.separate_stems or args.stems_dir):
        parser.error("--refine-picking requires --separate-stems or --stems-dir")
    if (args.auto_tune or args.tune_strength is not None) and not (args.separate_stems or args.stems_dir):
        parser.error("--auto-tune requires --separate-stems or --stems-dir")
    if args.tune_strength is not None and not 0 <= args.tune_strength <= 1:
        parser.error("--tune-strength must be between 0 and 1")
    strength = (
        args.tune_strength if args.tune_strength is not None else (0.45 if args.auto_tune or args.performance else 0.0)
    )

    print("")
    print("✨✨✨✨✨✨✨✨✨")
    print("✨ Basic Pitch  ✨")
    print("✨✨✨✨✨✨✨✨✨")
    print("")

    # tensorflow is very slow to import
    # this import is here so that the help messages print faster
    print("Importing the ML infrence library (this may take a few seconds)...")
    from basic_pitch.inference import (
        predict_and_save,
        verify_output_dir,
        verify_input_path,
    )

    output_dir = pathlib.Path(args.output_dir)
    verify_output_dir(output_dir)

    audio_path_list = [pathlib.Path(audio_path) for audio_path in args.audio_paths]
    for audio_path in audio_path_list:
        verify_input_path(audio_path)

    if args.model_serialization:
        model = Model(build_icassp_2022_model_path(FilenameSuffix[args.model_serialization]))
    else:
        model = Model(args.model_path or ICASSP_2022_MODEL_PATH)

    try:
        if args.separate_stems or args.stems_dir:
            from basic_pitch.stems import DEFAULT_STEM_FLOOR_DB, predict_multitrack_and_save

            stem_floor = args.stem_floor_db if args.stem_floor_db is not None else DEFAULT_STEM_FLOOR_DB

            predict_multitrack_and_save(
                audio_path_list,
                output_dir,
                args.save_midi,
                args.sonify_midi,
                args.save_note_events,
                model,
                demucs_model=args.demucs_model,
                demucs_device=args.demucs_device,
                stems_dir=args.stems_dir,
                save_stems=args.save_stems,
                save_stem_midis=args.save_stem_midis,
                include_drums=not args.no_drums,
                midi_tempo=args.midi_tempo,
                auto_tempo=args.auto_tempo or args.midi_tempo is None,
                melodia_trick=not args.no_melodia,
                sonification_samplerate=args.sonification_samplerate,
                pitch_bend_range_semitones=args.pitch_bend_range,
                overwrite=args.overwrite,
                sound_labels=args.detect_sound,
                auto_tune_strength=strength,
                review_riffs=args.review_riffs,
                refine_riffs=args.refine_riffs,
                stem_floor_db=None if args.no_stem_floor else stem_floor,
                refine_reattacks=args.refine_reattacks,
                refine_rhythm=args.refine_rhythm,
                refine_picking=args.refine_picking,
                save_effect_samples=args.save_effect_samples,
                performance=args.performance,
                render_mp3=args.render_mp3,
                performance_package=args.performance_package,
                corrections=not args.no_corrections,
                match_sounds=not args.no_sound_matching,
                source_sounds=args.source_sounds,
                render_style=args.render_style,
                bank_free=args.bank_free,
            )
        else:
            predict_and_save(
                audio_path_list,
                output_dir,
                args.save_midi,
                args.sonify_midi,
                args.save_model_outputs,
                args.save_note_events,
                model,
                args.onset_threshold,
                args.frame_threshold,
                args.minimum_note_length,
                args.minimum_frequency,
                args.maximum_frequency,
                args.multiple_pitch_bends,
                not args.no_melodia,
                pathlib.Path(args.debug_file) if args.debug_file else None,
                args.sonification_samplerate,
                args.midi_tempo if args.midi_tempo is not None else 120.0,
                auto_tempo=args.auto_tempo,
                energy_tolerance=args.energy_tolerance,
                rms_gate_db=args.rms_gate_db,
                use_audio_velocity=args.audio_velocity,
                smooth_pitch_bends=args.smooth_pitch_bends,
                pitch_bend_range_semitones=args.pitch_bend_range,
                reset_pitch_bends=args.smooth_pitch_bends,
                overwrite=args.overwrite,
            )
        print("\n✨ Done ✨\n")
    except IOError as ioe:
        if args.performance:
            parser.error(str(ioe))
        print(ioe)
    except Exception as e:
        if args.performance:
            parser.error(str(e))
        print("🚨 Something went wrong 😔 - see the traceback below for details.")
        print("")
        print(e)
        print(traceback.format_exc())


if __name__ == "__main__":
    main()
