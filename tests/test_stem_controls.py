"""Exercise CLI validation and forwarding through the multitrack save path."""

from pathlib import Path
from typing import List, Optional
from unittest.mock import Mock, patch

import pytest

from basic_pitch.inference import Model
from basic_pitch.predict import main
from basic_pitch.stems import predict_multitrack


@pytest.mark.parametrize(
    "flags, message",
    [
        (["--refine-reattacks"], "--separate-stems or --stems-dir"),
        (["--stem-floor-db", "-50"], "--separate-stems or --stems-dir"),
        (["--no-stem-floor"], "--separate-stems or --stems-dir"),
        (["--separate-stems", "--no-stem-floor", "--stem-floor-db", "-50"], "either"),
        (["--separate-stems", "--stem-floor-db", "nan"], "finite"),
        (["--separate-stems", "--stem-floor-db", "1"], "non-positive"),
    ],
)
def test_invalid_cli_controls(flags: List[str], message: str, capsys: pytest.CaptureFixture[str]) -> None:
    with patch("sys.argv", ["basic-pitch", *flags, "out", "input.wav"]), pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert message in capsys.readouterr().err.splitlines()[-1]


@pytest.mark.parametrize("floor", [1.0, float("nan"), float("-inf")])
def test_api_rejects_invalid_floor_before_loading_model(floor: float) -> None:
    with pytest.raises(ValueError, match="Stem floor"):
        predict_multitrack("input.wav", stem_floor_db=floor)


@pytest.mark.parametrize(
    "flags, floor, refine",
    [
        (["--separate-stems"], -44.0, False),
        (["--stems-dir", "stems", "--stem-floor-db", "-50", "--refine-reattacks"], -50.0, True),
        (["--separate-stems", "--no-stem-floor"], None, False),
        (["--separate-stems", "--stem-floor-db", "0"], 0.0, False),
    ],
)
def test_cli_forwards_controls(tmp_path: Path, flags: List[str], floor: Optional[float], refine: bool) -> None:
    audio = tmp_path / "input.wav"
    audio.touch()
    argv = ["basic-pitch", *flags, str(tmp_path), str(audio)]
    with patch("sys.argv", argv), patch("basic_pitch.predict.Model", return_value=Mock(spec=Model)):
        with patch("basic_pitch.stems.predict_multitrack", return_value=({}, Mock())) as predict:
            main()
    predict.assert_called_once()
    assert predict.call_args.kwargs["stem_floor_db"] == floor
    assert predict.call_args.kwargs["refine_reattacks"] is refine
