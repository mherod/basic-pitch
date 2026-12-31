"""Existing MIDI and audio exports can be assessed independently of inference."""

import json
from pathlib import Path
from typing import List
from unittest.mock import Mock

import pretty_midi
import pytest

from basic_pitch import performance_recheck as cli


@pytest.fixture
def evaluate(monkeypatch: pytest.MonkeyPatch) -> Mock:
    evaluate_audio = Mock(return_value={"before": {"lag_ms": 35}, "after": {"lag_ms": 5}})
    monkeypatch.setattr(cli, "evaluate_audio", evaluate_audio)
    return evaluate_audio


@pytest.fixture
def inputs(tmp_path: Path) -> List[str]:
    files = [tmp_path / name for name in ("source.webm", "old render.mp3", "new.wav")]
    for file in files:
        file.touch()
    return [str(file) for file in files]


def test_recheck_uses_recordings_directly(
    inputs: List[str], evaluate: Mock, capsys: pytest.CaptureFixture[str]
) -> None:
    cli.main(inputs)
    evaluate.assert_called_once_with(*map(Path, inputs))
    assert json.loads(capsys.readouterr().out) == evaluate.return_value


def test_midi_candidates_render_separately_and_cleanup(
    inputs: List[str], tmp_path: Path, evaluate: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    render = Mock()
    monkeypatch.setattr(cli, "render_performance", render)
    output = tmp_path / "report.json"
    mid = tmp_path / "part.MID"
    pretty_midi.PrettyMIDI().write(str(mid))
    cli.main([inputs[0], str(mid), str(mid), "--output", str(output)])
    source, before, after = evaluate.call_args.args
    assert source == Path(inputs[0])
    assert render.call_count == 2 and before != after
    assert [call.kwargs["wav"] for call in render.call_args_list] == [before, after]
    assert not before.parent.exists() and not after.parent.exists()
    assert json.loads(output.read_text()) == evaluate.return_value


def test_refuse_missing_source_and_existing_output(inputs: List[str], tmp_path: Path, evaluate: Mock) -> None:
    output = tmp_path / "result.json"
    output.write_text("keep")
    with pytest.raises(SystemExit, match="2"):
        cli.main([*inputs, "-o", str(output)])
    assert output.read_text() == "keep"
    with pytest.raises(SystemExit, match="2"):
        cli.main(["missing.webm", *inputs[1:]])
    evaluate.assert_not_called()


def test_reject_midi_reference_and_invalid_midi_candidate(inputs: List[str], tmp_path: Path, evaluate: Mock) -> None:
    bad = tmp_path / "broken.midi"
    bad.write_bytes(b"bad file")
    with pytest.raises(SystemExit, match="2"):
        cli.main([str(bad), *inputs[1:]])
    with pytest.raises(SystemExit, match="2"):
        cli.main([*inputs[:2], str(bad)])
    evaluate.assert_not_called()


def test_failure_writes_no_report(
    inputs: List[str], tmp_path: Path, evaluate: Mock, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "result.json"
    evaluate.side_effect = ValueError("Undecodable audio")
    with pytest.raises(SystemExit, match="2"):
        cli.main([*inputs, "-o", str(output)])
    assert "Undecodable audio" in capsys.readouterr().err
    assert not output.exists()
