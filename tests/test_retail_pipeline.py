from pathlib import Path
from unittest.mock import patch

import pytest

from retail_v2 import pipeline


def test_dry_run(capsys):
    with patch("retail_v2.pipeline.subprocess.run") as command:
        pipeline.run_pipeline(dry_run=True)

    output = capsys.readouterr().out

    assert "Data ingestion and profiling" in output
    assert "Model explainability and drift monitoring" in output
    assert "No artifacts modified" in output

    command.assert_not_called()


def test_missing_dataset(monkeypatch, tmp_path):
    monkeypatch.setattr(
        pipeline,
        "SOURCE",
        tmp_path / "missing.xlsx",
    )

    with pytest.raises(FileNotFoundError):
        pipeline.run_pipeline()


def test_pipeline_stage_execution(monkeypatch, tmp_path):
    source = tmp_path / "online_retail_II.xlsx"
    source.touch()

    monkeypatch.setattr(pipeline, "SOURCE", source)

    with patch("retail_v2.pipeline.subprocess.run") as command:
        pipeline.run_pipeline()

    assert command.call_count == len(pipeline.STAGES)

    for call, (_, arguments) in zip(
        command.call_args_list,
        pipeline.STAGES,
        strict=True,
    ):
        executed = call.args[0]

        assert executed[1:] == ["-m", *arguments]
        assert call.kwargs["check"] is True

        assert isinstance(
            call.kwargs["cwd"],
            Path,
        )