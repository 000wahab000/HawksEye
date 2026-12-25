from pathlib import Path

import pytest

from alley_sim.cli import build_parser, main


def test_cli_lists_expected_stage_subcommands(capsys):
    parser = build_parser()
    help_text = parser.format_help()
    for cmd in [
        "stage1-frames",
        "stage1-da3",
        "stage2-scale",
        "stage2-terrain",
        "stage3-compile",
        "stage4-gate",
        "stage5-eval",
        "freeze-pass-marks",
        "check-pass-marks",
    ]:
        assert cmd in help_text


def test_cli_help_exits_zero():
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0


@pytest.mark.parametrize(
    "cmd",
    [
        "stage2-scale",
        "stage2-terrain",
        "stage3-compile",
        "stage4-gate",
        "stage5-eval",
        "freeze-pass-marks",
        "check-pass-marks",
    ],
)
def test_unimplemented_stage_commands_exit_two(cmd: str, capsys):
    rc = main([cmd])
    assert rc == 2
    assert "not implemented yet" in capsys.readouterr().out


def test_cli_stage1_da3_forwards_arguments(monkeypatch, tmp_path: Path, capsys):
    captured: dict[str, object] = {}

    def fake_run(**kwargs):
        captured.update(kwargs)
        return {"num_frames": 4, "vertex_count": 120}

    monkeypatch.setattr("alley_sim.stage1_remote_da3.run_stage1_da3", fake_run)
    rc = main(
        [
            "stage1-da3",
            "--frames-dir",
            str(tmp_path / "frames"),
            "--out-dir",
            str(tmp_path / "bundle"),
            "--backend",
            "da3-streaming",
            "--chunk-size",
            "12",
            "--overlap",
            "4",
            "--point-stride",
            "2",
            "--da3-repo",
            str(tmp_path / "Depth-Anything-3"),
        ]
    )
    assert rc == 0
    assert captured["backend"] == "da3-streaming"
    assert captured["chunk_size"] == 12
    assert captured["overlap"] == 4
    assert captured["point_stride"] == 2
    assert captured["da3_repo"] == tmp_path / "Depth-Anything-3"
    assert "Exported stage_01_bundle (4 frames, 120 pts)" in capsys.readouterr().out
