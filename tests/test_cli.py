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


def test_cli_stage2_scale_and_terrain_forward_arguments(monkeypatch, tmp_path: Path, capsys):
    from alley_sim.contracts import ScaleCalibration, TerrainManifest

    scale_calls: dict[str, object] = {}
    terrain_calls: dict[str, object] = {}

    def fake_scale(**kwargs):
        scale_calls.update(kwargs)
        return ScaleCalibration(
            meters_per_unit=2.0,
            coord_frame="stage1_opencv_uncalibrated",
            p1=[0.0, 0.0, 0.0],
            p2=[1.0, 0.0, 0.0],
            known_length_m=2.0,
            source="auto_prior:test",
        )

    def fake_terrain(**kwargs):
        terrain_calls.update(kwargs)
        return TerrainManifest(
            unit="meters",
            meters_per_unit=2.0,
            world_mjcf_T_world_stage1=[[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
            hfield_geom_pos=[0.0, 0.0, 0.0],
            hfield_size=[2.0, 1.0, 0.5, 0.05],
            nrow=40,
            ncol=80,
        )

    monkeypatch.setattr("alley_sim.stage2_scale.run_stage2_scale", fake_scale)
    monkeypatch.setattr("alley_sim.stage2_terrain.run_stage2_terrain", fake_terrain)

    rc_s = main(["stage2-scale", "--bundle-dir", str(tmp_path / "b"), "--out", str(tmp_path / "s.json")])
    assert rc_s == 0
    assert scale_calls["length_m"] is None
    assert "meters_per_unit=2.0000" in capsys.readouterr().out

    rc_t = main([
        "stage2-terrain",
        "--bundle-dir", str(tmp_path / "b"),
        "--scale-file", str(tmp_path / "s.json"),
        "--out-dir", str(tmp_path / "t"),
        "--grid-res", "0.05",
        "--smooth-sigma", "0.6",
    ])
    assert rc_t == 0
    assert terrain_calls["grid_res"] == 0.05
    assert terrain_calls["smooth_sigma"] == 0.6
    assert "Extracted Stage 2 terrain (40x80" in capsys.readouterr().out


def test_cli_stage3_compile_forwards_arguments(monkeypatch, tmp_path: Path, capsys):
    captured: dict[str, object] = {}

    def fake_compile(**kwargs):
        captured.update(kwargs)
        return {
            "robot": "unitree_go1",
            "nrow": 69,
            "ncol": 116,
            "num_walls": 6,
            "stage3_compile_hash": "abcdef1234567890",
        }

    monkeypatch.setattr("alley_sim.stage3_mjcf.run_stage3_compile", fake_compile)
    rc = main([
        "stage3-compile",
        "--terrain-dir", str(tmp_path / "terrain"),
        "--out-dir", str(tmp_path / "mjcf"),
        "--friction", "0.65", "0.02", "0.01",
        "--timestep", "0.002",
    ])
    assert rc == 0
    assert captured["robot"] == "go1"
    assert captured["friction"] == (0.65, 0.02, 0.01)
    assert captured["timestep"] == 0.002
    assert "Compiled Stage 3 unitree_go1 scenes (69x116" in capsys.readouterr().out


def test_cli_view_initializes_keyframe_and_launches(monkeypatch, tmp_path: Path):
    captured: dict[str, object] = {}

    def fake_dual(**kwargs):
        captured.update(kwargs)

    monkeypatch.setattr("alley_sim.viewer.run_dual_viewer", fake_dual)
    rc = main(["view", "--scene", str(tmp_path / "scene.xml"), "--key", "ready"])
    assert rc == 0
    assert captured["start_mode"] == "native"
    assert captured["key"] == "ready"
    assert captured["start_paused"] is True


def test_spectator_camera_math_and_cli_dispatch(monkeypatch, tmp_path: Path):
    import mujoco
    import numpy as np
    from alley_sim.viewer import (
        CameraState,
        apply_mujoco_toggle,
        fly_basis_from_angles,
        native_to_spectator_state,
        spectator_to_native_state,
        step_spectator_camera,
    )

    fwd, right, up = fly_basis_from_angles(0.0, 0.0)
    np.testing.assert_allclose(fwd, [1.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(right, [0.0, -1.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(up, [0.0, 0.0, 1.0], atol=1e-6)

    # Native <-> Spectator handoff preserves the 3D eye position with zero drift
    nat = CameraState(lookat=np.array([2.0, 0.0, 1.0]), azimuth=0.0, elevation=0.0, distance=1.5)
    spec = native_to_spectator_state(nat)
    np.testing.assert_allclose(spec.lookat, [0.55, 0.0, 1.0], atol=1e-6)
    nat2 = spectator_to_native_state(spec, orbit_distance=1.5)
    np.testing.assert_allclose(nat2.lookat, [2.0, 0.0, 1.0], atol=1e-6)
    assert nat2.distance == pytest.approx(1.5)

    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.0, 0.0, 1.0]
    cam.azimuth = 90.0
    cam.elevation = 0.0
    step_spectator_camera(cam, dt=0.5, base_speed_mps=2.0, move_fwd=1.0, move_right=0.0, move_up=0.0, boost=True)
    # 0.5s * 2.0 m/s * 3.0 boost = 3.0 m along +Y (az=90)
    np.testing.assert_allclose(cam.lookat, [0.0, 3.0, 1.0], atol=1e-5)

    m = mujoco.MjModel.from_xml_string("<mujoco><worldbody><geom type='plane' size='1 1 0.1'/></worldbody></mujoco>")
    opt = mujoco.MjvOption()
    scn = mujoco.MjvScene(m, maxgeom=50)
    assert apply_mujoco_toggle(opt, scn, "1") == "Walls:OFF"
    assert apply_mujoco_toggle(opt, scn, "1") == "Walls:ON"
    assert apply_mujoco_toggle(opt, scn, "2") == "Colliders:ON"
    assert apply_mujoco_toggle(opt, scn, "3") == "Path:ON"
    assert apply_mujoco_toggle(opt, scn, "4") == "Contacts:ON"
    assert apply_mujoco_toggle(opt, scn, "5") == "XRay:ON"
    assert apply_mujoco_toggle(opt, scn, "6") == "Joints/COM:ON"
    assert apply_mujoco_toggle(opt, scn, "7") == "Wireframe:ON"

    captured: dict[str, object] = {}

    def fake_dual(**kwargs):
        captured.update(kwargs)

    monkeypatch.setattr("alley_sim.viewer.run_dual_viewer", fake_dual)
    rc = main(["view", "--scene", str(tmp_path / "a.xml"), "--mode", "spectator", "--speed", "4.0", "--live"])
    assert rc == 0
    assert captured["start_mode"] == "spectator"
    assert captured["speed_mps"] == 4.0
    assert captured["start_paused"] is False


def test_cli_stage4_gate_forwards_arguments_and_exit_code(monkeypatch, tmp_path: Path, capsys):
    captured: dict[str, object] = {}

    def fake_gate(**kwargs):
        captured.update(kwargs)
        return {
            "passed": kwargs["controller_mode"] != "zero",
            "dx_m": 1.25,
            "min_base_height_m": 0.29,
            "max_tilt_rad": 0.08,
        }

    monkeypatch.setattr("alley_sim.stage4_flat_gate.run_stage4_flat_gate", fake_gate)
    rc_ok = main([
        "stage4-gate",
        "--mjcf-dir", str(tmp_path / "mjcf"),
        "--out-dir", str(tmp_path / "gate"),
        "--cmd-vx", "0.75",
        "--gain-preset", "env",
    ])
    assert rc_ok == 0
    assert captured["cmd_vx"] == 0.75
    assert captured["gain_preset"] == "env"
    assert "Stage 4 flat gate PASSED" in capsys.readouterr().out

    rc_fail = main([
        "stage4-gate",
        "--mjcf-dir", str(tmp_path / "mjcf"),
        "--out-dir", str(tmp_path / "gate"),
        "--controller-mode", "zero",
    ])
    assert rc_fail == 1
    assert "Stage 4 flat gate FAILED" in capsys.readouterr().out


def test_cli_stage5_and_pass_marks_dispatch(monkeypatch, tmp_path: Path, capsys):
    captured: dict[str, object] = {}

    def fake_s5(**kwargs):
        captured["s5"] = kwargs
        return {
            "passed": True,
            "traversal": {"dist_xy_m": 1.4, "climb_z_m": 0.25, "min_height_above_floor_m": 0.22, "max_tilt_rad": 0.12},
        }

    def fake_freeze(**kwargs):
        captured["freeze"] = kwargs
        return {"thresholds": {"min_dist_xy_m": 1.19}}

    def fake_check(**kwargs):
        captured["check"] = kwargs
        return {"passed": False, "failures": ["dist_xy_m=0.5 < 1.19"]}

    monkeypatch.setattr("alley_sim.stage5_alley_eval.run_stage5_eval", fake_s5)
    monkeypatch.setattr("alley_sim.holdout_metrics.freeze_pass_marks", fake_freeze)
    monkeypatch.setattr("alley_sim.holdout_metrics.check_pass_marks", fake_check)

    assert main(["stage5-eval", "--mjcf-dir", str(tmp_path / "m"), "--out-dir", str(tmp_path / "e")]) == 0
    assert "Stage 5 eval PASSED" in capsys.readouterr().out
    assert main(["freeze-pass-marks", "--baseline-report", str(tmp_path / "b.json"), "--out", str(tmp_path / "p.json")]) == 0
    assert main(["check-pass-marks", "--report", str(tmp_path / "b.json"), "--pass-marks", str(tmp_path / "p.json")]) == 1
    assert "FAILED" in capsys.readouterr().out
