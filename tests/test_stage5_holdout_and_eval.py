from pathlib import Path

import numpy as np
import pytest

from alley_sim.contracts import save_json
from alley_sim.holdout_metrics import (
    check_pass_marks,
    evaluate_holdouts,
    freeze_pass_marks,
)
from alley_sim.stage3_mjcf import run_stage3_compile
from alley_sim.stage4_flat_gate import run_stage4_flat_gate
from alley_sim.stage5_alley_eval import run_stage5_eval


def _write_tilted_alley_terrain(tdir: Path) -> Path:
    """Create a gentle sloped Stage 2 corridor for Stage 3 -> Stage 4 -> Stage 5 offline integration."""
    tdir.mkdir(parents=True, exist_ok=True)
    nrow, ncol = 24, 60
    # Slight upward ramp along +X (0.0 -> 0.15 m over 4.0 m)
    hfield = np.tile(np.linspace(0.0, 1.0, ncol, dtype=np.float32), (nrow, 1))
    np.save(tdir / "hfield.npy", hfield)

    # Rigid 90 deg rotation around Z (+Y in Stage 1 -> -X, testing SE(3) conversion cleanly)
    T = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
    save_json(
        tdir / "scale_calibration.json",
        {
            "meters_per_unit": 2.0,
            "coord_frame": "stage1_opencv_uncalibrated",
            "p1": [0.0, 0.0, 0.0],
            "p2": [1.0, 0.0, 0.0],
            "known_length_m": 2.0,
            "source": "explicit_endpoints",
        },
    )
    save_json(
        tdir / "terrain_manifest.json",
        {
            "unit": "meters",
            "meters_per_unit": 2.0,
            "world_mjcf_T_world_stage1": T,
            "hfield_geom_pos": [1.5, 0.0, 0.0],
            "hfield_size": [2.0, 1.0, 0.12, 0.05],
            "nrow": nrow,
            "ncol": ncol,
            "axis_convention": "row=Y,col=X",
        },
    )
    save_json(
        tdir / "walls.json",
        {
            "unit": "meters",
            "walls": [
                {"name": "wall_00_left", "pos": [1.5, 0.85, 1.0], "half_size": [2.0, 0.08, 1.0], "quat": [1.0, 0.0, 0.0, 0.0]},
                {"name": "wall_00_right", "pos": [1.5, -0.85, 1.0], "half_size": [2.0, 0.08, 1.0], "quat": [1.0, 0.0, 0.0, 0.0]},
            ],
        },
    )
    c2w0 = np.eye(4)
    c2w0[0, 3] = 0.2
    c2w0[2, 3] = 1.15
    c2w1 = np.eye(4)
    c2w1[0, 3] = 2.5
    c2w1[2, 3] = 1.25
    save_json(
        tdir / "leveled_poses.json",
        {
            "unit": "meters",
            "frames": [
                {"frame_id": 0, "image_file": "frames/frame_0000.png", "c2w_mjcf": c2w0.tolist(), "pose_jump": False},
                {"frame_id": 1, "image_file": "frames/frame_0001.png", "c2w_mjcf": c2w1.tolist(), "pose_jump": False},
            ],
        },
    )
    return tdir


def test_ae1_holdout_disjointness_and_dual_tier_error(tmp_path: Path):
    tdir = _write_tilted_alley_terrain(tmp_path / "terrain")
    import json

    scale_cal = json.loads((tdir / "scale_calibration.json").read_text(encoding="utf-8"))
    manifest = json.loads((tdir / "terrain_manifest.json").read_text(encoding="utf-8"))
    hf = np.load(tdir / "hfield.npy")

    # Reversed order in Stage 2 meter coords matching calibration [0,0,0] <-> [2,0,0] MUST fail AE1
    bad_holdouts = tmp_path / "bad_holdouts.json"
    save_json(
        bad_holdouts,
        {
            "holdouts": [
                {
                    "name": "sneaky_duplicate",
                    "p1": [2.02, 0.0, 0.0],
                    "p2": [0.0, 0.01, 0.0],
                    "coord_frame": "stage2_mujoco_meters",
                    "actual_length_m": 2.0,
                }
            ]
        },
    )
    with pytest.raises(ValueError, match="not disjoint"):
        evaluate_holdouts(bad_holdouts, scale_cal, manifest, hf, eps_m=0.10)

    # Disjoint far-end holdout reports exact Stage 1 raw & Stage 2 hfield terrain errors
    good_holdouts = tmp_path / "good_holdouts.json"
    save_json(
        good_holdouts,
        {
            "holdouts": [
                {
                    "name": "corridor_width_far",
                    "p1": [2.5, -0.7, 0.0],
                    "p2": [2.5, 0.7, 0.0],
                    "coord_frame": "stage2_mujoco_meters",
                    "actual_length_m": 1.35,
                }
            ]
        },
    )
    res = evaluate_holdouts(good_holdouts, scale_cal, manifest, hf, eps_m=0.10)
    assert res["holdout_mode"] == "explicit_holdouts"
    assert res["count"] == 1
    assert res["items"][0]["stage1_raw_length_m"] == pytest.approx(1.4, abs=1e-5)
    assert res["items"][0]["stage2_terrain_length_m"] == pytest.approx(1.4, abs=1e-5)
    assert res["max_stage2_pct_err"] == pytest.approx(100.0 * 0.05 / 1.35, abs=0.05)


def test_ae2_stage4_hash_gate_and_ae4_pass_marks_lock(tmp_path: Path):
    tdir = _write_tilted_alley_terrain(tmp_path / "terrain")
    s3_dir = tmp_path / "stage3"
    s4_dir = tmp_path / "stage4"
    s5_dir = tmp_path / "stage5"

    run_stage3_compile(tdir, s3_dir, robot="go1", verify=True)

    # AE2: Stage 5 blocks before Stage 4 runs
    with pytest.raises(FileNotFoundError, match="Missing Stage 4"):
        run_stage5_eval(s3_dir, s5_dir, terrain_dir=tdir, cmd_vx=0.6, duration_s=1.5)

    # AE2: Failed Stage 4 blocks Stage 5
    run_stage4_flat_gate(s3_dir, s4_dir, controller_mode="zero", cmd_vx=0.6, duration_s=0.8, settle_s=0.1)
    with pytest.raises(ValueError, match="did not pass"):
        run_stage5_eval(s3_dir, s5_dir, flat_gate_report=s4_dir / "flat_gate_report.json", terrain_dir=tdir, cmd_vx=0.6, duration_s=1.5)

    # Valid Stage 4 pass allows Stage 5, while mismatched cmd_vx blocks it
    run_stage4_flat_gate(s3_dir, s4_dir, controller_mode="auto", cmd_vx=0.6, duration_s=2.0, settle_s=0.1)
    with pytest.raises(ValueError, match="cmd_vx"):
        run_stage5_eval(s3_dir, s5_dir, flat_gate_report=s4_dir / "flat_gate_report.json", terrain_dir=tdir, cmd_vx=0.8, duration_s=1.5)

    # End-to-end Stage 5 Go1 traversal + zero-measurement geometric prior crosscheck
    rep = run_stage5_eval(
        s3_dir,
        s5_dir,
        flat_gate_report=s4_dir / "flat_gate_report.json",
        terrain_dir=tdir,
        cmd_vx=0.6,
        duration_s=2.0,
        settle_s=0.1,
    )
    assert rep["passed"] is True
    assert rep["traversal"]["dist_xy_m"] >= 0.35
    assert rep["holdout_metrics"]["holdout_mode"] == "geometric_prior_crosscheck"
    assert sum(rep["traversal"]["foot_contact_counts"].values()) > 0

    # AE4: Freeze pass_marks.json, forbid silent overwrite, check regression detection
    marks_path = s5_dir / "pass_marks.json"
    freeze_pass_marks(s5_dir / "baseline_report.json", marks_path)
    with pytest.raises(FileExistsError, match="rebaseline-confirm"):
        freeze_pass_marks(s5_dir / "baseline_report.json", marks_path, rebaseline_confirm=False)
    freeze_pass_marks(s5_dir / "baseline_report.json", marks_path, rebaseline_confirm=True)

    assert check_pass_marks(s5_dir / "baseline_report.json", marks_path)["passed"] is True

    # Simulate regression (distance dropped below threshold) -> must fail check
    regressed = tmp_path / "regressed.json"
    rep_bad = dict(rep)
    rep_bad["traversal"] = dict(rep["traversal"], dist_xy_m=0.05)
    save_json(regressed, rep_bad)
    chk = check_pass_marks(regressed, marks_path)
    assert chk["passed"] is False
    assert any("dist_xy_m" in msg for msg in chk["failures"])
