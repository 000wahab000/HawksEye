import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from plyfile import PlyData, PlyElement

from alley_sim.contracts import load_json
from alley_sim.stage2_scale import backproject_pixel_patch, run_stage2_scale
from alley_sim.stage2_terrain import run_stage2_terrain
from alley_sim.transforms import apply_se3, check_se3_matrix


def _make_synthetic_bundle(
    bundle_dir: Path,
    scale_factor: float = 0.5,
    staircase: bool = False,
    tilt_rad: float = 0.25,
    offset_stage1: tuple[float, float, float] = (1.5, -0.8, 0.7),
) -> tuple[Path, np.ndarray]:
    """
    Build a deterministic synthetic stage_01_bundle representing either a tilted flat
    corridor or a staircase + ceiling, shrunk by `scale_factor` (so true meters_per_unit
    is 1 / scale_factor).
    """
    frames_dir = bundle_dir / "frames"
    depth_dir = bundle_dir / "depth"
    frames_dir.mkdir(parents=True, exist_ok=True)
    depth_dir.mkdir(parents=True, exist_ok=True)

    h, w = 56, 84
    K = np.array([[70.0, 0.0, w / 2.0], [0.0, 70.0, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    # Rotate MuJoCo world by tilt_rad around X before converting back to Stage 1 OpenCV
    c_t, s_t = np.cos(tilt_rad), np.sin(tilt_rad)
    R_tilt = np.array([[1.0, 0.0, 0.0], [0.0, c_t, -s_t], [0.0, s_t, c_t]], dtype=np.float64)
    # OpenCV -> MuJoCo is OPENCV_TO_MUJOCO_R; inverse is transpose
    from alley_sim.transforms import OPENCV_TO_MUJOCO_R

    R_mj_to_cv = OPENCV_TO_MUJOCO_R.T @ R_tilt.T
    T_mj_to_cv = np.eye(4, dtype=np.float64)
    T_mj_to_cv[:3, :3] = R_mj_to_cv
    T_mj_to_cv[:3, 3] = np.array(offset_stage1, dtype=np.float64)

    # Generate ground/stair points + left/right walls + ceiling in true meters
    rng = np.random.default_rng(123)
    xs = np.linspace(0.0, 4.0, 65)
    ys = np.linspace(-0.48, 0.48, 25)
    gx, gy = np.meshgrid(xs, ys)
    gx = gx.ravel()
    gy = gy.ravel()
    if staircase:
        # 6 steps of 0.165 m rise per 0.30 m run, then flat landing
        step_idx = np.minimum((gx / 0.30).astype(int), 6)
        gz = step_idx * 0.165
    else:
        gz = np.zeros_like(gx)
    ground_m = np.column_stack([gx, gy, gz])

    # Left & right walls at y = +-0.50 m
    wx = np.linspace(0.0, 4.0, 45)
    wz = np.linspace(0.0, 2.0, 25)
    wxx, wzz = np.meshgrid(wx, wz)
    wxx = wxx.ravel()
    wzz = wzz.ravel()
    if staircase:
        wzz = wzz + np.minimum((wxx / 0.30).astype(int), 6) * 0.165
    wall_l = np.column_stack([wxx, np.full_like(wxx, 0.50), wzz])
    wall_r = np.column_stack([wxx, np.full_like(wxx, -0.50), wzz])

    # Ceiling above headroom
    cx_grid, cy_grid = np.meshgrid(np.linspace(0.0, 4.0, 20), np.linspace(-0.5, 0.5, 10))
    if staircase:
        cz_grid = np.minimum((cx_grid.ravel() / 0.30).astype(int), 6) * 0.165 + 2.35
    else:
        cz_grid = np.full(cx_grid.size, 2.35, dtype=np.float64)
    ceiling = np.column_stack([cx_grid.ravel(), cy_grid.ravel(), cz_grid])

    pts_m = np.vstack([ground_m, wall_l, wall_r, ceiling])
    pts_stage1 = apply_se3(T_mj_to_cv, pts_m * scale_factor)

    # Camera trajectory along corridor centerline (+X in MuJoCo, looking forward)
    n_frames = 6
    cam_xs = np.linspace(0.2, 3.2, n_frames)
    pose_frames = []
    index_frames = []
    for i, cx_m in enumerate(cam_xs):
        img = np.full((h, w, 3), 130, dtype=np.uint8)
        cv2.imwrite(str(frames_dir / f"frame_{i:04d}.png"), img)
        depth = np.full((h, w), 2.0 * scale_factor, dtype=np.float32)
        # Inject one NaN hole at center to test median patch resilience
        depth[h // 2, w // 2] = np.nan
        np.save(depth_dir / f"depth_{i:04d}.npy", depth)

        z_floor_here = min(int(cx_m / 0.30), 6) * 0.165 if staircase else 0.0
        cam_mj = np.array([cx_m, 0.0, z_floor_here + 1.15], dtype=np.float64) * scale_factor
        # Camera looks along MuJoCo +X -> OpenCV +Z = +X_mj, OpenCV -Y = +Z_mj, OpenCV +X = -Y_mj
        c2w_mj = np.eye(4, dtype=np.float64)
        c2w_mj[:3, 0] = np.array([0.0, -1.0, 0.0])  # OpenCV +X -> MuJoCo -Y
        c2w_mj[:3, 1] = np.array([0.0, 0.0, -1.0])  # OpenCV +Y -> MuJoCo -Z
        c2w_mj[:3, 2] = np.array([1.0, 0.0, 0.0])   # OpenCV +Z -> MuJoCo +X
        c2w_mj[:3, 3] = cam_mj
        c2w_cv = check_se3_matrix(T_mj_to_cv @ c2w_mj)

        pose_frames.append(
            {
                "frame_id": i,
                "image_file": f"frames/frame_{i:04d}.png",
                "depth_file": f"depth/depth_{i:04d}.npy",
                "intrinsics": K.tolist(),
                "c2w": c2w_cv.tolist(),
            }
        )
        index_frames.append({"frame_id": i, "source_frame_idx": i * 5, "timestamp_s": i * 0.2, "blur_score": 80.0})

    (bundle_dir / "poses.json").write_text(
        json.dumps({"frame_convention": "opencv_c2w", "frames": pose_frames}), encoding="utf-8"
    )
    (bundle_dir / "frame_index.json").write_text(json.dumps({"frames": index_frames}), encoding="utf-8")

    verts = np.array(
        [(float(p[0]), float(p[1]), float(p[2]), 120, 120, 120) for p in pts_stage1],
        dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")],
    )
    PlyData([PlyElement.describe(verts, "vertex")], text=False).write(str(bundle_dir / "points.ply"))
    (bundle_dir / "metadata.json").write_text(
        json.dumps({"model_id": "synthetic-da3", "unit": "da3_estimate", "num_frames": n_frames, "height": h, "width": w}),
        encoding="utf-8",
    )
    return bundle_dir, K


def test_backproject_pixel_patch_and_explicit_scale(tmp_path: Path):
    bundle, _ = _make_synthetic_bundle(tmp_path / "bundle", scale_factor=0.5, staircase=False)
    poses = load_json(bundle / "poses.json")["frames"]
    depth = np.load(bundle / poses[0]["depth_file"])
    K = np.asarray(poses[0]["intrinsics"])
    c2w = np.asarray(poses[0]["c2w"])

    # Center pixel has NaN at exact center, 5x5 patch median must recover finite 3D point
    pt_c = backproject_pixel_patch(depth, K, c2w, 42.0, 28.0, patch_radius=2)
    assert np.all(np.isfinite(pt_c))

    # Measure two horizontally separated pixels at same depth -> physical width = dx_world * 2
    cal = run_stage2_scale(
        bundle_dir=bundle,
        out_file=tmp_path / "scale.json",
        length_m=1.0,
        frame_id=0,
        uv1=(24.5, 28.0),
        uv2=(59.5, 28.0),  # delta_u = 35 px, fx=70, depth=1.0 -> raw_len=0.5 -> meters_per_unit=2.0
    )
    assert cal.meters_per_unit == pytest.approx(2.0, rel=1e-2)
    assert cal.coord_frame == "stage1_opencv_uncalibrated"


def test_stage2_scale_auto_prior_and_validation_errors(tmp_path: Path):
    bundle, _ = _make_synthetic_bundle(tmp_path / "stair_bundle", scale_factor=0.5, staircase=True)
    cal = run_stage2_scale(bundle_dir=bundle, out_file=tmp_path / "auto_scale.json")
    assert cal.source.startswith("auto_prior:")
    assert 1.5 <= cal.meters_per_unit <= 2.6
    assert cal.prior_estimates is not None
    assert cal.prior_estimates["is_staircase"] is True

    with pytest.raises(ValueError, match="length-m"):
        run_stage2_scale(bundle_dir=bundle, out_file=tmp_path / "bad.json", length_m=-1.0, p1=(0, 0, 0), p2=(1, 0, 0))

    with pytest.raises(ValueError, match="degenerate"):
        run_stage2_scale(bundle_dir=bundle, out_file=tmp_path / "zero.json", length_m=1.0, p1=(1, 1, 1), p2=(1, 1, 1))


def test_stage2_terrain_flat_tilted_and_staircase_preservation(tmp_path: Path):
    # 1. Tilted flat corridor -> RANSAC floor leveling keeps +Z up and leaves corridor open
    flat_bundle, _ = _make_synthetic_bundle(tmp_path / "flat_bundle", scale_factor=0.5, staircase=False, tilt_rad=0.30)
    flat_scale = tmp_path / "flat_scale.json"
    run_stage2_scale(flat_bundle, flat_scale, length_m=1.0, p1=(0.0, 0.0, 0.0), p2=(0.5, 0.0, 0.0))

    flat_out = tmp_path / "flat_terrain"
    manifest_flat = run_stage2_terrain(flat_bundle, flat_scale, flat_out, grid_res=0.08, smooth_sigma=0.6)
    T_flat = check_se3_matrix(np.asarray(manifest_flat.world_mjcf_T_world_stage1))
    assert np.linalg.det(T_flat[:3, :3]) == pytest.approx(1.0, abs=1e-5)

    h_flat = np.load(flat_out / "hfield.npy")
    assert h_flat.shape == (manifest_flat.nrow, manifest_flat.ncol)
    assert h_flat.dtype == np.float32
    assert np.all(np.isfinite(h_flat)) and h_flat.min() >= 0.0 and h_flat.max() <= 1.0
    assert (flat_out / "diagnostics" / "topdown_cloud.png").is_file()
    assert (flat_out / "diagnostics" / "elevation_heatmap.png").is_file()
    assert (flat_out / "diagnostics" / "wall_fit_overlay.png").is_file()

    # Corridor interior between left and right walls must have clear width >= 0.80 m
    walls_flat = load_json(flat_out / "walls.json")["walls"]
    assert len(walls_flat) >= 2
    assert all(w["corridor_clearance_m"] >= 0.40 for w in walls_flat)

    # 2. Staircase + ceiling -> must NOT flatten stairs or seal with ceiling
    stair_bundle, _ = _make_synthetic_bundle(tmp_path / "stair_bundle", scale_factor=0.5, staircase=True, tilt_rad=0.05)
    stair_scale = tmp_path / "stair_scale.json"
    run_stage2_scale(stair_bundle, stair_scale, length_m=1.0, p1=(0.0, 0.0, 0.0), p2=(0.5, 0.0, 0.0))
    scale_mtime_before = stair_scale.stat().st_mtime_ns

    stair_out = tmp_path / "stair_terrain"
    manifest_stair = run_stage2_terrain(stair_bundle, stair_scale, stair_out, grid_res=0.05, smooth_sigma=0.4)
    # Re-running terrain must never overwrite scale_calibration.json
    assert stair_scale.stat().st_mtime_ns == scale_mtime_before
    # 6 steps * 0.165 m = ~0.99 m climb, ceiling at ~2.35 m must be stripped
    z_span = manifest_stair.hfield_size[2]
    assert 0.65 <= z_span <= 1.35

    leveled = load_json(stair_out / "leveled_poses.json")
    assert leveled["level_info"]["is_staircase"] is True
    assert leveled["level_mode"] == "camera_up_staircase"
