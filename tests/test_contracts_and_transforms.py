import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from plyfile import PlyData, PlyElement

from alley_sim.cli import main  # noqa: F401 - verifies package import stays isolated
from alley_sim.contracts import save_json, validate_stage1_bundle
from alley_sim.transforms import (
    apply_se3,
    check_se3_matrix,
    check_so3_invariant,
    opencv_to_mujoco_matrix,
    w2c_to_c2w,
)


def _write_minimal_stage1_bundle(bundle_dir: Path, depth_shape: tuple[int, int] = (28, 42)) -> None:
    frames_dir = bundle_dir / "frames"
    depth_dir = bundle_dir / "depth"
    frames_dir.mkdir(parents=True, exist_ok=True)
    depth_dir.mkdir(parents=True, exist_ok=True)

    h, w = 28, 42
    dh, dw = depth_shape
    for idx in range(2):
        img = np.full((h, w, 3), 120, dtype=np.uint8)
        cv2.imwrite(str(frames_dir / f"frame_{idx:04d}.png"), img)
        np.save(depth_dir / f"depth_{idx:04d}.npy", np.full((dh, dw), 2.0, dtype=np.float32))

    poses = {
        "frame_convention": "opencv_c2w",
        "frames": [
            {
                "frame_id": idx,
                "image_file": f"frames/frame_{idx:04d}.png",
                "depth_file": f"depth/depth_{idx:04d}.npy",
                "intrinsics": [[40.0, 0.0, w / 2.0], [0.0, 40.0, h / 2.0], [0.0, 0.0, 1.0]],
                "c2w": np.eye(4, dtype=float).tolist(),
            }
            for idx in range(2)
        ],
    }
    (bundle_dir / "poses.json").write_text(json.dumps(poses), encoding="utf-8")

    frame_index = {
        "frames": [
            {"frame_id": 0, "source_frame_idx": 0, "timestamp_s": 0.0, "blur_score": 100.0},
            {"frame_id": 1, "source_frame_idx": 10, "timestamp_s": 0.5, "blur_score": 105.0},
        ]
    }
    (bundle_dir / "frame_index.json").write_text(json.dumps(frame_index), encoding="utf-8")

    verts = np.array([(0.0, 0.0, 2.0, 120, 120, 120)], dtype=[
        ("x", "f4"), ("y", "f4"), ("z", "f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")
    ])
    PlyData([PlyElement.describe(verts, "vertex")], text=False).write(str(bundle_dir / "points.ply"))

    meta = {"model_id": "test-da3", "unit": "da3_estimate", "num_frames": 2, "width": w, "height": h}
    (bundle_dir / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")


def test_opencv_to_mujoco_basis_and_so3():
    T = opencv_to_mujoco_matrix()
    check_se3_matrix(T)

    # OpenCV +Z (forward) -> MuJoCo +X (forward)
    # OpenCV -Y (up)      -> MuJoCo +Z (up)
    # OpenCV +X (right)   -> MuJoCo -Y (right)
    pts = np.array([[0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]])
    out = apply_se3(T, pts)
    np.testing.assert_allclose(out, [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], atol=1e-6)


def test_check_so3_rejects_reflection_and_skew():
    reflected = np.diag([-1.0, 1.0, 1.0])
    with pytest.raises(ValueError, match="det"):
        check_so3_invariant(reflected)

    skewed = np.array([[1.0, 0.2, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    with pytest.raises(ValueError, match="orthogonal"):
        check_so3_invariant(skewed)


def test_w2c_to_c2w_roundtrip():
    theta = 0.35
    R_w2c = np.array([
        [np.cos(theta), 0.0, np.sin(theta)],
        [0.0, 1.0, 0.0],
        [-np.sin(theta), 0.0, np.cos(theta)],
    ])
    t_w2c = np.array([1.2, -0.4, 2.5])
    w2c_3x4 = np.hstack([R_w2c, t_w2c[:, None]])
    c2w = w2c_to_c2w(w2c_3x4)
    check_se3_matrix(c2w)

    w2c_4x4 = np.eye(4)
    w2c_4x4[:3, :4] = w2c_3x4
    np.testing.assert_allclose(w2c_4x4 @ c2w, np.eye(4), atol=1e-6)


def test_validate_stage1_bundle_happy_and_mismatch(tmp_path: Path):
    good = tmp_path / "good_bundle"
    _write_minimal_stage1_bundle(good)
    manifest = validate_stage1_bundle(good)
    assert manifest["unit"] == "da3_estimate"
    assert manifest["num_frames"] == 2

    bad_depth = tmp_path / "bad_depth_bundle"
    _write_minimal_stage1_bundle(bad_depth, depth_shape=(14, 28))
    with pytest.raises(ValueError, match="shape mismatch"):
        validate_stage1_bundle(bad_depth)

    missing_ply = tmp_path / "missing_ply_bundle"
    _write_minimal_stage1_bundle(missing_ply)
    (missing_ply / "points.ply").unlink()
    with pytest.raises(FileNotFoundError, match="points.ply"):
        validate_stage1_bundle(missing_ply)

    traversal = tmp_path / "traversal_bundle"
    _write_minimal_stage1_bundle(traversal)
    poses = json.loads((traversal / "poses.json").read_text(encoding="utf-8"))
    poses["frames"][0]["image_file"] = "../escape.png"
    save_json(traversal / "poses.json", poses)
    with pytest.raises(ValueError, match="Path traversal"):
        validate_stage1_bundle(traversal)

    bad_meta = tmp_path / "bad_meta_bundle"
    _write_minimal_stage1_bundle(bad_meta)
    save_json(bad_meta / "metadata.json", {"model_id": "test", "unit": "da3_estimate", "num_frames": 99, "height": 28, "width": 42})
    with pytest.raises(ValueError, match="metadata.json num_frames"):
        validate_stage1_bundle(bad_meta)

    bad_k = tmp_path / "bad_k_bundle"
    _write_minimal_stage1_bundle(bad_k)
    poses_k = json.loads((bad_k / "poses.json").read_text(encoding="utf-8"))
    poses_k["frames"][0]["intrinsics"] = [[0.0, 0.0, 10.0], [0.0, 0.0, 10.0], [0.0, 0.0, 1.0]]
    save_json(bad_k / "poses.json", poses_k)
    with pytest.raises(ValueError, match="Invalid 3x3 intrinsics"):
        validate_stage1_bundle(bad_k)

    with pytest.raises(ValueError, match="Out of range float values|NaN"):
        save_json(tmp_path / "nan.json", {"x": float("nan")})


def test_se3_and_apply_se3_reject_invalid_inputs():
    bad_row = np.eye(4)
    bad_row[3, 3] = 2.0
    with pytest.raises(ValueError, match="bottom row"):
        check_se3_matrix(bad_row)

    with pytest.raises(ValueError, match="4x4"):
        check_se3_matrix(np.eye(3))

    single = apply_se3(opencv_to_mujoco_matrix(), np.array([0.0, 0.0, 2.0]))
    np.testing.assert_allclose(single, [2.0, 0.0, 0.0], atol=1e-6)

    with pytest.raises(ValueError, match=r"\(N, 3\)"):
        apply_se3(np.eye(4), np.array([[1.0, 2.0]]))


def test_slope_test_isolation():
    assert "slope_test" not in sys.modules
