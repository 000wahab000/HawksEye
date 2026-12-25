import sys
import types
import zipfile
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from plyfile import PlyData

from alley_sim.cli import main
from alley_sim.contracts import load_json, save_json, validate_stage1_bundle
from alley_sim.stage1_frames import extract_keyframes
from alley_sim.stage1_remote_da3 import (
    build_streaming_config,
    export_da3_prediction_to_bundle,
    ingest_da3_streaming_dir,
    patch_t4_bf16_emulation,
    run_stage1_da3,
)


def _write_synthetic_video(path: Path, num_frames: int = 30, size: tuple[int, int] = (320, 240)) -> None:
    w, h = size
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 15.0, (w, h))
    for i in range(num_frames):
        img = np.full((h, w, 3), 40, dtype=np.uint8)
        # Draw high-contrast moving checkerboard/stripes so Laplacian variance > 0
        x0 = 20 + i * 4
        cv2.rectangle(img, (x0, 40), (x0 + 80, 180), (220, 180, 90), -1)
        cv2.line(img, (0, h - 20), (w, h - 20), (255, 255, 255), 2)
        if i % 5 == 2:
            # Make every 5th frame intentionally blurry to test blur filter selection
            img = cv2.GaussianBlur(img, (21, 21), 8.0)
        writer.write(img)
    writer.release()


def _write_synthetic_frames_dir(
    frames_dir: Path, n: int, h: int, w: int, value: int = 80
) -> dict[str, object]:
    frames_dir.mkdir(parents=True, exist_ok=True)
    frame_index: dict[str, object] = {"frames": []}
    for i in range(n):
        fname = f"frame_{i:04d}.png"
        cv2.imwrite(str(frames_dir / fname), np.full((h, w, 3), value + i * 10, dtype=np.uint8))
        frame_index["frames"].append(
            {
                "frame_id": i,
                "filename": fname,
                "source_frame_idx": i * 5,
                "timestamp_s": i * 0.2,
                "blur_score": 50.0,
            }
        )
    save_json(frames_dir / "frame_index.json", frame_index)
    return frame_index


def test_extract_keyframes_happy_and_cli(tmp_path: Path):
    video = tmp_path / "alley.mp4"
    _write_synthetic_video(video, num_frames=25, size=(640, 480))

    out_dir = tmp_path / "sampled"
    rc = main(
        [
            "stage1-frames",
            "--video",
            str(video),
            "--out-dir",
            str(out_dir),
            "--target-frames",
            "8",
            "--max-short-edge",
            "280",
        ]
    )
    assert rc == 0
    manifest = load_json(out_dir / "frame_index.json")
    assert len(manifest["frames"]) == 8

    sample_img = cv2.imread(str(out_dir / manifest["frames"][0]["filename"]))
    h, w = sample_img.shape[:2]
    assert min(h, w) <= 280
    assert h % 14 == 0 and w % 14 == 0
    # Verify blur filter skipped the intentionally blurred frames (i % 5 == 2)
    assert all(entry["source_frame_idx"] % 5 != 2 for entry in manifest["frames"])

    # Reusing the same out_dir with fewer frames should remove stale frame_*.png files
    manifest_small = extract_keyframes(video, out_dir, target_frames=5, max_short_edge=280, blur_filter=False)
    assert len(manifest_small["frames"]) == 5
    assert len(list(out_dir.glob("frame_*.png"))) == 5


def test_extract_keyframes_rejects_missing_or_short_video(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        extract_keyframes(tmp_path / "missing.mp4", tmp_path / "out")

    short_vid = tmp_path / "short.mp4"
    _write_synthetic_video(short_vid, num_frames=3)
    with pytest.raises(ValueError, match="at least 5 frames"):
        extract_keyframes(short_vid, tmp_path / "out_short", target_frames=5)
    with pytest.raises(ValueError, match="target_frames"):
        extract_keyframes(short_vid, tmp_path / "out_short", target_frames=4)
    with pytest.raises(ValueError, match="max_short_edge"):
        extract_keyframes(short_vid, tmp_path / "out_short", target_frames=5, max_short_edge=14)


def test_export_da3_prediction_and_zip(tmp_path: Path):
    frames_dir = tmp_path / "frames_in"
    h, w = 56, 84
    frame_index = _write_synthetic_frames_dir(frames_dir, n=4, h=h, w=w)

    # Synthetic DA3 Prediction-like dict: extrinsics are OpenCV w2c (N, 3, 4)
    w2c = np.zeros((4, 3, 4), dtype=np.float32)
    for i in range(4):
        w2c[i, :3, :3] = np.eye(3, dtype=np.float32)
        w2c[i, 2, 3] = -0.5 * i  # camera moving forward (+Z in OpenCV) -> t_w2c_z = -cam_z

    K = np.array([[60.0, 0.0, w / 2.0], [0.0, 60.0, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    pred = {
        "processed_images": np.full((4, h, w, 3), 128, dtype=np.uint8),
        "depth": np.full((4, h, w), 3.0, dtype=np.float32),
        "conf": np.full((4, h, w), 2.0, dtype=np.float32),
        "extrinsics": w2c,
        "intrinsics": np.broadcast_to(K, (4, 3, 3)).copy(),
    }

    bundle_dir = tmp_path / "stage_01_bundle"
    zip_path = tmp_path / "bundle.zip"
    summary = export_da3_prediction_to_bundle(
        prediction=pred,
        frame_index=frame_index,
        out_dir=bundle_dir,
        model_id="depth-anything/DA3-LARGE-1.1",
        point_stride=4,
        zip_out=zip_path,
    )
    assert summary["num_frames"] == 4
    validated = validate_stage1_bundle(bundle_dir)
    assert validated["height"] == h and validated["width"] == w

    poses = load_json(bundle_dir / "poses.json")
    # Verify w2c was inverted to c2w: cam 3 sits at z = +1.5
    np.testing.assert_allclose(poses["frames"][3]["c2w"][2][3], 1.5, atol=1e-5)

    ply = PlyData.read(str(bundle_dir / "points.ply"))
    assert len(ply["vertex"].data) > 0
    assert zip_path.is_file()
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
        assert {"poses.json", "points.ply", "metadata.json", "frame_index.json"} <= names


def test_ingest_da3_streaming_preserves_c2w(tmp_path: Path):
    stream_dir = tmp_path / "da3_stream_out"
    res_dir = stream_dir / "results_output"
    res_dir.mkdir(parents=True)

    h, w = 28, 42
    K = np.array([[40.0, 0.0, w / 2.0], [0.0, 40.0, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    c2w_lines = []
    frame_index = {"frames": []}
    for i in range(3):
        c2w = np.eye(4, dtype=np.float64)
        c2w[2, 3] = 0.8 * i
        c2w_lines.append(" ".join(f"{v:.6f}" for v in c2w.reshape(-1)))
        np.savez_compressed(
            res_dir / f"frame_{i}.npz",
            image=np.full((h, w, 3), 100, dtype=np.uint8),
            depth=np.full((h, w), 2.5, dtype=np.float32),
            conf=np.full((h, w), 1.5, dtype=np.float32),
            intrinsics=K,
        )
        frame_index["frames"].append(
            {"frame_id": i, "filename": f"frame_{i:04d}.png", "source_frame_idx": i * 4, "timestamp_s": i * 0.2, "blur_score": 40.0}
        )
    (stream_dir / "camera_poses.txt").write_text("\n".join(c2w_lines) + "\n", encoding="utf-8")

    bundle_dir = tmp_path / "bundle_from_stream"
    ingest_da3_streaming_dir(
        stream_out_dir=stream_dir,
        frame_index=frame_index,
        out_dir=bundle_dir,
        model_id="depth-anything/DA3NESTED-GIANT-LARGE-1.1",
        point_stride=4,
    )
    validate_stage1_bundle(bundle_dir)
    poses = load_json(bundle_dir / "poses.json")
    np.testing.assert_allclose(poses["frames"][2]["c2w"][2][3], 1.6, atol=1e-5)


def test_run_stage1_da3_accepts_custom_backend_fn(tmp_path: Path):
    frames_dir = tmp_path / "frames_in"
    h, w = 28, 42
    _write_synthetic_frames_dir(frames_dir, n=2, h=h, w=w, value=90)

    def fake_backend(image_paths, **_kwargs):
        n = len(image_paths)
        return {
            "processed_images": np.full((n, h, w, 3), 90, dtype=np.uint8),
            "depth": np.full((n, h, w), 2.0, dtype=np.float32),
            "conf": np.ones((n, h, w), dtype=np.float32),
            "extrinsics": np.broadcast_to(np.eye(3, 4, dtype=np.float32), (n, 3, 4)).copy(),
            "intrinsics": np.broadcast_to(np.eye(3, dtype=np.float32) * 40.0, (n, 3, 3)).copy(),
        }

    out_dir = tmp_path / "out_bundle"
    summary = run_stage1_da3(frames_dir=frames_dir, out_dir=out_dir, backend_fn=fake_backend)
    assert summary["num_frames"] == 2
    validate_stage1_bundle(out_dir)


def test_export_object_prediction_rotation_color_and_filters(tmp_path: Path):
    h, w = 28, 42
    frame_index = _write_synthetic_frames_dir(tmp_path / "frames_rot", n=2, h=h, w=w)

    # Attribute-style Prediction with distinct RGB color, rotated camera, and NaN conf handling
    rgb = np.zeros((2, h, w, 3), dtype=np.uint8)
    rgb[..., 0] = 200  # R
    rgb[..., 1] = 50   # G
    rgb[..., 2] = 10   # B
    conf = np.full((2, h, w), 2.0, dtype=np.float32)
    conf[0, 0, 0] = np.nan

    # Rotate camera +90 deg w2c around Y => c2w maps optical axis +Z to world -X
    theta = np.pi / 2.0
    R_w2c = np.array([[np.cos(theta), 0.0, np.sin(theta)], [0.0, 1.0, 0.0], [-np.sin(theta), 0.0, np.cos(theta)]], dtype=np.float32)
    w2c_rot = np.zeros((2, 3, 4), dtype=np.float32)
    w2c_rot[:, :3, :3] = R_w2c
    w2c_rot[:, :, 3] = np.array([0.0, 0.0, 0.0], dtype=np.float32)

    K = np.array([[60.0, 0.0, w / 2.0], [0.0, 60.0, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    pred_obj = SimpleNamespace(
        processed_images=rgb,
        depth=np.full((2, h, w), 4.0, dtype=np.float32),
        conf=conf,
        extrinsics=w2c_rot,
        intrinsics=np.broadcast_to(K, (2, 3, 3)).copy(),
    )
    rot_bundle = tmp_path / "rot_bundle"
    export_da3_prediction_to_bundle(
        prediction=pred_obj,
        frame_index=frame_index,
        out_dir=rot_bundle,
        model_id="depth-anything/DA3-LARGE-1.1",
        point_stride=7,
    )
    exported_bgr = cv2.imread(str(rot_bundle / "frames" / "frame_0000.png"))
    # OpenCV reads BGR: [B=10, G=50, R=200]
    assert tuple(int(v) for v in exported_bgr[0, 0]) == (10, 50, 200)
    rot_ply = PlyData.read(str(rot_bundle / "points.ply"))["vertex"].data
    assert len(rot_ply) > 0
    assert int(rot_ply["red"][0]) == 200 and int(rot_ply["blue"][0]) == 10
    # Center pixel (u=21, v=14) at depth=4.0 unprojects to world (-4.0, 0.0, 0.0)
    center_matches = np.isclose(rot_ply["x"], -4.0, atol=1e-4) & np.isclose(rot_ply["y"], 0.0, atol=1e-4) & np.isclose(rot_ply["z"], 0.0, atol=1e-4)
    assert np.any(center_matches)

    with pytest.raises(ValueError, match="must not be inside bundle directory"):
        export_da3_prediction_to_bundle(
            prediction=pred_obj,
            frame_index=frame_index,
            out_dir=rot_bundle,
            model_id="test",
            zip_out=rot_bundle / "self.zip",
        )


def test_patch_t4_bf16_emulation_handles_sm75_old_torch_and_ampere(monkeypatch):
    # Fake torch module with Turing sm_75 and PyTorch >= 2.4 signature
    calls: list[object] = []

    def new_is_bf16(including_emulation: bool = True) -> bool:
        calls.append(including_emulation)
        return including_emulation

    fake_cuda = SimpleNamespace(
        is_available=lambda: True,
        get_device_capability=lambda: (7, 5),
        is_bf16_supported=new_is_bf16,
    )
    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = fake_cuda  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    assert patch_t4_bf16_emulation() is True
    assert fake_cuda.is_bf16_supported() is False
    assert calls == [False]
    # Idempotent second call must not wrap again
    fn_after_first = fake_cuda.is_bf16_supported
    assert patch_t4_bf16_emulation() is True
    assert fake_cuda.is_bf16_supported is fn_after_first

    # PyTorch < 2.4 zero-arg signature on T4
    fake_cuda.is_bf16_supported = lambda: False
    assert patch_t4_bf16_emulation() is True
    assert fake_cuda.is_bf16_supported() is False

    # Ampere sm_80 returns False (no patch needed)
    fake_cuda.get_device_capability = lambda: (8, 0)
    assert patch_t4_bf16_emulation() is False


def test_da3_streaming_dispatch_and_validation(monkeypatch, tmp_path: Path):
    with pytest.raises(ValueError, match="overlap"):
        build_streaming_config(tmp_path, chunk_size=8, overlap=8)

    frames_dir = tmp_path / "frames_in"
    h, w = 28, 42
    _write_synthetic_frames_dir(frames_dir, n=2, h=h, w=w)
    # Place an extra orphan PNG that must NOT be staged into da3_streaming --image_dir
    cv2.imwrite(str(frames_dir / "orphan_extra.png"), np.zeros((h, w, 3), dtype=np.uint8))

    da3_repo = tmp_path / "Depth-Anything-3"
    stream_dir = da3_repo / "da3_streaming"
    weights_dir = stream_dir / "weights"
    weights_dir.mkdir(parents=True)
    (stream_dir / "da3_streaming.py").write_text("# stub\n", encoding="utf-8")

    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = SimpleNamespace(is_available=lambda: False)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    # Missing weights fail before launching subprocess
    with pytest.raises(FileNotFoundError, match="weight file"):
        run_stage1_da3(
            frames_dir=frames_dir,
            out_dir=tmp_path / "out_fail",
            backend="da3-streaming",
            da3_repo=da3_repo,
        )

    for wname in ("model.safetensors", "config.json", "dino_salad.ckpt"):
        (weights_dir / wname).write_bytes(b"ok")

    seen_cmd: list[str] = []
    seen_staged_count: list[int] = []

    def fake_subprocess_run(cmd, cwd=None, check=False):
        seen_cmd.extend(cmd)
        assert Path(cwd) == stream_dir
        assert check is True
        img_dir = Path(cmd[cmd.index("--image_dir") + 1])
        out_dir = Path(cmd[cmd.index("--output_dir") + 1])
        seen_staged_count.append(len(list(img_dir.glob("*.png"))))
        res_dir = out_dir / "results_output"
        res_dir.mkdir(parents=True, exist_ok=True)
        K = np.array([[40.0, 0.0, w / 2.0], [0.0, 40.0, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        lines = []
        for i in range(2):
            pose = np.eye(4, dtype=np.float64)
            pose[2, 3] = float(i)
            lines.append(" ".join(f"{v:.6f}" for v in pose.reshape(-1)))
            np.savez_compressed(
                res_dir / f"frame_{i}.npz",
                image=np.full((h, w, 3), 100, dtype=np.uint8),
                depth=np.full((h, w), 2.0, dtype=np.float32),
                conf=np.ones((h, w), dtype=np.float32),
                intrinsics=K,
            )
        (out_dir / "camera_poses.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    monkeypatch.setattr("subprocess.run", fake_subprocess_run)
    summary = run_stage1_da3(
        frames_dir=frames_dir,
        out_dir=tmp_path / "out_stream",
        backend="da3-streaming",
        chunk_size=12,
        overlap=4,
        da3_repo=da3_repo,
    )
    assert summary["num_frames"] == 2
    assert seen_cmd[0] == sys.executable
    assert "patch_t4_bf16_emulation" in seen_cmd[2]
    assert seen_staged_count == [2]  # orphan_extra.png was excluded
