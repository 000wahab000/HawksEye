"""Stage 1b: Remote-GPU Depth Anything 3 geometry recovery & portable bundle export."""

from __future__ import annotations

import inspect
import shutil
import sys
import zipfile
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import yaml
from plyfile import PlyData, PlyElement

from alley_sim.contracts import load_json, save_json
from alley_sim.transforms import apply_se3, check_se3_matrix, w2c_to_c2w


def patch_t4_bf16_emulation() -> bool:
    """
    Guard against PyTorch >=2.4 Turing (sm_75, e.g. Tesla T4) SDPA OOM:
    DepthAnything3.forward checks torch.cuda.is_bf16_supported() without
    including_emulation=False, triggering an FP32 attention fallback on T4.
    Returns True if a patch was applied.
    """
    import torch

    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability()
    if major >= 8:
        return False

    orig_fn = torch.cuda.is_bf16_supported
    if getattr(orig_fn, "_t4_patched", False):
        return True

    supports_kwarg = "including_emulation" in inspect.signature(orig_fn).parameters

    def _no_emulated_bf16(including_emulation: bool = True) -> bool:
        if supports_kwarg:
            return orig_fn(including_emulation=False)
        return orig_fn()

    _no_emulated_bf16._t4_patched = True  # type: ignore[attr-defined]
    torch.cuda.is_bf16_supported = _no_emulated_bf16  # type: ignore[assignment]
    return True


def _validate_streaming_params(chunk_size: int, overlap: int) -> None:
    if chunk_size < 2:
        raise ValueError(f"chunk_size must be >= 2, got {chunk_size}")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(f"overlap must satisfy 0 <= overlap < chunk_size ({chunk_size}), got {overlap}")


def build_streaming_config(
    weights_dir: Path,
    chunk_size: int = 16,
    overlap: int = 8,
    loop_enable: bool = False,
) -> dict[str, Any]:
    """Build a T4-safe da3_streaming YAML config with depth/intrinsics export enabled."""
    _validate_streaming_params(int(chunk_size), int(overlap))
    return {
        "Weights": {
            "DA3": str(weights_dir / "model.safetensors"),
            "DA3_CONFIG": str(weights_dir / "config.json"),
            "SALAD": str(weights_dir / "dino_salad.ckpt"),
        },
        "Model": {
            "chunk_size": int(chunk_size),
            "overlap": int(overlap),
            "loop_chunk_size": min(10, int(chunk_size)),
            "loop_enable": bool(loop_enable),
            "useDBoW": False,
            "delete_temp_files": True,
            "align_lib": "torch",
            "align_method": "sim3",
            "scale_compute_method": "auto",
            "align_type": "dense",
            "ref_view_strategy": "saddle_balanced",
            "ref_view_strategy_loop": "saddle_balanced",
            "depth_threshold": 25.0,
            "save_depth_conf_result": True,
            "save_debug_info": False,
            "Pointcloud_Save": {
                "sample_ratio": 0.05,
                "conf_threshold_coef": 0.5,
            },
        },
    }


def _unproject_to_ply(
    images_rgb: np.ndarray,
    depths: np.ndarray,
    confs: np.ndarray,
    intrinsics: np.ndarray,
    c2w_poses: np.ndarray,
    out_ply: Path,
    point_stride: int = 4,
    max_depth: float = 40.0,
) -> int:
    """Unproject matched (N, H, W) depth maps + OpenCV c2w poses into a colored PLY."""
    if point_stride < 1:
        raise ValueError(f"point_stride must be >= 1, got {point_stride}")
    n, h, w = depths.shape
    stride = int(point_stride)
    vs = np.arange(0, h, stride)
    us = np.arange(0, w, stride)
    uu, vv = np.meshgrid(us, vs)
    uu_f = uu.reshape(-1).astype(np.float64)
    vv_f = vv.reshape(-1).astype(np.float64)

    finite_confs = confs[np.isfinite(confs)]
    mean_conf = float(np.mean(finite_confs)) if finite_confs.size else 0.0
    conf_thresh = 0.35 * mean_conf

    pts_list: list[np.ndarray] = []
    cols_list: list[np.ndarray] = []
    for i in range(n):
        d_sub = depths[i, ::stride, ::stride].reshape(-1).astype(np.float64)
        c_sub = confs[i, ::stride, ::stride].reshape(-1).astype(np.float64)
        valid = (
            np.isfinite(d_sub)
            & np.isfinite(c_sub)
            & (d_sub > 0.05)
            & (d_sub < max_depth)
            & (c_sub >= conf_thresh)
        )
        if not np.any(valid):
            continue

        try:
            K_inv = np.linalg.inv(intrinsics[i].astype(np.float64))
        except np.linalg.LinAlgError as exc:
            raise ValueError(f"Singular intrinsics matrix at frame {i}") from exc
        pix = np.stack([uu_f[valid], vv_f[valid], np.ones(np.sum(valid), dtype=np.float64)], axis=1)
        cam_pts = (pix @ K_inv.T) * d_sub[valid, None]
        world_pts = apply_se3(c2w_poses[i], cam_pts)

        rgb_sub = images_rgb[i, ::stride, ::stride].reshape(-1, 3)[valid]
        pts_list.append(world_pts.astype(np.float32))
        cols_list.append(rgb_sub.astype(np.uint8))

    if not pts_list:
        raise ValueError("No valid 3D points unprojected from depth maps")

    all_pts = np.concatenate(pts_list, axis=0)
    all_cols = np.concatenate(cols_list, axis=0)
    verts = np.empty(
        len(all_pts),
        dtype=[
            ("x", "f4"),
            ("y", "f4"),
            ("z", "f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
        ],
    )
    verts["x"] = all_pts[:, 0]
    verts["y"] = all_pts[:, 1]
    verts["z"] = all_pts[:, 2]
    verts["red"] = all_cols[:, 0]
    verts["green"] = all_cols[:, 1]
    verts["blue"] = all_cols[:, 2]
    PlyData([PlyElement.describe(verts, "vertex")], text=False).write(str(out_ply))
    return int(len(all_pts))


def _zip_directory(src_dir: Path, zip_path: Path) -> None:
    if zip_path.resolve().is_relative_to(src_dir.resolve()):
        raise ValueError(f"zip_out ({zip_path}) must not be inside bundle directory ({src_dir})")
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fpath in sorted(src_dir.rglob("*")):
            if fpath.is_file():
                zf.write(fpath, arcname=fpath.relative_to(src_dir).as_posix())


def _write_bundle_core(
    images_rgb: np.ndarray,
    depths: np.ndarray,
    confs: np.ndarray,
    intrinsics: np.ndarray,
    c2w_poses: np.ndarray,
    frame_index: dict[str, Any],
    out_dir: Path,
    model_id: str,
    backend_name: str,
    point_stride: int = 4,
    t4_fp16_patched: bool = False,
    zip_out: Path | None = None,
) -> dict[str, Any]:
    out = Path(out_dir)
    if zip_out is not None and Path(zip_out).resolve().is_relative_to(out.resolve()):
        raise ValueError(f"zip_out ({zip_out}) must not be inside bundle directory ({out})")

    n, h, w = depths.shape
    if n == 0:
        raise ValueError("Cannot export empty depth/image sequence")
    if point_stride < 1:
        raise ValueError(f"point_stride must be >= 1, got {point_stride}")
    if images_rgb.ndim != 4 or images_rgb.shape != (n, h, w, 3):
        raise ValueError(f"RGB shape must be ({n}, {h}, {w}, 3), got {images_rgb.shape}")
    if confs.shape != (n, h, w):
        raise ValueError(f"Confidence shape must be ({n}, {h}, {w}), got {confs.shape}")
    index_frames = frame_index.get("frames", [])
    if len(index_frames) != n:
        raise ValueError(
            f"Frame count mismatch: prediction has {n}, frame_index.json has {len(index_frames)}"
        )

    validated_c2w = np.stack([check_se3_matrix(c2w_poses[i]) for i in range(n)], axis=0)
    validated_k: list[np.ndarray] = []
    for i in range(n):
        K_i = np.asarray(intrinsics[i], dtype=np.float64)
        if K_i.shape != (3, 3) or not np.all(np.isfinite(K_i)) or K_i[0, 0] <= 0 or K_i[1, 1] <= 0 or abs(float(np.linalg.det(K_i))) <= 1e-8:
            raise ValueError(f"Invalid 3x3 intrinsics at frame {i}")
        validated_k.append(K_i)

    frames_out = out / "frames"
    depth_out = out / "depth"
    frames_out.mkdir(parents=True, exist_ok=True)
    depth_out.mkdir(parents=True, exist_ok=True)
    for stale in frames_out.glob("frame_*.png"):
        stale.unlink()
    for stale in depth_out.glob("depth_*.npy"):
        stale.unlink()

    pose_entries: list[dict[str, Any]] = []
    for i in range(n):
        img_rel = f"frames/frame_{i:04d}.png"
        dep_rel = f"depth/depth_{i:04d}.npy"
        bgr = cv2.cvtColor(images_rgb[i], cv2.COLOR_RGB2BGR)
        img_dest = out / img_rel
        if not cv2.imwrite(str(img_dest), bgr):
            raise OSError(f"Failed to write bundle image: {img_dest}")
        np.save(out / dep_rel, depths[i].astype(np.float32, copy=False))
        pose_entries.append(
            {
                "frame_id": i,
                "image_file": img_rel,
                "depth_file": dep_rel,
                "intrinsics": validated_k[i].tolist(),
                "c2w": validated_c2w[i].tolist(),
            }
        )

    vertex_count = _unproject_to_ply(
        images_rgb=images_rgb,
        depths=depths,
        confs=confs,
        intrinsics=intrinsics,
        c2w_poses=validated_c2w,
        out_ply=out / "points.ply",
        point_stride=point_stride,
    )
    save_json(out / "poses.json", {"frame_convention": "opencv_c2w", "frames": pose_entries})
    save_json(out / "frame_index.json", frame_index)
    save_json(
        out / "metadata.json",
        {
            "model_id": model_id,
            "backend": backend_name,
            "unit": "da3_estimate",
            "num_frames": n,
            "height": int(h),
            "width": int(w),
            "t4_fp16_patched": bool(t4_fp16_patched),
        },
    )

    if zip_out is not None:
        _zip_directory(out, Path(zip_out))
    return {
        "unit": "da3_estimate",
        "model_id": model_id,
        "num_frames": n,
        "height": int(h),
        "width": int(w),
        "vertex_count": vertex_count,
    }


def export_da3_prediction_to_bundle(
    prediction: Any,
    frame_index: dict[str, Any],
    out_dir: Path | str,
    model_id: str,
    point_stride: int = 4,
    t4_fp16_patched: bool = False,
    zip_out: Path | str | None = None,
) -> dict[str, Any]:
    """Export a DepthAnything3.inference() Prediction (w2c extrinsics) into stage_01_bundle."""
    is_dict = isinstance(prediction, dict)
    fields: dict[str, Any] = {}
    for key in ("processed_images", "depth", "conf", "extrinsics", "intrinsics"):
        val = prediction.get(key) if is_dict else getattr(prediction, key, None)
        if val is None:
            raise ValueError(f"DA3 prediction is missing required field: {key}")
        fields[key] = val

    images_rgb = np.asarray(fields["processed_images"], dtype=np.uint8)
    depths = np.asarray(fields["depth"], dtype=np.float32)
    confs = np.asarray(fields["conf"], dtype=np.float32)
    extrinsics = np.asarray(fields["extrinsics"], dtype=np.float64)
    intrinsics = np.asarray(fields["intrinsics"], dtype=np.float64)

    if extrinsics.ndim != 3 or extrinsics.shape[1:] not in ((3, 4), (4, 4)):
        raise ValueError(f"Expected extrinsics shape (N, 3|4, 4), got {extrinsics.shape}")

    c2w_poses = np.stack([w2c_to_c2w(ext) for ext in extrinsics], axis=0)
    return _write_bundle_core(
        images_rgb=images_rgb,
        depths=depths,
        confs=confs,
        intrinsics=intrinsics,
        c2w_poses=c2w_poses,
        frame_index=frame_index,
        out_dir=Path(out_dir),
        model_id=model_id,
        backend_name="da3",
        point_stride=point_stride,
        t4_fp16_patched=t4_fp16_patched,
        zip_out=Path(zip_out) if zip_out is not None else None,
    )


def _load_npz_frame(npz_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if not npz_path.is_file():
        raise FileNotFoundError(
            f"Missing {npz_path}; ensure save_depth_conf_result=True in da3_streaming config."
        )
    with np.load(npz_path) as arr:
        return arr["image"], arr["depth"], arr["conf"], arr["intrinsics"]


def ingest_da3_streaming_dir(
    stream_out_dir: Path | str,
    frame_index: dict[str, Any],
    out_dir: Path | str,
    model_id: str,
    point_stride: int = 4,
    t4_fp16_patched: bool = False,
    zip_out: Path | str | None = None,
) -> dict[str, Any]:
    """
    Convert da3_streaming outputs (camera_poses.txt in OpenCV c2w + results_output/frame_i.npz)
    into stage_01_bundle without double-inverting c2w.
    """
    sroot = Path(stream_out_dir)
    pose_lines = [
        line.strip()
        for line in (sroot / "camera_poses.txt").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not pose_lines:
        raise ValueError(f"Empty camera_poses.txt in {sroot}")
    c2w_poses = np.stack(
        [np.fromstring(line, sep=" ", dtype=np.float64).reshape(4, 4) for line in pose_lines],
        axis=0,
    )
    n_poses = len(c2w_poses)

    res_dir = sroot / "results_output"
    img0, dep0, conf0, k0 = _load_npz_frame(res_dir / "frame_0.npz")
    images_rgb = np.empty((n_poses, *img0.shape), dtype=img0.dtype)
    depths = np.empty((n_poses, *dep0.shape), dtype=dep0.dtype)
    confs = np.empty((n_poses, *conf0.shape), dtype=conf0.dtype)
    ks = np.empty((n_poses, *k0.shape), dtype=k0.dtype)
    images_rgb[0], depths[0], confs[0], ks[0] = img0, dep0, conf0, k0

    for i in range(1, n_poses):
        images_rgb[i], depths[i], confs[i], ks[i] = _load_npz_frame(res_dir / f"frame_{i}.npz")

    return _write_bundle_core(
        images_rgb=images_rgb,
        depths=depths,
        confs=confs,
        intrinsics=ks,
        c2w_poses=c2w_poses,
        frame_index=frame_index,
        out_dir=Path(out_dir),
        model_id=model_id,
        backend_name="da3-streaming",
        point_stride=point_stride,
        t4_fp16_patched=t4_fp16_patched,
        zip_out=Path(zip_out) if zip_out is not None else None,
    )


def _resolve_da3_stream_dir(da3_repo: Path | str | None) -> Path:
    candidates = (
        [Path(da3_repo)]
        if da3_repo is not None
        else [
            Path.cwd() / "Depth-Anything-3",
            Path.cwd().parent / "Depth-Anything-3",
            Path("/content/Depth-Anything-3"),
            Path("/kaggle/working/Depth-Anything-3"),
        ]
    )
    for base in candidates:
        stream_dir = base.resolve() / "da3_streaming"
        if (stream_dir / "da3_streaming.py").is_file():
            return stream_dir
    searched = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"Expected Depth-Anything-3/da3_streaming/da3_streaming.py (searched: {searched}). "
        "Pass --da3-repo or clone ByteDance-Seed/Depth-Anything-3 --recursive."
    )


def run_stage1_da3(
    frames_dir: Path | str,
    out_dir: Path | str,
    backend: str = "da3",
    model_id: str = "depth-anything/DA3-LARGE-1.1",
    process_res: int = 504,
    chunk_size: int = 16,
    overlap: int = 8,
    point_stride: int = 4,
    zip_out: Path | str | None = None,
    da3_repo: Path | str | None = None,
    backend_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Run Depth Anything 3 over sampled Stage 1 frames and export stage_01_bundle."""
    if process_res < 14:
        raise ValueError(f"process_res must be >= 14, got {process_res}")
    if point_stride < 1:
        raise ValueError(f"point_stride must be >= 1, got {point_stride}")

    fdir = Path(frames_dir).resolve()
    out_resolved = Path(out_dir).resolve()
    zip_resolved = Path(zip_out).resolve() if zip_out is not None else None
    index_path = fdir / "frame_index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"Missing frame_index.json in {fdir}; run stage1-frames first.")

    frame_index = load_json(index_path)
    image_paths = [str((fdir / item["filename"]).resolve()) for item in frame_index.get("frames", [])]
    if len(image_paths) < 2:
        raise ValueError("Need at least 2 sampled frames for multi-view geometry recovery")
    missing_imgs = [p for p in image_paths if not Path(p).is_file()]
    if missing_imgs:
        raise FileNotFoundError(f"Missing sampled frame image: {missing_imgs[0]}")

    if backend_fn is not None:
        pred = backend_fn(image_paths, model_id=model_id, process_res=process_res)
        return export_da3_prediction_to_bundle(
            prediction=pred,
            frame_index=frame_index,
            out_dir=out_resolved,
            model_id=model_id,
            point_stride=point_stride,
            zip_out=zip_resolved,
        )

    import torch

    t4_patched = patch_t4_bf16_emulation()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if backend == "da3":
        from depth_anything_3.api import DepthAnything3

        model = DepthAnything3.from_pretrained(model_id).to(device=device)
        pred = model.inference(
            image=image_paths,
            process_res=int(process_res),
            process_res_method="upper_bound_resize",
            ref_view_strategy="saddle_balanced",
        )
        return export_da3_prediction_to_bundle(
            prediction=pred,
            frame_index=frame_index,
            out_dir=out_resolved,
            model_id=model_id,
            point_stride=point_stride,
            t4_fp16_patched=t4_patched,
            zip_out=zip_resolved,
        )

    if backend == "da3-streaming":
        import subprocess
        import tempfile

        _validate_streaming_params(int(chunk_size), int(overlap))
        stream_dir = _resolve_da3_stream_dir(da3_repo)
        stream_script = stream_dir / "da3_streaming.py"
        weights_dir = stream_dir / "weights"
        for wname in ("model.safetensors", "config.json", "dino_salad.ckpt"):
            if not (weights_dir / wname).is_file():
                raise FileNotFoundError(
                    f"Missing da3_streaming weight file: {weights_dir / wname}"
                )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            staged_imgs = tmp_path / "staged_images"
            staged_imgs.mkdir(parents=True, exist_ok=True)
            for idx, src in enumerate(image_paths):
                shutil.copy2(src, staged_imgs / f"frame_{idx:04d}{Path(src).suffix}")

            cfg_path = tmp_path / "t4_streaming.yaml"
            stream_out = tmp_path / "stream_out"
            cfg = build_streaming_config(
                weights_dir=weights_dir,
                chunk_size=chunk_size,
                overlap=overlap,
                loop_enable=False,
            )
            cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
            bootstrap = (
                "import runpy, sys; "
                "from alley_sim.stage1_remote_da3 import patch_t4_bf16_emulation; "
                "patch_t4_bf16_emulation(); "
                "sys.argv = sys.argv[1:]; "
                "runpy.run_path(sys.argv[0], run_name='__main__')"
            )
            subprocess.run(
                [
                    sys.executable,
                    "-c",
                    bootstrap,
                    str(stream_script),
                    "--image_dir",
                    str(staged_imgs),
                    "--config",
                    str(cfg_path),
                    "--output_dir",
                    str(stream_out),
                ],
                cwd=str(stream_dir),
                check=True,
            )
            return ingest_da3_streaming_dir(
                stream_out_dir=stream_out,
                frame_index=frame_index,
                out_dir=out_resolved,
                model_id=model_id,
                point_stride=point_stride,
                t4_fp16_patched=t4_patched,
                zip_out=zip_resolved,
            )

    raise ValueError(f"Unsupported backend: {backend!r}")
