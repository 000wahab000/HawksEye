"""Stage bundle contracts, JSON helpers, and Stage 1 validation."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, UnidentifiedImageError
from plyfile import PlyData

from alley_sim.transforms import check_se3_matrix

STAGE1_REQUIRED_FILES = (
    "poses.json",
    "frame_index.json",
    "points.ply",
    "metadata.json",
)


@dataclass(frozen=True)
class ScaleCalibration:
    meters_per_unit: float
    coord_frame: str
    p1: list[float]
    p2: list[float]
    known_length_m: float
    source: str
    prior_estimates: dict[str, Any] | None = None


@dataclass(frozen=True)
class TerrainManifest:
    unit: str
    meters_per_unit: float
    world_mjcf_T_world_stage1: list[list[float]]
    hfield_geom_pos: list[float]
    hfield_size: list[float]
    nrow: int
    ncol: int
    axis_convention: str = "row=Y,col=X"


def load_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}, got {type(data).__name__}")
    return data


def save_json(path: Path, data: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = asdict(data) if hasattr(data, "__dataclass_fields__") else data
    path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    return path


def validate_stage1_bundle(bundle_dir: Path | str) -> dict[str, Any]:
    """
    Verify all Stage 1 bundle artifacts exist, share matched (H, W) across RGB,
    depth, and intrinsics, carry valid OpenCV c2w SE(3) poses, and include points.ply.
    """
    root = Path(bundle_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Stage 1 bundle directory not found: {root}")
    resolved_root = root.resolve()

    for fname in STAGE1_REQUIRED_FILES:
        fpath = root / fname
        if not fpath.is_file():
            raise FileNotFoundError(f"Missing required Stage 1 file: {fpath}")

    metadata = load_json(root / "metadata.json")
    poses_data = load_json(root / "poses.json")
    frame_index = load_json(root / "frame_index.json")

    if poses_data.get("frame_convention") != "opencv_c2w":
        raise ValueError(
            f"Expected poses.json frame_convention='opencv_c2w', got {poses_data.get('frame_convention')!r}"
        )

    pose_frames = poses_data.get("frames", [])
    index_frames = frame_index.get("frames", [])
    if not pose_frames:
        raise ValueError("poses.json contains no frames")
    if len(pose_frames) != len(index_frames):
        raise ValueError(
            f"Frame count mismatch: poses.json has {len(pose_frames)}, frame_index.json has {len(index_frames)}"
        )

    expected_hw: tuple[int, int] | None = None
    for entry in pose_frames:
        img_path = (root / entry["image_file"]).resolve()
        depth_path = (root / entry["depth_file"]).resolve()
        if not img_path.is_relative_to(resolved_root) or not depth_path.is_relative_to(resolved_root):
            raise ValueError(f"Path traversal detected in pose entry {entry.get('frame_id')}")
        if not img_path.is_file():
            raise FileNotFoundError(f"Missing frame image: {img_path}")
        if not depth_path.is_file():
            raise FileNotFoundError(f"Missing depth array: {depth_path}")

        try:
            with Image.open(img_path) as im:
                img_hw = (int(im.height), int(im.width))
        except (OSError, UnidentifiedImageError) as exc:
            raise ValueError(f"Unreadable frame image: {img_path}") from exc

        depth = np.load(depth_path, mmap_mode="r")
        try:
            if depth.ndim != 2:
                raise ValueError(f"Depth array must be 2D, got shape {depth.shape} in {depth_path}")
            if not np.issubdtype(depth.dtype, np.number) or not np.any(np.isfinite(depth)):
                raise ValueError(f"Depth array has no finite numeric values in {depth_path}")
            depth_hw = (int(depth.shape[0]), int(depth.shape[1]))
        finally:
            mmap = getattr(depth, "_mmap", None)
            if mmap is not None:
                mmap.close()

        if img_hw != depth_hw:
            raise ValueError(
                f"Frame/depth shape mismatch for {entry['image_file']}: "
                f"frame={img_hw} vs depth={depth_hw}"
            )
        if expected_hw is None:
            expected_hw = img_hw
        elif img_hw != expected_hw:
            raise ValueError(
                f"Inconsistent bundle frame dimensions: expected {expected_hw}, got {img_hw}"
            )

        K = np.asarray(entry["intrinsics"], dtype=np.float64)
        if K.shape != (3, 3) or not np.all(np.isfinite(K)) or K[0, 0] <= 0 or K[1, 1] <= 0 or abs(float(np.linalg.det(K))) <= 1e-8:
            raise ValueError(f"Invalid 3x3 intrinsics in frame {entry.get('frame_id')}")
        check_se3_matrix(np.asarray(entry["c2w"], dtype=np.float64))

    assert expected_hw is not None
    for key, actual in (("num_frames", len(pose_frames)), ("height", expected_hw[0]), ("width", expected_hw[1])):
        if key in metadata and int(metadata[key]) != actual:
            raise ValueError(f"metadata.json {key}={metadata[key]} disagrees with bundle {key}={actual}")

    ply = PlyData.read(str(root / "points.ply"))
    if "vertex" not in ply or len(ply["vertex"].data) == 0:
        raise ValueError("points.ply contains zero vertices")
    vdata = ply["vertex"].data
    for coord in ("x", "y", "z"):
        if not np.all(np.isfinite(vdata[coord])):
            raise ValueError(f"points.ply contains non-finite {coord} coordinates")

    return {
        "unit": metadata.get("unit", "da3_estimate"),
        "model_id": metadata.get("model_id", "unknown"),
        "num_frames": len(pose_frames),
        "height": expected_hw[0],
        "width": expected_hw[1],
        "vertex_count": int(len(vdata)),
    }
