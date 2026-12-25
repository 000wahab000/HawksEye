"""Stage 2a: Metric scale calibration from architectural/object priors or explicit endpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np
from plyfile import PlyData
from scipy.signal import find_peaks

from alley_sim.contracts import (
    ScaleCalibration,
    load_json,
    save_json,
    validate_stage1_bundle,
)
from alley_sim.transforms import apply_se3, check_se3_matrix, check_so3_invariant

# Architectural & indoor priors (NBC Part 3/4, ARKitScenes/Matterport3D indoor norms)
DEFAULT_STAIR_RISER_M = 0.165
DEFAULT_STAIR_FLIGHT_WIDTH_M = 0.95
DEFAULT_CORRIDOR_WIDTH_M = 1.80
DEFAULT_HANDHELD_CAM_HEIGHT_M = 1.15


def load_ply_points(ply_path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    """Load finite (N, 3) XYZ vertices and optional (N, 3) uint8 RGB colors from points.ply."""
    ply = PlyData.read(str(ply_path))
    v = ply["vertex"].data
    xyz = np.column_stack([v["x"], v["y"], v["z"]]).astype(np.float64)
    mask = np.all(np.isfinite(xyz), axis=1)
    xyz = xyz[mask]
    if len(xyz) == 0:
        raise ValueError(f"No finite vertices in {ply_path}")

    names = set(v.dtype.names or ())
    rgb: np.ndarray | None = None
    if {"red", "green", "blue"}.issubset(names):
        rgb = np.column_stack([v["red"], v["green"], v["blue"]]).astype(np.uint8)[mask]
    return xyz, rgb


def backproject_pixel_patch(
    depth: np.ndarray,
    K: np.ndarray,
    c2w: np.ndarray,
    u: float,
    v: float,
    patch_radius: int = 2,
) -> np.ndarray:
    """
    Back-project pixel (u, v) to 3D world coordinates using the median of finite
    depth values inside a (2*patch_radius + 1)^2 patch.
    """
    if depth.ndim != 2:
        raise ValueError(f"Expected 2D depth array, got shape {depth.shape}")
    h, w = depth.shape
    ui = int(round(u))
    vi = int(round(v))
    if not (0 <= ui < w and 0 <= vi < h):
        raise ValueError(f"Pixel ({u}, {v}) out of bounds for image ({w}x{h})")

    u0 = max(0, ui - patch_radius)
    u1 = min(w, ui + patch_radius + 1)
    v0 = max(0, vi - patch_radius)
    v1 = min(h, vi + patch_radius + 1)
    patch = depth[v0:v1, u0:u1]
    finite = patch[np.isfinite(patch) & (patch > 0.0)]
    if finite.size == 0:
        raise ValueError(f"No finite positive depth values in patch around ({u}, {v})")

    z = float(np.median(finite))
    K_arr = np.asarray(K, dtype=np.float64)
    c2w_arr = check_se3_matrix(np.asarray(c2w, dtype=np.float64))

    x_cam = (float(u) - float(K_arr[0, 2])) / float(K_arr[0, 0]) * z
    y_cam = (float(v) - float(K_arr[1, 2])) / float(K_arr[1, 1]) * z
    p_cam = np.array([x_cam, y_cam, z], dtype=np.float64)
    return apply_se3(c2w_arr, p_cam)


def pick_pixels_interactive(frame_path: Path) -> tuple[tuple[float, float], tuple[float, float]]:
    """Open a matplotlib window for picking two calibration endpoints on a Stage 1 frame."""
    import matplotlib.pyplot as plt
    from PIL import Image

    with Image.open(frame_path) as im:
        img = np.asarray(im.convert("RGB"))

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.imshow(img)
    ax.set_title(f"Click 2 endpoints on {frame_path.name} (close window when done)")
    pts = plt.ginput(2, timeout=0)
    plt.close(fig)
    if len(pts) != 2:
        raise ValueError(f"Expected 2 picked pixels, got {len(pts)}")
    return (float(pts[0][0]), float(pts[0][1])), (float(pts[1][0]), float(pts[1][1]))


def _gravity_align_matrix(c2w_list: list[np.ndarray]) -> np.ndarray:
    """
    Build a right-handed 4x4 rotation aligning mean camera -Y (up) to +Z and
    initial camera +Z (forward) projected onto the horizontal plane to +X.
    """
    ups = np.array([-c[:3, 1] for c in c2w_list], dtype=np.float64)
    z_axis = ups.mean(axis=0)
    z_norm = float(np.linalg.norm(z_axis))
    if z_norm < 1e-8:
        raise ValueError("Degenerate camera up vectors; cannot orient scene")
    z_axis /= z_norm

    # Use net displacement once camera moves significantly, else optical axis of frame 0
    fwd_raw = c2w_list[0][:3, 2]
    if len(c2w_list) >= 2:
        p0 = c2w_list[0][:3, 3]
        dists = np.array([np.linalg.norm(c[:3, 3] - p0) for c in c2w_list], dtype=np.float64)
        far_idx = int(np.argmax(dists[: max(2, len(c2w_list) // 2)]))
        if dists[far_idx] > 0.25:
            fwd_raw = c2w_list[far_idx][:3, 3] - p0

    x_axis = fwd_raw - np.dot(fwd_raw, z_axis) * z_axis
    if float(np.linalg.norm(x_axis)) < 1e-6:
        x_axis = c2w_list[0][:3, 2] - np.dot(c2w_list[0][:3, 2], z_axis) * z_axis
    if float(np.linalg.norm(x_axis)) < 1e-6:
        x_axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        x_axis = x_axis - np.dot(x_axis, z_axis) * z_axis
    x_axis /= float(np.linalg.norm(x_axis))
    y_axis = np.cross(z_axis, x_axis)
    y_axis /= float(np.linalg.norm(y_axis))

    R = np.vstack([x_axis, y_axis, z_axis])
    check_so3_invariant(R)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    return T


def _estimate_stair_riser_units(
    pts_up: np.ndarray,
    cam_pos_up: np.ndarray,
    cam_fwd_xy: np.ndarray,
    width_units: float,
    cam_height_units: float,
) -> float | None:
    """Detect horizontal step tread elevation peaks ahead of the start poses."""
    if len(cam_pos_up) == 0 or width_units <= 1e-6 or cam_height_units <= 1e-6:
        return None

    fwd0 = cam_fwd_xy[0]
    left0 = np.array([-fwd0[1], fwd0[0]], dtype=np.float64)
    rel_xy = pts_up[:, :2] - cam_pos_up[0, :2]
    fwd_proj = rel_xy @ fwd0
    lat_proj = rel_xy @ left0

    mask = (
        (fwd_proj > 0.15 * width_units)
        & (fwd_proj < 2.2 * width_units)
        & (np.abs(lat_proj) < 0.35 * width_units)
        & (pts_up[:, 2] < cam_pos_up[0, 2] + 0.3 * cam_height_units)
    )
    step_z = pts_up[mask, 2]
    if step_z.size < 150:
        return None

    z_lo, z_hi = np.percentile(step_z, [2, 98])
    z_span = float(z_hi - z_lo)
    if z_span < 0.15 * cam_height_units:
        return None

    bin_w = max(cam_height_units * 0.015, z_span / 80.0)
    bins = np.arange(z_lo, z_hi + bin_w, bin_w)
    if bins.size < 8:
        return None
    hist, edges = np.histogram(step_z, bins=bins)
    centers = 0.5 * (edges[:-1] + edges[1:])
    min_dist = max(2, int(round((cam_height_units * 0.07) / bin_w)))
    peaks, _ = find_peaks(hist, distance=min_dist, prominence=max(5.0, float(hist.max()) * 0.12))
    if len(peaks) < 3:
        return None

    diffs = np.diff(centers[peaks])
    plausible = diffs[(diffs > 0.05 * cam_height_units) & (diffs < 0.35 * cam_height_units)]
    if plausible.size == 0:
        return None
    return float(np.median(plausible))


def estimate_auto_prior_scale(
    bundle_dir: Path,
    stair_riser_m: float = DEFAULT_STAIR_RISER_M,
    stair_width_m: float = DEFAULT_STAIR_FLIGHT_WIDTH_M,
    corridor_width_m: float = DEFAULT_CORRIDOR_WIDTH_M,
    cam_height_m: float = DEFAULT_HANDHELD_CAM_HEIGHT_M,
) -> ScaleCalibration:
    """
    Estimate metric scale (meters_per_unit) from architectural & indoor object priors
    (stair risers, stair/corridor wall width, and handheld camera height) with zero
    manual tape measurements.
    """
    poses_data = load_json(bundle_dir / "poses.json")
    c2w_list = [check_se3_matrix(np.asarray(f["c2w"], dtype=np.float64)) for f in poses_data["frames"]]
    pts_stage1, _ = load_ply_points(bundle_dir / "points.ply")

    T_up = _gravity_align_matrix(c2w_list)
    pts_up = apply_se3(T_up, pts_stage1)
    cam_stage1 = np.array([c[:3, 3] for c in c2w_list], dtype=np.float64)
    cam_up = apply_se3(T_up, cam_stage1)

    # Filter extreme pose jumps when computing camera path statistics
    if len(cam_up) >= 3:
        step_norms = np.linalg.norm(np.diff(cam_up, axis=0), axis=1)
        med_step = float(np.median(step_norms))
        keep_pose = np.ones(len(cam_up), dtype=bool)
        if med_step > 1e-6:
            bad_jumps = np.where(step_norms > 3.0 * med_step)[0] + 1
            keep_pose[bad_jumps] = False
        valid_cams = cam_up[keep_pose] if np.sum(keep_pose) >= 2 else cam_up
    else:
        valid_cams = cam_up

    # Estimate local floor height under/ahead of cameras -> handheld height prior
    cam_heights: list[float] = []
    for c_pt in valid_cams:
        dxy = np.linalg.norm(pts_up[:, :2] - c_pt[:2], axis=1)
        under = pts_up[(dxy < max(0.35, float(np.std(pts_up[:, :2])) * 0.6)) & (pts_up[:, 2] < c_pt[2])]
        if under.shape[0] >= 25:
            floor_z = float(np.percentile(under[:, 2], 12))
            dz = float(c_pt[2] - floor_z)
            if dz > 1e-3:
                cam_heights.append(dz)
    if not cam_heights:
        raise ValueError("Unable to estimate ground clearance beneath camera trajectory for auto scaling")
    cam_height_units = float(np.median(cam_heights))

    # Forward headings in XY: prefer optical +Z axis projected onto horizontal plane when stationary
    cam_fwds = []
    for idx, c2w in enumerate(c2w_list):
        opt_fwd = (T_up[:3, :3] @ c2w[:3, 2])[:2]
        if idx + 3 < len(cam_up):
            v = cam_up[idx + 3, :2] - cam_up[idx, :2]
        elif idx + 1 < len(cam_up):
            v = cam_up[idx + 1, :2] - cam_up[idx, :2]
        else:
            v = opt_fwd
        if float(np.linalg.norm(v)) < 0.12 * cam_height_units:
            v = opt_fwd
        n = max(float(np.linalg.norm(v)), 1e-6)
        cam_fwds.append(v / n)
    cam_fwds_arr = np.asarray(cam_fwds, dtype=np.float64)

    # Estimate corridor / flight width from wall offsets left & right of trajectory
    widths: list[float] = []
    sample_step = max(1, len(c2w_list) // 16)
    for idx in range(0, len(c2w_list), sample_step):
        c_pt = cam_up[idx]
        fwd = cam_fwds_arr[idx]
        left = np.array([-fwd[1], fwd[0]], dtype=np.float64)
        rel_xy = pts_up[:, :2] - c_pt[:2]
        fp = rel_xy @ fwd
        lp = rel_xy @ left
        wall_band = (
            (fp > 0.1 * cam_height_units)
            & (fp < 1.8 * cam_height_units)
            & (pts_up[:, 2] > c_pt[2] - 0.85 * cam_height_units)
            & (pts_up[:, 2] < c_pt[2] + 0.4 * cam_height_units)
        )
        left_pts = lp[wall_band & (lp > 0.08 * cam_height_units) & (lp < 3.0 * cam_height_units)]
        right_pts = lp[wall_band & (lp < -0.08 * cam_height_units) & (lp > -3.0 * cam_height_units)]
        if left_pts.size >= 30 and right_pts.size >= 30:
            w_est = float(np.percentile(left_pts, 35) - np.percentile(right_pts, 65))
            if w_est > 0.1 * cam_height_units:
                widths.append(w_est)

    width_units = float(np.median(widths)) if widths else None
    xy_span = float(np.linalg.norm(valid_cams[-1, :2] - valid_cams[0, :2]))
    z_climb = float(abs(valid_cams[-1, 2] - valid_cams[0, 2]))
    is_staircase = (xy_span > 1e-6 and (z_climb / xy_span) > 0.12)

    riser_units = (
        _estimate_stair_riser_units(
            pts_up=pts_up,
            cam_pos_up=cam_up,
            cam_fwd_xy=cam_fwds_arr,
            width_units=width_units or cam_height_units,
            cam_height_units=cam_height_units,
        )
        if is_staircase
        else None
    )

    estimates: dict[str, dict[str, float]] = {}
    weighted_scales: list[tuple[float, float]] = []

    scale_cam = cam_height_m / cam_height_units
    estimates["camera_height"] = {
        "units": cam_height_units,
        "prior_m": cam_height_m,
        "meters_per_unit": scale_cam,
        "weight": 0.25,
    }
    weighted_scales.append((scale_cam, 0.25))

    if width_units is not None:
        prior_w = stair_width_m if is_staircase else corridor_width_m
        scale_w = prior_w / width_units
        w_weight = 0.40 if is_staircase else 0.50
        estimates["corridor_width"] = {
            "units": width_units,
            "prior_m": prior_w,
            "meters_per_unit": scale_w,
            "weight": w_weight,
        }
        weighted_scales.append((scale_w, w_weight))

    if riser_units is not None:
        scale_r = stair_riser_m / riser_units
        estimates["stair_riser"] = {
            "units": riser_units,
            "prior_m": stair_riser_m,
            "meters_per_unit": scale_r,
            "weight": 0.45,
        }
        weighted_scales.append((scale_r, 0.45))

    scales_only = np.array([s for s, _ in weighted_scales], dtype=np.float64)
    med_scale = float(np.median(scales_only))
    inliers = [(s, w) for s, w in weighted_scales if 0.4 * med_scale <= s <= 2.5 * med_scale]
    if not inliers:
        inliers = weighted_scales
    meters_per_unit = float(sum(s * w for s, w in inliers) / sum(w for _, w in inliers))

    # Anchor p1, p2 in stage1_opencv_uncalibrated to the primary reference span
    T_inv = np.linalg.inv(T_up)
    if riser_units is not None:
        ref_units = riser_units
        known_m = ref_units * meters_per_unit
        p1_up = np.array([cam_up[0, 0], cam_up[0, 1], cam_up[0, 2] - cam_height_units], dtype=np.float64)
        p2_up = p1_up + np.array([0.0, 0.0, ref_units], dtype=np.float64)
        source = "auto_prior:nbc_stair_riser_width_consensus"
    elif width_units is not None:
        ref_units = width_units
        known_m = ref_units * meters_per_unit
        fwd0 = cam_fwds_arr[0]
        left0 = np.array([-fwd0[1], fwd0[0], 0.0], dtype=np.float64)
        center_up = cam_up[0] + np.array([fwd0[0], fwd0[1], 0.0]) * (0.5 * width_units)
        p1_up = center_up - 0.5 * width_units * left0
        p2_up = center_up + 0.5 * width_units * left0
        source = "auto_prior:corridor_width_consensus"
    else:
        ref_units = cam_height_units
        known_m = ref_units * meters_per_unit
        p1_up = cam_up[0] - np.array([0.0, 0.0, cam_height_units], dtype=np.float64)
        p2_up = cam_up[0].copy()
        source = "auto_prior:camera_height"

    p1 = apply_se3(T_inv, p1_up).tolist()
    p2 = apply_se3(T_inv, p2_up).tolist()

    return ScaleCalibration(
        meters_per_unit=meters_per_unit,
        coord_frame="stage1_opencv_uncalibrated",
        p1=[float(x) for x in p1],
        p2=[float(x) for x in p2],
        known_length_m=float(known_m),
        source=source,
        prior_estimates={
            "is_staircase": bool(is_staircase),
            "z_climb_units": z_climb,
            "xy_span_units": xy_span,
            "priors": estimates,
        },
    )


def run_stage2_scale(
    bundle_dir: Path | str,
    out_file: Path | str,
    length_m: float | None = None,
    p1: tuple[float, float, float] | None = None,
    p2: tuple[float, float, float] | None = None,
    frame_id: int | None = None,
    uv1: tuple[float, float] | None = None,
    uv2: tuple[float, float] | None = None,
    pick_scale: bool = False,
    patch_radius: int = 2,
    coord_frame: str = "stage1_opencv_uncalibrated",
    picker_fn: Callable[[Path], tuple[tuple[float, float], tuple[float, float]]] | None = None,
) -> ScaleCalibration:
    """
    Calibrate global metric scale for a validated stage_01_bundle.
    Defaults to zero-measurement architectural/object-prior scaling when --length-m is omitted.
    """
    bdir = Path(bundle_dir)
    validate_stage1_bundle(bdir)
    out_path = Path(out_file)

    has_explicit_3d = p1 is not None or p2 is not None
    has_explicit_px = uv1 is not None or uv2 is not None

    if length_m is None and not has_explicit_3d and not has_explicit_px and not pick_scale:
        cal = estimate_auto_prior_scale(bdir)
        save_json(out_path, cal)
        return cal

    if length_m is None or length_m <= 0 or not np.isfinite(length_m):
        raise ValueError(f"--length-m must be a finite positive number when specifying endpoints, got {length_m!r}")

    if has_explicit_3d:
        if p1 is None or p2 is None:
            raise ValueError("Both --p1 and --p2 must be provided together")
        pt1 = np.asarray(p1, dtype=np.float64)
        pt2 = np.asarray(p2, dtype=np.float64)
        source = "explicit_3d"
    else:
        poses_data = load_json(bdir / "poses.json")
        frames_by_id = {int(f["frame_id"]): f for f in poses_data["frames"]}
        fid = 0 if frame_id is None else int(frame_id)
        if fid not in frames_by_id:
            raise ValueError(f"frame_id {fid} not found in poses.json")
        entry = frames_by_id[fid]

        if pick_scale:
            pick = picker_fn or pick_pixels_interactive
            px1, px2 = pick(bdir / entry["image_file"])
        elif uv1 is not None and uv2 is not None:
            px1, px2 = uv1, uv2
        else:
            raise ValueError("Provide --p1/--p2, --frame-id with --uv1/--uv2, or --pick-scale")

        depth = np.load(bdir / entry["depth_file"])
        K = np.asarray(entry["intrinsics"], dtype=np.float64)
        c2w = np.asarray(entry["c2w"], dtype=np.float64)
        pt1 = backproject_pixel_patch(depth, K, c2w, px1[0], px1[1], patch_radius=patch_radius)
        pt2 = backproject_pixel_patch(depth, K, c2w, px2[0], px2[1], patch_radius=patch_radius)
        source = f"pixel_patch:frame_{fid:04d}"

    raw_dist = float(np.linalg.norm(pt2 - pt1))
    if not np.isfinite(raw_dist) or raw_dist <= 1e-6:
        raise ValueError(f"Calibration endpoints are degenerate (distance={raw_dist:.3e})")

    cal = ScaleCalibration(
        meters_per_unit=float(length_m) / raw_dist,
        coord_frame=coord_frame,
        p1=[float(x) for x in pt1.tolist()],
        p2=[float(x) for x in pt2.tolist()],
        known_length_m=float(length_m),
        source=source,
    )
    save_json(out_path, cal)
    return cal
