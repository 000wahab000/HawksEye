"""Stage 2b: Gravity leveling, ceiling-stripped terrain <hfield>, and boundary wall extraction."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter

from alley_sim.contracts import (
    TerrainManifest,
    load_json,
    save_json,
    validate_stage1_bundle,
)
from alley_sim.stage2_scale import load_ply_points
from alley_sim.transforms import apply_se3, check_se3_matrix, check_so3_invariant


def _yaw_quat_wxyz(yaw_rad: float) -> list[float]:
    """Return MuJoCo [w, x, y, z] quaternion for rotation around +Z."""
    half = 0.5 * float(yaw_rad)
    return [float(np.cos(half)), 0.0, 0.0, float(np.sin(half))]


def _fit_ransac_floor_normal(
    pts: np.ndarray,
    cam_up_ref: np.ndarray,
    inlier_thresh: float = 0.06,
    n_iter: int = 250,
    seed: int = 42,
) -> tuple[np.ndarray, float] | None:
    """
    Fit dominant floor plane normal oriented toward cam_up_ref (+Z) via RANSAC.
    Returns (unit_normal, inlier_ratio) or None if too few points.
    """
    if len(pts) < 30:
        return None
    rng = np.random.default_rng(seed)
    n_pts = len(pts)
    sub = pts[rng.choice(n_pts, size=min(n_pts, 6000), replace=False)]
    n_sub = len(sub)

    best_count = -1
    best_normal: np.ndarray | None = None
    best_d = 0.0

    for _ in range(n_iter):
        idx = rng.choice(n_sub, size=3, replace=False)
        p0, p1, p2 = sub[idx[0]], sub[idx[1]], sub[idx[2]]
        normal = np.cross(p1 - p0, p2 - p0)
        norm = float(np.linalg.norm(normal))
        if norm < 1e-8:
            continue
        normal /= norm
        if float(np.dot(normal, cam_up_ref)) < 0.0:
            normal = -normal
        # Reject steep vertical walls (> 35 deg from camera up)
        if float(np.dot(normal, cam_up_ref)) < 0.82:
            continue
        d = -float(np.dot(normal, p0))
        dist = np.abs(sub @ normal + d)
        count = int(np.sum(dist < inlier_thresh))
        if count > best_count:
            best_count = count
            best_normal = normal
            best_d = d

    if best_normal is None or best_count < 15:
        return None

    inliers = sub[np.abs(sub @ best_normal + best_d) < inlier_thresh]
    if len(inliers) >= 15:
        centered = inliers - inliers.mean(axis=0)
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        refined = vt[-1]
        if float(np.dot(refined, cam_up_ref)) < 0.0:
            refined = -refined
        if float(np.dot(refined, cam_up_ref)) >= 0.82:
            best_normal = refined / float(np.linalg.norm(refined))

    return best_normal, float(best_count) / float(n_sub)


def _compute_level_transform(
    pts_scaled: np.ndarray,
    c2w_list: list[np.ndarray],
    meters_per_unit: float,
    level_mode: str = "auto",
) -> tuple[np.ndarray, str, dict[str, Any]]:
    """
    Compute rigid SE(3) world_mjcf_T_world_stage1 (operating on meter-scaled Stage 1 coords).
    +Z is oriented toward camera -Y (up) and +X along initial horizontal forward motion.
    Origin Z=0 is anchored near the starting floor elevation beneath frame 0.
    """
    cam_pos = np.array([c[:3, 3] for c in c2w_list], dtype=np.float64) * meters_per_unit
    cam_ups = np.array([-c[:3, 1] for c in c2w_list], dtype=np.float64)
    cam_up_mean = cam_ups.mean(axis=0)
    cam_up_mean /= max(float(np.linalg.norm(cam_up_mean)), 1e-8)

    # Initial horizontal forward vector in Stage 1 coords: use meaningful travel displacement
    fwd_raw = c2w_list[0][:3, 2]
    if len(cam_pos) >= 2:
        dists = np.linalg.norm(cam_pos - cam_pos[0], axis=1)
        far_idx = int(np.argmax(dists[: max(2, len(cam_pos) // 2)]))
        if dists[far_idx] > 0.35:
            fwd_raw = cam_pos[far_idx] - cam_pos[0]

    # Detect staircase / multi-level elevation climb along camera trajectory
    z_proj = cam_pos @ cam_up_mean
    xy_disp = float(np.linalg.norm((cam_pos[-1] - cam_pos[0]) - (z_proj[-1] - z_proj[0]) * cam_up_mean))
    z_climb = float(abs(z_proj[-1] - z_proj[0]))
    is_staircase = xy_disp > 1e-4 and (z_climb / xy_disp) > 0.12

    chosen_mode = level_mode
    inlier_ratio = 0.0
    z_axis = cam_up_mean.copy()

    if level_mode == "ransac_floor" or (level_mode == "auto" and not is_staircase):
        # Fit RANSAC floor on lower-half points below cameras
        cand_mask = (pts_scaled @ cam_up_mean) < float(np.median(z_proj))
        fit = _fit_ransac_floor_normal(pts_scaled[cand_mask], cam_up_mean)
        if fit is not None:
            z_axis, inlier_ratio = fit
            chosen_mode = "ransac_floor"
        else:
            chosen_mode = "camera_up"
    elif level_mode == "auto" and is_staircase:
        # Preserve horizontal landings/treads without tilting stairs into a flat plane
        chosen_mode = "camera_up_staircase"
    elif level_mode == "camera_up":
        chosen_mode = "camera_up"
    else:
        raise ValueError(f"Unsupported level_mode: {level_mode!r}")

    # Guarantee +Z agrees with camera -Y up-vector (never upside down)
    if float(np.dot(z_axis, cam_up_mean)) <= 0.0:
        z_axis = -z_axis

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

    pts_rot = pts_scaled @ R.T
    cam_rot = cam_pos @ R.T

    # Anchor XY=(0,0) to frame 0 and Z=0 to starting floor beneath frame 0
    near_start = pts_rot[
        (np.linalg.norm(pts_rot[:, :2] - cam_rot[0, :2], axis=1) < 1.0)
        & (pts_rot[:, 2] < cam_rot[0, 2])
    ]
    if len(near_start) >= 15:
        z0 = float(np.percentile(near_start[:, 2], 10))
    else:
        z0 = float(np.percentile(pts_rot[:, 2], 5))

    t = np.array([-cam_rot[0, 0], -cam_rot[0, 1], -z0], dtype=np.float64)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = t
    check_se3_matrix(T)

    info = {
        "chosen_mode": chosen_mode,
        "is_staircase": bool(is_staircase),
        "z_climb_m": z_climb,
        "xy_span_m": xy_disp,
        "ransac_inlier_ratio": inlier_ratio,
    }
    return T, chosen_mode, info


def _segment_corridor_and_walls(
    pts_mjcf: np.ndarray,
    cam_pos: np.ndarray,
    valid_pose_mask: np.ndarray,
    wall_height_m: float,
    wall_thickness_m: float,
    min_half_width_m: float = 0.42,
    seg_len_m: float = 1.25,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """
    Build piecewise corridor segments along valid camera poses, classify ground vs.
    lateral wall/ceiling points, and fit non-blocking boundary box walls.
    Returns (in_corridor_mask, nearest_cam_z, walls_list).
    """
    valid_cams = cam_pos[valid_pose_mask]
    if len(valid_cams) < 2:
        valid_cams = cam_pos

    # Subsample camera trajectory into segments separated by >= 0.75 m (skip panning jitter)
    waypoints = [valid_cams[0]]
    last_dir: np.ndarray | None = None
    for pt in valid_cams[1:]:
        d_xy = float(np.linalg.norm(pt[:2] - waypoints[-1][:2]))
        if d_xy < 0.65:
            continue
        cur_dir = (pt[:2] - waypoints[-1][:2]) / d_xy
        turn = float(np.arccos(np.clip(np.dot(last_dir, cur_dir), -1.0, 1.0))) if last_dir is not None else 0.0
        if d_xy >= seg_len_m or turn > np.deg2rad(30.0):
            waypoints.append(pt)
            last_dir = cur_dir
    tail_d = float(np.linalg.norm(valid_cams[-1, :2] - waypoints[-1][:2]))
    if tail_d >= 0.50 or len(waypoints) == 1:
        waypoints.append(valid_cams[-1])
    if len(waypoints) == 1:
        waypoints.append(waypoints[0] + np.array([1.0, 0.0, 0.0]))

    wp = np.asarray(waypoints, dtype=np.float64)

    # Nearest camera height & lateral distance to trajectory polyline
    n_pts = len(pts_mjcf)
    min_dist_sq = np.full(n_pts, np.inf, dtype=np.float64)
    nearest_cam_z = np.zeros(n_pts, dtype=np.float64)
    in_walkable = np.zeros(n_pts, dtype=bool)

    seg_records: list[dict[str, Any]] = []
    for k in range(len(wp) - 1):
        a = wp[k]
        b = wp[k + 1]
        ab_xy = b[:2] - a[:2]
        seg_l = float(np.linalg.norm(ab_xy))
        if seg_l < 1e-5:
            continue
        fwd = ab_xy / seg_l
        left = np.array([-fwd[1], fwd[0]], dtype=np.float64)

        rel = pts_mjcf[:, :2] - a[:2]
        proj = rel @ fwd
        lat = rel @ left
        t_clamp = np.clip(proj / seg_l, 0.0, 1.0)
        closest_xy = a[:2] + t_clamp[:, None] * ab_xy[None, :]
        dist_sq = np.sum((pts_mjcf[:, :2] - closest_xy) ** 2, axis=1)

        closer = dist_sq < min_dist_sq
        min_dist_sq[closer] = dist_sq[closer]
        nearest_cam_z[closer] = a[2] + t_clamp[closer] * (b[2] - a[2])

        # Local wall fit for segment k
        z_mid = 0.5 * (a[2] + b[2])
        in_seg = (proj >= -0.15) & (proj <= seg_l + 0.15)
        wall_z_band = (pts_mjcf[:, 2] > z_mid - 1.15) & (pts_mjcf[:, 2] < z_mid + 0.55)
        l_pts = lat[in_seg & wall_z_band & (lat > min_half_width_m * 0.75) & (lat < 3.0)]
        r_pts = lat[in_seg & wall_z_band & (lat < -min_half_width_m * 0.75) & (lat > -3.0)]

        d_left = float(np.percentile(l_pts, 35)) if l_pts.size >= 20 else max(min_half_width_m + 0.15, 0.65)
        d_right = float(np.percentile(-r_pts, 35)) if r_pts.size >= 20 else max(min_half_width_m + 0.15, 0.65)
        d_left = max(d_left, min_half_width_m)
        d_right = max(d_right, min_half_width_m)

        # Mark points strictly inside the walkable corridor (excluding wall planes)
        in_seg_walk = (
            (proj >= -0.35)
            & (proj <= seg_l + 0.35)
            & (lat >= -(d_right - 0.06))
            & (lat <= (d_left - 0.06))
        )
        in_walkable |= in_seg_walk

        seg_records.append(
            {
                "a": a,
                "b": b,
                "fwd": fwd,
                "left": left,
                "seg_l": seg_l,
                "d_left": d_left,
                "d_right": d_right,
                "yaw": float(np.arctan2(fwd[1], fwd[0])),
            }
        )

    # Fallback if trajectory was stationary
    if not seg_records:
        seg_records.append(
            {
                "a": valid_cams[0],
                "b": valid_cams[0] + np.array([1.0, 0.0, 0.0]),
                "fwd": np.array([1.0, 0.0]),
                "left": np.array([0.0, 1.0]),
                "seg_l": 1.0,
                "d_left": 0.75,
                "d_right": 0.75,
                "yaw": 0.0,
            }
        )
        nearest_cam_z[:] = valid_cams[0, 2]
        min_dist_sq[:] = np.sum((pts_mjcf[:, :2] - valid_cams[0, :2]) ** 2, axis=1)
        in_walkable = min_dist_sq <= (0.75 ** 2)

    walls: list[dict[str, Any]] = []
    for idx, seg in enumerate(seg_records):
        a, b = seg["a"], seg["b"]
        mid_xy = 0.5 * (a[:2] + b[:2])
        floor_z = min(float(a[2]), float(b[2])) - 1.15
        wz = floor_z + 0.5 * wall_height_m
        quat = _yaw_quat_wxyz(seg["yaw"])
        half_len = 0.5 * seg["seg_l"] + 0.05

        for side_name, sign, offset in (("left", 1.0, seg["d_left"]), ("right", -1.0, seg["d_right"])):
            center_xy = mid_xy + sign * (offset + 0.5 * wall_thickness_m) * seg["left"]
            # Skip any wall box that encroaches on another valid camera position (e.g. tight 90-deg turn)
            min_cam_dist = float(np.min(np.linalg.norm(valid_cams[:, :2] - center_xy[None, :], axis=1)))
            if min_cam_dist < 0.35:
                continue
            walls.append(
                {
                    "name": f"wall_{idx:02d}_{side_name}",
                    "pos": [float(center_xy[0]), float(center_xy[1]), float(wz)],
                    "half_size": [float(half_len), float(0.5 * wall_thickness_m), float(0.5 * wall_height_m)],
                    "quat": quat,
                    "yaw_rad": float(seg["yaw"]),
                    "corridor_clearance_m": float(offset),
                }
            )

    return in_walkable, nearest_cam_z, walls


def _rasterize_hfield(
    ground_pts: np.ndarray,
    grid_res: float,
    smooth_sigma: float,
    pad_m: float = 0.25,
    cam_pos: np.ndarray | None = None,
) -> tuple[np.ndarray, list[float], list[float], int, int]:
    """
    Rasterize (N, 3) ground points into MuJoCo [0, 1] hfield (nrow=Y, ncol=X).
    Uses low-percentile per-cell aggregation to reject wall-base bleed, fills empty
    cells by nearest neighbor inside the terrain bounds, smooths lightly, and enforces
    z_span >= 1e-3.
    """
    if len(ground_pts) < 10:
        raise ValueError("Too few ground points remaining after filtering to build hfield")

    x_lo, x_hi = np.percentile(ground_pts[:, 0], [0.5, 99.5])
    y_lo, y_hi = np.percentile(ground_pts[:, 1], [0.5, 99.5])
    if cam_pos is not None and len(cam_pos) > 0:
        x_lo = min(float(x_lo), float(np.min(cam_pos[:, 0])))
        x_hi = max(float(x_hi), float(np.max(cam_pos[:, 0])))
        y_lo = min(float(y_lo), float(np.min(cam_pos[:, 1])))
        y_hi = max(float(y_hi), float(np.max(cam_pos[:, 1])))
    x_min = float(x_lo - pad_m)
    x_max = float(x_hi + pad_m)
    y_min = float(y_lo - pad_m)
    y_max = float(y_hi + pad_m)

    rx = max(0.5 * (x_max - x_min), 0.25)
    ry = max(0.5 * (y_max - y_min), 0.25)
    cx = 0.5 * (x_min + x_max)
    cy = 0.5 * (y_min + y_max)

    ncol = max(8, int(np.ceil((2.0 * rx) / grid_res)))
    nrow = max(8, int(np.ceil((2.0 * ry) / grid_res)))

    cols = np.clip(((ground_pts[:, 0] - (cx - rx)) / (2.0 * rx) * (ncol - 1)).astype(int), 0, ncol - 1)
    rows = np.clip(((ground_pts[:, 1] - (cy - ry)) / (2.0 * ry) * (nrow - 1)).astype(int), 0, nrow - 1)

    grid = np.full((nrow, ncol), np.nan, dtype=np.float64)
    flat_idx = rows * ncol + cols
    order = np.argsort(flat_idx)
    sorted_idx = flat_idx[order]
    sorted_z = ground_pts[order, 2]
    unique_cells, starts = np.unique(sorted_idx, return_index=True)
    ends = np.append(starts[1:], len(sorted_idx))

    for cell, s, e in zip(unique_cells, starts, ends):
        r, c = divmod(int(cell), ncol)
        grid[r, c] = float(np.percentile(sorted_z[s:e], 20))

    # Nearest-neighbor fill for missing holes using EDT
    missing = np.isnan(grid)
    if np.all(missing):
        raise ValueError("Rasterized hfield grid has no populated cells")
    if np.any(missing):
        _, nearest_rc = distance_transform_edt(missing, return_indices=True)
        grid[missing] = grid[nearest_rc[0][missing], nearest_rc[1][missing]]

    z_p1, z_p99 = np.percentile(grid, [0.5, 99.5])
    grid = np.clip(grid, z_p1, z_p99)

    if smooth_sigma > 0.0:
        grid = gaussian_filter(grid, sigma=float(smooth_sigma), mode="nearest")

    z_min = float(np.min(grid))
    z_max = float(np.max(grid))
    z_span = max(z_max - z_min, 1e-3)
    z_base = max(0.05, 0.05 * z_span)

    hfield_norm = np.clip((grid - z_min) / z_span, 0.0, 1.0).astype(np.float32)
    geom_pos = [float(cx), float(cy), float(z_min)]
    hfield_size = [float(rx), float(ry), float(z_span), float(z_base)]
    return hfield_norm, geom_pos, hfield_size, nrow, ncol


def _save_diagnostics(
    diag_dir: Path,
    ground_pts: np.ndarray,
    wall_ceiling_pts: np.ndarray,
    cam_pos: np.ndarray,
    valid_pose_mask: np.ndarray,
    hfield_norm: np.ndarray,
    geom_pos: list[float],
    hfield_size: list[float],
    walls: list[dict[str, Any]],
) -> list[str]:
    """Generate topdown_cloud.png, elevation_heatmap.png, and wall_fit_overlay.png."""
    diag_dir.mkdir(parents=True, exist_ok=True)
    cx, cy, z_min = geom_pos
    rx, ry, z_span, _ = hfield_size
    extent = [cx - rx, cx + rx, cy - ry, cy + ry]

    # 1. topdown_cloud.png
    fig, ax = plt.subplots(figsize=(8, 6))
    if len(wall_ceiling_pts) > 0:
        step = max(1, len(wall_ceiling_pts) // 8000)
        ax.scatter(wall_ceiling_pts[::step, 0], wall_ceiling_pts[::step, 1], s=1.5, c="lightcoral", alpha=0.35, label="Walls/Ceiling")
    step_g = max(1, len(ground_pts) // 10000)
    sc = ax.scatter(ground_pts[::step_g, 0], ground_pts[::step_g, 1], s=2.0, c=ground_pts[::step_g, 2], cmap="viridis", alpha=0.7, label="Ground/Steps")
    ax.plot(cam_pos[:, 0], cam_pos[:, 1], "w-", linewidth=1.6, label="Camera path")
    if np.any(~valid_pose_mask):
        ax.scatter(cam_pos[~valid_pose_mask, 0], cam_pos[~valid_pose_mask, 1], c="red", s=28, marker="x", label="Pose jump")
    for w in walls:
        wx, wy, _ = w["pos"]
        hx, hy, _ = w["half_size"]
        yaw = w["yaw_rad"]
        c_y, s_y = np.cos(yaw), np.sin(yaw)
        corners_local = np.array([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy], [-hx, -hy]])
        corners_world = corners_local @ np.array([[c_y, s_y], [-s_y, c_y]]) + np.array([wx, wy])
        ax.plot(corners_world[:, 0], corners_world[:, 1], "r-", linewidth=1.0)
    plt.colorbar(sc, ax=ax, label="Elevation Z (m)")
    ax.set_aspect("equal")
    ax.set_xlabel("X forward (m)")
    ax.set_ylabel("Y left (m)")
    ax.set_title("Stage 2 Top-Down Cloud, Corridor & Wall Boxes")
    ax.legend(loc="upper right", fontsize=8)
    p_top = diag_dir / "topdown_cloud.png"
    fig.savefig(p_top, dpi=140, bbox_inches="tight")
    plt.close(fig)

    # 2. elevation_heatmap.png
    z_meters = z_min + hfield_norm.astype(np.float64) * z_span
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(z_meters, origin="lower", extent=extent, cmap="terrain", aspect="equal")
    ax.plot(cam_pos[:, 0], cam_pos[:, 1], "r.-", markersize=3, linewidth=1.2, label="Leveled camera path")
    plt.colorbar(im, ax=ax, label="Ground Z (m)")
    ax.set_xlabel("X forward (m)")
    ax.set_ylabel("Y left (m)")
    ax.set_title("Stage 2 MuJoCo <hfield> Elevation (row=Y, col=X)")
    ax.legend(loc="upper right", fontsize=8)
    p_heat = diag_dir / "elevation_heatmap.png"
    fig.savefig(p_heat, dpi=140, bbox_inches="tight")
    plt.close(fig)

    # 3. wall_fit_overlay.png (elevation profile along path + corridor cross-section)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].scatter(ground_pts[::step_g, 0], ground_pts[::step_g, 2], s=2, c="seagreen", alpha=0.5, label="Ground/Steps")
    if len(wall_ceiling_pts) > 0:
        step_w = max(1, len(wall_ceiling_pts) // 6000)
        axes[0].scatter(wall_ceiling_pts[::step_w, 0], wall_ceiling_pts[::step_w, 2], s=1, c="gray", alpha=0.25, label="Walls/Ceiling")
    axes[0].plot(cam_pos[:, 0], cam_pos[:, 2], "r-o", markersize=3, linewidth=1.3, label="Camera Z")
    axes[0].set_xlabel("X forward (m)")
    axes[0].set_ylabel("Z up (m)")
    axes[0].set_title("Side Elevation Profile (Ceiling Stripped)")
    axes[0].legend(fontsize=8)

    axes[1].imshow(z_meters, origin="lower", extent=extent, cmap="viridis", aspect="equal", alpha=0.6)
    for w in walls:
        axes[1].plot(w["pos"][0], w["pos"][1], "rs", markersize=4)
    axes[1].plot(cam_pos[:, 0], cam_pos[:, 1], "w.-", linewidth=1.2)
    axes[1].set_xlabel("X (m)")
    axes[1].set_ylabel("Y (m)")
    axes[1].set_title("Corridor Wall Centers on Hfield")
    p_wall = diag_dir / "wall_fit_overlay.png"
    fig.savefig(p_wall, dpi=140, bbox_inches="tight")
    plt.close(fig)

    return [str(p_top), str(p_heat), str(p_wall)]


def run_stage2_terrain(
    bundle_dir: Path | str,
    scale_file: Path | str,
    out_dir: Path | str,
    grid_res: float = 0.04,
    ground_band_m: float = 0.25,
    ceiling_clearance_m: float = 0.35,
    smooth_sigma: float = 0.8,
    wall_height_m: float = 2.0,
    wall_thickness_m: float = 0.15,
    max_pose_jump_mult: float = 3.0,
    level_mode: str = "auto",
) -> TerrainManifest:
    """
    Level Stage 1 geometry into MuJoCo coordinates (+Z up, +X forward), strip ceiling,
    separate ground <hfield> from corridor walls, and persist Stage 2 artifacts.
    """
    if grid_res <= 0 or not np.isfinite(grid_res):
        raise ValueError(f"grid_res must be positive, got {grid_res}")
    if ground_band_m <= 0 or not np.isfinite(ground_band_m):
        raise ValueError(f"ground_band_m must be positive, got {ground_band_m}")

    bdir = Path(bundle_dir)
    validate_stage1_bundle(bdir)

    scale_data = load_json(Path(scale_file))
    meters_per_unit = float(scale_data["meters_per_unit"])
    if meters_per_unit <= 0 or not np.isfinite(meters_per_unit):
        raise ValueError(f"Invalid meters_per_unit in {scale_file}: {meters_per_unit}")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    poses_data = load_json(bdir / "poses.json")
    frame_entries = poses_data["frames"]
    c2w_list = [check_se3_matrix(np.asarray(f["c2w"], dtype=np.float64)) for f in frame_entries]
    pts_stage1, _ = load_ply_points(bdir / "points.ply")

    pts_scaled = pts_stage1 * meters_per_unit
    T_align, chosen_mode, level_info = _compute_level_transform(
        pts_scaled=pts_scaled,
        c2w_list=c2w_list,
        meters_per_unit=meters_per_unit,
        level_mode=level_mode,
    )

    pts_mjcf = apply_se3(T_align, pts_scaled)
    leveled_frames: list[dict[str, Any]] = []
    cam_pos = np.zeros((len(c2w_list), 3), dtype=np.float64)

    for idx, (entry, c2w) in enumerate(zip(frame_entries, c2w_list)):
        c2w_scaled = c2w.copy()
        c2w_scaled[:3, 3] *= meters_per_unit
        c2w_mjcf = check_se3_matrix(T_align @ c2w_scaled)
        cam_pos[idx] = c2w_mjcf[:3, 3]
        leveled_frames.append(
            {
                "frame_id": int(entry["frame_id"]),
                "image_file": entry["image_file"],
                "c2w_mjcf": c2w_mjcf.tolist(),
                "pose_jump": False,
            }
        )

    # Identify pose jumps (> max_pose_jump_mult * median step)
    valid_pose_mask = np.ones(len(cam_pos), dtype=bool)
    if len(cam_pos) >= 3:
        steps = np.linalg.norm(np.diff(cam_pos, axis=0), axis=1)
        med_step = float(np.median(steps))
        if med_step > 1e-6:
            jump_idx = np.where(steps > max_pose_jump_mult * med_step)[0] + 1
            valid_pose_mask[jump_idx] = False
            for j in jump_idx:
                leveled_frames[int(j)]["pose_jump"] = True

    in_corridor, nearest_cam_z, walls = _segment_corridor_and_walls(
        pts_mjcf=pts_mjcf,
        cam_pos=cam_pos,
        valid_pose_mask=valid_pose_mask,
        wall_height_m=wall_height_m,
        wall_thickness_m=wall_thickness_m,
    )

    # Strip ceilings / high walls above camera headroom + margin
    below_ceiling = pts_mjcf[:, 2] <= (nearest_cam_z + ceiling_clearance_m)
    if level_info["is_staircase"]:
        # For staircases, keep walkable treads/landings inside corridor below ceiling
        ground_mask = in_corridor & below_ceiling & (pts_mjcf[:, 2] <= nearest_cam_z - 0.05)
    else:
        # For flat alleys/corridors, isolate floor within ground_band_m of local floor envelope
        local_floor = nearest_cam_z - 1.15
        floor_candidates = pts_mjcf[in_corridor & below_ceiling & (pts_mjcf[:, 2] < nearest_cam_z - 0.15)]
        if len(floor_candidates) >= 30:
            z_floor_med = float(np.percentile(floor_candidates[:, 2], 15))
            local_floor = np.minimum(local_floor, z_floor_med + 0.15)
        ground_mask = (
            in_corridor
            & below_ceiling
            & (pts_mjcf[:, 2] >= local_floor - ground_band_m)
            & (pts_mjcf[:, 2] <= local_floor + ground_band_m)
        )

    if int(np.sum(ground_mask)) < 25:
        # Graceful fallback if trajectory-band mask was too narrow
        ground_mask = below_ceiling & (pts_mjcf[:, 2] <= np.percentile(pts_mjcf[:, 2], 45))

    ground_pts = pts_mjcf[ground_mask]
    wall_ceiling_pts = pts_mjcf[~ground_mask]

    hfield_norm, geom_pos, hfield_size, nrow, ncol = _rasterize_hfield(
        ground_pts=ground_pts,
        grid_res=grid_res,
        smooth_sigma=smooth_sigma,
        cam_pos=cam_pos,
    )

    np.save(out / "hfield.npy", hfield_norm)
    save_json(
        out / "leveled_poses.json",
        {
            "unit": "meters",
            "frame_convention": "mujoco_c2w",
            "level_mode": chosen_mode,
            "level_info": level_info,
            "frames": leveled_frames,
        },
    )
    save_json(
        out / "walls.json",
        {
            "unit": "meters",
            "wall_height_m": float(wall_height_m),
            "wall_thickness_m": float(wall_thickness_m),
            "walls": walls,
        },
    )

    _save_diagnostics(
        diag_dir=out / "diagnostics",
        ground_pts=ground_pts,
        wall_ceiling_pts=wall_ceiling_pts,
        cam_pos=cam_pos,
        valid_pose_mask=valid_pose_mask,
        hfield_norm=hfield_norm,
        geom_pos=geom_pos,
        hfield_size=hfield_size,
        walls=walls,
    )

    manifest = TerrainManifest(
        unit="meters",
        meters_per_unit=meters_per_unit,
        world_mjcf_T_world_stage1=T_align.tolist(),
        hfield_geom_pos=geom_pos,
        hfield_size=hfield_size,
        nrow=nrow,
        ncol=ncol,
        axis_convention="row=Y,col=X",
    )
    save_json(out / "terrain_manifest.json", manifest)
    return manifest
