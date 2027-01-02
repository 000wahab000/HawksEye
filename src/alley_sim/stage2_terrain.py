"""Stage 2b: Gravity leveling, ceiling-stripped terrain <hfield>, and boundary wall extraction."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, median_filter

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


def _build_corridor_waypoints(valid_cams: np.ndarray, seg_len_m: float) -> np.ndarray:
    """
    Extract progressive, jitter-free centerline waypoints from leveled camera positions
    so panning clusters at landings do not twist wall boxes.
    """
    if len(valid_cams) < 2:
        return np.vstack([valid_cams[0], valid_cams[0] + np.array([1.0, 0.0, 0.0])])

    waypoints = [valid_cams[0]]
    last_dir: np.ndarray | None = None
    for pt in valid_cams[1:]:
        delta = pt[:2] - waypoints[-1][:2]
        d_xy = float(np.linalg.norm(delta))
        if d_xy < 0.75:
            continue
        cur_dir = delta / d_xy
        # Skip brief backtrack reversals unless camera made real forward/turn displacement
        if last_dir is not None and float(np.dot(last_dir, cur_dir)) < -0.35 and d_xy < 1.3 * seg_len_m:
            continue
        # Also skip if pt loops right back near an earlier non-adjacent waypoint
        if len(waypoints) >= 2:
            prev_dists = [float(np.linalg.norm(pt[:2] - w[:2])) for w in waypoints[:-1]]
            if min(prev_dists) < 0.45:
                continue
        turn = float(np.arccos(np.clip(np.dot(last_dir, cur_dir), -1.0, 1.0))) if last_dir is not None else 0.0
        if d_xy >= seg_len_m or turn > np.deg2rad(30.0):
            waypoints.append(pt)
            last_dir = cur_dir

    tail_delta = valid_cams[-1, :2] - waypoints[-1][:2]
    tail_d = float(np.linalg.norm(tail_delta))
    if tail_d >= 0.50:
        if last_dir is None or float(np.dot(last_dir, tail_delta / tail_d)) > -0.2:
            waypoints.append(valid_cams[-1])
    if len(waypoints) == 1:
        waypoints.append(waypoints[0] + np.array([1.0, 0.0, 0.0]))
    return np.asarray(waypoints, dtype=np.float64)


def _estimate_segment_floor(
    proj: np.ndarray,
    lat: np.ndarray,
    z: np.ndarray,
    cam_z_along_seg: np.ndarray,
    seg_l: float,
) -> tuple[np.ndarray, float, float]:
    """
    Estimate local floor height floor_at_proj for every point in segment k using low
    quantiles inside the central travel ribbon (|lat| <= 0.35m, strictly below camera eye).
    Returns (floor_per_point, seg_floor_min, seg_floor_max).
    """
    n_bins = max(2, min(12, int(np.ceil(seg_l / 0.28))))
    edges = np.linspace(0.0, seg_l, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    center_mask = (np.abs(lat) <= 0.35) & (z < cam_z_along_seg - 0.32) & (z > cam_z_along_seg - 1.90)

    vals: list[float] = []
    valid_c: list[float] = []
    for i in range(n_bins):
        in_bin = center_mask & (proj >= edges[i] - 0.08) & (proj <= edges[i + 1] + 0.08)
        if int(np.sum(in_bin)) >= 8:
            vals.append(float(np.percentile(z[in_bin], 22)))
            valid_c.append(float(centers[i]))

    if not vals:
        fallback = cam_z_along_seg - 1.15
        return fallback, float(np.min(fallback)), float(np.max(fallback))

    if len(vals) == 1:
        floor_pts = np.full(len(proj), vals[0], dtype=np.float64)
        return floor_pts, vals[0], vals[0]

    floor_pts = np.interp(np.clip(proj, valid_c[0], valid_c[-1]), valid_c, vals)
    return floor_pts, float(min(vals)), float(max(vals))


def _detect_vertical_wall_offset(
    lat_side: np.ndarray,
    z_above_floor: np.ndarray,
    min_half_width_m: float,
    max_half_width_m: float = 2.4,
    bin_w: float = 0.07,
) -> float | None:
    """
    Locate the true vertical wall surface distance |lat| on one side of a corridor segment
    by binning points strictly above floor height (z_above_floor >= 0.32m) and picking
    the first dense vertical column with z_span >= 0.35m.
    """
    if lat_side.size < 25:
        return None
    bins = np.arange(min_half_width_m, max_half_width_m + bin_w, bin_w)
    if len(bins) < 3:
        return None

    counts = np.zeros(len(bins) - 1, dtype=int)
    z_spans = np.zeros(len(bins) - 1, dtype=np.float64)
    medians = np.zeros(len(bins) - 1, dtype=np.float64)
    for idx in range(len(bins) - 1):
        m = (lat_side >= bins[idx]) & (lat_side < bins[idx + 1])
        cnt = int(np.sum(m))
        counts[idx] = cnt
        if cnt >= 12:
            zb = z_above_floor[m]
            z_spans[idx] = float(np.percentile(zb, 90) - np.percentile(zb, 10))
            medians[idx] = float(np.median(lat_side[m]))

    peak = int(np.max(counts)) if counts.size else 0
    if peak < 15:
        return None

    # Require genuine vertical extent (>= 0.35m) and significant wall point density
    min_cnt = max(15, int(0.18 * peak))
    for idx in range(len(counts)):
        if counts[idx] >= min_cnt and z_spans[idx] >= 0.35:
            return float(max(min_half_width_m, medians[idx]))
    return None


def _segment_corridor_and_walls(
    pts_mjcf: np.ndarray,
    cam_pos: np.ndarray,
    valid_pose_mask: np.ndarray,
    wall_height_m: float,
    wall_thickness_m: float,
    min_half_width_m: float = 0.42,
    seg_len_m: float = 1.25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """
    Build progressive corridor segments along valid camera poses, estimate per-segment
    local walkable floor height, detect true vertical wall surfaces strictly above
    floor height, and place non-blocking wall boxes.
    Returns (in_corridor_mask, nearest_cam_z, nearest_floor_z, walls_list).
    """
    valid_cams = cam_pos[valid_pose_mask]
    if len(valid_cams) < 2:
        valid_cams = cam_pos

    wp = _build_corridor_waypoints(valid_cams, seg_len_m=seg_len_m)

    n_pts = len(pts_mjcf)
    min_dist_sq = np.full(n_pts, np.inf, dtype=np.float64)
    nearest_cam_z = np.zeros(n_pts, dtype=np.float64)
    nearest_floor_z = np.zeros(n_pts, dtype=np.float64)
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
        cam_z_seg = a[2] + t_clamp * (b[2] - a[2])

        in_seg = (proj >= -0.20) & (proj <= seg_l + 0.20)
        floor_seg, floor_min, floor_max = _estimate_segment_floor(
            proj=proj,
            lat=lat,
            z=pts_mjcf[:, 2],
            cam_z_along_seg=cam_z_seg,
            seg_l=seg_l,
        )

        closer = dist_sq < min_dist_sq
        min_dist_sq[closer] = dist_sq[closer]
        nearest_cam_z[closer] = cam_z_seg[closer]
        nearest_floor_z[closer] = floor_seg[closer]

        # Strict vertical-wall candidates above local floor (never grab stair treads or floor)
        z_above = pts_mjcf[:, 2] - floor_seg
        vert_mask = in_seg & (z_above >= 0.32) & (pts_mjcf[:, 2] <= cam_z_seg + 0.45)

        d_left = _detect_vertical_wall_offset(
            lat[vert_mask & (lat > 0.0)],
            z_above[vert_mask & (lat > 0.0)],
            min_half_width_m=min_half_width_m,
        )
        d_right = _detect_vertical_wall_offset(
            -lat[vert_mask & (lat < 0.0)],
            z_above[vert_mask & (lat < 0.0)],
            min_half_width_m=min_half_width_m,
        )
        if d_left is None:
            d_left = max(min_half_width_m + 0.15, 0.65)
        if d_right is None:
            d_right = max(min_half_width_m + 0.15, 0.65)

        # Keep ground footprint inside the inner corridor between walls
        in_seg_walk = (
            (proj >= -0.25)
            & (proj <= seg_l + 0.25)
            & (lat >= -(d_right - 0.03))
            & (lat <= (d_left - 0.03))
        )
        in_walkable |= in_seg_walk

        seg_records.append(
            {
                "a": a,
                "b": b,
                "fwd": fwd,
                "left": left,
                "seg_l": seg_l,
                "d_left": float(d_left),
                "d_right": float(d_right),
                "floor_min": floor_min,
                "yaw": float(np.arctan2(fwd[1], fwd[0])),
            }
        )

    if not seg_records:
        f_med = float(valid_cams[0, 2] - 1.15)
        seg_records.append(
            {
                "a": valid_cams[0],
                "b": valid_cams[0] + np.array([1.0, 0.0, 0.0]),
                "fwd": np.array([1.0, 0.0]),
                "left": np.array([0.0, 1.0]),
                "seg_l": 1.0,
                "d_left": 0.75,
                "d_right": 0.75,
                "floor_min": f_med,
                "yaw": 0.0,
            }
        )
        nearest_cam_z[:] = valid_cams[0, 2]
        nearest_floor_z[:] = f_med
        min_dist_sq[:] = np.sum((pts_mjcf[:, :2] - valid_cams[0, :2]) ** 2, axis=1)
        in_walkable = min_dist_sq <= (0.75 ** 2)

    walls: list[dict[str, Any]] = []
    for idx, seg in enumerate(seg_records):
        a, b = seg["a"], seg["b"]
        mid_xy = 0.5 * (a[:2] + b[:2])
        wz = float(seg["floor_min"]) + 0.5 * wall_height_m
        quat = _yaw_quat_wxyz(seg["yaw"])
        half_len = 0.5 * seg["seg_l"] + 0.03

        for side_name, sign, offset in (("left", 1.0, seg["d_left"]), ("right", -1.0, seg["d_right"])):
            center_xy = mid_xy + sign * (offset + 0.5 * wall_thickness_m) * seg["left"]
            # Check full box span against valid camera positions so walls never cross landings
            sample_s = np.linspace(-half_len, half_len, 5)
            box_pts = center_xy[None, :] + sample_s[:, None] * seg["fwd"][None, :]
            diffs = valid_cams[:, None, :2] - box_pts[None, :, :]
            min_cam_dist = float(np.min(np.linalg.norm(diffs, axis=2)))
            if min_cam_dist < 0.34:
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

    return in_walkable, nearest_cam_z, nearest_floor_z, walls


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

    # Reject isolated single-cell spikes before hole filling
    observed = ~np.isnan(grid)
    if np.all(~observed):
        raise ValueError("Rasterized hfield grid has no populated cells")
    obs_dist, nearest_rc = distance_transform_edt(~observed, return_indices=True)
    filled_nn = grid.copy()
    filled_nn[~observed] = grid[nearest_rc[0][~observed], nearest_rc[1][~observed]]

    med = median_filter(filled_nn, size=3, mode="nearest")
    spike = observed & (np.abs(grid - med) > 0.22)
    grid[spike] = np.nan
    observed = ~np.isnan(grid)
    if np.all(~observed):
        grid = filled_nn
        observed = np.ones_like(grid, dtype=bool)
        obs_dist = np.zeros_like(grid, dtype=np.float64)
    else:
        obs_dist, nearest_rc = distance_transform_edt(~observed, return_indices=True)

    # Smooth normalized Gaussian diffusion for exterior voids -> eliminates Voronoi freeze streaks
    mask_f = observed.astype(np.float64)
    val_f = np.where(observed, grid, 0.0)
    num_near = gaussian_filter(val_f, sigma=1.8, mode="nearest")
    den_near = np.maximum(gaussian_filter(mask_f, sigma=1.8, mode="nearest"), 1e-8)
    smooth_near = num_near / den_near

    num_far = gaussian_filter(val_f, sigma=5.5, mode="nearest")
    den_far = np.maximum(gaussian_filter(mask_f, sigma=5.5, mode="nearest"), 1e-8)
    smooth_far = num_far / den_far

    alpha = np.clip((obs_dist - 1.5) / 4.5, 0.0, 1.0)
    void_fill = (1.0 - alpha) * smooth_near + alpha * smooth_far
    grid[~observed] = void_fill[~observed]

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

    in_corridor, nearest_cam_z, nearest_floor_z, walls = _segment_corridor_and_walls(
        pts_mjcf=pts_mjcf,
        cam_pos=cam_pos,
        valid_pose_mask=valid_pose_mask,
        wall_height_m=wall_height_m,
        wall_thickness_m=wall_thickness_m,
    )

    # Strip ceilings / high walls above camera headroom + margin
    below_ceiling = pts_mjcf[:, 2] <= (nearest_cam_z + ceiling_clearance_m)
    if level_info["is_staircase"]:
        # Keep only walkable stair treads/landings tightly hugging local floor envelope
        ground_mask = (
            in_corridor
            & below_ceiling
            & (pts_mjcf[:, 2] >= nearest_floor_z - 0.22)
            & (pts_mjcf[:, 2] <= nearest_floor_z + max(0.26, ground_band_m))
            & (pts_mjcf[:, 2] <= nearest_cam_z - 0.40)
        )
    else:
        # For flat alleys/corridors, isolate floor within ground_band_m of local floor envelope
        local_floor = nearest_floor_z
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
