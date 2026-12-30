"""Stage 5 holdout validation, architectural prior cross-checks, and pass-marks freezing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from alley_sim.contracts import load_json, save_json
from alley_sim.stage3_mjcf import sample_hfield_height_m
from alley_sim.transforms import apply_se3, check_se3_matrix

VALID_COORD_FRAMES = {"stage1_opencv_uncalibrated", "stage2_mujoco_meters"}


def to_mjcf_meters(
    point: list[float] | np.ndarray,
    coord_frame: str,
    meters_per_unit: float,
    T_mjcf_stage1: np.ndarray,
) -> np.ndarray:
    """Convert a 3D point from its tagged frame into Stage 2 MuJoCo meters."""
    p = np.asarray(point, dtype=np.float64)
    if p.shape != (3,) or not np.all(np.isfinite(p)):
        raise ValueError(f"Expected finite 3D point, got {point!r}")
    if coord_frame == "stage1_opencv_uncalibrated":
        return apply_se3(T_mjcf_stage1, p * float(meters_per_unit))
    if coord_frame == "stage2_mujoco_meters":
        return p
    raise ValueError(f"Unsupported coord_frame {coord_frame!r}; expected one of {sorted(VALID_COORD_FRAMES)}")


def load_holdouts(holdouts_path: Path | str) -> list[dict[str, Any]]:
    """Load and schema-validate a holdouts.json file."""
    path = Path(holdouts_path)
    if not path.is_file():
        raise FileNotFoundError(f"Holdouts file not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        items = raw.get("holdouts")
    elif isinstance(raw, list):
        items = raw
    else:
        items = None
    if not isinstance(items, list) or not items:
        raise ValueError(f"Expected non-empty 'holdouts' list in {path}")

    parsed: list[dict[str, Any]] = []
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError(f"Holdout entry #{idx} must be an object")
        for req in ("p1", "p2", "coord_frame", "actual_length_m"):
            if req not in item:
                raise ValueError(f"Holdout entry #{idx} missing required key {req!r}")
        actual = float(item["actual_length_m"])
        if actual <= 0.0 or not np.isfinite(actual):
            raise ValueError(f"Holdout entry #{idx} has non-positive actual_length_m={actual}")
        parsed.append({
            "name": str(item.get("name", f"holdout_{idx:02d}")),
            "p1": [float(v) for v in item["p1"]],
            "p2": [float(v) for v in item["p2"]],
            "coord_frame": str(item["coord_frame"]),
            "actual_length_m": actual,
        })
    return parsed


def validate_disjoint_from_calibration(
    scale_cal: dict[str, Any],
    manifest: dict[str, Any],
    holdouts: list[dict[str, Any]],
    eps_m: float = 0.10,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Ensure every holdout endpoint pair is spatially disjoint from scale_calibration.json
    in the common Stage 2 MuJoCo meter frame (unordered pair check).
    """
    mpu = float(scale_cal["meters_per_unit"])
    T = check_se3_matrix(np.asarray(manifest["world_mjcf_T_world_stage1"], dtype=np.float64))
    cal_frame = str(scale_cal["coord_frame"])
    c1 = to_mjcf_meters(scale_cal["p1"], cal_frame, mpu, T)
    c2 = to_mjcf_meters(scale_cal["p2"], cal_frame, mpu, T)

    mjcf_pairs: list[tuple[np.ndarray, np.ndarray]] = []
    for item in holdouts:
        h1 = to_mjcf_meters(item["p1"], item["coord_frame"], mpu, T)
        h2 = to_mjcf_meters(item["p2"], item["coord_frame"], mpu, T)
        if float(np.linalg.norm(h2 - h1)) <= 1e-6:
            raise ValueError(f"Degenerate zero-length holdout pair: {item['name']!r}")

        same_order = max(float(np.linalg.norm(h1 - c1)), float(np.linalg.norm(h2 - c2)))
        swapped_order = max(float(np.linalg.norm(h1 - c2)), float(np.linalg.norm(h2 - c1)))
        if min(same_order, swapped_order) <= float(eps_m):
            raise ValueError(
                f"Holdout {item['name']!r} is not disjoint from scale calibration endpoints "
                f"(min unordered endpoint distance={min(same_order, swapped_order):.4f}m <= eps_m={eps_m})"
            )
        mjcf_pairs.append((h1, h2))
    return mjcf_pairs


def evaluate_holdouts(
    holdouts_path: Path | str,
    scale_cal: dict[str, Any],
    manifest: dict[str, Any],
    hfield_norm: np.ndarray,
    eps_m: float = 0.10,
) -> dict[str, Any]:
    """Evaluate Stage 1 raw scaled accuracy and Stage 2/3 hfield terrain accuracy on holdouts."""
    holdouts = load_holdouts(holdouts_path)
    mjcf_pairs = validate_disjoint_from_calibration(scale_cal, manifest, holdouts, eps_m=eps_m)

    geom_pos = [float(x) for x in manifest["hfield_geom_pos"]]
    hf_size = [float(x) for x in manifest["hfield_size"]]

    entries: list[dict[str, Any]] = []
    s1_pcts: list[float] = []
    s2_pcts: list[float] = []

    for item, (h1, h2) in zip(holdouts, mjcf_pairs):
        actual = float(item["actual_length_m"])
        s1_len = float(np.linalg.norm(h2 - h1))
        s1_abs = abs(s1_len - actual)
        s1_pct = 100.0 * s1_abs / actual

        z1 = sample_hfield_height_m(hfield_norm, geom_pos, hf_size, float(h1[0]), float(h1[1]))
        z2 = sample_hfield_height_m(hfield_norm, geom_pos, hf_size, float(h2[0]), float(h2[1]))
        t1 = np.array([h1[0], h1[1], z1], dtype=np.float64)
        t2 = np.array([h2[0], h2[1], z2], dtype=np.float64)
        s2_len = float(np.linalg.norm(t2 - t1))
        s2_abs = abs(s2_len - actual)
        s2_pct = 100.0 * s2_abs / actual

        s1_pcts.append(s1_pct)
        s2_pcts.append(s2_pct)
        entries.append({
            "name": item["name"],
            "coord_frame": item["coord_frame"],
            "actual_length_m": actual,
            "stage1_raw_length_m": s1_len,
            "stage1_abs_err_m": s1_abs,
            "stage1_pct_err": s1_pct,
            "stage2_terrain_length_m": s2_len,
            "stage2_abs_err_m": s2_abs,
            "stage2_pct_err": s2_pct,
        })

    return {
        "holdout_mode": "explicit_holdouts",
        "eps_m": float(eps_m),
        "count": len(entries),
        "mean_stage1_pct_err": float(np.mean(s1_pcts)),
        "max_stage1_pct_err": float(np.max(s1_pcts)),
        "mean_stage2_pct_err": float(np.mean(s2_pcts)),
        "max_stage2_pct_err": float(np.max(s2_pcts)),
        "items": entries,
    }


def evaluate_geometric_priors(
    scale_cal: dict[str, Any],
    manifest: dict[str, Any],
    hfield_norm: np.ndarray,
    walls: list[dict[str, Any]],
    frames: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Zero-measurement architectural & geometric consistency summary when manual tape
    holdouts are omitted: summarizes corridor widths, camera clearances above hfield,
    and staircase grade in MuJoCo meters.
    """
    geom_pos = [float(x) for x in manifest["hfield_geom_pos"]]
    hf_size = [float(x) for x in manifest["hfield_size"]]

    clearances: list[float] = []
    cam_xyzs: list[np.ndarray] = []
    for f in frames:
        if f.get("pose_jump", False):
            continue
        c2w = np.asarray(f["c2w_mjcf"], dtype=np.float64)
        pos = c2w[:3, 3]
        cam_xyzs.append(pos)
        fz = sample_hfield_height_m(hfield_norm, geom_pos, hf_size, float(pos[0]), float(pos[1]))
        clearances.append(float(pos[2] - fz))

    widths: list[float] = []
    by_seg: dict[str, dict[str, np.ndarray]] = {}
    for w in walls:
        name = str(w.get("name", ""))
        parts = name.rsplit("_", 1)
        if len(parts) == 2 and parts[1] in {"left", "right"}:
            by_seg.setdefault(parts[0], {})[parts[1]] = np.asarray(w["pos"][:2], dtype=np.float64)
    for pair in by_seg.values():
        if "left" in pair and "right" in pair:
            widths.append(float(np.linalg.norm(pair["left"] - pair["right"])))

    path_xy_m = float(np.linalg.norm(cam_xyzs[-1][:2] - cam_xyzs[0][:2])) if len(cam_xyzs) >= 2 else 0.0
    net_climb_m = float(cam_xyzs[-1][2] - cam_xyzs[0][2]) if len(cam_xyzs) >= 2 else 0.0

    return {
        "holdout_mode": "geometric_prior_crosscheck",
        "scale_source": str(scale_cal.get("source", "unknown")),
        "meters_per_unit": float(scale_cal["meters_per_unit"]),
        "prior_estimates": scale_cal.get("prior_estimates"),
        "camera_clearance_median_m": float(np.median(clearances)) if clearances else 0.0,
        "corridor_width_median_m": float(np.median(widths)) if widths else None,
        "corridor_width_min_m": float(np.min(widths)) if widths else None,
        "hfield_z_span_m": float(hf_size[2]),
        "camera_path_xy_m": path_xy_m,
        "camera_net_climb_m": net_climb_m,
    }


def freeze_pass_marks(
    baseline_report_path: Path | str,
    out_path: Path | str,
    rebaseline_confirm: bool = False,
) -> dict[str, Any]:
    """
    Lock baseline traversal and holdout bounds from baseline_report.json into pass_marks.json.
    Refuses silent overwrites unless rebaseline_confirm=True.
    """
    out = Path(out_path)
    if out.exists() and not rebaseline_confirm:
        raise FileExistsError(
            f"Frozen pass marks already exist at {out}; pass --rebaseline-confirm to overwrite."
        )

    baseline = load_json(Path(baseline_report_path))
    trav = baseline["traversal"]
    holdout = baseline["holdout_metrics"]

    min_progress = max(0.20, round(0.85 * float(trav["dist_xy_m"]), 4))
    min_height = max(0.14, round(0.85 * float(trav["min_height_above_floor_m"]), 4))
    max_tilt = min(1.0, round(max(float(trav["max_tilt_rad"]) * 1.35, float(trav["max_tilt_rad"]) + 0.10), 4))

    marks: dict[str, Any] = {
        "schema_version": "1.0",
        "baseline_report": str(Path(baseline_report_path).resolve()),
        "stage3_compile_hash": baseline["stage3_compile_hash"],
        "controller_spec": baseline["controller_spec"],
        "thresholds": {
            "require_finite_ok": True,
            "min_dist_xy_m": min_progress,
            "min_height_above_floor_m": min_height,
            "max_tilt_rad": max_tilt,
        },
    }
    if holdout.get("holdout_mode") == "explicit_holdouts":
        marks["thresholds"]["max_stage1_pct_err"] = round(
            max(float(holdout["max_stage1_pct_err"]) * 1.25, float(holdout["max_stage1_pct_err"]) + 1.0), 4
        )
        marks["thresholds"]["max_stage2_pct_err"] = round(
            max(float(holdout["max_stage2_pct_err"]) * 1.25, float(holdout["max_stage2_pct_err"]) + 1.0), 4
        )

    save_json(out, marks)
    return marks


def check_pass_marks(
    report_path: Path | str,
    pass_marks_path: Path | str,
) -> dict[str, Any]:
    """Check an evaluation report strictly against frozen pass_marks.json thresholds."""
    report = load_json(Path(report_path))
    marks = load_json(Path(pass_marks_path))
    th = marks["thresholds"]
    trav = report["traversal"]
    holdout = report["holdout_metrics"]

    failures: list[str] = []
    if th.get("require_finite_ok", True) and not bool(trav.get("finite_ok", False)):
        failures.append("finite_ok is False")
    if float(trav["dist_xy_m"]) < float(th["min_dist_xy_m"]):
        failures.append(f"dist_xy_m={trav['dist_xy_m']:.3f} < {th['min_dist_xy_m']:.3f}")
    if float(trav["min_height_above_floor_m"]) < float(th["min_height_above_floor_m"]):
        failures.append(
            f"min_height_above_floor_m={trav['min_height_above_floor_m']:.3f} < {th['min_height_above_floor_m']:.3f}"
        )
    if float(trav["max_tilt_rad"]) > float(th["max_tilt_rad"]):
        failures.append(f"max_tilt_rad={trav['max_tilt_rad']:.3f} > {th['max_tilt_rad']:.3f}")

    if "max_stage1_pct_err" in th:
        actual_s1 = float(holdout.get("max_stage1_pct_err", float("inf")))
        if actual_s1 > float(th["max_stage1_pct_err"]):
            failures.append(f"max_stage1_pct_err={actual_s1:.2f}% > {th['max_stage1_pct_err']:.2f}%")
    if "max_stage2_pct_err" in th:
        actual_s2 = float(holdout.get("max_stage2_pct_err", float("inf")))
        if actual_s2 > float(th["max_stage2_pct_err"]):
            failures.append(f"max_stage2_pct_err={actual_s2:.2f}% > {th['max_stage2_pct_err']:.2f}%")

    return {
        "passed": len(failures) == 0,
        "report_path": str(Path(report_path).resolve()),
        "pass_marks_path": str(Path(pass_marks_path).resolve()),
        "failures": failures,
    }
