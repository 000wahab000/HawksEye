"""Stage 5: Alley traversal evaluation gated on matching Stage 4 flat-gate pass."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from alley_sim.contracts import load_json, save_json
from alley_sim.controller import create_controller, tilt_angle_rad
from alley_sim.holdout_metrics import evaluate_geometric_priors, evaluate_holdouts
from alley_sim.stage3_mjcf import sample_hfield_height_m
from alley_sim.viewer import run_dual_viewer


def _default_gate_path(mjcf_dir: Path, flat_gate_report: Path | str | None) -> Path:
    if flat_gate_report is not None:
        return Path(flat_gate_report)
    return mjcf_dir.parent / "stage_04_flat_gate" / "flat_gate_report.json"


def _verify_stage4_gate(
    compile_report: dict[str, Any],
    gate_report_path: Path,
    expected_spec: dict[str, Any],
    allow_failed_gate: bool,
) -> dict[str, Any]:
    """Validate Stage 4 gate passed with matching Stage 3 compile hash and controller spec."""
    if not gate_report_path.is_file():
        if allow_failed_gate:
            return {"passed": False, "bypassed": True, "reason": f"Missing {gate_report_path}"}
        raise FileNotFoundError(
            f"Missing Stage 4 flat_gate_report.json at {gate_report_path}. "
            "Run `alley-sim stage4-gate` first (or pass --allow-failed-gate)."
        )

    gate = load_json(gate_report_path)
    mismatches: list[str] = []
    if not bool(gate.get("passed", False)):
        mismatches.append("Stage 4 flat gate did not pass (passed=false)")
    if gate.get("stage3_compile_hash") != compile_report.get("stage3_compile_hash"):
        mismatches.append(
            f"stage3_compile_hash mismatch: gate={gate.get('stage3_compile_hash')!r} vs "
            f"stage3={compile_report.get('stage3_compile_hash')!r}"
        )

    g_spec = gate.get("controller_spec", {})
    for key in ("robot", "mode", "policy_path", "policy_sha256", "onnx_path", "onnx_sha256", "kp", "kd", "action_scale", "step_dt", "cmd_vx"):
        if g_spec.get(key) != expected_spec.get(key):
            mismatches.append(f"controller_spec[{key!r}] mismatch: gate={g_spec.get(key)!r} vs stage5={expected_spec.get(key)!r}")

    if mismatches and not allow_failed_gate:
        raise ValueError("Stage 4 -> Stage 5 gate check failed:\n  - " + "\n  - ".join(mismatches))
    return {"passed": len(mismatches) == 0, "bypassed": bool(mismatches), "mismatches": mismatches, "gate_report_path": str(gate_report_path)}


def _geom_id_sets(model: mujoco.MjModel) -> tuple[dict[int, str], set[int]]:
    """Map foot geom IDs -> names and collect wall geom IDs for contact telemetry."""
    foot_names = ("FR", "FL", "RR", "RL")
    foot_ids: dict[int, str] = {}
    for fname in foot_names:
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, fname)
        if gid >= 0:
            foot_ids[int(gid)] = fname

    wall_ids: set[int] = set()
    for gid in range(model.ngeom):
        gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        if gname.startswith("wall_"):
            wall_ids.add(int(gid))
    return foot_ids, wall_ids


def run_stage5_eval(
    mjcf_dir: Path | str,
    out_dir: Path | str,
    flat_gate_report: Path | str | None = None,
    terrain_dir: Path | str | None = None,
    holdouts_path: Path | str | None = None,
    controller_mode: str = "auto",
    policy_path: Path | str | None = None,
    onnx_path: Path | str | None = None,
    gain_preset: str = "deploy",
    cmd_vx: float = 0.6,
    duration_s: float = 6.0,
    settle_s: float = 0.2,
    min_base_height_m: float = 0.16,
    max_tilt_rad_limit: float = 0.85,
    min_progress_m: float = 0.35,
    allow_failed_gate: bool = False,
    eps_m: float = 0.10,
    show: bool = False,
) -> dict[str, Any]:
    """
    Evaluate Go1/Go2 traversal inside compiled alley_scene.xml, verify matching Stage 4
    pass, compute holdouts or geometric prior cross-checks, and write baseline_report.json.
    """
    s3_dir = Path(mjcf_dir)
    compile_report_path = s3_dir / "compile_report.json"
    if not compile_report_path.is_file():
        raise FileNotFoundError(f"Missing Stage 3 compile_report.json: {compile_report_path}")
    compile_report = load_json(compile_report_path)

    alley_xml = s3_dir / "alley_scene.xml"
    if not alley_xml.is_file():
        alley_xml = Path(compile_report["alley_scene_xml"])
    if not alley_xml.is_file():
        raise FileNotFoundError(f"Missing alley_scene.xml: {alley_xml}")

    resolved_terrain_dir = Path(terrain_dir) if terrain_dir is not None else (
        Path(compile_report["terrain_dir"]) if compile_report.get("terrain_dir") else (s3_dir.parent / "stage_02_terrain")
    )
    scale_cal = load_json(resolved_terrain_dir / "scale_calibration.json")
    manifest = load_json(resolved_terrain_dir / "terrain_manifest.json")
    walls_data = load_json(resolved_terrain_dir / "walls.json")
    poses_data = load_json(resolved_terrain_dir / "leveled_poses.json")
    hfield_norm = np.load(resolved_terrain_dir / "hfield.npy").astype(np.float32)

    robot = str(compile_report.get("robot", "unitree_go2"))
    policy_cfg = compile_report.get("policy_config", {})
    raw_override = policy_path if policy_path is not None else onnx_path
    cfg_path = policy_cfg.get("policy_path") or policy_cfg.get("onnx_path")
    resolved_policy = Path(raw_override) if raw_override is not None else (Path(cfg_path) if cfg_path else None)

    model = mujoco.MjModel.from_xml_path(str(alley_xml))
    ctrl = create_controller(
        model=model,
        robot=robot,
        mode=controller_mode,
        policy_path=resolved_policy,
        gain_preset=gain_preset,
        policy_cfg=policy_cfg,
    )
    spec = ctrl.spec_dict(cmd_vx=cmd_vx)
    gate_status = _verify_stage4_gate(
        compile_report=compile_report,
        gate_report_path=_default_gate_path(s3_dir, flat_gate_report),
        expected_spec=spec,
        allow_failed_gate=allow_failed_gate,
    )

    data = mujoco.MjData(model)
    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "ready")
    if key_id >= 0:
        mujoco.mj_resetDataKeyframe(model, data, key_id)
    mujoco.mj_forward(model, data)
    ctrl.reset()

    if show:
        run_dual_viewer(
            scene_path=alley_xml,
            key="ready",
            start_mode="native",
            start_paused=False,
            walk=True,
            cmd_vx=cmd_vx,
            controller_mode=ctrl.mode,
            policy_path=resolved_policy,
            gain_preset=gain_preset,
        )

    geom_pos = [float(x) for x in manifest["hfield_geom_pos"]]
    hf_size = [float(x) for x in manifest["hfield_size"]]
    foot_ids, wall_ids = _geom_id_sets(model)
    foot_contacts = {"FR": 0, "FL": 0, "RR": 0, "RL": 0}
    wall_contact_steps = 0

    start_xy = data.qpos[:2].copy()
    start_floor_z = sample_hfield_height_m(hfield_norm, geom_pos, hf_size, float(start_xy[0]), float(start_xy[1]))
    spawn_yaw = float(compile_report.get("spawn_pose", {}).get("yaw_rad", 0.0))
    spawn_fwd = np.array([np.cos(spawn_yaw), np.sin(spawn_yaw)], dtype=np.float64)

    min_h_rel = float(data.qpos[2] - start_floor_z)
    max_tilt = tilt_angle_rad(data.qpos[3:7])
    finite_ok = True

    settle_steps = max(0, int(round(settle_s / ctrl.step_dt)))
    walk_steps = max(1, int(round(duration_s / ctrl.step_dt)))

    for step_idx in range(settle_steps + walk_steps):
        cmd = (0.0, 0.0, 0.0) if step_idx < settle_steps else (cmd_vx, 0.0, 0.0)
        ctrl.compute_action(data, cmd)
        for _ in range(ctrl.decimation):
            ctrl.apply_control(data)
            mujoco.mj_step(model, data)

            if not (np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel))):
                finite_ok = False
                break

            floor_z = sample_hfield_height_m(hfield_norm, geom_pos, hf_size, float(data.qpos[0]), float(data.qpos[1]))
            min_h_rel = min(min_h_rel, float(data.qpos[2] - floor_z))
            max_tilt = max(max_tilt, tilt_angle_rad(data.qpos[3:7]))

            if step_idx >= settle_steps:
                saw_wall = False
                for c_idx in range(data.ncon):
                    con = data.contact[c_idx]
                    g1, g2 = int(con.geom1), int(con.geom2)
                    if g1 in foot_ids:
                        foot_contacts[foot_ids[g1]] += 1
                    elif g2 in foot_ids:
                        foot_contacts[foot_ids[g2]] += 1
                    if g1 in wall_ids or g2 in wall_ids:
                        saw_wall = True
                if saw_wall:
                    wall_contact_steps += 1
        if not finite_ok:
            break

    end_xy = data.qpos[:2].copy()
    disp_xy = end_xy - start_xy
    dist_xy_m = float(np.linalg.norm(disp_xy))
    forward_along_spawn_m = float(np.dot(disp_xy, spawn_fwd))
    end_floor_z = sample_hfield_height_m(hfield_norm, geom_pos, hf_size, float(end_xy[0]), float(end_xy[1]))

    holdout_metrics = (
        evaluate_holdouts(holdouts_path, scale_cal, manifest, hfield_norm, eps_m=eps_m)
        if holdouts_path is not None
        else evaluate_geometric_priors(
            scale_cal, manifest, hfield_norm, list(walls_data.get("walls", [])), list(poses_data.get("frames", []))
        )
    )

    passed = bool(
        finite_ok
        and min_h_rel >= float(min_base_height_m)
        and max_tilt <= float(max_tilt_rad_limit)
        and dist_xy_m >= float(min_progress_m)
    )

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "passed": passed,
        "stage3_compile_hash": compile_report["stage3_compile_hash"],
        "alley_scene_xml": str(alley_xml),
        "controller_spec": spec,
        "stage4_gate_verification": gate_status,
        "traversal": {
            "duration_s": float(duration_s),
            "settle_s": float(settle_s),
            "dist_xy_m": dist_xy_m,
            "forward_along_spawn_m": forward_along_spawn_m,
            "start_floor_z_m": start_floor_z,
            "end_floor_z_m": end_floor_z,
            "climb_z_m": float(end_floor_z - start_floor_z),
            "min_height_above_floor_m": min_h_rel,
            "end_height_above_floor_m": float(data.qpos[2] - end_floor_z),
            "max_tilt_rad": max_tilt,
            "foot_contact_counts": foot_contacts,
            "wall_contact_steps": wall_contact_steps,
            "finite_ok": finite_ok,
        },
        "holdout_metrics": holdout_metrics,
        "thresholds": {
            "min_base_height_m": float(min_base_height_m),
            "max_tilt_rad_limit": float(max_tilt_rad_limit),
            "min_progress_m": float(min_progress_m),
        },
    }
    save_json(out / "baseline_report.json", report)
    return report
