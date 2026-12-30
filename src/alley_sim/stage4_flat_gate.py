"""Stage 4: Flat-ground Unitree Go2 control gate bound to Stage 3 compile hash."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from alley_sim.contracts import load_json, save_json
from alley_sim.controller import create_controller, tilt_angle_rad


def run_stage4_flat_gate(
    mjcf_dir: Path | str,
    out_dir: Path | str,
    controller_mode: str = "auto",
    policy_path: Path | str | None = None,
    onnx_path: Path | str | None = None,
    gain_preset: str = "deploy",
    cmd_vx: float = 0.6,
    duration_s: float = 4.0,
    settle_s: float = 0.2,
    min_base_height_m: float = 0.18,
    max_tilt_rad_limit: float = 0.65,
    min_dist_m: float | None = None,
    show: bool = False,
) -> dict[str, Any]:
    """
    Run Unitree Go1/Go2 on flat_control_scene.xml under identical physics & friction settings
    as alley_scene.xml. Blocks Stage 5 if the robot falls or fails forward progress.
    """
    s3_dir = Path(mjcf_dir)
    compile_report_path = s3_dir / "compile_report.json"
    if not compile_report_path.is_file():
        raise FileNotFoundError(f"Missing Stage 3 compile_report.json: {compile_report_path}")

    compile_report = load_json(compile_report_path)
    flat_xml = s3_dir / "flat_control_scene.xml"
    if not flat_xml.is_file():
        flat_xml = Path(compile_report["flat_scene_xml"])
    if not flat_xml.is_file():
        raise FileNotFoundError(f"Missing flat_control_scene.xml: {flat_xml}")

    robot = str(compile_report.get("robot", "unitree_go2"))
    policy_cfg = compile_report.get("policy_config", {})
    raw_override = policy_path if policy_path is not None else onnx_path
    cfg_path = policy_cfg.get("policy_path") or policy_cfg.get("onnx_path")
    resolved_policy = Path(raw_override) if raw_override is not None else (Path(cfg_path) if cfg_path else None)

    model = mujoco.MjModel.from_xml_path(str(flat_xml))
    data = mujoco.MjData(model)
    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "ready")
    if key_id >= 0:
        mujoco.mj_resetDataKeyframe(model, data, key_id)
    mujoco.mj_forward(model, data)

    ctrl = create_controller(
        model=model,
        robot=robot,
        mode=controller_mode,
        policy_path=resolved_policy,
        gain_preset=gain_preset,
        policy_cfg=policy_cfg,
    )
    ctrl.reset()

    flat_surface_z = float(compile_report.get("flat_surface_z_m", 0.0))
    start_xy = data.qpos[:2].copy()
    max_tilt = 0.0
    min_height = float(data.qpos[2] - flat_surface_z)
    finite_ok = True

    settle_steps = max(0, int(round(settle_s / ctrl.step_dt)))
    walk_steps = max(1, int(round(duration_s / ctrl.step_dt)))
    total_steps = settle_steps + walk_steps

    viewer = None
    if show:
        from mujoco import viewer as mujoco_viewer

        viewer = mujoco_viewer.launch_passive(model, data)

    try:
        for step_idx in range(total_steps):
            t0 = time.perf_counter()
            cmd = (0.0, 0.0, 0.0) if step_idx < settle_steps else (cmd_vx, 0.0, 0.0)
            ctrl.compute_action(data, cmd)
            for _ in range(ctrl.decimation):
                ctrl.apply_control(data)
                mujoco.mj_step(model, data)

                if not (np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel))):
                    finite_ok = False
                    break
                h_rel = float(data.qpos[2] - flat_surface_z)
                min_height = min(min_height, h_rel)
                max_tilt = max(max_tilt, tilt_angle_rad(data.qpos[3:7]))
            if not finite_ok:
                break
            if viewer is not None and viewer.is_running():
                viewer.sync()
                rem = ctrl.step_dt - (time.perf_counter() - t0)
                if rem > 0:
                    time.sleep(rem)
    finally:
        if viewer is not None:
            viewer.close()

    end_xy = data.qpos[:2].copy()
    disp = end_xy - start_xy
    dist_m = float(np.linalg.norm(disp))
    dx_m = float(disp[0])
    req_dist = float(min_dist_m) if min_dist_m is not None else min(0.50, max(0.15, 0.35 * abs(cmd_vx) * duration_s))

    passed = bool(
        finite_ok
        and min_height >= float(min_base_height_m)
        and max_tilt <= float(max_tilt_rad_limit)
        and (abs(cmd_vx) < 0.05 or dx_m >= req_dist)
    )

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "passed": passed,
        "stage3_compile_hash": compile_report["stage3_compile_hash"],
        "flat_scene_xml": str(flat_xml),
        "controller_spec": ctrl.spec_dict(cmd_vx=cmd_vx),
        "duration_s": float(duration_s),
        "settle_s": float(settle_s),
        "dist_m": dist_m,
        "dx_m": dx_m,
        "dy_m": float(disp[1]),
        "min_base_height_m": min_height,
        "end_base_height_m": float(data.qpos[2] - flat_surface_z),
        "max_tilt_rad": max_tilt,
        "finite_ok": finite_ok,
        "thresholds": {
            "min_base_height_m": float(min_base_height_m),
            "max_tilt_rad_limit": float(max_tilt_rad_limit),
            "min_dist_m": req_dist,
        },
    }
    save_json(out / "flat_gate_report.json", report)
    return report
