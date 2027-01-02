"""Stage 3: Binary MuJoCo <hfield> export, Go2 scene compilation, and physical verification."""

from __future__ import annotations

import hashlib
import os
import shutil
import struct
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from alley_sim.assets import (
    ensure_go1_assets,
    ensure_go1_policy,
    ensure_go2_assets,
    ensure_go2_policy,
)
from alley_sim.contracts import load_json, save_json

DEFAULT_FRICTION = (0.8, 0.02, 0.01)
DEFAULT_TIMESTEP_GO1 = 0.004
DEFAULT_TIMESTEP = 0.005
DEFAULT_INTEGRATOR = "implicitfast"


def write_mujoco_hfield(path: Path, grid_norm: np.ndarray) -> Path:
    """
    Write a lossless MuJoCo binary .hfield file from a float32 [0, 1] grid of shape (nrow, ncol).
    Format: int32 nrow, int32 ncol, followed by row-major float32 elevation data.
    """
    arr = np.asarray(grid_norm, dtype="<f4")
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D hfield array, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("hfield array contains non-finite values")
    nrow, ncol = arr.shape
    if nrow < 2 or ncol < 2:
        raise ValueError(f"hfield dimensions must be >= 2x2, got {nrow}x{ncol}")
    path.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack("<2i", int(nrow), int(ncol))
    path.write_bytes(header + np.clip(arr, 0.0, 1.0).tobytes(order="C"))
    return path


def sample_hfield_height_m(
    hfield_norm: np.ndarray,
    geom_pos: list[float],
    hfield_size: list[float],
    x: float,
    y: float,
) -> float:
    """Bilinearly sample world Z height (meters) from normalized hfield at (x, y)."""
    cx, cy, z_min = geom_pos
    rx, ry, z_span, _ = hfield_size
    nrow, ncol = hfield_norm.shape
    u = np.clip((x - (cx - rx)) / max(2.0 * rx, 1e-6), 0.0, 1.0) * (ncol - 1)
    v = np.clip((y - (cy - ry)) / max(2.0 * ry, 1e-6), 0.0, 1.0) * (nrow - 1)
    c0, r0 = int(np.floor(u)), int(np.floor(v))
    c1, r1 = min(c0 + 1, ncol - 1), min(r0 + 1, nrow - 1)
    dc, dr = u - c0, v - r0
    h00 = float(hfield_norm[r0, c0])
    h01 = float(hfield_norm[r0, c1])
    h10 = float(hfield_norm[r1, c0])
    h11 = float(hfield_norm[r1, c1])
    h = (1 - dr) * ((1 - dc) * h00 + dc * h01) + dr * ((1 - dc) * h10 + dc * h11)
    return float(z_min + h * z_span)


def _yaw_from_c2w(c2w: np.ndarray) -> float:
    """Extract horizontal yaw around +Z from a MuJoCo-frame c2w matrix (OpenCV +Z fwd)."""
    fwd = c2w[:3, 2]
    if float(np.hypot(fwd[0], fwd[1])) < 1e-6:
        return 0.0
    return float(np.arctan2(fwd[1], fwd[0]))


def _yaw_quat_wxyz(yaw_rad: float) -> list[float]:
    half = 0.5 * float(yaw_rad)
    return [float(np.cos(half)), 0.0, 0.0, float(np.sin(half))]


def _package_robot_assets(robot_src: Path, robot_name: str, xml_name: str, out_dir: Path) -> tuple[str, str | None]:
    """
    Copy robot MJCF and meshes into out_dir/<robot_name> so compiled scenes stay
    portable across any working directory. Returns (include_rel, meshdir_rel_or_None).
    """
    dest = out_dir / robot_name
    if dest.resolve() != robot_src.resolve():
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(robot_src, dest)
    meshdir = f"{robot_name}/assets" if (dest / "assets").is_dir() else None
    return f"{robot_name}/{xml_name}", meshdir


def _build_scene_xml(
    scene_name: str,
    go2_include_rel: str,
    meshdir_rel: str | None,
    hfield_name: str,
    hfield_file_rel: str,
    hfield_geom_name: str,
    hfield_geom_pos: list[float],
    hfield_size: list[float],
    friction: tuple[float, float, float],
    timestep: float,
    integrator: str,
    walls: list[dict[str, Any]],
    path_markers: list[list[float]],
    key_qpos: list[float] | None = None,
    key_ctrl: list[float] | None = None,
) -> str:
    fric_str = f"{friction[0]:.6g} {friction[1]:.6g} {friction[2]:.6g}"
    pos_str = " ".join(f"{v:.6f}" for v in hfield_geom_pos)
    size_str = " ".join(f"{v:.6f}" for v in hfield_size)
    compiler_line = (
        f'  <compiler angle="radian" meshdir="{meshdir_rel}" autolimits="true"/>\n'
        if meshdir_rel
        else '  <compiler angle="radian" autolimits="true"/>\n'
    )

    wall_lines = []
    for w in walls:
        wpos = " ".join(f"{v:.6f}" for v in w["pos"])
        wsize = " ".join(f"{v:.6f}" for v in w["half_size"])
        wquat = " ".join(f"{v:.6f}" for v in w["quat"])
        wall_lines.append(
            f'    <geom name="{w["name"]}" type="box" pos="{wpos}" size="{wsize}" '
            f'quat="{wquat}" group="1" priority="2" friction="{fric_str}" '
            f'contype="1" conaffinity="1" rgba="0.32 0.36 0.42 0.80"/>'
        )

    site_lines = []
    for idx, pt in enumerate(path_markers):
        pstr = " ".join(f"{v:.6f}" for v in pt)
        site_lines.append(
            f'    <site name="path_{idx:03d}" pos="{pstr}" size="0.025" '
            f'rgba="0.25 0.78 0.88 0.75" group="4"/>'
        )

    keyframe_block = ""
    if key_qpos is not None:
        qstr = " ".join(f"{v:.6f}" for v in key_qpos)
        cstr = " ".join(f"{v:.6f}" for v in (key_ctrl or []))
        ctrl_attr = f' ctrl="{cstr}"' if key_ctrl else ""
        keyframe_block = (
            "  <keyframe>\n"
            f'    <key name="ready" qpos="{qstr}"{ctrl_attr}/>\n'
            "  </keyframe>\n"
        )

    walls_xml = "\n".join(wall_lines) + ("\n" if wall_lines else "")
    sites_xml = "\n".join(site_lines) + ("\n" if site_lines else "")

    option_block = (
        f'  <option integrator="{integrator}" timestep="{timestep}" cone="elliptic" impratio="100"/>\n'
        if integrator.lower() == "euler"
        else (
            f'  <option integrator="{integrator}" timestep="{timestep}" iterations="50" ls_iterations="20" cone="elliptic" impratio="100">\n'
            '    <flag eulerdamp="enable"/>\n'
            "  </option>\n"
        )
    )

    return (
        f'<mujoco model="{scene_name}">\n'
        f'  <include file="{go2_include_rel}"/>\n'
        f"{compiler_line}"
        f"{option_block}"
        "  <visual>\n"
        '    <headlight diffuse="0.55 0.55 0.58" ambient="0.32 0.32 0.35" specular="0.15 0.15 0.15"/>\n'
        '    <rgba haze="0.14 0.16 0.20 1"/>\n'
        "  </visual>\n"
        "  <asset>\n"
        '    <texture type="skybox" builtin="gradient" rgb1="0.18 0.21 0.26" rgb2="0.08 0.10 0.13" width="512" height="512"/>\n'
        f'    <hfield name="{hfield_name}" file="{hfield_file_rel}" size="{size_str}"/>\n'
        "  </asset>\n"
        "  <worldbody>\n"
        '    <light pos="0 0 4.5" dir="0 0 -1" directional="true" diffuse="0.65 0.65 0.68"/>\n'
        f'    <geom name="{hfield_geom_name}" type="hfield" hfield="{hfield_name}" '
        f'pos="{pos_str}" priority="2" friction="{fric_str}" '
        'contype="1" conaffinity="1" rgba="0.45 0.48 0.42 1"/>\n'
        f"{walls_xml}"
        f"{sites_xml}"
        "  </worldbody>\n"
        f"{keyframe_block}"
        "</mujoco>\n"
    )


def _compute_ready_keyframe(
    xml_path: Path,
    spawn_x: float,
    spawn_y: float,
    floor_z: float,
    spawn_quat_wxyz: list[float],
    default_joint_pos: list[float],
    initial_clearance_m: float = 0.32,
) -> tuple[list[float], list[float], float]:
    """
    Compile XML, build a collision-free ready keyframe above `floor_z`, and raise
    base Z in small increments until initial penetration <= 1 mm.
    """
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)

    qpos = model.qpos0.copy()
    if model.nq >= 7:
        qpos[0:3] = [spawn_x, spawn_y, floor_z + initial_clearance_m]
        qpos[3:7] = spawn_quat_wxyz
        n_arm = model.nq - 7
        if n_arm == len(default_joint_pos):
            qpos[7 : 7 + n_arm] = default_joint_pos
        elif model.nkey > 0 and model.key_qpos.shape[1] == model.nq:
            qpos[7:] = model.key_qpos[0, 7:]
    elif model.nq >= 3:
        qpos[0:3] = [spawn_x, spawn_y, floor_z + initial_clearance_m]

    ctrl = np.zeros(model.nu, dtype=np.float64)
    if model.nu > 0:
        has_position_act = bool(np.any(model.actuator_dyntype != 0) or np.any(model.actuator_biastype != 0))
        if has_position_act:
            if len(default_joint_pos) == model.nu:
                ctrl[:] = default_joint_pos
            elif model.nkey > 0 and model.key_ctrl.shape[1] == model.nq - 7:
                ctrl[:] = model.key_ctrl[0]

    min_dist = 0.0
    for _ in range(25):
        data.qpos[:] = qpos
        data.qvel[:] = 0.0
        data.ctrl[:] = ctrl
        mujoco.mj_forward(model, data)
        if data.ncon == 0:
            min_dist = 0.0
            break
        dists = np.array([data.contact[i].dist for i in range(data.ncon)], dtype=np.float64)
        min_dist = float(np.min(dists))
        if min_dist >= -1e-3:
            break
        qpos[2] += max(0.01, -min_dist + 0.005)

    return [float(x) for x in qpos], [float(x) for x in ctrl], float(min_dist)


def _verify_compiled_scene(
    xml_path: Path,
    terrain_geom_name: str,
    expected_friction: tuple[float, float, float],
    corridor_probe_xy: list[tuple[float, float]] | None = None,
) -> dict[str, Any]:
    """Load XML via MuJoCo, apply ready keyframe, verify priority/friction and ray clearance."""
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)

    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "ready")
    if key_id >= 0:
        mujoco.mj_resetDataKeyframe(model, data, key_id)
    mujoco.mj_forward(model, data)

    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, terrain_geom_name)
    if gid < 0:
        raise ValueError(f"Terrain geom {terrain_geom_name!r} missing from {xml_path}")

    terrain_prio = int(model.geom_priority[gid])
    terrain_fric = [float(x) for x in model.geom_friction[gid]]
    fric_match = bool(
        terrain_prio >= 2 and np.allclose(terrain_fric, expected_friction, atol=1e-5)
    )

    max_penetration_m = 0.0
    if data.ncon > 0:
        dists = np.array([data.contact[i].dist for i in range(data.ncon)], dtype=np.float64)
        max_penetration_m = float(max(0.0, -float(np.min(dists))))

    ray_hits = 0
    ray_total = 0
    if corridor_probe_xy:
        data_probe = mujoco.MjData(model)
        if model.nq >= 7 and model.njnt > 0 and model.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE:
            data_probe.qpos[2] = -100.0
        mujoco.mj_forward(model, data_probe)
        geomid_out = np.zeros(1, dtype=np.int32)
        for px, py in corridor_probe_xy:
            ray_total += 1
            pnt = np.array([px, py, 10.0], dtype=np.float64)
            vec = np.array([0.0, 0.0, -1.0], dtype=np.float64)
            dist = mujoco.mj_ray(model, data_probe, pnt, vec, None, 1, -1, geomid_out)
            if dist >= 0.0 and int(geomid_out[0]) == gid:
                ray_hits += 1

    return {
        "nq": int(model.nq),
        "nv": int(model.nv),
        "nu": int(model.nu),
        "ncon_init": int(data.ncon),
        "max_penetration_m": max_penetration_m,
        "terrain_priority": terrain_prio,
        "terrain_friction": terrain_fric,
        "pair_friction_verified": fric_match,
        "corridor_ray_hits_terrain": ray_hits,
        "corridor_ray_probes": ray_total,
        "timestep": float(model.opt.timestep),
        "integrator": int(model.opt.integrator),
    }


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def run_stage3_compile(
    terrain_dir: Path | str,
    out_dir: Path | str,
    robot: str = "go1",
    robot_dir: Path | str | None = None,
    go2_dir: Path | str | None = None,
    policy_path: Path | str | None = None,
    onnx_path: Path | str | None = None,
    cache_dir: Path | str | None = None,
    friction: tuple[float, float, float] = DEFAULT_FRICTION,
    timestep: float | None = None,
    integrator: str = DEFAULT_INTEGRATOR,
    spawn_clearance_m: float | None = None,
    verify: bool = True,
) -> dict[str, Any]:
    """
    Compile binary .hfield assets and portable flat_control_scene.xml / alley_scene.xml
    from Stage 2 outputs, verify physical sanity, and write compile_report.json.
    """
    if robot not in {"go1", "go2"}:
        raise ValueError(f"Unsupported robot {robot!r}; expected 'go1' or 'go2'")

    resolved_timestep = float(
        timestep if timestep is not None else (DEFAULT_TIMESTEP_GO1 if robot == "go1" else DEFAULT_TIMESTEP)
    )
    resolved_clearance = float(
        spawn_clearance_m if spawn_clearance_m is not None else (0.28 if robot == "go1" else 0.32)
    )
    override_robot_dir = robot_dir if robot_dir is not None else go2_dir
    override_policy_path = policy_path if policy_path is not None else onnx_path

    tdir = Path(terrain_dir)
    manifest_path = tdir / "terrain_manifest.json"
    hfield_path = tdir / "hfield.npy"
    walls_path = tdir / "walls.json"
    poses_path = tdir / "leveled_poses.json"
    for req in (manifest_path, hfield_path, walls_path, poses_path):
        if not req.is_file():
            raise FileNotFoundError(f"Missing Stage 2 artifact required for Stage 3: {req}")

    manifest = load_json(manifest_path)
    hfield_size = [float(x) for x in manifest["hfield_size"]]
    hfield_geom_pos = [float(x) for x in manifest["hfield_geom_pos"]]
    if hfield_size[2] <= 0.0:
        raise ValueError(f"Non-positive hfield z_span: {hfield_size[2]}")

    hfield_norm = np.load(hfield_path).astype(np.float32)
    nrow, ncol = int(manifest["nrow"]), int(manifest["ncol"])
    if hfield_norm.shape != (nrow, ncol):
        raise ValueError(f"hfield.npy shape {hfield_norm.shape} disagrees with manifest ({nrow}, {ncol})")

    walls_data = load_json(walls_path)
    walls = list(walls_data.get("walls", []))
    poses_data = load_json(poses_path)
    frames = poses_data.get("frames", [])
    if not frames:
        raise ValueError("leveled_poses.json contains no frames")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if robot == "go1":
        resolved_robot = ensure_go1_assets(go1_dir=override_robot_dir, cache_dir=cache_dir)
        policy_cfg = ensure_go1_policy(policy_path=override_policy_path, cache_dir=cache_dir)
        robot_folder = "unitree_go1"
        robot_xml_name = "go1.xml"
        robot_platform = "unitree_go1"
    else:
        resolved_robot = ensure_go2_assets(go2_dir=override_robot_dir, cache_dir=cache_dir)
        policy_cfg = ensure_go2_policy(onnx_path=override_policy_path, cache_dir=cache_dir)
        robot_folder = "unitree_go2"
        robot_xml_name = "go2.xml"
        robot_platform = "unitree_go2"

    robot_include_rel, meshdir_rel = _package_robot_assets(resolved_robot, robot_folder, robot_xml_name, out)

    alley_hf_bin = write_mujoco_hfield(out / "alley_terrain.hfield", hfield_norm)
    flat_grid = np.full((nrow, ncol), 0.5, dtype=np.float32)
    flat_hf_bin = write_mujoco_hfield(out / "flat_terrain.hfield", flat_grid)

    # Compute spawn pose on the walkable start of the trajectory:
    # pick the lowest-elevation frame in the opening half so we spawn on observed
    # landing/floor rather than an unobserved rear-fill lip behind frame 0.
    valid_frames = [f for f in frames if not f.get("pose_jump", False)] or frames
    opening = valid_frames[: max(1, len(valid_frames) // 2)]
    opening_floors = [
        (
            sample_hfield_height_m(
                hfield_norm,
                hfield_geom_pos,
                hfield_size,
                float(f["c2w_mjcf"][0][3]),
                float(f["c2w_mjcf"][1][3]),
            ),
            idx,
        )
        for idx, f in enumerate(opening)
    ]
    best_floor_z, best_idx = min(opening_floors, key=lambda item: item[0])
    start_idx = next(
        (idx for fz, idx in opening_floors if fz <= best_floor_z + 0.10),
        best_idx,
    )
    start_c2w = np.asarray(opening[start_idx]["c2w_mjcf"], dtype=np.float64)
    spawn_x = float(start_c2w[0, 3])
    spawn_y = float(start_c2w[1, 3])
    # Point along progressive corridor direction (>= 0.75m ahead, fallback 0.35m)
    spawn_yaw = _yaw_from_c2w(start_c2w)
    target_xy: tuple[float, float] | None = None
    for nxt in valid_frames[start_idx + 1 :]:
        nx, ny = float(nxt["c2w_mjcf"][0][3]), float(nxt["c2w_mjcf"][1][3])
        d_xy = float(np.hypot(nx - spawn_x, ny - spawn_y))
        if d_xy >= 0.75:
            target_xy = (nx, ny)
            break
        if target_xy is None and d_xy >= 0.35:
            target_xy = (nx, ny)
    if target_xy is not None:
        spawn_yaw = float(np.arctan2(target_xy[1] - spawn_y, target_xy[0] - spawn_x))
    spawn_quat = _yaw_quat_wxyz(spawn_yaw)
    alley_floor_z = sample_hfield_height_m(hfield_norm, hfield_geom_pos, hfield_size, spawn_x, spawn_y)

    # MuJoCo normalizes constant hfields (all 0.5) to 0.0 on load, so place flat surface at z=0.0
    cx, cy, _ = hfield_geom_pos
    flat_geom_pos = [float(cx), float(cy), 0.0]
    flat_surface_z = 0.0

    # Visual-only path markers along floor beneath valid camera frames
    path_markers: list[list[float]] = []
    marker_probes_xy: list[tuple[float, float]] = []
    for f in valid_frames[:: max(1, len(valid_frames) // 16)]:
        fx, fy = float(f["c2w_mjcf"][0][3]), float(f["c2w_mjcf"][1][3])
        fz = sample_hfield_height_m(hfield_norm, hfield_geom_pos, hfield_size, fx, fy)
        path_markers.append([fx, fy, fz + 0.03])
        marker_probes_xy.append((fx, fy))

    default_joints = [float(x) for x in policy_cfg["default_joint_pos"]]
    flat_xml_path = out / "flat_control_scene.xml"
    alley_xml_path = out / "alley_scene.xml"

    asset_base = (out / meshdir_rel) if meshdir_rel else out
    flat_hf_rel = os.path.relpath(flat_hf_bin, asset_base).replace("\\", "/")
    alley_hf_rel = os.path.relpath(alley_hf_bin, asset_base).replace("\\", "/")

    # First pass XML (without ready keyframe) -> compute collision-free keyframe -> write final XML
    flat_xml_path.write_text(
        _build_scene_xml(
            scene_name=f"{robot}_flat_control",
            go2_include_rel=robot_include_rel,
            meshdir_rel=meshdir_rel,
            hfield_name="flat_hfield",
            hfield_file_rel=flat_hf_rel,
            hfield_geom_name="flat_terrain",
            hfield_geom_pos=flat_geom_pos,
            hfield_size=hfield_size,
            friction=friction,
            timestep=resolved_timestep,
            integrator=integrator,
            walls=[],
            path_markers=[],
        ),
        encoding="utf-8",
    )
    flat_spawn_x = float(cx - 0.65 * hfield_size[0])
    flat_qpos, flat_ctrl, _ = _compute_ready_keyframe(
        flat_xml_path, flat_spawn_x, cy, flat_surface_z, [1.0, 0.0, 0.0, 0.0], default_joints, resolved_clearance
    )
    flat_xml_text = _build_scene_xml(
        scene_name=f"{robot}_flat_control",
        go2_include_rel=robot_include_rel,
        meshdir_rel=meshdir_rel,
        hfield_name="flat_hfield",
        hfield_file_rel=flat_hf_rel,
        hfield_geom_name="flat_terrain",
        hfield_geom_pos=hfield_geom_pos,
        hfield_size=hfield_size,
        friction=friction,
        timestep=resolved_timestep,
        integrator=integrator,
        walls=[],
        path_markers=[],
        key_qpos=flat_qpos,
        key_ctrl=flat_ctrl,
    )
    flat_xml_path.write_text(flat_xml_text, encoding="utf-8")

    alley_xml_path.write_text(
        _build_scene_xml(
            scene_name=f"{robot}_alley",
            go2_include_rel=robot_include_rel,
            meshdir_rel=meshdir_rel,
            hfield_name="alley_hfield",
            hfield_file_rel=alley_hf_rel,
            hfield_geom_name="alley_terrain",
            hfield_geom_pos=flat_geom_pos,
            hfield_size=hfield_size,
            friction=friction,
            timestep=resolved_timestep,
            integrator=integrator,
            walls=walls,
            path_markers=path_markers,
        ),
        encoding="utf-8",
    )
    alley_qpos, alley_ctrl, _ = _compute_ready_keyframe(
        alley_xml_path, spawn_x, spawn_y, alley_floor_z, spawn_quat, default_joints, resolved_clearance
    )
    alley_xml_text = _build_scene_xml(
        scene_name=f"{robot}_alley",
        go2_include_rel=robot_include_rel,
        meshdir_rel=meshdir_rel,
        hfield_name="alley_hfield",
        hfield_file_rel=alley_hf_rel,
        hfield_geom_name="alley_terrain",
        hfield_geom_pos=hfield_geom_pos,
        hfield_size=hfield_size,
        friction=friction,
        timestep=resolved_timestep,
        integrator=integrator,
        walls=walls,
        path_markers=path_markers,
        key_qpos=alley_qpos,
        key_ctrl=alley_ctrl,
    )
    alley_xml_path.write_text(alley_xml_text, encoding="utf-8")

    flat_check = _verify_compiled_scene(flat_xml_path, "flat_terrain", friction) if verify else {}
    alley_check = (
        _verify_compiled_scene(alley_xml_path, "alley_terrain", friction, corridor_probe_xy=marker_probes_xy)
        if verify
        else {}
    )

    h = hashlib.sha256()
    for p in (flat_xml_path, alley_xml_path, flat_hf_bin, alley_hf_bin):
        h.update(p.read_bytes())
    h.update(f"{robot_platform}|{friction}|{resolved_timestep}|{integrator}".encode("utf-8"))
    compile_hash = h.hexdigest()

    report: dict[str, Any] = {
        "mujoco_version": str(mujoco.__version__),
        "robot": robot_platform,
        "terrain_dir": str(tdir.resolve()),
        "stage3_compile_hash": compile_hash,
        "flat_scene_xml": str(flat_xml_path),
        "alley_scene_xml": str(alley_xml_path),
        "alley_hfield_file": str(alley_hf_bin),
        "flat_hfield_file": str(flat_hf_bin),
        "nrow": nrow,
        "ncol": ncol,
        "hfield_geom_pos": hfield_geom_pos,
        "hfield_size": hfield_size,
        "flat_surface_z_m": flat_surface_z,
        "friction": list(friction),
        "timestep": resolved_timestep,
        "integrator": integrator,
        "spawn_pose": {
            "x": spawn_x,
            "y": spawn_y,
            "floor_z": alley_floor_z,
            "yaw_rad": spawn_yaw,
            "qpos_xyz": alley_qpos[:3],
        },
        "num_walls": len(walls),
        "pair_friction_verified": bool(
            flat_check.get("pair_friction_verified", False)
            and alley_check.get("pair_friction_verified", False)
        ),
        "initial_penetration_m": float(
            max(
                flat_check.get("max_penetration_m", 0.0),
                alley_check.get("max_penetration_m", 0.0),
            )
        ),
        "flat_check": flat_check,
        "alley_check": alley_check,
        "policy_config": policy_cfg,
    }
    save_json(out / "compile_report.json", report)

    # Compact training contract per mujoco/references/training-readiness.md
    training_contract = {
        "schema_version": "1.0",
        "readiness": "scene_foundation",
        "model": {
            "alley_scene_rel": alley_xml_path.name,
            "flat_scene_rel": flat_xml_path.name,
            "mujoco_version": str(mujoco.__version__),
            "stage3_compile_hash": compile_hash,
            "robot_source": str(resolved_robot),
        },
        "physics": {
            "units": "meters_kg_seconds_radians",
            "timestep": resolved_timestep,
            "integrator": integrator,
            "terrain_friction": list(friction),
            "terrain_priority": 2,
        },
        "initialization": {
            "keyframe": "ready",
            "alley_qpos": alley_qpos,
            "flat_qpos": flat_qpos,
        },
        "robot": {
            "platform": robot_platform,
            "nq": alley_check.get("nq"),
            "nv": alley_check.get("nv"),
            "nu": alley_check.get("nu"),
            "foot_geoms": ["FR", "FL", "RR", "RL"] if robot == "go1" else ["FL", "FR", "RL", "RR"],
        },
        "action": {
            "status": f"provisional_{policy_cfg.get('actuator_type', 'pd_torque')}_50hz",
            "dim": policy_cfg["action_dim"],
            "action_scale": policy_cfg["action_scale"],
            "step_dt": policy_cfg["step_dt"],
        },
        "observation": {
            "status": f"provisional_{policy_cfg['obs_dim']}d_proprioceptive",
            "dim": policy_cfg["obs_dim"],
        },
        "task": {"status": "unresolved_until_stage4_and_stage5"},
        "validation": {
            "compile_verified": bool(verify),
            "pair_friction_verified": report["pair_friction_verified"],
            "initial_penetration_m": report["initial_penetration_m"],
        },
    }
    save_json(out / "training_contract.json", training_contract)
    return report
