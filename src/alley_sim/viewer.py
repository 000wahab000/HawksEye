"""2-faced MuJoCo viewer: Original MuJoCo UI <-> CS:GO-style noclip WASD spectator."""

from __future__ import annotations

import atexit
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

_GLFW_INITIALIZED = False


@dataclass
class CameraState:
    lookat: np.ndarray
    azimuth: float
    elevation: float
    distance: float


def fly_basis_from_angles(azimuth_deg: float, elevation_deg: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute unit (forward, right, world_up) vectors matching MuJoCo MjvCamera conventions:
    az=0, el=0 looks along +X; az=90, el=0 looks along +Y.
    """
    az = float(np.radians(azimuth_deg))
    el = float(np.radians(elevation_deg))
    cos_el = float(np.cos(el))
    forward = np.array(
        [cos_el * np.cos(az), cos_el * np.sin(az), float(np.sin(el))],
        dtype=np.float64,
    )
    forward /= max(float(np.linalg.norm(forward)), 1e-8)
    right = np.array([float(np.sin(az)), -float(np.cos(az)), 0.0], dtype=np.float64)
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    return forward, right, up


def step_spectator_camera(
    cam: mujoco.MjvCamera,
    dt: float,
    base_speed_mps: float,
    move_fwd: float,
    move_right: float,
    move_up: float,
    boost: bool = False,
    slow: bool = False,
) -> None:
    """Advance MuJoCo free camera lookat position smoothly in CS:GO spectator noclip style."""
    if dt <= 0.0:
        return
    forward, right, up = fly_basis_from_angles(cam.azimuth, cam.elevation)
    delta = forward * move_fwd + right * move_right + up * move_up
    norm = float(np.linalg.norm(delta))
    if norm < 1e-8:
        return
    delta /= norm
    mult = 3.0 if boost else (0.35 if slow else 1.0)
    cam.lookat[:] = cam.lookat + delta * (base_speed_mps * mult * dt)


def native_to_spectator_state(state: CameraState) -> CameraState:
    """Convert an orbit-camera CameraState into a first-person spectator eye state."""
    fwd, _, _ = fly_basis_from_angles(state.azimuth, state.elevation)
    eye = np.asarray(state.lookat, dtype=np.float64) - float(state.distance) * fwd
    spec_dist = 0.05
    return CameraState(
        lookat=eye + spec_dist * fwd,
        azimuth=float(state.azimuth),
        elevation=float(state.elevation),
        distance=spec_dist,
    )


def spectator_to_native_state(state: CameraState, orbit_distance: float = 1.6) -> CameraState:
    """Convert a first-person spectator eye state into a MuJoCo orbit-camera state."""
    fwd, _, _ = fly_basis_from_angles(state.azimuth, state.elevation)
    eye = np.asarray(state.lookat, dtype=np.float64) - float(state.distance) * fwd
    pivot = eye + float(orbit_distance) * fwd
    return CameraState(
        lookat=pivot,
        azimuth=float(state.azimuth),
        elevation=float(state.elevation),
        distance=float(orbit_distance),
    )


def apply_mujoco_toggle(
    opt: mujoco.MjvOption,
    scene: mujoco.MjvScene,
    toggle_id: str,
) -> str | None:
    """
    Toggle MuJoCo visualization overlays/groups cleanly by key label ('1'..'7').
    Returns a short status label if toggled, else None.
    """
    if toggle_id == "1":
        opt.geomgroup[1] = 1 - int(opt.geomgroup[1])
        return f"Walls:{'ON' if opt.geomgroup[1] else 'OFF'}"
    if toggle_id == "2":
        opt.geomgroup[3] = 1 - int(opt.geomgroup[3])
        return f"Colliders:{'ON' if opt.geomgroup[3] else 'OFF'}"
    if toggle_id == "3":
        opt.sitegroup[4] = 1 - int(opt.sitegroup[4])
        return f"Path:{'ON' if opt.sitegroup[4] else 'OFF'}"
    if toggle_id == "4":
        cp = mujoco.mjtVisFlag.mjVIS_CONTACTPOINT
        cf = mujoco.mjtVisFlag.mjVIS_CONTACTFORCE
        new_val = 1 - int(opt.flags[cp])
        opt.flags[cp] = new_val
        opt.flags[cf] = new_val
        return f"Contacts:{'ON' if new_val else 'OFF'}"
    if toggle_id == "5":
        tr = mujoco.mjtVisFlag.mjVIS_TRANSPARENT
        opt.flags[tr] = 1 - int(opt.flags[tr])
        return f"XRay:{'ON' if opt.flags[tr] else 'OFF'}"
    if toggle_id == "6":
        jn = mujoco.mjtVisFlag.mjVIS_JOINT
        cm = mujoco.mjtVisFlag.mjVIS_COM
        new_val = 1 - int(opt.flags[jn])
        opt.flags[jn] = new_val
        opt.flags[cm] = new_val
        return f"Joints/COM:{'ON' if new_val else 'OFF'}"
    if toggle_id == "7":
        wf = mujoco.mjtRndFlag.mjRND_WIREFRAME
        scene.flags[wf] = 1 - int(scene.flags[wf])
        return f"Wireframe:{'ON' if scene.flags[wf] else 'OFF'}"
    return None


def _default_native_state(model: mujoco.MjModel, data: mujoco.MjData) -> CameraState:
    """Initial orbit camera behind & above the robot's pose facing its heading."""
    if model.nq >= 7:
        x, y, z = float(data.qpos[0]), float(data.qpos[1]), float(data.qpos[2])
        qw, qx, qy, qz = [float(v) for v in data.qpos[3:7]]
        yaw = float(np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz)))
        return CameraState(
            lookat=np.array([x, y, z + 0.15], dtype=np.float64),
            azimuth=float(np.degrees(yaw)),
            elevation=-20.0,
            distance=1.8,
        )
    return CameraState(
        lookat=np.array([0.0, 0.0, 0.6], dtype=np.float64),
        azimuth=0.0,
        elevation=-20.0,
        distance=2.2,
    )


def _apply_cam_state(cam: mujoco.MjvCamera, state: CameraState) -> None:
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = state.lookat
    cam.azimuth = float(state.azimuth)
    cam.elevation = float(state.elevation)
    cam.distance = float(state.distance)


def _read_cam_state(cam: mujoco.MjvCamera) -> CameraState:
    return CameraState(
        lookat=cam.lookat.copy(),
        azimuth=float(cam.azimuth),
        elevation=float(cam.elevation),
        distance=float(cam.distance),
    )


def _ensure_glfw() -> Any:
    global _GLFW_INITIALIZED
    import glfw

    if not _GLFW_INITIALIZED:
        if not glfw.init():
            raise RuntimeError("Failed to initialize GLFW")
        atexit.register(glfw.terminate)
        _GLFW_INITIALIZED = True
    return glfw


def _advance_sim(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    sim_accum: float,
    dt: float,
    controller: Any | None,
    ctrl_substep_box: list[int],
    cmd_vel: tuple[float, float, float],
) -> float:
    """Advance physics up to 10 substeps, updating any attached locomotion controller at its control rate."""
    sim_accum += dt
    substeps = 0
    while sim_accum >= model.opt.timestep and substeps < 10:
        if controller is not None:
            if ctrl_substep_box[0] % int(controller.decimation) == 0:
                controller.compute_action(data, cmd_vel)
            controller.apply_control(data)
            ctrl_substep_box[0] += 1
        mujoco.mj_step(model, data)
        sim_accum -= model.opt.timestep
        substeps += 1
    return sim_accum


def load_viewer_controller(
    scene_path: Path | str,
    model: mujoco.MjModel,
    controller_mode: str = "auto",
    policy_path: Path | str | None = None,
    gain_preset: str = "deploy",
) -> Any:
    """Instantiate the matching Stage 3 locomotion controller for a compiled scene XML."""
    from alley_sim.assets import ensure_go1_policy
    from alley_sim.contracts import load_json
    from alley_sim.controller import create_controller

    spath = Path(scene_path)
    report_path = spath.parent / "compile_report.json"
    if report_path.is_file():
        report = load_json(report_path)
        robot = str(report.get("robot", "unitree_go1"))
        policy_cfg = report.get("policy_config", {})
        resolved_policy = (
            Path(policy_path)
            if policy_path is not None
            else (
                Path(policy_cfg["policy_path"])
                if policy_cfg.get("policy_path")
                else (Path(policy_cfg["onnx_path"]) if policy_cfg.get("onnx_path") else None)
            )
        )
        return create_controller(
            model=model,
            robot=robot,
            mode=controller_mode,
            policy_path=resolved_policy,
            gain_preset=gain_preset,
            policy_cfg=policy_cfg,
        )

    policy_cfg = ensure_go1_policy(policy_path=policy_path)
    return create_controller(
        model=model,
        robot="unitree_go1",
        mode=controller_mode,
        policy_path=policy_cfg["policy_path"],
        gain_preset=gain_preset,
        policy_cfg=policy_cfg,
    )


def _run_native_face(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    cam_state: CameraState,
    paused_box: list[bool],
    key_id: int,
    controller: Any | None = None,
    ctrl_substep_box: list[int] | None = None,
    cmd_vel: tuple[float, float, float] = (0.6, 0.0, 0.0),
) -> tuple[str | None, CameraState]:
    """Run Original MuJoCo GUI via launch_passive; pressing [M] switches to CS:GO spectator."""
    import mujoco.viewer

    sub_box = ctrl_substep_box if ctrl_substep_box is not None else [0]
    next_mode: list[str | None] = [None]
    latest_cam = [cam_state]

    def _on_key(keycode: int) -> None:
        if keycode in (ord("M"), ord("m")):
            next_mode[0] = "spectator"
        elif keycode == 32:  # Spacebar
            paused_box[0] = not paused_box[0]

    with mujoco.viewer.launch_passive(model, data, key_callback=_on_key) as viewer:
        with viewer.lock():
            _apply_cam_state(viewer.cam, cam_state)
            walk_lbl = "WALKING" if controller is not None else "STATIC (pass --walk to move)"
            viewer.set_texts([
                (
                    mujoco.mjtFontScale.mjFONTSCALE_150,
                    mujoco.mjtGridPos.mjGRID_TOPLEFT,
                    f"[M] CS:GO Spectator WASD  |  [Space] Pause/Play  |  {walk_lbl}",
                    "",
                )
            ])
        viewer.sync()

        last_t = time.perf_counter()
        sim_accum = 0.0
        while viewer.is_running():
            if next_mode[0] is not None:
                with viewer.lock():
                    latest_cam[0] = _read_cam_state(viewer.cam)
                viewer.close()
                break

            now = time.perf_counter()
            dt = min(now - last_t, 0.05)
            last_t = now

            if not paused_box[0]:
                sim_accum = _advance_sim(model, data, sim_accum, dt, controller, sub_box, cmd_vel)

            with viewer.lock():
                latest_cam[0] = _read_cam_state(viewer.cam)
            viewer.sync()
            time.sleep(0.008)

    # Give C++ Simulate thread a brief moment to release its GLFW window cleanly
    time.sleep(0.12)
    return next_mode[0], latest_cam[0]


def _run_spectator_face(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    cam_state: CameraState,
    paused_box: list[bool],
    key_id: int,
    title: str,
    speed_mps: float,
    sensitivity: float,
    controller: Any | None = None,
    ctrl_substep_box: list[int] | None = None,
    cmd_vel: tuple[float, float, float] = (0.6, 0.0, 0.0),
) -> tuple[str | None, CameraState]:
    """Run CS:GO-style noclip WASD + mouse-look window; pressing [M] switches to Original MuJoCo."""
    sub_box = ctrl_substep_box if ctrl_substep_box is not None else [0]
    glfw = _ensure_glfw()

    window = glfw.create_window(1280, 800, title, None, None)
    if not window:
        raise RuntimeError("Failed to create GLFW spectator window")

    glfw.make_context_current(window)
    glfw.swap_interval(1)

    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    _apply_cam_state(cam, cam_state)

    opt = mujoco.MjvOption()
    mujoco.mjv_defaultOption(opt)
    scene = mujoco.MjvScene(model, maxgeom=10000)
    context = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)

    state: dict[str, Any] = {
        "locked": False,
        "drag": False,
        "show_hud": True,
        "next_mode": None,
        "speed": float(speed_mps),
        "last_x": 0.0,
        "last_y": 0.0,
        "first_mouse": True,
    }

    def _set_cursor_lock(locked: bool) -> None:
        state["locked"] = locked
        state["first_mouse"] = True
        mode = glfw.CURSOR_DISABLED if locked else glfw.CURSOR_NORMAL
        glfw.set_input_mode(window, glfw.CURSOR, mode)

    def _on_mouse_button(win, button, action, mods):
        if button == glfw.MOUSE_BUTTON_LEFT and action == glfw.PRESS:
            if not state["locked"]:
                _set_cursor_lock(True)
        elif button == glfw.MOUSE_BUTTON_RIGHT:
            state["drag"] = action == glfw.PRESS
            x, y = glfw.get_cursor_pos(win)
            state["last_x"], state["last_y"] = x, y

    def _on_cursor_pos(win, xpos, ypos):
        if state["first_mouse"]:
            state["last_x"], state["last_y"] = xpos, ypos
            state["first_mouse"] = False
            return
        dx = float(xpos - float(state["last_x"]))
        dy = float(ypos - float(state["last_y"]))
        state["last_x"], state["last_y"] = xpos, ypos

        if state["locked"] or state["drag"]:
            cam.azimuth = (cam.azimuth - dx * sensitivity) % 360.0
            cam.elevation = float(np.clip(cam.elevation - dy * sensitivity, -89.0, 89.0))

    def _on_scroll(win, xoffset, yoffset):
        cur = float(state["speed"])
        state["speed"] = float(np.clip(cur * (1.18 ** float(yoffset)), 0.3, 18.0))

    toggle_keys = {
        glfw.KEY_1: "1",
        glfw.KEY_2: "2",
        glfw.KEY_3: "3",
        glfw.KEY_4: "4",
        glfw.KEY_5: "5",
        glfw.KEY_6: "6",
        glfw.KEY_7: "7",
    }

    def _on_key(win, k, scancode, action, mods):
        if action != glfw.PRESS:
            return
        if k in toggle_keys:
            apply_mujoco_toggle(opt, scene, toggle_keys[k])
        elif k == glfw.KEY_H:
            state["show_hud"] = not bool(state["show_hud"])
        elif k == glfw.KEY_M:
            state["next_mode"] = "native"
            glfw.set_window_should_close(win, True)
        elif k == glfw.KEY_TAB:
            _set_cursor_lock(not bool(state["locked"]))
        elif k == glfw.KEY_ESCAPE:
            if state["locked"]:
                _set_cursor_lock(False)
            else:
                glfw.set_window_should_close(win, True)
        elif k == glfw.KEY_P:
            paused_box[0] = not paused_box[0]
        elif k == glfw.KEY_R:
            if key_id >= 0:
                mujoco.mj_resetDataKeyframe(model, data, key_id)
            else:
                mujoco.mj_resetData(model, data)
            mujoco.mj_forward(model, data)
            if controller is not None:
                controller.reset()
                sub_box[0] = 0
            _apply_cam_state(cam, native_to_spectator_state(_default_native_state(model, data)))
        elif k == glfw.KEY_F:
            _apply_cam_state(cam, native_to_spectator_state(_default_native_state(model, data)))

    glfw.set_mouse_button_callback(window, _on_mouse_button)
    glfw.set_cursor_pos_callback(window, _on_cursor_pos)
    glfw.set_scroll_callback(window, _on_scroll)
    glfw.set_key_callback(window, _on_key)

    last_t = time.perf_counter()
    sim_accum = 0.0
    try:
        while not glfw.window_should_close(window):
            now = time.perf_counter()
            dt = min(now - last_t, 0.05)
            last_t = now

            fwd = float(glfw.get_key(window, glfw.KEY_W) == glfw.PRESS) - float(
                glfw.get_key(window, glfw.KEY_S) == glfw.PRESS
            )
            rgt = float(glfw.get_key(window, glfw.KEY_D) == glfw.PRESS) - float(
                glfw.get_key(window, glfw.KEY_A) == glfw.PRESS
            )
            up = float(
                glfw.get_key(window, glfw.KEY_SPACE) == glfw.PRESS
                or glfw.get_key(window, glfw.KEY_E) == glfw.PRESS
            ) - float(
                glfw.get_key(window, glfw.KEY_LEFT_CONTROL) == glfw.PRESS
                or glfw.get_key(window, glfw.KEY_C) == glfw.PRESS
                or glfw.get_key(window, glfw.KEY_Q) == glfw.PRESS
            )
            boost = glfw.get_key(window, glfw.KEY_LEFT_SHIFT) == glfw.PRESS
            slow = glfw.get_key(window, glfw.KEY_LEFT_ALT) == glfw.PRESS

            step_spectator_camera(
                cam=cam,
                dt=dt,
                base_speed_mps=float(state["speed"]),
                move_fwd=fwd,
                move_right=rgt,
                move_up=up,
                boost=boost,
                slow=slow,
            )

            if not paused_box[0]:
                sim_accum = _advance_sim(model, data, sim_accum, dt, controller, sub_box, cmd_vel)

            fb_w, fb_h = glfw.get_framebuffer_size(window)
            viewport = mujoco.MjrRect(0, 0, fb_w, fb_h)
            mujoco.mjv_updateScene(model, data, opt, None, cam, mujoco.mjtCatBit.mjCAT_ALL.value, scene)
            mujoco.mjr_render(viewport, scene, context)

            if state["show_hud"]:
                lock_lbl = "LOCKED (Tab/Esc free)" if state["locked"] else "CLICK or TAB to mouse-look"
                sim_lbl = "PAUSED (P play)" if paused_box[0] else "RUNNING (P pause)"
                flags_lbl = (
                    f"[1]Walls:{'ON' if opt.geomgroup[1] else 'OFF'}  "
                    f"[2]Coll:{'ON' if opt.geomgroup[3] else 'OFF'}  "
                    f"[3]Path:{'ON' if opt.sitegroup[4] else 'OFF'}  "
                    f"[4]Contact:{'ON' if opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] else 'OFF'}  "
                    f"[5]XRay:{'ON' if opt.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT] else 'OFF'}  "
                    f"[6]Joints:{'ON' if opt.flags[mujoco.mjtVisFlag.mjVIS_JOINT] else 'OFF'}  "
                    f"[7]Wire:{'ON' if scene.flags[mujoco.mjtRndFlag.mjRND_WIREFRAME] else 'OFF'}"
                )
                walk_lbl = f"Walk:{cmd_vel[0]:.2f}m/s" if controller is not None else "Static(no --walk)"
                hud_top = (
                    f"[M] Original MuJoCo UI  |  Spectator: {lock_lbl}  |  Sim: {sim_lbl}  |  {walk_lbl}\n"
                    f"Speed: {float(state['speed']):.1f} m/s (Scroll | Shift boost | Alt slow)\n"
                    f"{flags_lbl}"
                )
                hud_bot = (
                    "WASD: Fly | Space/E: Up | Ctrl/Q/C: Down | F: Snap Robot | R: Reset | "
                    "H: Hide HUD | M: Original MuJoCo | Esc: Exit"
                )
                mujoco.mjr_overlay(
                    mujoco.mjtFont.mjFONT_NORMAL,
                    mujoco.mjtGridPos.mjGRID_TOPLEFT,
                    viewport,
                    hud_top,
                    "",
                    context,
                )
                mujoco.mjr_overlay(
                    mujoco.mjtFont.mjFONT_NORMAL,
                    mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                    viewport,
                    hud_bot,
                    "",
                    context,
                )

            glfw.swap_buffers(window)
            glfw.poll_events()

        final_cam = _read_cam_state(cam)
    finally:
        glfw.set_input_mode(window, glfw.CURSOR, glfw.CURSOR_NORMAL)
        glfw.destroy_window(window)

    return state["next_mode"], final_cam


def run_dual_viewer(
    scene_path: Path | str,
    key: str = "ready",
    start_mode: str = "native",
    speed_mps: float = 2.5,
    start_paused: bool = True,
    sensitivity: float = 0.14,
    walk: bool = False,
    cmd_vx: float = 0.6,
    controller_mode: str = "auto",
    policy_path: Path | str | None = None,
    gain_preset: str = "deploy",
) -> None:
    """
    Launch a 2-faced MuJoCo viewer that switches seamlessly between:
    - 'native': Original MuJoCo UI (mujoco.viewer.launch_passive)
    - 'spectator': CS:GO-style WASD + mouse-look noclip viewer
    Press [M] in either face to switch to the other while preserving camera pose & sim state.
    When walk=True, attaches the robot locomotion policy so Go1/Go2 walks live in both faces.
    """
    model = mujoco.MjModel.from_xml_path(str(scene_path))
    data = mujoco.MjData(model)

    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, key) if key else -1
    if key_id >= 0:
        mujoco.mj_resetDataKeyframe(model, data, key_id)
    mujoco.mj_forward(model, data)

    controller = (
        load_viewer_controller(
            scene_path=scene_path,
            model=model,
            controller_mode=controller_mode,
            policy_path=policy_path,
            gain_preset=gain_preset,
        )
        if walk
        else None
    )
    if controller is not None:
        controller.reset()
    cmd_vel = (float(cmd_vx), 0.0, 0.0)
    ctrl_substep_box = [0]

    mode: str | None = start_mode
    paused_box = [start_paused]
    native_cam = _default_native_state(model, data)
    spec_cam = native_to_spectator_state(native_cam)
    title = f"HawksEye Spectator - {Path(scene_path).name}"

    while mode is not None:
        if mode == "native":
            next_mode, out_cam = _run_native_face(
                model,
                data,
                native_cam,
                paused_box,
                key_id,
                controller=controller,
                ctrl_substep_box=ctrl_substep_box,
                cmd_vel=cmd_vel,
            )
            native_cam = out_cam
            spec_cam = native_to_spectator_state(out_cam)
            mode = next_mode
        elif mode == "spectator":
            next_mode, out_cam = _run_spectator_face(
                model,
                data,
                spec_cam,
                paused_box,
                key_id,
                title,
                speed_mps,
                sensitivity,
                controller=controller,
                ctrl_substep_box=ctrl_substep_box,
                cmd_vel=cmd_vel,
            )
            spec_cam = out_cam
            native_cam = spectator_to_native_state(out_cam)
            mode = next_mode
        else:
            raise ValueError(f"Unknown viewer mode: {mode!r}")


def run_spectator_viewer(
    scene_path: Path | str,
    key: str = "ready",
    speed_mps: float = 2.5,
    start_paused: bool = True,
    sensitivity: float = 0.14,
) -> None:
    """Entrypoint starting in CS:GO spectator face with [M] toggle to Original MuJoCo."""
    run_dual_viewer(
        scene_path=scene_path,
        key=key,
        start_mode="spectator",
        speed_mps=speed_mps,
        start_paused=start_paused,
        sensitivity=sensitivity,
    )
