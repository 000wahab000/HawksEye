"""Quadruped locomotion controllers: Evolution-1 Unitree Go1 PPO & Unitree Go2 ONNX."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from alley_sim.assets import DEFAULT_GO1_POLICY_SPEC, DEFAULT_GO2_POLICY_SPEC

GO1_JOINT_ORDER = (
    "FR_hip_joint",
    "FR_thigh_joint",
    "FR_calf_joint",
    "FL_hip_joint",
    "FL_thigh_joint",
    "FL_calf_joint",
    "RR_hip_joint",
    "RR_thigh_joint",
    "RR_calf_joint",
    "RL_hip_joint",
    "RL_thigh_joint",
    "RL_calf_joint",
)

GO1_ACTUATOR_ORDER = (
    "FR_hip",
    "FR_thigh",
    "FR_calf",
    "FL_hip",
    "FL_thigh",
    "FL_calf",
    "RR_hip",
    "RR_thigh",
    "RR_calf",
    "RL_hip",
    "RL_thigh",
    "RL_calf",
)

GO2_JOINT_ORDER = (
    "FL_hip_joint",
    "FL_thigh_joint",
    "FL_calf_joint",
    "FR_hip_joint",
    "FR_thigh_joint",
    "FR_calf_joint",
    "RL_hip_joint",
    "RL_thigh_joint",
    "RL_calf_joint",
    "RR_hip_joint",
    "RR_thigh_joint",
    "RR_calf_joint",
)

GO2_ACTUATOR_ORDER = (
    "FL_hip",
    "FL_thigh",
    "FL_calf",
    "FR_hip",
    "FR_thigh",
    "FR_calf",
    "RL_hip",
    "RL_thigh",
    "RL_calf",
    "RR_hip",
    "RR_thigh",
    "RR_calf",
)

DEPLOY_KP = np.array([20.0, 20.0, 40.0] * 4, dtype=np.float64)
DEPLOY_KD = np.array([1.0, 1.0, 2.0] * 4, dtype=np.float64)
ENV_KP = np.full(12, 20.0, dtype=np.float64)
ENV_KD = np.full(12, 1.0, dtype=np.float64)


def quat_rotate_inverse(q_wxyz: np.ndarray, vec: np.ndarray) -> np.ndarray:
    """Rotate a 3D vector from world frame into body frame using quaternion [w, x, y, z]."""
    w, x, y, z = [float(v) for v in q_wxyz]
    qv = np.array([x, y, z], dtype=np.float64)
    v = np.asarray(vec, dtype=np.float64)
    t = 2.0 * np.cross(-qv, v)
    return v + w * t + np.cross(-qv, t)


def tilt_angle_rad(q_wxyz: np.ndarray) -> float:
    """Compute body tilt angle (radians) away from world +Z up."""
    proj_g = quat_rotate_inverse(q_wxyz, np.array([0.0, 0.0, -1.0]))
    # Upright body has proj_g = [0, 0, -1]
    cos_tilt = float(np.clip(-proj_g[2], -1.0, 1.0))
    return float(np.arccos(cos_tilt))


def _swish(x: np.ndarray) -> np.ndarray:
    """Compute SiLU / Swish activation: x * sigmoid(x)."""
    return x / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def _diagonal_trot_action(phase: float, vx: float, fr_first: bool = False) -> np.ndarray:
    """Deterministic open-loop diagonal trot action for offline smoke tests."""
    amp = 0.25 * float(np.clip(abs(vx) / 0.6, 0.0, 1.2))
    s_a = np.sin(phase)
    s_b = np.sin(phase + np.pi)
    leg_a = [0.0, amp * s_a, -1.4 * amp * max(0.0, s_a)]
    leg_b = [0.0, amp * s_b, -1.4 * amp * max(0.0, s_b)]
    if fr_first:
        # FR, FL, RR, RL: (FL, RR) share phase a; (FR, RL) share phase b
        return np.array(leg_b + leg_a + leg_a + leg_b, dtype=np.float64)
    # FL, FR, RL, RR
    return np.array(leg_a + leg_b + leg_b + leg_a, dtype=np.float64)


def resolve_quadruped_indices(
    model: mujoco.MjModel,
    joint_order: tuple[str, ...],
    actuator_order: tuple[str, ...],
    robot_label: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resolve joint qpos addresses, dof addresses, and actuator IDs by ordered name."""
    qpos_adr = []
    dof_adr = []
    act_ids = []

    for jname, aname in zip(joint_order, actuator_order):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if jid < 0:
            raise ValueError(f"Expected {robot_label} joint {jname!r} not found in MJCF model")
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, aname)
        if aid < 0:
            raise ValueError(f"Expected {robot_label} actuator {aname!r} not found in MJCF model")
        qpos_adr.append(int(model.jnt_qposadr[jid]))
        dof_adr.append(int(model.jnt_dofadr[jid]))
        act_ids.append(int(aid))

    return (
        np.asarray(qpos_adr, dtype=np.int32),
        np.asarray(dof_adr, dtype=np.int32),
        np.asarray(act_ids, dtype=np.int32),
    )


def resolve_go1_indices(model: mujoco.MjModel) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resolve Unitree Go1 joint/actuator IDs in FR, FL, RR, RL order."""
    return resolve_quadruped_indices(model, GO1_JOINT_ORDER, GO1_ACTUATOR_ORDER, "Go1")


def resolve_go2_indices(model: mujoco.MjModel) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Resolve Go2 joint qpos addresses, joint dof addresses, and actuator IDs by name.
    Raises ValueError if the loaded MJCF does not match Unitree Go2's 12 actuators/joints.
    """
    return resolve_quadruped_indices(model, GO2_JOINT_ORDER, GO2_ACTUATOR_ORDER, "Go2")


class Go2Controller:
    """
    50 Hz locomotion controller for Unitree Go2 supporting:
    - 'onnx': CPU onnxruntime 45-dim observation -> 12-dim joint target residual
    - 'pd-trot': deterministic sinusoidal trot fallback for offline tests
    - 'zero': zero torque output (for control-gate failure attribution tests)
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        mode: str = "onnx",
        onnx_path: Path | str | None = None,
        gain_preset: str = "deploy",
        kp: np.ndarray | list[float] | None = None,
        kd: np.ndarray | list[float] | None = None,
        action_scale: float = 0.5,
        step_dt: float = 0.02,
        default_joint_pos: np.ndarray | list[float] | None = None,
    ) -> None:
        if mode not in {"onnx", "pd-trot", "zero"}:
            raise ValueError(f"Unsupported controller mode: {mode!r}")

        self.model = model
        self.mode = mode
        self.qpos_adr, self.dof_adr, self.act_ids = resolve_go2_indices(model)
        self.ctrl_low = model.actuator_ctrlrange[self.act_ids, 0].astype(np.float64)
        self.ctrl_high = model.actuator_ctrlrange[self.act_ids, 1].astype(np.float64)

        self.default_joint_pos = np.asarray(
            default_joint_pos if default_joint_pos is not None else DEFAULT_GO2_POLICY_SPEC["default_joint_pos"],
            dtype=np.float64,
        )
        if self.default_joint_pos.shape != (12,):
            raise ValueError(f"default_joint_pos must have shape (12,), got {self.default_joint_pos.shape}")

        if kp is not None:
            self.kp = np.broadcast_to(np.asarray(kp, dtype=np.float64), (12,)).copy()
        elif gain_preset == "deploy":
            self.kp = DEPLOY_KP.copy()
        elif gain_preset == "env":
            self.kp = ENV_KP.copy()
        else:
            raise ValueError(f"Unknown gain_preset: {gain_preset!r}")

        if kd is not None:
            self.kd = np.broadcast_to(np.asarray(kd, dtype=np.float64), (12,)).copy()
        elif gain_preset == "deploy":
            self.kd = DEPLOY_KD.copy()
        else:
            self.kd = ENV_KD.copy()

        self.gain_preset = gain_preset
        self.action_scale = float(action_scale)
        self.step_dt = float(step_dt)
        self.decimation = max(1, int(round(self.step_dt / float(model.opt.timestep))))
        self.control_hz = 1.0 / (self.decimation * float(model.opt.timestep))

        self.last_action = np.zeros(12, dtype=np.float64)
        self.q_target = self.default_joint_pos.copy()
        self._phase = 0.0

        self.onnx_path: str | None = None
        self.onnx_sha256: str | None = None
        self._session = None
        self._input_name = "obs"

        if mode == "onnx":
            if onnx_path is None:
                raise ValueError("onnx_path is required when controller mode='onnx'")
            opath = Path(onnx_path)
            if not opath.is_file():
                raise FileNotFoundError(f"ONNX policy file not found: {opath}")
            import onnxruntime as ort

            self.onnx_path = str(opath.resolve())
            self.onnx_sha256 = hashlib.sha256(opath.read_bytes()).hexdigest()
            self._session = ort.InferenceSession(str(opath), providers=["CPUExecutionProvider"])
            self._input_name = self._session.get_inputs()[0].name

    def reset(self) -> None:
        self.last_action.fill(0.0)
        self.q_target = self.default_joint_pos.copy()
        self._phase = 0.0

    def build_observation(self, data: mujoco.MjData, cmd_vel: tuple[float, float, float]) -> np.ndarray:
        """Construct the 45-dim proprioceptive observation vector matching unitree_rl_mjlab."""
        base_ang_vel = data.qvel[3:6].astype(np.float64)
        proj_gravity = quat_rotate_inverse(data.qpos[3:7], np.array([0.0, 0.0, -1.0]))
        cmd = np.asarray(cmd_vel, dtype=np.float64)
        jpos_rel = data.qpos[self.qpos_adr] - self.default_joint_pos
        jvel_rel = data.qvel[self.dof_adr]
        obs = np.concatenate(
            [base_ang_vel, proj_gravity, cmd, jpos_rel, jvel_rel, self.last_action],
            axis=0,
        ).astype(np.float32)
        if obs.shape != (45,):
            raise ValueError(f"Expected 45-dim observation, got {obs.shape}")
        return obs

    def compute_action(self, data: mujoco.MjData, cmd_vel: tuple[float, float, float]) -> np.ndarray:
        """Update target joint angles at 50 Hz and return raw 12-dim action."""
        if self.mode == "zero":
            self.last_action.fill(0.0)
            self.q_target = self.default_joint_pos.copy()
            return self.last_action.copy()

        if self.mode == "pd-trot":
            self._phase += 2.0 * np.pi * 2.0 * self.step_dt
            act = _diagonal_trot_action(self._phase, float(cmd_vel[0]), fr_first=False)
            self.last_action = act
            self.q_target = self.default_joint_pos + self.action_scale * act
            return act.copy()

        assert self._session is not None
        obs = self.build_observation(data, cmd_vel)[None, :]
        raw_out = self._session.run(None, {self._input_name: obs})[0][0]
        act = np.asarray(raw_out, dtype=np.float64)
        if act.shape != (12,):
            raise ValueError(f"Expected 12-dim action from ONNX, got {act.shape}")
        self.last_action = act
        self.q_target = self.default_joint_pos + self.action_scale * act
        return act.copy()

    def apply_pd_torques(self, data: mujoco.MjData) -> np.ndarray:
        """Compute PD torques at physics substep and clip to MJCF actuator ctrlrange."""
        if self.mode == "zero":
            data.ctrl[self.act_ids] = 0.0
            return np.zeros(12, dtype=np.float64)

        q = data.qpos[self.qpos_adr]
        dq = data.qvel[self.dof_adr]
        tau = self.kp * (self.q_target - q) - self.kd * dq
        tau_clipped = np.clip(tau, self.ctrl_low, self.ctrl_high)
        data.ctrl[self.act_ids] = tau_clipped
        return tau_clipped

    def apply_control(self, data: mujoco.MjData) -> np.ndarray:
        """Apply substep control to MJCF actuators (alias of apply_pd_torques)."""
        return self.apply_pd_torques(data)

    def spec_dict(self, cmd_vx: float) -> dict[str, Any]:
        """Return a serializable controller signature for Stage 4 -> Stage 5 hash binding."""
        return {
            "robot": "unitree_go2",
            "mode": self.mode,
            "onnx_path": self.onnx_path,
            "onnx_sha256": self.onnx_sha256,
            "gain_preset": self.gain_preset,
            "kp": [float(x) for x in self.kp.tolist()],
            "kd": [float(x) for x in self.kd.tolist()],
            "action_scale": self.action_scale,
            "step_dt": self.step_dt,
            "decimation": self.decimation,
            "control_hz": self.control_hz,
            "cmd_vx": float(cmd_vx),
        }


class Go1Controller:
    """
    50 Hz Unitree Go1 locomotion controller imported from Evolution-1 (Brax PPO -> pure NumPy).
    Supports:
    - 'ppo': 48-dim Go1JoystickFlatTerrain normalized swish MLP -> 12-dim position targets
    - 'pd-trot': deterministic sinusoidal trot fallback for offline tests
    - 'zero': zero actuator gain/torque output (AE2 negative gate)
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        mode: str = "ppo",
        policy_path: Path | str | None = None,
        kp: float = float(DEFAULT_GO1_POLICY_SPEC["kp"]),
        kd: float = float(DEFAULT_GO1_POLICY_SPEC["kd"]),
        action_scale: float = float(DEFAULT_GO1_POLICY_SPEC["action_scale"]),
        step_dt: float = float(DEFAULT_GO1_POLICY_SPEC["step_dt"]),
        default_joint_pos: np.ndarray | list[float] | None = None,
    ) -> None:
        if mode not in {"ppo", "pd-trot", "zero"}:
            raise ValueError(f"Unsupported Go1 controller mode: {mode!r}")

        self.model = model
        self.mode = mode
        self.qpos_adr, self.dof_adr, self.act_ids = resolve_go1_indices(model)
        self.ctrl_low = model.actuator_ctrlrange[self.act_ids, 0].astype(np.float64)
        self.ctrl_high = model.actuator_ctrlrange[self.act_ids, 1].astype(np.float64)

        self.default_joint_pos = np.asarray(
            default_joint_pos if default_joint_pos is not None else DEFAULT_GO1_POLICY_SPEC["default_joint_pos"],
            dtype=np.float64,
        )
        if self.default_joint_pos.shape != (12,):
            raise ValueError(f"default_joint_pos must have shape (12,), got {self.default_joint_pos.shape}")

        self.kp = float(kp)
        self.kd = float(kd)
        self.action_scale = float(action_scale)
        self.step_dt = float(step_dt)
        self.decimation = max(1, int(round(self.step_dt / float(model.opt.timestep))))
        self.control_hz = 1.0 / (self.decimation * float(model.opt.timestep))

        if mode == "zero":
            model.actuator_gainprm[self.act_ids, 0] = 0.0
            model.actuator_biasprm[self.act_ids, 1] = 0.0
        else:
            model.actuator_gainprm[self.act_ids, 0] = self.kp
            model.actuator_biasprm[self.act_ids, 1] = -self.kp
            model.dof_damping[self.dof_adr] = self.kd

        self.imu_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "imu")
        self.linvel_slice = self._optional_sensor_slice(model, "local_linvel")
        self.gyro_slice = self._optional_sensor_slice(model, "gyro")

        self.last_action = np.zeros(12, dtype=np.float64)
        self.q_target = self.default_joint_pos.copy()
        self._phase = 0.0

        self.policy_path: str | None = None
        self.policy_sha256: str | None = None
        self._weights: dict[str, np.ndarray] | None = None

        if mode == "ppo":
            if policy_path is None:
                raise ValueError("policy_path is required when Go1 controller mode='ppo'")
            ppath = Path(policy_path)
            if not ppath.is_file():
                raise FileNotFoundError(f"Go1 PPO policy file not found: {ppath}")
            self.policy_path = str(ppath.resolve())
            self.policy_sha256 = hashlib.sha256(ppath.read_bytes()).hexdigest()
            with np.load(ppath) as npz:
                self._weights = {k: np.asarray(npz[k], dtype=np.float32) for k in npz.files}

    @staticmethod
    def _optional_sensor_slice(model: mujoco.MjModel, name: str) -> slice | None:
        sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, name)
        if sid < 0:
            return None
        adr = int(model.sensor_adr[sid])
        dim = int(model.sensor_dim[sid])
        return slice(adr, adr + dim)

    def reset(self) -> None:
        self.last_action.fill(0.0)
        self.q_target = self.default_joint_pos.copy()
        self._phase = 0.0

    def build_observation(self, data: mujoco.MjData, cmd_vel: tuple[float, float, float]) -> np.ndarray:
        """Build 48-D proprioceptive observation matching Evolution-1 Go1JoystickFlatTerrain."""
        if self.imu_site_id >= 0:
            imu_rot = data.site_xmat[self.imu_site_id].reshape(3, 3)
            gravity = imu_rot.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
        else:
            imu_rot = None
            gravity = quat_rotate_inverse(data.qpos[3:7], np.array([0.0, 0.0, -1.0]))

        if self.linvel_slice is not None:
            linvel = data.sensordata[self.linvel_slice]
        elif imu_rot is not None:
            linvel = imu_rot.T @ data.qvel[0:3]
        else:
            linvel = quat_rotate_inverse(data.qpos[3:7], data.qvel[0:3])

        gyro = data.sensordata[self.gyro_slice] if self.gyro_slice is not None else data.qvel[3:6]
        jpos_rel = data.qpos[self.qpos_adr] - self.default_joint_pos
        jvel = data.qvel[self.dof_adr]
        cmd = np.asarray(cmd_vel, dtype=np.float64)
        obs = np.concatenate(
            [linvel, gyro, gravity, jpos_rel, jvel, self.last_action, cmd],
            axis=0,
        ).astype(np.float32)
        if obs.shape != (48,):
            raise ValueError(f"Expected 48-dim Go1 observation, got {obs.shape}")
        return obs

    def compute_action(self, data: mujoco.MjData, cmd_vel: tuple[float, float, float]) -> np.ndarray:
        """Compute 50 Hz Go1 action and update target joint angles."""
        if self.mode == "zero":
            self.last_action.fill(0.0)
            self.q_target = np.zeros(12, dtype=np.float64)
            return self.last_action.copy()

        if self.mode == "pd-trot":
            self._phase += 2.0 * np.pi * 2.0 * self.step_dt
            act = _diagonal_trot_action(self._phase, float(cmd_vel[0]), fr_first=True)
            self.last_action = act
            self.q_target = self.default_joint_pos + self.action_scale * act
            return act.copy()

        assert self._weights is not None
        w = self._weights
        obs = self.build_observation(data, cmd_vel)
        x = (obs - w["obs_mean"]) / np.maximum(w["obs_std"], 1e-8)
        for i in range(3):
            x = _swish(x @ w[f"w{i}"] + w[f"b{i}"])
        out = x @ w["w3"] + w["b3"]
        act = np.tanh(out[:12]).astype(np.float64)
        self.last_action = act
        self.q_target = self.default_joint_pos + self.action_scale * act
        return act.copy()

    def apply_control(self, data: mujoco.MjData) -> np.ndarray:
        """Write clipped position targets (or zero in 'zero' mode) to MJCF actuators."""
        if self.mode == "zero":
            data.ctrl[self.act_ids] = 0.0
            return np.zeros(12, dtype=np.float64)
        ctrl = np.clip(self.q_target, self.ctrl_low, self.ctrl_high)
        data.ctrl[self.act_ids] = ctrl
        return ctrl

    def spec_dict(self, cmd_vx: float) -> dict[str, Any]:
        """Return a serializable controller signature for Stage 4 -> Stage 5 hash binding."""
        return {
            "robot": "unitree_go1",
            "mode": self.mode,
            "policy_path": self.policy_path,
            "policy_sha256": self.policy_sha256,
            "kp": self.kp,
            "kd": self.kd,
            "action_scale": self.action_scale,
            "step_dt": self.step_dt,
            "decimation": self.decimation,
            "control_hz": self.control_hz,
            "cmd_vx": float(cmd_vx),
        }


def create_controller(
    model: mujoco.MjModel,
    robot: str = "unitree_go1",
    mode: str = "auto",
    policy_path: Path | str | None = None,
    gain_preset: str = "deploy",
    policy_cfg: dict[str, Any] | None = None,
) -> Go1Controller | Go2Controller:
    """Instantiate the matching Go1 or Go2 controller from Stage 3 metadata."""
    cfg = policy_cfg or {}
    is_go1 = robot in {"go1", "unitree_go1"}
    if is_go1:
        resolved_mode = "ppo" if mode == "auto" else mode
        return Go1Controller(
            model=model,
            mode=resolved_mode,
            policy_path=policy_path,
            kp=float(cfg.get("kp", DEFAULT_GO1_POLICY_SPEC["kp"])),
            kd=float(cfg.get("kd", DEFAULT_GO1_POLICY_SPEC["kd"])),
            action_scale=float(cfg.get("action_scale", DEFAULT_GO1_POLICY_SPEC["action_scale"])),
            step_dt=float(cfg.get("step_dt", DEFAULT_GO1_POLICY_SPEC["step_dt"])),
            default_joint_pos=cfg.get("default_joint_pos"),
        )

    resolved_mode = "onnx" if mode == "auto" else mode
    return Go2Controller(
        model=model,
        mode=resolved_mode,
        onnx_path=policy_path,
        gain_preset=gain_preset,
        action_scale=float(cfg.get("action_scale", DEFAULT_GO2_POLICY_SPEC["action_scale"])),
        step_dt=float(cfg.get("step_dt", DEFAULT_GO2_POLICY_SPEC["step_dt"])),
        default_joint_pos=cfg.get("default_joint_pos"),
    )
