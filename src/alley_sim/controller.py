"""Unitree Go2 45-dim CPU ONNX locomotion controller and PD-trot fallback."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from alley_sim.assets import DEFAULT_GO2_POLICY_SPEC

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


def resolve_go2_indices(model: mujoco.MjModel) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Resolve Go2 joint qpos addresses, joint dof addresses, and actuator IDs by name.
    Raises ValueError if the loaded MJCF does not match Unitree Go2's 12 actuators/joints.
    """
    qpos_adr = []
    dof_adr = []
    act_ids = []

    for jname, aname in zip(GO2_JOINT_ORDER, GO2_ACTUATOR_ORDER):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if jid < 0:
            raise ValueError(f"Expected Go2 joint {jname!r} not found in MJCF model")
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, aname)
        if aid < 0:
            raise ValueError(f"Expected Go2 actuator {aname!r} not found in MJCF model")
        qpos_adr.append(int(model.jnt_qposadr[jid]))
        dof_adr.append(int(model.jnt_dofadr[jid]))
        act_ids.append(int(aid))

    return (
        np.asarray(qpos_adr, dtype=np.int32),
        np.asarray(dof_adr, dtype=np.int32),
        np.asarray(act_ids, dtype=np.int32),
    )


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
            vx = float(cmd_vel[0])
            amp = 0.25 * float(np.clip(abs(vx) / 0.6, 0.0, 1.2))
            self._phase += 2.0 * np.pi * 2.0 * self.step_dt
            s_a = np.sin(self._phase)
            s_b = np.sin(self._phase + np.pi)
            # Diagonal trot pairs: (FL, RR) in phase, (FR, RL) opposite phase
            act = np.array(
                [
                    0.0, amp * s_a, -1.4 * amp * max(0.0, s_a),
                    0.0, amp * s_b, -1.4 * amp * max(0.0, s_b),
                    0.0, amp * s_b, -1.4 * amp * max(0.0, s_b),
                    0.0, amp * s_a, -1.4 * amp * max(0.0, s_a),
                ],
                dtype=np.float64,
            )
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

    def spec_dict(self, cmd_vx: float) -> dict[str, Any]:
        """Return a serializable controller signature for Stage 4 -> Stage 5 hash binding."""
        return {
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
