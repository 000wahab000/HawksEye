import struct
from pathlib import Path

import mujoco
import numpy as np
import pytest

from alley_sim.contracts import load_json, save_json
from alley_sim.controller import Go1Controller, Go2Controller, quat_rotate_inverse, resolve_go2_indices
from alley_sim.stage3_mjcf import run_stage3_compile
from alley_sim.stage4_flat_gate import run_stage4_flat_gate


def _write_synthetic_go2_fixture(go2_dir: Path) -> Path:
    go2_dir.mkdir(parents=True, exist_ok=True)
    xml = """<mujoco model="go2_fixture">
  <default>
    <default class="foot">
      <geom type="sphere" size="0.022" priority="1" condim="6" friction="0.8 0.02 0.01"/>
    </default>
  </default>
  <worldbody>
    <body name="base" pos="0 0 0.35">
      <freejoint/>
      <inertial pos="0 0 0" mass="8.0" diaginertia="0.1 0.1 0.1"/>
      <geom type="box" size="0.18 0.06 0.05" contype="1" conaffinity="1"/>
      <body name="FL_hip" pos="0.18 0.08 0"><joint name="FL_hip_joint" type="hinge" axis="1 0 0" range="-1 1"/><inertial pos="0 0 0" mass="0.5" diaginertia="0.01 0.01 0.01"/><body name="FL_thigh" pos="0 0.05 0"><joint name="FL_thigh_joint" type="hinge" axis="0 1 0" range="-1 3"/><inertial pos="0 0 -0.1" mass="0.5" diaginertia="0.01 0.01 0.01"/><body name="FL_calf" pos="0 0 -0.2"><joint name="FL_calf_joint" type="hinge" axis="0 1 0" range="-2.7 -0.8"/><inertial pos="0 0 -0.1" mass="0.3" diaginertia="0.01 0.01 0.01"/><geom name="FL" pos="0 0 -0.2" class="foot"/></body></body></body>
      <body name="FR_hip" pos="0.18 -0.08 0"><joint name="FR_hip_joint" type="hinge" axis="1 0 0" range="-1 1"/><inertial pos="0 0 0" mass="0.5" diaginertia="0.01 0.01 0.01"/><body name="FR_thigh" pos="0 -0.05 0"><joint name="FR_thigh_joint" type="hinge" axis="0 1 0" range="-1 3"/><inertial pos="0 0 -0.1" mass="0.5" diaginertia="0.01 0.01 0.01"/><body name="FR_calf" pos="0 0 -0.2"><joint name="FR_calf_joint" type="hinge" axis="0 1 0" range="-2.7 -0.8"/><inertial pos="0 0 -0.1" mass="0.3" diaginertia="0.01 0.01 0.01"/><geom name="FR" pos="0 0 -0.2" class="foot"/></body></body></body>
      <body name="RL_hip" pos="-0.18 0.08 0"><joint name="RL_hip_joint" type="hinge" axis="1 0 0" range="-1 1"/><inertial pos="0 0 0" mass="0.5" diaginertia="0.01 0.01 0.01"/><body name="RL_thigh" pos="0 0.05 0"><joint name="RL_thigh_joint" type="hinge" axis="0 1 0" range="-1 3"/><inertial pos="0 0 -0.1" mass="0.5" diaginertia="0.01 0.01 0.01"/><body name="RL_calf" pos="0 0 -0.2"><joint name="RL_calf_joint" type="hinge" axis="0 1 0" range="-2.7 -0.8"/><inertial pos="0 0 -0.1" mass="0.3" diaginertia="0.01 0.01 0.01"/><geom name="RL" pos="0 0 -0.2" class="foot"/></body></body></body>
      <body name="RR_hip" pos="-0.18 -0.08 0"><joint name="RR_hip_joint" type="hinge" axis="1 0 0" range="-1 1"/><inertial pos="0 0 0" mass="0.5" diaginertia="0.01 0.01 0.01"/><body name="RR_thigh" pos="0 -0.05 0"><joint name="RR_thigh_joint" type="hinge" axis="0 1 0" range="-1 3"/><inertial pos="0 0 -0.1" mass="0.5" diaginertia="0.01 0.01 0.01"/><body name="RR_calf" pos="0 0 -0.2"><joint name="RR_calf_joint" type="hinge" axis="0 1 0" range="-2.7 -0.8"/><inertial pos="0 0 -0.1" mass="0.3" diaginertia="0.01 0.01 0.01"/><geom name="RR" pos="0 0 -0.2" class="foot"/></body></body></body>
    </body>
  </worldbody>
  <actuator>
    <motor name="FL_hip" joint="FL_hip_joint" ctrlrange="-23.7 23.7"/><motor name="FL_thigh" joint="FL_thigh_joint" ctrlrange="-23.7 23.7"/><motor name="FL_calf" joint="FL_calf_joint" ctrlrange="-45.43 45.43"/>
    <motor name="FR_hip" joint="FR_hip_joint" ctrlrange="-23.7 23.7"/><motor name="FR_thigh" joint="FR_thigh_joint" ctrlrange="-23.7 23.7"/><motor name="FR_calf" joint="FR_calf_joint" ctrlrange="-45.43 45.43"/>
    <motor name="RL_hip" joint="RL_hip_joint" ctrlrange="-23.7 23.7"/><motor name="RL_thigh" joint="RL_thigh_joint" ctrlrange="-23.7 23.7"/><motor name="RL_calf" joint="RL_calf_joint" ctrlrange="-45.43 45.43"/>
    <motor name="RR_hip" joint="RR_hip_joint" ctrlrange="-23.7 23.7"/><motor name="RR_thigh" joint="RR_thigh_joint" ctrlrange="-23.7 23.7"/><motor name="RR_calf" joint="RR_calf_joint" ctrlrange="-45.43 45.43"/>
  </actuator>
</mujoco>
"""
    (go2_dir / "go2.xml").write_text(xml, encoding="utf-8")
    return go2_dir


def _write_stage2_terrain_fixture(tdir: Path) -> Path:
    tdir.mkdir(parents=True, exist_ok=True)
    nrow, ncol = 16, 24
    np.save(tdir / "hfield.npy", np.full((nrow, ncol), 0.5, dtype=np.float32))
    save_json(tdir / "terrain_manifest.json", {"unit": "meters", "meters_per_unit": 1.0, "world_mjcf_T_world_stage1": np.eye(4).tolist(), "hfield_geom_pos": [0.0, 0.0, 0.0], "hfield_size": [2.0, 1.0, 0.5, 0.05], "nrow": nrow, "ncol": ncol, "axis_convention": "row=Y,col=X"})
    save_json(tdir / "walls.json", {"unit": "meters", "walls": []})
    save_json(tdir / "leveled_poses.json", {"unit": "meters", "frames": [{"frame_id": 0, "image_file": "frames/frame_0000.png", "c2w_mjcf": np.eye(4).tolist(), "pose_jump": False}]})
    return tdir


def _varint(n: int) -> bytes:
    out = bytearray()
    while n >= 0x80:
        out.append((n & 0x7F) | 0x80)
        n >>= 7
    out.append(n)
    return bytes(out)


def _ld(field_no: int, payload: bytes) -> bytes:
    return _varint((field_no << 3) | 2) + _varint(len(payload)) + payload


def _vi(field_no: int, val: int) -> bytes:
    return _varint((field_no << 3) | 0) + _varint(val)


def _write_minimal_matmul_onnx(path: Path, weight_45x12: np.ndarray) -> Path:
    """Build a valid minimal ONNX opset-13 MatMul model ([1, 45] -> [1, 12]) with zero extra deps."""
    assert weight_45x12.shape == (45, 12)
    w_raw = weight_45x12.astype("<f4").tobytes(order="C")

    def _tensor_type(dims: list[int]) -> bytes:
        dim_msgs = b"".join(_ld(1, _vi(1, d)) for d in dims)
        shape_msg = _ld(2, dim_msgs)
        tt = _vi(1, 1) + shape_msg  # elem_type = FLOAT(1)
        return _ld(1, tt)

    def _value_info(name: str, dims: list[int]) -> bytes:
        return _ld(1, name.encode()) + _ld(2, _tensor_type(dims))

    # TensorProto initializer: dims=[45, 12], data_type=1 (FLOAT), name="W", raw_data
    init_w = (
        _vi(1, 45)
        + _vi(1, 12)
        + _vi(2, 1)
        + _ld(8, b"W")
        + _ld(9, w_raw)
    )
    node = (
        _ld(1, b"obs")
        + _ld(1, b"W")
        + _ld(2, b"actions")
        + _ld(4, b"MatMul")
    )
    graph = (
        _ld(1, node)
        + _ld(2, b"go2_test_graph")
        + _ld(5, init_w)
        + _ld(11, _value_info("obs", [1, 45]))
        + _ld(12, _value_info("actions", [1, 12]))
    )
    opset = _ld(1, b"") + _vi(2, 13)
    model_bytes = _vi(1, 7) + _ld(7, graph) + _ld(8, opset)  # ir_version=7
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(model_bytes)
    return path


def test_go2_controller_45d_obs_scaling_and_torque_clipping(tmp_path: Path):
    go2_dir = _write_synthetic_go2_fixture(tmp_path / "go2")
    model = mujoco.MjModel.from_xml_path(str(go2_dir / "go2.xml"))
    data = mujoco.MjData(model)

    # Weight maps cmd_vx (obs[6]) -> 2.0 * act[0] and clips torques to ctrlrange
    W = np.zeros((45, 12), dtype=np.float32)
    W[6, 0] = 2.0   # cmd_vx -> FL_hip action
    W[9, 1] = 10.0  # jpos_rel[0] -> FL_thigh action
    onnx_path = _write_minimal_matmul_onnx(tmp_path / "tiny.onnx", W)

    ctrl = Go2Controller(model=model, mode="onnx", onnx_path=onnx_path, gain_preset="deploy")
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qvel[3:6] = [0.1, -0.2, 0.3]
    data.qpos[ctrl.qpos_adr] = ctrl.default_joint_pos.copy()
    data.qpos[ctrl.qpos_adr[0]] += 0.25  # +0.25 rad offset on FL_hip -> obs[9] = 0.25
    data.qvel[ctrl.dof_adr] = np.arange(12, dtype=np.float64) * 0.1

    obs = ctrl.build_observation(data, cmd_vel=(0.5, -0.1, 0.2))
    assert obs.shape == (45,)
    np.testing.assert_allclose(obs[0:3], [0.1, -0.2, 0.3], atol=1e-5)
    np.testing.assert_allclose(obs[3:6], [0.0, 0.0, -1.0], atol=1e-5)
    np.testing.assert_allclose(obs[6:9], [0.5, -0.1, 0.2], atol=1e-5)
    assert obs[9] == pytest.approx(0.25, abs=1e-5)
    np.testing.assert_allclose(obs[21:33], np.arange(12) * 0.1, atol=1e-5)
    np.testing.assert_allclose(obs[33:45], np.zeros(12), atol=1e-5)

    act = ctrl.compute_action(data, cmd_vel=(0.5, 0.0, 0.0))
    assert act[0] == pytest.approx(1.0, abs=1e-5)
    assert act[1] == pytest.approx(2.5, abs=1e-5)
    assert ctrl.q_target[0] == pytest.approx(ctrl.default_joint_pos[0] + 0.5 * 1.0, abs=1e-5)

    # Force huge target error -> PD torque must clip cleanly to ctrlrange
    ctrl.q_target[2] = 100.0
    tau = ctrl.apply_pd_torques(data)
    assert tau[2] == pytest.approx(model.actuator_ctrlrange[ctrl.act_ids[2], 1])

    # Quat helper sanity: 90 deg roll maps world -Z to +Y in body frame
    pg = quat_rotate_inverse(np.array([np.cos(np.pi / 4), np.sin(np.pi / 4), 0.0, 0.0]), np.array([0.0, 0.0, -1.0]))
    np.testing.assert_allclose(pg, [0.0, -1.0, 0.0], atol=1e-6)


def test_resolve_go2_indices_rejects_unexpected_mjcf():
    bad_model = mujoco.MjModel.from_xml_string(
        "<mujoco><worldbody><body name='b'><joint name='j1' type='hinge'/><geom type='sphere' size='0.1'/></body></worldbody>"
        "<actuator><motor name='m1' joint='j1'/></actuator></mujoco>"
    )
    with pytest.raises(ValueError, match="FL_hip_joint"):
        resolve_go2_indices(bad_model)


def test_stage4_flat_gate_pass_and_zero_controller_fail_ae2(tmp_path: Path):
    go2_dir = _write_synthetic_go2_fixture(tmp_path / "go2")
    onnx_file = _write_minimal_matmul_onnx(tmp_path / "policy" / "policy.onnx", np.zeros((45, 12), dtype=np.float32))
    tdir = _write_stage2_terrain_fixture(tmp_path / "terrain")
    s3_dir = tmp_path / "stage3"
    compile_rep = run_stage3_compile(tdir, s3_dir, robot="go2", go2_dir=go2_dir, onnx_path=onnx_file, verify=True)

    # AE2 negative case: zeroed torques cause Go2 to collapse and fail the flat-ground gate
    fail_dir = tmp_path / "gate_zero"
    rep_zero = run_stage4_flat_gate(
        mjcf_dir=s3_dir,
        out_dir=fail_dir,
        controller_mode="zero",
        cmd_vx=0.5,
        duration_s=1.0,
        settle_s=0.1,
    )
    assert rep_zero["passed"] is False
    assert rep_zero["stage3_compile_hash"] == compile_rep["stage3_compile_hash"]

    # Healthy standing/trot controller stays finite and stamps report cleanly
    ok_dir = tmp_path / "gate_trot"
    rep_trot = run_stage4_flat_gate(
        mjcf_dir=s3_dir,
        out_dir=ok_dir,
        controller_mode="pd-trot",
        cmd_vx=0.0,
        duration_s=0.6,
        settle_s=0.1,
    )
    assert rep_trot["finite_ok"] is True
    assert rep_trot["passed"] is True
    loaded = load_json(ok_dir / "flat_gate_report.json")
    assert loaded["controller_spec"]["mode"] == "pd-trot"


def test_go1_controller_48d_obs_and_bundled_ppo_gate(tmp_path: Path):
    from alley_sim.assets import ensure_go1_assets, ensure_go1_policy

    go1_dir = ensure_go1_assets()
    policy_cfg = ensure_go1_policy()
    model = mujoco.MjModel.from_xml_path(str(go1_dir / "go1.xml"))
    data = mujoco.MjData(model)
    ctrl = Go1Controller(model=model, mode="ppo", policy_path=policy_cfg["policy_path"])
    data.qpos[7 : 7 + 12] = ctrl.default_joint_pos
    mujoco.mj_forward(model, data)

    obs = ctrl.build_observation(data, cmd_vel=(0.8, 0.0, 0.0))
    assert obs.shape == (48,)
    np.testing.assert_allclose(obs[6:9], [0.0, 0.0, -1.0], atol=1e-4)
    np.testing.assert_allclose(obs[45:48], [0.8, 0.0, 0.0], atol=1e-5)

    act = ctrl.compute_action(data, cmd_vel=(0.8, 0.0, 0.0))
    assert act.shape == (12,)
    assert np.all(np.isfinite(act))
    assert np.all(np.abs(act) <= 1.0)

    tdir = _write_stage2_terrain_fixture(tmp_path / "terrain_go1")
    s3_dir = tmp_path / "stage3_go1"
    run_stage3_compile(tdir, s3_dir, robot="go1", verify=True)

    rep_go1 = run_stage4_flat_gate(
        mjcf_dir=s3_dir,
        out_dir=tmp_path / "gate_go1",
        controller_mode="auto",
        cmd_vx=0.6,
        duration_s=2.0,
        settle_s=0.1,
    )
    assert rep_go1["controller_spec"]["robot"] == "unitree_go1"
    assert rep_go1["controller_spec"]["mode"] == "ppo"
    assert rep_go1["passed"] is True
    assert rep_go1["dx_m"] >= 0.40

    rep_zero = run_stage4_flat_gate(
        mjcf_dir=s3_dir,
        out_dir=tmp_path / "gate_go1_zero",
        controller_mode="zero",
        cmd_vx=0.6,
        duration_s=1.0,
        settle_s=0.1,
    )
    assert rep_zero["passed"] is False
