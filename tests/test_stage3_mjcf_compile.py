import os
from pathlib import Path

import mujoco
import numpy as np
import pytest

from alley_sim.assets import ensure_go2_assets, ensure_go2_policy, sha256_file
from alley_sim.contracts import load_json, save_json
from alley_sim.stage3_mjcf import run_stage3_compile


def _write_synthetic_go2_fixture(go2_dir: Path) -> Path:
    """Create a minimal offline Go2-like quadruped MJCF with 12 actuators and foot priority=1."""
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
      <body name="FL_hip" pos="0.18 0.08 0">
        <joint name="FL_hip_joint" type="hinge" axis="1 0 0" range="-1 1"/>
        <inertial pos="0 0 0" mass="0.5" diaginertia="0.01 0.01 0.01"/>
        <body name="FL_thigh" pos="0 0.05 0">
          <joint name="FL_thigh_joint" type="hinge" axis="0 1 0" range="-1 3"/>
          <inertial pos="0 0 -0.1" mass="0.5" diaginertia="0.01 0.01 0.01"/>
          <body name="FL_calf" pos="0 0 -0.2">
            <joint name="FL_calf_joint" type="hinge" axis="0 1 0" range="-2.7 -0.8"/>
            <inertial pos="0 0 -0.1" mass="0.3" diaginertia="0.01 0.01 0.01"/>
            <geom name="FL" pos="0 0 -0.2" class="foot"/>
          </body>
        </body>
      </body>
      <body name="FR_hip" pos="0.18 -0.08 0">
        <joint name="FR_hip_joint" type="hinge" axis="1 0 0" range="-1 1"/>
        <inertial pos="0 0 0" mass="0.5" diaginertia="0.01 0.01 0.01"/>
        <body name="FR_thigh" pos="0 -0.05 0">
          <joint name="FR_thigh_joint" type="hinge" axis="0 1 0" range="-1 3"/>
          <inertial pos="0 0 -0.1" mass="0.5" diaginertia="0.01 0.01 0.01"/>
          <body name="FR_calf" pos="0 0 -0.2">
            <joint name="FR_calf_joint" type="hinge" axis="0 1 0" range="-2.7 -0.8"/>
            <inertial pos="0 0 -0.1" mass="0.3" diaginertia="0.01 0.01 0.01"/>
            <geom name="FR" pos="0 0 -0.2" class="foot"/>
          </body>
        </body>
      </body>
      <body name="RL_hip" pos="-0.18 0.08 0">
        <joint name="RL_hip_joint" type="hinge" axis="1 0 0" range="-1 1"/>
        <inertial pos="0 0 0" mass="0.5" diaginertia="0.01 0.01 0.01"/>
        <body name="RL_thigh" pos="0 0.05 0">
          <joint name="RL_thigh_joint" type="hinge" axis="0 1 0" range="-1 3"/>
          <inertial pos="0 0 -0.1" mass="0.5" diaginertia="0.01 0.01 0.01"/>
          <body name="RL_calf" pos="0 0 -0.2">
            <joint name="RL_calf_joint" type="hinge" axis="0 1 0" range="-2.7 -0.8"/>
            <inertial pos="0 0 -0.1" mass="0.3" diaginertia="0.01 0.01 0.01"/>
            <geom name="RL" pos="0 0 -0.2" class="foot"/>
          </body>
        </body>
      </body>
      <body name="RR_hip" pos="-0.18 -0.08 0">
        <joint name="RR_hip_joint" type="hinge" axis="1 0 0" range="-1 1"/>
        <inertial pos="0 0 0" mass="0.5" diaginertia="0.01 0.01 0.01"/>
        <body name="RR_thigh" pos="0 -0.05 0">
          <joint name="RR_thigh_joint" type="hinge" axis="0 1 0" range="-1 3"/>
          <inertial pos="0 0 -0.1" mass="0.5" diaginertia="0.01 0.01 0.01"/>
          <body name="RR_calf" pos="0 0 -0.2">
            <joint name="RR_calf_joint" type="hinge" axis="0 1 0" range="-2.7 -0.8"/>
            <inertial pos="0 0 -0.1" mass="0.3" diaginertia="0.01 0.01 0.01"/>
            <geom name="RR" pos="0 0 -0.2" class="foot"/>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="FL_hip" joint="FL_hip_joint" ctrlrange="-23.7 23.7"/>
    <motor name="FL_thigh" joint="FL_thigh_joint" ctrlrange="-23.7 23.7"/>
    <motor name="FL_calf" joint="FL_calf_joint" ctrlrange="-45.43 45.43"/>
    <motor name="FR_hip" joint="FR_hip_joint" ctrlrange="-23.7 23.7"/>
    <motor name="FR_thigh" joint="FR_thigh_joint" ctrlrange="-23.7 23.7"/>
    <motor name="FR_calf" joint="FR_calf_joint" ctrlrange="-45.43 45.43"/>
    <motor name="RL_hip" joint="RL_hip_joint" ctrlrange="-23.7 23.7"/>
    <motor name="RL_thigh" joint="RL_thigh_joint" ctrlrange="-23.7 23.7"/>
    <motor name="RL_calf" joint="RL_calf_joint" ctrlrange="-45.43 45.43"/>
    <motor name="RR_hip" joint="RR_hip_joint" ctrlrange="-23.7 23.7"/>
    <motor name="RR_thigh" joint="RR_thigh_joint" ctrlrange="-23.7 23.7"/>
    <motor name="RR_calf" joint="RR_calf_joint" ctrlrange="-45.43 45.43"/>
  </actuator>
</mujoco>
"""
    (go2_dir / "go2.xml").write_text(xml, encoding="utf-8")
    return go2_dir


def _write_stage2_terrain_fixture(tdir: Path, z_span: float = 0.5) -> Path:
    tdir.mkdir(parents=True, exist_ok=True)
    nrow, ncol = 20, 40
    hfield = np.tile(np.linspace(0.0, 1.0, ncol, dtype=np.float32), (nrow, 1))
    np.save(tdir / "hfield.npy", hfield)
    save_json(
        tdir / "terrain_manifest.json",
        {
            "unit": "meters",
            "meters_per_unit": 1.0,
            "world_mjcf_T_world_stage1": np.eye(4).tolist(),
            "hfield_geom_pos": [1.0, 0.0, 0.0],
            "hfield_size": [1.5, 0.8, z_span, 0.05],
            "nrow": nrow,
            "ncol": ncol,
            "axis_convention": "row=Y,col=X",
        },
    )
    save_json(
        tdir / "walls.json",
        {
            "unit": "meters",
            "walls": [
                {
                    "name": "wall_00_left",
                    "pos": [1.0, 0.65, 1.0],
                    "half_size": [1.5, 0.08, 1.0],
                    "quat": [1.0, 0.0, 0.0, 0.0],
                },
                {
                    "name": "wall_00_right",
                    "pos": [1.0, -0.65, 1.0],
                    "half_size": [1.5, 0.08, 1.0],
                    "quat": [1.0, 0.0, 0.0, 0.0],
                },
            ],
        },
    )
    c2w0 = np.eye(4)
    c2w0[0, 3] = 0.2
    c2w1 = np.eye(4)
    c2w1[0, 3] = 2.0
    save_json(
        tdir / "leveled_poses.json",
        {
            "unit": "meters",
            "frames": [
                {"frame_id": 0, "image_file": "frames/frame_0000.png", "c2w_mjcf": c2w0.tolist(), "pose_jump": False},
                {"frame_id": 1, "image_file": "frames/frame_0001.png", "c2w_mjcf": c2w1.tolist(), "pose_jump": False},
            ],
        },
    )
    return tdir


def test_assets_local_overrides_and_checksum_validation(tmp_path: Path):
    go2_dir = _write_synthetic_go2_fixture(tmp_path / "go2")
    assert ensure_go2_assets(go2_dir=go2_dir) == go2_dir

    bad_dir = tmp_path / "missing_go2"
    bad_dir.mkdir()
    with pytest.raises(FileNotFoundError, match="go2.xml"):
        ensure_go2_assets(go2_dir=bad_dir)

    onnx_file = tmp_path / "policy" / "policy.onnx"
    onnx_file.parent.mkdir(parents=True)
    onnx_file.write_bytes(b"synthetic-onnx-payload")
    good_sha = sha256_file(onnx_file)
    cfg = ensure_go2_policy(onnx_path=onnx_file, expected_sha256=good_sha)
    assert cfg["onnx_sha256"] == good_sha
    assert (onnx_file.parent / "policy_config.json").is_file()

    with pytest.raises(ValueError, match="checksum mismatch"):
        ensure_go2_policy(onnx_path=onnx_file, expected_sha256="0" * 64)


def test_stage3_compile_real_mujoco_and_corridor_clearance(tmp_path: Path):
    go2_dir = _write_synthetic_go2_fixture(tmp_path / "go2")
    onnx_file = tmp_path / "policy" / "policy.onnx"
    onnx_file.parent.mkdir(parents=True)
    onnx_file.write_bytes(b"onnx")
    tdir = _write_stage2_terrain_fixture(tmp_path / "terrain")
    out_dir = tmp_path / "mjcf_out"

    # Use friction < 0.8 to verify priority="2" overrides go2 foot default 0.8
    report = run_stage3_compile(
        terrain_dir=tdir,
        out_dir=out_dir,
        robot="go2",
        go2_dir=go2_dir,
        onnx_path=onnx_file,
        friction=(0.55, 0.02, 0.01),
        timestep=0.005,
        verify=True,
    )
    assert report["pair_friction_verified"] is True
    assert report["initial_penetration_m"] <= 1e-3
    assert report["alley_check"]["corridor_ray_hits_terrain"] == report["alley_check"]["corridor_ray_probes"]
    assert report["flat_check"]["timestep"] == pytest.approx(0.005)
    assert report["alley_check"]["timestep"] == pytest.approx(0.005)
    assert (out_dir / "training_contract.json").is_file()

    # Load from outside out_dir to verify portable relative paths
    prev_cwd = Path.cwd()
    try:
        os.chdir(tmp_path)
        m_alley = mujoco.MjModel.from_xml_path(str(out_dir / "alley_scene.xml"))
        m_flat = mujoco.MjModel.from_xml_path(str(out_dir / "flat_control_scene.xml"))
        assert m_alley.hfield_nrow[0] == m_flat.hfield_nrow[0] == 20
        assert m_alley.hfield_ncol[0] == m_flat.hfield_ncol[0] == 40
        np.testing.assert_allclose(m_alley.hfield_size[0], m_flat.hfield_size[0])
    finally:
        os.chdir(prev_cwd)


def test_stage3_compile_rejects_missing_manifest_and_bad_z_span(tmp_path: Path):
    go2_dir = _write_synthetic_go2_fixture(tmp_path / "go2")
    onnx_file = tmp_path / "policy.onnx"
    onnx_file.write_bytes(b"onnx")

    with pytest.raises(FileNotFoundError, match="Stage 2 artifact"):
        run_stage3_compile(tmp_path / "no_terrain", tmp_path / "out", robot="go2", go2_dir=go2_dir, onnx_path=onnx_file)

    bad_t = _write_stage2_terrain_fixture(tmp_path / "bad_terrain", z_span=0.0)
    with pytest.raises(ValueError, match="z_span"):
        run_stage3_compile(bad_t, tmp_path / "out2", robot="go2", go2_dir=go2_dir, onnx_path=onnx_file)


def test_stage3_compile_bundled_evolution1_go1_assets(tmp_path: Path):
    from alley_sim.assets import ensure_go1_assets, ensure_go1_policy

    go1_dir = ensure_go1_assets()
    policy_cfg = ensure_go1_policy()
    assert (go1_dir / "go1.xml").is_file()
    assert policy_cfg["policy_format"] == "brax_ppo_npz"

    tdir = _write_stage2_terrain_fixture(tmp_path / "terrain")
    out_dir = tmp_path / "go1_mjcf"
    report = run_stage3_compile(terrain_dir=tdir, out_dir=out_dir, robot="go1", verify=True)
    assert report["robot"] == "unitree_go1"
    assert report["timestep"] == pytest.approx(0.004)
    assert report["pair_friction_verified"] is True
    assert report["initial_penetration_m"] <= 1e-3
    assert report["flat_check"]["nu"] == 12
    assert (out_dir / "unitree_go1" / "go1.xml").is_file()
