"""Asset fetcher, local cache, and checksum validator for Unitree Go2 & ONNX policy."""

from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path
from typing import Any

import yaml

from alley_sim.contracts import load_json, save_json

MENAGERIE_RAW_BASE = (
    "https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/main/unitree_go2"
)
GO1_ASSET_FILES = (
    "go1.xml",
    "LICENSE",
    "assets/calf.stl",
    "assets/hip.stl",
    "assets/thigh.stl",
    "assets/thigh_mirror.stl",
    "assets/trunk.stl",
)
GO2_ASSET_FILES = (
    "go2.xml",
    "LICENSE",
    "assets/base_0.obj",
    "assets/base_1.obj",
    "assets/base_2.obj",
    "assets/base_3.obj",
    "assets/base_4.obj",
    "assets/calf_0.obj",
    "assets/calf_1.obj",
    "assets/calf_mirror_0.obj",
    "assets/calf_mirror_1.obj",
    "assets/foot.obj",
    "assets/hip_0.obj",
    "assets/hip_1.obj",
    "assets/thigh_0.obj",
    "assets/thigh_1.obj",
    "assets/thigh_mirror_0.obj",
    "assets/thigh_mirror_1.obj",
)

POLICY_HF_BASE = "https://huggingface.co/diasAiMaster/unitree-go2-velocity-flat/resolve/main"
POLICY_FILES = (
    "policy.onnx",
    "policy.onnx.data",
    "params/deploy.yaml",
    "params/env.yaml",
)

DEFAULT_GO1_POLICY_SPEC: dict[str, Any] = {
    "robot": "unitree_go1",
    "source": "Evolution-1/mjx/go1_ppo_params.pkl",
    "env_name": "Go1JoystickFlatTerrain",
    "obs_dim": 48,
    "action_dim": 12,
    "step_dt": 0.02,
    "sim_dt": 0.004,
    "action_scale": 0.5,
    "kp": 35.0,
    "kd": 0.5,
    "actuator_type": "position",
    "actuator_order": ["FR", "FL", "RR", "RL"],
    "default_joint_pos": [
        0.1, 0.9, -1.8,
        -0.1, 0.9, -1.8,
        0.1, 0.9, -1.8,
        -0.1, 0.9, -1.8,
    ],
}

DEFAULT_GO2_POLICY_SPEC: dict[str, Any] = {
    "repo_id": "diasAiMaster/unitree-go2-velocity-flat",
    "obs_dim": 45,
    "action_dim": 12,
    "step_dt": 0.02,
    "action_scale": 0.5,
    "default_joint_pos": [
        -0.1, 0.9, -1.8,
        0.1, 0.9, -1.8,
        -0.1, 0.9, -1.8,
        0.1, 0.9, -1.8,
    ],
    "stiffness": [20.0, 20.0, 40.0, 20.0, 20.0, 40.0, 20.0, 20.0, 40.0, 20.0, 20.0, 40.0],
    "damping": [1.0, 1.0, 2.0, 1.0, 1.0, 2.0, 1.0, 1.0, 2.0, 1.0, 1.0, 2.0],
    "joint_ids_map": [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8],
}


def repo_assets_dir() -> Path:
    """Return the repository-bundled assets directory."""
    return Path(__file__).resolve().parents[2] / "assets"


def default_cache_dir() -> Path:
    """Return the user-local cache directory for downloaded MuJoCo & policy assets."""
    return Path.home() / ".cache" / "alley_sim"


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _download_file(url: str, dest: Path, timeout_s: float = 60.0) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    req = urllib.request.Request(url, headers={"User-Agent": "alley-sim/0.1"})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp, tmp.open("wb") as out:
        while chunk := resp.read(1 << 16):
            out.write(chunk)
    tmp.replace(dest)
    return dest


def validate_robot_dir(
    robot_dir: Path,
    xml_name: str,
    required_files: tuple[str, ...] = (),
    require_all_files: bool = False,
) -> Path:
    """Verify a robot MJCF directory contains its main XML and optional bundled assets."""
    root = Path(robot_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Robot directory not found: {root}")
    xml_path = root / xml_name
    if not xml_path.is_file():
        raise FileNotFoundError(f"Missing {xml_name} inside {root}")
    if require_all_files:
        for rel in required_files:
            if not (root / rel).is_file():
                raise FileNotFoundError(f"Missing robot asset file: {root / rel}")
    return root


def validate_go1_dir(go1_dir: Path, require_meshes: bool = False) -> Path:
    """Verify a Go1 MJCF directory contains go1.xml (and meshes when required)."""
    return validate_robot_dir(go1_dir, "go1.xml", GO1_ASSET_FILES, require_all_files=require_meshes)


def validate_go2_dir(go2_dir: Path, require_menagerie_meshes: bool = False) -> Path:
    """Verify a Go2 MJCF directory contains go2.xml (and meshes when required)."""
    return validate_robot_dir(go2_dir, "go2.xml", GO2_ASSET_FILES, require_all_files=require_menagerie_meshes)


def ensure_go1_assets(
    go1_dir: Path | str | None = None,
    cache_dir: Path | str | None = None,
) -> Path:
    """
    Resolve a validated Unitree Go1 MJCF directory from an explicit local override
    or the repository-bundled Evolution-1 Go1 asset directory.
    """
    if go1_dir is not None:
        return validate_go1_dir(Path(go1_dir), require_meshes=False)

    bundled = repo_assets_dir() / "unitree_go1"
    if (bundled / "go1.xml").is_file():
        return validate_go1_dir(bundled, require_meshes=True)

    cached = (Path(cache_dir) if cache_dir is not None else default_cache_dir()) / "unitree_go1"
    return validate_go1_dir(cached, require_meshes=True)


def ensure_go1_policy(
    policy_path: Path | str | None = None,
    cache_dir: Path | str | None = None,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    """
    Resolve the Evolution-1 Unitree Go1 PPO NumPy policy (.npz) and metadata.
    """
    if policy_path is not None:
        model_path = Path(policy_path)
    else:
        bundled_dir = repo_assets_dir() / "unitree_go1_policy"
        model_path = bundled_dir / "go1_ppo_params.npz"
        if not model_path.is_file() and cache_dir is not None:
            model_path = Path(cache_dir) / "unitree_go1_policy" / "go1_ppo_params.npz"

    if not model_path.is_file():
        raise FileNotFoundError(f"Go1 PPO policy file not found: {model_path}")

    actual_sha = sha256_file(model_path)
    if expected_sha256 is not None and actual_sha.lower() != expected_sha256.lower():
        raise ValueError(
            f"Policy checksum mismatch for {model_path}: expected {expected_sha256}, got {actual_sha}"
        )

    spec = dict(DEFAULT_GO1_POLICY_SPEC)
    meta_path = model_path.parent / "policy_meta.json"
    if meta_path.is_file():
        spec.update(load_json(meta_path))

    return {
        **spec,
        "policy_format": "brax_ppo_npz",
        "policy_path": str(model_path.resolve()),
        "policy_sha256": actual_sha,
        "onnx_path": None,
        "onnx_sha256": None,
    }


def ensure_go2_assets(
    go2_dir: Path | str | None = None,
    cache_dir: Path | str | None = None,
) -> Path:
    """
    Resolve a validated Unitree Go2 MJCF directory from an explicit local override
    or download/cache official google-deepmind/mujoco_menagerie/unitree_go2 files.
    """
    if go2_dir is not None:
        return validate_go2_dir(Path(go2_dir), require_menagerie_meshes=False)

    root = (Path(cache_dir) if cache_dir is not None else default_cache_dir()) / "mujoco_menagerie" / "unitree_go2"
    missing = [rel for rel in GO2_ASSET_FILES if not (root / rel).is_file()]
    for rel in missing:
        _download_file(f"{MENAGERIE_RAW_BASE}/{rel}", root / rel)
    return validate_go2_dir(root, require_menagerie_meshes=True)


def ensure_go2_policy(
    onnx_path: Path | str | None = None,
    cache_dir: Path | str | None = None,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    """
    Resolve a Go2 ONNX locomotion policy and companion metadata (deploy.yaml/env.yaml).
    Downloads from HuggingFace if no local --onnx-path override is supplied.
    """
    if onnx_path is not None:
        model_path = Path(onnx_path)
        if not model_path.is_file():
            raise FileNotFoundError(f"ONNX policy not found: {model_path}")
        policy_dir = model_path.parent
    else:
        policy_dir = (Path(cache_dir) if cache_dir is not None else default_cache_dir()) / "unitree_go2_policy"
        for rel in POLICY_FILES:
            target = policy_dir / rel
            if not target.is_file():
                _download_file(f"{POLICY_HF_BASE}/{rel}", target)
        model_path = policy_dir / "policy.onnx"

    actual_sha = sha256_file(model_path)
    if expected_sha256 is not None and actual_sha.lower() != expected_sha256.lower():
        raise ValueError(
            f"ONNX checksum mismatch for {model_path}: expected {expected_sha256}, got {actual_sha}"
        )

    data_companion = model_path.with_suffix(".onnx.data")
    data_sha = sha256_file(data_companion) if data_companion.is_file() else None

    spec = dict(DEFAULT_GO2_POLICY_SPEC)
    deploy_yaml = policy_dir / "params" / "deploy.yaml"
    if not deploy_yaml.is_file():
        deploy_yaml = policy_dir / "deploy.yaml"
    if deploy_yaml.is_file():
        parsed = yaml.safe_load(deploy_yaml.read_text(encoding="utf-8")) or {}
        if "step_dt" in parsed:
            spec["step_dt"] = float(parsed["step_dt"])
        if "stiffness" in parsed:
            spec["stiffness"] = [float(x) for x in parsed["stiffness"]]
        if "damping" in parsed:
            spec["damping"] = [float(x) for x in parsed["damping"]]
        if "default_joint_pos" in parsed:
            spec["default_joint_pos"] = [float(x) for x in parsed["default_joint_pos"]]
        if "joint_ids_map" in parsed:
            spec["joint_ids_map"] = [int(x) for x in parsed["joint_ids_map"]]

    config: dict[str, Any] = {
        "onnx_path": str(model_path.resolve()),
        "onnx_sha256": actual_sha,
        "onnx_data_path": str(data_companion.resolve()) if data_companion.is_file() else None,
        "onnx_data_sha256": data_sha,
        "deploy_yaml_path": str(deploy_yaml.resolve()) if deploy_yaml.is_file() else None,
        **spec,
    }
    save_json(policy_dir / "policy_config.json", config)
    return config
