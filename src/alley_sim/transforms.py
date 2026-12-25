"""Right-handed SE(3) and SO(3) coordinate transforms between OpenCV and MuJoCo."""

from __future__ import annotations

import numpy as np

# OpenCV camera/world: +X right, +Y down, +Z forward
# MuJoCo world:        +X forward, +Y left, +Z up
OPENCV_TO_MUJOCO_R = np.array(
    [
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
    ],
    dtype=np.float64,
)


def check_so3_invariant(R: np.ndarray, atol: float = 1e-5) -> np.ndarray:
    """Validate that R is a right-handed 3x3 rotation matrix (det=+1, orthogonal)."""
    R_arr = np.asarray(R, dtype=np.float64)
    if R_arr.shape != (3, 3):
        raise ValueError(f"Expected 3x3 rotation matrix, got shape {R_arr.shape}")
    if not np.all(np.isfinite(R_arr)):
        raise ValueError("Rotation matrix contains non-finite values")

    ortho_err = float(np.max(np.abs(R_arr.T @ R_arr - np.eye(3))))
    if ortho_err > atol:
        raise ValueError(f"Matrix is not orthogonal (max |R^T R - I| = {ortho_err:.3e} > {atol})")

    det = float(np.linalg.det(R_arr))
    if abs(det - 1.0) > atol:
        raise ValueError(f"Rotation matrix must have det=+1, got det={det:.6f}")

    return R_arr


def check_se3_matrix(T: np.ndarray, atol: float = 1e-5) -> np.ndarray:
    """Validate a 4x4 homogeneous rigid transformation matrix in SE(3)."""
    T_arr = np.asarray(T, dtype=np.float64)
    if T_arr.shape != (4, 4):
        raise ValueError(f"Expected 4x4 SE(3) matrix, got shape {T_arr.shape}")
    if not np.all(np.isfinite(T_arr)):
        raise ValueError("SE(3) matrix contains non-finite values")
    check_so3_invariant(T_arr[:3, :3], atol=atol)
    bottom_err = float(np.max(np.abs(T_arr[3, :] - np.array([0.0, 0.0, 0.0, 1.0]))))
    if bottom_err > atol:
        raise ValueError(f"Invalid homogeneous bottom row (max error {bottom_err:.3e})")
    return T_arr


def opencv_to_mujoco_matrix() -> np.ndarray:
    """Return the fixed 4x4 SE(3) change-of-basis from OpenCV to MuJoCo."""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = check_so3_invariant(OPENCV_TO_MUJOCO_R)
    return T


def apply_se3(T: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Transform (N, 3) or (3,) points using a validated 4x4 SE(3) matrix."""
    T_arr = check_se3_matrix(T)
    pts = np.asarray(points, dtype=np.float64)
    single = pts.ndim == 1
    if single:
        pts = pts[None, :]
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"Expected points of shape (N, 3) or (3,), got {pts.shape}")
    out = pts @ T_arr[:3, :3].T + T_arr[:3, 3]
    return out[0] if single else out


def w2c_to_c2w(w2c: np.ndarray, atol: float = 1e-5) -> np.ndarray:
    """Invert a (3, 4) or (4, 4) world-to-camera pose into a 4x4 camera-to-world SE(3) pose."""
    mat = np.asarray(w2c, dtype=np.float64)
    if mat.shape == (3, 4):
        R = check_so3_invariant(mat[:, :3], atol=atol)
        t = mat[:, 3]
    elif mat.shape == (4, 4):
        check_se3_matrix(mat, atol=atol)
        R = mat[:3, :3]
        t = mat[:3, 3]
    else:
        raise ValueError(f"Expected (3, 4) or (4, 4) w2c matrix, got shape {mat.shape}")

    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, :3] = R.T
    c2w[:3, 3] = -R.T @ t
    return c2w
