"""Stage 1a: Keyframe extraction and DA3-patch-aligned resizing from monocular video."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from alley_sim.contracts import save_json


def _round_to_multiple(value: int, mult: int = 14) -> int:
    return max(mult, (int(round(value / mult)) * mult))


def _resize_patch_aligned(frame: np.ndarray, max_short_edge: int, patch_size: int = 14) -> np.ndarray:
    h, w = frame.shape[:2]
    short_edge = min(h, w)
    scale = min(1.0, float(max_short_edge) / float(short_edge))
    new_h = _round_to_multiple(int(round(h * scale)), patch_size)
    new_w = _round_to_multiple(int(round(w * scale)), patch_size)
    if (new_h, new_w) == (h, w):
        return frame
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    return cv2.resize(frame, (new_w, new_h), interpolation=interp)


def _sharpness_score(frame: np.ndarray) -> float:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def extract_keyframes(
    video_path: Path | str,
    out_dir: Path | str,
    target_frames: int = 60,
    max_short_edge: int = 504,
    blur_filter: bool = True,
) -> dict[str, Any]:
    """
    Sample keyframes evenly across a monocular video, optionally picking the
    sharpest frame per temporal window, and resize to multiples of patch size 14.
    """
    vid = Path(video_path)
    if not vid.is_file():
        raise FileNotFoundError(f"Input video not found: {vid}")
    if target_frames < 5:
        raise ValueError(f"target_frames must be >= 5, got {target_frames}")
    if max_short_edge < 28:
        raise ValueError(f"max_short_edge must be >= 28, got {max_short_edge}")

    cap = cv2.VideoCapture(str(vid))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {vid}")

    total = 0
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if not math.isfinite(fps) or fps <= 0:
            fps = 30.0
        while cap.grab():
            total += 1
    finally:
        cap.release()

    if total < 5:
        raise ValueError(f"Video has only {total} readable frames; need at least 5 frames")

    n_pick = min(target_frames, total)
    edges = np.linspace(0, total, n_pick + 1, dtype=int)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    for stale in out_path.glob("frame_*.png"):
        stale.unlink()
    entries: list[dict[str, Any]] = []

    cap = cv2.VideoCapture(str(vid))
    if not cap.isOpened():
        raise RuntimeError(f"Could not reopen video: {vid}")

    try:
        cur_idx = 0
        last_src_idx: int | None = None
        last_small_gray: np.ndarray | None = None
        for out_idx in range(n_pick):
            start = int(edges[out_idx])
            end = max(int(edges[out_idx + 1]), start + 1)

            if blur_filter and (end - start) > 1:
                min_gap = max(1, (end - start) // 3) if (end - start) >= 4 else 1
                best_any: tuple[float, int, float, np.ndarray] | None = None
                best_spaced: tuple[float, int, float, np.ndarray] | None = None
                while cur_idx < end:
                    ok, frame = cap.read()
                    if not ok:
                        raise RuntimeError(f"Unexpected EOF at frame {cur_idx} while sampling {vid}")
                    score = _sharpness_score(frame)
                    ts_cur = cur_idx / fps
                    if best_any is None or score > best_any[0]:
                        best_any = (score, cur_idx, ts_cur, frame)

                    spaced_ok = last_src_idx is None or (cur_idx - last_src_idx) >= min_gap
                    motion_ok = True
                    if last_small_gray is not None and (end - start) >= 4:
                        cur_small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (96, 54))
                        motion_ok = float(np.mean(np.abs(cur_small.astype(np.float32) - last_small_gray))) >= 1.5
                    if spaced_ok and motion_ok and (best_spaced is None or score > best_spaced[0]):
                        best_spaced = (score, cur_idx, ts_cur, frame)
                    cur_idx += 1

                chosen = best_spaced if best_spaced is not None else best_any
                assert chosen is not None
                best_score, src_idx, ts_s, bgr = chosen
            else:
                target_idx = start + (end - start) // 2
                while cur_idx < target_idx:
                    if not cap.grab():
                        raise RuntimeError(f"Unexpected EOF seeking frame {cur_idx} in {vid}")
                    cur_idx += 1
                ok, bgr = cap.read()
                if not ok:
                    raise RuntimeError(f"Unexpected EOF reading frame {cur_idx} in {vid}")
                src_idx = cur_idx
                ts_s = cur_idx / fps
                best_score = _sharpness_score(bgr)
                cur_idx += 1
                while cur_idx < end:
                    if not cap.grab():
                        break
                    cur_idx += 1

            last_src_idx = int(src_idx)
            last_small_gray = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (96, 54)).astype(np.float32)
            resized = _resize_patch_aligned(bgr, max_short_edge=max_short_edge, patch_size=14)
            fname = f"frame_{out_idx:04d}.png"
            out_file = out_path / fname
            if not cv2.imwrite(str(out_file), resized):
                raise OSError(f"Failed to write keyframe image: {out_file}")
            entries.append(
                {
                    "frame_id": out_idx,
                    "filename": fname,
                    "source_frame_idx": int(src_idx),
                    "timestamp_s": round(float(ts_s), 4),
                    "blur_score": round(float(best_score), 3),
                }
            )
    finally:
        cap.release()

    manifest = {
        "source_video": vid.name,
        "total_source_frames": total,
        "num_sampled_frames": len(entries),
        "max_short_edge": max_short_edge,
        "frames": entries,
    }
    save_json(out_path / "frame_index.json", manifest)
    return manifest
