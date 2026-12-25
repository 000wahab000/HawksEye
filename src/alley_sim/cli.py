"""CLI entrypoint for the staged video-to-MuJoCo alley pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence


def _not_implemented(stage_name: str) -> int:
    print(f"{stage_name} is not implemented yet.")
    return 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="alley-sim",
        description="Staged monocular video-to-MuJoCo alley real-to-sim pipeline",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_s1f = sub.add_parser("stage1-frames", help="Sample keyframes from a monocular alley video")
    p_s1f.add_argument("--video", type=Path, required=True, help="Input phone video (.mp4/.mov)")
    p_s1f.add_argument("--out-dir", type=Path, required=True, help="Output directory for sampled frames")
    p_s1f.add_argument("--target-frames", type=int, default=60, help="Target number of keyframes")
    p_s1f.add_argument(
        "--max-short-edge",
        type=int,
        default=504,
        help="Resize so the shortest edge is <= this bound, aligned to patch size 14 (default: 504)",
    )
    p_s1f.add_argument(
        "--blur-filter",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Drop blurry frames using Laplacian variance inside local windows",
    )

    p_s1d = sub.add_parser(
        "stage1-da3",
        help="Run Depth Anything 3 geometry recovery and export portable stage_01_bundle",
    )
    p_s1d.add_argument("--frames-dir", type=Path, required=True, help="Input directory from stage1-frames")
    p_s1d.add_argument("--out-dir", type=Path, required=True, help="Output stage_01_bundle directory")
    p_s1d.add_argument(
        "--backend",
        choices=["da3", "da3-streaming"],
        default="da3",
        help="DA3 execution mode (direct inference or chunked streaming)",
    )
    p_s1d.add_argument(
        "--model-id",
        type=str,
        default="depth-anything/DA3-LARGE-1.1",
        help="HuggingFace model id or local checkpoint path",
    )
    p_s1d.add_argument("--process-res", type=int, default=504, help="DA3 processing resolution")
    p_s1d.add_argument("--chunk-size", type=int, default=16, help="Chunk size for da3-streaming (T4 safe <=16)")
    p_s1d.add_argument("--overlap", type=int, default=8, help="Chunk overlap for da3-streaming")
    p_s1d.add_argument("--point-stride", type=int, default=4, help="Pixel subsampling stride for points.ply")
    p_s1d.add_argument("--zip-out", type=Path, default=None, help="Optional .zip archive path for download")
    p_s1d.add_argument("--da3-repo", type=Path, default=None, help="Optional path to Depth-Anything-3 checkout")

    sub.add_parser("stage2-scale", help="Calibrate global metric scale from one known length")
    sub.add_parser("stage2-terrain", help="Level scene and extract ground hfield + walls")
    sub.add_parser("stage3-compile", help="Compile MuJoCo binary hfield and scene XMLs")
    sub.add_parser("stage4-gate", help="Run Unitree Go2 flat-ground control gate")
    sub.add_parser("stage5-eval", help="Run Unitree Go2 alley traversal and holdout eval")
    sub.add_parser("freeze-pass-marks", help="Freeze baseline metrics into pass_marks.json")
    sub.add_parser("check-pass-marks", help="Check an evaluation report against frozen pass marks")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "stage1-frames":
        from alley_sim.stage1_frames import extract_keyframes

        manifest = extract_keyframes(
            video_path=args.video,
            out_dir=args.out_dir,
            target_frames=args.target_frames,
            max_short_edge=args.max_short_edge,
            blur_filter=args.blur_filter,
        )
        print(f"Extracted {len(manifest['frames'])} keyframes -> {args.out_dir}")
        return 0

    if args.command == "stage1-da3":
        from alley_sim.stage1_remote_da3 import run_stage1_da3

        summary = run_stage1_da3(
            frames_dir=args.frames_dir,
            out_dir=args.out_dir,
            backend=args.backend,
            model_id=args.model_id,
            process_res=args.process_res,
            chunk_size=args.chunk_size,
            overlap=args.overlap,
            point_stride=args.point_stride,
            zip_out=args.zip_out,
            da3_repo=args.da3_repo,
        )
        print(
            f"Exported stage_01_bundle ({summary['num_frames']} frames, {summary['vertex_count']} pts) -> {args.out_dir}"
        )
        return 0

    return _not_implemented(args.command)


if __name__ == "__main__":
    raise SystemExit(main())
