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

    p_s2s = sub.add_parser("stage2-scale", help="Calibrate global metric scale (auto priors or known length)")
    p_s2s.add_argument("--bundle-dir", type=Path, required=True, help="Input stage_01_bundle directory")
    p_s2s.add_argument("--out", type=Path, required=True, help="Output scale_calibration.json path")
    p_s2s.add_argument(
        "--length-m",
        type=float,
        default=None,
        help="Optional known physical length in meters (omit for automatic architectural prior scaling)",
    )
    p_s2s.add_argument("--p1", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"), help="First 3D endpoint")
    p_s2s.add_argument("--p2", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"), help="Second 3D endpoint")
    p_s2s.add_argument("--frame-id", type=int, default=None, help="Frame index for pixel/interactive picking")
    p_s2s.add_argument("--uv1", type=float, nargs=2, default=None, metavar=("U1", "V1"), help="First pixel (u, v)")
    p_s2s.add_argument("--uv2", type=float, nargs=2, default=None, metavar=("U2", "V2"), help="Second pixel (u, v)")
    p_s2s.add_argument("--pick-scale", action="store_true", help="Interactively pick two points on a frame")
    p_s2s.add_argument("--patch-radius", type=int, default=2, help="Median depth patch radius in pixels (default: 2)")

    p_s2t = sub.add_parser("stage2-terrain", help="Level scene and extract ground hfield + walls")
    p_s2t.add_argument("--bundle-dir", type=Path, required=True, help="Input stage_01_bundle directory")
    p_s2t.add_argument("--scale-file", type=Path, required=True, help="Input scale_calibration.json path")
    p_s2t.add_argument("--out-dir", type=Path, required=True, help="Output stage_02_terrain directory")
    p_s2t.add_argument("--grid-res", type=float, default=0.04, help="Hfield grid resolution in meters (default: 0.04)")
    p_s2t.add_argument("--ground-band-m", type=float, default=0.25, help="Vertical floor band in meters (default: 0.25)")
    p_s2t.add_argument(
        "--ceiling-clearance-m",
        type=float,
        default=0.35,
        help="Ceiling strip margin above camera height in meters (default: 0.35)",
    )
    p_s2t.add_argument("--smooth-sigma", type=float, default=0.8, help="Gaussian smooth sigma in grid cells")
    p_s2t.add_argument("--wall-height-m", type=float, default=2.0, help="Fitted boundary wall box height (m)")
    p_s2t.add_argument("--wall-thickness-m", type=float, default=0.15, help="Fitted boundary wall box thickness (m)")
    p_s2t.add_argument(
        "--max-pose-jump-mult",
        type=float,
        default=3.0,
        help="Flag camera pose steps exceeding this multiple of median step",
    )
    p_s2t.add_argument(
        "--level-mode",
        choices=["auto", "camera_up", "ransac_floor"],
        default="auto",
        help="Gravity leveling mode (auto detects staircase vs flat alley)",
    )
    p_s3c = sub.add_parser("stage3-compile", help="Compile MuJoCo binary hfield and scene XMLs")
    p_s3c.add_argument("--terrain-dir", type=Path, required=True, help="Input stage_02_terrain directory")
    p_s3c.add_argument("--out-dir", type=Path, required=True, help="Output stage_03_mjcf directory")
    p_s3c.add_argument("--go2-dir", type=Path, default=None, help="Optional local Unitree Go2 MJCF directory")
    p_s3c.add_argument("--onnx-path", type=Path, default=None, help="Optional local Go2 policy .onnx path")
    p_s3c.add_argument("--cache-dir", type=Path, default=None, help="Optional asset cache directory")
    p_s3c.add_argument(
        "--friction",
        type=float,
        nargs=3,
        default=(0.8, 0.02, 0.01),
        metavar=("SLIDE", "TORSION", "ROLL"),
        help="Explicit terrain and wall friction tuple (default: 0.8 0.02 0.01)",
    )
    p_s3c.add_argument("--timestep", type=float, default=0.005, help="MuJoCo physics timestep (default: 0.005)")
    p_s3c.add_argument("--integrator", type=str, default="implicitfast", help="MuJoCo integrator (default: implicitfast)")
    p_s3c.add_argument(
        "--spawn-clearance-m",
        type=float,
        default=0.32,
        help="Initial robot base height above local floor (m)",
    )
    p_s3c.add_argument(
        "--verify",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Verify compiled scenes with MuJoCo forward kinematics & raycast checks",
    )
    p_view = sub.add_parser("view", help="Open a compiled MuJoCo scene in the interactive 3D viewer")
    p_view.add_argument("--scene", type=Path, required=True, help="Path to alley_scene.xml or flat_control_scene.xml")
    p_view.add_argument("--key", type=str, default="ready", help="Keyframe name to initialize (default: ready)")
    p_view.add_argument(
        "--mode",
        choices=["native", "spectator"],
        default="native",
        help="Starting face: Original MuJoCo UI (default) or CS:GO WASD spectator (press [M] to switch anytime)",
    )
    p_view.add_argument("--speed", type=float, default=2.5, help="Base spectator fly speed in m/s (default: 2.5)")
    p_view.add_argument("--live", action="store_true", help="Start physics running instead of paused")

    p_s4g = sub.add_parser("stage4-gate", help="Run Unitree Go2 flat-ground control gate")
    p_s4g.add_argument("--mjcf-dir", type=Path, required=True, help="Input stage_03_mjcf directory")
    p_s4g.add_argument("--out-dir", type=Path, required=True, help="Output stage_04_flat_gate directory")
    p_s4g.add_argument(
        "--controller-mode",
        choices=["onnx", "pd-trot", "zero"],
        default="onnx",
        help="Locomotion controller mode (default: onnx)",
    )
    p_s4g.add_argument("--onnx-path", type=Path, default=None, help="Optional local policy.onnx override")
    p_s4g.add_argument(
        "--gain-preset",
        choices=["deploy", "env"],
        default="deploy",
        help="PD gain preset (deploy=[20,20,40]/[1,1,2] or env=20/1)",
    )
    p_s4g.add_argument("--cmd-vx", type=float, default=0.6, help="Commanded forward velocity (m/s)")
    p_s4g.add_argument("--duration-s", type=float, default=4.0, help="Rollout duration after settle (s)")
    p_s4g.add_argument("--settle-s", type=float, default=0.2, help="Initial standing settle duration (s)")
    p_s4g.add_argument("--min-base-height-m", type=float, default=0.18, help="Minimum upright base height (m)")
    p_s4g.add_argument("--max-tilt-rad", type=float, default=0.65, help="Maximum body tilt angle (rad)")
    p_s4g.add_argument("--min-dist-m", type=float, default=None, help="Optional minimum forward travel (m)")
    p_s4g.add_argument("--show", action="store_true", help="Show live MuJoCo viewer during gate rollout")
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

    if args.command == "stage2-scale":
        from alley_sim.stage2_scale import run_stage2_scale

        cal = run_stage2_scale(
            bundle_dir=args.bundle_dir,
            out_file=args.out,
            length_m=args.length_m,
            p1=tuple(args.p1) if args.p1 is not None else None,
            p2=tuple(args.p2) if args.p2 is not None else None,
            frame_id=args.frame_id,
            uv1=tuple(args.uv1) if args.uv1 is not None else None,
            uv2=tuple(args.uv2) if args.uv2 is not None else None,
            pick_scale=args.pick_scale,
            patch_radius=args.patch_radius,
        )
        print(
            f"Calibrated scale meters_per_unit={cal.meters_per_unit:.4f} ({cal.source}) -> {args.out}"
        )
        return 0

    if args.command == "stage2-terrain":
        from alley_sim.stage2_terrain import run_stage2_terrain

        manifest = run_stage2_terrain(
            bundle_dir=args.bundle_dir,
            scale_file=args.scale_file,
            out_dir=args.out_dir,
            grid_res=args.grid_res,
            ground_band_m=args.ground_band_m,
            ceiling_clearance_m=args.ceiling_clearance_m,
            smooth_sigma=args.smooth_sigma,
            wall_height_m=args.wall_height_m,
            wall_thickness_m=args.wall_thickness_m,
            max_pose_jump_mult=args.max_pose_jump_mult,
            level_mode=args.level_mode,
        )
        print(
            f"Extracted Stage 2 terrain ({manifest.nrow}x{manifest.ncol}, "
            f"z_span={manifest.hfield_size[2]:.3f}m) -> {args.out_dir}"
        )
        return 0

    if args.command == "stage3-compile":
        from alley_sim.stage3_mjcf import run_stage3_compile

        report = run_stage3_compile(
            terrain_dir=args.terrain_dir,
            out_dir=args.out_dir,
            go2_dir=args.go2_dir,
            onnx_path=args.onnx_path,
            cache_dir=args.cache_dir,
            friction=tuple(args.friction),
            timestep=args.timestep,
            integrator=args.integrator,
            spawn_clearance_m=args.spawn_clearance_m,
            verify=args.verify,
        )
        print(
            f"Compiled Stage 3 MuJoCo scenes ({report['nrow']}x{report['ncol']}, "
            f"walls={report['num_walls']}, hash={report['stage3_compile_hash'][:12]}) -> {args.out_dir}"
        )
        return 0

    if args.command == "view":
        from alley_sim.viewer import run_dual_viewer

        run_dual_viewer(
            scene_path=args.scene,
            key=args.key,
            start_mode=args.mode,
            speed_mps=args.speed,
            start_paused=not args.live,
        )
        return 0

    if args.command == "stage4-gate":
        from alley_sim.stage4_flat_gate import run_stage4_flat_gate

        report = run_stage4_flat_gate(
            mjcf_dir=args.mjcf_dir,
            out_dir=args.out_dir,
            controller_mode=args.controller_mode,
            onnx_path=args.onnx_path,
            gain_preset=args.gain_preset,
            cmd_vx=args.cmd_vx,
            duration_s=args.duration_s,
            settle_s=args.settle_s,
            min_base_height_m=args.min_base_height_m,
            max_tilt_rad_limit=args.max_tilt_rad,
            min_dist_m=args.min_dist_m,
            show=args.show,
        )
        status = "PASSED" if report["passed"] else "FAILED"
        print(
            f"Stage 4 flat gate {status}: dx={report['dx_m']:.3f}m, "
            f"min_h={report['min_base_height_m']:.3f}m, max_tilt={report['max_tilt_rad']:.3f}rad "
            f"-> {args.out_dir}"
        )
        return 0 if report["passed"] else 1

    return _not_implemented(args.command)


if __name__ == "__main__":
    raise SystemExit(main())
