# HawksEye

HawksEye turns a single phone video of a corridor, alley, or staircase into a MuJoCo simulation scene and walks a Unitree quadruped through it.

Depth Anything 3 recovers depth and camera poses from the video. HawksEye then scales the reconstruction to meters, levels it, builds a ground heightfield with boundary walls, and tests a pretrained walking policy on that terrain. Each stage writes its output to disk, so you can inspect a result, change a setting, and rerun from that stage onward.

![A phone video frame of a staircase, its estimated depth map, and the reconstructed MuJoCo scene with a Unitree Go1](docs/images/overview.jpg)

[Watch an earlier demo with the Go2](https://x.com/WahabShaikh101/status/2136495424689324266) or open the [demo clip in this repository](video/edited.mp4).

## Quick start

The repository includes a reconstruction bundle, the Unitree Go1 model, and its walking policy, so every step after reconstruction runs on a CPU.

You need Git and [uv](https://docs.astral.sh/uv/). HawksEye supports Python 3.11 to 3.13 and uses 3.12 by default.

```bash
git clone https://github.com/000wahab000/HawksEye.git
cd HawksEye
uv sync --frozen --extra dev
```

Build the included scene and evaluate it:

```bash
uv run --frozen alley-sim stage2-scale --bundle-dir data/stage_01_bundle --out artifacts/alley_run_01/stage_02_terrain/scale_calibration.json
uv run --frozen alley-sim stage2-terrain --bundle-dir data/stage_01_bundle --scale-file artifacts/alley_run_01/stage_02_terrain/scale_calibration.json --out-dir artifacts/alley_run_01/stage_02_terrain
uv run --frozen alley-sim stage3-compile --terrain-dir artifacts/alley_run_01/stage_02_terrain --out-dir artifacts/alley_run_01/stage_03_mjcf
uv run --frozen alley-sim stage4-gate --mjcf-dir artifacts/alley_run_01/stage_03_mjcf --out-dir artifacts/alley_run_01/stage_04_flat_gate
uv run --frozen alley-sim stage5-eval --mjcf-dir artifacts/alley_run_01/stage_03_mjcf --out-dir artifacts/alley_run_01/stage_05_eval
```

Then watch the robot walk:

```bash
uv run --frozen alley-sim view --scene artifacts/alley_run_01/stage_03_mjcf/alley_scene.xml --walk
```

Keep the layout shown above. `stage5-eval` reads `scale_calibration.json` from inside the terrain directory, and by default it looks for the Stage 4 report in a sibling `stage_04_flat_gate` directory.

## How it works

```mermaid
flowchart LR
    A["Phone video"] --> B["1. Reconstruct<br/>Depth Anything 3 on GPU"]
    B --> C["2. Scale and<br/>build terrain"]
    C --> D["3. Compile<br/>MuJoCo scenes"]
    D --> E["4. Flat-ground<br/>check"]
    E -->|pass| F["5. Evaluate on<br/>reconstructed terrain"]
```

| Stage | Command | What it does | Main output |
| --- | --- | --- | --- |
| 1 | `stage1-frames` | Splits the video into equal time windows, keeps the sharpest frame in each, and resizes it. | Frames and `frame_index.json` |
| 1 | `stage1-da3` | Runs Depth Anything 3 (`DA3-LARGE-1.1` by default) and merges the depth maps into a colored point cloud. | `poses.json`, `depth/`, `points.ply` |
| 2 | `stage2-scale` | Converts the reconstruction's arbitrary units to meters, automatically or from one known length. | `scale_calibration.json` |
| 2 | `stage2-terrain` | Aligns the scene with +Z up, removes the ceiling, and builds a smoothed heightfield and box walls along the camera path. | `hfield.npy`, `walls.json`, `diagnostics/` |
| 3 | `stage3-compile` | Builds the reconstructed scene and a flat control scene with the same physics settings, and places the robot. | `alley_scene.xml`, `flat_control_scene.xml` |
| 4 | `stage4-gate` | Checks that the robot walks upright on flat ground. | `flat_gate_report.json` |
| 5 | `stage5-eval` | Runs the same controller on the reconstructed terrain and records movement, stability, contacts, and geometry metrics. | `baseline_report.json` |

Run `uv run --frozen alley-sim <command> --help` to list a command's options.

## Use your own video

Reconstruction runs on a GPU. The notebook is set up for a Tesla T4, such as the one available in Google Colab.

1. Open [`notebooks/stage1_remote_gpu.ipynb`](notebooks/stage1_remote_gpu.ipynb) in [Google Colab](https://colab.research.google.com/github/000wahab000/HawksEye/blob/main/notebooks/stage1_remote_gpu.ipynb) and select a T4 GPU runtime.
2. Upload your `.mp4` or `.mov` file to `/content` and set `VIDEO_NAME` in the second code cell to its filename. Leave the default to use the included sample video.
3. Run all cells. The notebook installs Depth Anything 3, clones this repository, samples 48 frames, and writes `artifacts/alley_run_01/stage_01_bundle.zip`. Check that the printed `Using video:` path is the file you intended.
4. Download the zip and extract it locally:

   ```bash
   uv run --frozen python -m zipfile -e stage_01_bundle.zip artifacts/my_video/stage_01_bundle
   ```

5. Rerun the quick start commands with `data/stage_01_bundle` replaced by `artifacts/my_video/stage_01_bundle` and `artifacts/alley_run_01` replaced by `artifacts/my_video`.

On Kaggle, turn on internet access and put the video in the notebook's working directory. If you have a local CUDA GPU with PyTorch and Depth Anything 3 installed in the same environment, you can run `stage1-frames` and `stage1-da3` directly. `uv sync` does not install either dependency.

Walk through the space while recording, because the terrain and walls are built along the camera path. Turn slowly at corners to reduce pose jumps. Before compiling, look at the plots in `stage_02_terrain/diagnostics/` to confirm the floor and walls look right.

## Set the scale

By default, `stage2-scale` estimates scale by combining whichever of these assumptions it can measure in the reconstruction:

| Assumption | Value |
| --- | --- |
| Handheld camera height | 1.15 m |
| Corridor width | 1.80 m |
| Staircase width | 0.95 m |
| Stair riser height | 0.165 m |

If you know a real distance in the scene, calibrate with that measurement. This command opens the first frame so you can click the two ends of that distance:

```bash
uv run --frozen alley-sim stage2-scale --bundle-dir artifacts/my_video/stage_01_bundle --out artifacts/my_video/stage_02_terrain/scale_calibration.json --length-m 1.0 --frame-id 0 --pick-scale
```

Replace `1.0` with the measured length in meters. You can also pass pixel coordinates with `--uv1 U V --uv2 U V`, or 3D points from `points.ply` with `--p1 X Y Z --p2 X Y Z`. Rerun every later stage after changing the scale.

## Robots

| | Unitree Go1 (default) | Unitree Go2 |
| --- | --- | --- |
| Select with | `--robot go1` | `--robot go2` |
| Model and policy | Included in `assets/` | Downloaded on first use to `~/.cache/alley_sim` |
| Controller | `ppo`, Brax PPO weights run in NumPy | `onnx`, run with ONNX Runtime |
| Observations | 48 | 45 |
| Physics timestep | 0.004 s | 0.005 s |

Both policies run at 50 Hz and use only the robot's own body state. To use the Go2, add `--robot go2` to `stage3-compile`. Stages 4 and 5 and the viewer pick up the robot from the compiled scene. Use `--robot-dir` and `--policy-path` on `stage3-compile` to supply your own files.

## Viewer

`view` opens the standard MuJoCo viewer, paused. Add `--walk` to run the walking policy, `--cmd-vx` to change its speed (default 0.6 m/s), or `--live` to run physics without a controller. Press `M` to switch between the MuJoCo viewer and a free-flying spectator camera, or start in spectator mode with `--mode spectator`. In the MuJoCo viewer, `Space` pauses and resumes.

<details>
<summary>Spectator controls</summary>

| Input | Action |
| --- | --- |
| `W` `A` `S` `D` | Move |
| `Space` or `E` | Move up |
| `Ctrl`, `C`, or `Q` | Move down |
| `Shift` / `Alt` | Move faster / slower |
| Scroll wheel | Adjust base speed |
| Left click or `Tab` | Lock the mouse for looking around |
| Right drag | Look around without locking |
| `Esc` | Release the mouse, or exit if it is already free |
| `P` | Pause or resume |
| `R` | Reset the simulation and camera |
| `F` | Snap the camera back to the robot |
| `1` to `7` | Toggle walls, colliders, camera path, contacts, transparency, joints and center of mass, wireframe |
| `H` | Hide or show the overlay |

</details>

## Evaluation

`stage4-gate` and `stage5-eval` exit with code 1 when a check fails. With default settings:

| Check | Stage 4 (flat) | Stage 5 (reconstructed) |
| --- | --- | --- |
| Commanded speed | 0.6 m/s | 0.6 m/s |
| Duration | 4 s | 6 s |
| Minimum distance | 0.5 m forward | 0.35 m in any horizontal direction |
| Minimum body height above floor | 0.18 m | 0.16 m |
| Maximum tilt | 0.65 rad | 0.85 rad |

Stage 5 refuses to run unless Stage 4 passed on the same compiled scenes with the same controller settings. If you change `--cmd-vx`, `--controller-mode`, `--policy-path`, or `--gain-preset`, pass the same value to both.

### Check geometry against real measurements

Without measurements, Stage 5 only reports scene dimensions such as corridor width and camera height. To measure actual error, save one or more distances that you did not use for calibration in a `holdouts.json` file:

```json
{
  "holdouts": [
    {
      "name": "landing_width",
      "p1": [-0.108, 0.818, -0.186],
      "p2": [0.289, 0.810, -0.195],
      "coord_frame": "stage1_opencv_uncalibrated",
      "actual_length_m": 0.7
    }
  ]
}
```

These numbers only show the format. Pass the file to `stage5-eval` with `--holdouts holdouts.json`.

- `coord_frame` is `stage1_opencv_uncalibrated` for raw points from `points.ply`, or `stage2_mujoco_meters` for points in the leveled MuJoCo frame.
- To get raw 3D points by clicking on a frame, run `stage2-scale` with `--pick-scale` and write to a scratch file such as `--out artifacts/scratch.json`. Copy `p1`, `p2`, and `coord_frame` from that file.
- Stage 5 rejects a pair whose endpoints are both within 0.10 m of the calibration endpoints (`--eps-m`).
- The report gives two errors: one for the straight-line distance between the points, and one after moving both points onto the terrain surface. Use floor-level measurements so the second error is meaningful.
- Measurement error does not affect whether Stage 5 passes. It is enforced only through frozen pass marks.

### Freeze pass marks

After a baseline run, save thresholds derived from it and check later runs against them:

```bash
uv run --frozen alley-sim freeze-pass-marks --baseline-report artifacts/alley_run_01/stage_05_eval/baseline_report.json --out artifacts/pass_marks.json
uv run --frozen alley-sim check-pass-marks --report artifacts/alley_run_01/stage_05_eval/baseline_report.json --pass-marks artifacts/pass_marks.json
```

The thresholds allow some margin around the baseline. For example, the minimum distance is 85% of the baseline distance, with a floor of 0.20 m. `freeze-pass-marks` will not overwrite an existing file unless you add `--rebaseline-confirm`.

## Results on the included scene

The example is a 23.5-second phone video of an indoor staircase ([`video/VID20261225012616.mp4`](video/VID20261225012616.mp4)). From 48 frames, Depth Anything 3 produced 423,360 points. With automatic scaling, HawksEye builds a 4.6 m by 2.7 m heightfield on a 4 cm grid with six wall segments.

| Robot | Flat ground, 4 s | Reconstructed stairs, 6 s |
| --- | --- | --- |
| Go1 | Pass, 2.19 m forward | Pass, 0.37 m total displacement, 0.09 m of it forward, no climb |
| Go2 | Pass, 1.97 m forward | Fail, the robot falls over |

Measured with default settings on MuJoCo 4.2.0. The Go1 clears the 0.35 m threshold, but it mostly slides sideways at the bottom of the stairs and touches a wall for about 4 of the 6 seconds. Neither robot climbs the staircase.

## Limitations

- **Locomotion.** Both policies were trained on flat ground and have no terrain sensing. The controller only commands forward motion, so the robot does not follow turns in the path.
- **Pass criteria.** Stage 5 counts displacement in any direction. Check `forward_along_spawn_m`, `climb_z_m`, and `wall_contact_steps` in the report before trusting a pass.
- **Scale.** Automatic scale is approximate, and the included scene has no real measurements to validate it.
- **Geometry.** The scene is one heightfield plus straight box walls. It cannot represent overhangs, stacked floors, or separate obstacles, and the smoothing rounds off stair edges. Areas the camera did not see are filled from the nearest observed height. The scene has no textures.
- **Pose jumps.** A camera step longer than three times the median is excluded when fitting the corridor and walls. The points from that frame are kept.
- **Friction.** Terrain and walls share one constant friction value, `0.8 0.02 0.01` by default, set with `--friction`.
- **Portability.** `compile_report.json` stores absolute paths to the terrain and policy. If you move a run to another location, rerun from `stage3-compile`.

## Useful settings

| Goal | Command | Option |
| --- | --- | --- |
| Change terrain smoothing or resolution | `stage2-terrain` | `--smooth-sigma` (default 0.8), `--grid-res` (default 0.04) |
| Force a leveling method | `stage2-terrain` | `--level-mode camera_up` or `ransac_floor` |
| Change wall size | `stage2-terrain` | `--wall-height-m`, `--wall-thickness-m` |
| Change friction | `stage3-compile` | `--friction SLIDE TORSION ROLL` |
| Try other Go2 gains | `stage4-gate`, `stage5-eval` | `--gain-preset env` |
| Watch an evaluation | `stage4-gate`, `stage5-eval` | `--show` |

`--show` on `stage5-eval` opens the viewer first and runs the evaluation after you close it.

## Repository layout

```text
assets/        Go1 model and walking policy
data/          Example reconstruction bundle, demo recording, Depth Anything 3 paper
docs/          References, research notes, original design plan
notebooks/     GPU notebook for Stage 1
src/alley_sim/ Pipeline code and the alley-sim CLI
tests/         Test suite
video/         Example input video and demo clip
runs/          Clips from a separate slope experiment, unused by this pipeline
```

## Tests

```bash
uv run --frozen --extra dev pytest -q
```

## Background

- [References](docs/references.md): related projects and sources for the scale assumptions.
- [Research papers](docs/research-papers.md): reading notes on real-to-sim, reconstruction, and MuJoCo terrain.
- [Original design plan](docs/plans/2026-12-25-0152-feat-video-to-mujoco-alley-plan.md): the reasoning behind the staged design. Some details have changed since, including the default robot and automatic scaling.

## Credits

- [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3) ([paper](https://arxiv.org/abs/2511.10647)) for depth and camera pose estimation.
- [MuJoCo](https://mujoco.org/) for physics simulation.
- Unitree Robotics for the Go1 model ([BSD 3-Clause license](assets/unitree_go1/LICENSE)). The Go1 policy is a Brax PPO policy for the `Go1JoystickFlatTerrain` task from [MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground).
- [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) for the Go2 model and [diasAiMaster/unitree-go2-velocity-flat](https://huggingface.co/diasAiMaster/unitree-go2-velocity-flat) for the Go2 policy.
