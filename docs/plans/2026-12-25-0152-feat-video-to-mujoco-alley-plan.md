---
title: Video-to-MuJoCo Alley Real-to-Sim Pipeline - Plan
type: feat
date: 2026-12-25
deepened: 2026-12-25
topic: video-to-mujoco-alley
artifact_contract: ce-unified-plan/v1
artifact_readiness: implementation-ready
product_contract_source: ce-brainstorm
execution: code
---

# Video-to-MuJoCo Alley Real-to-Sim Pipeline - Plan

## Goal Capsule

- **Objective:** Convert a single monocular phone video of an alley into a gravity-aligned, metrically calibrated MuJoCo ground heightfield and simple wall world where a Unitree Go2 quadruped walks and can be objectively verified against held-out physical measurements.
- **Means:** Staged hybrid remote-GPU (`Depth Anything 3`) to local-Windows-MuJoCo (`Unitree Go2` on binary `.hfield` + simple box walls) pipeline with persisted per-stage artifacts so any stage can be inspected and tuned independently (KTD1, KTD2, KTD6).
- **Product authority:** Standalone v1 requirements owned by this contract; Product Contract unchanged from requirements brainstorm (`slope_test.py`, `slope_calibration.json`, and `runs/` stay separate).
- **Execution profile:** Hybrid remote GPU (Colab/Kaggle T4 16 GB notebook + portable CLI runner) and local Windows CPU MuJoCo (`uv`-managed Python 3.12 environment).
- **Stop conditions:** Halt Stage 5 alley traversal if Stage 4 flat-ground control fails or config hashes diverge; freeze quantitative pass marks only after recording the first end-to-end baseline run; keep `slope_test.py` untouched.
- **Open blockers:** None.

---

## Product Contract

### Summary

Build a staged, inspectable real-to-sim pipeline that transforms one ordinary phone walk-through video of an alley into a physically collidable MuJoCo scene (`<hfield>` ground plus simple boundary walls) scaled by one known physical length, verified with a flat-ground Unitree Go2 control gate and held-out metric measurements, and documented alongside the underlying research papers for study.

### Problem Frame

Robots trained in handcrafted or procedurally generated simulators often encounter unexpected geometry and layout gaps when deployed in real-world spaces like alleys. Reconstructing real places from casual phone video bridges this gap without LiDAR or specialized camera rigs, but monocular captures introduce scale ambiguity, coordinate-frame drift, and MuJoCo mesh collision failures (such as MuJoCo collapsing concave alley meshes into solid convex hulls). Building the full pipeline monolithically—or adding speculative textures, Gaussian splatting, and unverified visual friction estimation before testing plain geometry—makes faults impossible to isolate and masks whether reconstructed geometry actually supports legged locomotion.

### Key Decisions

- **Hybrid remote GPU + local Windows MuJoCo** — Offload feed-forward 3D pose and depth inference to a provider-agnostic remote GPU runner (Colab/Kaggle) while assembling MuJoCo scenes and simulating locally on Windows, because the local machine has no NVIDIA GPU. Governs R2, R4. (session-settled: user-directed — chosen over local CPU-only or local CUDA workstation: local hardware lacks CUDA while simulation stays fast locally)
- **Staged pipeline with study tie-ins** — Execute and persist each transformation as discrete stages rather than a single monolithic script so failures are localizable and every stage maps cleanly to the study literature. Governs R4, R13. (session-settled: user-directed — chosen over monolithic end-to-end execution: enables fault isolation and paper-by-paper learning)
- **One mandatory known length plus independent holdout verification** — Require a single known physical length to fix global metric scale and test accuracy strictly against separate held-out measurements to detect longitudinal alley drift without grading on the calibration input. Governs R3, R11. (session-settled: user-directed — chosen over uncalibrated auto-scale or testing on the calibration length: separates global scaling from drift evaluation)
- **Plain feed-forward geometry without Gaussian refinement** — Omit PGSR/3DGS refinement in v1 and add it later only if baseline geometry error proves insufficient. Governs R2, R7. (session-settled: user-directed — chosen over PGSR/3DGS optimization: keeps v1 within free 15–16 GB remote GPU budgets and isolates plain geometry fidelity)
- **Heightfield ground plus simple walls, no textured mesh** — Represent walkable ground with a smoothed MuJoCo `<hfield>` and boundaries with simple wall primitives, skipping UV textures that add complexity without improving contact physics. Governs R5. (session-settled: user-directed — chosen over UV-textured meshes, CoACD, or single raw meshes: prevents MuJoCo convex-hull sealing of the alley corridor)
- **Explicit stated constant friction** — Use one documented constant friction value across ground and walls instead of estimating friction from visual appearance. Governs R6. (session-settled: user-directed — chosen over vision-based friction estimation: avoids unverifiable RGB guesses when no real robot slip logs exist)
- **Unitree Go2 only** — Target a single quadruped platform (`Unitree Go2`) to validate terrain collisions and traversal without duplicating robot setups. Governs R8, R9, R10. (session-settled: user-directed — chosen over supporting both Go2 and A1: halves setup and tuning overhead while answering the same traversal question)
- **Flat-ground control test before alley traversal** — Gate alley simulation on a passing flat-ground Unitree Go2 walk under identical timestep and friction parameters so controller faults cannot be mistaken for terrain faults. Governs R9, R10. (session-settled: user-directed — chosen over running directly on reconstructed terrain: separates controller stability from terrain geometry bugs)
- **Empirical pass marks locked after baseline** — Run the complete pipeline once to observe real baseline errors, then freeze quantitative pass marks prior to iterative improvements without moving them afterward. Governs R12. (session-settled: user-directed — chosen over pre-committed numeric thresholds: prevents arbitrary targets and post-hoc threshold shifting)
- **Keep slope-test files separate** — Leave existing slope-test code and calibration artifacts untouched and unreferenced by the alley pipeline. Governs R14. (session-settled: user-directed — chosen over integrating slope-test friction logic: prevents mixing unrelated experiments and re-introducing friction estimation)

### Requirements

**Capture & Scale Calibration**

- R1. Accept a single monocular RGB video of an alley walk with no LiDAR, depth sensor, or external camera-rig logs required.
- R2. Recover the camera path, gravity-aligned world coordinate frame, and 3D scene point cloud using plain feed-forward geometry on a remote GPU runner, emitting a portable intermediate scene bundle.
- R3. Apply one user-provided known physical length measurement to calibrate global metric scale on the reconstructed scene before MuJoCo scene generation.

**Staged Pipeline & Scene Construction**

- R4. Organize the pipeline into explicit, independently runnable stages (pose and depth recovery, metric scaling and ground-wall separation, MuJoCo XML compilation, flat-ground control check, and alley traversal) that persist inspectable artifacts at every boundary.
- R5. Separate walkable floor points from corridor boundaries to generate a smoothed MuJoCo `<hfield>` ground and simple primitive wall colliders, without generating or requiring UV-textured meshes.
- R6. Configure ground and wall contacts with a single explicit, configurable friction constant rather than predicting friction from pixel appearance.
- R7. Exclude 3DGS and PGSR refinement from v1; keep the remote-to-local bundle structured so refinement stages can be introduced only if baseline measurements show plain geometry fails.

**MuJoCo Simulation & Control**

- R8. Simulate only the Unitree Go2 quadruped in local Windows MuJoCo using a single reproducible baseline locomotion controller.
- R9. Verify that Unitree Go2 walks reliably on a flat reference `<hfield>` under the exact same physics timestep, integrator, and friction constant before running any reconstructed alley simulation.
- R10. Spawn Unitree Go2 inside the reconstructed alley along the recovered walkable path and execute a controlled traversal run while recording contacts, base stability, and progress.

**Acceptance Verification & Study Integration**

- R11. Compute geometric reconstruction and longitudinal drift errors strictly against independent held-out physical measurements that were excluded from global scale calibration.
- R12. Capture all geometric, coordinate-invariant, and traversal measurements on an initial baseline run, then freeze quantitative pass marks before starting pipeline tuning and keep those pass marks fixed afterward.
- R13. Maintain concise study documentation mapping each pipeline stage's persisted outputs and mathematical transforms to the documented research papers.
- R14. Keep existing workspace slope-test files (`slope_test.py`, `slope_calibration.json`, and `runs/`) decoupled from the alley pipeline code, data flow, and configuration.

### Key Flows

- F1. Video-to-Alley Scene Generation
  - **Trigger:** Operator supplies one alley video and one known reference length.
  - **Steps:** Sample frames and run remote GPU pose/depth recovery to export an unscaled scene bundle; apply the known length to scale the scene locally; align gravity and extract the ground `<hfield>` plus simple wall colliders into a MuJoCo XML scene.
  - **Outcome:** A compilable MuJoCo alley scene and persisted stage artifacts ready for verification.
  - **Covered by:** R1, R2, R3, R4, R5, R6, R7

- F2. Flat-Ground Gate and Alley Traversal
  - **Trigger:** A MuJoCo alley scene XML is compiled for Unitree Go2.
  - **Steps:** Run Unitree Go2 on a flat `<hfield>` with identical physics options and friction constant; if stable, spawn Unitree Go2 on the alley `<hfield>` along the recovered camera path and execute the traversal run while logging contacts and base pose.
  - **Outcome:** Clear attribution of any failure to either the controller (flat-ground fail) or reconstructed terrain (flat-ground pass, alley fail).
  - **Covered by:** R8, R9, R10

- F3. Holdout Measurement and Baseline Target Locking
  - **Trigger:** First complete baseline run finishes on the target alley video.
  - **Steps:** Compare reconstructed scene dimensions against separate held-out physical lengths never used in R3; inspect traversal stability and physics logs; record the baseline numbers and lock frozen pass marks before making improvements.
  - **Outcome:** An objective benchmark suite preventing overfitted scaling or moving acceptance criteria.
  - **Covered by:** R3, R11, R12

### Acceptance Examples

- AE1. Independent Holdout Metric Check
  - **Covers R3, R11.**
  - **Given** a reconstructed alley scaled globally using one known width near the start of the video,
  - **When** geometric error is evaluated against a separate far-end alley width or walked corridor distance,
  - **Then** the evaluation reports the error on the held-out dimension without re-using or re-fitting the calibration measurement.

- AE2. Flat-Ground Control Isolation
  - **Covers R9, R10.**
  - **Given** identical simulation timestep, integrator, friction constant, and Unitree Go2 controller settings,
  - **When** the flat-ground control run fails (robot falls or diverges),
  - **Then** alley traversal is blocked and the failure is attributed to the controller rather than the alley terrain.

- AE3. Convex-Hull Corridor Preservation
  - **Covers R5.**
  - **Given** an alley capture with left and right walls framing a walkable ground surface,
  - **When** the MuJoCo scene is compiled,
  - **Then** the walkway remains physically open between simple boundary wall colliders above the `<hfield>` rather than sealed inside a single convex hull.

- AE4. Frozen Pass-Mark Discipline
  - **Covers R12.**
  - **Given** baseline measurements collected from the first complete run,
  - **When** pipeline improvements begin in subsequent iterations,
  - **Then** pass/fail verification evaluates against the frozen post-baseline targets rather than revising targets to match new outputs.

### Success Criteria

- Every pipeline stage executes independently from persisted stage outputs and maps clearly to a study note for learning (`R4`, `R13`).
- Flat-ground Unitree Go2 control passes before any alley traversal conclusion is drawn (`R9`).
- Geometric accuracy and drift are reported solely on held-out measurements distinct from the single calibration length (`R11`).
- Baseline measurements are captured first and converted into frozen, non-moving pass marks before iterative tuning (`R12`).

### Scope Boundaries

**Deferred for later (only if baseline numbers demonstrate the need)**
- PGSR or 3DGS refinement and photorealistic MuGS pixel rendering inside MuJoCo (`R7`).
- Convex mesh decomposition (`CoACD`), discrete mid-alley obstacle meshes, or overhang handling beyond `<hfield>` plus simple walls (`R5`).
- Full RL locomotion/navigation policy training from pixels inside the reconstructed alley (`R8`).
- Additional robot platforms such as Unitree A1 or humanoids (`R8`).

**Outside v1 identity**
- Visual friction or stiffness estimation from RGB appearance (`R6`).
- UV-textured visual mesh pipelines (`R5`).
- Merging or sharing state with the separate slope-test experiment (`R14`).

### Dependencies / Assumptions

- **Remote GPU access:** Free or portable GPU runtime (Google Colab or Kaggle notebook/kernel) capable of running `Depth Anything 3` within ~6–15 GB VRAM (`R2`).
- **Local runtime:** Windows Python environment with MuJoCo 3.x, `onnxruntime`, and cached Unitree Go2 assets (`mujoco_menagerie`) running on CPU (`R8`, `R9`).
- **Physical ground truth for testing:** One known tape measurement from the filmed alley for global scaling plus at least one independent held-out measurement from the same alley for unbiased evaluation (`R3`, `R11`).

### Sources / Research

- [Project References Overview](../references.md) — Summary of GaussGym (`arXiv:2510.15352`) and the three companion GitHub repositories.
- [Research Papers Study Guide](../research-papers.md) — Verified papers, VRAM profiles, MuJoCo `<hfield>` / convex-hull constraints, and suggested study order across all 5 pipeline modules.

---

## Planning Contract

### Key Technical Decisions

- KTD1. **T4-safe `Depth Anything 3` behind a matched-resolution Stage 1 bundle** — Run `Depth Anything 3` on the remote GPU with an explicit Turing `fp16` SDPA patch (`including_emulation=False` to avoid PyTorch's emulated-bf16 FP32 attention OOM on `sm_75`), bounded `process_res=504`, small streaming chunk sizes (`<=16` for `DA3NESTED-GIANT-LARGE-1.1` or `DA3-LARGE-1.1` fallback) rather than default `chunk_size=120` (28.3 GB peak VRAM), and `numpy<2` compatibility. Export `frames/`, `depth/*.npy`, `poses.json` (converted explicitly to OpenCV `c2w` `4x4` matrices with matching `(H, W)` intrinsics `K`), `frame_index.json`, `points.ply` (reconstructed consistently from depth+c2w rather than `.glb` exports), and `metadata.json`. Governs R1, R2, R4, R7.
- KTD2. **Explicit SO(3) transform persistence and camera-oriented RANSAC leveling** — Enforce right-handed OpenCV (`+X` right, `+Y` down, `+Z` forward) to MuJoCo (`+X` forward, `+Y` left, `+Z` up) transforms validated with $\det(R) = +1.0 \pm 10^{-5}$ and $\|R^\top R - I\|_\infty < 10^{-5}$, fit the dominant floor plane normal via RANSAC oriented toward the average camera `-Y` up-vector so the floor never flips upside down, align initial camera heading to `+X`, and persist the invertible `world_mjcf_T_world_stage1` matrix inside `terrain_manifest.json`. Governs R2, R4, R5.
- KTD3. **Coord-frame-tagged scale calibration and two-tier holdout validation** — Support global scaling from one tape length via either two clicked pixels on a processed Stage 1 frame (sampled with finite-depth median patch around `(u, v)` and back-projected through `K^{-1}` and `c2w`) or explicit 3D endpoints, tag every calibration and holdout endpoint with `coord_frame` (`"stage1_opencv_uncalibrated"` or `"stage2_mujoco_meters"`), reject any holdout pair matching `scale_calibration.json` within spatial tolerance `eps_m` after transforming through `world_mjcf_T_world_stage1`, and report both Stage 1 raw scaled accuracy and Stage 2/3 fitted terrain/wall geometry error. Governs R3, R11.
- KTD4. **Exact MuJoCo `<hfield>` world placement, binary `.hfield` export, and terrain `priority="1"` friction** — Keep Stage 2's `hfield.npy` as a pure float32 `[0, 1]` array with fixed `(nrow=Y, ncol=X)` axis convention and persist `hfield_geom_pos: [cx, cy, z_min]` plus `hfield_size: [rx, ry, z_span, z_base]` (`z_span > 0`) in `terrain_manifest.json`; have Stage 3 compile a lossless MuJoCo binary `.hfield` asset (never `.npy` or lossy 8-bit PNG) positioned at `hfield_geom_pos`, flanked by fitted `<geom type="box">` walls, with `priority="1"` on terrain and wall geoms so the single explicit `--friction` tuple overrides `go2.xml`'s default foot friction (`0.8 0.02 0.01`). Governs R5, R6.
- KTD5. **Menagerie Unitree Go2 with verified 45-dim CPU ONNX controller and PD torque loop** — Use official `mujoco_menagerie/unitree_go2` (`go2.xml` unmodified, foot geoms `FL/FR/RL/RR`, joint/actuator order `[FL, FR, RL, RR] x [hip, thigh, calf]`) driven by CPU `onnxruntime` (`CPUExecutionProvider`) on `diasAiMaster/unitree-go2-velocity-flat` (`policy.onnx` + `policy.onnx.data` + `deploy.yaml` contract: 45-dim raw `obs` at `50 Hz`, `default_joint_pos = [±0.1, 0.9, -1.8]`, `action_scale = 0.5`, PD torque law `tau = kp * (q_target - q) - kd * dq` clipped to `[-23.7, 23.7]` / `[-45.43, 45.43]` Nm every substep) plus a deterministic sinusoidal PD-trot fallback for offline tests; enforce identical flat `<hfield>` (`0.5` normalized grid, identical `(nrow, ncol)` and `[rx, ry, z_span, z_base]`) and physics options (`timestep=0.005`, `decimation=4`, or `0.002`/`10` verified against `go2.xml` passive damping) in `flat_control_scene.xml` and `alley_scene.xml`. Governs R8, R9, R10.
- KTD6. **Config-hash-bound Stage 4->5 gate and empirical `pass_marks.json`** — Persist `stage3_compile_hash` (covering `alley_scene.xml`, `flat_control_scene.xml`, `friction`, `timestep`, `integrator`) and `controller_spec` (mode, `.onnx` SHA256, `cmd_vx`, PD gains, control Hz) inside `flat_gate_report.json` so Stage 5 rejects stale or mismatched Stage 4 runs unless `--allow-failed-gate` is passed; record baseline numbers in `baseline_report.json` and freeze `pass_marks.json` via explicit `freeze-pass-marks` lock. Governs R4, R11, R12, R13.

### High-Level Technical Design

The pipeline runs as five decoupled file-backed stages under `artifacts/<run_id>/`. You can inspect diagnostic images or JSON reports after any stage, adjust that stage's parameters, and re-run only from that stage forward.

```mermaid
flowchart TB
  V[Phone Video] --> S1["Stage 1 (Remote GPU): DA3 T4-FP16 -> stage_01_bundle"]
  S1 --> S2S["Stage 2a (Local): 1-Length Scale -> scale_calibration.json"]
  S2S --> S2T["Stage 2b (Local): Level + hfield + Walls -> terrain_manifest.json"]
  S2T -.->|Tweak smooth_sigma / ground_band_m / grid_res / wall_height_m| S2T
  S2T --> S3["Stage 3 (Local): Compile Binary .hfield + flat/alley MJCF"]
  S3 -.->|Tweak friction / timestep / integrator| S3
  S3 --> S4{"Stage 4 (Local): Flat-hfield Go2 Gate (hash-bound)"}
  S4 -->|Fail| FIX["Tweak Controller / ONNX Gains / PD Loop"]
  FIX --> S4
  S4 -->|Pass| S5["Stage 5 (Local): Alley Go2 Traversal + Holdout Drift Check"]
  S5 --> REP["baseline_report.json -> freeze pass_marks.json"]
```

**Directional Stage Bundle & Configuration Contract:**
Directional file layout and field schema connecting Stages 1–5 (schema guidance, not exact code):

```yaml
run_dir: artifacts/<run_id>/
  stage_01_bundle/       # Remote GPU output (matched (H, W) across frames, depth, K)
    frames/              # Processed RGB keyframes matching depth resolution (<=504 px)
    depth/               # Per-frame float32 depth maps (.npy, matching frame shape)
    poses.json           # Intrinsics K (3x3) and OpenCV c2w (4x4) camera path
    frame_index.json     # Original frame indices, timestamps, blur scores
    points.ply           # Merged colored point cloud unprojected in Stage 1 OpenCV frame
    metadata.json        # model_id, unit="da3_estimate", frame_stride, t4_fp16_patch
  stage_02_terrain/      # Tweakable: ground_band_m, grid_res, smooth_sigma, wall_height_m, wall_thickness_m
    scale_calibration.json   # meters_per_unit, coord_frame, cal_endpoints, cal_length_m
    terrain_manifest.json    # world_mjcf_T_world_stage1 (det=+1), hfield_geom_pos [cx,cy,z_min],
                             # hfield_size [rx,ry,z_span,z_base], nrow, ncol (row=Y, col=X)
    leveled_poses.json       # MuJoCo-frame (+Z up, +X fwd) camera path
    hfield.npy               # Float32 [0, 1] elevation grid (nrow, ncol)
    walls.json               # Fitted left/right/end box primitives (pos, half_size, quat)
    diagnostics/             # topdown_cloud.png, elevation_heatmap.png, wall_fit_overlay.png
  stage_03_mjcf/         # Tweakable: friction, timestep, integrator
    alley_terrain.hfield     # Binary MuJoCo heightfield compiled from hfield.npy
    flat_terrain.hfield      # Binary flat heightfield (0.5 grid, identical dimensions)
    flat_control_scene.xml   # Go2 + flat_terrain.hfield + priority=1 friction
    alley_scene.xml          # Go2 + alley_terrain.hfield + wall boxes + priority=1 friction
    compile_report.json      # stage3_compile_hash, pair_friction_verified, initial_penetration_m
  stage_04_flat_gate/    # Tweakable: controller_mode, onnx_path, cmd_vx, kp, kd
    flat_gate_report.json    # passed, stage3_compile_hash, controller_spec, max_tilt_rad, dist_m
  stage_05_eval/         # Holdout evaluation + baseline capture -> frozen pass_marks.json
    holdouts.json            # Independent holdout pairs + coord_frame (disjoint from scale)
    baseline_report.json     # stage1_holdout_err, stage2_terrain_err, traversal_metrics
    pass_marks.json          # Frozen numeric thresholds locked after baseline run
```

### Output Structure

```text
HawksEye/
├── pyproject.toml
├── README.md
├── docs/
│   ├── references.md
│   ├── research-papers.md
│   ├── study-guide.md
│   └── plans/
│       └── 2026-12-25-0152-feat-video-to-mujoco-alley-plan.md
├── notebooks/
│   └── stage1_remote_gpu.ipynb
├── src/
│   └── alley_sim/
│       ├── __init__.py
│       ├── cli.py
│       ├── config.py
│       ├── contracts.py
│       ├── transforms.py
│       ├── stage1_frames.py
│       ├── stage1_remote_da3.py
│       ├── stage2_scale.py
│       ├── stage2_terrain.py
│       ├── assets.py
│       ├── stage3_mjcf.py
│       ├── controller.py
│       ├── stage4_flat_gate.py
│       ├── stage5_alley_eval.py
│       └── holdout_metrics.py
├── tests/
│   ├── test_cli.py
│   ├── test_contracts_and_transforms.py
│   ├── test_stage1_bundle.py
│   ├── test_stage2_scale_and_terrain.py
│   ├── test_stage3_mjcf_compile.py
│   ├── test_stage4_flat_gate.py
│   └── test_stage5_holdout_and_eval.py
├── slope_test.py              # Separate existing experiment (untouched)
├── slope_calibration.json     # Separate existing experiment (untouched)
└── runs/                      # Separate existing experiment (untouched)
```

### Risks & Dependencies

- **T4 GPU OOM & Turing bf16 SDPA fallback:** `Depth Anything 3` upstream checks `is_bf16_supported()` without `including_emulation=False`, triggering an FP32 attention OOM on Colab/Kaggle T4 (`sm_75`), and default `da3_streaming` (`chunk_size=120`) uses ~28.3 GB VRAM. Mitigated by monkey-patching/forcing FP16 on `< sm_80`, capping `process_res <= 504`, using `chunk_size <= 16` (or `DA3-LARGE-1.1` `1.64 GB` weights), pinning `numpy<2`, and keeping `stage1_bundle` schema model-agnostic.
- **Menagerie `go2.xml` passive damping & foot friction mismatch:** Upstream `mujoco_menagerie/unitree_go2` adds passive `damping="2"`, `frictionloss="0.2"`, and foot geom `priority="1" friction="0.8 0.02 0.01"` (whereas `unitree_rl_mjlab` trained with zero passive joint frictionloss). Mitigated by setting `priority="1"` on Stage 3 terrain/wall geoms (verified in `compile_report.json`) and verifying `deploy.yaml` (`kp=[20,20,40], kd=[1,1,2]`) vs. `env.yaml` (`kp=20, kd=1`) in Stage 4's flat-ground gate before touching alley terrain.
- **Blind flat-trained ONNX policy on uneven alley floors:** `diasAiMaster/unitree-go2-velocity-flat` has a 45-dim observation vector with no elevation scan, so sharp unsmoothed heightfield spikes will trip the robot. Mitigated by clamping `cmd_vx` inside safe walking bounds, tuning Stage 2 `--smooth-sigma` and `--ground-band-m`, and checking `elevation_heatmap.png` prior to Stage 5.
- **Longitudinal drift on forward-walking video:** Monocular forward translation offers narrower baseline parallax than orbiting objects. Mitigated by independent far-end holdout checks (`R11`) and tunable frame sampling (`--target-frames`, `--blur-filter`).

### Documentation Plan

- `docs/study-guide.md` pairs each of Stages 1–5 with the exact paper concepts in `docs/research-papers.md` (DA3 depth-ray formula & `w2c`/`c2w` extrinsics, right-handed SE(3) transforms, RANSAC floor leveling, MuJoCo `<hfield>` 9-contact limit & `z_span` geometry, and the 45-dim ONNX PD torque loop) plus a "Symptom → Stage to Re-run → Parameter to Tweak" playbook.
- `README.md` documents local `uv` setup, Colab/Kaggle Stage 1 execution, local Stages 2–5 CLI subcommands, and explicitly keeps `slope_test.py` separate.

---

## Implementation Units

### U1. Package Scaffolding, CLI Skeleton, Stage Contracts, and SE(3) Transforms

- **Goal:** Establish the `alley_sim` Python package, early `alley-sim` CLI subcommand dispatcher, typed stage bundle contracts, and verified `OpenCV ↔ MuJoCo` coordinate-transform utilities isolated from `slope_test.py`.
- **Requirements:** R4, R14, KTD1, KTD2, KTD6.
- **Dependencies:** None.
- **Files:** `pyproject.toml`, `src/alley_sim/__init__.py`, `src/alley_sim/cli.py`, `src/alley_sim/config.py`, `src/alley_sim/contracts.py`, `src/alley_sim/transforms.py`, `tests/test_contracts_and_transforms.py`, `tests/test_cli.py`.
- **Approach:**
  1. Create `pyproject.toml` (`numpy<2` safe range where needed locally, `opencv-python`, `scipy`, `pillow`, `plyfile`, `mujoco`, `onnxruntime`, `matplotlib`, `pytest`) registering `alley-sim = "alley_sim.cli:main"`.
  2. Scaffold `cli.py` with subcommands (`stage1-frames`, `stage2-scale`, `stage2-terrain`, `stage3-compile`, `stage4-gate`, `stage5-eval`, `freeze-pass-marks`, `check-pass-marks`) so each subsequent unit plugs into and verifies its CLI command incrementally.
  3. Define schemas in `contracts.py` for `stage1_bundle` (requiring matched `(H, W)` across `frames/`, `depth/`, and `K`, plus `frame_index.json`), `scale_calibration.json`, `terrain_manifest.json` (`world_mjcf_T_world_stage1`, `hfield_geom_pos`, `hfield_size`, `nrow/ncol`), `compile_report.json` (`stage3_compile_hash`), `flat_gate_report.json`, `holdouts.json`, `baseline_report.json`, and `pass_marks.json`.
  4. Implement `transforms.py` (`opencv_to_mujoco_matrix`, `apply_se3`, `check_so3_invariant`) asserting $\det(R) = +1.0 \pm 10^{-5}$ and $\|R^\top R - I\|_\infty < 10^{-5}$.
- **Patterns to follow:** Coordinate invariants and provenance tags (`"da3_estimate"` vs. `"meters"`) from `huytrao/Video-to-terrain`.
- **Test scenarios:**
  - Happy path: `opencv_to_mujoco_matrix` maps OpenCV forward (`+Z`) to MuJoCo `+X` and OpenCV up (`-Y`) to MuJoCo `+Z` with $\det(R) = +1.0$.
  - Error path: Reflected ($\det(R) = -1$) or skewed rotation matrices raise `ValueError` in `check_so3_invariant`; missing Stage 1 required files fail bundle validation.
  - Integration scenario: `alley-sim --help` dispatches cleanly and lists all stage subcommands; importing `alley_sim` never imports `slope_test` or reads `slope_calibration.json`.
- **Verification:** `uv run pytest tests/test_contracts_and_transforms.py tests/test_cli.py` passes cleanly.

### U2. Stage 1 Frame Extraction and T4-Safe Remote GPU Geometry Runner

- **Goal:** Implement keyframe sampling and a remote-GPU `Depth Anything 3` runner script + Colab/Kaggle notebook producing a consistent `stage_01_bundle` from one monocular phone video.
- **Requirements:** R1, R2, R4, R7, KTD1.
- **Dependencies:** U1.
- **Files:** `src/alley_sim/stage1_frames.py`, `src/alley_sim/stage1_remote_da3.py`, `notebooks/stage1_remote_gpu.ipynb`, `tests/test_stage1_bundle.py`.
- **Approach:**
  1. Implement `stage1_frames.py` using OpenCV to sample keyframes from `.mp4`/`.mov` with configurable `--target-frames`, `--max-short-edge` (default `504` aligned to DA3 `PATCH_SIZE=14`), and Laplacian-variance `--blur-filter`, emitting `frames/` and `frame_index.json`.
  2. Implement `stage1_remote_da3.py` with: (a) explicit Turing `sm_75` FP16 SDPA patch (`is_bf16_supported` forced `False` on `< sm_80`), (b) small streaming chunk preset (`chunk_size <= 16`, `overlap = 8`, `align_lib="torch"`/`"numba"`, or `DA3-LARGE-1.1` single-chunk fallback), (c) explicit normalization of `da3_streaming` `c2w` `camera_poses.txt` vs. `DepthAnything3.inference()` `(N, 3, 4)` `w2c` `extrinsics` into unified OpenCV `c2w` `4x4` poses, and (d) saving processed RGB frames whose `(H, W)` matches `depth/*.npy` and `K` exactly plus depth-unprojected `points.ply` via `plyfile`.
  3. Build `notebooks/stage1_remote_gpu.ipynb` to install pinned deps (`numpy<2`, recursive `Depth-Anything-3` + `salad` ckpt), run `stage1_frames` + `stage1_remote_da3`, visualize the 2D camera trajectory, and download `stage_01_bundle.zip`.
- **Execution note:** Keep DA3 model loading behind an adapter function so unit tests validate frame extraction, `w2c -> c2w` conversion, matched `(H, W)` resolution, and `points.ply` export using a deterministic synthetic geometry fixture locally.
- **Test scenarios:**
  - Happy path: Running `stage1-frames` on a synthetic OpenCV video extracts the target keyframe count, writes `frame_index.json`, and downscales within `PATCH_SIZE=14` bounds.
  - Happy path (mocked DA3 backend): Converting synthetic `w2c` `(N, 3, 4)` extrinsics + depth maps yields OpenCV `c2w` `4x4` `poses.json`, exact `frame.shape[:2] == depth.shape[:2]` consistency, and valid `points.ply` readable by `plyfile`.
  - Error path: Missing/corrupt video or `< 5` frames fails cleanly with an actionable error before invoking inference; mismatched `frame` vs. `depth` dimensions fail Stage 1 contract validation.
- **Verification:** `uv run pytest tests/test_stage1_bundle.py` passes locally; notebook passes JSON validation (`nbformat` / `json.loads`).

### U3. Stage 2 Independent Scale Calibration, Gravity Leveling, and Ground/Wall Extraction

- **Goal:** Locally calibrate `meters_per_unit` from one known length, orient the scene to MuJoCo `+Z` up / `+X` forward, extract a smoothed `<hfield>` grid plus simple boundary wall boxes, and emit visual inspection plots with standalone `stage2-scale` and `stage2-terrain` commands.
- **Requirements:** R3, R4, R5, KTD2, KTD3, KTD4.
- **Dependencies:** U1, U2.
- **Files:** `src/alley_sim/stage2_scale.py`, `src/alley_sim/stage2_terrain.py`, `tests/test_stage2_scale_and_terrain.py`.
- **Approach:**
  1. Implement `stage2_scale.py` (`alley-sim stage2-scale`): support picking two pixel points on a Stage 1 processed frame (`--pick-scale`, using finite-depth $5\times 5$ patch median at `(u, v)` back-projected via `K^{-1}` and `c2w`) or passing explicit `--frame-id u1 v1 u2 v2` / `--p1 x y z --p2 x y z` + `--length-m`; write `scale_calibration.json` with `meters_per_unit`, `coord_frame`, and calibration endpoints.
  2. Implement `stage2_terrain.py` (`alley-sim stage2-terrain`): load `stage_01_bundle` + `scale_calibration.json` (allowing fast parameter sweeps without re-running `stage2-scale`), compute RANSAC floor plane oriented using camera `-Y` up-vector (disambiguating $+Z$ vs $-Z$), align initial camera velocity to `+X`, record `world_mjcf_T_world_stage1` in `terrain_manifest.json` (verified with `check_so3_invariant`), and write `leveled_poses.json`.
  3. Partition points within `--ground-band-m` of local floor surface into ground points and remaining lateral points into left/right corridor boundary walls; rasterize ground into `(nrow, ncol)` (`row=Y, col=X`) with `--grid-res`, interpolate empty holes, clip elevation outliers, apply Gaussian smoothing (`--smooth-sigma`), clamp `z_span = max(z_max - z_min, 1e-3)`, and save `hfield.npy` (`[0, 1]`), `hfield_geom_pos = [cx, cy, z_min]`, `hfield_size = [rx, ry, z_span, z_base]`, fitted wall boxes (`--wall-height-m`, `--wall-thickness-m`) in `walls.json`, and 3 diagnostic PNGs (`topdown_cloud.png`, `elevation_heatmap.png`, `wall_fit_overlay.png`).
- **Test scenarios:**
  - Happy path: Synthetic tilted corridor with non-zero `(cx, cy, z_min < 0)` and arbitrary global scale levels cleanly (`+Z` aligned to floor normal, never `-Z` flipped), recovers `meters_per_unit` within `<1%`, and places `hfield_geom_pos` + `hfield_size` accurately.
  - Happy path (pixel back-projection): `--frame-id u1 v1 u2 v2` on synthetic pinhole depth + `c2w` computes exact 3D segment length and ignores single-pixel NaN holes via patch median.
  - Covers AE3 (Stage 2 geometry): Corridor interior between fitted left/right wall boxes remains collision-free along the leveled camera trajectory; re-running `stage2-terrain` with changed `--smooth-sigma` preserves `scale_calibration.json` untouched.
  - Edge/Error path: Sparse missing floor patches interpolate cleanly without NaNs; identical/zero-distance endpoints, NaN depth patches, or `length_m <= 0` raise clear validation errors.
- **Verification:** `uv run pytest tests/test_stage2_scale_and_terrain.py` passes cleanly.

### U4. Stage 3 MuJoCo Scene Compiler and Go2/Policy Asset Manager

- **Goal:** Cache official `mujoco_menagerie/unitree_go2` and verified Go2 `.onnx` policy assets locally, compile binary `.hfield` assets and shared-physics `flat_control_scene.xml` / `alley_scene.xml` with `priority="1"` constant friction, and verify compile + initial physical sanity.
- **Requirements:** R4, R5, R6, R8, KTD4, KTD5.
- **Dependencies:** U3.
- **Files:** `src/alley_sim/assets.py`, `src/alley_sim/stage3_mjcf.py`, `tests/test_stage3_mjcf_compile.py`.
- **Approach:**
  1. Implement `assets.py` to fetch/cache `google-deepmind/mujoco_menagerie/unitree_go2` (`go2.xml` + meshes) and `diasAiMaster/unitree-go2-velocity-flat` (`policy.onnx`, `policy.onnx.data`, `params/deploy.yaml`, `params/env.yaml`), supporting offline local overrides (`--go2-dir`, `--onnx-path`) and hash verification, plus a paired `policy_config.json` metadata record.
  2. Implement `stage3_mjcf.py` (`alley-sim stage3-compile`): convert `hfield.npy` into lossless MuJoCo binary `alley_terrain.hfield` and a matching `flat_terrain.hfield` (`0.5` normalized elevation, identical `(nrow, ncol)` and `[rx, ry, z_span, z_base]`); emit `flat_control_scene.xml` and `alley_scene.xml` using the exact same `<option integrator="implicitfast" timestep="..."/>`, `<include>` of `go2.xml`, and `priority="1"` on terrain/wall geoms with explicit `--friction` tuple (`0.8 0.02 0.01` default).
  3. Spawn Go2 in `alley_scene.xml` at the leveled start pose (`z_local_floor + 0.34 m`, aligned to `+X`), add visual-only `<site contype="0" conaffinity="0">` path markers, run `mujoco.MjModel.from_xml_path` + `mj_forward` sanity checks (effective contact-pair friction, corridor raycast clearance, zero initial penetration), and hash scene configs into `compile_report.json` (`stage3_compile_hash`).
- **Execution note:** Follow `mujoco/references/scene-builder.md` (do not edit `go2.xml` inertias or geometries; keep non-glare lighting). Include a minimal synthetic quad/box test fixture fallback so `test_stage3_mjcf_compile.py` exercises real `mujoco` binary `.hfield` loading and `priority="1"` pair friction offline even if `mujoco_menagerie` isn't downloaded yet, plus explicit `assets.py` tests for `--go2-dir`, missing files, and checksum checks.
- **Test scenarios:**
  - Happy path: Real `mujoco` loads both compiled `flat_control_scene.xml` and `alley_scene.xml`, confirming identical `nrow/ncol/size`, `timestep`, `integrator`, and effective `priority="1"` terrain-foot friction.
  - Covers AE3 (MJCF corridor clearance): Raycast / collision probing along the alley centerline between wall boxes confirms unobstructed clearance above `hfield_geom_pos` and zero initial robot penetration.
  - Asset unit tests: `assets.py` resolves valid `--go2-dir` overrides, rejects incomplete directories, and detects corrupted ONNX/asset checksums.
  - Error path: Missing `terrain_manifest.json` or non-positive `z_span` exits before writing malformed XML.
- **Verification:** `uv run pytest tests/test_stage3_mjcf_compile.py` passes with real `mujoco` compilation.

### U5. Stage 4 Flat-Ground Unitree Go2 Control Gate

- **Goal:** Implement the CPU `onnxruntime` 45-dim Unitree Go2 locomotion controller + PD torque loop (with offline PD-trot fallback) and enforce a passing flat-ground control check bound to Stage 3's config hash.
- **Requirements:** R4, R8, R9, KTD5.
- **Dependencies:** U4.
- **Files:** `src/alley_sim/controller.py`, `src/alley_sim/stage4_flat_gate.py`, `tests/test_stage4_flat_gate.py`.
- **Approach:**
  1. Implement `controller.py`: load `policy.onnx` (external `.data` companion in same dir) via `onnxruntime.InferenceSession(..., providers=["CPUExecutionProvider"])`; resolve Go2 actuators `[FL_hip..RR_calf]` dynamically by MJCF name lookup; construct the exact 45-dim `obs` vector at `50 Hz` (`base_ang_vel[3]`, `projected_gravity[3]`, `velocity_commands[3]`, `joint_pos_rel[12]`, `joint_vel_rel[12]`, `last_action[12]`) using `default_joint_pos = [-0.1, 0.9, -1.8, 0.1, 0.9, -1.8, -0.1, 0.9, -1.8, 0.1, 0.9, -1.8]`, `action_scale = 0.5`; run the sub-step PD torque law `tau = kp * (q_target - q) - kd * dq` clipped to `ctrlrange` (`±23.7` / `±45.43` Nm), supporting `deploy.yaml` (`kp=[20,20,40], kd=[1,1,2]`) vs. `env.yaml` (`kp=20, kd=1`) tuning flags plus a deterministic sinusoidal PD-trot fallback (`--controller-mode pd-trot`).
  2. Implement `stage4_flat_gate.py` (`alley-sim stage4-gate`): load `flat_control_scene.xml`, settle in default standing pose briefly, command forward velocity (`--cmd-vx`, `--duration-s`), evaluate upright stability (base height above floor, roll/pitch bounds, non-zero forward progress, zero falls), optionally render viewer/MP4 (`--show`), and write `flat_gate_report.json` stamped with `stage3_compile_hash` and `controller_spec`.
- **Test scenarios:**
  - Happy path (ONNX contract): Tiny synthetic `[1, 45] -> [1, 12]` `.onnx` fixture runs through `Go2Controller` via `onnxruntime` CPU, verifying observation slice ordering, `default_joint_pos` subtraction, `0.5` action scaling, and PD torque clipping to `ctrlrange`.
  - Happy path (flat gate): Stage 4 rollout on `flat_terrain.hfield` completes upright with forward displacement and writes `passed: true` + matching `stage3_compile_hash` + `controller_spec`.
  - Covers AE2: Broken/zeroed controller outputs (`--controller-mode zero`) fail Stage 4 (`passed: false`), clearly attributing the failure to control before Stage 5 runs.
  - Integration scenario: Dynamic actuator-name lookup raises an explicit error if an unexpected MJCF actuator layout is loaded.
- **Verification:** `uv run pytest tests/test_stage4_flat_gate.py` passes cleanly.

### U6. Stage 5 Alley Traversal, Holdout Metric Verifier, and Frozen Pass Marks

- **Goal:** Execute Unitree Go2 traversal in `alley_scene.xml` gated on a matching Stage 4 pass, compute independent holdout distance/drift errors across Stage 1 and Stage 2 geometry, record `baseline_report.json`, and lock frozen `pass_marks.json`.
- **Requirements:** R4, R10, R11, R12, KTD3, KTD6.
- **Dependencies:** U5.
- **Files:** `src/alley_sim/stage5_alley_eval.py`, `src/alley_sim/holdout_metrics.py`, `tests/test_stage5_holdout_and_eval.py`.
- **Approach:**
  1. Implement `holdout_metrics.py`: accept one or more user-supplied holdout measurements (`holdouts.json`, specified via `--pick-holdout` frame clicks or explicit endpoints + actual tape meters), convert endpoints through `world_mjcf_T_world_stage1` into a common metric frame, enforce spatial disjointness (`distance > eps_m` from unordered `scale_calibration.json` pair) so `R11` can never grade on the scaling input, and compute both **Stage 1 raw scaled error** and **Stage 2/3 terrain/wall geometry error** (near vs. far width/distance drift).
  2. Implement `stage5_alley_eval.py` (`alley-sim stage5-eval`): validate `flat_gate_report.json` has `passed: true` AND matches current `stage3_compile_hash` and `controller_spec` (blocking otherwise unless `--allow-failed-gate` is explicitly set); run `alley_scene.xml` with identical controller settings, logging Go2 traversal distance, base height/tilt bounds, foot contact counts (`FL`, `FR`, `RL`, `RR`), wall collisions, and optional viewer/MP4 capture into `baseline_report.json`.
  3. Implement `freeze-pass-marks` and `check-pass-marks` in `cli.py` + `holdout_metrics.py`: derive initial frozen thresholds from `baseline_report.json` into `pass_marks.json`, refuse silent overwrites unless `--rebaseline-confirm` is passed, and evaluate subsequent runs strictly against frozen `pass_marks.json`.
- **Test scenarios:**
  - Covers AE1: Submitting a holdout measurement whose endpoints match `scale_calibration.json` (same order, reversed order, or across Stage 1 vs Stage 2 frames) raises a disjointness error; submitting an independent far-end pair computes exact meter and percent error across Stage 1 and Stage 2 geometry.
  - Covers AE2: Invoking `stage5-eval` when Stage 4 failed, or after changing Stage 3 friction/timestep or controller mode without re-running Stage 4, aborts with a clear gate-mismatch error.
  - Covers AE4: `freeze-pass-marks` locks `pass_marks.json` from `baseline_report.json`, refuses overwrite without `--rebaseline-confirm`, and `check-pass-marks` returns exit failure when a later run breaches frozen targets.
  - Integration scenario: Synthetic alley `stage_01_bundle` runs end-to-end through `stage2-scale -> stage2-terrain -> stage3-compile -> stage4-gate -> stage5-eval -> freeze-pass-marks` cleanly.
- **Verification:** `uv run pytest tests/test_stage5_holdout_and_eval.py` passes cleanly.

### U7. Stage-by-Stage Study Companion and Pipeline Runbook

- **Goal:** Document every pipeline stage's persisted artifacts, mathematical formulas, and tweakable CLI knobs alongside `docs/research-papers.md` for studying, plus top-level `README.md` run instructions.
- **Requirements:** R4, R13, R14, KTD6.
- **Dependencies:** U1, U2, U3, U4, U5, U6.
- **Files:** `docs/study-guide.md`, `README.md`.
- **Approach:**
  1. Write `docs/study-guide.md` covering Stages 1–5: map each stage to its governing papers in `docs/research-papers.md` (DA3 depth-ray formula & `w2c`/`c2w` extrinsics, SE(3) transforms, RANSAC plane leveling, MuJoCo `<hfield>` 9-contact smoothing & `z_span` geometry, `priority="1"` friction pairing, and 45-dim ONNX PD torque control) plus a "Failure Symptom → Stage to Inspect → Flag to Tweak" table.
  2. Write `README.md` with `uv` installation, remote Colab/Kaggle Stage 1 guide, local Stages 2–5 CLI runbook, and an explicit note keeping `slope_test.py` separate.
- **Test expectation:** `none -- documentation-only unit verified by checking all referenced CLI subcommands, flag names, and artifact filenames match U1–U6.`
- **Verification:** Every CLI command, flag, artifact filename, and paper link in `docs/study-guide.md` and `README.md` matches the implemented `alley_sim` modules and `docs/research-papers.md`.

---

## Verification Contract

| Scope | Verification Command / Method | Pass Condition | Target Units |
|---|---|---|---|
| Unit & integration test suite | `uv run pytest` | All tests in `tests/` pass with zero skipped assertions | U1–U6 |
| MuJoCo XML compile & sanity | `uv run alley-sim stage3-compile --verify` | Both `flat_control_scene.xml` and `alley_scene.xml` compile cleanly with `priority="1"` friction parity and zero initial penetration | U4 |
| Flat-ground controller gate | `uv run alley-sim stage4-gate` | Go2 walks on flat `.hfield` without falling; writes `flat_gate_report.json` with `passed: true` and matching `stage3_compile_hash` | U5 |
| End-to-end real-video baseline | Remote `notebooks/stage1_remote_gpu.ipynb` -> local `alley-sim` Stages 2–5 on user's alley video | Produces `baseline_report.json` with independent holdout errors and Go2 alley traversal log; `freeze-pass-marks` locks `pass_marks.json` | U2–U6 |
| Slope-test isolation check | `uv run --with opencv-python --with numpy python slope_test.py --demo` | Existing slope-test demo continues passing independently with zero code changes | U1 (R14) |

---

## Definition of Done

- All implementation units `U1`–`U7` are complete and `uv run pytest` passes across all unit and integration suites.
- Every stage persists its inspectable artifacts and diagnostics under `artifacts/<run_id>/stage_01..05/` and can be tweaked and re-run independently.
- Stage 4 flat-ground control gate (`R9`) passes with matching `stage3_compile_hash` and `controller_spec` before Stage 5 alley traversal executes.
- Holdout geometry evaluation (`R11`) enforces strict coordinate-aligned disjointness from the calibration length, and baseline numbers are recorded in `baseline_report.json` with frozen `pass_marks.json` (`R12`).
- `docs/study-guide.md` and `README.md` accurately link every stage's behavior and diagnostics back to `docs/research-papers.md`, and `slope_test.py` remains isolated and passing.
- Any temporary/abandoned spike files created during implementation are removed before final handoff.
