# Research Papers Study Guide & Real-to-Sim Architecture Map

This guide compiles the verified research papers behind our project (**monocular phone video of an alley → camera path & 3D geometry → MuJoCo collision terrain + obstacles → Unitree Go2/A1 quadruped simulation**) and the four references you shared. It is structured by pipeline stage so you can study the ideas while we implement them.

---

## How the Papers Map to Our Pipeline

```mermaid
flowchart LR
    V["Phone Video (Alley Walk)"] --> P1["Stage 1: Camera Path & Depth<br/>VGGT / Depth Anything 3 / MapAnything / COLMAP"]
    P1 --> P2["Stage 2: Surface & Scene Reconstruction<br/>PGSR / 3DGS / NKSR / OpenMVS"]
    P1 --> P3["Stage 3: Ground vs. Obstacle Separation<br/>RANSAC + SAM 2/3 / Holi-Spatial"]
    P2 --> P4["Stage 4: MuJoCo Physics & Terrain<br/>hfield Ground + CoACD Obstacles + Friction"]
    P3 --> P4
    P4 --> P5["Stage 5: Quadruped Sim & Policy<br/>MuJoCo / MuJoCo Playground (Unitree Go2/A1)"]
```

---

## Module 1: End-to-End Real-to-Sim Robotics Systems

These papers show the full loop from real-world captures to robot locomotion/navigation inside physics simulation.

### 1.1 GaussGym (Core Reference Paper)
- **Title:** *GaussGym: An Open-Source Real-to-Sim Framework for Learning Locomotion from Pixels*
- **Authors:** Alejandro Escontrela, Justin Kerr, Arthur Allshire, Jonas Frey, Rocky Duan, Carmelo Sferrazza, Pieter Abbeel (UC Berkeley, ETH Zurich, Amazon FAR)
- **Venue / Year:** arXiv 2025 ([arXiv:2510.15352](https://arxiv.org/abs/2510.15352)) · [Project Page](https://escontrela.me/gauss_gym/) · [GitHub (`escontra/gauss_gym`)](https://github.com/escontra/gauss_gym)
- **Core Idea:**
  1. Standardizes multi-source captures (smartphone scans, ARKit/GrandTour datasets, generative videos like Veo) into a gravity-aligned coordinate frame using **VGGT** for intrinsics, extrinsics, dense point clouds, and normals.
  2. Reconstructs collision meshes via **NKSR** and initializes **3D Gaussian Splats (3DGS)** directly from the VGGT point cloud so visual appearance and physics meshes share one exact coordinate frame.
  3. Trains end-to-end asymmetric actor-critic RL policies from RGB + proprioception (DINOv2 + LSTM encoder + **auxiliary 3D voxel/terrain height reconstruction loss** so the visual policy learns 3D geometry instead of overfitting to raw pixels).
  4. Decouples camera update rate (10 Hz) from physics/control (50 Hz) and injects velocity-offset motion blur to shrink the visual sim-to-real gap.
- **Key Limitation to Study (§5):** Initializes every scene with **uniform friction**, disconnecting "how a surface looks" from "how it feels" (ice, mud, wet pavement, slopes).
- **Relevance to Us:** Primary architectural blueprint for aligning pose, point cloud, and collision geometry from unposed phone video; motivates separating geometry-only collision from visual appearance and accounting for surface friction.

### 1.2 NeRF2Real
- **Title:** *NeRF2Real: Sim2real Transfer of Vision-guided Bipedal Motion Skills using Neural Radiance Fields*
- **Authors:** Arunkumar Byravan, Jan Humplik, Leonard Hasenclever, Arthur Brussee, Francesco Nori, Tuomas Haarnoja, Ben Moran, Steven Bohez, Fereshteh Sadeghi, Bojan Vujatovic, Nicolas Heess
- **Venue / Year:** **ICRA 2023** ([arXiv:2210.04932](https://arxiv.org/abs/2210.04932)) · [Project Page](https://sites.google.com/view/nerf2real/home)
- **Core Idea:** Pioneered capturing a short smartphone video, training a NeRF, extracting a static scene collision mesh for **MuJoCo**, and rendering novel views during RL training of a 20-DOF humanoid for zero-shot sim-to-real transfer.
- **Tradeoff:** Slow raytracing and NeRF optimization per scene; largely superseded by **VGGT / DA3 + 3DGS**.

### 1.3 LucidSim
- **Title:** *Learning Visual Parkour from Generated Images*
- **Authors:** Alan Yu, Ge Yang, Ran Choi, Yajvan Ravan, John Leonard, Phillip Isola
- **Venue / Year:** **CoRL 2024** ([arXiv:2411.00083](https://arxiv.org/abs/2411.00083)) · [Project Page](https://lucidsim.github.io) · [GitHub (`lucidsim/lucidsim`)](https://github.com/lucidsim/lucidsim)
- **Core Idea:** Uses **MuJoCo** for physics and ControlNet/diffusion (`weaver`) conditioned on simulator depth + semantic masks to synthesize diverse photorealistic RGB observations; also aligns Polycam/3DGS test scenes with meshes.
- **Relevance to Us:** Demonstrates clean **MuJoCo**-native visual parkour setups and why visual diversity / clean ground-obstacle masks matter even when physics is driven by simple geometry.

### 1.4 VR-Robo
- **Title:** *VR-Robo: A Real-to-Sim-to-Real Framework for Visual Robot Navigation and Locomotion*
- **Authors:** Shaoting Zhu, Linzhan Mou, Derun Li, Baijun Ye, Runhan Huang, Hang Zhao
- **Venue / Year:** **IEEE RA-L 2025** ([DOI:10.1109/LRA.2025.3575648](https://doi.org/10.1109/LRA.2025.3575648) · [arXiv:2502.01536](https://arxiv.org/abs/2502.01536)) · [GitHub (`vr-robo/VR-Robo`)](https://github.com/vr-robo/VR-Robo)
- **Core Idea:** Constructs 3D Gaussian environments paired with physics simulators to train high-level visual navigation and legged locomotion policies with zero-shot real deployment.

### 1.5 PAWS
- **Title:** *Learning Robotic Locomotion Affordances and Photorealistic Simulators from Human-Captured Data*
- **Authors:** Alejandro Escontrela, Justin Kerr, Kyle Stachowicz, Pieter Abbeel
- **Venue / Year:** **CoRL 2024 / PMLR Vol. 270**, pp. 5434–5445 ([PMLR Vol. 270](https://proceedings.mlr.press/v270/))
- **Core Idea:** Predecessor to GaussGym. Uses human walking trajectories + radiance-field viewpoint augmentation + DINOv2 affordance labels to learn *where* a robot can step before running in simulation.

### 1.6 MuGS & SplatSim & DISCOVERSE (MuJoCo + 3DGS Hybrid Simulators)
- **MuGS** (*MuJoCo + 3D Gaussian Splatting for Photorealistic Robot Simulation*): [GitHub (`Renforce-Dynamics/MuGS`)](https://github.com/Renforce-Dynamics/MuGS). Composites MuJoCo foreground robot/object renders with 3DGS background splats via `world_T_gs` alignment and depth/alpha masking—directly useful if we later upgrade our textured-mesh MuJoCo alley to live 3DGS camera rendering.
- **SplatSim** (*Zero-Shot Sim2Real Transfer of RGB Manipulation Policies Using Gaussian Splatting*, Qureshi et al., 2024/2025): [arXiv:2409.10161](https://arxiv.org/abs/2409.10161) · [GitHub (`qureshinomaan/SplatSim`)](https://github.com/qureshinomaan/SplatSim). Shows replacing simulator renderers with 3DGS closes the RGB transfer gap without breaking rigid-body physics.
- **DISCOVERSE** (*Efficient Robot Simulation in Complex High-Fidelity Environments*, Jia et al., IROS 2025 Oral): [Project Page](https://discoverse.github.io/). Fuses 3DGS captures with MuJoCo for parallelized multi-sensor simulation.

### 1.7 MuJoCo Playground
- **Title:** *MuJoCo Playground*
- **Authors:** Kevin Zakka, Baruch Tabanpour, Qiayuan Liao, Mustafa Haiderbhai, Samuel Holt, Jing Yuan Luo, Arthur Allshire, Erik Frey, Koushil Sreenath, Lueder A. Kahrs, Carmelo Sferrazza, Yuval Tassa, Pieter Abbeel
- **Venue / Year:** arXiv Feb 2025 ([arXiv:2502.08844](https://arxiv.org/abs/2502.08844)) · [GitHub (`google-deepmind/mujoco_playground`)](https://github.com/google-deepmind/mujoco_playground)
- **Core Idea:** GPU-accelerated robot learning built on **MJX** (MuJoCo XLA), including ready-made quadruped (Unitree Go1/Go2-style) environments and pre-trained locomotion setups.
- **Relevance to Us:** Ideal reference for running or exporting baseline quadruped locomotion controllers inside MuJoCo (and training on remote GPU later if we extend past v1).

---

## Module 2: Camera Pose & Geometry Recovery from Monocular Video

Turning an ordinary phone video (with **no LiDAR and no known poses**) into 3D points and a camera trajectory is the first critical stage.

### 2.1 VGGT (Visual Geometry Grounded Transformer)
- **Title:** *VGGT: Visual Geometry Grounded Transformer*
- **Authors:** Jianyuan Wang, Minghao Chen, Nikita Karaev, Andrea Vedaldi, Christian Rupprecht, David Novotny (Oxford VGG & Meta AI)
- **Venue / Year:** **CVPR 2025 Best Paper Award** ([arXiv:2503.11651](https://arxiv.org/abs/2503.11651)) · [Project Page](https://vgg-t.github.io/) · [GitHub (`facebookresearch/vggt`)](https://github.com/facebookresearch/vggt)
- **Core Idea:** A single feed-forward transformer takes 1 to hundreds of unposed RGB frames and directly predicts camera intrinsics, extrinsics, dense depth maps, 3D point maps, and point tracks in ~1 second—bypassing slow iterative SfM + bundle adjustment.
- **Tradeoffs:** Very fast and resilient to low-texture regions where COLMAP fails, though long forward walks still benefit from alignment/chunking and **metric scale calibration**.

### 2.2 Depth Anything 3 (DA3)
- **Title:** *Depth Anything 3: Recovering the Visual Space from Any Views*
- **Authors:** ByteDance Seed
- **Venue / Year:** **ICLR 2026 Oral** ([arXiv:2511.10647](https://arxiv.org/abs/2511.10647)) · [GitHub (`ByteDance-Seed/Depth-Anything-3`)](https://github.com/ByteDance-Seed/Depth-Anything-3)
- **Core Idea:** Uses a single plain transformer (DINOv2 backbone) with a unified **depth-ray representation** ($\mathbf{P} = \mathbf{t} + D(u,v)\,\mathbf{d}$) to jointly recover multi-view depth and camera poses, including a streaming mode (`DA3-Streaming`) under 12 GB VRAM for long videos.
- **Used in:** `huytrao/Video-to-terrain` (where DA3 output is explicitly treated as `da3_estimate` until scaled to meters with `--metres-per-unit`).
- **GPU VRAM:** Small/Base ~6–8 GB; Large ~12–16 GB; Giant ~16–24 GB+; Streaming <12 GB (fits Colab/Kaggle GPUs well).

### 2.3 Metric Depth & Scale Foundation Models (Fixing Monocular Scale Ambiguity)
An ordinary video has an unknown scale factor (1 unit in SfM/VGGT $\neq$ 1 meter in MuJoCo). These papers address zero-shot metric scale and pose recovery:
- **Metric3D v2** (*Geometric Depth Foundation Model*, TPAMI 2024, [arXiv:2404.15506](https://arxiv.org/abs/2404.15506)): Canonical camera space transformation + joint depth-normal prediction across 16M+ images; great for recovering clean ground surface normals and metric focal-length normalization.
- **UniDepthV2** ([arXiv:2502.20110](https://arxiv.org/abs/2502.20110)): Self-promptable camera module predicting dense metric 3D points + uncertainty maps *without* needing camera EXIF intrinsics.
- **MoGe** (*Unlocking Accurate Monocular Geometry Estimation for Open-Domain Images*, [arXiv:2410.19115](https://arxiv.org/abs/2410.19115)): Affine-invariant 3D point maps that preserve sharp edges (curbs, poles, fences) cleanly.
- **Pi3 ($\pi^3$)** (ICLR 2026, [arXiv:2507.13347](https://arxiv.org/abs/2507.13347)): Fully permutation-equivariant multi-view transformer (no fragile reference-frame dependency).
- **MapAnything** ([arXiv:2509.13414](https://arxiv.org/abs/2509.13414)): Unified transformer regressing multi-view depth, local ray maps, poses, and **global metric scale** directly from images.

### 2.4 Classical & Learned-Matching SfM: COLMAP 4.2 + OpenMVS
- **COLMAP** (*Structure-from-Motion Revisited*, Schönberger & Frahm, **CVPR 2016**, [Official Docs (`colmap.github.io`)](https://colmap.github.io/index.html), [`colmap/colmap`](https://github.com/colmap/colmap)) + **OpenMVS** (Cernea, [`cdcseacave/openMVS`](https://github.com/cdcseacave/openMVS)).
- **Used in:** `Gerrythiru/3DGS-3D-Reconstruction-Self-Learning-` as a CPU-only fallback.
- **v4.2 Upgrades:** Adds multi-component global mapping (`GLOMAP`), **LoMa** learned ONNX feature matching (`LOMA_B`/`LOMA_B128`, DINOv2 + CNN descriptors for low-texture/dark walls), AMD ROCm/HIP dense stereo, and a local browser sparse viewer.
- **Why Study It:** Teaches classical bundle adjustment, feature tracks, and why **low reprojection error (0.79 px) does not guarantee good dense geometry** on textureless walls, glass/puddles, or straight-line alley drift.

### 2.5 Metric Scene & Object-Scale Prior Databases (Zero-Tape Calibration)
- **ARKitScenes** ([`apple/ARKitScenes`](https://github.com/apple/ARKitScenes), [arXiv:2111.08484](https://arxiv.org/abs/2111.08484)): ~5,000+ iPhone/iPad LiDAR captures across 1,600+ indoor scenes with stationary laser ground truth and 3D oriented bounding boxes (`dx, dy, dz`).
- **ScanNet / ScanNet++** ([`ScanNet`](http://www.scan-net.org/), [`ScanNet++`](https://kaldir.vc.in.tum.de/scannetpp/)): 1,513+ indoor RGB-D scans and laser-verified meshes with semantic instances and 3D object boxes across rooms, hallways, and stairs.
- **SUN RGB-D** ([`rgbd.cs.princeton.edu`](https://rgbd.cs.princeton.edu/)) & **Matterport3D** ([`niessner.github.io/Matterport`](https://niessner.github.io/Matterport/)): Indoor 3D object bounding volumes and 90 building-scale multi-story captures (stairs, landings, doorways).
- **MetricScenes** & **Architectural Codes (NBC Part 3/4)**: Metric monocular video benchmarks against background scale collapse, paired with standard residential building priors (riser `0.15–0.175 m`, tread `0.27–0.30 m`, flight width `0.90–1.00 m`, door `0.80–0.90 × 2.10 m`) for automatic Stage 2 scaling without manual tape measurements.

---

## Module 3: Surface & Mesh Reconstruction

Once poses and point clouds exist, we need clean surfaces (flat alley floor, crisp curb edges, minimal floating noise).

### 3.1 3D Gaussian Splatting (3DGS)
- **Title:** *3D Gaussian Splatting for Real-Time Radiance Field Rendering*
- **Authors:** Bernhard Kerbl, Georgios Kopanas, Thomas Leimkühler, George Drettakis
- **Venue / Year:** **SIGGRAPH 2023** ([arXiv:2308.04079](https://arxiv.org/abs/2308.04079)) · [GitHub](https://github.com/graphdeco-inria/gaussian-splatting)
- **Core Idea:** Represents a 3D scene as millions of explicit anisotropic 3D Gaussians (position, covariance, opacity, spherical harmonics) rasterized via differentiable tile-based splatting at 100+ FPS.
- **Caveat for Robotics:** Standard 3DGS Gaussians float in thin air and do not enforce flat physical surfaces—making mesh extraction noisy unless regularized.

### 3.2 PGSR (Planar-based Gaussian Splatting)
- **Title:** *PGSR: Planar-based Gaussian Splatting for Efficient and High-Fidelity Surface Reconstruction*
- **Authors:** Danpeng Chen, Hai Li, Weicai Ye, Yifan Wang, Weijian Xie, Shangjin Zhai, Nan Wang, Haomin Liu, Hujun Bao, Guofeng Zhang
- **Venue / Year:** IEEE TVCG / 2024 ([arXiv:2406.06521](https://arxiv.org/abs/2406.06521)) · [GitHub (`zju3dv/PGSR`)](https://github.com/zju3dv/PGSR)
- **Core Idea:** Flattens 3D Gaussians into thin planar disks, adds unbiased depth/normal rendering + single-view and multi-view geometric consistency losses, and compensates for camera exposure shifts across frames.
- **Used in:** `huytrao/Video-to-terrain` (~16–24 GB VRAM typical).
- **Relevance to Us:** Produces much cleaner ground planes and crisp curb/wall edges than vanilla 3DGS, and exposure compensation handles bright-sky-to-shaded-alley transitions.

### 3.3 NKSR (Neural Kernel Surface Reconstruction)
- **Title:** *NKSR: Neural Kernel Surface Reconstruction*
- **Authors:** Jiahui Huang, Zan Gojcic, Matan Atzmon, Or Litany, Sanja Fidler, Francis Williams
- **Venue / Year:** **CVPR 2023** ([arXiv:2305.19590](https://arxiv.org/abs/2305.19590)) · [GitHub (`nv-tlabs/nksr`)](https://github.com/nv-tlabs/nksr)
- **Core Idea:** Uses learned compactly supported neural kernels and sparse linear solvers to reconstruct smooth, watertight meshes directly from noisy oriented point clouds (as used in **GaussGym** on VGGT output).

### 3.4 World Labs Atlas, Spark & Modern 3DGS Tooling
- **World Labs Atlas & Spark (`sparkjsdev/spark`):** [Atlas Blog](https://www.worldlabs.ai/blog/atlas) · [GitHub (`sparkjsdev/spark`)](https://github.com/sparkjsdev/spark). 14B multimodal world model (open weights announced Dec 2026) reconstructing posed RGB-D (`images2PosedRGBD`) and 3DGS worlds from sparse views; Spark (MIT) integrates `SplatMesh` as a first-class Three.js `THREE.Object3D` node alongside polygon meshes.
- **Compact Neural Appearance (`efficient-gaussian-appearance`):** [Project Page](https://fhahlbohm.github.io/efficient-gaussian-appearance/). Compresses view-dependent 3DGS appearance via per-primitive latents + tiny MLP instead of heavy spherical harmonics.
- **Platform Renderers & Non-CUDA Trainers:** **MetalGauss** ([`nandometzger/metal-gauss`](https://github.com/nandometzger/metal-gauss)) for Apple Silicon MPS training, and **NVIDIA `vk_splatting`** ([`nvpro-samples/vk_gaussian_splatting`](https://github.com/nvpro-samples/vk_gaussian_splatting)) for Vulkan RTX/AMD RADV rendering.

---

## Module 4: Semantic Separation, 3D Lifting & Object Completion

To keep MuJoCo collisions stable, the alley floor (`<hfield>`) should be separated from walls, curbs, and discrete obstacles.

### 4.1 SAM 2 & SAM 3 (Segment Anything in Images & Videos)
- **SAM 2** (*Segment Anything in Images and Videos*, Ravi et al., 2024, [arXiv:2408.00714](https://arxiv.org/abs/2408.00714), [`facebookresearch/sam2`](https://github.com/facebookresearch/sam2)): Streaming memory bank propagates masks across video frames consistently.
- **SAM 3** (*Segment Anything with Concepts*, Carion et al., 2025/2026; related SAM3-I [arXiv:2512.04585](https://arxiv.org/abs/2512.04585)): Adds concept/text-prompted segmentation across images and video.
- **Used in:** `huytrao/Video-to-terrain` (SAM 3 with OBB-anchored prompting) and `DanielTong50/3d-visualization` (SAM 3.1 part tracking).

### 4.2 Holi-Spatial & Hunyuan3D & Qwen2.5-VL
- **Holi-Spatial** (*Evolving Video Streams into Holistic 3D Spatial Intelligence*, Visionary-Laboratory, **ICML 2026**, [arXiv:2603.07660](https://arxiv.org/abs/2603.07660), [`Visionary-Laboratory/holi-spatial`](https://github.com/Visionary-Laboratory/holi-spatial)): Combines geometric reconstruction (DA3 + 3DGS/PGSR) with VLM/SAM perception and coarse-to-fine 2D→3D lifting to produce metric 3D oriented bounding boxes (OBBs).
- **Hunyuan3D 2.0 / 2.1** ([arXiv:2501.12202](https://arxiv.org/abs/2501.12202), [arXiv:2506.15442](https://arxiv.org/abs/2506.15442), [`Tencent/Hunyuan3D-2`](https://github.com/Tencent/Hunyuan3D-2)): Generates watertight 3D shapes (~6 GB VRAM in 2.0 shape-only mode) to fill in unobserved back sides of alley props (trash cans, bollards, crates) seen from only one walk-through direction.
- **Qwen2.5-VL** ([arXiv:2502.13923](https://arxiv.org/abs/2502.13923)): VLM used in `Video-to-terrain` to label scene objects before 3D lifting.

---

## Module 5: MuJoCo Physics, Collision Decomposition & Terrain Friction

This is where visual geometry succeeds or fails as a **physical robot simulator**.

### 5.1 CoACD (Collision-Aware Convex Decomposition)
- **Title:** *Approximate Convex Decomposition for 3D Meshes with Collision-Aware Concavity and Tree Search*
- **Authors:** Xinyue Wei, Minghua Liu, Zhan Ling, Hao Su
- **Venue / Year:** **SIGGRAPH 2022** ([arXiv:2205.02961](https://arxiv.org/abs/2205.02961)) · [GitHub (`SarahWeiii/CoACD`)](https://github.com/SarahWeiii/CoACD)
- **Why It Is Critical for MuJoCo:** MuJoCo automatically replaces any single mesh geom with its **convex hull** during collision detection—meaning an alley with two walls and a floor would seal into one solid block! CoACD cuts concave obstacle/wall meshes directly using 3D cutting planes and a collision-aware concavity metric into clean convex sub-parts with zero voxelization artifacts.

### 5.2 Vision-Based Terrain Physical Parameters (Friction & Stiffness)
- **Title:** *Identifying Terrain Physical Parameters from Vision - Towards Physical-Parameter-Aware Locomotion and Navigation*
- **Authors:** Jiaqi Chen, Jonas Frey, Ruyi Zhou, Takahiro Miki, Georg Martius, Marco Hutter (ETH Zurich)
- **Venue / Year:** **IEEE RA-L 2024** ([arXiv:2408.16567](https://arxiv.org/abs/2408.16567)) · [GitHub (`leggedrobotics/physical_terrain_parameter_learning`)](https://github.com/leggedrobotics/physical_terrain_parameter_learning)
- **Core Idea:** Infers terrain friction and stiffness from robot proprioception + geometry in simulation, then uses real-world walking logs as self-supervised labels to predict dense friction/stiffness maps from RGB images.
- **Connection to Our Repo:** Cited directly in GaussGym §5 as the missing piece behind uniform friction; also connects conceptually to our [`slope_test.py`](../slope_test.py) surface-friction experiment if we ever add per-patch friction (dry asphalt vs. wet puddle vs. gravel) to the alley `<hfield>`.

### 5.3 Video-Conditioned Friction & Inverse MuJoCo Physics Identification
- **PhysGenHOI** (*Physics-Conditioned Hand-Object Interaction Video Generation*, Dec 2026, [arXiv:2612.02329v1](https://arxiv.org/html/2612.02329v1) · [Project Page](https://binzhuxie.github.io/PhysGenHOI)): Uses a Physics Agent to build a proxy scene in **MuJoCo**, iteratively refine a physics program across physical parameters (spanning 300 configurations including 64 friction settings, e.g., `0.2` vs `0.9`), verify simulated outcomes, and condition video synthesis on the resulting `PhysState` (0.76 distance change-agreement vs 0.19–0.34 baselines).
- **Extended Friction Models for the Physics Simulation of Servo Actuators** ([arXiv:2410.08650v2](https://arxiv.org/html/2410.08650v2)): Models Coulomb–Viscous actuator/contact friction in MuJoCo and Isaac Gym and identifies friction parameters from recorded motion trajectories for sim-to-real transfer.
- **Track, Articulate, Act** (Sep 2026, [arXiv:2609.19119v1](https://arxiv.org/html/2609.19119v1)): Reconstructs motion trajectories from RGB video and replays contacts in MuJoCo to verify physical plausibility and state transitions.
- **HOForce** (*Motion and Force Reconstruction of Hand-Object Interaction Using a Single-View RGB-D Video*, [arXiv:2611.23871v1](https://arxiv.org/html/2611.23871v1)): Inverse simulation from single-view RGB-D video that optimizes contact/support forces iteratively against MuJoCo dynamics.

### 5.4 Sim-to-Real Survey & MuJoCo Terrain Engineering Rules
- **Survey:** *Sim-to-Real Transfer in Deep Reinforcement Learning for Robotics: a Survey* (Zhao, Queralta, Westerlund, 2020/2021, [arXiv:2009.13303](https://arxiv.org/abs/2009.13303)).
- **Coordinate Invariants (from `huytrao/Video-to-terrain`):** Explicitly validate transforms between OpenCV (`+X` right, `+Y` down, `+Z` forward), OpenGL (`+X` right, `+Y` up, `-Z` forward), and MuJoCo (`+X` forward, `+Y` left, `+Z` up) with $\det(R) = +1.0 \pm 10^{-5}$.
- **MuJoCo `<hfield>` & Contact Rules:**
  - MuJoCo caps heightfield contacts at **9 contact points per geom**; smooth noisy depth grids before exporting `<hfield>` so quadruped feet do not snag or sink.
  - Use `<option integrator="implicitfast"/>` and appropriate timesteps (`0.001`–`0.002` s) to prevent mesh/hfield contact jitter.
  - Remember **MJX / MuJoCo Warp** GPU backends constrain mesh-to-mesh collisions relative to CPU MuJoCo, whereas `<hfield>` + convex primitives/CoACD + quadruped spherical foot geoms run cleanly on local CPU MuJoCo.

---

## Suggested Study Order (Before & While Implementing)

1. **Start with the system papers:** Read **GaussGym** (`arXiv:2510.15352`) §1–3 & §5, and skim **huytrao/Video-to-terrain**'s pipeline stages to see how pose → surface → `<hfield>` + obstacles → MJCF fit together.
2. **Understand the geometry front-end:** Read **VGGT** (`arXiv:2503.11651`) or **Depth Anything 3** (`arXiv:2511.10647`) to understand how a transformer predicts camera extrinsics + depth rays from raw video without COLMAP, and check **MapAnything** (`arXiv:2509.13414`) for metric scale.
3. **Understand MuJoCo collision constraints:** Read **CoACD** (`arXiv:2205.02961`) §1–3 and MuJoCo `<hfield>` / `<mesh>` modeling docs so you know *why* we split walkable ground from wall/obstacle colliders.
4. **Optional deep dives as we expand:** Read **PGSR** (`arXiv:2406.06521`) for cleaner planar meshes, **MuJoCo Playground** (`arXiv:2502.08844`) + **MuGS** for RL/3DGS rendering, and **Chen et al.** (`arXiv:2408.16567`) for visual terrain friction.
