# Project References: Video-to-3D Real-to-Sim in MuJoCo

> **Study Guide:** For the full paper-by-paper breakdown (verified arXiv IDs, authors, VRAM budgets, MuJoCo collision math, and suggested reading order), see [docs/research-papers.md](./research-papers.md).

**Core Project Idea:** Take one ordinary monocular video (such as walking down an alley with a phone—no LiDAR or special hardware), recover the camera path and 3D scene geometry, convert the ground into navigable collision terrain in MuJoCo, and place/simulate a robot inside that reconstructed world.

---

## 1. Research Paper: GaussGym

- **Title:** *GaussGym: An Open-Source Real-to-Sim Framework for Learning Locomotion from Pixels*
- **Authors:** Alejandro Escontrela, Justin Kerr, Arthur Allshire, Jonas Frey, Rocky Duan, Carmelo Sferrazza, Pieter Abbeel (UC Berkeley, ETH Zurich, Amazon FAR)
- **Paper:** [arXiv:2510.15352v1](https://arxiv.org/abs/2510.15352) (17 Oct 2025)
- **Project Page & Code:** [escontrela.me/gauss_gym](https://escontrela.me/gauss_gym/) · [github.com/escontra/gauss_gym](https://github.com/escontra/gauss_gym)

### Key Technical Ideas
- **Single-stage visual geometry ingestion:** Standardizes smartphone scans, datasets (ARKitScenes, GrandTour), and generative video outputs into a gravity-aligned frame using **VGGT** (Visual Geometry Grounded Transformer) to estimate camera intrinsics, extrinsics, dense point clouds, and surface normals.
- **Dual physics + photorealistic rendering:** Uses **NKSR** (Neural Kernel Surface Reconstruction) on VGGT point clouds + normals to extract the physics collision mesh, while initializing **3D Gaussian Splats (3DGS)** directly from the same VGGT point clouds so visual and physical geometry are aligned in one shared global frame.
- **Sim-to-real visual training insights:** Decouples camera render rate (10 Hz) from physics/control rate (50 Hz), simulates camera motion blur via velocity-offset alpha blending, and uses an **auxiliary 3D voxel/terrain height reconstruction loss** (DINOv2 + LSTM encoder) so RGB policies infer 3D geometry instead of collapsing on pixels alone.
- **Known limitation (§5):** Reconstructed assets are initialized with uniform physical parameters (e.g., uniform friction), so visual appearance ("how it looks") is not yet coupled to contact physics ("how it feels" on ice, mud, or slopes).

### Why It Is Relevant to Our Project
GaussGym provides the reference architecture for going from unposed monocular RGB video to a gravity-aligned, physically collidable simulation world. Its VGGT → point cloud/normals → collision mesh + 3DGS split is a clean blueprint for our alley-walk-to-MuJoCo pipeline, and its uniform-friction limitation highlights why estimating or separating walkable terrain from obstacles matters when deploying a real robot.

---

## 2. GitHub: `Gerrythiru/3DGS-3D-Reconstruction-Self-Learning-`

- **Repository:** [github.com/Gerrythiru/3DGS-3D-Reconstruction-Self-Learning-](https://github.com/Gerrythiru/3DGS-3D-Reconstruction-Self-Learning-)
- **Focus:** *Real → Sim → Real: 3D Scene Reconstruction for MuJoCo* (no-NVIDIA-GPU edition)

### What It Does
Implements the first 5 stages of a phone-video-to-MuJoCo loop (`Capture → COLMAP → OpenMVS → Blender → MuJoCo`) on a CPU-only laptop:
1. Evenly samples frames from a phone video (`scripts/extract_frames.py`).
2. Runs sparse SfM with **COLMAP** (`feature_extractor`, CPU `exhaustive_matcher`, `mapper`, `image_undistorter`).
3. Runs dense reconstruction and meshing on CPU with **OpenMVS** (`InterfaceCOLMAP → DensifyPointCloud → ReconstructMesh`).
4. Decimates and cleans the dense `.ply` mesh in headless **Blender** to export `scene.obj` for MuJoCo.

### Why It Is Relevant to Our Project
- **CPU/laptop baseline:** Proves a working phone-video-to-MuJoCo geometry path without requiring a high-end local GPU (and documents concrete pitfalls: COLMAP dense requires CUDA, SiftGPU's 16,384-match crash is avoided with `--FeatureMatching.use_gpu 0`, and `trimesh` fails on OpenMVS `.ply` list properties so `plyfile` is needed).
- **Failure-mode lessons for alley walks:** Demonstrates empirically why large low-texture/reflective scenes can show deceptive low COLMAP reprojection error (~0.79 px) while still suffering pose drift and doubled walls—a key warning for long forward-walking alley captures.

---

## 5. Additional Reconstruction, Splatting & Viewer Resources

- **COLMAP (v4.2+):** [colmap.github.io](https://colmap.github.io/index.html) · [GitHub (`colmap/colmap`)](https://github.com/colmap/colmap). General-purpose SfM and MVS pipeline; v4.2 adds multi-component global mapping (`GLOMAP`), `LoMa` learned ONNX feature matching (`LOMA_B` / `LOMA_B128`), AMD ROCm/HIP dense stereo, and a built-in local sparse viewer. Useful as a learned-matching SfM upgrade when feed-forward poses drift on dark or repetitive indoor stairs/corridors.
- **World Labs Atlas & Spark (`sparkjsdev/spark`):** [Atlas Blog](https://www.worldlabs.ai/blog/atlas) · [GitHub (`sparkjsdev/spark`)](https://github.com/sparkjsdev/spark). Atlas generates/reconstructs explorable 3DGS worlds from sparse images, while **Spark** (MIT) is an open-source Three.js + WebGL2 Gaussian splat renderer treating `SplatMesh` as a standard `THREE.Object3D` alongside polygon meshes—useful for an interactive browser viewer inspecting reconstructed splats next to MuJoCo collision walls.
- **MetalGauss (`nandometzger/metal-gauss`):** [GitHub (`nandometzger/metal-gauss`)](https://github.com/nandometzger/metal-gauss). CUDA-free, Metal-native differentiable 3D Gaussian Splatting optimizer for Apple Silicon (`PyTorch MPS`), useful as a non-CUDA 3DGS reference if running local Gaussian refinement on macOS.
- **Compact Neural Appearance Models for 3DGS:** [Project Page (`fhahlbohm.github.io/efficient-gaussian-appearance`)](https://fhahlbohm.github.io/efficient-gaussian-appearance/). Replaces bulky spherical-harmonic coefficients with compact per-primitive latent codes + tiny shared MLP, relevant if v2 adds memory-bounded 3DGS rendering (`R7`).
- **3DGS Engine & Renderer Ecosystem:** [RadianceFields Engine Support Matrix](https://radiancefields.com/3d-gaussian-splatting-engine-support) and **NVIDIA `vk_splatting`** (Vulkan rasterizer supporting RTX & AMD RADV) for tracking cross-platform 3DGS viewer compatibility.

---

## 3. GitHub: `huytrao/Video-to-terrain`

- **Repository:** [github.com/huytrao/Video-to-terrain](https://github.com/huytrao/Video-to-terrain#demo-videos)
- **Focus:** *Monocular RGB video → 3D reconstruction → terrain and robot simulation (MuJoCo)*

### What It Does
An end-to-end pipeline converting monocular RGB video into a MuJoCo-ready environment:
- **Geometry:** Estimates depth and poses with **Depth Anything 3 (DA3)** and optimizes planar 3D Gaussians (**PGSR**) to fuse a watertight surface mesh.
- **Semantic object extraction:** Combines VLM labels, **SAM 3** masks, Holi-Spatial 3D lifting, and **Hunyuan3D** object completion to separate dynamic/static objects from the ground.
- **Collision & Terrain Export:** Converts ground geometry into a MuJoCo **heightfield (`hfield`)** plus clean wall/object collision primitives and compiles a complete **MJCF (`.xml`)** scene.
- **Verification & Compute Offload:** Includes local geometry/pose regression tests (`make test`), MuJoCo locomotion/contact sanity checks, an HTML visual report server, and an offline **Kaggle GPU kernel** workflow (`make kaggle-deploy`) for heavy reconstruction stages.

### Why It Is Relevant to Our Project
This is the closest direct architectural reference to our goal. It specifically solves the hardest MuJoCo real-to-sim engineering problems we will face:
1. Separating walkable ground (`hfield` terrain) from obstacles/walls instead of feeding one noisy triangle soup directly into MuJoCo contacts.
2. Splitting heavy GPU inference (DA3 / PGSR / SAM3) to remote compute while keeping MuJoCo scene assembly, collision validation, and regression tests lightweight and runnable locally.
3. Providing a concrete verification mindset (coordinate frame checks, contact sanity checks, and robot heading/locomotion playback).

---

## 4. GitHub: `DanielTong50/3d-visualization` (Darius)

- **Repository:** [github.com/DanielTong50/3d-visualization](https://github.com/DanielTong50/3d-visualization)
- **Focus:** *Assembly graph parsing, SAM 3.1 part tracking in video, HMM decoding, and Three.js 3D guidance*

### What It Does
Turns static manuals and build videos into structured 3D interactive guidance:
- Parses structured scenes/parts and spatial constraints into a typed graph using a VLM under JSON-schema constraints.
- Tracks individual parts across video frames via **SAM 3.1** + re-prompting, and fuses temporal state with an HMM.
- Serves an interactive **Python + FastAPI + Three.js** web 3D visualizer with cloud GPU execution via **Modal** and automated stored-run CI evaluation (`86` tests).

### Why It Is Relevant to Our Project
While its domain is furniture assembly rather than outdoor locomotion, three engineering patterns directly strengthen our project:
1. **Interactive Web 3D Visualization (Three.js + FastAPI):** A clean pattern for inspecting reconstructed camera trajectories, terrain heightfields, and obstacle bounding boxes before or alongside MuJoCo launch.
2. **Remote GPU Execution (Modal):** A practical alternative/complement to local GPUs or Kaggle for running heavy video-to-3D foundation models on demand.
3. **Structured Object Decomposition & Reproducible Eval:** Shows how combining SAM-based video mask tracking with schema-validated metadata and deterministic regression fixtures keeps a multi-model video pipeline testable.
