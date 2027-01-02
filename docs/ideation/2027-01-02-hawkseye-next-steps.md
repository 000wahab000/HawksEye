# HawksEye — Ranked Improvement Ideas (2027-01-02)

Grounded in the repo state, `docs/research-papers.md`, the deferred list in the
original plan (`docs/plans/2026-12-25-0152-*.md`), and field developments in the
last ~30 days (Dec 2026 – Jan 2027).

## What HawksEye is

Single phone video of an alley/staircase → Depth Anything 3 (poses + depth, on a
Colab T4) → metric scale → leveled heightfield + box walls → MJCF scene →
flat-ground gate → walking eval with a bundled Unitree Go1 (Brax PPO,
`Go1JoystickFlatTerrain`, 48-dim obs) or Go2 (ONNX). Staged, file-backed, rerunnable
from any stage. Honest evaluation: currently neither robot climbs the stairs —
Go1 passes the displacement gate mostly by sliding sideways and leaning on a wall.

## Axes considered

1. Reconstruction & scale fidelity (Stages 1–2)
2. Scene/terrain physics fidelity (Stages 2–3)
3. Locomotion capability & eval honesty (Stages 4–5)
4. Tooling freshness / engineering

## Ranked ideas (impact × effort)

### 1. Swap in a rough-terrain Go1 policy — highest impact, lowest effort
The bundled policy is `Go1JoystickFlatTerrain`; MuJoCo Playground ships a
`Go1JoystickRoughTerrain` environment with the *same* 48-dim observation /
12-dim action contract. A rough-terrain-trained checkpoint is a near drop-in
replacement for `assets/unitree_go1_policy/go1_ppo_params.npz` and would flip
the headline limitation (no stair climbing) without touching the controller.
Community stairs-climbing Go1 weights also exist (teacher→student distilled,
e.g. HF `ANANT786/go1-locomotion-teacher-student`). Cost: find/export weights,
keep the NumPy PPO inference path, re-run stage4+5.

### 2. Lock physics to MuJoCo 4.2.0 and re-baseline
`uv.lock` already resolves 4.2.0 (released 2026-12-16) but `pyproject.toml` says
`mujoco>=3.1`. 4.2.0 rewrote nativeCCD heightfield collisions — exterior-face
projection, coplanar-seam leaning filter, contact dedup, multiccd for hfield
prisms — and the release notes warn it *changes contact sets on existing
heightfield models*. Stair edges are exactly where these fixes bite. Pin
`mujoco>=4.2,<4.3` (or document the floor), re-run stage5, re-freeze pass marks.
Also gains faster `mj_rayHfield` for terrain probing.

### 3. Direct metric scale from DA3 Nested/Metric checkpoints
Auto-scale currently stitches 4 priors (camera height, corridor width, stair
riser...). `DA3NESTED-GIANT-LARGE-1.1` outputs metric-scale geometry directly;
`DA3METRIC-LARGE` gives metric depth. The T4 plan (KTD1) already accounts for
chunking the Giant model. Keep prior-based auto-scale as fallback and
cross-validation; upgrades the calibration from "approximate, unvalidated" to
model-predicted + holdout-verified.

### 4. Path-following commands
Controller commands only forward `vx`. Project the camera trajectory into a
waypoint spline (already in `poses.json`) and command `(vx, vy, ω)` so the robot
follows real alley turns; eval reports progress *along the path*, not raw
displacement. Makes non-straight alleys meaningful and fixes the "slide
sideways and still pass" loophole structurally.

### 5. Discrete obstacles via primitive fitting (SAM 3 → boxes/CoACD)
Docs already map this (Module 4). SAM 3 masks → point clusters → fitted convex
boxes (same machinery as wall fitting) or CoACD parts for bins/bollards/railings.
CRISP (ICLR 2026) validates ~50 convex primitives as sim-ready geometry.

### 6. Per-material friction
`runs/` already contains acrylic/felt/sandpaper/wood slope clips — clear intent.
v1: distinct friction on walls vs floor (already per-geom). v2: classify terrain
patches and split the hfield into per-material geoms (friction is per-geom in
MuJoCo; per-cell isn't supported). Vision→friction (ETH RA-L 2024) stays v2 per
the plan's scope boundary.

### 7. Portability + CI hygiene
- `compile_report.json` stores absolute paths → store relative, resolve at load.
- CI smoke test: bundled bundle + stages 2–5 run CPU-only in seconds.
- `-1.1` DA3 checkpoints are already default — keep notebook pinned to them.

## Rejected / parked

- **Full 3DGS photoreal rendering (MuGS)** — cosmetic; doesn't move eval.
  Deferred R7 stays deferred.
- **VGGT swap** — DA3-1.1 ≈ VGGT; churn without gain.
- **In-scene RL training (GaussGym-style)** — the real endgame (SplatSlopes,
  Dec 2026, shows +23pp success from test-time finetuning in reconstructed
  scenes) but needs MJX/GPU training loop. Realistic version is idea #1 first,
  then finetune the rough policy inside *this* scene later.
- **A1/humanoids** — scope creep until quadruped eval is meaningful.
- **Overhangs/multi-floor** — fundamental hfield limit; needs mesh terrain
  (PGSR/NKSR). Park until a real scene demands it.
