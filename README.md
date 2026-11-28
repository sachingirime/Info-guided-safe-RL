<div align="center">

# Information-Guided Safe Reinforcement Learning for Autonomous Gas Source Localization using sUAS

**[Sachin Giri](https://github.com/sachingirime), Thomas Zhao, Matthew Huynh, YangQuan Chen**

University of California, Merced

[![arXiv](https://img.shields.io/badge/arXiv-2609.05569-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2609.05569)
[![Video](https://img.shields.io/badge/Video-YouTube-FF0000?logo=youtube&logoColor=white)](https://youtu.be/etPAydxxQGs)
[![Models](https://img.shields.io/badge/Models-Kaggle-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/models/sachingiri348/info-guided-safe-rl)
[![NVIDIA Warp](https://img.shields.io/badge/GPU-NVIDIA%20Warp-76B900?logo=nvidia&logoColor=white)](https://nvidia.github.io/warp/stable/)

</div>

<p align="center">
  <a href="https://youtu.be/etPAydxxQGs"><img src="assets/paper/stage3_mobile_source.gif" width="80%" alt="Stage 3 agent tracking a mobile source"/></a>
  <br/><em>The Stage 3 agent tracks a drifting methane source through a turbulent plume while the RCBF safety layer keeps it clear of obstacles (click for the full video).</em>
</p>

## Abstract

The autonomous localization of fugitive gas emissions using small Unmanned Aircraft Systems (sUAS) constitutes a fundamentally ill-posed inverse problem. In turbulent atmospheric boundary layers, highly intermittent scalar concentration fields violate the assumptions of classical gradient-based navigation, causing data-driven estimators to suffer from severe noise and spurious local minima. To address these challenges, we introduce an Information-Guided Safe Reinforcement Learning framework evaluated within a custom, GPU-accelerated 3D simulation environment coupling an Eulerian wind solver with a Lagrangian puff dispersion model. We identify a critical vulnerability in deterministic information-seeking planners—a Gramian bias where agents act greedily upon flawed early estimates, starving the estimator of spatial diversity. To systematically break this degeneracy, our architecture integrates a classical empirical observability Gramian (EMGR) planner with a learned Soft Actor-Critic (SAC) exploratory policy. A deterministic meta-supervisor actively monitors estimator reliability via Kullback-Leibler (KL) divergence, dynamically blending deterministic exploitation with learned exploration to steer the sUAS into high-information zones. Trained via a progressive curriculum and safeguarded by a strictly enforced Robust Control Barrier Function (RCBF), our RL framework achieves nearly 80% localization success on complex, mobile sources—drastically outperforming classical baselines (∼30%)—while ensuring zero safety violations.

## Method

<img align="right" src="assets/paper/sim_3d_render.jpg" width="40%" alt="3D simulation environment"/>

At each step the pipeline runs:

**sensor → MLE + particle filter → fused estimate θ̂ → EMGR planner + SAC policy → meta-supervisor blend → RCBF safety filter → sUAS**

- **Estimation.** A sliding-window MLE and a particle filter estimate the source location. A KL-divergence mismatch detector checks how reliable the MLE is.
- **EMGR planner.** It steers toward the most observable waypoint. Planning around a wrong early estimate traps it there, which the paper calls *Gramian bias*.
- **Meta-supervisor.** It blends the EMGR velocity with a learned **Soft Actor-Critic** exploration policy. The blend weight rises with the KL alarm, proximity to θ̂, and plume loss.
- **RCBF.** A robust control barrier function, solved as a QP with OSQP, keeps every command collision-free under bounded disturbances.
- **Curriculum.** Training has three stages: a static source in a small region, a static source anywhere in the domain, then a mobile source.

<br clear="right"/>

## Results

100 episodes per method in a 256 × 128 × 128 m domain with 3–5 obstacles. An episode succeeds when the sUAS gets within 5 m of the source.

| Method | Success ↑ | Median final distance [5th, 95th] | Median steps ↓ | Safety violations |
|---|:---:|:---:|:---:|:---:|
| MLE + EMGR (baseline) | 30.4% | 24.3 [4.7, 135.8] m | 1173 | 0 |
| MLE + EMGR + PF + KL (ablation) | 32.1% | 25.0 [4.8, 159.3] m | 2000 | 0 |
| **Stage 1** (static, small spawn) | **98.8%** | 4.9 [4.7, 5.0] m | **256** | 0 |
| **Stage 2** (static, full domain) | **79.3%** | 4.9 [4.7, 43.8] m | 310 | 0 |
| **Stage 3** (mobile source) | **78.6%** | 4.8 [4.5, 59.2] m | 276 | 0 |

<p align="center">
  <img src="assets/paper/distance_to_source.png" width="45%" alt="Median distance to source"/>
  <img src="assets/paper/cumulative_success.png" width="48%" alt="Cumulative success rate"/>
</p>

The RL agents get within 5 m in under 300 steps, while both baselines stall above 20 m because of the Gramian bias. The RCBF is active in 84–89% of RL steps, and the minimum barrier margin never drops below 2.54 m.

## Reproducing the paper

The paper's results come from the simulator at tag [`pre-fix`](https://github.com/sachingirime/Info-guided-safe-RL/tree/pre-fix). The [`paper/`](paper) folder is self-contained: it holds the full method code together with that exact simulator version.

```bash
cd paper
pip install -r requirements.txt                    # CUDA GPU required (NVIDIA Warp)

python run_planner.py --episodes 100 --seed 42     # classical MLE+EMGR baseline
python tune_alpha.py                               # grid search for the fractional wind-filter order α
python train_rl.py --episodes 500                  # Meta-SAC training (Stage 2 default: static, full domain)
python train_rl.py --episodes 500 --mobile --load-ckpt checkpoints/meta_sac_latest.pt   # Stage 3
python eval_curriculum.py --episodes 100 --seed 42 # baselines + 3 stages → tables & figures in eval_results/
```

Pretrained Stage 1–3 policies are on [Kaggle Models](https://www.kaggle.com/models/sachingiri348/info-guided-safe-rl). Place them in `paper/checkpoints/models/` to run `eval_curriculum.py` without training. For Stage 1, restrict `SOURCE_XY_MIN/MAX` in `paper/gaussian_puff_env.py` to `[88, 44]`–`[168, 84]` (and `SOURCE_Z_MAX = 8`), as listed in `eval_curriculum.py`.

| File | Role |
|---|---|
| `emgr_planner.py` | EMGR planner, perimeter sweep and Lévy-flight search |
| `emgr_reward.py` | MLE, particle filter, KL mismatch, Gramians, Wasserstein reward |
| `sac_agent.py` | Soft Actor-Critic (twin Q, auto-tuned temperature) |
| `safety_layer.py` | Robust CBF quadratic program (OSQP) |
| `train_rl.py`, `train.py` | Meta-supervisor blending and curriculum training loop |
| `eval_curriculum.py`, `plot_publication.py` | Evaluation and paper figures |
| `run_planner.py`, `tune_alpha.py` | Classical baseline, α grid search |
| `gaussian_puff_env.py`, `stable_fluid_3d.py` | Simulator at tag `pre-fix` (the paper version) |

## Simulator (current version)

The repository root holds the **current, validated simulator (v1.1)**. It has been improved since the paper (see [Physics changes since `pre-fix`](#physics-changes-since-pre-fix)). Use it for new work, and use `paper/` to reproduce the paper.

A GPU-accelerated [Gymnasium](https://gymnasium.farama.org/) environment for **drone-based gas source localization** in 3D turbulent wind fields.

Built on [NVIDIA Warp](https://developer.nvidia.com/warp), the environment couples an Eulerian Stable Fluids wind solver with a Lagrangian Gaussian Puff dispersion model to produce physically realistic methane plume dynamics at interactive rates.

### Features

- **GPU-accelerated 3D fluid simulation** via NVIDIA Warp (64x32x32 grid, 4 m cells, 256x128x128 m domain)
- **Lagrangian Gaussian puff model** (up to 10240 puffs in the env): RK2 advection on the resolved wind plus a two-scale Lagrangian stochastic model (v1.1: surface-layer similarity turbulence per puff + coherent convective eddies), ground image, line-of-sight occlusion by obstacles. Validated against Prairie Grass field data and an outdoor odor-plume dataset (`bench/RESULTS_v11.md`)
- **Pasquill-Gifford stability classes** (A-G) for turbulent diffusivity, shear exponent and lapse rate
- **Methane sensor model** with bias, noise, first-order lag and soft sigmoid detection
- **Mobile gas source** with Ornstein-Uhlenbeck drift
- **Obstacle support** (sphere and cuboid primitives with SDF-based boundary conditions)
- **Standard Gymnasium API** (`reset`, `step`, `observation_space`, `action_space`)

### Observation Space (10D + optional info map)

| Index | Name | Description |
|-------|------|-------------|
| 0-2 | `p_norm` | Drone position / domain size |
| 3-5 | `w_norm` | Local wind vector, `clip(w / 5 m/s, -1, 1) * 0.5 + 0.5` |
| 6 | `c_norm` | Soft log1p concentration (sensor reading minus bias) |
| 7 | `c_detected` | Sigmoid detection confidence around the 3σ noise floor |
| 8 | `zeta_inv` | EMGR observability metric (injected with `set_zeta_inv`) |
| 9 | `d_mle` | Distance to the MLE source estimate / domain diagonal (injected with `set_theta_hat`; 1.0 until set). Not a concentration. |
| 10… | info map | Optional EMGR information-map channels (`info_map_size`) |

### Action Space

Continuous velocity command in R^3, clipped to [-V_MAX, V_MAX] with **V_MAX = 10 m/s** (DT = 0.1 s).

### Installation

```bash
pip install -r requirements.txt pytest   # pyvista only for realtime_viz.py
```

Requires a CUDA-capable GPU for the Warp fluid solver.

### Quick Start

```python
from gaussian_puff_env import GaussianPuffEnv

env = GaussianPuffEnv()
obs, info = env.reset(seed=42)    # advances WARMUP_S = 120 s so the plume is developed

for _ in range(200):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        break

env.close()
```

`CONVERGE_DIST = 0.0`: the RL setting never terminates on distance to the source. Planner runs use their own convergence radius.

#### Simulator options

Extra keyword arguments to `GaussianPuffEnv(...)` are passed to `HybridFluidPuffSimulation`. Defaults are the fixed physics.

| Argument | Default | Meaning |
|---|---|---|
| `seed` | `wind_seed` | Puff-noise RNG seed (the env derives one per episode from its RNG) |
| `K_rel` | `0.05` | m²/s, relative puff growth σ² = σ₀² + 2·K_rel·age (σ₀ = `SIGMA_0` = 1 m) |
| `shared_eddies` | `True` | Meandering-plume model (Gifford 1959): successive puffs' release velocities correlated over the Eulerian time scale T_E, so the plume meanders coherently. `False` = independent puff noise (GADEN-equivalent) |
| `hp_gamma` | `0.6` | γ in the Hay–Pasquill ratio T_L/T_E = γ/i |
| `stability_class` | `"D"` | PG class A–F (set via the env's `stability_class`) |
| `drag_compensation` | `True` | Target scaled in the ground-drag layers so the realised mean wind follows the power law (realised 10 m wind = `wind_base_speed`) |
| `wind_preset` | `"calibrated"` | `"calibrated"` (small resolved fluctuations, ≲3° meander) or `"meandering"` (pre-LSM amplitudes, harder RL) |
| `turb_scale` | from preset | Multiplies all stochastic resolved-wind amplitudes |
| `buoyancy_mode` | `"none"` | `"none"` (neutral gas) or `"rise"` |
| `w_rise0` | `0.0` | Initial rise speed (m/s) for `"rise"`; decays as (σ₀/σ)³ |
| `ground_drag_rate` | `2.4` | 1/s, ground drag in the lowest 3 cells |
| `release_jitter` | `0.0` | m, std of release-position noise |
| `enable_turbulence` | `True` | Coarse OU field and the three OU turbulence layers |
| `enable_gusts` | `True` | Gust model |
| `steady_wind` | `False` | Remove all wind randomness (validation) |
| `shear_exponent` | `None` | Override the PG power-law shear exponent |
| `use_los` | `True` | Line-of-sight occlusion of puffs by obstacles |
| `use_grid_gas` | `False` | Legacy Eulerian gas field + source jet (pre-fix figures only) |
| `legacy_emission` | `False` | Legacy two puffs per interval (pre-fix figures only) |

Env-only arguments: `warmup_s` (default 120 s), `wind_noise` (default `True`: OU anemometer turbulence with the class σ and `wind_noise_tau` = 1 s).

### Testing and validation

```bash
./run_all_tests.sh                        # pytest suite, fast tests (~2 min); writes tests/report.json
./run_all_tests.sh --slow                 # everything incl. long runs (~30 min on a 4090)
python test_env.py                        # core unit tests (~10 s)
python validation/diag_state.py           # before/after state diagnostic
python validation/validate_sim.py         # V0-V8 (~25 min on a 4090), writes validation/results.json + validation/figs/
python validation/fit_tl.py               # refit the T_L table (validation/tl_fit.json)
python realtime_viz.py --headless         # paper figures in figures/ (gitignored)
python validation/make_before_figure.py --prefix <checkout of tag pre-fix>
```

Validation summary, v1.1 (the env defaults; `bench/RESULTS_v11.md`, `validation/results_v11.json`):
- **Prairie Grass** (64 runs, measured met, nothing fitted to it): FAC2 0.85 for arc-max C/Q, 1.00 for CWIC/Q and 0.98 for σ_y.
- **Outdoor whiff timing:** 2–2.4× closer to field data than v1.0.
- **Sensor wind:** σ_θ 13–26° (field 11–32°).
- **Speed:** 35× real time with a query per step (hash-grid query).

**Scope:** the validation covers open terrain. Obstacles are unvalidated geometry: they give occlusion, line of sight and RL safety constraints. The inviscid 4 m wind solver gives only qualitative wakes.

v1.0 (`HybridFluidPuffSimulation` defaults, Briggs-fitted): V1 analytic plume within 5%; V3 within ×[0.76, 1.49] of Briggs D; 30–47× real time (`validation/results.json`).

```bash
python validation/validate_v11.py --only V3,V5,V7     # v1.1 V3/V4 (Briggs as reference), V5, V7
```

### Environment Details

#### Wind Field
Inviscid Stable Fluids on a 64x32x32 grid (4 m cells): semi-Lagrangian advection and a pressure projection (Red-Black SOR, 25 iterations), relaxed toward a stochastic target wind with time constant 1/α ≈ 0.33 s. The target is an OU mean wind, three OU turbulence layers, a coarse OU spatial perturbation field and Poisson gusts, shaped by a power-law shear profile u(z) = U_ref·(z/10 m)^α (U_ref = base speed at 10 m). Obstacles are solid cells (u = 0) with Neumann pressure; the ground has w = 0 and dt-scaled drag; open faces have p = 0.

#### Gas Dispersion
Lagrangian Gaussian puffs, one per `PUFF_PERIOD` with mass Q·`PUFF_PERIOD`:
- RK2 advection on the trilinearly interpolated wind; below the first cell centre (2 m) the power-law profile is continued to 0.1 m (`subgrid_wind`)
- **v1.1 (env default, `surface_layer=True`): small-scale turbulence.** Each puff carries an independent velocity from surface-layer similarity theory:
  - σ_u,v,w = (2.4, 1.9, 1.25)u*, with σ_w(z) enhanced in unstable conditions;
  - ε(z) = u*³/(κz)·φ_ε;
  - T_i(z) = 2σ_i²/(C₀ε), C₀ = 3.125;
  - Thomson (1987) well-mixed drift.
- **v1.1: large-scale turbulence.** Convective lateral eddies (unstable classes) are shared by successive puffs (coherent meander, T_E = T_L·i/γ).
- **v1.1: met inputs.** u*, L and z_i come from the class, U₁₀ and z₀ (Golder 1972), or are passed measured via `met=`.
- **v1.0 (`surface_layer=False`):** one homogeneous OU velocity per puff, σ = a·U with T_L fitted to Briggs (`validation/fit_tl.py`), plus release-correlated meander.
- Relative dispersion: puff growth σ² = σ₀² + 2·K_rel·age (v1.1: σ₀ = 0.3 m, K_rel = 0.01 m²/s; v1.0: 1 m, 0.05 m²/s)
- Ground reflection by the method of images; removal at the open domain faces
- Obstacles: puffs pushed 2 m out of solids; line-of-sight occlusion from puff centre to the sample point
- Buoyancy off by default; optional decaying rise velocity for methane

#### Sensor Model
TDLAS-style methane sensor: bias 1e-4 kg/m³, Gaussian noise σ = 1e-4 kg/m³, first-order lag τ = 1 s, detection threshold 3e-4 kg/m³ (3σ), normalisation ceiling 0.1 kg/m³. Anemometer (v1.1): the sum of
- the resolved wind;
- the coherent eddy velocity that moves the plume, lagged by the advection time from the source;
- local small-scale surface-layer turbulence (σ_i(z), T_i(z)).

### Physics changes since `pre-fix`

Tag `pre-fix` = commit `1d30cdb`. Branch `sim-fix` changes:

1. **Sensor reads puffs only.** The Eulerian grid gas (25-60% of sensed concentration depending on the definition) and the source momentum jet (6.5 m/s updraft at the source) are off; `use_grid_gas=True` restores them.
2. **Grid convention.** All samplers use cell centres (`p/dx − 0.5`), matching the obstacle mask and shear profile (pre-fix puffs and the env saw the wind shifted 2 m on every axis), and clamp to the grid edge correctly.
3. **Emission.** One puff per interval (was two → 2Q), no release jitter (was 1.5 m), fixed emission schedule (float drift emitted every 7 frames at 0.2 s → Q 14% low), per-puff mass, overwrite/exit counters.
4. **Seeded RNG.** Warp `rand_init`/`randn` per puff and step replaces a hash with correlated axes.
5. **Dispersion.** Pre-fix used the full K for both puff growth and a centroid random walk (σ₀² + 4K·t), and the class-D K row did not follow its own formula. Now: per-puff OU turbulent velocity calibrated to Briggs (A–F) with release-correlated meander, relative growth K_rel = 0.05 m²/s, σ₀ = 1 m; resolved-wind turbulence ×0.1 (`wind_preset="calibrated"`); shear referenced to 10 m instead of the 128 m domain top.
6. **Buoyancy.** Off by default; `"rise"` is a decaying velocity. Pre-fix added the 4.55 m/s² methane acceleration as a velocity (median puff height 37 m for a 10 m source).
7. **Ground drag** scaled by dt (was per frame).
8. **Line-of-sight occlusion**: gas no longer leaks through obstacles.
9. **Gusts** are a Poisson process with the stated mean interval (pre-fix fired every ~3 s, active 69% of the time).
10. **Env**: per-episode puff seed, obstacles placed before a 120 s warm-up (was 0.33 s, after the plume started), `N_PUFFS` 1024 → 2560 (1024 overwrote up to 16% of emitted puffs per episode), `CONC_SIG_CEIL` 5e-3 → 0.1 kg/m³, anemometer turbulence, corrected docstrings.

Full list with old/new values: [CHANGELOG.md](CHANGELOG.md).

## Citation

```bibtex
@misc{giri2026infoguided,
  title         = {Information-Guided Safe Reinforcement Learning for Autonomous Gas Source Localization using {sUAS}},
  author        = {Giri, Sachin and Zhao, Thomas and Huynh, Matthew and Chen, YangQuan},
  year          = {2026},
  eprint        = {2609.05569},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2609.05569}
}
```

## Acknowledgements

The authors were supported by the Center for Methane Emission Research and Innovation (CMERI) through the Climate Action Seed Funds grant at the University of California, Merced (2023–2026).

## License

MIT License
