# #!/usr/bin/env python3
# """
# Curriculum evaluation script.
#   - Baseline 1: EMGR + MLE only (no PF, no KL, no RL)
#   - Baseline 2: EMGR + MLE + PF + KL (no RL)  [ablation]
#   - Stage 1-3:  Full hybrid RL system

# Evaluates each in its exact training environment,
# collects per-step metrics, and generates publication-quality figures + tables.

# Usage:
#     python eval_curriculum.py --episodes 100 --seed 42
# """
# import argparse
# import json
# import numpy as np
# import torch
# import os
# import matplotlib
# matplotlib.use("Agg")
# import matplotlib.pyplot as plt
# from matplotlib.patches import Circle
# import matplotlib.ticker as mticker

# from gaussian_puff_env import GaussianPuffEnv
# from emgr_reward import OnlineMLE, EMGRTracker
# from emgr_planner import EMGRPlanner, ParticleFilterEstimator
# from safety_layer import RCBFSafetyLayer, RCBFConfig
# from train import PerimeterExplorer, LevyExplorer
# from train_rl import build_obs_15d, compute_kl_mismatch, make_conc_fn
# from sac_agent import MetaSACAgent, MetaSACConfig

# # ─── Model configurations ────────────────────────────────────────────────────
# # mode: "mle_only" | "pf_kl" | "rl"
# CONFIGS = {
#     "Baseline: EMGR only": dict(
#         mode="mle_only",
#         ckpt=None,
#         source_mobile=False,
#         source_xy_min=[88.0, 44.0],
#         source_xy_max=[168.0, 84.0],
#         source_z_max=12.0,
#     ),
#     "Ablation: EMGR+PF+KL": dict(
#         mode="pf_kl",
#         ckpt=None,
#         source_mobile=False,
#         source_xy_min=[88.0, 44.0],
#         source_xy_max=[168.0, 84.0],
#         source_z_max=12.0,
#     ),
#     "Stage 1: Static (small spawn)": dict(
#         mode="rl",
#         ckpt="checkpoints/models/meta_sac_latest_small_source_spawn.pt",
#         source_mobile=False,
#         source_xy_min=[88.0, 44.0],
#         source_xy_max=[168.0, 84.0],
#         source_z_max=8.0,
#     ),
#     "Stage 2: Static (full domain)": dict(
#         mode="rl",
#         ckpt="checkpoints/models/meta_sac_latest_source_expanded.pt",
#         source_mobile=False,
#         source_xy_min=[15.0, 15.0],
#         source_xy_max=[241.0, 113.0],
#         source_z_max=12.0,
#     ),
#     "Stage 3: Mobile source": dict(
#         mode="rl",
#         ckpt="checkpoints/models/meta_sac_latest_source_stochastic.pt",
#         source_mobile=True,
#         source_xy_min=[15.0, 15.0],
#         source_xy_max=[241.0, 113.0],
#         source_z_max=12.0,
#     ),
# }

# COLORS = {
#     "Baseline: EMGR only":           "#9E9E9E",
#     "Ablation: EMGR+PF+KL":         "#E91E63",
#     "Stage 1: Static (small spawn)": "#2196F3",
#     "Stage 2: Static (full domain)": "#FF9800",
#     "Stage 3: Mobile source":        "#4CAF50",
# }
# SHORT = {
#     "Baseline: EMGR only":           "MLE+EMGR",
#     "Ablation: EMGR+PF+KL":         "MLE+EMGR+PF+KL",
#     "Stage 1: Static (small spawn)": "Stage 1",
#     "Stage 2: Static (full domain)": "Stage 2",
#     "Stage 3: Mobile source":        "Stage 3",
# }


# # ─── Concentration model (same as run_planner.py) ────────────────────────────

# def _make_conc_fn_local(env):
#     """Local conc_fn matching run_planner.py exactly."""
#     def conc_fn(sensor_pos, source_pos, wind_vectors=None):
#         is_sensor_single = sensor_pos.ndim == 1
#         is_source_batched = source_pos.ndim == 2
#         if is_sensor_single:
#             sensor_pos = sensor_pos.reshape(1, 3)
#         if not is_source_batched:
#             source_pos = source_pos.reshape(1, 3)

#         sim = env.fluid_sim
#         N = sensor_pos.shape[0]

#         if wind_vectors is not None:
#             if wind_vectors.ndim == 1:
#                 wind_vectors = wind_vectors.reshape(1, 3)
#             if wind_vectors.shape[0] != N:
#                 wind_vectors = np.tile(wind_vectors[0], (N, 1))
#             u_wind = np.maximum(np.linalg.norm(wind_vectors[:, :2], axis=1), 1e-3)
#             wind_dir = np.zeros((N, 3))
#             wind_dir[:, 0] = wind_vectors[:, 0] / u_wind
#             wind_dir[:, 1] = wind_vectors[:, 1] / u_wind
#         else:
#             wind_angle_rad = np.radians(sim.wind_model.get_angle_degrees())
#             u_speed = max(sim.wind_model.base_speed, 1e-3)
#             u_wind = np.full(N, u_speed)
#             w_d = np.array([np.cos(wind_angle_rad), np.sin(wind_angle_rad), 0.0])
#             wind_dir = np.tile(w_d, (N, 1))

#         diff = sensor_pos - source_pos
#         x = np.sum(diff * wind_dir, axis=1)
#         y_vec = diff - (x[:, np.newaxis] * wind_dir)
#         y = np.linalg.norm(y_vec, axis=1)
#         z = sensor_pos[:, 2]
#         H = source_pos[:, 2]

#         time_of_travel = np.maximum(x / u_wind, 1e-6)
#         sigma_0_sq = sim.sigma_0 ** 2
#         sig2_y = sigma_0_sq + 2.0 * sim.K_D_Y * time_of_travel
#         sig2_z = sigma_0_sq + 2.0 * sim.K_D_Z * time_of_travel
#         sig_y = np.sqrt(sig2_y)
#         sig_z = np.sqrt(sig2_z)

#         gauss_y = np.exp(-0.5 * (y ** 2) / sig2_y)
#         gauss_z = (np.exp(-0.5 * ((z - H) ** 2) / sig2_z)
#                    + np.exp(-0.5 * ((z + H) ** 2) / sig2_z))
#         norm = sim.Q / (2 * np.pi * u_wind * sig_y * sig_z)
#         total_conc = norm * gauss_y * gauss_z
#         total_conc[x < 0] = 0.0

#         if is_sensor_single and not is_source_batched:
#             return float(total_conc[0])
#         return total_conc
#     return conc_fn


# def _compute_kl_local(kl_buffer, conc_fn, theta_hat, temp=0.01, window=50):
#     """KL mismatch matching run_planner.py exactly."""
#     if len(kl_buffer) < 10:
#         return 0.0
#     recent = kl_buffer[-window:]
#     pos = np.array([m[0] for m in recent])
#     c_obs = np.array([m[1] for m in recent])
#     wind = np.array([m[2] for m in recent])
#     c_pred = conc_fn(pos, theta_hat, wind)

#     if np.ptp(c_pred) > 0:
#         c_pred = (c_pred - np.min(c_pred)) / np.ptp(c_pred)
#     if np.ptp(c_obs) > 0:
#         c_obs = (c_obs - np.min(c_obs)) / np.ptp(c_obs)

#     def softmax(x, t):
#         e_x = np.exp((x - np.max(x)) / t)
#         return e_x / (e_x.sum() + 1e-10)

#     p = softmax(c_pred, temp)
#     q = softmax(c_obs, temp)
#     kl = np.sum(q * np.log((q + 1e-10) / (p + 1e-10)))
#     return float(kl)


# # ─── CBF metric helper ───────────────────────────────────────────────────────

# def _collect_cbf_metrics(env, u_corr):
#     corr_mag = np.linalg.norm(u_corr)
#     cbf_active = corr_mag > 1e-6
#     min_h = float("inf")
#     for obs in env.obstacles:
#         min_h = min(min_h, obs.h(env.p))
#     if min_h == float("inf"):
#         min_h = np.nan
#     return corr_mag, cbf_active, min_h


# # ─── Episode runners ─────────────────────────────────────────────────────────

# def run_episode_mle_only(env, conc_fn, v_max, seed, search_budget=1000, max_track=2000):
#     """Baseline: MLE-only estimator + EMGR planner. Matches old run_planner.py."""
#     obs_raw, info = env.reset(seed=seed)

#     mle = OnlineMLE(conc_fn=conc_fn, domain_min=env.DOMAIN_MIN, domain_max=env.DOMAIN_MAX,
#                     seed=seed)
#     emgr = EMGRTracker(conc_fn=conc_fn, epsilon=2.0, decay=0.995)
#     planner = EMGRPlanner(conc_fn=conc_fn, domain_min=env.DOMAIN_MIN, domain_max=env.DOMAIN_MAX,
#                           z_min=env.DRONE_Z_MIN, z_max=env.DRONE_Z_MAX, v_max=v_max,
#                           dt=env.DT, n_candidates=42, epsilon=0.01, decay=0.995)
#     safety = RCBFSafetyLayer(RCBFConfig(gamma=1.0, d_max=env.D_MAX, safety_margin=3.0))
#     perimeter = PerimeterExplorer(domain_min=env.DOMAIN_MIN, domain_max=env.DOMAIN_MAX,
#                                   v_max=v_max, z_flight=env.DRONE_Z_MIN + 6.0, stagnation_steps=1200)
#     levy = LevyExplorer(v_max=v_max, seed=seed)

#     plume_detected = False
#     last_mle_pos = np.array([-999.0, -999.0, -999.0])
#     SPATIAL_SPARSITY = 1.0

#     ts_dist, ts_mle_err, ts_kl, ts_wact = [], [], [], []
#     ts_cbf_corr, ts_cbf_active, ts_pos, ts_min_barrier = [], [], [], []
#     ts_source = []

#     # ── Phase 0: Search (perimeter + Levy) ──
#     search_steps = 0
#     for step in range(search_budget):
#         search_steps += 1
#         c_signal = max(env._y_sensor - env.BIAS, 0.0)
#         if c_signal > env.CONC_NOISE_FLOOR:
#             plume_detected = True
#             if np.linalg.norm(env.p - last_mle_pos) >= SPATIAL_SPARSITY:
#                 mle.push(env.p, env._y_sensor, env.w)
#                 last_mle_pos = env.p.copy()
#             planner.push_measurement(env.p, c_signal)

#         theta_hat = mle.update()

#         if not perimeter.completed:
#             u = perimeter.get_action(env.p)
#         else:
#             u = levy.sample_action(env.p, env.DOMAIN_MIN, env.DOMAIN_MAX, env.w)

#         # Safety filter (only when close)
#         min_obs_dist = env.nearest_obstacle_distance(env.p)
#         if min_obs_dist <= 10.0:
#             u, u_corr, _ = safety.filter_action(u, env.p, env.obstacles)
#             if min_obs_dist < 5.0:
#                 u = u * max(0.1, min_obs_dist / 5.0)
#         else:
#             u_corr = np.zeros(3)

#         _, _, terminated, truncated, info = env.step(u)
#         emgr.step(env.p, theta_hat)

#         done = terminated or truncated or info.get("in_collision", False)
#         if done:
#             break
#         if plume_detected and mle.is_active:
#             break

#     if not plume_detected:
#         return None

#     if done and not (plume_detected and mle.is_active):
#         return None

#     # ── Phase 1: EMGR tracking (MLE only) ──
#     track_steps = 0
#     void_steps = 0
#     max_void_streak = 0
#     for step in range(max_track):
#         track_steps += 1
#         c_signal = max(env._y_sensor - env.BIAS, 0.0)
#         has_signal = c_signal > env.CONC_NOISE_FLOOR
#         void_steps = 0 if has_signal else void_steps + 1
#         max_void_streak = max(max_void_streak, void_steps)

#         if has_signal:
#             if np.linalg.norm(env.p - last_mle_pos) >= SPATIAL_SPARSITY:
#                 mle.push(env.p, env._y_sensor, env.w)
#                 last_mle_pos = env.p.copy()
#             planner.push_measurement(env.p, c_signal)

#         theta_hat = mle.update()

#         # EMGR planner
#         emgr.step(env.p, theta_hat)
#         planner.step(env.p, theta_hat)
#         u = planner.get_action(env.p, theta_hat, env.obstacles)

#         # Safety filter
#         min_obs_dist = env.nearest_obstacle_distance(env.p)
#         if min_obs_dist > 5.0:
#             u_safe, u_corr = u, np.zeros(3)
#         else:
#             u_safe, u_corr, _ = safety.filter_action(u, env.p, env.obstacles)

#         corr_mag, cbf_active, min_h = _collect_cbf_metrics(env, u_corr)

#         _, _, terminated, truncated, info = env.step(u_safe)
#         dist_to_src = np.linalg.norm(env.p - env.theta)
#         mle_err = np.linalg.norm(theta_hat - env.theta)

#         ts_dist.append(float(dist_to_src))
#         ts_mle_err.append(float(mle_err))
#         ts_kl.append(0.0)
#         ts_wact.append(0.0)
#         ts_cbf_corr.append(float(corr_mag))
#         ts_cbf_active.append(bool(cbf_active))
#         ts_pos.append(env.p.copy())
#         ts_source.append(env.theta.copy())
#         ts_min_barrier.append(float(min_h))

#         # Convergence: consistent with RL eval (dist-only)
#         if dist_to_src < 5.0:
#             break
#         if terminated or truncated or info.get("in_collision", False):
#             break

#     return _pack_result(ts_dist, ts_mle_err, ts_kl, ts_wact, ts_cbf_corr,
#                         ts_cbf_active, ts_min_barrier, ts_pos, track_steps,
#                         search_steps, env, void_steps, max_void_streak,
#                         ts_source_pos=ts_source)


# def run_episode_pf_kl(env, conc_fn, v_max, seed, search_budget=1000, max_track=2000):
#     """Ablation: MLE + PF + KL belief fusion, EMGR planner, no RL.
#     Matches current active run_planner.py exactly."""
#     obs_raw, info = env.reset(seed=seed)

#     mle = OnlineMLE(conc_fn=conc_fn, domain_min=env.DOMAIN_MIN, domain_max=env.DOMAIN_MAX,
#                     seed=seed)
#     pf = ParticleFilterEstimator(conc_fn=conc_fn, domain_min=env.DOMAIN_MIN, domain_max=env.DOMAIN_MAX,
#                                  z_min=env.DRONE_Z_MIN, z_max=env.DRONE_Z_MAX, n_particles=500)
#     emgr = EMGRTracker(conc_fn=conc_fn, epsilon=2.0, decay=0.995)
#     planner = EMGRPlanner(conc_fn=conc_fn, domain_min=env.DOMAIN_MIN, domain_max=env.DOMAIN_MAX,
#                           z_min=env.DRONE_Z_MIN, z_max=env.DRONE_Z_MAX, v_max=v_max,
#                           dt=env.DT, n_candidates=42, epsilon=0.01, decay=0.995)
#     safety = RCBFSafetyLayer(RCBFConfig(gamma=1.0, d_max=env.D_MAX, safety_margin=3.0))
#     perimeter = PerimeterExplorer(domain_min=env.DOMAIN_MIN, domain_max=env.DOMAIN_MAX,
#                                   v_max=v_max, z_flight=env.DRONE_Z_MIN + 6.0, stagnation_steps=1200)
#     levy = LevyExplorer(v_max=v_max, seed=seed)

#     plume_detected = False
#     last_mle_pos = np.array([-999.0, -999.0, -999.0])
#     SPATIAL_SPARSITY = 1.0
#     kl_buffer = []

#     ts_dist, ts_mle_err, ts_kl, ts_wact = [], [], [], []
#     ts_cbf_corr, ts_cbf_active, ts_pos, ts_min_barrier = [], [], [], []
#     ts_source = []

#     # ── Phase 0: Search ──
#     search_steps = 0
#     for step in range(search_budget):
#         search_steps += 1
#         c_signal = max(env._y_sensor - env.BIAS, 0.0)
#         if c_signal > env.CONC_NOISE_FLOOR:
#             plume_detected = True
#             if np.linalg.norm(env.p - last_mle_pos) >= SPATIAL_SPARSITY:
#                 mle.push(env.p, env._y_sensor, env.w)
#                 pf.push_measurement(env.p, env._y_sensor, env.w)
#                 kl_buffer.append((env.p.copy(), env._y_sensor, env.w.copy()))
#                 last_mle_pos = env.p.copy()
#             planner.push_measurement(env.p, c_signal)

#         # Belief fusion
#         theta_mle = mle.update()
#         kl_mismatch = compute_kl_mismatch(kl_buffer, conc_fn, theta_mle)
#         if len(kl_buffer) > 100:
#             kl_buffer.pop(0)

#         if pf.is_active:
#             theta_pf = pf.get_estimate()
#             dist = np.linalg.norm(theta_mle - theta_pf)
#             w_dist = 1.0 / (1.0 + np.exp(-(dist - 15.0)))
#             w_kl = 1.0 - np.exp(-max(0.0, kl_mismatch * 10.0 - 0.2))
#             w = max(w_dist, w_kl)
#             theta_hat = (1.0 - w) * theta_mle + w * theta_pf
#         else:
#             theta_hat = theta_mle

#         if not perimeter.completed:
#             u = perimeter.get_action(env.p)
#         else:
#             u = levy.sample_action(env.p, env.DOMAIN_MIN, env.DOMAIN_MAX, env.w)

#         min_obs_dist = env.nearest_obstacle_distance(env.p)
#         if min_obs_dist <= 10.0:
#             u, u_corr, _ = safety.filter_action(u, env.p, env.obstacles)
#             if min_obs_dist < 5.0:
#                 u = u * max(0.1, min_obs_dist / 5.0)
#         else:
#             u_corr = np.zeros(3)

#         _, _, terminated, truncated, info = env.step(u)
#         emgr.step(env.p, theta_hat)

#         done = terminated or truncated or info.get("in_collision", False)
#         if done:
#             break
#         if plume_detected and mle.is_active:
#             break

#     if not plume_detected:
#         return None
#     if done and not (plume_detected and mle.is_active):
#         return None

#     # ── Phase 1: EMGR tracking with PF+KL belief fusion ──
#     track_steps = 0
#     void_steps = 0
#     max_void_streak = 0
#     for step in range(max_track):
#         track_steps += 1
#         c_signal = max(env._y_sensor - env.BIAS, 0.0)
#         has_signal = c_signal > env.CONC_NOISE_FLOOR
#         void_steps = 0 if has_signal else void_steps + 1
#         max_void_streak = max(max_void_streak, void_steps)

#         if has_signal:
#             if np.linalg.norm(env.p - last_mle_pos) >= SPATIAL_SPARSITY:
#                 mle.push(env.p, env._y_sensor, env.w)
#                 pf.push_measurement(env.p, env._y_sensor, env.w)
#                 kl_buffer.append((env.p.copy(), env._y_sensor, env.w.copy()))
#                 last_mle_pos = env.p.copy()
#             planner.push_measurement(env.p, c_signal)

#         # Belief fusion
#         theta_mle = mle.update()
#         kl_mismatch = compute_kl_mismatch(kl_buffer, conc_fn, theta_mle)
#         if len(kl_buffer) > 100:
#             kl_buffer.pop(0)

#         if pf.is_active:
#             theta_pf = pf.get_estimate()
#             dist = np.linalg.norm(theta_mle - theta_pf)
#             w_dist = 1.0 / (1.0 + np.exp(-(dist - 15.0)))
#             w_kl = 1.0 - np.exp(-max(0.0, kl_mismatch * 10.0 - 0.2))
#             w = max(w_dist, w_kl)
#             theta_hat = (1.0 - w) * theta_mle + w * theta_pf
#         else:
#             theta_hat = theta_mle

#         # EMGR planner
#         emgr.step(env.p, theta_hat)
#         planner.step(env.p, theta_hat)
#         u = planner.get_action(env.p, theta_hat, env.obstacles)

#         min_obs_dist = env.nearest_obstacle_distance(env.p)
#         if min_obs_dist > 5.0:
#             u_safe, u_corr = u, np.zeros(3)
#         else:
#             u_safe, u_corr, _ = safety.filter_action(u, env.p, env.obstacles)

#         corr_mag, cbf_active, min_h = _collect_cbf_metrics(env, u_corr)

#         _, _, terminated, truncated, info = env.step(u_safe)
#         dist_to_src = np.linalg.norm(env.p - env.theta)
#         mle_err = np.linalg.norm(theta_hat - env.theta)

#         ts_dist.append(float(dist_to_src))
#         ts_mle_err.append(float(mle_err))
#         ts_kl.append(float(kl_mismatch))
#         ts_wact.append(0.0)
#         ts_cbf_corr.append(float(corr_mag))
#         ts_cbf_active.append(bool(cbf_active))
#         ts_pos.append(env.p.copy())
#         ts_source.append(env.theta.copy())
#         ts_min_barrier.append(float(min_h))

#         # Convergence: consistent with RL eval (dist-only)
#         if dist_to_src < 5.0:
#             break
#         if terminated or info.get("in_collision", False):
#             break

#     return _pack_result(ts_dist, ts_mle_err, ts_kl, ts_wact, ts_cbf_corr,
#                         ts_cbf_active, ts_min_barrier, ts_pos, track_steps,
#                         search_steps, env, void_steps, max_void_streak,
#                         ts_source_pos=ts_source)


# def run_episode_rl(env, agent, conc_fn, v_max, seed, search_budget=1000, max_track=2000):
#     """Full hybrid RL system: MLE + PF + KL + Meta-SAC blending."""
#     obs_raw, info = env.reset(seed=seed)

#     mle = OnlineMLE(conc_fn=conc_fn, domain_min=env.DOMAIN_MIN, domain_max=env.DOMAIN_MAX)
#     pf = ParticleFilterEstimator(conc_fn=conc_fn, domain_min=env.DOMAIN_MIN, domain_max=env.DOMAIN_MAX,
#                                  z_min=env.DRONE_Z_MIN, z_max=env.DRONE_Z_MAX)
#     planner = EMGRPlanner(conc_fn=conc_fn, domain_min=env.DOMAIN_MIN, domain_max=env.DOMAIN_MAX,
#                           z_min=env.DRONE_Z_MIN, z_max=env.DRONE_Z_MAX, v_max=v_max)
#     emgr = EMGRTracker(conc_fn=conc_fn)
#     safety = RCBFSafetyLayer(RCBFConfig(gamma=1.0, d_max=env.D_MAX, safety_margin=3.0))
#     perimeter = PerimeterExplorer(domain_min=env.DOMAIN_MIN, domain_max=env.DOMAIN_MAX,
#                                   v_max=v_max, z_flight=env.DRONE_Z_MIN + 6.0)
#     levy = LevyExplorer(v_max=v_max, seed=seed)

#     plume_detected = False
#     kl_buffer = []
#     void_steps = 0
#     theta_hat = env.DOMAIN_MAX / 2.0

#     ts_dist, ts_mle_err, ts_kl, ts_wact = [], [], [], []
#     ts_cbf_corr, ts_cbf_active, ts_pos, ts_min_barrier = [], [], [], []
#     ts_source = []

#     # ── Phase 0: Search ──
#     search_steps = 0
#     for step in range(search_budget):
#         search_steps += 1
#         c_signal = max(env._y_sensor - env.BIAS, 0.0)
#         if c_signal > env.CONC_NOISE_FLOOR:
#             mle.push(env.p, env._y_sensor, env.w)
#             pf.push_measurement(env.p, env._y_sensor, env.w)
#             planner.push_measurement(env.p, c_signal)
#             plume_detected = True

#         u = perimeter.get_action(env.p) if not perimeter.completed else \
#             levy.sample_action(env.p, env.DOMAIN_MIN, env.DOMAIN_MAX, env.w)
#         u_safe, u_corr, _ = safety.filter_action(u, env.p, env.obstacles)
#         _, _, _, _, info = env.step(u_safe)

#         if plume_detected and mle.is_active:
#             break

#     if not plume_detected:
#         return None

#     # ── Phase 1: Hybrid RL tracking ──
#     track_steps = 0
#     max_void_streak = 0

#     for step in range(max_track):
#         track_steps += 1

#         c_signal = max(env._y_sensor - env.BIAS, 0.0)
#         has_signal = c_signal > env.CONC_NOISE_FLOOR
#         void_steps = 0 if has_signal else void_steps + 1
#         max_void_streak = max(max_void_streak, void_steps)

#         if has_signal:
#             mle.push(env.p, env._y_sensor, env.w)
#             pf.push_measurement(env.p, env._y_sensor, env.w)
#             planner.push_measurement(env.p, c_signal)
#             kl_buffer.append((env.p.copy(), env._y_sensor, env.w.copy()))

#         if len(kl_buffer) > 100:
#             kl_buffer.pop(0)
#         theta_mle = mle.update()
#         kl_mismatch = compute_kl_mismatch(kl_buffer, conc_fn, theta_mle)

#         # Belief Fusion
#         w_explore_base = 1.0 - np.exp(-max(0.0, kl_mismatch * 10.0 - 0.2))
#         if pf.is_active:
#             theta_pf = pf.get_estimate()
#             w_dist = 1.0 / (1.0 + np.exp(-(np.linalg.norm(theta_mle - theta_pf) - 15.0)))
#             w_fusion = max(w_dist, w_explore_base)
#             theta_hat = (1.0 - w_fusion) * theta_mle + w_fusion * theta_pf
#         else:
#             theta_hat = theta_mle

#         # Meta-Weights
#         dist_to_est = np.linalg.norm(env.p - theta_hat)
#         w_prox = (1.0 - np.clip((dist_to_est - 5.0) / 30.0, 0.0, 1.0)) * 0.6
#         w_v = np.clip((void_steps - 20) / 20.0, 0.0, 1.0)
#         w_act = max(0.1, w_explore_base, w_prox, w_v)

#         # Action Generation
#         emgr.step(env.p, theta_hat)
#         planner.step(env.p, theta_hat)
#         v_math = planner.get_action(env.p, theta_hat, env.obstacles)

#         if np.any(np.isnan(v_math)):
#             v_math = np.zeros(3)
#             w_act = 1.0

#         obs_15d = build_obs_15d(env, v_math, kl_mismatch,
#                                 pf.get_entropy() if pf.is_active else 0.0,
#                                 void_steps, emgr, v_max)

#         with torch.no_grad():
#             raw_action = agent.select_action(obs_15d)

#         u_proposed = (1.0 - w_act) * v_math + (w_act * agent.decode_action(raw_action))
#         u_safe, u_corr, _ = safety.filter_action(u_proposed, env.p, env.obstacles)

#         corr_mag, cbf_active, min_h = _collect_cbf_metrics(env, u_corr)

#         _, _, terminated, truncated, info = env.step(u_safe)
#         dist_to_src = np.linalg.norm(env.p - env.theta)
#         mle_err = np.linalg.norm(theta_hat - env.theta)

#         ts_dist.append(float(dist_to_src))
#         ts_mle_err.append(float(mle_err))
#         ts_kl.append(float(kl_mismatch))
#         ts_wact.append(float(w_act))
#         ts_cbf_corr.append(float(corr_mag))
#         ts_cbf_active.append(bool(cbf_active))
#         ts_pos.append(env.p.copy())
#         ts_source.append(env.theta.copy())
#         ts_min_barrier.append(float(min_h))

#         if terminated or dist_to_src < 5.0 or truncated:
#             break

#     return _pack_result(ts_dist, ts_mle_err, ts_kl, ts_wact, ts_cbf_corr,
#                         ts_cbf_active, ts_min_barrier, ts_pos, track_steps,
#                         search_steps, env, void_steps, max_void_streak,
#                         ts_source_pos=ts_source)


# def _pack_result(ts_dist, ts_mle_err, ts_kl, ts_wact, ts_cbf_corr,
#                  ts_cbf_active, ts_min_barrier, ts_pos, track_steps,
#                  search_steps, env, void_steps=0, max_void_streak=0,
#                  ts_source_pos=None):
#     final_dist = ts_dist[-1] if ts_dist else float("inf")
#     success = final_dist < 5.0

#     # Classify outcome
#     if success:
#         outcome = "success"
#     elif max_void_streak > 100:
#         outcome = "plume_lost"
#     else:
#         outcome = "failed"

#     return dict(
#         success=success,
#         outcome=outcome,
#         final_dist=final_dist,
#         track_steps=track_steps,
#         search_steps=search_steps,
#         void_steps_final=void_steps,
#         max_void_streak=max_void_streak,
#         ts_dist=ts_dist,
#         ts_mle_err=ts_mle_err,
#         ts_kl=ts_kl,
#         ts_wact=ts_wact,
#         ts_cbf_corr=ts_cbf_corr,
#         ts_cbf_active=ts_cbf_active,
#         ts_min_barrier=ts_min_barrier,
#         ts_pos=[p.tolist() for p in ts_pos],
#         ts_source_pos=[p.tolist() for p in ts_source_pos] if ts_source_pos else None,
#         source_pos=env.theta.tolist(),
#         obstacles=[(o.center.tolist(), float(o.radius)) for o in env.obstacles
#                     if hasattr(o, 'radius')],
#     )


# # ─── Evaluate one config ─────────────────────────────────────────────────────

# def evaluate_model(name, cfg, args):
#     print(f"\n{'='*60}")
#     print(f"  Evaluating: {name}")
#     print(f"  Mode: {cfg['mode']}, mobile={cfg['source_mobile']}")
#     print(f"  Spawn: [{cfg['source_xy_min']}..{cfg['source_xy_max']}], z_max={cfg['source_z_max']}")
#     print(f"{'='*60}")

#     env = GaussianPuffEnv(
#         seed=args.seed,
#         source_mobile=cfg["source_mobile"],
#         stability_class="D",
#         info_map_size=0,
#         source_xy_min=cfg["source_xy_min"],
#         source_xy_max=cfg["source_xy_max"],
#         source_z_max=cfg["source_z_max"],
#     )

#     mode = cfg["mode"]
#     agent = None

#     if mode == "mle_only":
#         conc_fn = _make_conc_fn_local(env)
#         print(f"  MLE-only baseline (no PF, no KL, no RL).\n")
#     elif mode == "pf_kl":
#         conc_fn = _make_conc_fn_local(env)
#         print(f"  Ablation: EMGR + PF + KL (no RL).\n")
#     else:  # rl
#         conc_fn = make_conc_fn(env)
#         sac_cfg = MetaSACConfig()
#         agent = MetaSACAgent(state_dim=15, act_dim=3, v_max=args.v_max, cfg=sac_cfg)
#         if not os.path.exists(cfg["ckpt"]):
#             print(f"  [ERROR] Checkpoint not found: {cfg['ckpt']}")
#             return []
#         agent.load(cfg["ckpt"])
#         print(f"  Loaded: {cfg['ckpt']}\n")

#     results = []
#     skipped = 0
#     for ep in range(args.episodes):
#         seed_ep = args.seed + ep

#         if mode == "mle_only":
#             res = run_episode_mle_only(env, conc_fn, args.v_max, seed_ep,
#                                        search_budget=args.search_budget)
#         elif mode == "pf_kl":
#             res = run_episode_pf_kl(env, conc_fn, args.v_max, seed_ep,
#                                     search_budget=args.search_budget)
#         else:
#             res = run_episode_rl(env, agent, conc_fn, args.v_max, seed_ep,
#                                  search_budget=args.search_budget)

#         if res is None:
#             skipped += 1
#             continue
#         results.append(res)
#         status = "OK " if res["success"] else "FAIL"
#         print(f"  Ep {ep+1:3d} | {status} | dist={res['final_dist']:6.1f}m | "
#               f"steps={res['track_steps']:4d} | search={res['search_steps']:4d}")

#     n_valid = len(results)
#     if n_valid > 0:
#         n_success = sum(r["success"] for r in results)
#         print(f"\n  Summary: {n_success}/{n_valid} success "
#               f"({100*n_success/n_valid:.1f}%), {skipped} skipped (no plume)")
#     else:
#         print(f"\n  Summary: 0 valid episodes, {skipped} skipped")
#     return results


# # ─── Plotting ────────────────────────────────────────────────────────────────

# def set_style():
#     plt.rcParams.update({
#         "font.family": "serif",
#         "font.size": 9,
#         "axes.labelsize": 10,
#         "axes.titlesize": 10,
#         "legend.fontsize": 8,
#         "xtick.labelsize": 8,
#         "ytick.labelsize": 8,
#         "figure.dpi": 300,
#         "savefig.dpi": 300,
#         "savefig.bbox": "tight",
#         "savefig.pad_inches": 0.05,
#         "lines.linewidth": 1.2,
#     })


# def pad_and_stack(series_list, max_len=None):
#     if max_len is None:
#         max_len = max(len(s) for s in series_list)
#     out = np.full((len(series_list), max_len), np.nan)
#     for i, s in enumerate(series_list):
#         n = min(len(s), max_len)
#         out[i, :n] = s[:n]
#         if n < max_len:
#             out[i, n:] = s[-1] if len(s) > 0 else np.nan
#     return out


# def plot_convergence(all_results, out_dir):
#     """Plot 1: Distance-to-source convergence curves with percentile bands."""
#     set_style()
#     fig, ax = plt.subplots(figsize=(3.5, 2.5))
#     max_steps = 800

#     for name, results in all_results.items():
#         if not results:
#             continue
#         dists = [r["ts_dist"] for r in results]
#         mat = pad_and_stack(dists, max_len=max_steps)
#         median = np.nanmedian(mat, axis=0)
#         p25 = np.nanpercentile(mat, 25, axis=0)
#         p75 = np.nanpercentile(mat, 75, axis=0)
#         steps = np.arange(max_steps)

#         color = COLORS[name]
#         ax.plot(steps, median, color=color, label=SHORT[name])
#         ax.fill_between(steps, p25, p75, color=color, alpha=0.15)

#     ax.axhline(y=5.0, color="red", linestyle="--", linewidth=0.8, alpha=0.6, label="Success (5m)")
#     ax.set_xlabel("Tracking Step")
#     ax.set_ylabel("Distance to Source (m)")
#     ax.set_ylim(bottom=0)
#     ax.legend(loc="upper left", framealpha=0.95, edgecolor="none",
#               fontsize=5.5, handlelength=1.0, handletextpad=0.4,
#               labelspacing=0.3, borderpad=0.3)
#     ax.grid(True, alpha=0.3)
#     fig.savefig(os.path.join(out_dir, "fig_convergence.pdf"))
#     fig.savefig(os.path.join(out_dir, "fig_convergence.png"))
#     plt.close(fig)
#     print(f"  Saved: fig_convergence.pdf")


# def plot_mechanism(all_results, out_dir):
#     """Plot 2: Meta-weight w_act and KL mismatch (dual axis) for Stage 3."""
#     set_style()
#     name = "Stage 3: Mobile source"
#     results = all_results.get(name, [])
#     if not results:
#         return

#     max_steps = 800
#     wact_mat = pad_and_stack([r["ts_wact"] for r in results], max_len=max_steps)
#     kl_mat = pad_and_stack([r["ts_kl"] for r in results], max_len=max_steps)

#     wact_med = np.nanmedian(wact_mat, axis=0)
#     kl_med = np.nanmedian(kl_mat, axis=0)
#     wact_25 = np.nanpercentile(wact_mat, 25, axis=0)
#     wact_75 = np.nanpercentile(wact_mat, 75, axis=0)
#     steps = np.arange(max_steps)

#     fig, ax1 = plt.subplots(figsize=(3.5, 2.5))
#     color_w = "#4CAF50"
#     color_kl = "#E91E63"

#     ax1.plot(steps, wact_med, color=color_w, label=r"$w_{\mathrm{act}}$ (median)")
#     ax1.fill_between(steps, wact_25, wact_75, color=color_w, alpha=0.12)
#     ax1.set_xlabel("Tracking Step")
#     ax1.set_ylabel(r"Meta-weight $w_{\mathrm{act}}$", color=color_w)
#     ax1.tick_params(axis="y", labelcolor=color_w)
#     ax1.set_ylim(0, 1.05)

#     ax2 = ax1.twinx()
#     ax2.plot(steps, kl_med, color=color_kl, linestyle="--", label="KL mismatch (median)")
#     ax2.set_ylabel("KL Mismatch", color=color_kl)
#     ax2.tick_params(axis="y", labelcolor=color_kl)

#     lines1, labels1 = ax1.get_legend_handles_labels()
#     lines2, labels2 = ax2.get_legend_handles_labels()
#     ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=7, framealpha=0.9)
#     ax1.grid(True, alpha=0.3)

#     fig.savefig(os.path.join(out_dir, "fig_mechanism.pdf"))
#     fig.savefig(os.path.join(out_dir, "fig_mechanism.png"))
#     plt.close(fig)
#     print(f"  Saved: fig_mechanism.pdf")


# def plot_trajectory_cbf(all_results, out_dir):
#     """Plot 3: Representative trajectory with CBF safety margins."""
#     set_style()
#     name = "Stage 3: Mobile source"
#     results = all_results.get(name, [])
#     if not results:
#         return

#     # Only consider episodes that have full trajectory data
#     results = [r for r in results if "ts_pos" in r and r["ts_pos"]]
#     if not results:
#         print("  Skipped: fig_trajectory_cbf (no trajectory data)")
#         return

#     successes = [r for r in results if r["success"]]
#     if not successes:
#         successes = results
#     med_steps = np.median([r["track_steps"] for r in successes])
#     ep = min(successes, key=lambda r: abs(r["track_steps"] - med_steps))

#     pos = np.array(ep["ts_pos"])
#     source = np.array(ep["source_pos"])
#     obstacles = ep["obstacles"]

#     fig, ax = plt.subplots(figsize=(3.5, 3.0))

#     for (cx, cy, cz), radius in obstacles:
#         ax.add_patch(Circle((cx, cy), radius, color="gray", alpha=0.5, zorder=3))
#         ax.add_patch(Circle((cx, cy), radius + 3.0,
#                             fill=False, edgecolor="red", linestyle="--",
#                             linewidth=0.7, alpha=0.6, zorder=3))

#     T = len(pos)
#     for i in range(T - 1):
#         frac = i / max(T - 1, 1)
#         color = plt.cm.viridis(frac)
#         ax.plot(pos[i:i+2, 0], pos[i:i+2, 1], color=color, linewidth=0.8, zorder=4)

#     ax.plot(pos[0, 0], pos[0, 1], "^", color="blue", markersize=6, zorder=5, label="Start")
#     ax.plot(pos[-1, 0], pos[-1, 1], "s", color="green", markersize=6, zorder=5, label="End")
#     ax.plot(source[0], source[1], "x", color="red", markersize=10, markeredgewidth=2,
#             zorder=6, label="Source")
#     ax.add_patch(Circle((source[0], source[1]), 5.0,
#                         fill=False, edgecolor="red", linestyle=":", linewidth=0.8, zorder=2))

#     ax.set_xlabel("x (m)")
#     ax.set_ylabel("y (m)")
#     ax.set_aspect("equal")
#     ax.legend(loc="upper left", fontsize=7, framealpha=0.9)

#     sm = plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(0, T))
#     sm.set_array([])
#     cbar = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.04)
#     cbar.set_label("Step", fontsize=8)

#     fig.savefig(os.path.join(out_dir, "fig_trajectory_cbf.pdf"))
#     fig.savefig(os.path.join(out_dir, "fig_trajectory_cbf.png"))
#     plt.close(fig)
#     print(f"  Saved: fig_trajectory_cbf.pdf")


# def print_tables(all_results):
#     # ── Table 1: Performance Summary ──
#     print("\n" + "="*80)
#     print("TABLE 1: Performance Summary")
#     print("="*80)
#     header = f"{'Method':<30} {'Success':>8} {'Med Dist':>10} {'Med Steps':>10} {'5th Dist':>10} {'95th Dist':>10}"
#     print(header)
#     print("-" * len(header))

#     latex_rows = []
#     for name, results in all_results.items():
#         if not results:
#             continue
#         n_valid = len(results)
#         n_success = sum(r["success"] for r in results)
#         dists = [r["final_dist"] for r in results]
#         steps = [r["track_steps"] for r in results]
#         sr = 100 * n_success / n_valid
#         med_d = np.median(dists)
#         p5_d = np.percentile(dists, 5)
#         p95_d = np.percentile(dists, 95)
#         med_s = np.median(steps)

#         print(f"{SHORT[name]:<30} {sr:>7.1f}% {med_d:>9.1f}m {med_s:>9.0f} {p5_d:>9.1f}m {p95_d:>9.1f}m")
#         latex_rows.append(
#             f"{SHORT[name]} & {sr:.1f}\\% & {med_d:.1f} [{p5_d:.1f}, {p95_d:.1f}] & {med_s:.0f} \\\\"
#         )

#     print("\nLaTeX:")
#     for row in latex_rows:
#         print(f"  {row}")

#     # ── Table 2: CBF Safety Statistics ──
#     print("\n" + "="*80)
#     print("TABLE 2: RCBF Safety Statistics")
#     print("="*80)
#     header2 = f"{'Method':<30} {'Interv %':>10} {'Max Corr':>10} {'Med Corr':>10} {'Min h(x)':>10} {'Violations':>10}"
#     print(header2)
#     print("-" * len(header2))

#     latex_rows2 = []
#     for name, results in all_results.items():
#         if not results:
#             continue
#         all_corr, all_active, all_min_h = [], [], []
#         for r in results:
#             all_corr.extend(r["ts_cbf_corr"])
#             all_active.extend(r["ts_cbf_active"])
#             all_min_h.extend([h for h in r["ts_min_barrier"] if not np.isnan(h)])

#         total = len(all_active)
#         n_active = sum(all_active)
#         interv_pct = 100 * n_active / total if total > 0 else 0.0
#         active_corr = [c for c, a in zip(all_corr, all_active) if a]
#         max_corr = max(active_corr) if active_corr else 0.0
#         med_corr = np.median(active_corr) if active_corr else 0.0
#         min_h = min(all_min_h) if all_min_h else float("nan")
#         violations = sum(1 for h in all_min_h if h < 0)

#         print(f"{SHORT[name]:<30} {interv_pct:>9.1f}% {max_corr:>9.2f} {med_corr:>9.2f} {min_h:>9.2f} {violations:>10d}")
#         latex_rows2.append(
#             f"{SHORT[name]} & {interv_pct:.1f}\\% & {max_corr:.2f} & {med_corr:.2f} & {min_h:.2f} & {violations} \\\\"
#         )

#     print("\nLaTeX:")
#     for row in latex_rows2:
#         print(f"  {row}")


# # ─── Video Recording ────────────────────────────────────────────────────────

# def render_episode_video(result, model_name, out_path, fps=20, max_duration=30):
#     """Render a single episode trajectory as an mp4 video.

#     Shows 2D top-down (XY) view with drone trail, source marker,
#     obstacles, and live distance readout. Title is bold and above the plot.
#     """
#     import matplotlib.animation as animation

#     pos = np.array(result["ts_pos"])                          # (T, 3)
#     src_traj = result.get("ts_source_pos")
#     if src_traj is not None:
#         src_traj = np.array(src_traj)
#     else:
#         src = np.array(result["source_pos"])
#         src_traj = np.tile(src, (len(pos), 1))

#     obstacles = result.get("obstacles", [])
#     ts_dist = result["ts_dist"]
#     ts_mle_err = result.get("ts_mle_err", [])
#     T = len(pos)

#     # Subsample for reasonable video length
#     max_frames = fps * max_duration
#     if T > max_frames:
#         step = max(1, T // max_frames)
#         indices = list(range(0, T, step))
#         if indices[-1] != T - 1:
#             indices.append(T - 1)
#     else:
#         indices = list(range(T))

#     fig, ax = plt.subplots(figsize=(12, 7))
#     fig.patch.set_facecolor("white")

#     # Domain bounds (256 x 128 m)
#     ax.set_xlim(-5, 261)
#     ax.set_ylim(-5, 133)
#     ax.set_xlabel("x (m)", fontsize=14)
#     ax.set_ylabel("y (m)", fontsize=14)
#     ax.set_aspect("equal")
#     ax.grid(True, alpha=0.3)

#     # Title — bold, large, above plot (not overlapping sim)
#     fig.suptitle(model_name, fontsize=28, fontweight="bold", y=0.97)

#     # Static: obstacles
#     for (cx, cy, _cz), radius in obstacles:
#         ax.add_patch(Circle((cx, cy), radius, color="#888888", alpha=0.4, zorder=2))
#         ax.add_patch(Circle((cx, cy), radius + 3.0, fill=False, edgecolor="red",
#                             linestyle="--", linewidth=0.8, alpha=0.5, zorder=2))

#     # Dynamic elements
#     trail_line, = ax.plot([], [], "-", color="#2196F3", linewidth=1.5, alpha=0.7, zorder=3)
#     drone_dot, = ax.plot([], [], "o", color="#2196F3", markersize=10, zorder=5)
#     source_dot, = ax.plot([], [], "X", color="red", markersize=14, markeredgewidth=3, zorder=5)
#     success_circle = Circle((0, 0), 5.0, fill=False, edgecolor="red",
#                             linestyle=":", linewidth=1.0, alpha=0.6, zorder=4)
#     ax.add_patch(success_circle)

#     # Info box — top-left
#     info_box = ax.text(
#         0.02, 0.96, "", transform=ax.transAxes, fontsize=14,
#         verticalalignment="top", fontfamily="monospace",
#         bbox=dict(boxstyle="round,pad=0.5", facecolor="lightyellow",
#                   alpha=0.9, edgecolor="gray"),
#         zorder=10,
#     )

#     # Outcome label — center (shown at the end)
#     outcome_text = ax.text(
#         0.5, 0.5, "", transform=ax.transAxes, fontsize=36,
#         fontweight="bold", ha="center", va="center", alpha=0.0, zorder=11,
#     )

#     def update(frame_idx):
#         i = indices[frame_idx]
#         trail_line.set_data(pos[:i + 1, 0], pos[:i + 1, 1])
#         drone_dot.set_data([pos[i, 0]], [pos[i, 1]])
#         source_dot.set_data([src_traj[i, 0]], [src_traj[i, 1]])
#         success_circle.center = (float(src_traj[i, 0]), float(src_traj[i, 1]))

#         dist = ts_dist[i] if i < len(ts_dist) else ts_dist[-1]
#         info = f"Step: {i:4d} / {T}\nDist:  {dist:6.1f} m"
#         if ts_mle_err and i < len(ts_mle_err):
#             info += f"\nMLE err: {ts_mle_err[i]:6.1f} m"
#         info_box.set_text(info)

#         # Show outcome label in last 10% of frames
#         if frame_idx >= int(0.9 * len(indices)):
#             success = result.get("success", False)
#             label = "SUCCESS" if success else "FAILED"
#             color = "#4CAF50" if success else "#F44336"
#             outcome_text.set_text(label)
#             outcome_text.set_color(color)
#             outcome_text.set_alpha(0.7)
#         else:
#             outcome_text.set_alpha(0.0)

#         return trail_line, drone_dot, source_dot, info_box, outcome_text

#     ani = animation.FuncAnimation(
#         fig, update, frames=len(indices), blit=False, interval=1000 / fps,
#     )
#     ani.save(out_path, writer="ffmpeg", fps=fps, dpi=150)
#     plt.close(fig)
#     print(f"  Saved recording: {out_path}")


# def record_all_models(args):
#     """Run 1 episode per config and save mp4 recordings."""
#     rec_dir = os.path.join(args.out_dir, "recordings")
#     os.makedirs(rec_dir, exist_ok=True)

#     seed = args.seed

#     for name, cfg in CONFIGS.items():
#         short = SHORT[name]
#         print(f"\n{'='*60}")
#         print(f"  Recording: {short}")
#         print(f"{'='*60}")

#         env = GaussianPuffEnv(
#             seed=seed,
#             source_mobile=cfg["source_mobile"],
#             stability_class="D",
#             info_map_size=0,
#             source_xy_min=cfg["source_xy_min"],
#             source_xy_max=cfg["source_xy_max"],
#             source_z_max=cfg["source_z_max"],
#         )

#         mode = cfg["mode"]
#         if mode == "mle_only":
#             conc_fn = _make_conc_fn_local(env)
#             res = run_episode_mle_only(env, conc_fn, args.v_max, seed,
#                                        search_budget=args.search_budget)
#         elif mode == "pf_kl":
#             conc_fn = _make_conc_fn_local(env)
#             res = run_episode_pf_kl(env, conc_fn, args.v_max, seed,
#                                     search_budget=args.search_budget)
#         else:
#             conc_fn = make_conc_fn(env)
#             sac_cfg = MetaSACConfig()
#             agent = MetaSACAgent(state_dim=15, act_dim=3, v_max=args.v_max, cfg=sac_cfg)
#             if not os.path.exists(cfg["ckpt"]):
#                 print(f"  [ERROR] Checkpoint not found: {cfg['ckpt']}")
#                 continue
#             agent.load(cfg["ckpt"])
#             print(f"  Loaded: {cfg['ckpt']}")
#             res = run_episode_rl(env, agent, conc_fn, args.v_max, seed,
#                                  search_budget=args.search_budget)

#         if res is None:
#             print(f"  [SKIP] No plume detected for {short}")
#             continue

#         status = "SUCCESS" if res["success"] else "FAILED"
#         print(f"  Episode: {status} | dist={res['final_dist']:.1f}m | steps={res['track_steps']}")

#         safe_name = short.replace("+", "_").replace(" ", "_").replace(":", "")
#         out_path = os.path.join(rec_dir, f"{safe_name}.mp4")
#         render_episode_video(res, short, out_path)

#         env.close()

#     print(f"\nAll recordings saved to: {rec_dir}/")


# def main():
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--episodes", type=int, default=100)
#     parser.add_argument("--v-max", type=float, default=5.0)
#     parser.add_argument("--seed", type=int, default=42)
#     parser.add_argument("--search-budget", type=int, default=1000)
#     parser.add_argument("--out-dir", type=str, default="eval_results")
#     parser.add_argument("--only", nargs="+", default=None,
#                         help="Run only these configs (by short name). "
#                              "Merges with existing results.json for the rest.")
#     args = parser.parse_args()

#     os.makedirs(args.out_dir, exist_ok=True)

#     # If --only is given, load previous results for configs we're skipping
#     prev_results = {}
#     results_path = os.path.join(args.out_dir, "results.json")
#     if args.only and os.path.exists(results_path):
#         with open(results_path) as f:
#             prev_results = json.load(f)

#     # Determine which configs to run
#     if args.only:
#         run_set = set(args.only)
#         configs_to_run = {n: c for n, c in CONFIGS.items()
#                           if SHORT[n] in run_set}
#     else:
#         configs_to_run = CONFIGS

#     all_results = {}
#     for name in CONFIGS:  # preserve ordering
#         if name in configs_to_run:
#             results = evaluate_model(name, CONFIGS[name], args)
#             all_results[name] = results
#         elif name in prev_results and prev_results[name]:
#             print(f"\n  Using cached results for: {name} ({len(prev_results[name])} episodes)")
#             all_results[name] = prev_results[name]
#         else:
#             all_results[name] = []

#     # Save raw results
#     serializable = {}
#     for name, results in all_results.items():
#         serializable[name] = []
#         for r in results:
#             # Previously loaded entries are already serialized dicts
#             if isinstance(r, dict) and "ts_pos" in r and isinstance(r["ts_pos"], list):
#                 sr = {k: v for k, v in r.items() if k != "ts_pos"}
#                 sr["ts_pos_start"] = r["ts_pos"][0] if r["ts_pos"] else None
#                 sr["ts_pos_end"] = r["ts_pos"][-1] if r["ts_pos"] else None
#                 serializable[name].append(sr)
#             else:
#                 serializable[name].append(r)

#     with open(results_path, "w") as f:
#         json.dump(serializable, f, indent=2, default=str)

#     # Generate plots
#     print("\n\nGenerating figures...")
#     plot_convergence(all_results, args.out_dir)
#     plot_mechanism(all_results, args.out_dir)
#     plot_trajectory_cbf(all_results, args.out_dir)

#     # Generate publication-quality plots
#     try:
#         from plot_publication import (
#             plot_cumulative_success, plot_estimation_error,
#             plot_final_distance_ecdf, plot_outcome_breakdown,
#             plot_adaptive_dashboard, plot_cbf_safety,
#         )
#         print("\nGenerating publication figures...")
#         plot_cumulative_success(all_results, args.out_dir)
#         plot_estimation_error(all_results, args.out_dir)
#         plot_final_distance_ecdf(all_results, args.out_dir)
#         plot_outcome_breakdown(all_results, args.out_dir)
#         plot_adaptive_dashboard(all_results, args.out_dir)
#         plot_cbf_safety(all_results, args.out_dir)
#     except ImportError:
#         print("  (plot_publication.py not found, skipping extra figures)")

#     # Print tables
#     print_tables(all_results)

#     print(f"\nAll results saved to: {args.out_dir}/")


# if __name__ == "__main__":
#     main()

#!/usr/bin/env python3
"""
Curriculum evaluation script.
  - Baseline 1: EMGR + MLE only (no PF, no KL, no RL)
  - Baseline 2: EMGR + MLE + PF + KL (no RL)  [ablation]
  - Stage 1-3:  Full hybrid RL system

Evaluates each in its exact training environment,
collects per-step metrics, and generates publication-quality figures + tables.

Usage:
    python eval_curriculum.py --episodes 100 --seed 42
    python eval_curriculum.py --record  # To render 3D high-res MP4s
"""
import argparse
import json
import numpy as np
import torch
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import matplotlib.ticker as mticker

from gaussian_puff_env import GaussianPuffEnv
from emgr_reward import OnlineMLE, EMGRTracker
from emgr_planner import EMGRPlanner, ParticleFilterEstimator
from safety_layer import RCBFSafetyLayer, RCBFConfig
from train import PerimeterExplorer, LevyExplorer
from train_rl import build_obs_15d, compute_kl_mismatch, make_conc_fn
from sac_agent import MetaSACAgent, MetaSACConfig

# --- ADDED FOR 3D RECORDING ---
from training_viz import TrainingViz 

# ─── Model configurations ────────────────────────────────────────────────────
# mode: "mle_only" | "pf_kl" | "rl"
CONFIGS = {
    "Baseline: EMGR only": dict(
        mode="mle_only",
        ckpt=None,
        source_mobile=False,
        source_xy_min=[88.0, 44.0],
        source_xy_max=[168.0, 84.0],
        source_z_max=12.0,
    ),
    "Ablation: EMGR+PF+KL": dict(
        mode="pf_kl",
        ckpt=None,
        source_mobile=False,
        source_xy_min=[88.0, 44.0],
        source_xy_max=[168.0, 84.0],
        source_z_max=12.0,
    ),
    "Stage 1: Static (small spawn)": dict(
        mode="rl",
        ckpt="checkpoints/models/meta_sac_latest_small_source_spawn.pt",
        source_mobile=False,
        source_xy_min=[88.0, 44.0],
        source_xy_max=[168.0, 84.0],
        source_z_max=8.0,
    ),
    "Stage 2: Static (full domain)": dict(
        mode="rl",
        ckpt="checkpoints/models/meta_sac_latest_source_expanded.pt",
        source_mobile=False,
        source_xy_min=[15.0, 15.0],
        source_xy_max=[241.0, 113.0],
        source_z_max=12.0,
    ),
    "Stage 3: Mobile source": dict(
        mode="rl",
        ckpt="checkpoints/models/meta_sac_latest_source_stochastic.pt",
        source_mobile=True,
        source_xy_min=[15.0, 15.0],
        source_xy_max=[241.0, 113.0],
        source_z_max=12.0,
    ),
}

COLORS = {
    "Baseline: EMGR only":           "#9E9E9E",
    "Ablation: EMGR+PF+KL":         "#E91E63",
    "Stage 1: Static (small spawn)": "#2196F3",
    "Stage 2: Static (full domain)": "#FF9800",
    "Stage 3: Mobile source":        "#4CAF50",
}
SHORT = {
    "Baseline: EMGR only":           "MLE+EMGR",
    "Ablation: EMGR+PF+KL":         "MLE+EMGR+PF+KL",
    "Stage 1: Static (small spawn)": "Stage 1",
    "Stage 2: Static (full domain)": "Stage 2",
    "Stage 3: Mobile source":        "Stage 3",
}


# ─── Concentration model (same as run_planner.py) ────────────────────────────

def _make_conc_fn_local(env):
    """Local conc_fn matching run_planner.py exactly."""
    def conc_fn(sensor_pos, source_pos, wind_vectors=None):
        is_sensor_single = sensor_pos.ndim == 1
        is_source_batched = source_pos.ndim == 2
        if is_sensor_single:
            sensor_pos = sensor_pos.reshape(1, 3)
        if not is_source_batched:
            source_pos = source_pos.reshape(1, 3)

        sim = env.fluid_sim
        N = sensor_pos.shape[0]

        if wind_vectors is not None:
            if wind_vectors.ndim == 1:
                wind_vectors = wind_vectors.reshape(1, 3)
            if wind_vectors.shape[0] != N:
                wind_vectors = np.tile(wind_vectors[0], (N, 1))
            u_wind = np.maximum(np.linalg.norm(wind_vectors[:, :2], axis=1), 1e-3)
            wind_dir = np.zeros((N, 3))
            wind_dir[:, 0] = wind_vectors[:, 0] / u_wind
            wind_dir[:, 1] = wind_vectors[:, 1] / u_wind
        else:
            wind_angle_rad = np.radians(sim.wind_model.get_angle_degrees())
            u_speed = max(sim.wind_model.base_speed, 1e-3)
            u_wind = np.full(N, u_speed)
            w_d = np.array([np.cos(wind_angle_rad), np.sin(wind_angle_rad), 0.0])
            wind_dir = np.tile(w_d, (N, 1))

        diff = sensor_pos - source_pos
        x = np.sum(diff * wind_dir, axis=1)
        y_vec = diff - (x[:, np.newaxis] * wind_dir)
        y = np.linalg.norm(y_vec, axis=1)
        z = sensor_pos[:, 2]
        H = source_pos[:, 2]

        time_of_travel = np.maximum(x / u_wind, 1e-6)
        sigma_0_sq = sim.sigma_0 ** 2
        sig2_y = sigma_0_sq + 2.0 * sim.K_D_Y * time_of_travel
        sig2_z = sigma_0_sq + 2.0 * sim.K_D_Z * time_of_travel
        sig_y = np.sqrt(sig2_y)
        sig_z = np.sqrt(sig2_z)

        gauss_y = np.exp(-0.5 * (y ** 2) / sig2_y)
        gauss_z = (np.exp(-0.5 * ((z - H) ** 2) / sig2_z)
                   + np.exp(-0.5 * ((z + H) ** 2) / sig2_z))
        norm = sim.Q / (2 * np.pi * u_wind * sig_y * sig_z)
        total_conc = norm * gauss_y * gauss_z
        total_conc[x < 0] = 0.0

        if is_sensor_single and not is_source_batched:
            return float(total_conc[0])
        return total_conc
    return conc_fn


def _compute_kl_local(kl_buffer, conc_fn, theta_hat, temp=0.01, window=50):
    """KL mismatch matching run_planner.py exactly."""
    if len(kl_buffer) < 10:
        return 0.0
    recent = kl_buffer[-window:]
    pos = np.array([m[0] for m in recent])
    c_obs = np.array([m[1] for m in recent])
    wind = np.array([m[2] for m in recent])
    c_pred = conc_fn(pos, theta_hat, wind)

    if np.ptp(c_pred) > 0:
        c_pred = (c_pred - np.min(c_pred)) / np.ptp(c_pred)
    if np.ptp(c_obs) > 0:
        c_obs = (c_obs - np.min(c_obs)) / np.ptp(c_obs)

    def softmax(x, t):
        e_x = np.exp((x - np.max(x)) / t)
        return e_x / (e_x.sum() + 1e-10)

    p = softmax(c_pred, temp)
    q = softmax(c_obs, temp)
    kl = np.sum(q * np.log((q + 1e-10) / (p + 1e-10)))
    return float(kl)


# ─── CBF metric helper ───────────────────────────────────────────────────────

def _collect_cbf_metrics(env, u_corr):
    corr_mag = np.linalg.norm(u_corr)
    cbf_active = corr_mag > 1e-6
    min_h = float("inf")
    for obs in env.obstacles:
        min_h = min(min_h, obs.h(env.p))
    if min_h == float("inf"):
        min_h = np.nan
    return corr_mag, cbf_active, min_h


# ─── Episode runners ─────────────────────────────────────────────────────────

def run_episode_mle_only(env, conc_fn, v_max, seed, search_budget=1000, max_track=2000, record=False, video_path=None, model_name=""):
    """Baseline: MLE-only estimator + EMGR planner. Matches old run_planner.py."""
    obs_raw, info = env.reset(seed=seed)

    mle = OnlineMLE(conc_fn=conc_fn, domain_min=env.DOMAIN_MIN, domain_max=env.DOMAIN_MAX,
                    seed=seed)
    emgr = EMGRTracker(conc_fn=conc_fn, epsilon=2.0, decay=0.995)
    planner = EMGRPlanner(conc_fn=conc_fn, domain_min=env.DOMAIN_MIN, domain_max=env.DOMAIN_MAX,
                          z_min=env.DRONE_Z_MIN, z_max=env.DRONE_Z_MAX, v_max=v_max,
                          dt=env.DT, n_candidates=42, epsilon=0.01, decay=0.995)
    safety = RCBFSafetyLayer(RCBFConfig(gamma=1.0, d_max=env.D_MAX, safety_margin=3.0))
    perimeter = PerimeterExplorer(domain_min=env.DOMAIN_MIN, domain_max=env.DOMAIN_MAX,
                                  v_max=v_max, z_flight=env.DRONE_Z_MIN + 6.0, stagnation_steps=1200)
    levy = LevyExplorer(v_max=v_max, seed=seed)

    plume_detected = False
    last_mle_pos = np.array([-999.0, -999.0, -999.0])
    SPATIAL_SPARSITY = 1.0

    ts_dist, ts_mle_err, ts_kl, ts_wact = [], [], [], []
    ts_cbf_corr, ts_cbf_active, ts_pos, ts_min_barrier = [], [], [], []
    ts_source = []

    # ── Phase 0: Search (perimeter + Levy) ──
    search_steps = 0
    for step in range(search_budget):
        search_steps += 1
        c_signal = max(env._y_sensor - env.BIAS, 0.0)
        if c_signal > env.CONC_NOISE_FLOOR:
            plume_detected = True
            if np.linalg.norm(env.p - last_mle_pos) >= SPATIAL_SPARSITY:
                mle.push(env.p, env._y_sensor, env.w)
                last_mle_pos = env.p.copy()
            planner.push_measurement(env.p, c_signal)

        theta_hat = mle.update()

        if not perimeter.completed:
            u = perimeter.get_action(env.p)
        else:
            u = levy.sample_action(env.p, env.DOMAIN_MIN, env.DOMAIN_MAX, env.w)

        # Safety filter (only when close)
        min_obs_dist = env.nearest_obstacle_distance(env.p)
        if min_obs_dist <= 10.0:
            u, u_corr, _ = safety.filter_action(u, env.p, env.obstacles)
            if min_obs_dist < 5.0:
                u = u * max(0.1, min_obs_dist / 5.0)
        else:
            u_corr = np.zeros(3)

        _, _, terminated, truncated, info = env.step(u)
        emgr.step(env.p, theta_hat)

        done = terminated or truncated or info.get("in_collision", False)
        if done:
            break
        if plume_detected and mle.is_active:
            break

    if not plume_detected:
        return None

    if done and not (plume_detected and mle.is_active):
        return None

    # ── SETUP RECORDING (Starts precisely at Phase 1) ──
    viz = None
    if record and video_path:
        viz = TrainingViz(env, update_every=1, show_info_map=False)
        viz.plotter.window_size = (1920, 1080)
        viz.on_episode_start(0)  # Trail starts from here
        viz.plotter.add_text(model_name, position="upper_edge", font_size=28, color="black", font="arial", name="bold_title")
        print(f"  [RECORD] Plume found! Capturing high-res 3D MP4 for {model_name}...")
        viz.plotter.open_movie(video_path, framerate=20, quality=10)

    # ── Phase 1: EMGR tracking (MLE only) ──
    track_steps = 0
    void_steps = 0
    max_void_streak = 0
    for step in range(max_track):
        track_steps += 1
        c_signal = max(env._y_sensor - env.BIAS, 0.0)
        has_signal = c_signal > env.CONC_NOISE_FLOOR
        void_steps = 0 if has_signal else void_steps + 1
        max_void_streak = max(max_void_streak, void_steps)

        if has_signal:
            if np.linalg.norm(env.p - last_mle_pos) >= SPATIAL_SPARSITY:
                mle.push(env.p, env._y_sensor, env.w)
                last_mle_pos = env.p.copy()
            planner.push_measurement(env.p, c_signal)

        theta_hat = mle.update()

        # EMGR planner
        emgr.step(env.p, theta_hat)
        planner.step(env.p, theta_hat)
        u = planner.get_action(env.p, theta_hat, env.obstacles)

        # Safety filter
        min_obs_dist = env.nearest_obstacle_distance(env.p)
        if min_obs_dist > 5.0:
            u_safe, u_corr = u, np.zeros(3)
        else:
            u_safe, u_corr, _ = safety.filter_action(u, env.p, env.obstacles)

        corr_mag, cbf_active, min_h = _collect_cbf_metrics(env, u_corr)

        _, _, terminated, truncated, info = env.step(u_safe)
        dist_to_src = np.linalg.norm(env.p - env.theta)
        mle_err = np.linalg.norm(theta_hat - env.theta)

        # ── RENDER FRAME ──
        if viz:
            viz.on_step(track_steps, 0, 0.0, {**info, "theta_hat": theta_hat, "dist_to_source": float(dist_to_src)})
            viz.plotter.write_frame()

        ts_dist.append(float(dist_to_src))
        ts_mle_err.append(float(mle_err))
        ts_kl.append(0.0)
        ts_wact.append(0.0)
        ts_cbf_corr.append(float(corr_mag))
        ts_cbf_active.append(bool(cbf_active))
        ts_pos.append(env.p.copy())
        ts_source.append(env.theta.copy())
        ts_min_barrier.append(float(min_h))

        # Convergence: consistent with RL eval (dist-only)
        if dist_to_src < 5.0:
            break
        if terminated or truncated or info.get("in_collision", False):
            break

    if viz:
        viz.close()

    return _pack_result(ts_dist, ts_mle_err, ts_kl, ts_wact, ts_cbf_corr,
                        ts_cbf_active, ts_min_barrier, ts_pos, track_steps,
                        search_steps, env, void_steps, max_void_streak,
                        ts_source_pos=ts_source)


def run_episode_pf_kl(env, conc_fn, v_max, seed, search_budget=1000, max_track=2000, record=False, video_path=None, model_name=""):
    """Ablation: MLE + PF + KL belief fusion, EMGR planner, no RL."""
    obs_raw, info = env.reset(seed=seed)

    mle = OnlineMLE(conc_fn=conc_fn, domain_min=env.DOMAIN_MIN, domain_max=env.DOMAIN_MAX,
                    seed=seed)
    pf = ParticleFilterEstimator(conc_fn=conc_fn, domain_min=env.DOMAIN_MIN, domain_max=env.DOMAIN_MAX,
                                 z_min=env.DRONE_Z_MIN, z_max=env.DRONE_Z_MAX, n_particles=500)
    emgr = EMGRTracker(conc_fn=conc_fn, epsilon=2.0, decay=0.995)
    planner = EMGRPlanner(conc_fn=conc_fn, domain_min=env.DOMAIN_MIN, domain_max=env.DOMAIN_MAX,
                          z_min=env.DRONE_Z_MIN, z_max=env.DRONE_Z_MAX, v_max=v_max,
                          dt=env.DT, n_candidates=42, epsilon=0.01, decay=0.995)
    safety = RCBFSafetyLayer(RCBFConfig(gamma=1.0, d_max=env.D_MAX, safety_margin=3.0))
    perimeter = PerimeterExplorer(domain_min=env.DOMAIN_MIN, domain_max=env.DOMAIN_MAX,
                                  v_max=v_max, z_flight=env.DRONE_Z_MIN + 6.0, stagnation_steps=1200)
    levy = LevyExplorer(v_max=v_max, seed=seed)

    plume_detected = False
    last_mle_pos = np.array([-999.0, -999.0, -999.0])
    SPATIAL_SPARSITY = 1.0
    kl_buffer = []

    ts_dist, ts_mle_err, ts_kl, ts_wact = [], [], [], []
    ts_cbf_corr, ts_cbf_active, ts_pos, ts_min_barrier = [], [], [], []
    ts_source = []

    # ── Phase 0: Search ──
    search_steps = 0
    for step in range(search_budget):
        search_steps += 1
        c_signal = max(env._y_sensor - env.BIAS, 0.0)
        if c_signal > env.CONC_NOISE_FLOOR:
            plume_detected = True
            if np.linalg.norm(env.p - last_mle_pos) >= SPATIAL_SPARSITY:
                mle.push(env.p, env._y_sensor, env.w)
                pf.push_measurement(env.p, env._y_sensor, env.w)
                kl_buffer.append((env.p.copy(), env._y_sensor, env.w.copy()))
                last_mle_pos = env.p.copy()
            planner.push_measurement(env.p, c_signal)

        # Belief fusion
        theta_mle = mle.update()
        kl_mismatch = compute_kl_mismatch(kl_buffer, conc_fn, theta_mle)
        if len(kl_buffer) > 100:
            kl_buffer.pop(0)

        if pf.is_active:
            theta_pf = pf.get_estimate()
            dist = np.linalg.norm(theta_mle - theta_pf)
            w_dist = 1.0 / (1.0 + np.exp(-(dist - 15.0)))
            w_kl = 1.0 - np.exp(-max(0.0, kl_mismatch * 10.0 - 0.2))
            w = max(w_dist, w_kl)
            theta_hat = (1.0 - w) * theta_mle + w * theta_pf
        else:
            theta_hat = theta_mle

        if not perimeter.completed:
            u = perimeter.get_action(env.p)
        else:
            u = levy.sample_action(env.p, env.DOMAIN_MIN, env.DOMAIN_MAX, env.w)

        min_obs_dist = env.nearest_obstacle_distance(env.p)
        if min_obs_dist <= 10.0:
            u, u_corr, _ = safety.filter_action(u, env.p, env.obstacles)
            if min_obs_dist < 5.0:
                u = u * max(0.1, min_obs_dist / 5.0)
        else:
            u_corr = np.zeros(3)

        _, _, terminated, truncated, info = env.step(u)
        emgr.step(env.p, theta_hat)

        done = terminated or truncated or info.get("in_collision", False)
        if done:
            break
        if plume_detected and mle.is_active:
            break

    if not plume_detected:
        return None
    if done and not (plume_detected and mle.is_active):
        return None

    # ── SETUP RECORDING (Starts precisely at Phase 1) ──
    viz = None
    if record and video_path:
        viz = TrainingViz(env, update_every=1, show_info_map=False)
        viz.plotter.window_size = (1920, 1080)
        viz.on_episode_start(0) 
        viz.plotter.add_text(model_name, position="upper_edge", font_size=28, color="black", font="arial", name="bold_title")
        print(f"  [RECORD] Plume found! Capturing high-res 3D MP4 for {model_name}...")
        viz.plotter.open_movie(video_path, framerate=20, quality=10)

    # ── Phase 1: EMGR tracking with PF+KL belief fusion ──
    track_steps = 0
    void_steps = 0
    max_void_streak = 0
    for step in range(max_track):
        track_steps += 1
        c_signal = max(env._y_sensor - env.BIAS, 0.0)
        has_signal = c_signal > env.CONC_NOISE_FLOOR
        void_steps = 0 if has_signal else void_steps + 1
        max_void_streak = max(max_void_streak, void_steps)

        if has_signal:
            if np.linalg.norm(env.p - last_mle_pos) >= SPATIAL_SPARSITY:
                mle.push(env.p, env._y_sensor, env.w)
                pf.push_measurement(env.p, env._y_sensor, env.w)
                kl_buffer.append((env.p.copy(), env._y_sensor, env.w.copy()))
                last_mle_pos = env.p.copy()
            planner.push_measurement(env.p, c_signal)

        # Belief fusion
        theta_mle = mle.update()
        kl_mismatch = compute_kl_mismatch(kl_buffer, conc_fn, theta_mle)
        if len(kl_buffer) > 100:
            kl_buffer.pop(0)

        if pf.is_active:
            theta_pf = pf.get_estimate()
            dist = np.linalg.norm(theta_mle - theta_pf)
            w_dist = 1.0 / (1.0 + np.exp(-(dist - 15.0)))
            w_kl = 1.0 - np.exp(-max(0.0, kl_mismatch * 10.0 - 0.2))
            w = max(w_dist, w_kl)
            theta_hat = (1.0 - w) * theta_mle + w * theta_pf
        else:
            theta_hat = theta_mle

        # EMGR planner
        emgr.step(env.p, theta_hat)
        planner.step(env.p, theta_hat)
        u = planner.get_action(env.p, theta_hat, env.obstacles)

        min_obs_dist = env.nearest_obstacle_distance(env.p)
        if min_obs_dist > 5.0:
            u_safe, u_corr = u, np.zeros(3)
        else:
            u_safe, u_corr, _ = safety.filter_action(u, env.p, env.obstacles)

        corr_mag, cbf_active, min_h = _collect_cbf_metrics(env, u_corr)

        _, _, terminated, truncated, info = env.step(u_safe)
        dist_to_src = np.linalg.norm(env.p - env.theta)
        mle_err = np.linalg.norm(theta_hat - env.theta)

        # ── RENDER FRAME ──
        if viz:
            viz.on_step(track_steps, 0, 0.0, {**info, "theta_hat": theta_hat, "dist_to_source": float(dist_to_src)})
            viz.plotter.write_frame()

        ts_dist.append(float(dist_to_src))
        ts_mle_err.append(float(mle_err))
        ts_kl.append(float(kl_mismatch))
        ts_wact.append(0.0)
        ts_cbf_corr.append(float(corr_mag))
        ts_cbf_active.append(bool(cbf_active))
        ts_pos.append(env.p.copy())
        ts_source.append(env.theta.copy())
        ts_min_barrier.append(float(min_h))

        # Convergence: consistent with RL eval (dist-only)
        if dist_to_src < 5.0:
            break
        if terminated or info.get("in_collision", False):
            break

    if viz:
        viz.close()

    return _pack_result(ts_dist, ts_mle_err, ts_kl, ts_wact, ts_cbf_corr,
                        ts_cbf_active, ts_min_barrier, ts_pos, track_steps,
                        search_steps, env, void_steps, max_void_streak,
                        ts_source_pos=ts_source)


def run_episode_rl(env, agent, conc_fn, v_max, seed, search_budget=1000, max_track=2000, record=False, video_path=None, model_name=""):
    """Full hybrid RL system: MLE + PF + KL + Meta-SAC blending."""
    obs_raw, info = env.reset(seed=seed)

    mle = OnlineMLE(conc_fn=conc_fn, domain_min=env.DOMAIN_MIN, domain_max=env.DOMAIN_MAX)
    pf = ParticleFilterEstimator(conc_fn=conc_fn, domain_min=env.DOMAIN_MIN, domain_max=env.DOMAIN_MAX,
                                 z_min=env.DRONE_Z_MIN, z_max=env.DRONE_Z_MAX)
    planner = EMGRPlanner(conc_fn=conc_fn, domain_min=env.DOMAIN_MIN, domain_max=env.DOMAIN_MAX,
                          z_min=env.DRONE_Z_MIN, z_max=env.DRONE_Z_MAX, v_max=v_max)
    emgr = EMGRTracker(conc_fn=conc_fn)
    safety = RCBFSafetyLayer(RCBFConfig(gamma=1.0, d_max=env.D_MAX, safety_margin=3.0))
    perimeter = PerimeterExplorer(domain_min=env.DOMAIN_MIN, domain_max=env.DOMAIN_MAX,
                                  v_max=v_max, z_flight=env.DRONE_Z_MIN + 6.0)
    levy = LevyExplorer(v_max=v_max, seed=seed)

    plume_detected = False
    kl_buffer = []
    void_steps = 0
    theta_hat = env.DOMAIN_MAX / 2.0

    ts_dist, ts_mle_err, ts_kl, ts_wact = [], [], [], []
    ts_cbf_corr, ts_cbf_active, ts_pos, ts_min_barrier = [], [], [], []
    ts_source = []

    # ── Phase 0: Search ──
    search_steps = 0
    for step in range(search_budget):
        search_steps += 1
        c_signal = max(env._y_sensor - env.BIAS, 0.0)
        if c_signal > env.CONC_NOISE_FLOOR:
            mle.push(env.p, env._y_sensor, env.w)
            pf.push_measurement(env.p, env._y_sensor, env.w)
            planner.push_measurement(env.p, c_signal)
            plume_detected = True

        u = perimeter.get_action(env.p) if not perimeter.completed else \
            levy.sample_action(env.p, env.DOMAIN_MIN, env.DOMAIN_MAX, env.w)
        u_safe, u_corr, _ = safety.filter_action(u, env.p, env.obstacles)
        _, _, _, _, info = env.step(u_safe)

        if plume_detected and mle.is_active:
            break

    if not plume_detected:
        return None

    # ── SETUP RECORDING (Starts precisely at Phase 1) ──
    viz = None
    if record and video_path:
        viz = TrainingViz(env, update_every=1, show_info_map=False)
        viz.plotter.window_size = (1920, 1080)
        viz.on_episode_start(0) 
        viz.plotter.add_text(model_name, position="upper_edge", font_size=28, color="black", font="arial", name="bold_title")
        print(f"  [RECORD] Plume found! Capturing high-res 3D MP4 for {model_name}...")
        viz.plotter.open_movie(video_path, framerate=20, quality=10)

    # ── Phase 1: Hybrid RL tracking ──
    track_steps = 0
    max_void_streak = 0

    for step in range(max_track):
        track_steps += 1

        c_signal = max(env._y_sensor - env.BIAS, 0.0)
        has_signal = c_signal > env.CONC_NOISE_FLOOR
        void_steps = 0 if has_signal else void_steps + 1
        max_void_streak = max(max_void_streak, void_steps)

        if has_signal:
            mle.push(env.p, env._y_sensor, env.w)
            pf.push_measurement(env.p, env._y_sensor, env.w)
            planner.push_measurement(env.p, c_signal)
            kl_buffer.append((env.p.copy(), env._y_sensor, env.w.copy()))

        if len(kl_buffer) > 100:
            kl_buffer.pop(0)
        theta_mle = mle.update()
        kl_mismatch = compute_kl_mismatch(kl_buffer, conc_fn, theta_mle)

        # Belief Fusion
        w_explore_base = 1.0 - np.exp(-max(0.0, kl_mismatch * 10.0 - 0.2))
        if pf.is_active:
            theta_pf = pf.get_estimate()
            w_dist = 1.0 / (1.0 + np.exp(-(np.linalg.norm(theta_mle - theta_pf) - 15.0)))
            w_fusion = max(w_dist, w_explore_base)
            theta_hat = (1.0 - w_fusion) * theta_mle + w_fusion * theta_pf
        else:
            theta_hat = theta_mle

        # Meta-Weights
        dist_to_est = np.linalg.norm(env.p - theta_hat)
        w_prox = (1.0 - np.clip((dist_to_est - 5.0) / 30.0, 0.0, 1.0)) * 0.6
        w_v = np.clip((void_steps - 20) / 20.0, 0.0, 1.0)
        w_act = max(0.1, w_explore_base, w_prox, w_v)

        # Action Generation
        emgr.step(env.p, theta_hat)
        planner.step(env.p, theta_hat)
        v_math = planner.get_action(env.p, theta_hat, env.obstacles)

        if np.any(np.isnan(v_math)):
            v_math = np.zeros(3)
            w_act = 1.0

        obs_15d = build_obs_15d(env, v_math, kl_mismatch,
                                pf.get_entropy() if pf.is_active else 0.0,
                                void_steps, emgr, v_max)

        with torch.no_grad():
            raw_action = agent.select_action(obs_15d)

        u_proposed = (1.0 - w_act) * v_math + (w_act * agent.decode_action(raw_action))
        u_safe, u_corr, _ = safety.filter_action(u_proposed, env.p, env.obstacles)

        corr_mag, cbf_active, min_h = _collect_cbf_metrics(env, u_corr)

        _, _, terminated, truncated, info = env.step(u_safe)
        dist_to_src = np.linalg.norm(env.p - env.theta)
        mle_err = np.linalg.norm(theta_hat - env.theta)

        # ── RENDER FRAME ──
        if viz:
            viz.on_step(track_steps, 0, 0.0, {**info, "theta_hat": theta_hat, "dist_to_source": float(dist_to_src)})
            viz.plotter.write_frame()

        ts_dist.append(float(dist_to_src))
        ts_mle_err.append(float(mle_err))
        ts_kl.append(float(kl_mismatch))
        ts_wact.append(float(w_act))
        ts_cbf_corr.append(float(corr_mag))
        ts_cbf_active.append(bool(cbf_active))
        ts_pos.append(env.p.copy())
        ts_source.append(env.theta.copy())
        ts_min_barrier.append(float(min_h))

        if terminated or dist_to_src < 5.0 or truncated:
            break

    if viz:
        viz.close()

    return _pack_result(ts_dist, ts_mle_err, ts_kl, ts_wact, ts_cbf_corr,
                        ts_cbf_active, ts_min_barrier, ts_pos, track_steps,
                        search_steps, env, void_steps, max_void_streak,
                        ts_source_pos=ts_source)


def _pack_result(ts_dist, ts_mle_err, ts_kl, ts_wact, ts_cbf_corr,
                 ts_cbf_active, ts_min_barrier, ts_pos, track_steps,
                 search_steps, env, void_steps=0, max_void_streak=0,
                 ts_source_pos=None):
    final_dist = ts_dist[-1] if ts_dist else float("inf")
    success = final_dist < 5.0

    # Classify outcome
    if success:
        outcome = "success"
    elif max_void_streak > 100:
        outcome = "plume_lost"
    else:
        outcome = "failed"

    return dict(
        success=success,
        outcome=outcome,
        final_dist=final_dist,
        track_steps=track_steps,
        search_steps=search_steps,
        void_steps_final=void_steps,
        max_void_streak=max_void_streak,
        ts_dist=ts_dist,
        ts_mle_err=ts_mle_err,
        ts_kl=ts_kl,
        ts_wact=ts_wact,
        ts_cbf_corr=ts_cbf_corr,
        ts_cbf_active=ts_cbf_active,
        ts_min_barrier=ts_min_barrier,
        ts_pos=[p.tolist() for p in ts_pos],
        ts_source_pos=[p.tolist() for p in ts_source_pos] if ts_source_pos else None,
        source_pos=env.theta.tolist(),
        obstacles=[(o.center.tolist(), float(o.radius)) for o in env.obstacles
                    if hasattr(o, 'radius')],
    )


# ─── Evaluate one config ─────────────────────────────────────────────────────

def evaluate_model(name, cfg, args):
    print(f"\n{'='*60}")
    print(f"  Evaluating: {name}")
    print(f"  Mode: {cfg['mode']}, mobile={cfg['source_mobile']}")
    print(f"  Spawn: [{cfg['source_xy_min']}..{cfg['source_xy_max']}], z_max={cfg['source_z_max']}")
    print(f"{'='*60}")

    env = GaussianPuffEnv(
        seed=args.seed,
        source_mobile=cfg["source_mobile"],
        stability_class="D",
        info_map_size=0,
        source_xy_min=cfg["source_xy_min"],
        source_xy_max=cfg["source_xy_max"],
        source_z_max=cfg["source_z_max"],
    )

    mode = cfg["mode"]
    agent = None

    if mode == "mle_only":
        conc_fn = _make_conc_fn_local(env)
        print(f"  MLE-only baseline (no PF, no KL, no RL).\n")
    elif mode == "pf_kl":
        conc_fn = _make_conc_fn_local(env)
        print(f"  Ablation: EMGR + PF + KL (no RL).\n")
    else:  # rl
        conc_fn = make_conc_fn(env)
        sac_cfg = MetaSACConfig()
        agent = MetaSACAgent(state_dim=15, act_dim=3, v_max=args.v_max, cfg=sac_cfg)
        if not os.path.exists(cfg["ckpt"]):
            print(f"  [ERROR] Checkpoint not found: {cfg['ckpt']}")
            return []
        agent.load(cfg["ckpt"])
        print(f"  Loaded: {cfg['ckpt']}\n")

    results = []
    skipped = 0
    for ep in range(args.episodes):
        seed_ep = args.seed + ep

        if mode == "mle_only":
            res = run_episode_mle_only(env, conc_fn, args.v_max, seed_ep,
                                       search_budget=args.search_budget)
        elif mode == "pf_kl":
            res = run_episode_pf_kl(env, conc_fn, args.v_max, seed_ep,
                                    search_budget=args.search_budget)
        else:
            res = run_episode_rl(env, agent, conc_fn, args.v_max, seed_ep,
                                 search_budget=args.search_budget)

        if res is None:
            skipped += 1
            continue
        results.append(res)
        status = "OK " if res["success"] else "FAIL"
        print(f"  Ep {ep+1:3d} | {status} | dist={res['final_dist']:6.1f}m | "
              f"steps={res['track_steps']:4d} | search={res['search_steps']:4d}")

    n_valid = len(results)
    if n_valid > 0:
        n_success = sum(r["success"] for r in results)
        print(f"\n  Summary: {n_success}/{n_valid} success "
              f"({100*n_success/n_valid:.1f}%), {skipped} skipped (no plume)")
    else:
        print(f"\n  Summary: 0 valid episodes, {skipped} skipped")
    return results


# ─── Plotting ────────────────────────────────────────────────────────────────

def set_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9,
        "axes.labelsize": 10,
        "axes.titlesize": 10,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
        "lines.linewidth": 1.2,
    })


def pad_and_stack(series_list, max_len=None):
    if max_len is None:
        max_len = max(len(s) for s in series_list)
    out = np.full((len(series_list), max_len), np.nan)
    for i, s in enumerate(series_list):
        n = min(len(s), max_len)
        out[i, :n] = s[:n]
        if n < max_len:
            out[i, n:] = s[-1] if len(s) > 0 else np.nan
    return out


def plot_convergence(all_results, out_dir):
    """Plot 1: Distance-to-source convergence curves with percentile bands."""
    set_style()
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    max_steps = 800

    for name, results in all_results.items():
        if not results:
            continue
        dists = [r["ts_dist"] for r in results]
        mat = pad_and_stack(dists, max_len=max_steps)
        median = np.nanmedian(mat, axis=0)
        p25 = np.nanpercentile(mat, 25, axis=0)
        p75 = np.nanpercentile(mat, 75, axis=0)
        steps = np.arange(max_steps)

        color = COLORS[name]
        ax.plot(steps, median, color=color, label=SHORT[name])
        ax.fill_between(steps, p25, p75, color=color, alpha=0.15)

    ax.axhline(y=5.0, color="red", linestyle="--", linewidth=0.8, alpha=0.6, label="Success (5m)")
    ax.set_xlabel("Tracking Step")
    ax.set_ylabel("Distance to Source (m)")
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper left", framealpha=0.95, edgecolor="none",
              fontsize=5.5, handlelength=1.0, handletextpad=0.4,
              labelspacing=0.3, borderpad=0.3)
    ax.grid(True, alpha=0.3)
    fig.savefig(os.path.join(out_dir, "fig_convergence.pdf"))
    fig.savefig(os.path.join(out_dir, "fig_convergence.png"))
    plt.close(fig)
    print(f"  Saved: fig_convergence.pdf")


def plot_mechanism(all_results, out_dir):
    """Plot 2: Meta-weight w_act and KL mismatch (dual axis) for Stage 3."""
    set_style()
    name = "Stage 3: Mobile source"
    results = all_results.get(name, [])
    if not results:
        return

    max_steps = 800
    wact_mat = pad_and_stack([r["ts_wact"] for r in results], max_len=max_steps)
    kl_mat = pad_and_stack([r["ts_kl"] for r in results], max_len=max_steps)

    wact_med = np.nanmedian(wact_mat, axis=0)
    kl_med = np.nanmedian(kl_mat, axis=0)
    wact_25 = np.nanpercentile(wact_mat, 25, axis=0)
    wact_75 = np.nanpercentile(wact_mat, 75, axis=0)
    steps = np.arange(max_steps)

    fig, ax1 = plt.subplots(figsize=(3.5, 2.5))
    color_w = "#4CAF50"
    color_kl = "#E91E63"

    ax1.plot(steps, wact_med, color=color_w, label=r"$w_{\mathrm{act}}$ (median)")
    ax1.fill_between(steps, wact_25, wact_75, color=color_w, alpha=0.12)
    ax1.set_xlabel("Tracking Step")
    ax1.set_ylabel(r"Meta-weight $w_{\mathrm{act}}$", color=color_w)
    ax1.tick_params(axis="y", labelcolor=color_w)
    ax1.set_ylim(0, 1.05)

    ax2 = ax1.twinx()
    ax2.plot(steps, kl_med, color=color_kl, linestyle="--", label="KL mismatch (median)")
    ax2.set_ylabel("KL Mismatch", color=color_kl)
    ax2.tick_params(axis="y", labelcolor=color_kl)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=7, framealpha=0.9)
    ax1.grid(True, alpha=0.3)

    fig.savefig(os.path.join(out_dir, "fig_mechanism.pdf"))
    fig.savefig(os.path.join(out_dir, "fig_mechanism.png"))
    plt.close(fig)
    print(f"  Saved: fig_mechanism.pdf")


def plot_trajectory_cbf(all_results, out_dir):
    """Plot 3: Representative trajectory with CBF safety margins."""
    set_style()
    name = "Stage 3: Mobile source"
    results = all_results.get(name, [])
    if not results:
        return

    # Only consider episodes that have full trajectory data
    results = [r for r in results if "ts_pos" in r and r["ts_pos"]]
    if not results:
        print("  Skipped: fig_trajectory_cbf (no trajectory data)")
        return

    successes = [r for r in results if r["success"]]
    if not successes:
        successes = results
    med_steps = np.median([r["track_steps"] for r in successes])
    ep = min(successes, key=lambda r: abs(r["track_steps"] - med_steps))

    pos = np.array(ep["ts_pos"])
    source = np.array(ep["source_pos"])
    obstacles = ep["obstacles"]

    fig, ax = plt.subplots(figsize=(3.5, 3.0))

    for (cx, cy, cz), radius in obstacles:
        ax.add_patch(Circle((cx, cy), radius, color="gray", alpha=0.5, zorder=3))
        ax.add_patch(Circle((cx, cy), radius + 3.0,
                            fill=False, edgecolor="red", linestyle="--",
                            linewidth=0.7, alpha=0.6, zorder=3))

    T = len(pos)
    for i in range(T - 1):
        frac = i / max(T - 1, 1)
        color = plt.cm.viridis(frac)
        ax.plot(pos[i:i+2, 0], pos[i:i+2, 1], color=color, linewidth=0.8, zorder=4)

    ax.plot(pos[0, 0], pos[0, 1], "^", color="blue", markersize=6, zorder=5, label="Start")
    ax.plot(pos[-1, 0], pos[-1, 1], "s", color="green", markersize=6, zorder=5, label="End")
    ax.plot(source[0], source[1], "x", color="red", markersize=10, markeredgewidth=2,
            zorder=6, label="Source")
    ax.add_patch(Circle((source[0], source[1]), 5.0,
                        fill=False, edgecolor="red", linestyle=":", linewidth=0.8, zorder=2))

    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_aspect("equal")
    ax.legend(loc="upper left", fontsize=7, framealpha=0.9)

    sm = plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(0, T))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Step", fontsize=8)

    fig.savefig(os.path.join(out_dir, "fig_trajectory_cbf.pdf"))
    fig.savefig(os.path.join(out_dir, "fig_trajectory_cbf.png"))
    plt.close(fig)
    print(f"  Saved: fig_trajectory_cbf.pdf")


def print_tables(all_results):
    # ── Table 1: Performance Summary ──
    print("\n" + "="*80)
    print("TABLE 1: Performance Summary")
    print("="*80)
    header = f"{'Method':<30} {'Success':>8} {'Med Dist':>10} {'Med Steps':>10} {'5th Dist':>10} {'95th Dist':>10}"
    print(header)
    print("-" * len(header))

    latex_rows = []
    for name, results in all_results.items():
        if not results:
            continue
        n_valid = len(results)
        n_success = sum(r["success"] for r in results)
        dists = [r["final_dist"] for r in results]
        steps = [r["track_steps"] for r in results]
        sr = 100 * n_success / n_valid
        med_d = np.median(dists)
        p5_d = np.percentile(dists, 5)
        p95_d = np.percentile(dists, 95)
        med_s = np.median(steps)

        print(f"{SHORT[name]:<30} {sr:>7.1f}% {med_d:>9.1f}m {med_s:>9.0f} {p5_d:>9.1f}m {p95_d:>9.1f}m")
        latex_rows.append(
            f"{SHORT[name]} & {sr:.1f}\\% & {med_d:.1f} [{p5_d:.1f}, {p95_d:.1f}] & {med_s:.0f} \\\\"
        )

    print("\nLaTeX:")
    for row in latex_rows:
        print(f"  {row}")

    # ── Table 2: CBF Safety Statistics ──
    print("\n" + "="*80)
    print("TABLE 2: RCBF Safety Statistics")
    print("="*80)
    header2 = f"{'Method':<30} {'Interv %':>10} {'Max Corr':>10} {'Med Corr':>10} {'Min h(x)':>10} {'Violations':>10}"
    print(header2)
    print("-" * len(header2))

    latex_rows2 = []
    for name, results in all_results.items():
        if not results:
            continue
        all_corr, all_active, all_min_h = [], [], []
        for r in results:
            all_corr.extend(r["ts_cbf_corr"])
            all_active.extend(r["ts_cbf_active"])
            all_min_h.extend([h for h in r["ts_min_barrier"] if not np.isnan(h)])

        total = len(all_active)
        n_active = sum(all_active)
        interv_pct = 100 * n_active / total if total > 0 else 0.0
        active_corr = [c for c, a in zip(all_corr, all_active) if a]
        max_corr = max(active_corr) if active_corr else 0.0
        med_corr = np.median(active_corr) if active_corr else 0.0
        min_h = min(all_min_h) if all_min_h else float("nan")
        violations = sum(1 for h in all_min_h if h < 0)

        print(f"{SHORT[name]:<30} {interv_pct:>9.1f}% {max_corr:>9.2f} {med_corr:>9.2f} {min_h:>9.2f} {violations:>10d}")
        latex_rows2.append(
            f"{SHORT[name]} & {interv_pct:.1f}\\% & {max_corr:.2f} & {med_corr:.2f} & {min_h:.2f} & {violations} \\\\"
        )

    print("\nLaTeX:")
    for row in latex_rows2:
        print(f"  {row}")


# ─── Video Recording (NEW 3D IMPLEMENTATION) ────────────────────────────────

def record_all_models(args):
    """Run 1 guaranteed Phase 1 episode per config using 3D TrainingViz and save as MP4."""
    rec_dir = os.path.join(args.out_dir, "recordings")
    os.makedirs(rec_dir, exist_ok=True)
    base_seed = args.seed

    for name, cfg in CONFIGS.items():
        short = SHORT[name]
        print(f"\n{'='*60}")
        print(f"  3D Recording: {short}")
        print(f"{'='*60}")

        mode = cfg["mode"]
        agent = None
        
        # Load the RL Agent once per config if needed
        if mode == "rl":
            sac_cfg = MetaSACConfig()
            agent = MetaSACAgent(state_dim=15, act_dim=3, v_max=args.v_max, cfg=sac_cfg)
            if not os.path.exists(cfg["ckpt"]):
                print(f"  [ERROR] Checkpoint not found: {cfg['ckpt']}. Skipping this config.")
                continue
            agent.load(cfg["ckpt"])
            print(f"  Loaded: {cfg['ckpt']}")

        safe_name = short.replace("+", "_").replace(" ", "_").replace(":", "")
        video_path = os.path.join(rec_dir, f"{safe_name}.mp4")

        current_seed = base_seed
        
        # Retry loop to guarantee we get a valid Phase 1 recording
        while True:
            env = GaussianPuffEnv(
                seed=current_seed,
                source_mobile=cfg["source_mobile"],
                stability_class="D",
                info_map_size=0,
                source_xy_min=cfg["source_xy_min"],
                source_xy_max=cfg["source_xy_max"],
                source_z_max=cfg["source_z_max"],
            )

            # Route execution to the correct runner
            if mode == "mle_only":
                conc_fn = _make_conc_fn_local(env)
                res = run_episode_mle_only(env, conc_fn, args.v_max, current_seed, args.search_budget, record=True, video_path=video_path, model_name=short)
            elif mode == "pf_kl":
                conc_fn = _make_conc_fn_local(env)
                res = run_episode_pf_kl(env, conc_fn, args.v_max, current_seed, args.search_budget, record=True, video_path=video_path, model_name=short)
            else:
                conc_fn = make_conc_fn(env)
                res = run_episode_rl(env, agent, conc_fn, args.v_max, current_seed, args.search_budget, record=True, video_path=video_path, model_name=short)

            env.close()

            # If res is None, the drone never found the plume in Phase 0. Retrying!
            if res is None:
                print(f"  [SKIP] No plume detected on seed {current_seed}. Retrying with seed {current_seed + 1}...")
                current_seed += 1
            else:
                status = "SUCCESS" if res["success"] else "FAILED"
                print(f"  Saved 3D MP4: {video_path} | {status} | dist={res['final_dist']:.1f}m")
                break # Move to the next config

    print(f"\nAll 3D recordings successfully saved to: {rec_dir}/")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--v-max", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--search-budget", type=int, default=1000)
    parser.add_argument("--out-dir", type=str, default="eval_results")
    parser.add_argument("--only", nargs="+", default=None,
                        help="Run only these configs (by short name). "
                             "Merges with existing results.json for the rest.")
    
    # ─── RECORD FLAG ───
    parser.add_argument("--record", action="store_true",
                        help="Generate high-resolution 3D MP4 video recordings of 1 episode per config.")
    
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # ─── RECORDING MODE EXECUTION ───
    if args.record:
        print(f"\n{'='*80}")
        print("  VIDEO RECORDING MODE (--record active)")
        print("  Running until 1 valid plume-tracking episode per config is captured...")
        print(f"{'='*80}")
        record_all_models(args)
        return  # Exit cleanly without running the full massive evaluation loop

    # If --only is given, load previous results for configs we're skipping
    prev_results = {}
    results_path = os.path.join(args.out_dir, "results.json")
    if args.only and os.path.exists(results_path):
        with open(results_path) as f:
            prev_results = json.load(f)

    # Determine which configs to run
    if args.only:
        run_set = set(args.only)
        configs_to_run = {n: c for n, c in CONFIGS.items()
                          if SHORT[n] in run_set}
    else:
        configs_to_run = CONFIGS

    all_results = {}
    for name in CONFIGS:  # preserve ordering
        if name in configs_to_run:
            results = evaluate_model(name, CONFIGS[name], args)
            all_results[name] = results
        elif name in prev_results and prev_results[name]:
            print(f"\n  Using cached results for: {name} ({len(prev_results[name])} episodes)")
            all_results[name] = prev_results[name]
        else:
            all_results[name] = []

    # Save raw results
    serializable = {}
    for name, results in all_results.items():
        serializable[name] = []
        for r in results:
            # Previously loaded entries are already serialized dicts
            if isinstance(r, dict) and "ts_pos" in r and isinstance(r["ts_pos"], list):
                sr = {k: v for k, v in r.items() if k != "ts_pos"}
                sr["ts_pos_start"] = r["ts_pos"][0] if r["ts_pos"] else None
                sr["ts_pos_end"] = r["ts_pos"][-1] if r["ts_pos"] else None
                serializable[name].append(sr)
            else:
                serializable[name].append(r)

    with open(results_path, "w") as f:
        json.dump(serializable, f, indent=2, default=str)

    # Generate plots
    print("\n\nGenerating figures...")
    plot_convergence(all_results, args.out_dir)
    plot_mechanism(all_results, args.out_dir)
    plot_trajectory_cbf(all_results, args.out_dir)

    # Generate publication-quality plots
    try:
        from plot_publication import (
            plot_cumulative_success, plot_estimation_error,
            plot_final_distance_ecdf, plot_outcome_breakdown,
            plot_adaptive_dashboard, plot_cbf_safety,
        )
        print("\nGenerating publication figures...")
        plot_cumulative_success(all_results, args.out_dir)
        plot_estimation_error(all_results, args.out_dir)
        plot_final_distance_ecdf(all_results, args.out_dir)
        plot_outcome_breakdown(all_results, args.out_dir)
        plot_adaptive_dashboard(all_results, args.out_dir)
        plot_cbf_safety(all_results, args.out_dir)
    except ImportError:
        print("  (plot_publication.py not found, skipping extra figures)")

    # Print tables
    print_tables(all_results)

    print(f"\nAll results saved to: {args.out_dir}/")


if __name__ == "__main__":
    main()