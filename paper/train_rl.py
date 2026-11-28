

# """
# train_rl.py — Meta-SAC Residual RL Agent built ON TOP of the EMGR+PF baseline.

# The pure math EMGR planner drives the drone. The SAC agent watches.
# If KL mismatch spikes, the SAC agent takes over to explore and resolve the ambiguity,
# learning via the Earth Mover's Distance (EMD) of the Particle Filter.
# """

# import sys
# import matplotlib
# if "--viz" in sys.argv:
#     matplotlib.use("TkAgg")
# else:
#     matplotlib.use("Agg")

# import argparse
# import os
# import time
# import numpy as np
# import torch
# from scipy.stats import wasserstein_distance

# from gaussian_puff_env import GaussianPuffEnv
# from emgr_reward import OnlineMLE, EMGRTracker
# from emgr_planner import EMGRPlanner, ParticleFilterEstimator
# from train import PerimeterExplorer, LevyExplorer
# from safety_layer import RCBFSafetyLayer, RCBFConfig
# from training_viz import TrainingViz

# # --- IMPORT YOUR RL AGENT ---
# from sac_agent import MetaSACAgent, MetaSACConfig

# # ─── NEW: Logger Utility ─────────────────────────────────────────────────────
# class Logger(object):
#     """Duplicates sys.stdout to both the terminal and a log file."""
#     def __init__(self, filename):
#         self.terminal = sys.stdout
#         self.log = open(filename, "a")

#     def write(self, message):
#         self.terminal.write(message)
#         self.log.write(message)
#         self.log.flush()  # Flush immediately to save data if script crashes

#     def flush(self):
#         self.terminal.flush()
#         self.log.flush()

# # ... (Keep make_conc_fn, _analytical_conc, compute_kl_mismatch exactly as they were in baseline) ...
# def make_conc_fn(env: GaussianPuffEnv):
#     def conc_fn(sensor_pos, source_pos, wind_vectors=None):
#         return _analytical_conc(sensor_pos, source_pos, env, wind_vectors)
#     return conc_fn

# def _analytical_conc(sensor_pos, source_pos, env, wind_vectors=None):
#     is_sensor_single = sensor_pos.ndim == 1
#     is_source_batched = source_pos.ndim == 2
#     if is_sensor_single: sensor_pos = sensor_pos.reshape(1, 3)
#     if not is_source_batched: source_pos = source_pos.reshape(1, 3)
#     sim = env.fluid_sim; N = sensor_pos.shape[0]
#     if wind_vectors is not None:
#         if wind_vectors.ndim == 1: wind_vectors = wind_vectors.reshape(1, 3)
#         if wind_vectors.shape[0] != N: wind_vectors = np.tile(wind_vectors[0], (N, 1))
#         u_wind = np.maximum(np.linalg.norm(wind_vectors[:, :2], axis=1), 1e-3)
#         wind_dir = np.zeros((N, 3))
#         wind_dir[:, 0] = wind_vectors[:, 0] / u_wind
#         wind_dir[:, 1] = wind_vectors[:, 1] / u_wind
#     else:
#         wind_angle_rad = np.radians(sim.wind_model.get_angle_degrees())
#         u_speed = max(sim.wind_model.base_speed, 1e-3)
#         u_wind = np.full(N, u_speed)
#         w_d = np.array([np.cos(wind_angle_rad), np.sin(wind_angle_rad), 0.0])
#         wind_dir = np.tile(w_d, (N, 1))
#     diff = sensor_pos - source_pos
#     x = np.sum(diff * wind_dir, axis=1)
#     y_vec = diff - (x[:, np.newaxis] * wind_dir)
#     y = np.linalg.norm(y_vec, axis=1)
#     z = sensor_pos[:, 2]; H = source_pos[:, 2]
#     time_of_travel = np.maximum(x / u_wind, 1e-6)
#     sigma_0_sq = sim.sigma_0 ** 2
#     sig2_y = sigma_0_sq + 2.0 * sim.K_D_Y * time_of_travel
#     sig2_z = sigma_0_sq + 2.0 * sim.K_D_Z * time_of_travel
#     sig_y = np.sqrt(sig2_y); sig_z = np.sqrt(sig2_z)
#     gauss_y = np.exp(-0.5 * (y ** 2) / sig2_y)
#     gauss_z = np.exp(-0.5 * ((z - H) ** 2) / sig2_z) + np.exp(-0.5 * ((z + H) ** 2) / sig2_z)
#     norm = sim.Q / (2 * np.pi * u_wind * sig_y * sig_z)
#     total_conc = norm * gauss_y * gauss_z
#     total_conc[x < 0] = 0.0
#     if is_sensor_single and not is_source_batched: return float(total_conc[0])
#     return total_conc

# def compute_kl_mismatch(kl_buffer, conc_fn, theta_hat, temp=1.0, window=50):
#     if len(kl_buffer) < 10: return 0.0
#     recent = kl_buffer[-window:]
#     pos = np.array([m[0] for m in recent]); c_obs = np.array([m[1] for m in recent]); wind = np.array([m[2] for m in recent])
#     c_pred = conc_fn(pos, theta_hat, wind)
#     if np.ptp(c_pred) > 0: c_pred = (c_pred - np.min(c_pred)) / np.ptp(c_pred)
#     if np.ptp(c_obs) > 0: c_obs = (c_obs - np.min(c_obs)) / np.ptp(c_obs)
#     def softmax(x, t):
#         e_x = np.exp((x - np.max(x)) / t)
#         return e_x / (e_x.sum() + 1e-10)
#     p = softmax(c_pred, temp); q = softmax(c_obs, temp)
#     return float(np.sum(q * np.log((q + 1e-10) / (p + 1e-10))))

# # ─── 1. The 15D Observation Builder ──────────────────────────────────────────
# def build_obs_15d(env, v_math, kl_mismatch, pf_entropy, void_steps, emgr, v_max=8.0):
#     """The RL Agent's subtle view of the world."""
#     p_norm = env.p / env.DOMAIN_MAX
#     w_norm = np.clip(env.w / env.WIND_MAX, -1.0, 1.0) * 0.5 + 0.5
    
#     c_signal = max(env._y_sensor - env.BIAS, 0.0)
#     c_norm = float(np.clip(np.log1p(c_signal / env.CONC_LOG_SCALE) / np.log1p(env.CONC_SIG_CEIL / env.CONC_LOG_SCALE), 0.0, 1.0))
#     c_det = 1.0 if c_signal > env.CONC_NOISE_FLOOR else 0.0
    
#     # Scale math hint down if KL mismatch is high (Agent sees the math losing confidence)
#     w_explore = 1.0 - np.exp(-max(0.0, kl_mismatch - 0.05))
#     v_mag = float(np.linalg.norm(v_math))
#     emgr_hint = (v_math / v_max * (1.0 - w_explore)).astype(np.float32) if v_mag > 1e-6 else np.zeros(3, dtype=np.float32)
    
#     kl_norm = float(np.clip(kl_mismatch / 10.0, 0.0, 1.0))
#     ent_norm = float(np.clip(pf_entropy / 6.0, 0.0, 1.0)) # PF Shannon entropy is usually ~0 to 6
#     void_norm = float(np.clip(void_steps / 200.0, 0.0, 1.0))
#     zeta_norm = float(emgr.get_zeta_inv_normalized(scale=1e6))

#     return np.array([
#         p_norm[0], p_norm[1], p_norm[2],       # 1-3 position
#         w_norm[0], w_norm[1], w_norm[2],       # 4-6 wind
#         c_norm, c_det,                         # 7-8 concentration
#         emgr_hint[0], emgr_hint[1], emgr_hint[2], # 9-11 Math's suggested direction
#         kl_norm,                               # 12 Math hallucination alarm
#         ent_norm,                              # 13 Particle cloud uncertainty
#         void_norm,                             # 14 Steps since last detection
#         zeta_norm                              # 15 Unobservability
#     ], dtype=np.float32)

# # ─── 2. The EMD Information Gain Reward ──────────────────────────────────────
# def compute_emd_reward(particles_now, weights_now, particles_prev, weights_prev):
#     """Reward the agent for shifting the particle cloud, minus the baseline random jitter."""
#     if particles_prev is None or len(particles_prev) == 0:
#         return 0.0
    
#     emd_x = wasserstein_distance(particles_now[:, 0], particles_prev[:, 0], u_weights=weights_now, v_weights=weights_prev)
#     emd_y = wasserstein_distance(particles_now[:, 1], particles_prev[:, 1], u_weights=weights_now, v_weights=weights_prev)
#     emd_z = wasserstein_distance(particles_now[:, 2], particles_prev[:, 2], u_weights=weights_now, v_weights=weights_prev)
    
#     total_shift = float(emd_x + emd_y + emd_z)
    
#     # The particle filter adds N(0, 0.5) jitter per step. 
#     # Expected noise shift is ~0.4 per axis, total ~1.2. We subtract this.
#     effective_shift = max(0.0, total_shift - 1.2)
    
#     # Reward is proportional to actual information gain
#     return float(np.clip(effective_shift * 0.5, 0.0, 5.0))



# # ─── Main loop ───────────────────────────────────────────────────────────────
# def run_training(args):
#     # Setup directory and start logging to file
#     os.makedirs(args.ckpt_dir, exist_ok=True)
#     sys.stdout = Logger(os.path.join(args.ckpt_dir, "training_log.txt"))

#     print(f"{'='*60}")
#     print(f"  Residual Meta-SAC Training (PF-Corrected Baseline)")
#     print(f"{'='*60}\n")

#     env = GaussianPuffEnv(seed=args.seed, source_mobile=args.mobile, stability_class=args.stability, info_map_size=0)
#     conc_fn = make_conc_fn(env)
#     safety = RCBFSafetyLayer(RCBFConfig(gamma=1.0, d_max=env.D_MAX, safety_margin=3.0))

#     # Initialize RL Agent
#     sac_cfg = MetaSACConfig(warmup_steps=5000, batch_size=256)
#     agent = MetaSACAgent(state_dim=15, act_dim=3, v_max=args.v_max, cfg=sac_cfg)

#     for ep in range(args.episodes):
#         obs, info = env.reset(seed=args.seed + ep)

#         # Baseline Estimators
#         mle = OnlineMLE(conc_fn=conc_fn, window_size=100, domain_min=env.DOMAIN_MIN, domain_max=env.DOMAIN_MAX, alpha=args.alpha, seed=args.seed + ep)
#         pf = ParticleFilterEstimator(conc_fn=conc_fn, domain_min=env.DOMAIN_MIN, domain_max=env.DOMAIN_MAX, z_min=env.DRONE_Z_MIN, z_max=env.DRONE_Z_MAX, n_particles=500)
#         emgr = EMGRTracker(conc_fn=conc_fn, epsilon=2.0, decay=0.995)
#         planner = EMGRPlanner(conc_fn=conc_fn, domain_min=env.DOMAIN_MIN, domain_max=env.DOMAIN_MAX, z_min=env.DRONE_Z_MIN, z_max=env.DRONE_Z_MAX, v_max=args.v_max, dt=env.DT, n_candidates=42, epsilon=0.01, decay=0.995)
        
#         perimeter = PerimeterExplorer(domain_min=env.DOMAIN_MIN, domain_max=env.DOMAIN_MAX, v_max=args.v_max, z_flight=env.DRONE_Z_MIN + 6.0, stagnation_steps=1200)
#         levy = LevyExplorer(v_max=args.v_max, seed=args.seed + ep)

#         plume_detected = False
#         done = False
#         kl_buffer = []
#         ep_return = 0.0

#         # Phase 0: Pure Math Search
#         for step in range(args.search_budget):
#             c_signal = max(env._y_sensor - env.BIAS, 0.0)
#             has_signal = c_signal > env.CONC_NOISE_FLOOR

#             if has_signal:
#                 mle.push(env.p, env._y_sensor, env.w)
#                 pf.push_measurement(env.p, env._y_sensor, env.w)
#                 kl_buffer.append((env.p.copy(), env._y_sensor, env.w.copy()))
#                 plume_detected = True

#             theta_mle = mle.update()
#             if len(kl_buffer) > 100: kl_buffer.pop(0)

#             u = perimeter.get_action(env.p) if not perimeter.completed else levy.sample_action(env.p, env.DOMAIN_MIN, env.DOMAIN_MAX, env.w)
            
#             min_obs_dist = env.nearest_obstacle_distance(env.p)
#             if min_obs_dist <= 10.0:
#                 u, _, _ = safety.filter_action(u, env.p, env.obstacles)
#                 if min_obs_dist < 5.0: u = u * max(0.1, min_obs_dist / 5.0)

#             env.step(u)
#             if plume_detected and mle.is_active:
#                 break

#         if not (plume_detected and mle.is_active):
#             print(f"Ep {ep+1} | NO PLUME")
#             continue

#         # ─── Phase 1: Residual RL Tracking ─────────────────────────────────
#         # ─── Phase 1: Residual RL Tracking ─────────────────────────────────
#         # void_steps = 0
#         # pf_particles_prev = None
#         # pf_weights_prev = None
        
#         # stuck_steps = 0
#         # escape_timer = 0  # <--- NEW: Hysteresis timer
#         # override_count = 0 
#         # prev_p = env.p.copy()

#         # for step in range(args.max_steps):
            
#         #     # 1. Detect Stagnation & Manage Escape Timer
#         #     dist_moved = np.linalg.norm(env.p - prev_p)
#         #     if dist_moved < 0.05:  
#         #         stuck_steps += 1
#         #     else:
#         #         stuck_steps = 0
#         #     prev_p = env.p.copy()

#         #     # If stuck for 5 steps, give the agent 20 steps of uninterrupted control
#         #     if stuck_steps > 5:
#         #         escape_timer = 20

#         #     c_signal = max(env._y_sensor - env.BIAS, 0.0)
#         #     has_signal = c_signal > env.CONC_NOISE_FLOOR
#         #     void_steps = 0 if has_signal else void_steps + 1

#         #     if has_signal:
#         #         mle.push(env.p, env._y_sensor, env.w)
#         #         pf.push_measurement(env.p, env._y_sensor, env.w)
#         #         kl_buffer.append((env.p.copy(), env._y_sensor, env.w.copy()))
#         #         planner.push_measurement(env.p, c_signal)

#         #     if len(kl_buffer) > 100: kl_buffer.pop(0)

#         #     theta_mle = mle.update()
#         #     kl_mismatch = compute_kl_mismatch(kl_buffer, conc_fn, theta_mle, temp=1.0)

#         #     # Base exploration weight from math hallucination
#         #     w_explore_base = 1.0 - np.exp(-max(0.0, kl_mismatch - 0.05))
            
#         #     if pf.is_active:
#         #         theta_pf = pf.get_estimate()
#         #         dist = np.linalg.norm(theta_mle - theta_pf)
#         #         w_dist = 1.0 / (1.0 + np.exp(-(dist - 15.0)))
#         #         w = max(w_dist, w_explore_base)
#         #         theta_hat = (1.0 - w) * theta_mle + w * theta_pf
#         #     else:
#         #         theta_hat = theta_mle

#         #     emgr.step(env.p, theta_hat)
#         #     planner.step(env.p, theta_hat)
#         #     v_math = planner.get_action(env.p, theta_hat, env.obstacles)

#         #     obs_15d = build_obs_15d(env, v_math, kl_mismatch, pf.get_entropy() if pf.is_active else 0.0, void_steps, emgr, args.v_max)
            
#         #     raw_action = agent.select_action(obs_15d)
#         #     v_rl = agent.decode_action(raw_action)

#         #     # 2. Apply Escape Timer Logic
#         #     if escape_timer > 0:
#         #         w_action = 1.0
#         #         override_count += 1
#         #         escape_timer -= 1
#         #     else:
#         #         w_action = w_explore_base
            
#         #     u_proposed = (1.0 - w_action) * v_math + (w_action * v_rl)

#         #     # 3. CBF Safety Filter & Penalty Tracking (from Cheng et al.)
#         #     min_obs_dist = env.nearest_obstacle_distance(env.p)
#         #     if min_obs_dist > 5.0:
#         #         u_safe = u_proposed
#         #         u_correction = np.zeros(3)  # No CBF intervention needed
#         #     else:
#         #         u_safe, u_correction, _ = safety.filter_action(u_proposed, env.p, env.obstacles)
            
#         #     # Step Environment
#         #     _, _, terminated, truncated, info = env.step(u_safe)
#         #     is_crash = info.get("in_collision", False)
            
#         #     # 4. Reward Computation with CBF Penalty
#         #     dist_to_source = float(np.linalg.norm(env.p - env.theta))
#         #     is_success = dist_to_source < 5.0
#         #     done = terminated or is_crash or is_success

#         #     r_emd = compute_emd_reward(pf.particles, pf.weights, pf_particles_prev, pf_weights_prev) if pf.is_active else 0.0
            
#         #     # Penalize the magnitude of the CBF correction
#         #     cbf_penalty = float(np.linalg.norm(u_correction)) * 0.5 
            
#         #     if is_success:
#         #         reward = 1000.0
#         #     elif is_crash:
#         #         reward = -10.0
#         #     else:
#         #         # Subtract the CBF penalty from the reward
#         #         reward = float(np.clip(r_emd - 0.1 - cbf_penalty, -5.0, 5.0))
            
#         #     if pf.is_active:
#         #         pf_particles_prev = pf.particles.copy()
#         #         pf_weights_prev = pf.weights.copy()

#         #     # 5. Action Projection: Store the safely executed action mapped back to [-1, 1]
#         #     executed_raw_action = (u_safe / args.v_max).astype(np.float32)
#         #     next_obs_15d = build_obs_15d(env, v_math, kl_mismatch, pf.get_entropy() if pf.is_active else 0.0, void_steps, emgr, args.v_max)
            
#         #     agent.store_transition(obs_15d, executed_raw_action, reward, next_obs_15d, float(done))
#         #     agent.update()

#         #     ep_return += reward

#         #     if (step + 1) % 200 == 0:
#         #         print(f"  Ep {ep+1} | TRACK | dist={dist_to_source:6.1f} kl={kl_mismatch:.2f} w_act={w_action:.2f} r_emd={r_emd:.2f} pen={cbf_penalty:.2f} R={ep_return:.1f}")

#         #     if done:
#         #         break

#         # print(f"Ep {ep+1:3d} | dist={dist_to_source:6.1f} | R={ep_return:.1f} | steps={step} | overrides={override_count}")
        
#         # if (ep + 1) % 50 == 0:
#         #     agent.save(os.path.join(args.ckpt_dir, "meta_sac_latest.pt"))
        
        
#         #added with better reward 
#         # void_steps = 0
#         # pf_particles_prev = None
#         # pf_weights_prev = None
        
#         # stuck_steps = 0
#         # escape_timer = 0  # <--- NEW: Hysteresis timer
#         # override_count = 0 
#         # prev_p = env.p.copy()

#         # for step in range(args.max_steps):
            
#         #     # 1. Detect Stagnation & Manage Escape Timer
#         #     dist_moved = np.linalg.norm(env.p - prev_p)
#         #     if dist_moved < 0.05:  
#         #         stuck_steps += 1
#         #     else:
#         #         stuck_steps = 0
#         #     prev_p = env.p.copy()

#         #     # If stuck for 5 steps, give the agent 20 steps of uninterrupted control
#         #     if stuck_steps > 5:
#         #         escape_timer = 20

#         #     c_signal = max(env._y_sensor - env.BIAS, 0.0)
#         #     has_signal = c_signal > env.CONC_NOISE_FLOOR
#         #     void_steps = 0 if has_signal else void_steps + 1

#         #     if has_signal:
#         #         mle.push(env.p, env._y_sensor, env.w)
#         #         pf.push_measurement(env.p, env._y_sensor, env.w)
#         #         kl_buffer.append((env.p.copy(), env._y_sensor, env.w.copy()))
#         #         planner.push_measurement(env.p, c_signal)

#         #     if len(kl_buffer) > 100: kl_buffer.pop(0)

#         #     theta_mle = mle.update()
#         #     kl_mismatch = compute_kl_mismatch(kl_buffer, conc_fn, theta_mle, temp=1.0)

#         #     # Base exploration weight from math hallucination
#         #     w_explore_base = 1.0 - np.exp(-max(0.0, kl_mismatch - 0.05))
            
#         #     if pf.is_active:
#         #         theta_pf = pf.get_estimate()
#         #         dist = np.linalg.norm(theta_mle - theta_pf)
#         #         w_dist = 1.0 / (1.0 + np.exp(-(dist - 15.0)))
#         #         w = max(w_dist, w_explore_base)
#         #         theta_hat = (1.0 - w) * theta_mle + w * theta_pf
#         #     else:
#         #         theta_hat = theta_mle

#         #     emgr.step(env.p, theta_hat)
#         #     planner.step(env.p, theta_hat)
#         #     v_math = planner.get_action(env.p, theta_hat, env.obstacles)

#         #     obs_15d = build_obs_15d(env, v_math, kl_mismatch, pf.get_entropy() if pf.is_active else 0.0, void_steps, emgr, args.v_max)
            
#         #     raw_action = agent.select_action(obs_15d)
#         #     v_rl = agent.decode_action(raw_action)

#         #     # 2. Apply Escape Timer Logic
#         #     if escape_timer > 0:
#         #         w_action = 1.0
#         #         override_count += 1
#         #         escape_timer -= 1
#         #     else:
#         #         w_action = w_explore_base
            
#         #     u_proposed = (1.0 - w_action) * v_math + (w_action * v_rl)

#         #     # 3. CBF Safety Filter & Penalty Tracking (from Cheng et al.)
#         #     min_obs_dist = env.nearest_obstacle_distance(env.p)
#         #     if min_obs_dist > 5.0:
#         #         u_safe = u_proposed
#         #         u_correction = np.zeros(3)  # No CBF intervention needed
#         #     else:
#         #         u_safe, u_correction, _ = safety.filter_action(u_proposed, env.p, env.obstacles)
            
#         #     # Step Environment
#         #     _, _, terminated, truncated, info = env.step(u_safe)
#         #     is_crash = info.get("in_collision", False)
            
#         #     # 4. Reward Computation with Massive Terminal Bounds
#         #     dist_to_source = float(np.linalg.norm(env.p - env.theta))
#         #     is_success = dist_to_source < 5.0
#         #     is_timeout = (step == args.max_steps - 1)
            
#         #     done = terminated or is_crash or is_success or is_timeout

#         #     r_emd = compute_emd_reward(pf.particles, pf.weights, pf_particles_prev, pf_weights_prev) if pf.is_active else 0.0
            
#         #     # Penalize relying on the safety layer
#         #     cbf_penalty = float(np.linalg.norm(u_correction)) * 0.5 
            
#         #     if is_success:
#         #         reward = 5000.0    # Massive priority: Finish the job
#         #     elif is_crash:
#         #         reward = -500.0    # Heavy priority: Don't hit walls
#         #     elif is_timeout:
#         #         reward = -1000.0   # Heavy priority: Don't waste time/farm points
#         #     else:
#         #         # The step penalty (-0.1) slowly drains the agent unless it makes huge EMD discoveries
#         #         reward = float(np.clip(r_emd - 0.1 - cbf_penalty, -5.0, 5.0))
            
#         #     if pf.is_active:
#         #         pf_particles_prev = pf.particles.copy()
#         #         pf_weights_prev = pf.weights.copy()

#         #     # 5. Action Projection: Store the safely executed action mapped back to [-1, 1]
#         #     executed_raw_action = (u_safe / args.v_max).astype(np.float32)
#         #     next_obs_15d = build_obs_15d(env, v_math, kl_mismatch, pf.get_entropy() if pf.is_active else 0.0, void_steps, emgr, args.v_max)
            
#         #     agent.store_transition(obs_15d, executed_raw_action, reward, next_obs_15d, float(done))
#         #     agent.update()

#         #     ep_return += reward

#         #     if (step + 1) % 200 == 0:
#         #         print(f"  Ep {ep+1} | TRACK | dist={dist_to_source:6.1f} kl={kl_mismatch:.2f} w_act={w_action:.2f} r_emd={r_emd:.2f} pen={cbf_penalty:.2f} R={ep_return:.1f}")

#         #     if done:
#         #         break

#         # ─── Phase 1: Residual RL Tracking (Updated Rewards & Weighting) ───
#         void_steps = 0
#         pf_particles_prev = None
#         pf_weights_prev = None
#         stuck_steps = 0
#         escape_timer = 0  
#         override_count = 0 
#         prev_p = env.p.copy()
        
#         # Ground truth distance for REWARD/WEIGHTS only (Not passed to Obs)
#         dist_to_source = float(np.linalg.norm(env.p - env.theta))
#         prev_dist = dist_to_source

#         for step in range(args.max_steps):
#             # 1. Stagnation Detection
#             dist_moved = np.linalg.norm(env.p - prev_p)
#             if dist_moved < 0.05:  
#                 stuck_steps += 1
#             else:
#                 stuck_steps = 0
#             prev_p = env.p.copy()

#             if stuck_steps > 5:
#                 escape_timer = 20

#             # 2. Sensor & Math Updates (Untouched)
#             c_signal = max(env._y_sensor - env.BIAS, 0.0)
#             has_signal = c_signal > env.CONC_NOISE_FLOOR
#             void_steps = 0 if has_signal else void_steps + 1

#             if has_signal:
#                 mle.push(env.p, env._y_sensor, env.w)
#                 pf.push_measurement(env.p, env._y_sensor, env.w)
#                 kl_buffer.append((env.p.copy(), env._y_sensor, env.w.copy()))
#                 planner.push_measurement(env.p, c_signal)

#             if len(kl_buffer) > 100: kl_buffer.pop(0)

#             theta_mle = mle.update()
#             kl_mismatch = compute_kl_mismatch(kl_buffer, conc_fn, theta_mle)

#             # 3. Dynamic Handover (The "Hand the keys to RL" logic)
#             # The 0.2 offset ensures handover starts at KL = 0.02.
#             kl_sens = 10.0 
#             w_explore_base = 1.0 - np.exp(-max(0.0, kl_mismatch * kl_sens - 0.2))
#             #w_explore_base = 1.0 - np.exp(-max(0.0, kl_mismatch - 0.05))
#             # New Handover Logic: Hand control to RL as we get closer to stop math-loops

#             if pf.is_active:
#                 theta_pf = pf.get_estimate()
#                 dist_est = np.linalg.norm(theta_mle - theta_pf)
#                 w_dist = 1.0 / (1.0 + np.exp(-(dist_est - 15.0)))
#                 w = max(w_dist, w_explore_base)
#                 theta_hat = (1.0 - w) * theta_mle + w * theta_pf
#             else:
#                 theta_hat = theta_mle

#             dist_to_estimate = float(np.linalg.norm(env.p - theta_hat))
#             w_proximity = 1.0 - np.clip((dist_to_estimate - 5.0) / 30.0, 0.0, 1.0)
#             # C. NEW: Blindness Handover (w_void)
#             # After 40 steps of no signal, RL starts taking over.
#             # After 140 steps of no signal, RL reaches 0.5 authority.
#             #w_void = np.clip((void_steps - 40) / 200.0, 0.0, 0.5)
#             # Optimal: Coast for 20 steps, then smoothly ramp to 100% RL over the next 20 steps
#             w_void = np.clip((void_steps - 20) / 20.0, 0.0, 1.0)

#             emgr.step(env.p, theta_hat)
#             planner.step(env.p, theta_hat)
#             v_math = planner.get_action(env.p, theta_hat, env.obstacles)

#             if escape_timer > 0:
#                 w_action = 1.0
#                 override_count += 1
#                 escape_timer -= 1
#             else:
#                 # RL agent takes at least 50% control when in proximity (30m)
#                 w_action = max(0.1,w_explore_base, w_proximity * 0.6,w_void)

#             # 4. Observation & Action (Obs Builder is EXACTLY as before)
#             obs_15d = build_obs_15d(env, v_math, kl_mismatch, pf.get_entropy() if pf.is_active else 0.0, void_steps, emgr, args.v_max)
#             raw_action = agent.select_action(obs_15d)
#             v_rl = agent.decode_action(raw_action)
#             u_proposed = (1.0 - w_action) * v_math + (w_action * v_rl)

#             # 5. Safety & Environment Step
#             u_safe, u_correction, _ = safety.filter_action(u_proposed, env.p, env.obstacles)
#             _, _, terminated, truncated, info = env.step(u_safe)
#             is_crash = info.get("in_collision", False)
            
#             # 6. Reward Logic (The combined EMD + Progress model)
#             dist_to_source = float(np.linalg.norm(env.p - env.theta))
#             progress = prev_dist - dist_to_source
#             r_progress = np.clip(progress * 2.0, -1.0, 1.0) 
#             prev_dist = dist_to_source

#             r_emd = compute_emd_reward(pf.particles, pf.weights, pf_particles_prev, pf_weights_prev) if pf.is_active else 0.0
#             cbf_penalty = float(np.linalg.norm(u_correction)) * 0.5 
            
#             if dist_to_source < 5.0:
#                 reward = 5000.0
#             elif is_crash:
#                 reward = -500.0
#             elif step == args.max_steps - 1: # Timeout penalty
#                 reward = -1000.0
#             else:
#                 # Dense combined signal
#                 reward = float(np.clip(r_emd + r_progress - 0.1 - cbf_penalty, -5.0, 5.0))
            
#             if pf.is_active:
#                 pf_particles_prev = pf.particles.copy()
#                 pf_weights_prev = pf.weights.copy()

#             # 7. Replay Buffer & Training
#             executed_raw_action = (u_safe / args.v_max).astype(np.float32)
#             next_obs_15d = build_obs_15d(env, v_math, kl_mismatch, pf.get_entropy() if pf.is_active else 0.0, void_steps, emgr, args.v_max)
            
#             done = terminated or is_crash or dist_to_source < 5.0
#             agent.store_transition(obs_15d, executed_raw_action, reward, next_obs_15d, float(done))
#             agent.update()

#             ep_return += reward
#             if (step + 1) % 200 == 0:
#                 print(f"  Ep {ep+1} | TRACK | dist={dist_to_source:6.1f} kl={kl_mismatch:.2f} w_act={w_action:.2f} w_v={w_void:.2f} r_prog={r_progress:.2f} r_emd={r_emd:.2f} pen={cbf_penalty:.2f} R={ep_return:.1f}")
#             if done: break

#         print(f"Ep {ep+1:3d} | dist={dist_to_source:6.1f} | R={ep_return:.1f} | steps={step} | overrides={override_count}")
        
#         if (ep + 1) % 50 == 0:
#             agent.save(os.path.join(args.ckpt_dir, "meta_sac_latest.pt"))

# if __name__ == "__main__":
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--episodes", type=int, default=500)
#     parser.add_argument("--search-budget", type=int, default=1000)
#     parser.add_argument("--max-steps", type=int, default=2000)
#     parser.add_argument("--seed", type=int, default=42)
#     parser.add_argument("--stability", type=str, default="D")
#     parser.add_argument("--mobile", action="store_true", default=False)
#     parser.add_argument("--alpha", type=float, default=0.0)
#     parser.add_argument("--v-max", type=float, default=8.0)
#     parser.add_argument("--ckpt-dir", type=str, default="checkpoints")
#     args = parser.parse_args()
#     run_training(args)

"""
train_rl.py — Meta-SAC Residual RL Agent built ON TOP of the EMGR+PF baseline.

The pure math EMGR planner drives the drone. The SAC agent watches.
If KL mismatch spikes, the SAC agent takes over to explore and resolve the ambiguity,
learning via the Earth Mover's Distance (EMD) of the Particle Filter.
"""

import sys
import matplotlib
if "--viz" in sys.argv:
    matplotlib.use("TkAgg")
else:
    matplotlib.use("Agg")

import argparse
import os
import time
import numpy as np
import torch
from scipy.stats import wasserstein_distance

from gaussian_puff_env import GaussianPuffEnv
from emgr_reward import OnlineMLE, EMGRTracker
from emgr_planner import EMGRPlanner, ParticleFilterEstimator
from train import PerimeterExplorer, LevyExplorer
from safety_layer import RCBFSafetyLayer, RCBFConfig
from training_viz import TrainingViz

# --- IMPORT YOUR RL AGENT ---
from sac_agent import MetaSACAgent, MetaSACConfig

# ─── Logger Utility ──────────────────────────────────────────────────────────
class Logger(object):
    """Duplicates sys.stdout to both the terminal and a log file."""
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, "a")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()  # Flush immediately to save data if script crashes

    def flush(self):
        self.terminal.flush()
        self.log.flush()

# ... (Keep make_conc_fn, _analytical_conc, compute_kl_mismatch exactly as they were in baseline) ...
def make_conc_fn(env: GaussianPuffEnv):
    def conc_fn(sensor_pos, source_pos, wind_vectors=None):
        return _analytical_conc(sensor_pos, source_pos, env, wind_vectors)
    return conc_fn

def _analytical_conc(sensor_pos, source_pos, env, wind_vectors=None):
    is_sensor_single = sensor_pos.ndim == 1
    is_source_batched = source_pos.ndim == 2
    if is_sensor_single: sensor_pos = sensor_pos.reshape(1, 3)
    if not is_source_batched: source_pos = source_pos.reshape(1, 3)
    sim = env.fluid_sim; N = sensor_pos.shape[0]
    if wind_vectors is not None:
        if wind_vectors.ndim == 1: wind_vectors = wind_vectors.reshape(1, 3)
        if wind_vectors.shape[0] != N: wind_vectors = np.tile(wind_vectors[0], (N, 1))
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
    z = sensor_pos[:, 2]; H = source_pos[:, 2]
    time_of_travel = np.maximum(x / u_wind, 1e-6)
    sigma_0_sq = sim.sigma_0 ** 2
    sig2_y = sigma_0_sq + 2.0 * sim.K_D_Y * time_of_travel
    sig2_z = sigma_0_sq + 2.0 * sim.K_D_Z * time_of_travel
    sig_y = np.sqrt(sig2_y); sig_z = np.sqrt(sig2_z)
    gauss_y = np.exp(-0.5 * (y ** 2) / sig2_y)
    gauss_z = np.exp(-0.5 * ((z - H) ** 2) / sig2_z) + np.exp(-0.5 * ((z + H) ** 2) / sig2_z)
    norm = sim.Q / (2 * np.pi * u_wind * sig_y * sig_z)
    total_conc = norm * gauss_y * gauss_z
    total_conc[x < 0] = 0.0
    if is_sensor_single and not is_source_batched: return float(total_conc[0])
    return total_conc

def compute_kl_mismatch(kl_buffer, conc_fn, theta_hat, temp=1.0, window=50):
    if len(kl_buffer) < 10: return 0.0
    recent = kl_buffer[-window:]
    pos = np.array([m[0] for m in recent]); c_obs = np.array([m[1] for m in recent]); wind = np.array([m[2] for m in recent])
    c_pred = conc_fn(pos, theta_hat, wind)
    if np.ptp(c_pred) > 0: c_pred = (c_pred - np.min(c_pred)) / np.ptp(c_pred)
    if np.ptp(c_obs) > 0: c_obs = (c_obs - np.min(c_obs)) / np.ptp(c_obs)
    def softmax(x, t):
        e_x = np.exp((x - np.max(x)) / t)
        return e_x / (e_x.sum() + 1e-10)
    p = softmax(c_pred, temp); q = softmax(c_obs, temp)
    return float(np.sum(q * np.log((q + 1e-10) / (p + 1e-10))))

# ─── 1. The 15D Observation Builder ──────────────────────────────────────────
def build_obs_15d(env, v_math, kl_mismatch, pf_entropy, void_steps, emgr, v_max=8.0):
    """The RL Agent's subtle view of the world."""
    p_norm = env.p / env.DOMAIN_MAX
    w_norm = np.clip(env.w / env.WIND_MAX, -1.0, 1.0) * 0.5 + 0.5
    
    c_signal = max(env._y_sensor - env.BIAS, 0.0)
    c_norm = float(np.clip(np.log1p(c_signal / env.CONC_LOG_SCALE) / np.log1p(env.CONC_SIG_CEIL / env.CONC_LOG_SCALE), 0.0, 1.0))
    c_det = 1.0 if c_signal > env.CONC_NOISE_FLOOR else 0.0
    
    # Scale math hint down if KL mismatch is high (Agent sees the math losing confidence)
    w_explore = 1.0 - np.exp(-max(0.0, kl_mismatch - 0.05))
    v_mag = float(np.linalg.norm(v_math))
    emgr_hint = (v_math / v_max * (1.0 - w_explore)).astype(np.float32) if v_mag > 1e-6 else np.zeros(3, dtype=np.float32)
    
    kl_norm = float(np.clip(kl_mismatch / 10.0, 0.0, 1.0))
    ent_norm = float(np.clip(pf_entropy / 6.0, 0.0, 1.0)) # PF Shannon entropy is usually ~0 to 6
    void_norm = float(np.clip(void_steps / 200.0, 0.0, 1.0))
    zeta_norm = float(emgr.get_zeta_inv_normalized(scale=1e6))

    return np.array([
        p_norm[0], p_norm[1], p_norm[2],       # 1-3 position
        w_norm[0], w_norm[1], w_norm[2],       # 4-6 wind
        c_norm, c_det,                         # 7-8 concentration
        emgr_hint[0], emgr_hint[1], emgr_hint[2], # 9-11 Math's suggested direction
        kl_norm,                               # 12 Math hallucination alarm
        ent_norm,                              # 13 Particle cloud uncertainty
        void_norm,                             # 14 Steps since last detection
        zeta_norm                              # 15 Unobservability
    ], dtype=np.float32)

# ─── 2. The EMD Information Gain Reward ──────────────────────────────────────
def compute_emd_reward(particles_now, weights_now, particles_prev, weights_prev):
    """Reward the agent for shifting the particle cloud, minus the baseline random jitter."""
    if particles_prev is None or len(particles_prev) == 0:
        return 0.0
    
    emd_x = wasserstein_distance(particles_now[:, 0], particles_prev[:, 0], u_weights=weights_now, v_weights=weights_prev)
    emd_y = wasserstein_distance(particles_now[:, 1], particles_prev[:, 1], u_weights=weights_now, v_weights=weights_prev)
    emd_z = wasserstein_distance(particles_now[:, 2], particles_prev[:, 2], u_weights=weights_now, v_weights=weights_prev)
    
    total_shift = float(emd_x + emd_y + emd_z)
    
    # The particle filter adds N(0, 0.5) jitter per step. 
    # Expected noise shift is ~0.4 per axis, total ~1.2. We subtract this.
    effective_shift = max(0.0, total_shift - 1.2)
    
    # Reward is proportional to actual information gain
    return float(np.clip(effective_shift * 0.5, 0.0, 5.0))



# ─── Main loop ───────────────────────────────────────────────────────────────
def run_training(args):
    # Setup directory and start logging to file
    os.makedirs(args.ckpt_dir, exist_ok=True)
    sys.stdout = Logger(os.path.join(args.ckpt_dir, "training_log.txt"))

    print(f"{'='*60}")
    print(f"  Residual Meta-SAC Training (PF-Corrected Baseline)")
    print(f"{'='*60}\n")

    env = GaussianPuffEnv(seed=args.seed, source_mobile=args.mobile, stability_class=args.stability, info_map_size=0)
    conc_fn = make_conc_fn(env)
    safety = RCBFSafetyLayer(RCBFConfig(gamma=1.0, d_max=env.D_MAX, safety_margin=3.0))

    # Initialize RL Agent
    sac_cfg = MetaSACConfig(warmup_steps=5000, batch_size=256)
    agent = MetaSACAgent(state_dim=15, act_dim=3, v_max=args.v_max, cfg=sac_cfg)

    # ─── NEW: Load pre-trained weights and bypass random warmup ───
    if args.load_ckpt is not None:
        if os.path.exists(args.load_ckpt):
            print(f"[*] Loading pre-trained weights from: {args.load_ckpt}")
            print("[*] Replay buffer is starting EMPTY.")
            agent.load(args.load_ckpt)  
            
            # CRITICAL: Skip random warmup. The agent already knows how to act.
            agent.cfg.warmup_steps = 0  
        else:
            print(f"[!] Warning: Checkpoint {args.load_ckpt} not found. Starting from scratch.")

    viz = None
    if args.viz:
        viz = TrainingViz(env, info_map_obj=None, update_every=args.viz_every, show_info_map=False)

    for ep in range(args.episodes):
        obs, info = env.reset(seed=args.seed + ep)
        if viz: viz.on_episode_start(ep)
        
        total_steps = 0
        theta_hat = env.DOMAIN_MAX / 2.0 

        # Baseline Estimators
        mle = OnlineMLE(conc_fn=conc_fn, window_size=100, domain_min=env.DOMAIN_MIN, domain_max=env.DOMAIN_MAX, alpha=args.alpha, seed=args.seed + ep)
        pf = ParticleFilterEstimator(conc_fn=conc_fn, domain_min=env.DOMAIN_MIN, domain_max=env.DOMAIN_MAX, z_min=env.DRONE_Z_MIN, z_max=env.DRONE_Z_MAX, n_particles=500)
        emgr = EMGRTracker(conc_fn=conc_fn, epsilon=2.0, decay=0.995)
        planner = EMGRPlanner(conc_fn=conc_fn, domain_min=env.DOMAIN_MIN, domain_max=env.DOMAIN_MAX, z_min=env.DRONE_Z_MIN, z_max=env.DRONE_Z_MAX, v_max=args.v_max, dt=env.DT, n_candidates=42, epsilon=0.01, decay=0.995)
        
        perimeter = PerimeterExplorer(domain_min=env.DOMAIN_MIN, domain_max=env.DOMAIN_MAX, v_max=args.v_max, z_flight=env.DRONE_Z_MIN + 2.0, stagnation_steps=300)
        levy = LevyExplorer(v_max=args.v_max, seed=args.seed + ep)

        plume_detected = False
        done = False
        kl_buffer = []
        ep_return = 0.0

        # Phase 0: Pure Math Search
        for step in range(args.search_budget):
            total_steps += 1
            if viz: viz.on_step(total_steps, ep, 0.0, {**info, "theta_hat": theta_hat})

            c_signal = max(env._y_sensor - env.BIAS, 0.0)
            has_signal = c_signal > env.CONC_NOISE_FLOOR

            if has_signal:
                mle.push(env.p, env._y_sensor, env.w)
                pf.push_measurement(env.p, env._y_sensor, env.w)
                kl_buffer.append((env.p.copy(), env._y_sensor, env.w.copy()))
                plume_detected = True

            theta_mle = mle.update()
            if len(kl_buffer) > 100: kl_buffer.pop(0)

            u = perimeter.get_action(env.p) if not perimeter.completed else levy.sample_action(env.p, env.DOMAIN_MIN, env.DOMAIN_MAX, env.w)
            
            min_obs_dist = env.nearest_obstacle_distance(env.p)
            if min_obs_dist <= 10.0:
                u, _, _ = safety.filter_action(u, env.p, env.obstacles)
                if min_obs_dist < 5.0: u = u * max(0.1, min_obs_dist / 5.0)

            step_res = env.step(u)
            info = step_res[-1]

            if plume_detected and mle.is_active:
                break

        if not (plume_detected and mle.is_active):
            print(f"Ep {ep+1} | NO PLUME")
            continue

        # ─── Phase 1: Residual RL Tracking (Updated Rewards & Weighting) ───
        void_steps = 0
        pf_particles_prev = None
        pf_weights_prev = None
        stuck_steps = 0
        escape_timer = 0  
        override_count = 0 
        prev_p = env.p.copy()
        
        # Ground truth distance for REWARD/WEIGHTS only (Not passed to Obs)
        dist_to_source = float(np.linalg.norm(env.p - env.theta))
        prev_dist = dist_to_source

        for step in range(args.max_steps):
            total_steps += 1

            # 1. Stagnation Detection
            dist_moved = np.linalg.norm(env.p - prev_p)
            if dist_moved < 0.05:  
                stuck_steps += 1
            else:
                stuck_steps = 0
            prev_p = env.p.copy()

            if stuck_steps > 5:
                escape_timer = 20

            # 2. Sensor & Math Updates (Untouched)
            c_signal = max(env._y_sensor - env.BIAS, 0.0)
            has_signal = c_signal > env.CONC_NOISE_FLOOR
            void_steps = 0 if has_signal else void_steps + 1

            if has_signal:
                mle.push(env.p, env._y_sensor, env.w)
                pf.push_measurement(env.p, env._y_sensor, env.w)
                kl_buffer.append((env.p.copy(), env._y_sensor, env.w.copy()))
                planner.push_measurement(env.p, c_signal)

            if len(kl_buffer) > 100: kl_buffer.pop(0)

            theta_mle = mle.update()
            kl_mismatch = compute_kl_mismatch(kl_buffer, conc_fn, theta_mle)

            # 3. Dynamic Handover (The "Hand the keys to RL" logic)
            # The 0.2 offset ensures handover starts at KL = 0.02.
            kl_sens = 10.0 
            w_explore_base = 1.0 - np.exp(-max(0.0, kl_mismatch * kl_sens - 0.2))
            # New Handover Logic: Hand control to RL as we get closer to stop math-loops

            if pf.is_active:
                theta_pf = pf.get_estimate()
                dist_est = np.linalg.norm(theta_mle - theta_pf)
                w_dist = 1.0 / (1.0 + np.exp(-(dist_est - 15.0)))
                w = max(w_dist, w_explore_base)
                theta_hat = (1.0 - w) * theta_mle + w * theta_pf
            else:
                theta_hat = theta_mle

            dist_to_estimate = float(np.linalg.norm(env.p - theta_hat))
            w_proximity = 1.0 - np.clip((dist_to_estimate - 5.0) / 30.0, 0.0, 1.0)
            
            # C. NEW: Blindness Handover (w_void)
            # Optimal: Coast for 20 steps, then smoothly ramp to 100% RL over the next 20 steps
            w_void = np.clip((void_steps - 20) / 20.0, 0.0, 1.0)

            emgr.step(env.p, theta_hat)
            planner.step(env.p, theta_hat)
            v_math = planner.get_action(env.p, theta_hat, env.obstacles)

            if escape_timer > 0:
                w_action = 1.0
                override_count += 1
                escape_timer -= 1
            else:
                # RL agent takes at least 50% control when in proximity (30m)
                w_action = max(0.1,w_explore_base, w_proximity * 0.6,w_void)

            # 4. Observation & Action (Obs Builder is EXACTLY as before)
            obs_15d = build_obs_15d(env, v_math, kl_mismatch, pf.get_entropy() if pf.is_active else 0.0, void_steps, emgr, args.v_max)
            raw_action = agent.select_action(obs_15d)
            v_rl = agent.decode_action(raw_action)
            u_proposed = (1.0 - w_action) * v_math + (w_action * v_rl)

            # 5. Safety & Environment Step
            u_safe, u_correction, _ = safety.filter_action(u_proposed, env.p, env.obstacles)
            _, _, terminated, truncated, info = env.step(u_safe)
            is_crash = info.get("in_collision", False)
            
            # 6. Reward Logic (The combined EMD + Progress model)
            dist_to_source = float(np.linalg.norm(env.p - env.theta))
            progress = prev_dist - dist_to_source
            r_progress = np.clip(progress * 2.0, -1.0, 1.0) 
            prev_dist = dist_to_source

            r_emd = compute_emd_reward(pf.particles, pf.weights, pf_particles_prev, pf_weights_prev) if pf.is_active else 0.0
            cbf_penalty = float(np.linalg.norm(u_correction)) * 0.5 
            
            if dist_to_source < 5.0:
                reward = 5000.0
            elif is_crash:
                reward = -500.0
            elif step == args.max_steps - 1: # Timeout penalty
                reward = -1000.0
            else:
                # Dense combined signal
                reward = float(np.clip(r_emd + r_progress - 0.1 - cbf_penalty, -5.0, 5.0))
            
            if viz: viz.on_step(total_steps, ep, reward, {**info, "theta_hat": theta_hat, "dist_to_source": dist_to_source})

            if pf.is_active:
                pf_particles_prev = pf.particles.copy()
                pf_weights_prev = pf.weights.copy()

            # 7. Replay Buffer & Training
            executed_raw_action = (u_safe / args.v_max).astype(np.float32)
            next_obs_15d = build_obs_15d(env, v_math, kl_mismatch, pf.get_entropy() if pf.is_active else 0.0, void_steps, emgr, args.v_max)
            
            done = terminated or is_crash or dist_to_source < 5.0
            agent.store_transition(obs_15d, executed_raw_action, reward, next_obs_15d, float(done))
            agent.update()

            ep_return += reward
            if (step + 1) % 200 == 0:
                print(f"  Ep {ep+1} | TRACK | dist={dist_to_source:6.1f} kl={kl_mismatch:.2f} w_act={w_action:.2f} w_v={w_void:.2f} r_prog={r_progress:.2f} r_emd={r_emd:.2f} pen={cbf_penalty:.2f} R={ep_return:.1f}")
            if done: break

        print(f"Ep {ep+1:3d} | dist={dist_to_source:6.1f} | R={ep_return:.1f} | steps={step} | overrides={override_count}")
        
        if (ep + 1) % 50 == 0:
            agent.save(os.path.join(args.ckpt_dir, "meta_sac_latest.pt"))

    if viz: viz.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--search-budget", type=int, default=1000)
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stability", type=str, default="D")
    parser.add_argument("--mobile", action="store_true", default=False)
    parser.add_argument("--alpha", type=float, default=0.0)
    parser.add_argument("--v-max", type=float, default=8.0)
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints")
    parser.add_argument("--load-ckpt", type=str, default=None, help="Path to pre-trained agent weights")
    
    # NEW: Arguments for Visualization
    parser.add_argument("--viz", action="store_true", help="Enable visualization")
    parser.add_argument("--viz-every", type=int, default=5, help="Update visualization every N steps")
    
    args = parser.parse_args()
    run_training(args)