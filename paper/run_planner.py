# """
# run_planner.py — Pure mathematical EMGR planner test (no RL).

# Runs the 3D EMGR source-seeking algorithm against the GaussianPuffEnv:
#     Phase 0: CrosswindSearch until plume detected
#     Phase 1: EMGRPlanner drives toward max information gain

# This establishes the math-only baseline before adding Meta-SAC blending.
# Logs trajectories, MLE convergence, and failure modes for analysis.

# Usage:
#     python run_planner.py --episodes 20 --seed 42
#     python run_planner.py --episodes 5 --viz              # with live 3D
#     python run_planner.py --episodes 5 --viz --viz-every 3 # faster render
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
# import json
# import numpy as np
# import matplotlib.pyplot as plt
# from matplotlib.patches import Circle, Rectangle

# from gaussian_puff_env import GaussianPuffEnv, SphereObstacle, CuboidObstacle
# from emgr_reward import OnlineMLE, EMGRTracker
# from emgr_planner import EMGRPlanner
# from train import PerimeterExplorer, LevyExplorer
# from safety_layer import RCBFSafetyLayer, RCBFConfig
# from training_viz import TrainingViz


# # ─── Concentration model (analytical Gaussian puff) ──────────────────────────

# def make_conc_fn(env: GaussianPuffEnv):
#     def conc_fn(sensor_pos, source_pos, wind_vectors=None):
#         return _analytical_conc(sensor_pos, source_pos, env, wind_vectors)
#     return conc_fn


# def _analytical_conc(sensor_pos, source_pos, env, wind_vectors=None):
#     is_sensor_single = sensor_pos.ndim == 1
#     is_source_batched = source_pos.ndim == 2

#     if is_sensor_single:
#         sensor_pos = sensor_pos.reshape(1, 3)
#     if not is_source_batched:
#         source_pos = source_pos.reshape(1, 3)

#     sim = env.fluid_sim
#     N = sensor_pos.shape[0]

#     if wind_vectors is not None:
#         if wind_vectors.ndim == 1:
#             wind_vectors = wind_vectors.reshape(1, 3)
#         if wind_vectors.shape[0] != N:
#             wind_vectors = np.tile(wind_vectors[0], (N, 1))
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
#     z = sensor_pos[:, 2]
#     H = source_pos[:, 2]

#     time_of_travel = np.maximum(x / u_wind, 1e-6)
#     sigma_0_sq = sim.sigma_0 ** 2
#     sig2_y = sigma_0_sq + 2.0 * sim.K_D_Y * time_of_travel
#     sig2_z = sigma_0_sq + 2.0 * sim.K_D_Z * time_of_travel
#     sig_y = np.sqrt(sig2_y)
#     sig_z = np.sqrt(sig2_z)

#     gauss_y = np.exp(-0.5 * (y ** 2) / sig2_y)
#     gauss_z = (
#         np.exp(-0.5 * ((z - H) ** 2) / sig2_z)
#         + np.exp(-0.5 * ((z + H) ** 2) / sig2_z)
#     )
#     norm = sim.Q / (2 * np.pi * u_wind * sig_y * sig_z)
#     total_conc = norm * gauss_y * gauss_z
#     total_conc[x < 0] = 0.0

#     if is_sensor_single and not is_source_batched:
#         return float(total_conc[0])
#     return total_conc


# # ─── Episode snapshot ─────────────────────────────────────────────────────────

# def save_snapshot(positions, env, ep, ep_len, final_dist, save_dir,
#                   theta_hat=None, mle_history=None, phase_history=None):
#     pts = np.array(positions)
#     fig, axes = plt.subplots(1, 3, figsize=(18, 5), dpi=100)

#     # --- Panel 1: XY trajectory ---
#     ax = axes[0]
#     for obs in env.obstacles:
#         if isinstance(obs, SphereObstacle):
#             ax.add_patch(Circle(obs.center[:2], obs.radius,
#                                 fill=True, facecolor="#c8dbe6",
#                                 edgecolor="#555", linewidth=0.8, alpha=0.5))
#         elif isinstance(obs, CuboidObstacle):
#             c, h = obs.center, obs.half_extents
#             ax.add_patch(Rectangle((c[0]-h[0], c[1]-h[1]), 2*h[0], 2*h[1],
#                                    fill=True, facecolor="#e0d5c0",
#                                    edgecolor="#555", linewidth=0.8, alpha=0.5))

#     if phase_history is not None and len(phase_history) == len(pts) - 1:
#         colors = {0: "#3498db", 1: "#e74c3c"}  # blue=search, red=track
#         for i in range(len(pts) - 1):
#             c = colors.get(phase_history[i], "#999")
#             ax.plot(pts[i:i+2, 0], pts[i:i+2, 1], color=c, linewidth=1.0, alpha=0.8)
#     elif len(pts) > 1:
#         t_norm = np.linspace(0, 1, len(pts))
#         for i in range(len(pts) - 1):
#             ax.plot(pts[i:i+2, 0], pts[i:i+2, 1],
#                     color=plt.cm.viridis(t_norm[i]), linewidth=1.0, alpha=0.8)

#     ax.plot(pts[0, 0], pts[0, 1], "s", color="#2166ac", ms=8, mec="black", label="Start", zorder=5)
#     ax.plot(pts[-1, 0], pts[-1, 1], "o", color="#d6604d", ms=8, mec="black", label="End", zorder=5)
#     ax.plot(env.theta[0], env.theta[1], "*", color="#22cc44", ms=14, mec="black", mew=0.6, label="Source", zorder=5)
#     if theta_hat is not None:
#         ax.plot(theta_hat[0], theta_hat[1], "^", color="#ff8800", ms=10, mec="black", mew=0.6, label="MLE", zorder=5)
#     ax.set_xlim(env.DOMAIN_MIN[0], env.DOMAIN_MAX[0])
#     ax.set_ylim(env.DOMAIN_MIN[1], env.DOMAIN_MAX[1])
#     ax.set_xlabel("X (m)")
#     ax.set_ylabel("Y (m)")
#     ax.set_aspect("equal")
#     ax.legend(loc="upper right", fontsize=7, framealpha=0.8)
#     ax.set_title(f"Ep {ep+1}  |  len={ep_len}  dist={final_dist:.1f}m", fontsize=10, fontweight="bold")

#     # --- Panel 2: MLE error over time ---
#     ax2 = axes[1]
#     if mle_history is not None and len(mle_history) > 0:
#         mle_arr = np.array(mle_history)
#         ax2.plot(mle_arr, color="#e74c3c", linewidth=1.0)
#         ax2.axhline(y=5.0, color="green", linestyle="--", alpha=0.5, label="5m target")
#         ax2.set_xlabel("Step")
#         ax2.set_ylabel("||theta_hat - theta_true|| (m)")
#         ax2.set_title("MLE Estimation Error", fontsize=10, fontweight="bold")
#         ax2.legend(fontsize=7)
#         ax2.set_ylim(bottom=0)

#     # --- Panel 3: XZ side view ---
#     ax3 = axes[2]
#     if len(pts) > 1:
#         t_norm = np.linspace(0, 1, len(pts))
#         for i in range(len(pts) - 1):
#             ax3.plot(pts[i:i+2, 0], pts[i:i+2, 2],
#                      color=plt.cm.viridis(t_norm[i]), linewidth=1.0, alpha=0.8)
#     ax3.plot(pts[0, 0], pts[0, 2], "s", color="#2166ac", ms=8, mec="black", label="Start", zorder=5)
#     ax3.plot(pts[-1, 0], pts[-1, 2], "o", color="#d6604d", ms=8, mec="black", label="End", zorder=5)
#     ax3.plot(env.theta[0], env.theta[2], "*", color="#22cc44", ms=14, mec="black", mew=0.6, label="Source", zorder=5)
#     ax3.set_xlim(env.DOMAIN_MIN[0], env.DOMAIN_MAX[0])
#     ax3.set_ylim(0, env.DRONE_Z_MAX + 5)
#     ax3.set_xlabel("X (m)")
#     ax3.set_ylabel("Z (m)")
#     ax3.set_aspect("auto")
#     ax3.legend(loc="upper right", fontsize=7, framealpha=0.8)
#     ax3.set_title("Side View (XZ)", fontsize=10, fontweight="bold")

#     fig.tight_layout()
#     os.makedirs(save_dir, exist_ok=True)
#     fig.savefig(os.path.join(save_dir, f"ep_{ep+1:04d}.png"))
#     plt.close(fig)


# # ─── Summary dashboard ────────────────────────────────────────────────────────

# def save_summary(results, save_dir):
#     n = len(results)
#     fig, axes = plt.subplots(2, 3, figsize=(16, 9), dpi=100)
#     fig.suptitle(f"EMGR 3D Planner Baseline — {n} episodes", fontsize=13, fontweight="bold")

#     final_dists = [r["final_dist"] for r in results]
#     mle_errors = [r["mle_error"] for r in results]
#     ep_lens = [r["steps"] for r in results]
#     converged = [r["converged"] for r in results]
#     search_steps = [r["search_steps"] for r in results]
#     track_steps = [r["track_steps"] for r in results]

#     ax = axes[0, 0]
#     ax.bar(range(n), final_dists, color=["#2ecc71" if c else "#e74c3c" for c in converged], alpha=0.7)
#     ax.axhline(y=5.0, color="green", linestyle="--", alpha=0.5)
#     ax.set_xlabel("Episode")
#     ax.set_ylabel("Final dist to source (m)")
#     ax.set_title("Final Distance")

#     ax = axes[0, 1]
#     ax.bar(range(n), mle_errors, color="#3498db", alpha=0.7)
#     ax.axhline(y=5.0, color="green", linestyle="--", alpha=0.5)
#     ax.set_xlabel("Episode")
#     ax.set_ylabel("||theta_hat - theta|| (m)")
#     ax.set_title("MLE Error")

#     ax = axes[0, 2]
#     ax.bar(range(n), ep_lens, color="#9b59b6", alpha=0.7)
#     ax.set_xlabel("Episode")
#     ax.set_ylabel("Steps")
#     ax.set_title("Episode Length")

#     ax = axes[1, 0]
#     conv_rate = sum(converged) / max(n, 1) * 100
#     ax.bar(["Converged", "Failed"], [sum(converged), n - sum(converged)],
#            color=["#2ecc71", "#e74c3c"], alpha=0.7)
#     ax.set_title(f"Convergence: {conv_rate:.0f}%")

#     ax = axes[1, 1]
#     ax.bar(range(n), search_steps, label="Search", color="#3498db", alpha=0.6)
#     ax.bar(range(n), track_steps, bottom=search_steps, label="Track", color="#e74c3c", alpha=0.6)
#     ax.set_xlabel("Episode")
#     ax.set_ylabel("Steps")
#     ax.legend(fontsize=8)
#     ax.set_title("Phase Breakdown")

#     ax = axes[1, 2]
#     if any(r.get("mle_activate_step") for r in results):
#         activate_steps = [r.get("mle_activate_step", r["steps"]) for r in results]
#         ax.bar(range(n), activate_steps, color="#f39c12", alpha=0.7)
#         ax.set_xlabel("Episode")
#         ax.set_ylabel("Step")
#         ax.set_title("MLE Activation Step")
#     else:
#         ax.text(0.5, 0.5, "No MLE activation", ha="center", va="center", transform=ax.transAxes)
#         ax.set_title("MLE Activation Step")

#     fig.tight_layout()
#     os.makedirs(save_dir, exist_ok=True)
#     fig.savefig(os.path.join(save_dir, "summary.png"))
#     plt.close(fig)


# # ─── Main loop ────────────────────────────────────────────────────────────────

# def run(args):
#     print(f"{'='*60}")
#     print(f"  EMGR 3D Planner Baseline (no RL)")
#     print(f"  episodes:      {args.episodes}")
#     print(f"  search_budget: {args.search_budget}")
#     print(f"  track_steps:   {args.max_steps}")
#     print(f"  seed:          {args.seed}")
#     print(f"  stability:     {args.stability}")
#     print(f"  alpha (FOC):   {args.alpha}")
#     print(f"{'='*60}\n")

#     save_dir = os.path.join(args.out_dir, "trajectories")
#     os.makedirs(save_dir, exist_ok=True)

#     env = GaussianPuffEnv(
#         seed=args.seed,
#         source_mobile=args.mobile,
#         stability_class=args.stability,
#         info_map_size=0,
#     )

#     conc_fn = make_conc_fn(env)

#     safety = RCBFSafetyLayer(RCBFConfig(
#         gamma=1.0,
#         d_max=env.D_MAX,
#         safety_margin=3.0,
#     ))

#     # Live 3D visualization (optional)
#     viz = None
#     if args.viz:
#         viz = TrainingViz(env, info_map_obj=None, update_every=args.viz_every,
#                           show_info_map=False)
#         print(f"[init] Live 3D viz enabled (update every {args.viz_every} steps)")

#     all_results = []

#     for ep in range(args.episodes):
#         t0 = time.time()
#         obs, info = env.reset(seed=args.seed + ep)

#         # Fresh estimators each episode
#         mle = OnlineMLE(
#             conc_fn=conc_fn,
#             window_size=100,
#             domain_min=env.DOMAIN_MIN,
#             domain_max=env.DOMAIN_MAX,
#             alpha=args.alpha,
#             seed=args.seed + ep,
#         )
#         emgr = EMGRTracker(conc_fn=conc_fn, epsilon=2.0, decay=0.995)

#         planner = EMGRPlanner(
#             conc_fn=conc_fn,
#             domain_min=env.DOMAIN_MIN,
#             domain_max=env.DOMAIN_MAX,
#             z_min=env.DRONE_Z_MIN,
#             z_max=env.DRONE_Z_MAX,
#             v_max=8.0,
#             dt=env.DT,
#             n_candidates=args.n_candidates,
#             epsilon=0.01,
#             decay=0.995,
#         )
#         perimeter = PerimeterExplorer(
#             domain_min=env.DOMAIN_MIN, domain_max=env.DOMAIN_MAX,
#             v_max=8.0, z_flight=env.DRONE_Z_MIN + 6.0, stagnation_steps=1200,
#         )
#         levy = LevyExplorer(v_max=8.0, seed=args.seed + ep)

#         levy_bounds_min = env.DOMAIN_MIN.copy()
#         levy_bounds_max = env.DOMAIN_MAX.copy()
#         levy_bounds_min[2] = env.DRONE_Z_MIN
#         levy_bounds_max[2] = env.DRONE_Z_MAX

#         mle.reset()
#         emgr.reset()
#         planner.reset()
#         perimeter.reset()
#         levy.reset()

#         if viz is not None:
#             viz.on_episode_start(ep)

#         # Episode state
#         trail = [env.p.copy()]
#         mle_error_history = []
#         phase_history = []
#         plume_detected = False
#         done = False
#         mle_activate_step = None
#         search_steps = 0
#         track_steps = 0
#         last_mle_pos = np.array([-999.0, -999.0, -999.0])
#         SPATIAL_SPARSITY = 1.0
#         DETECTION_THRESHOLD = env.CONC_NOISE_FLOOR  # confident plume detection
#         total_steps = 0
#         search_killed = False

#         # ─── Phase 0: Perimeter + Levy search (separate budget, like train.py) ───
#         for step in range(args.search_budget):
#             total_steps = step + 1
#             c_signal = max(env._y_sensor - env.BIAS, 0.0)
#             has_signal = c_signal > DETECTION_THRESHOLD

#             if has_signal:
#                 plume_detected = True
#                 if np.linalg.norm(env.p - last_mle_pos) >= SPATIAL_SPARSITY:
#                     mle.push(env.p, env._y_sensor, env.w)
#                     last_mle_pos = env.p.copy()
#                 planner.push_measurement(env.p, c_signal)

#             theta_hat = mle.update()
#             mle_error = float(np.linalg.norm(theta_hat - env.theta))
#             mle_error_history.append(mle_error)

#             # Perimeter first, then Levy walk
#             if not perimeter.completed:
#                 u = perimeter.get_action(env.p)
#             else:
#                 u = levy.sample_action(env.p, levy_bounds_min, levy_bounds_max, env.w)

#             # Safety filter
#             min_obs_dist = env.nearest_obstacle_distance(env.p)
#             if min_obs_dist <= 10.0:
#                 u, _, _ = safety.filter_action(u, env.p, env.obstacles)
#                 if min_obs_dist < 5.0:
#                     u = u * max(0.1, min_obs_dist / 5.0)

#             obs, _, terminated, truncated, info = env.step(u)
#             trail.append(env.p.copy())
#             _ = emgr.step(env.p, theta_hat)
#             phase_history.append(0)
#             search_steps += 1

#             # Live 3D viz
#             if viz is not None and not viz.is_closed():
#                 viz_info = dict(info)
#                 viz_info["theta_hat"] = mle.theta_hat
#                 viz_info["dist_to_source"] = float(np.linalg.norm(env.p - env.theta))
#                 viz.on_step(step, ep, 0.0, viz_info)

#             if (step + 1) % 200 == 0:
#                 n_mle = len(mle._measurements)
#                 dist_to_source = float(np.linalg.norm(env.p - env.theta))
#                 print(f"  Ep {ep+1} | step {step+1:4d} | SEARCH | "
#                       f"dist={dist_to_source:6.1f}  mle_err={mle_error:6.1f}  "
#                       f"c={c_signal:.2e}  mle_n={n_mle}  z={env.p[2]:.1f}")

#             done = terminated or truncated or info.get("in_collision", False)
#             if done:
#                 break

#             # Break to Phase 1 when plume detected and MLE has enough data
#             if plume_detected and mle.is_active:
#                 mle_activate_step = step
#                 break

#         # If search budget exhausted without detection → kill episode
#         if not done and not (plume_detected and mle.is_active):
#             search_killed = True
#             done = True

#         # ─── Phase 1: EMGR planner — full max_steps budget after detection ───
#         if not done:
#             for step in range(args.max_steps):
#                 total_steps += 1
#                 c_signal = max(env._y_sensor - env.BIAS, 0.0)
#                 has_signal = c_signal > DETECTION_THRESHOLD

#                 if has_signal:
#                     if np.linalg.norm(env.p - last_mle_pos) >= SPATIAL_SPARSITY:
#                         mle.push(env.p, env._y_sensor, env.w)
#                         last_mle_pos = env.p.copy()
#                     planner.push_measurement(env.p, c_signal)

#                 theta_hat = mle.update()
#                 mle_error = float(np.linalg.norm(theta_hat - env.theta))
#                 mle_error_history.append(mle_error)

#                 # EMGR planner
#                 emgr.step(env.p, theta_hat)
#                 planner.step(env.p, theta_hat)
#                 u = planner.get_action(env.p, theta_hat, env.obstacles)
#                 phase_history.append(1)
#                 track_steps += 1

#                 # Safety filter
#                 min_obs_dist = env.nearest_obstacle_distance(env.p)
#                 if min_obs_dist > 5.0:
#                     u_safe = u
#                 else:
#                     u_safe, _, _ = safety.filter_action(u, env.p, env.obstacles)

#                 obs, _, terminated, truncated, info = env.step(u_safe)
#                 trail.append(env.p.copy())

#                 # Live 3D viz
#                 if viz is not None and not viz.is_closed():
#                     viz_info = dict(info)
#                     viz_info["theta_hat"] = mle.theta_hat
#                     viz_info["dist_to_source"] = float(np.linalg.norm(env.p - env.theta))
#                     viz.on_step(total_steps, ep, 0.0, viz_info)

#                 # Convergence check
#                 dist_to_source = float(np.linalg.norm(env.p - env.theta))
#                 if dist_to_source < 5.0 and mle_error < 10.0:
#                     terminated = True

#                 done = terminated or truncated or info.get("in_collision", False)

#                 if (step + 1) % 200 == 0:
#                     n_mle = len(mle._measurements)
#                     print(f"  Ep {ep+1} | step {step+1:4d}/{args.max_steps} | TRACK  | "
#                           f"dist={dist_to_source:6.1f}  mle_err={mle_error:6.1f}  "
#                           f"c={c_signal:.2e}  mle_n={n_mle}  z={env.p[2]:.1f}")

#                 if done:
#                     break

#         # Episode results
#         final_dist = float(np.linalg.norm(env.p - env.theta))
#         final_mle_err = float(np.linalg.norm(mle.theta_hat - env.theta))
#         converged = final_dist < 5.0 and not search_killed
#         ep_time = time.time() - t0

#         result = {
#             "episode": ep,
#             "steps": total_steps,
#             "final_dist": final_dist,
#             "mle_error": final_mle_err,
#             "converged": converged,
#             "search_killed": search_killed,
#             "search_steps": search_steps,
#             "track_steps": track_steps,
#             "mle_activate_step": mle_activate_step,
#             "plume_detected": plume_detected,
#             "time_s": ep_time,
#             "source": env.theta.tolist(),
#             "start": trail[0].tolist(),
#         }
#         all_results.append(result)

#         if search_killed:
#             status = "NO PLUME"
#         elif converged:
#             status = "CONVERGED"
#         else:
#             status = "FAILED"
#         print(f"Ep {ep+1:3d} | {status:9s} | steps={total_steps:4d}  "
#               f"dist={final_dist:6.1f}  mle={final_mle_err:6.1f}  "
#               f"search={search_steps} track={track_steps}  "
#               f"t={ep_time:.1f}s")

#         save_snapshot(trail, env, ep, total_steps, final_dist, save_dir,
#                       theta_hat=mle.theta_hat,
#                       mle_history=mle_error_history,
#                       phase_history=phase_history)

#     # Summary
#     n = len(all_results)
#     n_killed = sum(r["search_killed"] for r in all_results)
#     tracked = [r for r in all_results if not r["search_killed"]]
#     n_tracked = len(tracked)
#     n_conv = sum(r["converged"] for r in tracked)

#     print(f"\n{'='*60}")
#     print(f"  RESULTS ({n} episodes)")
#     print(f"  Search killed (no plume): {n_killed}/{n}")
#     print(f"  Tracked episodes:         {n_tracked}/{n}")
#     if n_tracked > 0:
#         avg_dist = np.mean([r["final_dist"] for r in tracked])
#         avg_mle = np.mean([r["mle_error"] for r in tracked])
#         avg_track = np.mean([r["track_steps"] for r in tracked])
#         print(f"  Convergence rate: {n_conv}/{n_tracked} ({n_conv/max(n_tracked,1)*100:.0f}%)")
#         print(f"  Avg final dist:   {avg_dist:.1f} m")
#         print(f"  Avg MLE error:    {avg_mle:.1f} m")
#         print(f"  Avg track steps:  {avg_track:.0f}")
#     print(f"{'='*60}")

#     save_summary(all_results, args.out_dir)

#     results_path = os.path.join(args.out_dir, "results.json")
#     with open(results_path, "w") as f:
#         json.dump(all_results, f, indent=2)
#     print(f"Results saved to {results_path}")

#     if viz is not None:
#         viz.close()
#     env.close()


# if __name__ == "__main__":
#     parser = argparse.ArgumentParser(description="EMGR 3D Planner Baseline")
#     parser.add_argument("--episodes", type=int, default=20)
#     parser.add_argument("--search-budget", type=int, default=1000,
#                         help="Max steps for Phase 0 search; episode killed if no plume")
#     parser.add_argument("--max-steps", type=int, default=2000,
#                         help="Tracking steps after first detection (Phase 1)")
#     parser.add_argument("--seed", type=int, default=42)
#     parser.add_argument("--stability", type=str, default="D")
#     parser.add_argument("--mobile", action="store_true", default=False)
#     parser.add_argument("--alpha", type=float, default=0.0,
#                         help="Fractional order for wind memory (0.0 = standard)")
#     parser.add_argument("--n-candidates", type=int, default=42,
#                         help="Fibonacci sphere candidates for EMGR planner")
#     parser.add_argument("--out-dir", type=str, default="planner_baseline")
#     parser.add_argument("--viz", action="store_true", default=False,
#                         help="Enable live 3D PyVista visualization")
#     parser.add_argument("--viz-every", type=int, default=5,
#                         help="Render 3D scene every N steps (default 5)")
#     args = parser.parse_args()
#     run(args)


"""
run_planner.py — Pure mathematical EMGR planner test (no RL) with PF correction.

Runs the 3D EMGR source-seeking algorithm against the GaussianPuffEnv:
    Phase 0: CrosswindSearch until plume detected
    Phase 1: EMGRPlanner drives toward max information gain
    Estimator: Online MLE + Particle Filter Correction Layer + KL Mismatch

Usage:
    python run_planner.py --episodes 20 --seed 42
    python run_planner.py --episodes 5 --viz              # with live 3D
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
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle

from gaussian_puff_env import GaussianPuffEnv, SphereObstacle, CuboidObstacle
from emgr_reward import OnlineMLE, EMGRTracker
# --- NEW: Import ParticleFilterEstimator ---
from emgr_planner import EMGRPlanner, ParticleFilterEstimator
from train import PerimeterExplorer, LevyExplorer
from safety_layer import RCBFSafetyLayer, RCBFConfig
from training_viz import TrainingViz


# ─── Concentration model (analytical Gaussian puff) ──────────────────────────

def make_conc_fn(env: GaussianPuffEnv):
    def conc_fn(sensor_pos, source_pos, wind_vectors=None):
        return _analytical_conc(sensor_pos, source_pos, env, wind_vectors)
    return conc_fn


def _analytical_conc(sensor_pos, source_pos, env, wind_vectors=None):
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
    gauss_z = (
        np.exp(-0.5 * ((z - H) ** 2) / sig2_z)
        + np.exp(-0.5 * ((z + H) ** 2) / sig2_z)
    )
    norm = sim.Q / (2 * np.pi * u_wind * sig_y * sig_z)
    total_conc = norm * gauss_y * gauss_z
    total_conc[x < 0] = 0.0

    if is_sensor_single and not is_source_batched:
        return float(total_conc[0])
    return total_conc


# ─── KL Divergence Model-Mismatch Detector ───────────────────────────────────

def compute_kl_mismatch(kl_buffer, conc_fn, theta_hat, temp=0.01, window=50): # Lowered temp
    """Computes KL divergence between observed concentrations and predicted concentrations."""
    if len(kl_buffer) < 10:
        return 0.0
    
    recent = kl_buffer[-window:]
    pos = np.array([m[0] for m in recent])
    c_obs = np.array([m[1] for m in recent])
    wind = np.array([m[2] for m in recent])
    
    # Predict concentrations
    c_pred = conc_fn(pos, theta_hat, wind)
    
    # --- NEW: Aggressive Scaling ---
    # Min-max scale both arrays independently to [0, 1] so softmax sees structural differences
    if np.ptp(c_pred) > 0:
        c_pred = (c_pred - np.min(c_pred)) / np.ptp(c_pred)
    if np.ptp(c_obs) > 0:
        c_obs = (c_obs - np.min(c_obs)) / np.ptp(c_obs)
    # -------------------------------
    
    def softmax(x, t):
        e_x = np.exp((x - np.max(x)) / t)
        return e_x / (e_x.sum() + 1e-10)

    p = softmax(c_pred, temp)
    q = softmax(c_obs, temp)
    
    kl = np.sum(q * np.log((q + 1e-10) / (p + 1e-10)))
    return float(kl)

# ─── Episode snapshot ─────────────────────────────────────────────────────────

def save_snapshot(positions, env, ep, ep_len, final_dist, save_dir,
                  theta_hat=None, mle_history=None, phase_history=None):
    pts = np.array(positions)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), dpi=100)

    # --- Panel 1: XY trajectory ---
    ax = axes[0]
    for obs in env.obstacles:
        if isinstance(obs, SphereObstacle):
            ax.add_patch(Circle(obs.center[:2], obs.radius,
                                fill=True, facecolor="#c8dbe6",
                                edgecolor="#555", linewidth=0.8, alpha=0.5))
        elif isinstance(obs, CuboidObstacle):
            c, h = obs.center, obs.half_extents
            ax.add_patch(Rectangle((c[0]-h[0], c[1]-h[1]), 2*h[0], 2*h[1],
                                   fill=True, facecolor="#e0d5c0",
                                   edgecolor="#555", linewidth=0.8, alpha=0.5))

    if phase_history is not None and len(phase_history) == len(pts) - 1:
        colors = {0: "#3498db", 1: "#e74c3c"}  # blue=search, red=track
        for i in range(len(pts) - 1):
            c = colors.get(phase_history[i], "#999")
            ax.plot(pts[i:i+2, 0], pts[i:i+2, 1], color=c, linewidth=1.0, alpha=0.8)
    elif len(pts) > 1:
        t_norm = np.linspace(0, 1, len(pts))
        for i in range(len(pts) - 1):
            ax.plot(pts[i:i+2, 0], pts[i:i+2, 1],
                    color=plt.cm.viridis(t_norm[i]), linewidth=1.0, alpha=0.8)

    ax.plot(pts[0, 0], pts[0, 1], "s", color="#2166ac", ms=8, mec="black", label="Start", zorder=5)
    ax.plot(pts[-1, 0], pts[-1, 1], "o", color="#d6604d", ms=8, mec="black", label="End", zorder=5)
    ax.plot(env.theta[0], env.theta[1], "*", color="#22cc44", ms=14, mec="black", mew=0.6, label="Source", zorder=5)
    if theta_hat is not None:
        ax.plot(theta_hat[0], theta_hat[1], "^", color="#ff8800", ms=10, mec="black", mew=0.6, label="Est", zorder=5)
    ax.set_xlim(env.DOMAIN_MIN[0], env.DOMAIN_MAX[0])
    ax.set_ylim(env.DOMAIN_MIN[1], env.DOMAIN_MAX[1])
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_aspect("equal")
    ax.legend(loc="upper right", fontsize=7, framealpha=0.8)
    ax.set_title(f"Ep {ep+1}  |  len={ep_len}  dist={final_dist:.1f}m", fontsize=10, fontweight="bold")

    # --- Panel 2: Error over time ---
    ax2 = axes[1]
    if mle_history is not None and len(mle_history) > 0:
        mle_arr = np.array(mle_history)
        ax2.plot(mle_arr, color="#e74c3c", linewidth=1.0)
        ax2.axhline(y=5.0, color="green", linestyle="--", alpha=0.5, label="5m target")
        ax2.set_xlabel("Step")
        ax2.set_ylabel("||theta_hat - theta_true|| (m)")
        ax2.set_title("Estimation Error", fontsize=10, fontweight="bold")
        ax2.legend(fontsize=7)
        ax2.set_ylim(bottom=0)

    # --- Panel 3: XZ side view ---
    ax3 = axes[2]
    if len(pts) > 1:
        t_norm = np.linspace(0, 1, len(pts))
        for i in range(len(pts) - 1):
            ax3.plot(pts[i:i+2, 0], pts[i:i+2, 2],
                     color=plt.cm.viridis(t_norm[i]), linewidth=1.0, alpha=0.8)
    ax3.plot(pts[0, 0], pts[0, 2], "s", color="#2166ac", ms=8, mec="black", label="Start", zorder=5)
    ax3.plot(pts[-1, 0], pts[-1, 2], "o", color="#d6604d", ms=8, mec="black", label="End", zorder=5)
    ax3.plot(env.theta[0], env.theta[2], "*", color="#22cc44", ms=14, mec="black", mew=0.6, label="Source", zorder=5)
    ax3.set_xlim(env.DOMAIN_MIN[0], env.DOMAIN_MAX[0])
    ax3.set_ylim(0, env.DRONE_Z_MAX + 5)
    ax3.set_xlabel("X (m)")
    ax3.set_ylabel("Z (m)")
    ax3.set_aspect("auto")
    ax3.legend(loc="upper right", fontsize=7, framealpha=0.8)
    ax3.set_title("Side View (XZ)", fontsize=10, fontweight="bold")

    fig.tight_layout()
    os.makedirs(save_dir, exist_ok=True)
    fig.savefig(os.path.join(save_dir, f"ep_{ep+1:04d}.png"))
    plt.close(fig)


# ─── Summary dashboard ────────────────────────────────────────────────────────

def save_summary(results, save_dir):
    n = len(results)
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), dpi=100)
    fig.suptitle(f"EMGR 3D Planner Baseline (PF-Corrected) — {n} episodes", fontsize=13, fontweight="bold")

    final_dists = [r["final_dist"] for r in results]
    mle_errors = [r["mle_error"] for r in results]
    ep_lens = [r["steps"] for r in results]
    converged = [r["converged"] for r in results]
    search_steps = [r["search_steps"] for r in results]
    track_steps = [r["track_steps"] for r in results]

    ax = axes[0, 0]
    ax.bar(range(n), final_dists, color=["#2ecc71" if c else "#e74c3c" for c in converged], alpha=0.7)
    ax.axhline(y=5.0, color="green", linestyle="--", alpha=0.5)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Final dist to source (m)")
    ax.set_title("Final Distance")

    ax = axes[0, 1]
    ax.bar(range(n), mle_errors, color="#3498db", alpha=0.7)
    ax.axhline(y=5.0, color="green", linestyle="--", alpha=0.5)
    ax.set_xlabel("Episode")
    ax.set_ylabel("||theta_hat - theta|| (m)")
    ax.set_title("Estimation Error")

    ax = axes[0, 2]
    ax.bar(range(n), ep_lens, color="#9b59b6", alpha=0.7)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Steps")
    ax.set_title("Episode Length")

    ax = axes[1, 0]
    conv_rate = sum(converged) / max(n, 1) * 100
    ax.bar(["Converged", "Failed"], [sum(converged), n - sum(converged)],
           color=["#2ecc71", "#e74c3c"], alpha=0.7)
    ax.set_title(f"Convergence: {conv_rate:.0f}%")

    ax = axes[1, 1]
    ax.bar(range(n), search_steps, label="Search", color="#3498db", alpha=0.6)
    ax.bar(range(n), track_steps, bottom=search_steps, label="Track", color="#e74c3c", alpha=0.6)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Steps")
    ax.legend(fontsize=8)
    ax.set_title("Phase Breakdown")

    ax = axes[1, 2]
    if any(r.get("mle_activate_step") for r in results):
        activate_steps = [r["mle_activate_step"] if r["mle_activate_step"] is not None else r["steps"] for r in results]
        ax.bar(range(n), activate_steps, color="#f39c12", alpha=0.7)
        ax.set_xlabel("Episode")
        ax.set_ylabel("Step")
        ax.set_title("Tracking Activation Step")
    else:
        ax.text(0.5, 0.5, "No activation", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("Tracking Activation Step")

    fig.tight_layout()
    os.makedirs(save_dir, exist_ok=True)
    fig.savefig(os.path.join(save_dir, "summary.png"))
    plt.close(fig)


# ─── Main loop ────────────────────────────────────────────────────────────────

def run(args):
    print(f"{'='*60}")
    print(f"  EMGR 3D Planner Baseline (PF-Corrected + KL)")
    print(f"  episodes:      {args.episodes}")
    print(f"  search_budget: {args.search_budget}")
    print(f"  track_steps:   {args.max_steps}")
    print(f"  seed:          {args.seed}")
    print(f"  stability:     {args.stability}")
    print(f"  alpha (FOC):   {args.alpha}")
    print(f"{'='*60}\n")

    save_dir = os.path.join(args.out_dir, "trajectories")
    os.makedirs(save_dir, exist_ok=True)

    env = GaussianPuffEnv(
        seed=args.seed,
        source_mobile=args.mobile,
        stability_class=args.stability,
        info_map_size=0,
    )

    conc_fn = make_conc_fn(env)

    safety = RCBFSafetyLayer(RCBFConfig(
        gamma=1.0,
        d_max=env.D_MAX,
        safety_margin=3.0,
    ))

    # Live 3D visualization (optional)
    viz = None
    if args.viz:
        viz = TrainingViz(env, info_map_obj=None, update_every=args.viz_every,
                          show_info_map=False)
        print(f"[init] Live 3D viz enabled (update every {args.viz_every} steps)")

    all_results = []

    for ep in range(args.episodes):
        t0 = time.time()
        obs, info = env.reset(seed=args.seed + ep)

        # Fresh estimators each episode
        mle = OnlineMLE(
            conc_fn=conc_fn,
            window_size=100,
            domain_min=env.DOMAIN_MIN,
            domain_max=env.DOMAIN_MAX,
            alpha=args.alpha,
            seed=args.seed + ep,
        )

        # --- NEW: Particle Filter Correction Layer ---
        pf = ParticleFilterEstimator(
            conc_fn=conc_fn,
            domain_min=env.DOMAIN_MIN,
            domain_max=env.DOMAIN_MAX,
            z_min=env.DRONE_Z_MIN,
            z_max=env.DRONE_Z_MAX,
            n_particles=500
        )
        
        emgr = EMGRTracker(conc_fn=conc_fn, epsilon=2.0, decay=0.995)

        planner = EMGRPlanner(
            conc_fn=conc_fn,
            domain_min=env.DOMAIN_MIN,
            domain_max=env.DOMAIN_MAX,
            z_min=env.DRONE_Z_MIN,
            z_max=env.DRONE_Z_MAX,
            v_max=8.0,
            dt=env.DT,
            n_candidates=args.n_candidates,
            epsilon=0.01,
            decay=0.995,
        )
        perimeter = PerimeterExplorer(
            domain_min=env.DOMAIN_MIN, domain_max=env.DOMAIN_MAX,
            v_max=8.0, z_flight=env.DRONE_Z_MIN + 6.0, stagnation_steps=1200,
        )
        levy = LevyExplorer(v_max=8.0, seed=args.seed + ep)

        levy_bounds_min = env.DOMAIN_MIN.copy()
        levy_bounds_max = env.DOMAIN_MAX.copy()
        levy_bounds_min[2] = env.DRONE_Z_MIN
        levy_bounds_max[2] = env.DRONE_Z_MAX

        mle.reset()
        emgr.reset()
        planner.reset()
        perimeter.reset()
        levy.reset()

        if viz is not None:
            viz.on_episode_start(ep)

        # Episode state
        trail = [env.p.copy()]
        mle_error_history = []
        phase_history = []
        plume_detected = False
        done = False
        mle_activate_step = None
        search_steps = 0
        track_steps = 0
        last_mle_pos = np.array([-999.0, -999.0, -999.0])
        SPATIAL_SPARSITY = 1.0
        DETECTION_THRESHOLD = env.CONC_NOISE_FLOOR  # confident plume detection
        
        total_steps = 0
        search_killed = False
        kl_mismatch = 0.0
        kl_buffer = []  # Explicit buffer for KL divergence calculation

        # ─── Phase 0: Perimeter + Levy search ───
        for step in range(args.search_budget):
            total_steps = step + 1
            c_signal = max(env._y_sensor - env.BIAS, 0.0)
            has_signal = c_signal > DETECTION_THRESHOLD

            if has_signal:
                plume_detected = True
                if np.linalg.norm(env.p - last_mle_pos) >= SPATIAL_SPARSITY:
                    mle.push(env.p, env._y_sensor, env.w)
                    pf.push_measurement(env.p, env._y_sensor, env.w)
                    kl_buffer.append((env.p.copy(), env._y_sensor, env.w.copy()))
                    last_mle_pos = env.p.copy()
                planner.push_measurement(env.p, c_signal)

            # --- Estimator Blending & KL Mismatch Logic ---
            theta_mle = mle.update()
            kl_mismatch = compute_kl_mismatch(kl_buffer, conc_fn, theta_mle, temp=0.1)
            
            # Maintain buffer size
            if len(kl_buffer) > 100:
                kl_buffer.pop(0)

            if pf.is_active:
                theta_pf = pf.get_estimate()
                dist = np.linalg.norm(theta_mle - theta_pf)
                
                # Spatial divergence trigger (activates smoothly around 15m)
                w_dist = 1.0 / (1.0 + np.exp(-(dist - 15.0)))
                
                # Model mismatch trigger (activates smoothly as KL grows)
                w_kl = 1.0 - np.exp(-max(0.0, kl_mismatch - 0.2))
                
                # Take the more conservative (higher PF trust) weight
                w = max(w_dist, w_kl)
                
                theta_hat = (1.0 - w) * theta_mle + w * theta_pf
            else:
                theta_hat = theta_mle
            # ---------------------------------------------------

            mle_error = float(np.linalg.norm(theta_hat - env.theta))
            mle_error_history.append(mle_error)

            # Perimeter first, then Levy walk
            if not perimeter.completed:
                u = perimeter.get_action(env.p)
            else:
                u = levy.sample_action(env.p, levy_bounds_min, levy_bounds_max, env.w)

            # Safety filter
            min_obs_dist = env.nearest_obstacle_distance(env.p)
            if min_obs_dist <= 10.0:
                u, _, _ = safety.filter_action(u, env.p, env.obstacles)
                if min_obs_dist < 5.0:
                    u = u * max(0.1, min_obs_dist / 5.0)

            obs, _, terminated, truncated, info = env.step(u)
            trail.append(env.p.copy())
            _ = emgr.step(env.p, theta_hat)
            phase_history.append(0)
            search_steps += 1

            # Live 3D viz
            if viz is not None and not viz.is_closed():
                viz_info = dict(info)
                viz_info["theta_hat"] = theta_hat
                viz_info["dist_to_source"] = float(np.linalg.norm(env.p - env.theta))
                viz.on_step(step, ep, 0.0, viz_info)

            if (step + 1) % 200 == 0:
                n_mle = len(mle._measurements)
                dist_to_source = float(np.linalg.norm(env.p - env.theta))
                print(f"  Ep {ep+1} | step {step+1:4d} | SEARCH | "
                      f"dist={dist_to_source:6.1f}  err={mle_error:6.1f}  "
                      f"c={c_signal:.2e}  kl={kl_mismatch:.2f}  n={n_mle}  z={env.p[2]:.1f}")

            done = terminated or truncated or info.get("in_collision", False)
            if done:
                break

            # Break to Phase 1 when plume detected and estimators have enough data
            if plume_detected and mle.is_active:
                mle_activate_step = step
                break

        # If search budget exhausted without detection → kill episode
        if not done and not (plume_detected and mle.is_active):
            search_killed = True
            done = True

        # ─── Phase 1: EMGR planner — full max_steps budget after detection ───
        if not done:
            for step in range(args.max_steps):
                total_steps += 1
                c_signal = max(env._y_sensor - env.BIAS, 0.0)
                has_signal = c_signal > DETECTION_THRESHOLD

                if has_signal:
                    if np.linalg.norm(env.p - last_mle_pos) >= SPATIAL_SPARSITY:
                        mle.push(env.p, env._y_sensor, env.w)
                        pf.push_measurement(env.p, env._y_sensor, env.w)
                        kl_buffer.append((env.p.copy(), env._y_sensor, env.w.copy()))
                        last_mle_pos = env.p.copy()
                    planner.push_measurement(env.p, c_signal)

                # --- Estimator Blending & KL Mismatch Logic ---
                theta_mle = mle.update()
                kl_mismatch = compute_kl_mismatch(kl_buffer, conc_fn, theta_mle, temp=0.1)
                
                # Maintain buffer size
                if len(kl_buffer) > 100:
                    kl_buffer.pop(0)

                if pf.is_active:
                    theta_pf = pf.get_estimate()
                    dist = np.linalg.norm(theta_mle - theta_pf)
                    
                    w_dist = 1.0 / (1.0 + np.exp(-(dist - 15.0)))
                    w_kl = 1.0 - np.exp(-max(0.0, kl_mismatch - 0.2))
                    w = max(w_dist, w_kl)
                    
                    theta_hat = (1.0 - w) * theta_mle + w * theta_pf
                else:
                    theta_hat = theta_mle
                # ---------------------------------------------------

                mle_error = float(np.linalg.norm(theta_hat - env.theta))
                mle_error_history.append(mle_error)

                # EMGR planner
                emgr.step(env.p, theta_hat)
                planner.step(env.p, theta_hat)
                u = planner.get_action(env.p, theta_hat, env.obstacles)
                phase_history.append(1)
                track_steps += 1

                # Safety filter
                min_obs_dist = env.nearest_obstacle_distance(env.p)
                if min_obs_dist > 5.0:
                    u_safe = u
                else:
                    u_safe, _, _ = safety.filter_action(u, env.p, env.obstacles)

                obs, _, terminated, truncated, info = env.step(u_safe)
                trail.append(env.p.copy())

                # Live 3D viz
                if viz is not None and not viz.is_closed():
                    viz_info = dict(info)
                    viz_info["theta_hat"] = theta_hat
                    viz_info["dist_to_source"] = float(np.linalg.norm(env.p - env.theta))
                    viz.on_step(total_steps, ep, 0.0, viz_info)

                # Convergence check
                dist_to_source = float(np.linalg.norm(env.p - env.theta))
                if dist_to_source < 5.0 and mle_error < 10.0:
                    terminated = True

                # Ignore 'truncated' so the env's internal clock doesn't kill the episode early
                done = terminated or info.get("in_collision", False)
                if (step + 1) % 200 == 0:
                    n_mle = len(mle._measurements)
                    print(f"  Ep {ep+1} | step {step+1:4d}/{args.max_steps} | TRACK  | "
                          f"dist={dist_to_source:6.1f}  err={mle_error:6.1f}  "
                          f"c={c_signal:.2e}  kl={kl_mismatch:.2f}  n={n_mle}  z={env.p[2]:.1f}")

                if done:
                    break

        # Episode results
        final_dist = float(np.linalg.norm(env.p - env.theta))
        final_mle_err = float(np.linalg.norm(theta_hat - env.theta))
        converged = final_dist < 5.0 and not search_killed
        ep_time = time.time() - t0

        result = {
            "episode": ep,
            "steps": total_steps,
            "final_dist": final_dist,
            "mle_error": final_mle_err,
            "converged": converged,
            "search_killed": search_killed,
            "search_steps": search_steps,
            "track_steps": track_steps,
            "mle_activate_step": mle_activate_step,
            "plume_detected": plume_detected,
            "time_s": ep_time,
            "source": env.theta.tolist(),
            "start": trail[0].tolist(),
        }
        all_results.append(result)

        if search_killed:
            status = "NO PLUME"
        elif converged:
            status = "CONVERGED"
        else:
            status = "FAILED"
        print(f"Ep {ep+1:3d} | {status:9s} | steps={total_steps:4d}  "
              f"dist={final_dist:6.1f}  err={final_mle_err:6.1f}  "
              f"search={search_steps} track={track_steps}  "
              f"t={ep_time:.1f}s")

        save_snapshot(trail, env, ep, total_steps, final_dist, save_dir,
                      theta_hat=theta_hat,
                      mle_history=mle_error_history,
                      phase_history=phase_history)

    # Summary
    n = len(all_results)
    n_killed = sum(r["search_killed"] for r in all_results)
    tracked = [r for r in all_results if not r["search_killed"]]
    n_tracked = len(tracked)
    n_conv = sum(r["converged"] for r in tracked)

    print(f"\n{'='*60}")
    print(f"  RESULTS ({n} episodes)")
    print(f"  Search killed (no plume): {n_killed}/{n}")
    print(f"  Tracked episodes:         {n_tracked}/{n}")
    if n_tracked > 0:
        avg_dist = np.mean([r["final_dist"] for r in tracked])
        avg_mle = np.mean([r["mle_error"] for r in tracked])
        avg_track = np.mean([r["track_steps"] for r in tracked])
        print(f"  Convergence rate: {n_conv}/{n_tracked} ({n_conv/max(n_tracked,1)*100:.0f}%)")
        print(f"  Avg final dist:   {avg_dist:.1f} m")
        print(f"  Avg Estimation err: {avg_mle:.1f} m")
        print(f"  Avg track steps:  {avg_track:.0f}")
    print(f"{'='*60}")

    save_summary(all_results, args.out_dir)

    results_path = os.path.join(args.out_dir, "results.json")
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"Results saved to {results_path}")

    if viz is not None:
        viz.close()
    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="EMGR 3D Planner Baseline (PF-Corrected + KL)")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--search-budget", type=int, default=1000,
                        help="Max steps for Phase 0 search; episode killed if no plume")
    parser.add_argument("--max-steps", type=int, default=2000,
                        help="Tracking steps after first detection (Phase 1)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stability", type=str, default="D")
    parser.add_argument("--mobile", action="store_true", default=False)
    parser.add_argument("--alpha", type=float, default=0.0,
                        help="Fractional order for wind memory (0.0 = standard)")
    parser.add_argument("--n-candidates", type=int, default=42,
                        help="Fibonacci sphere candidates for EMGR planner")
    parser.add_argument("--out-dir", type=str, default="planner_baseline")
    parser.add_argument("--viz", action="store_true", default=False,
                        help="Enable live 3D PyVista visualization")
    parser.add_argument("--viz-every", type=int, default=5,
                        help="Render 3D scene every N steps (default 5)")
    args = parser.parse_args()
    run(args)