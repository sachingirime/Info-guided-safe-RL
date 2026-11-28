"""
train.py — Phase 2: Meta-SAC blending training loop.

Updated to feature a 15D Observation Space (including Rényi Entropy)
and a Pure Information-Theoretic Reward/Convergence Framework.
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
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
from collections import deque

from gaussian_puff_env import GaussianPuffEnv, SphereObstacle, CuboidObstacle
from emgr_reward import OnlineMLE, EMGRTracker, compute_infogain_reward
from emgr_planner import EMGRPlanner, CrosswindSearch
from safety_layer import RCBFSafetyLayer, RCBFConfig
from sac_agent import MetaSACAgent, MetaSACConfig
from training_monitor import TrainingMonitor


class DualLogger:
    def __init__(self, filepath):
        self.terminal = sys.stdout
        self.log = open(filepath, "a")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush() 

    def flush(self):
        self.terminal.flush()
        self.log.flush()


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


def build_obs_15d(
    env: GaussianPuffEnv,
    mle: OnlineMLE,
    emgr: EMGRTracker,
    v_emgr: np.ndarray,
    void_steps: int,
    renyi_entropy: float,
    v_max: float = 6.0,
) -> np.ndarray:
    """
    15D state vector:
      [p_norm(3), w_norm(3), c_norm, c_det,
       emgr_hint(3)*stability, zeta_inv_norm, mle_stability,
       void_steps_norm, renyi_norm]

    The EMGR hint (direction of planner output) is gated by mle.stability_score
    so that a bad MLE estimate sends a zero hint rather than a misleading one.
    """
    p_norm = env.p / env.DOMAIN_MAX
    w_norm = np.clip(env.w / env.WIND_MAX, -1.0, 1.0) * 0.5 + 0.5

    c_signal = max(env._y_sensor - env.BIAS, 0.0)
    c_norm = float(np.clip(
        np.log1p(c_signal / env.CONC_LOG_SCALE) / np.log1p(env.CONC_SIG_CEIL / env.CONC_LOG_SCALE),
        0.0, 1.0,
    ))
    x_det = np.clip((c_signal - env.CONC_NOISE_FLOOR) / env.DETECT_TEMPERATURE, -20.0, 20.0)
    c_detected = float(1.0 / (1.0 + np.exp(-x_det)))

    # EMGR hint: unit direction * MLE stability — zero when estimate is unreliable
    stability = float(mle.stability_score)
    v_mag = float(np.linalg.norm(v_emgr))
    if v_mag > 1e-6:
        emgr_hint = (v_emgr / v_mag * stability).astype(np.float32)
    else:
        emgr_hint = np.zeros(3, dtype=np.float32)

    # Unobservability index (how much info we still lack)
    zeta_inv_norm = float(emgr.get_zeta_inv_normalized(scale=1e6))

    # Temporal memory: fraction of recent steps without signal
    void_steps_norm = float(np.clip(void_steps / 200.0, 0.0, 1.0))

    # Rényi entropy: maps [0, 50] → [-1, 1]
    renyi_norm = float(np.clip((renyi_entropy - 25.0) / 25.0, -1.0, 1.0))

    return np.array([
        p_norm[0], p_norm[1], p_norm[2],           # 1-3  position
        w_norm[0], w_norm[1], w_norm[2],           # 4-6  wind
        c_norm, c_detected,                        # 7-8  concentration
        emgr_hint[0], emgr_hint[1], emgr_hint[2],  # 9-11 EMGR hint (stability-gated)
        zeta_inv_norm,                             # 12   observability
        stability,                                 # 13   MLE stability
        void_steps_norm,                           # 14   temporal memory
        renyi_norm,                                # 15   Rényi entropy
    ], dtype=np.float32)


class PerimeterExplorer:
    def __init__(self, domain_min: np.ndarray, domain_max: np.ndarray, margin: float = 20.0, v_max: float = 8.0, z_flight: float = 10.0, stagnation_steps: int = 150):
        self.v_max = v_max
        self.z = z_flight
        self._stagnation_limit = stagnation_steps
        self.waypoints = [
            np.array([domain_min[0] + margin, domain_min[1] + margin, self.z]),
            np.array([domain_max[0] - margin, domain_min[1] + margin, self.z]),
            np.array([domain_max[0] - margin, domain_max[1] - margin, self.z]),
            np.array([domain_min[0] + margin, domain_max[1] - margin, self.z]),
        ]
        self.current_wp_idx = 0
        self._visited = 0
        self.completed = False
        self._steps_toward_wp = 0
        self._last_dist = np.inf

    def get_action(self, pos: np.ndarray) -> np.ndarray:
        if self.completed: return np.zeros(3, dtype=np.float32)
        target = self.waypoints[self.current_wp_idx % 4]
        dist_to_target = np.linalg.norm(target[:2] - pos[:2])
        self._steps_toward_wp += 1
        if self._steps_toward_wp > self._stagnation_limit:
            self._advance_waypoint()
            if self.completed: return np.zeros(3, dtype=np.float32)
            target = self.waypoints[self.current_wp_idx % 4]
            dist_to_target = np.linalg.norm(target[:2] - pos[:2])
        if dist_to_target < 3.0:
            self._advance_waypoint()
            if self.completed: return np.zeros(3, dtype=np.float32)
            target = self.waypoints[self.current_wp_idx % 4]
        self._last_dist = dist_to_target
        direction = target - pos
        direction[2] = target[2] - pos[2]
        d_norm = np.linalg.norm(direction)
        if d_norm > 1e-6: direction = direction / d_norm
        return (direction * self.v_max).astype(np.float32)

    def _advance_waypoint(self):
        self._visited += 1
        if self._visited >= 4:
            self.completed = True
            return
        self.current_wp_idx += 1
        self._steps_toward_wp = 0
        self._last_dist = np.inf

    def reset(self):
        self.current_wp_idx = np.random.randint(0, 4)
        self._visited = 0
        self.completed = False
        self._steps_toward_wp = 0
        self._last_dist = np.inf


class LevyExplorer:
    def __init__(self, v_max: float = 8.0, beta: float = 1.5, seed: int = 42):
        self.v_max = v_max
        self.beta = beta
        self.rng = np.random.default_rng(seed)
        self._cast_left = True
        from math import gamma as gamma_fn
        num = gamma_fn(1 + beta) * np.sin(np.pi * beta / 2)
        den = gamma_fn((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2)
        self.sigma_u = (num / den) ** (1.0 / beta)
        self._current_action = np.zeros(3, dtype=np.float32)
        self._steps_remaining = 0

    def sample_action(self, pos: np.ndarray, domain_min: np.ndarray, domain_max: np.ndarray, wind: np.ndarray = None) -> np.ndarray:
        margin = np.clip((domain_max - domain_min) * 0.06, 3.0, 15.0)
        if self._steps_remaining > 0:
            for i in range(3):
                if pos[i] < domain_min[i] + margin[i] and self._current_action[i] < 0:
                    self._current_action[i] *= -1.0
                elif pos[i] > domain_max[i] - margin[i] and self._current_action[i] > 0:
                    self._current_action[i] *= -1.0
        if self._steps_remaining <= 0:
            u = self.rng.normal(0, self.sigma_u)
            v = self.rng.normal(0, 1.0)
            leg_length = abs(u) / (abs(v) ** (1.0 / self.beta))
            self._steps_remaining = int(np.clip(leg_length * 30, 10, 200))
            direction = self.rng.standard_normal(3)
            if wind is not None:
                w_horiz = wind[:2]
                w_speed = np.linalg.norm(w_horiz)
                if w_speed > 0.3:
                    upwind = np.zeros(3)
                    upwind[:2] = -w_horiz / w_speed
                    crosswind = np.zeros(3)
                    crosswind[0], crosswind[1] = -upwind[1], upwind[0]
                    cast_sign = 1.0 if self._cast_left else -1.0
                    self._cast_left = not self._cast_left
                    d_norm = np.linalg.norm(direction)
                    rand_dir = direction / (d_norm + 1e-8)
                    if self._steps_remaining > 50:
                        uw, cw, rw = 0.10, 0.20, 0.70
                    else:
                        uw, cw, rw = 0.05, 0.40, 0.55
                    direction = uw * upwind + cw * cast_sign * crosswind + rw * rand_dir
            direction[2] *= 0.3
            d_norm = np.linalg.norm(direction)
            if d_norm > 1e-6: direction = direction / d_norm
            self._current_action = (direction * self.v_max).astype(np.float32)
        self._steps_remaining -= 1
        return self._current_action.copy()

    def reset(self):
        self._steps_remaining = 0
        self._cast_left = True


def save_episode_snapshot(
    positions, env, ep, ep_return, ep_len, final_dist, save_dir, theta_hat=None, w_trust_history=None, dist_history=None, phase_history=None,
):
    pts = np.array(positions)
    n_panels = 4 if w_trust_history else 3
    fig, axes = plt.subplots(1, n_panels, figsize=(6 * n_panels, 5), dpi=100)

    ax = axes[0]
    for obs in env.obstacles:
        if isinstance(obs, SphereObstacle):
            ax.add_patch(Circle(obs.center[:2], obs.radius, fill=True, facecolor="#c8dbe6", edgecolor="#555", linewidth=0.8, alpha=0.5))
        elif isinstance(obs, CuboidObstacle):
            c, h = obs.center, obs.half_extents
            ax.add_patch(Rectangle((c[0]-h[0], c[1]-h[1]), 2*h[0], 2*h[1], fill=True, facecolor="#e0d5c0", edgecolor="#555", linewidth=0.8, alpha=0.5))

    if phase_history and len(phase_history) == len(pts) - 1:
        colors = {0: "#3498db", 1: "#f39c12", 2: "#e74c3c"}
        for i in range(len(pts) - 1):
            ax.plot(pts[i:i+2, 0], pts[i:i+2, 1], color=colors.get(phase_history[i], "#999"), linewidth=1.0, alpha=0.8)
    elif len(pts) > 1:
        t_norm = np.linspace(0, 1, len(pts))
        for i in range(len(pts) - 1):
            ax.plot(pts[i:i+2, 0], pts[i:i+2, 1], color=plt.cm.viridis(t_norm[i]), linewidth=1.0, alpha=0.8)

    ax.plot(pts[0, 0], pts[0, 1], "s", color="#2166ac", ms=8, mec="black", label="Start", zorder=5)
    ax.plot(pts[-1, 0], pts[-1, 1], "o", color="#d6604d", ms=8, mec="black", label="End", zorder=5)
    ax.plot(env.theta[0], env.theta[1], "*", color="#22cc44", ms=14, mec="black", mew=0.6, label="Source", zorder=5)
    if theta_hat is not None:
        ax.plot(theta_hat[0], theta_hat[1], "^", color="#ff8800", ms=10, mec="black", mew=0.6, label="MLE", zorder=5)
    
    ax.set_xlim(env.DOMAIN_MIN[0], env.DOMAIN_MAX[0])
    ax.set_ylim(env.DOMAIN_MIN[1], env.DOMAIN_MAX[1])
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_aspect("equal")
    ax.legend(loc="upper right", fontsize=7, framealpha=0.8)
    ax.set_title(f"Ep {ep+1} R={ep_return:.1f} dist={final_dist:.1f}m", fontsize=10, fontweight="bold")

    ax2 = axes[1]
    if dist_history and len(dist_history) > 0:
        ax2.plot(dist_history, color="#e74c3c", linewidth=1.0)
        ax2.axhline(y=5.0, color="green", linestyle="--", alpha=0.5, label="5m Target")
    ax2.set_xlabel("Step")
    ax2.set_ylabel("||drone - source|| (m)")
    ax2.set_title("Distance to Source", fontsize=10, fontweight="bold")
    ax2.legend(fontsize=7)
    ax2.set_ylim(bottom=0)

    ax3 = axes[2]
    if len(pts) > 1:
        t_norm = np.linspace(0, 1, len(pts))
        for i in range(len(pts) - 1):
            ax3.plot(pts[i:i+2, 0], pts[i:i+2, 2], color=plt.cm.viridis(t_norm[i]), linewidth=1.0, alpha=0.8)
    ax3.plot(pts[0, 0], pts[0, 2], "s", color="#2166ac", ms=8, mec="black", label="Start", zorder=5)
    ax3.plot(pts[-1, 0], pts[-1, 2], "o", color="#d6604d", ms=8, mec="black", label="End", zorder=5)
    ax3.plot(env.theta[0], env.theta[2], "*", color="#22cc44", ms=14, mec="black", mew=0.6, label="Source", zorder=5)
    ax3.set_xlim(env.DOMAIN_MIN[0], env.DOMAIN_MAX[0])
    ax3.set_ylim(0, env.DRONE_Z_MAX + 5)
    ax3.set_xlabel("X (m)")
    ax3.set_ylabel("Z (m)")
    ax3.legend(loc="upper right", fontsize=7, framealpha=0.8)
    ax3.set_title("Side View (XZ)", fontsize=10, fontweight="bold")

    if w_trust_history and n_panels == 4:
        ax4 = axes[3]
        ax4.plot(w_trust_history, color="#9b59b6", linewidth=1.0, alpha=0.8)
        ax4.set_xlabel("Step")
        ax4.set_ylabel("w_trust")
        ax4.set_ylim(-0.05, 1.05)
        ax4.set_title("EMGR Trust Weight", fontsize=10, fontweight="bold")
        ax4.axhline(y=0.5, color="gray", linestyle="--", alpha=0.3)

    fig.tight_layout()
    os.makedirs(save_dir, exist_ok=True)
    fig.savefig(os.path.join(save_dir, f"ep_{ep+1:04d}.png"))
    plt.close(fig)


def train(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.ckpt_dir, exist_ok=True)

    log_path = os.path.join(args.ckpt_dir, "training_log.txt")
    sys.stdout = DualLogger(log_path)
    sys.stderr = sys.stdout  

    print(f"{'='*60}")
    print(f" Thesis Impl: Info-Guided Meta-SAC Blending")
    print(f" warmup: {args.warmup}")
    print(f" lambda_thresh: {args.lambda_thresh}")
    print(f"{'='*60}\n")

    env = GaussianPuffEnv(seed=args.seed, source_mobile=args.mobile, stability_class=args.stability, info_map_size=0)
    conc_fn = make_conc_fn(env)
    safety = RCBFSafetyLayer(RCBFConfig(gamma=1.0, d_max=env.D_MAX, safety_margin=3.0))

    sac_cfg = MetaSACConfig(warmup_steps=args.warmup, batch_size=256, target_entropy=-1.5, device=device)

    # -----------------------------------------------------------------
    # ACTION DIM = 3  (direct 3D velocity, tanh-squashed)
    # STATE DIM = 15  (see build_obs_15d)
    # -----------------------------------------------------------------
    agent = MetaSACAgent(state_dim=15, act_dim=3, v_max=args.v_max, cfg=sac_cfg)

    if args.resume:
        agent.load(args.resume)

    viz = None
    if args.viz:
        from training_viz import TrainingViz
        viz = TrainingViz(env, info_map_obj=None, update_every=args.viz_every, show_info_map=False)

    levy_bounds_min = env.DOMAIN_MIN.copy()
    levy_bounds_max = env.DOMAIN_MAX.copy()
    levy_bounds_min[2] = env.DRONE_Z_MIN
    levy_bounds_max[2] = env.DRONE_Z_MAX

    perimeter = PerimeterExplorer(domain_min=env.DOMAIN_MIN, domain_max=env.DOMAIN_MAX, v_max=args.v_max, z_flight=env.DRONE_Z_MIN + 6.0, stagnation_steps=1200)
    levy = LevyExplorer(v_max=args.v_max, seed=args.seed)

    ep_returns = deque(maxlen=100)
    ep_lengths = deque(maxlen=100)
    ep_dists = deque(maxlen=100)
    total_sac_steps = 0
    best_avg_return = -np.inf
    rng = np.random.default_rng(args.seed)
    monitor = TrainingMonitor(smooth_window=50, plot_every=10, save_dir=os.path.join(args.ckpt_dir, "plots"))

    for ep in range(args.episodes):
        t_ep_start = time.time()
        obs_raw, info = env.reset(seed=args.seed + ep)
        
        mle = OnlineMLE(conc_fn=conc_fn, window_size=100, domain_min=env.DOMAIN_MIN, domain_max=env.DOMAIN_MAX, alpha=args.alpha, seed=args.seed + ep)
        emgr = EMGRTracker(conc_fn=conc_fn, epsilon=2.0, decay=0.9995)
        planner = EMGRPlanner(conc_fn=conc_fn, domain_min=env.DOMAIN_MIN, domain_max=env.DOMAIN_MAX, z_min=env.DRONE_Z_MIN, z_max=env.DRONE_Z_MAX, v_max=args.v_max, dt=env.DT, decay=0.9995)
        planner.set_shared_gramian(emgr)

        mle.reset(); emgr.reset(); planner.reset(); perimeter.reset(); levy.reset()
        if viz is not None: viz.on_episode_start(ep)

        trail = [env.p.copy()]
        dist_to_source_history = []
        phase_history = []

        plume_detected = False

        ep_return = 0.0
        ep_len = 0
        phase_counts = {0: 0, 1: 0, 2: 0}
        last_losses = {}
        last_mle_pos = np.array([-999.0, -999.0, -999.0])

        # Temporal memory / casting state
        void_steps = 0
        delta_log_det_buffer = deque(maxlen=100)

        # Per-episode reward component accumulators (for TrainingMonitor)
        ep_r_info = 0.0
        ep_r_cast = 0.0
        ep_r_prox = 0.0
        ep_delta_log_det_raw: list = []   # raw values before clipping — guardrail monitor

        # Proximity shaping weight — anneal to 0 at 50% of training
        prox_weight = float(np.clip(1.0 - 2.0 * ep / args.episodes, 0.0, 1.0)) * 0.2

        SPATIAL_SPARSITY = 1.0
        DETECTION_THRESHOLD = env.CONC_NOISE_FLOOR

        # =====================================================================
        # PRE-ROLLOUT
        # =====================================================================
        pre_rollout_max = 2000
        for _ in range(pre_rollout_max):
            c_signal = max(env._y_sensor - env.BIAS, 0.0)
            has_signal = c_signal > DETECTION_THRESHOLD

            if has_signal:
                plume_detected = True
                if np.linalg.norm(env.p - last_mle_pos) >= SPATIAL_SPARSITY:
                    mle.push(env.p, env._y_sensor, env.w)
                    last_mle_pos = env.p.copy()
                planner.push_measurement(env.p, c_signal)

            theta_hat = mle.update()

            if not perimeter.completed:
                u = perimeter.get_action(env.p)
            else:
                u = levy.sample_action(env.p, levy_bounds_min, levy_bounds_max, env.w)

            min_obs_dist = env.nearest_obstacle_distance(env.p)
            if min_obs_dist <= 10.0:
                u, _, _ = safety.filter_action(u, env.p, env.obstacles)
                if min_obs_dist < 5.0:
                    u = u * max(0.1, min_obs_dist / 5.0)

            env.step(u.astype(np.float32))
            trail.append(env.p.copy())
            _ = emgr.step(env.p, theta_hat)

            if plume_detected and mle.is_active:
                break

        env.step_count = 0

        # Crosswind re-acquisition searcher (used when void_steps crosses threshold)
        crosswind_searcher = CrosswindSearch(
            v_max=args.v_max, leg_steps=60, upwind_bias=0.20, z_target=10.0
        )

        # =====================================================================
        # TRAINING LOOP
        # =====================================================================
        for step in range(args.max_steps):
            c_signal = max(env._y_sensor - env.BIAS, 0.0)
            has_signal = c_signal > DETECTION_THRESHOLD

            x_det = np.clip((c_signal - env.CONC_NOISE_FLOOR) / env.DETECT_TEMPERATURE, -20.0, 20.0)
            c_det_current = float(1.0 / (1.0 + np.exp(-x_det)))

            # Temporal memory: void_steps counts consecutive steps without signal
            if has_signal:
                plume_detected = True
                void_steps = 0
            else:
                void_steps += 1

            if has_signal and np.linalg.norm(env.p - last_mle_pos) >= SPATIAL_SPARSITY:
                mle.push(env.p, env._y_sensor, env.w)
                last_mle_pos = env.p.copy()
            if has_signal:
                planner.push_measurement(env.p, c_signal)

            theta_hat = mle.update()

            # Gramian state BEFORE this step (for obs and delta computation)
            log_det_before = emgr.get_log_det_cum()
            renyi_entropy_current = emgr.get_renyi_entropy()

            # EMGR planner always runs — its direction becomes an observation feature
            # When void_steps > threshold, override with crosswind search direction
            REACQUIRE_THRESH = 150
            if void_steps >= REACQUIRE_THRESH:
                v_emgr = crosswind_searcher.get_action(
                    env.p, env.w, env.DOMAIN_MIN, env.DOMAIN_MAX
                )
                phase_history.append(0); phase_counts[0] += 1
            else:
                planner.step(env.p, theta_hat)
                v_emgr = planner.get_action(
                    env.p, theta_hat, env.obstacles, mle_stability=mle.stability_score
                )
                phase_history.append(2); phase_counts[2] += 1

            obs_15d = build_obs_15d(
                env, mle, emgr, v_emgr, void_steps, renyi_entropy_current,
                v_max=args.v_max,
            )

            is_post_warmup = agent._total_steps >= agent.cfg.warmup_steps

            if is_post_warmup and not args.baseline:
                raw_action = agent.select_action(obs_15d)
                u_proposed = agent.decode_action(raw_action)
            else:
                # Warmup / baseline: execute EMGR; store normalised EMGR as action
                # for consistent replay buffer data (action ≡ what was executed)
                raw_action = np.clip(v_emgr / args.v_max, -1.0, 1.0).astype(np.float32)
                u_proposed = v_emgr.astype(np.float32)

            min_obs_dist = env.nearest_obstacle_distance(env.p)
            if min_obs_dist > 10.0:
                u_safe = u_proposed
            else:
                u_safe, _, cbf_feasible = safety.filter_action(u_proposed, env.p, env.obstacles)
                if not cbf_feasible:
                    u_safe = u_safe * max(0.0, (min_obs_dist - 1.0) / 3.0)
                if min_obs_dist < 5.0:
                    u_safe = u_safe * max(0.1, min_obs_dist / 5.0)

            # =================================================================
            # T_CONV: simplified — uncertainty collapsed + physically in plume
            # =================================================================
            has_enough_data = len(mle._positions) >= 50
            in_dense_plume = c_signal > (env.CONC_NOISE_FLOOR * 10.0)
            log_det_cum = emgr.get_log_det_cum()
            emgr_converged = (
                renyi_entropy_current < 10.0
                and c_det_current > 0.5
                and is_post_warmup
                and has_enough_data
                and log_det_cum >= -35.0
                and in_dense_plume
            )

            terminated = emgr_converged

            # Step dynamics
            p_prev = env.p.copy()
            _, _, _, truncated, info = env.step(u_safe)
            trail.append(env.p.copy())

            is_crash = info.get("in_collision", False)
            is_oob = truncated and not (step == args.max_steps - 1)
            if is_oob:
                is_crash = True

            dist_to_source = float(np.linalg.norm(env.p - env.theta))
            dist_to_source_history.append(dist_to_source)

            # Accumulate Gramian at the NEW position → gives reward for moving there
            emgr.step(env.p, theta_hat)
            log_det_after = emgr.get_log_det_cum()
            delta_log_det = log_det_after - log_det_before
            delta_log_det_buffer.append(delta_log_det)

            # Info-gain plateau: mean gain < threshold over full 100-step buffer
            info_gain_plateau = (
                len(delta_log_det_buffer) >= 100
                and float(np.mean(delta_log_det_buffer)) < 1e-4
                and step > 200
            )

            is_timeout = (step == args.max_steps - 1) and not terminated and not is_crash

            reward, _rc = compute_infogain_reward(
                delta_log_det=delta_log_det,
                c_detected=c_det_current,
                c_signal=c_signal,
                wind=env.w,
                p_now=env.p,
                p_prev=p_prev,
                void_steps=void_steps,
                is_crash=is_crash,
                is_timeout=is_timeout,
                is_converged=emgr_converged,
                dist_to_true=dist_to_source,
                info_gain_plateau=info_gain_plateau,
                prox_weight=prox_weight,
                domain_max=env.DOMAIN_MAX,
                domain_min=env.DOMAIN_MIN,
                return_components=True,
            )
            ep_r_info += _rc["r_info"]
            ep_r_cast += _rc["r_cast"]
            ep_r_prox += _rc["r_prox"]
            ep_delta_log_det_raw.append(delta_log_det)

            # Build next-state observation — mirror the exact v_emgr selection
            # logic so the emgr_hint feature in next_obs is consistent with
            # what the agent will actually see at the start of the next step.
            renyi_entropy_next = emgr.get_renyi_entropy()
            void_steps_next = 0 if (max(env._y_sensor - env.BIAS, 0.0) > DETECTION_THRESHOLD) else void_steps + 1
            if void_steps_next >= REACQUIRE_THRESH:
                v_emgr_next = crosswind_searcher.get_action(
                    env.p, env.w, env.DOMAIN_MIN, env.DOMAIN_MAX
                )
            else:
                v_emgr_next = planner.get_action(
                    env.p, theta_hat, env.obstacles, mle_stability=mle.stability_score
                )
            next_obs_15d = build_obs_15d(
                env, mle, emgr, v_emgr_next, void_steps_next, renyi_entropy_next,
                v_max=args.v_max,
            )

            agent.store_transition(obs_15d, raw_action, reward, next_obs_15d, float(terminated or is_crash))

            for _ in range(sac_cfg.updates_per_step):
                losses = agent.update()
                if losses: last_losses = losses

            ep_return += reward
            total_sac_steps += 1
            ep_len += 1

            if viz is not None and not viz.is_closed():
                viz_info = dict(info)
                viz_info["theta_hat"] = mle.theta_hat
                viz_info["dist_to_source"] = dist_to_source
                viz.on_step(step, ep, ep_return, viz_info)

            if (step + 1) % 200 == 0:
                phase_str = {0: "CROSSWIND", 2: "EMGR"}.get(phase_history[-1], "???")
                print(
                    f" Ep {ep+1} | step {step+1:4d} | {phase_str:9s} | "
                    f"dist={dist_to_source:6.1f} void={void_steps:3d} "
                    f"H_renyi={renyi_entropy_current:.1f} dlogdet={delta_log_det:.3f} "
                    f"plateau={'Y' if info_gain_plateau else 'N'}",
                    flush=True,
                )

            if terminated or truncated or is_crash: break

        final_dist = float(np.linalg.norm(env.p - env.theta))
        ep_returns.append(ep_return)
        ep_lengths.append(ep_len)
        ep_dists.append(final_dist)
        avg_ret = np.mean(ep_returns)

        print(f"Ep {ep+1:4d} | R={ep_return:8.2f} avg100={avg_ret:8.2f} | len={ep_len:4d} dist={final_dist:6.1f} | t={time.time() - t_ep_start:.1f}s", flush=True)

        save_episode_snapshot(trail, env, ep, ep_return, ep_len, final_dist, os.path.join(args.ckpt_dir, "plots", "trajectories"), mle.theta_hat, None, dist_to_source_history, phase_history)

        last_losses["r_info_sum"] = ep_r_info
        last_losses["r_cast_sum"] = ep_r_cast
        last_losses["r_prox_mean"] = ep_r_prox / max(ep_len, 1)
        last_losses["delta_log_det_mean"] = float(np.mean(ep_delta_log_det_raw)) if ep_delta_log_det_raw else 0.0
        last_losses["delta_log_det_max"] = float(np.max(ep_delta_log_det_raw)) if ep_delta_log_det_raw else 0.0
        monitor.log_episode(ep_return, ep_len, final_dist, last_losses, phase_counts)
        monitor.update_plot()

        if avg_ret > best_avg_return:
            best_avg_return = avg_ret
            agent.save(os.path.join(args.ckpt_dir, "meta_sac_best.pt"))
        
        if (ep + 1) % 50 == 0:
            agent.save(os.path.join(args.ckpt_dir, "meta_sac_latest.pt"))

    agent.save(os.path.join(args.ckpt_dir, "meta_sac_final.pt"))
    monitor.save(); print(f"\nTraining complete. Best avg return: {best_avg_return:.2f}"); env.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stability", type=str, default="D")
    parser.add_argument("--mobile", action="store_true", default=False)
    parser.add_argument("--alpha", type=float, default=0.0)
    parser.add_argument("--warmup", type=int, default=5000)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints")
    parser.add_argument("--viz", action="store_true", default=False)
    parser.add_argument("--viz-every", type=int, default=5)
    parser.add_argument("--v-max", type=float, default=6.0)
    parser.add_argument("--lambda-thresh", type=float, default=1e-12)
    parser.add_argument("--baseline", action="store_true", default=False,
                        help="Vanilla EMGR planner baseline (bypass SAC blend)")
    args = parser.parse_args()
    train(args)