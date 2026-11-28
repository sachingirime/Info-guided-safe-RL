import sys
import matplotlib
import argparse
import json
import numpy as np
import os

# ─── HIJACK MATPLOTLIB BACKEND ───────────────────────────────────────────────
if "--viz" in sys.argv:
    matplotlib.use("TkAgg")  
else:
    matplotlib.use("Agg") 

from gaussian_puff_env import GaussianPuffEnv
from emgr_reward import OnlineMLE
from train import make_conc_fn
from training_viz import TrainingViz
from safety_layer import RCBFSafetyLayer, RCBFConfig

# ─── Lawnmower Explorer with Collision Awareness ──────────────────────────────

class LawnmowerExplorer:
    """Generates a deterministic lawnmower sweep across the domain."""
    def __init__(self, domain_min, domain_max, v_max=8.0, z_flight=20.0, sweep_width=30.0):
        self.v_max = v_max
        self.z = z_flight
        self.waypoints = []
        
        # Start padding to avoid domain edges
        margin = 15.0
        x_current = domain_min[0] + margin
        y_min, y_max = domain_min[1] + margin, domain_max[1] - margin
        going_up = True
        
        while x_current <= domain_max[0] - margin:
            if going_up:
                self.waypoints.append(np.array([x_current, y_max, self.z]))
                self.waypoints.append(np.array([x_current + sweep_width, y_max, self.z]))
            else:
                self.waypoints.append(np.array([x_current, y_min, self.z]))
                self.waypoints.append(np.array([x_current + sweep_width, y_min, self.z]))
            
            x_current += sweep_width
            going_up = not going_up

        self.current_wp_idx = 0
        self.completed = False

    def get_action(self, pos):
        if self.completed or self.current_wp_idx >= len(self.waypoints):
            self.completed = True
            return np.zeros(3, dtype=np.float32)

        target = self.waypoints[self.current_wp_idx]
        dist_to_target = np.linalg.norm(target[:2] - pos[:2])
        
        # Waypoint reached?
        if dist_to_target < 4.0:
            self.current_wp_idx += 1
            if self.current_wp_idx >= len(self.waypoints):
                self.completed = True
                return np.zeros(3, dtype=np.float32)
            target = self.waypoints[self.current_wp_idx]

        direction = target - pos
        d_norm = np.linalg.norm(direction)
        if d_norm > 1e-6:
            direction /= d_norm
            
        return (direction * self.v_max).astype(np.float32)

# ─── Tuning Execution ────────────────────────────────────────────────────────

def tune_fractional_alpha(args):
    # Standard values to sweep. 0.0 is no memory (Markovian).
    alpha_test_values = [0.0,-0.1,-0.2,-0.3,-0.4,-0.5,-0.6,-0.7,-0.8,-0.9]
    episodes_per_test = args.eps_per_alpha
    max_steps = 800  # Longer steps to ensure full domain coverage

    # Initialize Safety Layer (RCBF)
    safety = RCBFSafetyLayer(RCBFConfig(
        gamma=1.0,
        d_max=10.0,
        safety_margin=3.0
    ))

    best_alpha = 0.0
    best_error = float('inf')
    alpha_results = {}

    print(f"\n{'='*60}")
    print(f"FRACTIONAL ALPHA TUNING: Starting Sweep ({episodes_per_test} eps each)")
    print(f"{'='*60}\n")

    for alpha in alpha_test_values:
        print(f"Testing alpha = {alpha}...", end=" ", flush=True)
        errors = []
        
        for ep in range(episodes_per_test):
            env = GaussianPuffEnv(seed=args.seed + ep, stability_class="D")
            env.reset(seed=args.seed + ep)
            
            conc_fn = make_conc_fn(env)
            mle = OnlineMLE(
                conc_fn=conc_fn,
                window_size=100,
                domain_min=env.DOMAIN_MIN,
                domain_max=env.DOMAIN_MAX,
                alpha=alpha,
                seed=args.seed + ep
            )
            
            # Fly at 20m to clear most obstacles while still sensing the plume
            lawnmower = LawnmowerExplorer(env.DOMAIN_MIN, env.DOMAIN_MAX, z_flight=20.0)
            
            viz = None
            if args.viz:
                viz = TrainingViz(env, update_every=args.viz_every, show_info_map=False)
                viz.on_episode_start(ep)

            # Stuck Detection Vars
            last_p = env.p.copy()
            stuck_counts = 0

            for step in range(max_steps):
                u_nominal = lawnmower.get_action(env.p)
                
                # Apply Safety Layer to the nominal Lawnmower action
                u_safe, _, _ = safety.filter_action(u_nominal, env.p, env.obstacles)
                env.step(u_safe)

                # STUCK DETECTION: If drone is wedged against an obstacle, skip waypoint
                dist_moved = np.linalg.norm(env.p - last_p)
                if dist_moved < 0.1:
                    stuck_counts += 1
                else:
                    stuck_counts = 0
                
                if stuck_counts > 15:
                    lawnmower.current_wp_idx += 1
                    stuck_counts = 0
                last_p = env.p.copy()

                # Process MLE data
                c_signal = max(env._y_sensor - env.BIAS, 0.0)
                if c_signal > env.CONC_NOISE_FLOOR:
                    mle.push(env.p, env._y_sensor, env.w)
                
                # Visualisation
                if viz:
                    viz.on_step(step, ep, 0.0, {"theta_hat": mle.theta_hat if mle.is_active else None})
                
                if lawnmower.completed:
                    break
            
            if viz: viz.close()

            # Record error if plume was found
            if mle.is_active:
                mle.update(force=True)
                err = np.linalg.norm(env.theta[:2] - mle.theta_hat[:2])
                errors.append(err)

        if errors:
            avg_err = np.mean(errors)
            print(f"DONE. Mean Error: {avg_err:.2f}m")
            alpha_results[alpha] = avg_err
            if avg_err < best_error:
                best_error = avg_err
                best_alpha = alpha
        else:
            print("FAILED (No gas data collected).")

    # ─── FINALIZATION ──────────────────────────────────────────────────────────

    print(f"\n{'='*60}")
    if alpha_results:
        print(f"SWEEP COMPLETE!")
        print(f"Best Alpha: {best_alpha}")
        print(f"Minimum Average Error: {best_error:.2f}m")
        
        # Save to JSON only once at the very end
        final_config = {
            "alpha": float(best_alpha),
            "mean_error": float(best_error),
            "all_results": {str(k): float(v) for k, v in alpha_results.items()}
        }
        with open("best_alpha.json", "w") as f:
            json.dump(final_config, f, indent=4)
        print("\nResults saved to 'best_alpha.json'.")
    else:
        print("Sweep failed to produce any valid estimates.")
    print(f"{'='*60}\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--viz", action="store_true", help="Enable 3D Live View")
    parser.add_argument("--viz-every", type=int, default=5)
    parser.add_argument("--eps-per-alpha", type=int, default=10, help="Episodes per alpha value")
    
    args = parser.parse_args()
    tune_fractional_alpha(args)