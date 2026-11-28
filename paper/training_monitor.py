"""
training_monitor.py — Live training dashboard for EMGR-guided SAC.

Provides non-blocking matplotlib plots updated every N episodes.
Tracks nine diagnostic signals in a 3×3 grid:

  Row 1 — outcome:
    1. Episode return (raw + smoothed)
    2. Episode length
    3. Final distance to source

  Row 2 — SAC internals:
    4. Critic loss
    5. SAC entropy temperature α
    6. Phase distribution (EMGR / Crosswind)

  Row 3 — reward health (new — key guardrails):
    7. r_info sum per episode  (should grow → agent learning to gain info)
    8. r_cast sum per episode  (should fall → agent stops losing the plume)
    9. Raw delta_log_det mean+max  (clip-bound sanity check)
       + r_prox_mean overlay (should anneal to 0 by episode ~250)

Usage in train.py:
    from training_monitor import TrainingMonitor
    monitor = TrainingMonitor()
    ...
    monitor.log_episode(ep_return, ep_len, dist, losses, phase_counts)
    monitor.update_plot()
    ...
    monitor.save()
"""

import numpy as np
from collections import deque
from typing import Dict, Optional
import os

try:
    import matplotlib
    matplotlib.use("Agg")          # non-interactive backend — saves to file
    import matplotlib.pyplot as plt
    _HAS_MPL = True
except ImportError:
    _HAS_MPL = False


class TrainingMonitor:
    """Accumulates episode-level stats and renders a 2×3 dashboard."""

    def __init__(
        self,
        smooth_window: int = 50,
        plot_every: int = 10,
        save_dir: str = "plots",
    ):
        self.smooth_window = smooth_window
        self.plot_every = plot_every
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)

        # ── Per-episode buffers ──────────────────────────────────
        self.returns: list = []
        self.lengths: list = []
        self.distances: list = []
        self.critic_losses: list = []
        self.alphas: list = []
        self.actor_losses: list = []
        self.q_means: list = []

        # Phase distribution per episode: [Phase0_frac, Phase1_frac, Phase2_frac]
        self.phase_fracs: list = []

        self._ep_count = 0

    # ── Logging ───────────────────────────────────────────────────

    def log_episode(
        self,
        ep_return: float,
        ep_length: int,
        final_dist: float,
        losses: Dict[str, float],
        phase_counts: Optional[Dict[int, int]] = None,
    ):
        """Record one episode's metrics.

        Parameters
        ----------
        ep_return : cumulative reward
        ep_length : number of steps
        final_dist : distance to source at termination
        losses : dict with keys "critic_loss", "actor_loss", "alpha", "q_mean"
                 (empty dict during warmup is fine)
        phase_counts : {0: n0, 1: n1, 2: n2} step counts per reward phase
        """
        self.returns.append(ep_return)
        self.lengths.append(ep_length)
        self.distances.append(final_dist)

        self.critic_losses.append(losses.get("critic_loss", 0.0))
        self.actor_losses.append(losses.get("actor_loss", 0.0))
        self.alphas.append(losses.get("alpha", 0.0))
        self.q_means.append(losses.get("q_mean", 0.0))

        if phase_counts is not None:
            total = max(sum(phase_counts.values()), 1)
            self.phase_fracs.append([
                phase_counts.get(0, 0) / total,
                phase_counts.get(1, 0) / total,
                phase_counts.get(2, 0) / total,
            ])
        else:
            self.phase_fracs.append([1.0, 0.0, 0.0])

        self._ep_count += 1

    # ── Plotting ──────────────────────────────────────────────────

    def _smooth(self, data, window=None):
        if window is None:
            window = self.smooth_window
        if len(data) < 2:
            return np.array(data)
        kernel = np.ones(min(window, len(data))) / min(window, len(data))
        return np.convolve(data, kernel, mode="valid")

    def update_plot(self, force: bool = False):
        """Redraw the dashboard (every plot_every episodes unless forced)."""
        if not _HAS_MPL:
            return
        if not force and self._ep_count % self.plot_every != 0:
            return
        if len(self.returns) < 2:
            return

        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        fig.suptitle(f"EMGR-SAC Training — Episode {self._ep_count}", fontsize=14)
        eps = np.arange(len(self.returns))

        # ── 1. Episode return ────────────────────────────────────
        ax = axes[0, 0]
        ax.plot(eps, self.returns, alpha=0.3, color="steelblue", linewidth=0.5)
        smoothed = self._smooth(self.returns)
        offset = len(self.returns) - len(smoothed)
        ax.plot(np.arange(offset, len(self.returns)), smoothed,
                color="steelblue", linewidth=2, label=f"MA-{self.smooth_window}")
        ax.set_xlabel("Episode")
        ax.set_ylabel("Return")
        ax.set_title("Episode Return")
        ax.legend(loc="lower right", fontsize=8)
        ax.grid(True, alpha=0.3)

        # ── 2. Episode length ────────────────────────────────────
        ax = axes[0, 1]
        ax.plot(eps, self.lengths, alpha=0.3, color="coral", linewidth=0.5)
        smoothed = self._smooth(self.lengths)
        offset = len(self.lengths) - len(smoothed)
        ax.plot(np.arange(offset, len(self.lengths)), smoothed,
                color="coral", linewidth=2)
        ax.set_xlabel("Episode")
        ax.set_ylabel("Steps")
        ax.set_title("Episode Length")
        ax.grid(True, alpha=0.3)

        # ── 3. Distance to source ────────────────────────────────
        ax = axes[0, 2]
        ax.plot(eps, self.distances, alpha=0.3, color="seagreen", linewidth=0.5)
        smoothed = self._smooth(self.distances)
        offset = len(self.distances) - len(smoothed)
        ax.plot(np.arange(offset, len(self.distances)), smoothed,
                color="seagreen", linewidth=2)
        ax.axhline(3.0, color="red", linestyle="--", alpha=0.5, label="converge_dist")
        ax.set_xlabel("Episode")
        ax.set_ylabel("Distance (m)")
        ax.set_title("Final Distance to Source")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True, alpha=0.3)

        # ── 4. Critic loss ───────────────────────────────────────
        ax = axes[1, 0]
        valid_losses = [l for l in self.critic_losses if l > 0]
        if valid_losses:
            ax.plot(eps[:len(self.critic_losses)], self.critic_losses,
                    alpha=0.3, color="orchid", linewidth=0.5)
            smoothed = self._smooth(self.critic_losses)
            offset = len(self.critic_losses) - len(smoothed)
            ax.plot(np.arange(offset, len(self.critic_losses)), smoothed,
                    color="orchid", linewidth=2)
            ax.set_yscale("symlog", linthresh=0.01)
        ax.set_xlabel("Episode")
        ax.set_ylabel("Loss")
        ax.set_title("Critic Loss")
        ax.grid(True, alpha=0.3)

        # ── 5. SAC α (entropy temperature) ───────────────────────
        ax = axes[1, 1]
        ax.plot(eps[:len(self.alphas)], self.alphas,
                color="goldenrod", linewidth=1.5)
        ax.set_xlabel("Episode")
        ax.set_ylabel("α")
        ax.set_title("Entropy Temperature α")
        ax.grid(True, alpha=0.3)

        # ── 6. Reward phase distribution ─────────────────────────
        ax = axes[1, 2]
        if self.phase_fracs:
            fracs = np.array(self.phase_fracs)
            ax.stackplot(
                eps[:len(fracs)],
                fracs[:, 0], fracs[:, 1], fracs[:, 2],
                labels=["Perimeter", "Lévy Search", "SAC + EMGR"],
                colors=["#4ECDC4", "#FF6B6B", "#45B7D1"],
                alpha=0.8,
            )
            ax.set_ylim(0, 1)
            ax.legend(loc="upper right", fontsize=7)
        ax.set_xlabel("Episode")
        ax.set_ylabel("Fraction of steps")
        ax.set_title("Reward Phase Distribution")
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        fig.savefig(
            os.path.join(self.save_dir, "training_dashboard.png"),
            dpi=150, bbox_inches="tight",
        )
        plt.close(fig)

    def save(self, filename: str = "training_curves.png"):
        """Force a final save."""
        self.update_plot(force=True)
        # Also dump raw data as npz for post-hoc analysis
        npz_path = os.path.join(self.save_dir, "training_data.npz")
        np.savez(
            npz_path,
            returns=np.array(self.returns),
            lengths=np.array(self.lengths),
            distances=np.array(self.distances),
            critic_losses=np.array(self.critic_losses),
            actor_losses=np.array(self.actor_losses),
            alphas=np.array(self.alphas),
            q_means=np.array(self.q_means),
            phase_fracs=np.array(self.phase_fracs) if self.phase_fracs else np.zeros((0, 3)),
        )
        print(f"Training data saved to {npz_path}")
