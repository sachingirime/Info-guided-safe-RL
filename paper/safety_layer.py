"""
safety_layer.py — Robust Control Barrier Function (RCBF) safety filter.

Solves a QP at each step to find the minimal correction u^S that keeps
the drone outside all obstacles:

    u* = u^RL + u^S

    min_{u^S, ε_s}  ½‖u^S‖² + l·ε_s
    s.t.  ∇h_i(p)ᵀ (u^RL + u^S) ≥ -γ h_i(p) + ‖∇h_i‖ d_max - ε_s
          for every obstacle
          ε_s ≥ 0

Optimized for Reinforcement Learning:
    Caches the OSQP workspace and hot-starts the solver via `solver.update()`.
    Forces a rigid sparsity pattern to prevent OSQP memory crashes during updates.
"""

import numpy as np
from dataclasses import dataclass
from typing import List, Tuple

try:
    import osqp
    from scipy import sparse
    _HAS_OSQP = True
except ImportError:
    _HAS_OSQP = False


@dataclass
class RCBFConfig:
    """RCBF safety layer hyperparameters."""
    gamma: float = 3.0         # discrete-time CBF needs γ/dt ≈ γ*10; 3.0 ≈ 0.3/dt
    d_max: float = 0.05        # disturbance bound ‖d(p)‖ ≤ d_max
    safety_margin: float = 3.5 # δ — keepout buffer; increased to cover 1m/step overshoot
    slack_penalty: float = 1e4 # l — penalty weight on slack variable ε_s


class RCBFSafetyLayer:
    """QP-based RCBF safety filter for multi-obstacle collision avoidance."""

    def __init__(self, cfg: RCBFConfig = RCBFConfig()):
        self.cfg = cfg
        self._solver = None
        self._last_n_obs = -1

    def filter_action(
        self,
        u_rl: np.ndarray,
        p: np.ndarray,
        obstacles: list,
    ) -> Tuple[np.ndarray, np.ndarray, bool]:
        """Project u^RL onto the safe set.

        Returns
        -------
        u_safe : (3,) safe action u* = u^RL + u^S
        u_correction : (3,) the correction u^S
        feasible : bool — True if QP was feasible (slack near zero)
        """
        if not obstacles:
            return u_rl.copy(), np.zeros(3), True

        # Build (h, grad_h) list from obstacle objects
        cbf_data = []
        for obs in obstacles:
            if isinstance(obs, tuple) and len(obs) == 2:
                cbf_data.append(obs)
            else:
                cbf_data.append((obs.h(p), obs.grad_h(p)))

        if not _HAS_OSQP:
            return self._fallback_filter(u_rl, cbf_data)

        cfg = self.cfg
        N = len(cbf_data)

        # ---------------------------------------------------------
        # 1. Construct matrices with a RIGID sparsity pattern
        # ---------------------------------------------------------
        # We enforce exactly (N + 1) * 4 non-zero elements so scipy.sparse
        # never drops a zero and breaks the OSQP memory map.
        A_dense = np.zeros((N + 1, 4))
        l_vec = np.zeros(N + 1)
        u_vec = np.full(N + 1, np.inf)

        for i, (h_i, grad_h_i) in enumerate(cbf_data):
            grad_norm = np.linalg.norm(grad_h_i)

            # Prevent exact 0.0s from destroying the CSC sparsity pattern
            g_safe = np.where(grad_h_i == 0.0, 1e-20, grad_h_i)

            if grad_norm < 1e-8:
                # Degenerate gradient: move constraint out of the way (-inf)
                rhs = -np.inf
            else:
                h_eff = h_i - cfg.safety_margin
                rhs = -cfg.gamma * h_eff + grad_norm * cfg.d_max - np.dot(g_safe, u_rl)

            A_dense[i, :3] = g_safe
            A_dense[i, 3] = 1.0    # Slack variable coefficient
            l_vec[i] = rhs

        # Slack non-negativity: ε_s >= 0
        A_dense[N, :3] = 1e-20     # Microscopic dummy values to lock sparsity
        A_dense[N, 3] = 1.0
        l_vec[N] = 0.0

        A_csc = sparse.csc_matrix(A_dense)

        # ---------------------------------------------------------
        # 2. Setup or Update the OSQP Solver
        # ---------------------------------------------------------
        if self._solver is None or self._last_n_obs != N:
            # Setup from scratch (only happens on first step or if obstacle count changes)
            P = sparse.diags([1.0, 1.0, 1.0, 0.0], format="csc")
            q = np.array([0.0, 0.0, 0.0, cfg.slack_penalty])
            
            self._solver = osqp.OSQP()
            self._solver.setup(
                P, q, A_csc, l_vec, u_vec,
                warm_start=True,
                verbose=False,
                eps_abs=1e-4,  # Slightly relaxed tolerances for RL speed
                eps_rel=1e-4,
                max_iter=200,
                polish=False,  # Polish is slow and usually unnecessary for this QP
            )
            self._last_n_obs = N
        else:
            # Lightning-fast hot update
            self._solver.update(Ax=A_csc.data, l=l_vec, u=u_vec)

        # ---------------------------------------------------------
        # 3. Solve
        # ---------------------------------------------------------
        result = self._solver.solve()

        if result.info.status in ("solved", "solved_inaccurate"):
            u_S = result.x[:3]
            slack = result.x[3]
            feasible = slack < 0.1
            return u_rl + u_S, u_S, feasible
        else:
            return self._fallback_filter(u_rl, cbf_data)

    def _fallback_filter(
        self,
        u_rl: np.ndarray,
        cbf_data: List[Tuple[float, np.ndarray]],
    ) -> Tuple[np.ndarray, np.ndarray, bool]:
        """Simple gradient-based safety fallback if OSQP fails/is missing."""
        cfg = self.cfg
        u = u_rl.copy()

        for h_i, grad_h_i in cbf_data:
            grad_norm = np.linalg.norm(grad_h_i)
            if grad_norm < 1e-8:
                continue

            h_eff = h_i - cfg.safety_margin
            lhs = np.dot(grad_h_i, u)
            rhs = -cfg.gamma * h_eff + grad_norm * cfg.d_max
            
            if lhs < rhs:
                deficit = rhs - lhs
                u = u + (deficit / np.dot(grad_h_i, grad_h_i)) * grad_h_i

        u_S = u - u_rl
        return u, u_S, True