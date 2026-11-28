"""
emgr_planner.py — 3D EMGR Path Planner and Wind-Aware Search.

Extends the 2D EMGR source-seeking algorithm (Giri et al., 2025) to 3D
with wind-dependent concentration models.

Usage (Phase 1 — pure math, no RL):
    Phase 0: CrosswindSearch provides velocity until plume is detected
    Phase 1: EMGRPlanner provides velocity toward max information gain
"""

import numpy as np
from typing import Callable, Optional


# ─── 3D EMGR Path Planner ────────────────────────────────────────────────────

class EMGRPlanner:
    """3D EMGR-based path planner for source seeking.

    Evaluates candidate positions on a Fibonacci sphere around the drone.
    Selects the direction that maximizes observability Gramian growth.

    Selection logic (from Giri et al. Algorithm 1, extended to 3D):
        1. Filter candidates where sigma_min^{-1} < 1/tol
        2. Among filtered: pick min(sigma_min^{-1} * (-dy))
        3. If none pass: pick max(-log(det(W_candidate)) * dy)
    """

    def __init__(
        self,
        conc_fn: Callable,
        domain_min: np.ndarray,
        domain_max: np.ndarray,
        z_min: float,
        z_max: float,
        v_max: float = 8.0,
        dt: float = 0.1,
        n_candidates: int = 42,
        epsilon: float = 0.01,
        decay: float = 0.9995,
        tol: float = 1e-15,
    ):
        self.conc_fn = conc_fn
        self.domain_min = domain_min
        self.domain_max = domain_max
        self.z_min = z_min
        self.z_max = z_max
        self.v_max = v_max
        self.dt = dt
        self.epsilon = epsilon
        self.decay = decay
        self.tol = tol

        self.W = np.zeros((3, 3))
        self._last_W_local = np.zeros((3, 3))
        self._external_W = None  # shared reference to EMGRTracker.W
        self._directions = self._fibonacci_sphere(n_candidates)
        # Measurement buffer for concentration gradient estimation
        self._meas_buffer: list = []   # [(pos_copy, conc_float), ...]
        self._meas_maxlen = 50

    def set_shared_gramian(self, tracker):
        """Link to EMGRTracker so planner uses the same W (no drift)."""
        self._external_W = tracker

    @property
    def _W(self) -> np.ndarray:
        """Current Gramian — from shared tracker if linked, else local."""
        if self._external_W is not None:
            return self._external_W.W
        return self.W

    def get_action(
        self,
        pos: np.ndarray,
        theta_hat: np.ndarray,
        obstacles: Optional[list] = None,
        **kwargs,
    ) -> np.ndarray:
        """Return velocity toward the most informative candidate direction."""
        step_radius = self.v_max * self.dt
        candidates = pos + step_radius * self._directions  # (N, 3)

        # Filter: domain bounds + altitude
        valid = (
            np.all(candidates >= self.domain_min, axis=1)
            & np.all(candidates <= self.domain_max, axis=1)
            & (candidates[:, 2] >= self.z_min)
            & (candidates[:, 2] <= self.z_max)
        )

        # Filter: obstacle clearance
        if obstacles:
            for j in range(len(candidates)):
                if not valid[j]:
                    continue
                for obs in obstacles:
                    if obs.distance(candidates[j]) < 4.0:
                        valid[j] = False
                        break

        valid_idx = np.where(valid)[0]
        if len(valid_idx) == 0:
            return np.zeros(3, dtype=np.float32)

        cands = candidates[valid_idx]
        N = len(cands)

        # Batched Gramian computation — perturb SENSOR positions (like MATLAB)
        eps = self.epsilon
        phi = np.zeros((N, 3))
        for i in range(3):
            e_i = np.zeros(3)
            e_i[i] = eps
            c_plus = self._batch_conc(cands + e_i, theta_hat)
            c_minus = self._batch_conc(cands - e_i, theta_hat)
            phi[:, i] = c_plus - c_minus

        # Use last step's Gramian only (1-step memory, like MATLAB)
        if self._external_W is not None:
            W_last = self._external_W.last_W_local
        else:
            W_last = self._last_W_local
        W_local = (1.0 / (4.0 * eps * eps)) * np.einsum("ni,nj->nij", phi, phi)
        W_total = W_last[np.newaxis] + W_local  # (N, 3, 3)

        # Check if ANY candidate has informative phi (non-trivial sensitivity)
        phi_norms = np.linalg.norm(phi, axis=1)
        has_any_signal = np.max(phi_norms) > 1e-10

        # ─── Lost fallback: follow measured concentration gradient ───
        if not has_any_signal:
            conc_grad = self._estimate_conc_gradient(pos)
            if conc_grad is not None and np.linalg.norm(conc_grad) > 1e-8:
                direction = conc_grad / np.linalg.norm(conc_grad)
            else:
                # No gradient info either — fall back to theta_hat as last resort
                direction = theta_hat - pos
                dist = np.linalg.norm(direction)
                if dist < 1e-6:
                    return np.zeros(3, dtype=np.float32)
                direction = direction / dist
            return (direction * self.v_max).astype(np.float32)

        # Score via eigenvalues (batched)
        eigvals = np.linalg.eigvalsh(W_total)  # (N, 3) sorted ascending
        sigma_min = np.maximum(eigvals[:, 0], 1e-20)
        sigma_min_inv = 1.0 / sigma_min

        # ─── dy from MEASURED concentration gradient (not model-predicted) ───
        # This avoids chasing a stuck/wrong theta_hat
        conc_grad = self._estimate_conc_gradient(pos)
        if conc_grad is not None and np.linalg.norm(conc_grad) > 1e-8:
            # Directional derivative: how much concentration increases toward each candidate
            dy = (cands - pos) @ conc_grad
        else:
            # Not enough measurements yet — fall back to model-predicted
            c_here = self._batch_conc(pos.reshape(1, 3), theta_hat)
            c_cands = self._batch_conc(cands, theta_hat)
            dy = c_cands - c_here

        # ─── Selection (Algorithm 1 — clean 2-branch) ───
        passed = sigma_min_inv < (1.0 / self.tol)

        if np.any(passed):
            passed_idx = np.where(passed)[0]
            scores = sigma_min_inv[passed_idx] * (-dy[passed_idx])
            best_j = passed_idx[np.argmin(scores)]
        else:
            # Fallback: -log(det(W)) * dy
            # Add a tiny epsilon identity matrix to prevent det=0 (-inf log explosions)
            I_eps = np.eye(3) * 1e-8
            log_dets = np.array([np.linalg.slogdet(W_total[j] + I_eps)[1] for j in range(N)])
            
            # Clip just in case to prevent any rogue infs from multiplying into NaNs
            log_dets = np.clip(log_dets, -1e6, 1e6) 
            
            scores = -log_dets * dy
            best_j = np.argmax(scores)

        direction = cands[best_j] - pos
        dist = np.linalg.norm(direction)
        if dist < 1e-6:
            return np.zeros(3, dtype=np.float32)
        return ((direction / dist) * self.v_max).astype(np.float32)

    def push_measurement(self, pos: np.ndarray, conc: float):
        """Record an actual sensor reading for concentration gradient estimation."""
        self._meas_buffer.append((pos.copy(), float(conc)))
        if len(self._meas_buffer) > self._meas_maxlen:
            self._meas_buffer.pop(0)

    def step(self, pos: np.ndarray, theta_hat: np.ndarray):
        """Update last local Gramian after visiting position `pos`.
        Overwrites (not accumulates) to match MATLAB 1-step memory.
        Skipped when using shared Gramian (tracker handles it).
        """
        if self._external_W is not None:
            return  # tracker already handled
        eps = self.epsilon
        phi = np.zeros(3)
        for i in range(3):
            e_i = np.zeros(3)
            e_i[i] = eps
            c_plus = float(self.conc_fn(pos + e_i, theta_hat))
            c_minus = float(self.conc_fn(pos - e_i, theta_hat))
            phi[i] = c_plus - c_minus
        W_local = (1.0 / (4.0 * eps * eps)) * np.outer(phi, phi)
        self._last_W_local = W_local  # overwrite, not accumulate (like MATLAB)

    def get_trace(self) -> float:
        return float(np.trace(self._W))

    def get_unobs_index(self) -> float:
        eigvals = np.linalg.eigvalsh(self._W)
        return 1.0 / max(eigvals[0], 1e-20)

    def reset(self):
        self.W = np.zeros((3, 3))
        self._last_W_local = np.zeros((3, 3))
        self._meas_buffer = []
        # Note: _external_W reference is preserved across reset

    def get_concentration_gradient(self, pos: np.ndarray) -> Optional[np.ndarray]:
        """Public wrapper: measured concentration gradient at pos, or None if insufficient data."""
        return self._estimate_conc_gradient(pos)

    def _estimate_conc_gradient(self, pos: np.ndarray) -> Optional[np.ndarray]:
        """Estimate 3D concentration gradient from recent sensor measurements.

        Fits c ≈ c0 + grad^T (x - pos) via least squares on the measurement buffer.
        Returns the 3D gradient vector, or None if insufficient data.
        """
        if len(self._meas_buffer) < 4:
            return None

        recent = self._meas_buffer[-30:]
        positions = np.array([m[0] for m in recent])
        concentrations = np.array([m[1] for m in recent])

        dp = positions - pos  # (M, 3)
        # Fit: c ≈ c0 + grad^T * dp
        A = np.column_stack([dp, np.ones(len(dp))])
        try:
            x, _, _, _ = np.linalg.lstsq(A, concentrations, rcond=None)
            return x[:3]  # 3D gradient (concentration / metre)
        except np.linalg.LinAlgError:
            return None

    def _batch_conc(self, sensor_batch: np.ndarray, source: np.ndarray) -> np.ndarray:
        result = self.conc_fn(sensor_batch, source)
        if np.isscalar(result):
            return np.array([result])
        return np.asarray(result)

    @staticmethod
    def _fibonacci_sphere(n: int) -> np.ndarray:
        golden_ratio = (1 + np.sqrt(5)) / 2
        directions = np.zeros((n, 3))
        for i in range(n):
            theta = np.arccos(1 - 2 * (i + 0.5) / n)
            phi = 2 * np.pi * i / golden_ratio
            directions[i] = [
                np.sin(theta) * np.cos(phi),
                np.sin(theta) * np.sin(phi),
                np.cos(theta),
            ]
        return directions


# ─── Wind-Aware Crosswind Search ─────────────────────────────────────────────

class CrosswindSearch:
    """Crosswind casting pattern for plume search (Phase 0).

    Flies perpendicular to the wind with slight upwind bias,
    alternating left/right legs — standard atmospheric plume search.
    """

    def __init__(
        self,
        v_max: float = 8.0,
        leg_steps: int = 80,
        upwind_bias: float = 0.15,
        z_target: float = 10.0,
    ):
        self.v_max = v_max
        self.leg_steps = leg_steps
        self.upwind_bias = upwind_bias
        self.z_target = z_target
        self._cast_left = True
        self._steps_in_leg = 0

    def get_action(
        self,
        pos: np.ndarray,
        wind: np.ndarray,
        domain_min: np.ndarray,
        domain_max: np.ndarray,
    ) -> np.ndarray:
        w_horiz = wind[:2]
        w_speed = np.linalg.norm(w_horiz)

        if w_speed < 0.3:
            center = (domain_min[:2] + domain_max[:2]) / 2.0
            angle = np.arctan2(pos[1] - center[1], pos[0] - center[0]) + 0.3
            direction = np.array([np.cos(angle), np.sin(angle), 0.0])
        else:
            upwind = np.zeros(3)
            upwind[:2] = -w_horiz / w_speed
            crosswind = np.zeros(3)
            crosswind[0], crosswind[1] = -upwind[1], upwind[0]
            cast_sign = 1.0 if self._cast_left else -1.0
            direction = (
                self.upwind_bias * upwind
                + (1.0 - self.upwind_bias) * cast_sign * crosswind
            )

        z_error = self.z_target - pos[2]
        direction[2] = np.clip(z_error * 0.5, -0.3, 0.3)

        margin = 15.0
        for i in range(2):
            if pos[i] < domain_min[i] + margin:
                direction[i] = max(direction[i], 0.5)
            elif pos[i] > domain_max[i] - margin:
                direction[i] = min(direction[i], -0.5)

        d_norm = np.linalg.norm(direction)
        if d_norm > 1e-6:
            direction /= d_norm

        self._steps_in_leg += 1
        if self._steps_in_leg >= self.leg_steps:
            self._cast_left = not self._cast_left
            self._steps_in_leg = 0

        return (direction * self.v_max).astype(np.float32)

    def reset(self):
        self._cast_left = True
        self._steps_in_leg = 0


import scipy.stats

# ─── Particle Filter Estimator (MLE Correction Layer) ─────────────────────────

class ParticleFilterEstimator:
    """
    Lightweight Particle Filter to run alongside MLE.
    Maintains hypothesis diversity to prevent the system from getting stuck.
    """
    def __init__(
        self,
        conc_fn: Callable,
        domain_min: np.ndarray,
        domain_max: np.ndarray,
        z_min: float,
        z_max: float,
        n_particles: int = 500,
        noise_std: float = 1e-4, # expected noise in concentration readings
    ):
        self.conc_fn = conc_fn
        self.domain_min = np.copy(domain_min)
        self.domain_max = np.copy(domain_max)
        self.domain_min[2] = z_min
        self.domain_max[2] = z_max
        
        self.N = n_particles
        self.noise_std = noise_std
        
        # Initialize particles uniformly across domain
        self.particles = np.random.uniform(
            low=self.domain_min, 
            high=self.domain_max, 
            size=(self.N, 3)
        )
        self.weights = np.ones(self.N) / self.N
        self.is_active = False

    def push_measurement(self, pos: np.ndarray, conc_obs: float, wind: np.ndarray):
        """Update particle weights based on the likelihood of the observation."""
        self.is_active = True
        
        # Predicted concentration for each particle hypothesis
        c_preds = self.conc_fn(pos, self.particles, wind)
        
        # Compute likelihood assuming Gaussian noise on the sensor reading
        # Adding a small constant to prevent 0 likelihoods
        likelihoods = scipy.stats.norm.pdf(conc_obs, loc=c_preds, scale=self.noise_std) + 1e-300
        
        # Update and normalize weights
        self.weights *= likelihoods
        weight_sum = np.sum(self.weights)
        if weight_sum == 0 or np.isnan(weight_sum):
            # If all weights collapse, reinitialize uniformly (filter divergence)
            self.weights = np.ones(self.N) / self.N
        else:
            self.weights /= weight_sum
            
        # Resample if Effective Sample Size (ESS) is too low
        ess = 1.0 / np.sum(self.weights ** 2)
        if ess < self.N / 2.0:
            self._resample()
            
        # Add a tiny random walk to particles to maintain diversity (jitter)
        jitter = np.random.normal(0, 0.5, size=(self.N, 3))
        self.particles += jitter
        self.particles = np.clip(self.particles, self.domain_min, self.domain_max)

    def _resample(self):
        """Systematic resampling."""
        positions = (np.arange(self.N) + np.random.random()) / self.N
        indexes = np.zeros(self.N, dtype=int)
        cumulative_sum = np.cumsum(self.weights)
        i, j = 0, 0
        while i < self.N:
            if positions[i] < cumulative_sum[j]:
                indexes[i] = j
                i += 1
            else:
                j += 1
        self.particles = self.particles[indexes]
        self.weights = np.ones(self.N) / self.N

    def get_estimate(self) -> np.ndarray:
        """Return the weighted mean of the particles."""
        return np.average(self.particles, weights=self.weights, axis=0)
        
    def get_covariance(self) -> np.ndarray:
        """Calculate weighted covariance matrix."""
        mean = self.get_estimate()
        diff = self.particles - mean
        cov = np.cov(diff.T, aweights=self.weights)
        return cov

    def get_entropy(self) -> float:
        """Compute Shannon entropy of the particle weights as a trust/convergence signal."""
        # Add eps to prevent log(0)
        eps = 1e-15
        return float(-np.sum(self.weights * np.log(self.weights + eps)))