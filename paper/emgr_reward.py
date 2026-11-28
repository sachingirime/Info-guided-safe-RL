"""
emgr_reward.py — Domain Knowledge Estimators and Reward Function.

Contains:
    - OnlineMLE: Estimates source location from sensor history.
    - EMGRTracker: Computes observability/uncertainty metrics.
    - compute_sources_agent_reward: Ground-truth Euclidean reward.
    - compute_concentration_agent_reward: Ground-truth L1 Map error reward.
"""

import numpy as np
from scipy.optimize import minimize
from typing import Optional, Callable


# ─── Fractional Order Calculus Helpers ────────────────────────────────────────

def get_fractional_weights(alpha: float, n: int) -> np.ndarray:
    """Generates normalized Grünwald-Letnikov fractional weights."""
    if alpha == 0.0:
        weights = np.zeros(n, dtype=np.float32)
        weights[0] = 1.0
        return weights

    weights = np.zeros(n, dtype=np.float32)
    weights[0] = 1.0
    for j in range(1, n):
        weights[j] = weights[j-1] * (1.0 - (alpha + 1.0) / j)
    
    return weights / np.sum(weights)

def apply_fractional_wind_filter(winds: np.ndarray, alpha: float) -> np.ndarray:
    """Applies a causal fractional convolution to the wind history."""
    if alpha == 0.0:
        return winds.copy()

    n = winds.shape[0]
    w_gl = get_fractional_weights(alpha, n)
    
    filtered_winds = np.zeros_like(winds)
    for i in range(2): 
        filtered_winds[:, i] = np.convolve(winds[:, i], w_gl, mode='full')[:n]
        
    if winds.shape[1] == 3:
        filtered_winds[:, 2] = np.convolve(winds[:, 2], w_gl, mode='full')[:n]
        
    return filtered_winds


# ─── MLE Source Estimator ─────────────────────────────────────────────────────

class OnlineMLE:
    """Sliding-window Maximum Likelihood Estimator for the source location θ."""

    def __init__(
        self,
        conc_fn: Callable,
        window_size: int = 100,
        domain_min: np.ndarray = np.array([0.0, 0.0, 0.0]),
        domain_max: np.ndarray = np.array([256.0, 128.0, 128.0]),
        epsilon_mle: float = 1e-12,
        alpha: float = 0.0,  
        seed: int = 42,
    ):
        self.conc_fn = conc_fn
        self.N = window_size
        self.domain_min = domain_min
        self.domain_max = domain_max
        self.eps = epsilon_mle
        self.alpha = alpha

        self._seed = seed
        self._rng = np.random.default_rng(seed)

        self._positions: list = []   
        self._measurements: list = []  
        self._winds: list = []       

        self.theta_hat = (domain_min + domain_max) / 2.0
        self._update_counter = 0
        self._update_every = 3
        self._n_at_last_solve = 0

        # MLE stability tracking: ring buffer of recent theta_hat values
        self._theta_history: list = []
        self._theta_history_maxlen = 20

    @property
    def is_active(self) -> bool:
        """Check if the MLE has gathered enough data to output a valid estimate."""
        if len(self._measurements) < 5:
            return False
        pos_array = np.array(self._positions)
        spatial_spread = np.max(pos_array, axis=0) - np.min(pos_array, axis=0)
        return np.max(spatial_spread[:2]) >= 4.0

    @property
    def is_stable(self) -> bool:
        """True if theta_hat has been drifting < 2m over recent updates.
        Requires at least 40 measurements to prevent premature convergence.
        """
        if len(self._measurements) < 100 or len(self._theta_history) < 10:
            return False
        recent = np.array(self._theta_history[-10:])
        drift = np.max(np.linalg.norm(recent - recent[-1], axis=1))
        return drift < 2.0

    @property
    def stability_score(self) -> float:
        """0.0 = unstable/insufficient data, 1.0 = very stable estimate.
        Ramps up only after 20+ measurements to avoid chasing early bad estimates.
        """
        if len(self._theta_history) < 5:
            return 0.0
        # Ramp: 0 at <50 measurements, full at 100+
        meas_ramp = float(np.clip((len(self._measurements) - 50) / 50.0, 0.0, 1.0))
        if meas_ramp < 0.01:
            return 0.0
        recent = np.array(self._theta_history[-10:])
        drift = np.max(np.linalg.norm(recent - recent[-1], axis=1))
        return float(np.clip(1.0 - drift / 10.0, 0.0, 1.0)) * meas_ramp

    def push(self, p: np.ndarray, y: float, w: np.ndarray):
        """Record a new (position, measurement, wind) tuple."""
        self._positions.append(p.copy())
        self._measurements.append(y)
        self._winds.append(w.copy())
        if len(self._positions) > self.N:
            self._positions.pop(0)
            self._measurements.pop(0)
            self._winds.pop(0)

    def update(self, force: bool = False) -> np.ndarray:
        """Re-solve the MLE for θ. Returns theta_hat (3,)."""
        n = len(self._measurements)

        if n < 5:
            return self.theta_hat

        pos_array = np.array(self._positions)
        spatial_spread = np.max(pos_array, axis=0) - np.min(pos_array, axis=0)

        if np.max(spatial_spread[:2]) < 4.0:
            return self.theta_hat

        if not force and n == self._n_at_last_solve:
            return self.theta_hat

        self._update_counter += 1
        if not force and self._update_counter % self._update_every != 0:
            return self.theta_hat

        Y = np.array(self._measurements)  
        positions = pos_array  
        
        raw_winds = np.array(self._winds)
        fractional_winds = apply_fractional_wind_filter(raw_winds, self.alpha)

        centroid = np.mean(positions, axis=0)  

        def neg_projected_mle(theta_flat):
            """Negative projected MLE objective."""
            theta = theta_flat.reshape(3)
            
            a = self.conc_fn(positions, theta, wind_vectors=fractional_winds)

            if np.max(np.abs(a)) < 1e-10:
                return 1e-4 * np.sum((theta - centroid) ** 2)

            ones = np.ones(n)
            YTa = Y @ a
            uTY = ones @ Y     
            uTa = ones @ a     
            aTa = a @ a

            numer = (YTa - (1.0 / n) * uTY * uTa) ** 2
            denom = aTa - (1.0 / n) * uTa ** 2 + self.eps
            return -numer / denom  

        best_val = neg_projected_mle(self.theta_hat)
        best_theta = self.theta_hat.copy()

        starts = [self.theta_hat.copy()]
        for _ in range(3):
            starts.append(self._rng.uniform(self.domain_min, self.domain_max))

        bounds = list(zip(self.domain_min, self.domain_max))
        for x0 in starts:
            try:
                res = minimize(
                    neg_projected_mle, x0, method="L-BFGS-B",
                    bounds=bounds,
                    options={"maxiter": 30, "ftol": 1e-8},
                )
                if res.fun < best_val - 1e-6:
                    best_val = res.fun
                    best_theta = res.x.copy()
            except Exception:
                continue

        self.theta_hat = best_theta
        self._n_at_last_solve = n
        self._theta_history.append(self.theta_hat.copy())
        if len(self._theta_history) > self._theta_history_maxlen:
            self._theta_history.pop(0)
        return self.theta_hat

    def reset(self, theta_init: Optional[np.ndarray] = None):
        """Clear history and optionally set initial estimate."""
        self._positions.clear()
        self._measurements.clear()
        self._winds.clear()
        self._update_counter = 0
        self._n_at_last_solve = 0
        self._theta_history = []
        self._rng = np.random.default_rng(self._seed)
        if theta_init is not None:
            self.theta_hat = theta_init.copy()
        else:
            self.theta_hat = (self.domain_min + self.domain_max) / 2.0


# ─── EMGR Computation ────────────────────────────────────────────────────────

class EMGRTracker:
    """Tracks the accumulated Empirical Observability Gramian W_k.

    Two Gramians:
      W      — decayed (recency-weighted), used for reward delta
      W_cum  — non-decaying cumulative, used for T_conv convergence criterion
    """

    def __init__(
        self,
        conc_fn: Callable,
        epsilon: float = 2.0,
        epsilon_W: float = 1e-10,
        decay: float = 0.9995,
    ):
        self.conc_fn = conc_fn
        self.epsilon = epsilon
        self.epsilon_W = max(epsilon_W, 1e-6)
        self.decay = decay

        self.W = np.zeros((3, 3))
        self.W_cum = np.zeros((3, 3))
        self.last_W_local = np.zeros((3, 3))
        self._prev_zeta_inv = None

    def step(self, p: np.ndarray, theta_hat: np.ndarray) -> float:
        """Compute local Gramian, accumulate into both W and W_cum."""
        log_zeta_prev = np.log(self._zeta_inv())

        phi = np.zeros(3)
        eps = self.epsilon
        for i in range(3):
            e_i = np.zeros(3)
            e_i[i] = eps
            c_plus = self.conc_fn(p, theta_hat + e_i)
            c_minus = self.conc_fn(p, theta_hat - e_i)
            phi[i] = c_plus - c_minus

        W_local = (1.0 / (4.0 * eps * eps)) * np.outer(phi, phi)
        self.last_W_local = W_local
        self.W = self.decay * self.W + W_local
        self.W_cum += W_local

        log_zeta_now = np.log(self._zeta_inv())
        self._prev_zeta_inv = self._zeta_inv()

        delta = log_zeta_prev - log_zeta_now
        return float(np.clip(delta, -5.0, 5.0))

    def _zeta_inv(self) -> float:
        """Inverse information index: 1 / (tr(W) + ε_W)."""
        info_magnitude = np.trace(self.W)
        return 1.0 / (info_magnitude + self.epsilon_W)

    def get_zeta_inv(self) -> float:
        return self._zeta_inv()

    def get_zeta_inv_normalized(self, scale: float = 1e6) -> float:
        """Normalised ζ⁻¹ for inclusion in the observation vector."""
        z = self._zeta_inv()
        return 1.0 / (1.0 + z / scale)

    def get_cum_eigvals(self) -> np.ndarray:
        """Eigenvalues of the cumulative (non-decaying) Gramian."""
        return np.linalg.eigvalsh(self.W_cum)

    def get_log_det_cum(self) -> float:
        """Log-determinant of W_cum (mutual information proxy).
        I(Y; θ) = (1/2) log det(W) for Gaussian models.
        Returns -inf if W_cum is singular.
        """
        eigvals = np.linalg.eigvalsh(self.W_cum)
        eigvals_safe = np.maximum(eigvals, 1e-30)
        return float(np.sum(np.log(eigvals_safe)))

    def get_renyi_entropy(self, alpha: float = 2.0) -> float:
        """Rényi entropy of order α for the Gaussian posterior.
        H_α(θ|Y) = (3/2) log(2π) - (1/(2α)) log det(W_cum)
        Lower = more certain about source location.
        """
        log_det = self.get_log_det_cum()
        return 1.5 * np.log(2 * np.pi) - (1.0 / (2.0 * alpha)) * log_det

    def reset(self):
        """Zero both Gramians for a new episode."""
        self.W = np.zeros((3, 3))
        self.W_cum = np.zeros((3, 3))
        self.last_W_local = np.zeros((3, 3))
        self._prev_zeta_inv = None


# ─── EMGR Information Map ────────────────────────────────────────────────────

class EMGRInformationMap:
    """Spatial map of observability over a coarse grid of candidate sources."""

    def __init__(
        self,
        conc_fn: Callable,
        domain_min: np.ndarray = np.array([0.0, 0.0, 0.0]),
        domain_max: np.ndarray = np.array([256.0, 128.0, 128.0]),
        grid_shape: tuple = (4, 2, 2),
        epsilon: float = 2.0,
        epsilon_W: float = 1e-6,
        decay: float = 0.995,
    ):
        self.conc_fn = conc_fn
        self.epsilon = epsilon
        self.epsilon_W = epsilon_W
        self.decay = decay
        self.G = int(np.prod(grid_shape))

        axes = [np.linspace(domain_min[i], domain_max[i], grid_shape[i]) for i in range(3)]
        mg = np.meshgrid(*axes, indexing='ij')
        self.grid_points = np.stack([m.ravel() for m in mg], axis=1)  

        self.W = np.zeros((self.G, 3, 3))
        self._map = np.zeros(self.G)

    @property
    def size(self) -> int:
        return self.G

    def step(self, p: np.ndarray) -> np.ndarray:
        """Update all Gramians from drone position p using batched operations."""
        eps = self.epsilon
        e = eps * np.eye(3)
        
        phi = np.zeros((self.G, 3))
        
        for i in range(3):
            c_plus = self.conc_fn(p, self.grid_points + e[i])   
            c_minus = self.conc_fn(p, self.grid_points - e[i])  
            phi[:, i] = c_plus - c_minus
            
        W_local = (1.0 / (4.0 * eps * eps)) * np.einsum('gi,gj->gij', phi, phi)
        
        self.W = self.decay * self.W + W_local
        
        info_magnitude = np.trace(self.W, axis1=1, axis2=2)
        zeta_inv = 1.0 / (info_magnitude + self.epsilon_W)
        
        self._map = 1.0 / (1.0 + zeta_inv / 1e6)
        return self._map.copy()

    def get_map(self) -> np.ndarray:
        return self._map.copy()

    def reset(self):
        self.W[:] = 0.0
        self._map[:] = 0.0


# ─── Ground Truth Reward Functions ──────────────────────────────────────────

def compute_sources_agent_reward(
    p_now: np.ndarray,          
    p_prev: np.ndarray,         
    theta_hat_now: np.ndarray,
    theta_hat_prev: np.ndarray,
    theta_true: np.ndarray,
    is_crash: bool = False
) -> float:
    if is_crash:
        return -1.0
        
    est_dist_now = np.linalg.norm(theta_true - theta_hat_now)
    est_dist_prev = np.linalg.norm(theta_true - theta_hat_prev)
    r_est = est_dist_prev - est_dist_now 
    
    nav_dist_now = np.linalg.norm(theta_true - p_now)
    nav_dist_prev = np.linalg.norm(theta_true - p_prev)
    r_nav = nav_dist_prev - nav_dist_now
    
    r_source = r_est + r_nav - 0.1 
    return float(r_source)

def compute_concentration_agent_reward(
    conc_true_grid: np.ndarray,
    conc_est_now: np.ndarray,
    conc_est_prev: np.ndarray,
    is_crash: bool = False
) -> float:
    if is_crash:
        return -1.0
        
    error_now = np.sum(np.abs(conc_true_grid - conc_est_now))
    error_prev = np.sum(np.abs(conc_true_grid - conc_est_prev))
    
    r_tilde = error_prev - error_now
    r_con = r_tilde - 0.1 
    return float(r_con)

def compute_model_free_reward(
    c_signal: float, 
    is_crash: bool = False, 
    time_penalty: float = -0.1
) -> float:
    if is_crash:
        return -1.0
        
    r_mf = c_signal + time_penalty
    return float(r_mf)

def compute_exploration_shaping(pos_now, pos_prev, c_signal, weight=0.05):
    dist_moved = np.linalg.norm(pos_now - pos_prev)
    gate = np.exp(-10.0 * c_signal)
    return weight * dist_moved * gate


def compute_emgr_info_reward(
    emgr_delta: float,
    c_signal: float,
    p_now: np.ndarray,
    p_prev: np.ndarray,
    theta_hat: np.ndarray,
    info_map: np.ndarray,
    mle_active: bool,
    is_crash: bool = False,
    w_info: float = 5.0,
    w_conc: float = 0.05,
    w_map: float = 0.5,
    time_penalty: float = -1.0,
) -> float:

    if is_crash:
        return -10.0

    r_info = w_info * emgr_delta
    r_conc = w_conc * np.log1p(c_signal * 500.0)
    r_map = w_map * float(np.mean(info_map))

    return r_info + r_conc + r_map + time_penalty


def compute_infogain_reward(
    delta_log_det: float,
    c_detected: float,
    c_signal: float,
    wind: np.ndarray,
    p_now: np.ndarray,
    p_prev: np.ndarray,
    void_steps: int,
    is_crash: bool,
    is_timeout: bool,
    is_converged: bool,
    dist_to_true: float,
    info_gain_plateau: bool = False,
    prox_weight: float = 0.2,
    domain_max: Optional[np.ndarray] = None,
    domain_min: Optional[np.ndarray] = None,
    return_components: bool = False, # <-- Added parameter
):
    """
    Redesigned reward for the direct-velocity SAC agent.
    """
    # Helper to return dummy components on early termination
    def _ret(val):
        if return_components:
            return val, {"r_info": 0.0, "r_cast": 0.0, "r_prox": 0.0, "r_conc": 0.0, "r_stag": 0.0, "r_border": 0.0}
        return val

    if is_crash:
        return _ret(-500.0)
    if is_timeout:
        return _ret(-50.0)

    if is_converged:
        if dist_to_true <= 5.0:
            return _ret(1000.0)
        elif dist_to_true <= 10.0:
            return _ret(1000.0 * (10.0 - dist_to_true) / 5.0)
        else:
            return _ret(-50.0)  # false convergence

    # ── Primary: information gain ─────────────────────────────────────────────
    r_info = 3.0 * float(np.clip(delta_log_det, -3.0, 5.0))

    # ── Concentration detection bonus ─────────────────────────────────────────
    r_conc = 0.3 * c_detected

    # ── Active anemotaxis / casting when signal is lost ───────────────────────
    r_cast = 0.0
    if c_detected < 0.1 and void_steps > 5:
        w_horiz = wind[:2]
        w_speed = float(np.linalg.norm(w_horiz))
        if w_speed > 0.3:
            move = p_now[:2] - p_prev[:2]
            move_dist = float(np.linalg.norm(move))
            if move_dist > 1e-6:
                upwind = -w_horiz / w_speed
                crosswind = np.array([-upwind[1], upwind[0]])
                crosswind_align = float(abs(np.dot(move / move_dist, crosswind)))
                # Scale by how long we've been lost (ramps up after 20 void steps)
                lost_ramp = float(np.clip((void_steps - 5) / 50.0, 0.0, 1.0))
                r_cast = 0.15 * crosswind_align * lost_ramp

    # ── Proximity shaping (training-only: anneal prox_weight→0 mid-training) ──
    r_prox = 0.0
    if prox_weight > 0.0 and domain_max is not None:
        domain_diag = float(np.linalg.norm(domain_max))
        r_prox = prox_weight * float(np.clip(1.0 - dist_to_true / domain_diag, 0.0, 1.0))

    # ── Soft border penalty — prevents edge-hugging before OOB fires ─────────
    r_border = 0.0
    if domain_min is not None and domain_max is not None:
        margin = 15.0
        dist_to_border = float(np.min(
            np.concatenate([p_now - domain_min, domain_max - p_now])
        ))
        if dist_to_border < margin:
            r_border = -0.3 * (1.0 - dist_to_border / margin)

    # ── Stagnation penalty (info gain plateau over 100 steps) ────────────────
    r_stag = -0.3 if info_gain_plateau else 0.0

    # ── Time penalty ──────────────────────────────────────────────────────────
    r_time = -0.05

    r_step = r_info + r_conc + r_cast + r_prox + r_border + r_stag + r_time
    reward = float(np.clip(r_step, -2.0, 5.0))

    if return_components:
        components = {
            "r_info": r_info,
            "r_cast": r_cast,
            "r_prox": r_prox,
            "r_conc": r_conc,
            "r_stag": r_stag,
            "r_border": r_border
        }
        return reward, components

    return reward