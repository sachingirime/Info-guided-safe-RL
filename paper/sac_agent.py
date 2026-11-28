"""
sac_agent.py — Direct-Velocity SAC agent for information-gain navigation.

Architecture:
    State:  15D pure vector
        [p_norm(3), w_norm(3), c_norm, c_det,
         emgr_hint(3), kl_norm, pf_entropy_norm,
         void_steps_norm, zeta_inv_norm]
    Action: 3D direct velocity (tanh-squashed)
        u = tanh(actor(s)) * v_max

    The EMGR planner direction is an *observation feature* (gated by KL
    mismatch), not a co-controller.  The agent outputs velocity directly.

Note: Stopping criterion (T_conv) is handled deterministically in train.py.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
from typing import Tuple, Optional
from dataclasses import dataclass
import copy


# ─── Hyperparameters ──────────────────────────────────────────────────────────

@dataclass
class MetaSACConfig:
    hidden_dim: int = 256
    n_hidden: int = 2
    lr_actor: float = 3e-4
    lr_critic: float = 3e-4
    lr_alpha: float = 3e-4
    gamma: float = 0.99
    tau: float = 0.005
    batch_size: int = 256
    init_alpha: float = 0.5
    # Hard floor of 0.15 to prevent exploration flatline
    alpha_min: float = 0.15 
    auto_entropy: bool = True
    target_entropy: Optional[float] = None
    buffer_size: int = 1_000_000
    updates_per_step: int = 1
    warmup_steps: int = 20000
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


# ─── Networks ─────────────────────────────────────────────────────────────────

def mlp(in_dim: int, out_dim: int, hidden: int, n_layers: int, output_act=None):
    layers = [nn.Linear(in_dim, hidden), nn.ReLU()]
    for _ in range(n_layers - 1):
        layers += [nn.Linear(hidden, hidden), nn.ReLU()]
    layers.append(nn.Linear(hidden, out_dim))
    if output_act is not None:
        layers.append(output_act)
    return nn.Sequential(*layers)


class GaussianActor(nn.Module):
    """Squashed Gaussian policy: 15D -> 3D direct velocity."""

    LOG_STD_MIN = -20.0
    LOG_STD_MAX = 2.0

    def __init__(self, state_dim: int, act_dim: int, cfg: MetaSACConfig):
        super().__init__()
        self.trunk = mlp(state_dim, cfg.hidden_dim, cfg.hidden_dim, cfg.n_hidden)
        self.mu_head = nn.Linear(cfg.hidden_dim, act_dim)
        self.log_std_head = nn.Linear(cfg.hidden_dim, act_dim)

    def forward(self, obs: torch.Tensor):
        h = self.trunk(obs)
        mu = self.mu_head(h)
        log_std = self.log_std_head(h).clamp(self.LOG_STD_MIN, self.LOG_STD_MAX)
        return mu, log_std

    def sample(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mu, log_std = self(obs)
        std = log_std.exp()
        dist = Normal(mu, std)
        x_t = dist.rsample()
        a_t = torch.tanh(x_t)
        log_prob = dist.log_prob(x_t) - torch.log(1.0 - a_t.pow(2) + 1e-4)
        log_prob = log_prob.sum(dim=-1, keepdim=True)
        return a_t, log_prob

    def get_action(self, obs_np: np.ndarray, deterministic: bool = False) -> np.ndarray:
        device = next(self.parameters()).device
        obs = torch.as_tensor(obs_np, dtype=torch.float32, device=device).unsqueeze(0)
        with torch.no_grad():
            if deterministic:
                mu, _ = self(obs)
                action = torch.tanh(mu)
            else:
                action, _ = self.sample(obs)
        return action.squeeze(0).cpu().numpy()


class TwinCritic(nn.Module):
    """Twin Q-networks: (19D state, 4D action) -> scalar."""

    def __init__(self, state_dim: int, act_dim: int, cfg: MetaSACConfig):
        super().__init__()
        self.q1 = mlp(state_dim + act_dim, 1, cfg.hidden_dim, cfg.n_hidden)
        self.q2 = mlp(state_dim + act_dim, 1, cfg.hidden_dim, cfg.n_hidden)

    def forward(self, obs: torch.Tensor, act: torch.Tensor):
        sa = torch.cat([obs, act], dim=-1)
        return self.q1(sa), self.q2(sa)


# ─── Replay Buffer ───────────────────────────────────────────────────────────

class ReplayBuffer:
    def __init__(self, obs_dim: int, act_dim: int,
                 max_size: int = 1_000_000, device: str = "cpu"):
        self.max_size = max_size
        self.ptr = 0
        self.size = 0
        self.device = device

        self.obs      = torch.zeros((max_size, obs_dim), dtype=torch.float32)
        self.act      = torch.zeros((max_size, act_dim), dtype=torch.float32)
        self.reward   = torch.zeros((max_size, 1), dtype=torch.float32)
        self.next_obs = torch.zeros((max_size, obs_dim), dtype=torch.float32)
        self.done     = torch.zeros((max_size, 1), dtype=torch.float32)

    def push(self, obs, act, reward, next_obs, done):
        i = self.ptr % self.max_size
        self.obs[i]      = torch.as_tensor(obs, dtype=torch.float32)
        self.act[i]      = torch.as_tensor(act, dtype=torch.float32)
        self.reward[i]   = torch.tensor([reward], dtype=torch.float32)
        self.next_obs[i] = torch.as_tensor(next_obs, dtype=torch.float32)
        self.done[i]     = torch.tensor([done], dtype=torch.float32)
        self.ptr += 1
        self.size = min(self.size + 1, self.max_size)

    def sample(self, batch_size: int):
        idx = torch.randint(0, self.size, size=(batch_size,))
        return {
            "obs":      self.obs[idx].to(self.device),
            "act":      self.act[idx].to(self.device),
            "reward":   self.reward[idx].to(self.device),
            "next_obs": self.next_obs[idx].to(self.device),
            "done":     self.done[idx].to(self.device),
        }


# ─── Meta-SAC Agent ──────────────────────────────────────────────────────────

class MetaSACAgent:
    """Meta-SAC: learns when to trust EMGR vs explore."""

    def __init__(self, state_dim: int = 15, act_dim: int = 3,
                 v_max: float = 8.0, cfg: MetaSACConfig = MetaSACConfig()):
        self.cfg = cfg
        self.state_dim = state_dim
        self.act_dim = act_dim
        self.v_max = v_max
        self.device = cfg.device

        self.actor = GaussianActor(state_dim, act_dim, cfg).to(self.device)
        self.critic = TwinCritic(state_dim, act_dim, cfg).to(self.device)
        self.critic_target = copy.deepcopy(self.critic).to(self.device)
        for p in self.critic_target.parameters():
            p.requires_grad = False

        self.actor_optim = torch.optim.Adam(self.actor.parameters(), lr=cfg.lr_actor)
        self.critic_optim = torch.optim.Adam(self.critic.parameters(), lr=cfg.lr_critic)

        self.log_alpha = torch.tensor(
            np.log(cfg.init_alpha), dtype=torch.float32,
            device=self.device, requires_grad=True,
        )
        self.alpha_optim = torch.optim.Adam([self.log_alpha], lr=cfg.lr_alpha)
        self.target_entropy = (
            cfg.target_entropy if cfg.target_entropy is not None
            else -float(act_dim) / 2.0
        )

        self.buffer = ReplayBuffer(state_dim, act_dim, cfg.buffer_size, device=self.device)
        self._total_steps = 0

    @property
    def alpha(self):
        return torch.clamp(self.log_alpha.exp(), min=self.cfg.alpha_min).detach()

    def select_action(self, obs: np.ndarray, deterministic: bool = False) -> np.ndarray:
        if self._total_steps < self.cfg.warmup_steps and not deterministic:
            # During warmup: random 3D exploration
            return np.random.uniform(-1.0, 1.0, self.act_dim).astype(np.float32)
        return self.actor.get_action(obs, deterministic=deterministic)

    def decode_action(self, raw_action: np.ndarray) -> np.ndarray:
        """Scale tanh output [-1,1]^3 to velocity [-v_max, v_max]^3."""
        return (raw_action * self.v_max).astype(np.float32)

    def store_transition(self, obs, raw_action, reward, next_obs, done):
        self.buffer.push(obs, raw_action, reward, next_obs, done)

    def update(self) -> dict:
        self._total_steps += 1

        if self.buffer.size < self.cfg.batch_size:
            return {}

        batch = self.buffer.sample(self.cfg.batch_size)
        obs      = batch["obs"]
        act      = batch["act"]
        reward   = batch["reward"]
        next_obs = batch["next_obs"]
        done     = batch["done"]

        alpha = torch.clamp(self.log_alpha.exp(), min=self.cfg.alpha_min)

        with torch.no_grad():
            next_act, next_log_pi = self.actor.sample(next_obs)
            q1_next, q2_next = self.critic_target(next_obs, next_act)
            q_next = torch.min(q1_next, q2_next) - alpha * next_log_pi
            y = reward + (1.0 - done) * self.cfg.gamma * q_next

        q1, q2 = self.critic(obs, act)
        critic_loss = F.smooth_l1_loss(q1, y) + F.smooth_l1_loss(q2, y)

        self.critic_optim.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
        self.critic_optim.step()

        new_act, log_pi = self.actor.sample(obs)
        q1_pi, q2_pi = self.critic(obs, new_act)
        q_pi = torch.min(q1_pi, q2_pi)
        actor_loss = (alpha * log_pi - q_pi).mean()

        self.actor_optim.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
        self.actor_optim.step()

        alpha_loss = torch.tensor(0.0)
        if self.cfg.auto_entropy:
            alpha_loss = -(self.log_alpha * (log_pi + self.target_entropy).detach()).mean()
            self.alpha_optim.zero_grad()
            alpha_loss.backward()
            self.alpha_optim.step()

            with torch.no_grad():
                # STRICT CLAMPING TO PREVENT EXPLORATION FLATLINE 
                self.log_alpha.clamp_(min=np.log(self.cfg.alpha_min), max=np.log(1.0))

        with torch.no_grad():
            for p, p_tgt in zip(self.critic.parameters(), self.critic_target.parameters()):
                p_tgt.data.mul_(1.0 - self.cfg.tau)
                p_tgt.data.add_(self.cfg.tau * p.data)

        return {
            "critic_loss": critic_loss.item(),
            "actor_loss": actor_loss.item(),
            "alpha": alpha.item(),
            "alpha_loss": alpha_loss.item(),
            "q_mean": q_pi.mean().item(),
        }

    def save(self, path: str):
        torch.save({
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "critic_target": self.critic_target.state_dict(),
            "log_alpha": self.log_alpha.detach().cpu(),
            "actor_optim": self.actor_optim.state_dict(),
            "critic_optim": self.critic_optim.state_dict(),
            "alpha_optim": self.alpha_optim.state_dict(),
            "total_steps": self._total_steps,
        }, path)

    def load(self, path: str):
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        self.critic_target.load_state_dict(ckpt["critic_target"])
        self.log_alpha = ckpt["log_alpha"].to(self.device).requires_grad_(True)
        self.alpha_optim = torch.optim.Adam([self.log_alpha], lr=self.cfg.lr_alpha)
        self.actor_optim.load_state_dict(ckpt["actor_optim"])
        self.critic_optim.load_state_dict(ckpt["critic_optim"])
        self.alpha_optim.load_state_dict(ckpt["alpha_optim"])
        self._total_steps = ckpt.get("total_steps", 0)