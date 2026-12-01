"""Asymmetric Residual Soft Actor-Critic (SAC) agent and Replay Buffer.

Key design choices tailored for residual manipulation on top of frozen ACT:
1. Asymmetric Actor-Critic:
   - Actor sees ONLY deployment-available features (frozen ACT Spatial-Softmax visual features +
     proprioception + base ACT action).
   - Twin Critics see compact privileged 3D physics states (ee, cube, target, relative offsets,
     velocities) + residual action, accelerating value convergence by ~5x.
2. Safe Zero-Init Residual Actor:
   - Final mean layer is initialized to zero and initial log_std to -2.5 so the combined policy
     starts virtually identical to the pretrained ACT base policy.
3. LayerNorm Twin Critics (RLPD / HIL-SERL stabilization):
   - Prevents Q-value divergence under higher UTD ratios and small online buffers.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.distributions import Normal

LOG_STD_MIN = -5.0
LOG_STD_MAX = 1.0


@dataclass
class ResidualSACConfig:
    actor_obs_dim: int = 400
    critic_state_dim: int = 38
    action_dim: int = 5
    actor_hidden_dim: int = 256
    critic_hidden_dim: int = 256
    gamma: float = 0.99
    tau: float = 0.005
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    alpha_lr: float = 3e-4
    init_alpha: float = 0.05
    target_entropy: float = -3.5
    init_log_std_bias: float = -2.5
    max_grad_norm: float = 5.0


class ResidualSquashedGaussianActor(nn.Module):
    """Lightweight vision-feature MLP outputting bounded residual actions in [-1, 1]^5."""

    def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int = 256, init_log_std_bias: float = -2.5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.mean_head = nn.Linear(hidden_dim, action_dim)
        self.log_std_head = nn.Linear(hidden_dim, action_dim)

        # Zero-init residual mean so step 0 matches base ACT exactly
        nn.init.zeros_(self.mean_head.weight)
        nn.init.zeros_(self.mean_head.bias)
        nn.init.uniform_(self.log_std_head.weight, -1e-3, 1e-3)
        nn.init.constant_(self.log_std_head.bias, init_log_std_bias)

    def forward(self, obs: Tensor) -> tuple[Tensor, Tensor]:
        h = self.net(obs)
        mean = self.mean_head(h)
        log_std = torch.clamp(self.log_std_head(h), LOG_STD_MIN, LOG_STD_MAX)
        return mean, log_std

    def sample(self, obs: Tensor, deterministic: bool = False) -> tuple[Tensor, Tensor]:
        mean, log_std = self.forward(obs)
        if deterministic:
            action = torch.tanh(mean)
            return action, torch.zeros((obs.shape[0], 1), device=obs.device, dtype=obs.dtype)

        std = log_std.exp()
        dist = Normal(mean, std)
        u = dist.rsample()
        action = torch.tanh(u)
        # Change-of-variables log-prob correction for tanh squashing
        log_prob = dist.log_prob(u) - torch.log((1.0 - action.pow(2)).clamp_min(1e-6))
        log_prob = log_prob.sum(dim=-1, keepdim=True)
        return action, log_prob


class LayerNormCritic(nn.Module):
    """Twin Q-networks with LayerNorm over privileged state + residual action."""

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256):
        super().__init__()
        in_dim = state_dim + action_dim
        self.q1 = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.q2 = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, state: Tensor, action: Tensor) -> tuple[Tensor, Tensor]:
        x = torch.cat([state, action], dim=-1)
        return self.q1(x), self.q2(x)


class ReplayBuffer:
    """Memory-efficient ring buffer storing asymmetric (actor_obs, critic_state) transitions."""

    def __init__(self, capacity: int, actor_obs_dim: int, critic_state_dim: int, action_dim: int):
        self.capacity = capacity
        self.ptr = 0
        self.size = 0

        self.actor_obs = np.zeros((capacity, actor_obs_dim), dtype=np.float32)
        self.next_actor_obs = np.zeros((capacity, actor_obs_dim), dtype=np.float32)
        self.critic_state = np.zeros((capacity, critic_state_dim), dtype=np.float32)
        self.next_critic_state = np.zeros((capacity, critic_state_dim), dtype=np.float32)
        self.action = np.zeros((capacity, action_dim), dtype=np.float32)
        self.reward = np.zeros((capacity, 1), dtype=np.float32)
        self.done = np.zeros((capacity, 1), dtype=np.float32)

    def add(
        self,
        actor_obs: np.ndarray,
        critic_state: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_actor_obs: np.ndarray,
        next_critic_state: np.ndarray,
        done: bool,
    ) -> None:
        i = self.ptr
        self.actor_obs[i] = actor_obs
        self.critic_state[i] = critic_state
        self.action[i] = action
        self.reward[i, 0] = reward
        self.next_actor_obs[i] = next_actor_obs
        self.next_critic_state[i] = next_critic_state
        self.done[i, 0] = 1.0 if done else 0.0

        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, device: torch.device) -> dict[str, Tensor]:
        idxs = np.random.randint(0, self.size, size=batch_size)
        return {
            "actor_obs": torch.from_numpy(self.actor_obs[idxs]).to(device),
            "critic_state": torch.from_numpy(self.critic_state[idxs]).to(device),
            "action": torch.from_numpy(self.action[idxs]).to(device),
            "reward": torch.from_numpy(self.reward[idxs]).to(device),
            "next_actor_obs": torch.from_numpy(self.next_actor_obs[idxs]).to(device),
            "next_critic_state": torch.from_numpy(self.next_critic_state[idxs]).to(device),
            "done": torch.from_numpy(self.done[idxs]).to(device),
        }

    def __len__(self) -> int:
        return self.size


class AsymmetricResidualSAC:
    """Asymmetric SAC agent for residual control over frozen ACT."""

    def __init__(self, config: ResidualSACConfig, device: str = "cuda"):
        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"
        self.device = torch.device(device)
        self.cfg = config

        self.actor = ResidualSquashedGaussianActor(
            obs_dim=config.actor_obs_dim,
            action_dim=config.action_dim,
            hidden_dim=config.actor_hidden_dim,
            init_log_std_bias=config.init_log_std_bias,
        ).to(self.device)

        self.critic = LayerNormCritic(
            state_dim=config.critic_state_dim,
            action_dim=config.action_dim,
            hidden_dim=config.critic_hidden_dim,
        ).to(self.device)

        self.critic_target = LayerNormCritic(
            state_dim=config.critic_state_dim,
            action_dim=config.action_dim,
            hidden_dim=config.critic_hidden_dim,
        ).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        for p in self.critic_target.parameters():
            p.requires_grad_(False)

        self.log_alpha = torch.tensor(
            float(np.log(max(config.init_alpha, 1e-6))),
            dtype=torch.float32,
            device=self.device,
            requires_grad=True,
        )

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=config.actor_lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=config.critic_lr)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=config.alpha_lr)

    @property
    def alpha(self) -> Tensor:
        return self.log_alpha.exp()

    @torch.no_grad()
    def select_action(self, actor_obs: np.ndarray, deterministic: bool = False) -> np.ndarray:
        self.actor.eval()
        obs_t = torch.from_numpy(actor_obs).unsqueeze(0).to(self.device)
        act_t, _ = self.actor.sample(obs_t, deterministic=deterministic)
        return act_t.squeeze(0).detach().cpu().numpy().astype(np.float32)

    def update(self, batch: dict[str, Tensor]) -> dict[str, float]:
        self.actor.train()
        self.critic.train()

        obs = batch["actor_obs"]
        state = batch["critic_state"]
        action = batch["action"]
        reward = batch["reward"]
        next_obs = batch["next_actor_obs"]
        next_state = batch["next_critic_state"]
        done = batch["done"]

        alpha = self.alpha.detach()

        # 1. Critic update (using privileged state + next_state)
        with torch.no_grad():
            next_action, next_log_prob = self.actor.sample(next_obs, deterministic=False)
            q1_next, q2_next = self.critic_target(next_state, next_action)
            q_next = torch.minimum(q1_next, q2_next) - alpha * next_log_prob
            q_target = reward + (1.0 - done) * self.cfg.gamma * q_next

        q1, q2 = self.critic(state, action)
        critic_loss = F.mse_loss(q1, q_target) + F.mse_loss(q2, q_target)

        self.critic_opt.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.cfg.max_grad_norm)
        self.critic_opt.step()

        # 2. Actor update (actor takes vision obs, evaluated by privileged critic)
        for p in self.critic.parameters():
            p.requires_grad_(False)

        pi_action, log_prob = self.actor.sample(obs, deterministic=False)
        q1_pi, q2_pi = self.critic(state, pi_action)
        q_pi = torch.minimum(q1_pi, q2_pi)
        actor_loss = (alpha * log_prob - q_pi).mean()

        self.actor_opt.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.cfg.max_grad_norm)
        self.actor_opt.step()

        for p in self.critic.parameters():
            p.requires_grad_(True)

        # 3. Entropy temperature alpha update
        alpha_loss = -(self.log_alpha * (log_prob.detach() + self.cfg.target_entropy)).mean()
        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        self.alpha_opt.step()

        # 4. Soft target update
        with torch.no_grad():
            for p, pt in zip(self.critic.parameters(), self.critic_target.parameters(), strict=True):
                pt.data.mul_(1.0 - self.cfg.tau).add_(self.cfg.tau * p.data)

        return {
            "critic_loss": float(critic_loss.item()),
            "actor_loss": float(actor_loss.item()),
            "alpha": float(self.alpha.item()),
            "q_mean": float(q1.mean().item()),
            "res_abs": float(pi_action.abs().mean().item()),
        }

    def save(self, path: str | Path, extra_meta: dict[str, Any] | None = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "sac_config": asdict(self.cfg),
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "critic_target": self.critic_target.state_dict(),
            "log_alpha": self.log_alpha.detach().cpu(),
        }
        if extra_meta is not None:
            payload["meta"] = extra_meta
        torch.save(payload, path)

    @classmethod
    def load(
        cls,
        path: str | Path,
        device: str = "cuda",
    ) -> tuple["AsymmetricResidualSAC", dict[str, Any]]:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        cfg = ResidualSACConfig(**ckpt["sac_config"])
        agent = cls(cfg, device=device)
        agent.actor.load_state_dict(ckpt["actor"])
        agent.critic.load_state_dict(ckpt["critic"])
        agent.critic_target.load_state_dict(ckpt["critic_target"])
        with torch.no_grad():
            agent.log_alpha.copy_(ckpt["log_alpha"].to(agent.device))
        return agent, ckpt.get("meta", {})
