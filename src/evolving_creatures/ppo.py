"""PPO with a small actor and a larger critic that sees privileged state."""

import math
from dataclasses import dataclass

import torch
from torch import nn

BASE_NEURONS = 16
NEURONS_PER_BRAIN = 32


@dataclass(frozen=True)
class PPOConfig:
    horizon: int = 48
    epochs: int = 4
    minibatches: int = 4
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    entropy: float = 0.003
    value_coef: float = 0.5
    lr: float = 1e-3  # of the critic; the actor's adjusts itself
    first_lr: float = 5e-5
    stride: float = 0.02  # how far one update should move the behavior, as a KL divergence
    max_grad_norm: float = 1.0
    initial_std: float = 0.6
    noise_memory: float = 0.9  # share of the exploration noise kept from one decision to the next


class RunningNorm(nn.Module):
    """Normalizes inputs with a running mean and variance."""

    def __init__(self, size: int):
        super().__init__()
        self.register_buffer("mean", torch.zeros(size))
        self.register_buffer("var", torch.ones(size))
        self.register_buffer("count", torch.full((size,), 1e-4))  # per input: children gain some

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        x = x.reshape(-1, x.shape[-1])
        var, mean = torch.var_mean(x, dim=0, correction=0)
        total = self.count + x.shape[0]
        delta = mean - self.mean
        spread = delta.square() * self.count * x.shape[0] / total
        self.var.copy_((self.var * self.count + var * x.shape[0] + spread) / total)
        self.mean.add_(delta * x.shape[0] / total)
        self.count.copy_(total)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return ((x - self.mean) / (self.var + 1e-5).sqrt()).clamp(-10, 10)


def mlp(inputs: int, hidden: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(inputs, hidden), nn.Tanh(),
        nn.Linear(hidden, hidden), nn.Tanh(),
        nn.Linear(hidden, outputs),
    )  # fmt: skip


class ActorCritic(nn.Module):
    """The creature keeps the actor; the critic only exists during training.

    A symmetric body gets a symmetric brain: seeing its mirror image, it acts as its mirror
    image. Otherwise the slightest preference for one side makes it walk in circles.
    """

    def __init__(
        self,
        obs: int,
        state: int,
        actions: int,
        brains: int,
        critic_hidden: int = 128,
        initial_std: float = 0.6,
        mirror: tuple[tuple[int, ...], tuple[int, ...]] | None = None,
    ):
        super().__init__()
        self.obs_norm = RunningNorm(obs)
        self.state_norm = RunningNorm(state)
        self.actor = mlp(obs, BASE_NEURONS + NEURONS_PER_BRAIN * brains, actions)
        self.critic = mlp(state, critic_hidden, 1)
        self.log_std = nn.Parameter(torch.full((actions,), math.log(initial_std)))
        self.symmetric = mirror is not None
        senses, muscles = mirror or (range(obs), range(actions))
        self.register_buffer("other_senses", torch.tensor(senses), persistent=False)
        self.register_buffer("other_muscles", torch.tensor(muscles), persistent=False)
        with torch.no_grad():
            self.actor[-1].weight.mul_(0.01)
            self.actor[-1].bias.zero_()

    def act(self, obs: torch.Tensor, reflexes: torch.Tensor | None = None) -> torch.Tensor:
        """Actions for each world; `reflexes` gives each its own last layer, weights then bias."""
        action = self._think(obs, reflexes)
        if not self.symmetric:
            return action
        image = self._think(obs[..., self.other_senses], reflexes)
        return (action + image[..., self.other_muscles]) / 2

    def _think(self, obs: torch.Tensor, reflexes: torch.Tensor | None) -> torch.Tensor:
        if reflexes is None:
            return self.actor(self.obs_norm(obs))
        thoughts = self.actor[:-1](self.obs_norm(obs))
        return torch.einsum("wmn,wn->wm", reflexes[..., :-1], thoughts) + reflexes[..., -1]

    @torch.no_grad()
    def renormalize(self, obs: torch.Tensor) -> None:
        """Take the statistics of these inputs instead, without changing any action."""
        old, new, first = self.obs_norm, RunningNorm(obs.shape[-1]).to(obs.device), self.actor[0]
        new.update(obs)
        (old_scale, new_scale) = ((norm.var + 1e-5).sqrt() for norm in (old, new))
        first.bias += first.weight @ ((new.mean - old.mean) / old_scale)
        first.weight *= new_scale / old_scale
        self.obs_norm = new

    @property
    def spread(self) -> torch.Tensor:
        """Log of the exploration noise of each muscle, the same for twins."""
        return (self.log_std + self.log_std[self.other_muscles]) / 2

    def value(self, state: torch.Tensor) -> torch.Tensor:
        return self.critic(self.state_norm(state)).squeeze(-1)

    def log_prob(self, mean: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        spread = self.spread
        z = (action - mean) * torch.exp(-spread)
        return (-0.5 * (z.square() + 1.8378770664093453) - spread).sum(-1)


def gae(
    rewards: torch.Tensor, values: torch.Tensor, dones: torch.Tensor, gamma: float, lam: float
) -> torch.Tensor:
    """Advantages for (time, world) rollouts; `values` holds one extra bootstrap row."""
    advantages = torch.zeros_like(rewards)
    running = torch.zeros_like(rewards[0])
    for t in reversed(range(rewards.shape[0])):
        alive = 1.0 - dones[t]
        delta = rewards[t] + gamma * values[t + 1] * alive - values[t]
        running = delta + gamma * lam * alive * running
        advantages[t] = running
    return advantages


class PPO:
    def __init__(self, model: ActorCritic, config: PPOConfig):
        self.model = model
        self.config = config
        critic = list(model.critic.parameters())
        actor = [*model.actor.parameters(), model.log_std]
        groups = [{"params": actor, "lr": config.first_lr}, {"params": critic}]
        self.optimizer = torch.optim.Adam(groups, lr=config.lr, fused=critic[0].is_cuda)

    def update(
        self,
        obs: torch.Tensor,
        states: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        dones: torch.Tensor,
    ) -> None:
        """One PPO update. `states` holds one more row than the other tensors."""
        cfg, model = self.config, self.model
        with torch.no_grad():
            values = model.value(states)
            advantages = gae(rewards, values, dones, cfg.gamma, cfg.lam).flatten()
            returns = advantages + values[:-1].flatten()
            obs, states = obs.flatten(0, 1), states[:-1].flatten(0, 1)
            actions = actions.flatten(0, 1)
            old_mean, old_spread = model.act(obs), model.spread
            old_log_prob = model.log_prob(old_mean, actions)

        size = obs.shape[0] // cfg.minibatches
        for _ in range(cfg.epochs):
            order = torch.randperm(obs.shape[0], device=obs.device)
            for k in range(cfg.minibatches):
                idx = order[k * size : (k + 1) * size]
                adv = advantages[idx]
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                mean = model.act(obs[idx])
                with torch.no_grad():
                    moved = (mean - old_mean[idx]) * torch.exp(-old_spread)
                    self.adjust(moved.square().sum(-1).mean().item() / 2)
                ratio = (model.log_prob(mean, actions[idx]) - old_log_prob[idx]).exp()
                policy_loss = -torch.min(
                    ratio * adv, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * adv
                ).mean()
                value_loss = (model.value(states[idx]) - returns[idx]).square().mean()
                loss = policy_loss + cfg.value_coef * value_loss - cfg.entropy * model.log_std.sum()
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                self.optimizer.step()

    def adjust(self, moved: float) -> None:
        """Slow down when the behavior changes too much, speed up when it hardly does.

        How much a step changes depends on the reflex a creature was born with. At a fixed
        rate, the first update erased the strongest ones for good.
        """
        actor = self.optimizer.param_groups[0]
        if moved > 2 * self.config.stride:
            actor["lr"] = max(actor["lr"] / 1.5, 1e-6)
        elif moved < self.config.stride / 2:
            actor["lr"] = min(actor["lr"] * 1.5, 3e-3)
