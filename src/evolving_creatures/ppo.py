"""PPO with a small actor and a larger critic that sees privileged state."""

import math
from dataclasses import dataclass

import torch
from torch import nn

BASE_NEURONS = 16
NEURONS_PER_BRAIN = 32
MEMORY = 16  # values kept from one decision to the next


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

    With a memory, a small recurrent network feeds 16 more inputs to the actor.
    """

    def __init__(
        self,
        obs: int,
        state: int,
        actions: int,
        brains: int,
        critic_hidden: int = 128,
        initial_std: float = 0.6,
        memory: bool = False,
        mirror: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]] | None = None,
    ):
        super().__init__()
        self.obs_norm = RunningNorm(obs)
        self.state_norm = RunningNorm(state)
        self.memory = nn.GRU(obs, MEMORY) if memory else None
        self.actor = mlp(obs + MEMORY * memory, BASE_NEURONS + NEURONS_PER_BRAIN * brains, actions)
        self.critic = mlp(state, critic_hidden, 1)
        self.log_std = nn.Parameter(torch.full((actions,), math.log(initial_std)))
        self.symmetric = mirror is not None
        senses, signs, muscles = mirror or (range(obs), [1] * obs, range(actions))
        self.register_buffer("other_senses", torch.tensor(senses), persistent=False)
        self.register_buffer("signs", torch.tensor(signs, dtype=torch.float32), persistent=False)
        self.register_buffer("other_muscles", torch.tensor(muscles), persistent=False)
        with torch.no_grad():
            self.actor[-1].weight.mul_(0.01)
            self.actor[-1].bias.zero_()

    def recall(self, worlds: int) -> torch.Tensor | None:
        """What newborns remember: nothing."""
        if self.memory is None:
            return None
        return torch.zeros(worlds, MEMORY * (1 + self.symmetric), device=self.log_std.device)

    def act(
        self,
        obs: torch.Tensor,
        remembered: torch.Tensor | None = None,
        reflexes: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Actions for one decision (world, sense) or several (decision, world, sense).

        Also returns what is remembered afterwards. `reflexes` gives each world its own last
        layer, weights then bias.
        """
        if not self.symmetric:
            return self._think(obs, remembered, reflexes)
        # The mirror image has a memory of its own.
        mine, other = (None, None) if remembered is None else remembered.chunk(2, dim=-1)
        action, mine = self._think(obs, mine, reflexes)
        image, other = self._think(obs[..., self.other_senses] * self.signs, other, reflexes)
        action = (action + image[..., self.other_muscles]) / 2
        return action, None if remembered is None else torch.cat([mine, other], dim=-1)

    def _think(self, obs, remembered, reflexes) -> tuple[torch.Tensor, torch.Tensor | None]:
        inputs, last = self.obs_norm(obs), None
        if self.memory is not None:
            steps = inputs if obs.dim() == 3 else inputs[None]
            recalled, last = self.memory(steps, remembered[None].contiguous())
            recalled, last = recalled if obs.dim() == 3 else recalled[0], last[0]
            inputs = torch.cat([inputs, recalled], dim=-1)
        if reflexes is None:
            return self.actor(inputs), last
        thoughts = self.actor[:-1](inputs)
        action = torch.einsum("wmn,wn->wm", reflexes[..., :-1], thoughts) + reflexes[..., -1]
        return action, last

    @torch.no_grad()
    def renormalize(self, obs: torch.Tensor) -> None:
        """Take the statistics of these inputs instead, without changing any action."""
        old, new = self.obs_norm, RunningNorm(obs.shape[-1]).to(obs.device)
        new.update(obs)
        (old_scale, new_scale) = ((norm.var + 1e-5).sqrt() for norm in (old, new))
        listeners = [(self.actor[0].weight[:, : obs.shape[-1]], self.actor[0].bias)]
        if self.memory is not None:
            listeners.append((self.memory.weight_ih_l0, self.memory.bias_ih_l0))
        for weight, bias in listeners:
            bias += weight @ ((new.mean - old.mean) / old_scale)
            weight *= new_scale / old_scale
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
        judges = {id(p) for p in critic}
        actor = [p for p in model.parameters() if id(p) not in judges]
        groups = [{"params": actor, "lr": config.first_lr}, {"params": critic}]
        self.optimizer = torch.optim.Adam(groups, lr=config.lr, fused=critic[0].is_cuda)

    def update(
        self,
        obs: torch.Tensor,
        states: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        remembered: torch.Tensor | None = None,
    ) -> None:
        """One PPO update. `states` holds one more row than the other tensors.

        `remembered` is the memory at the first decision, for models that have one.
        """
        cfg, model = self.config, self.model
        with torch.no_grad():
            values = model.value(states)
            advantages = gae(rewards, values, dones, cfg.gamma, cfg.lam)
            returns = advantages + values[:-1]
            mean, self.spread = model.act(obs, remembered)[0], model.spread
            old_log_prob = model.log_prob(mean, actions)
        batch = (obs, states[:-1], actions, advantages, returns, old_log_prob, mean)
        if remembered is None:
            batch = tuple(x.flatten(0, 1) for x in batch)
            valid = None
        else:
            # Whole sequences, so that learning reaches back through time. Decisions taken
            # after a rebirth are left out: replayed here, they would remember another life.
            batch = tuple(x.transpose(0, 1) for x in batch)
            earlier = torch.cat([torch.zeros_like(dones[:1]), dones[:-1]]).cumsum(0)
            valid = (earlier == 0).float()

        count = len(batch[0])
        size = count // cfg.minibatches
        for _ in range(cfg.epochs):
            order = torch.randperm(count, device=obs.device)
            for k in range(cfg.minibatches):
                idx = order[k * size : (k + 1) * size]
                parts = [x[idx] for x in batch]
                if remembered is None:
                    loss = self._loss(*parts)
                else:
                    parts = [x.transpose(0, 1) for x in parts]
                    loss = self._loss(*parts, remembered[idx], valid[:, idx])
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                self.optimizer.step()

    def _loss(
        self, obs, states, actions, advantages, returns, old_log_prob, old_mean,
        remembered=None, valid=None,
    ) -> torch.Tensor:  # fmt: skip
        cfg, model = self.config, self.model
        adv = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        mean = model.act(obs, remembered)[0]
        with torch.no_grad():
            moved = ((mean - old_mean) * torch.exp(-self.spread)).square().sum(-1)
            self.adjust((moved if valid is None else moved * valid).mean().item() / 2)
        ratio = (model.log_prob(mean, actions) - old_log_prob).exp()
        policy = -torch.min(ratio * adv, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * adv)
        if valid is not None:
            policy = policy * valid
        value = (model.value(states) - returns).square().mean()
        return policy.mean() + cfg.value_coef * value - cfg.entropy * model.log_std.sum()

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
