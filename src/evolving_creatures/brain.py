"""Brains that follow their body: files on disk, and weights handed from parent to child."""

from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch
from torch import nn

from .ppo import BASE_NEURONS, MEMORY, NEURONS_PER_BRAIN, ActorCritic

NEW_MUSCLE = -2.0  # output of a muscle never used before: about 5% activation
OPEN_MIND = 0.3  # least exploration a child starts with, however settled its parent was
SHORT_MEMORY = 100_000  # decisions; how firmly a child holds to its parent's input statistics


@dataclass(frozen=True)
class Wiring:
    """What each input, output and block of neurons stands for, by organ id."""

    senses: tuple[str, ...]
    states: tuple[str, ...]  # what the critic sees
    outputs: tuple[str, ...]
    brains: tuple[str, ...]
    memory: str | None = None
    # For brains that also act on the mirror image of what they sense: for each sense, the
    # position and sign of the same one on the other side, then the position of each muscle's twin.
    mirror: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]] | None = None

    @property
    def inputs(self) -> tuple[str, ...]:
        """What the actor sees: the senses, then what the memory holds."""
        return self.senses + self.remembered

    @property
    def remembered(self) -> tuple[str, ...]:
        return tuple(f"{self.memory}:{i}" for i in range(MEMORY)) if self.memory else ()

    @property
    def neurons(self) -> tuple[str, ...]:
        blocks = [("base", BASE_NEURONS), *((b, NEURONS_PER_BRAIN) for b in self.brains)]
        return tuple(f"{name}:{i}" for name, count in blocks for i in range(count))


@dataclass(frozen=True)
class Brain:
    """A trained network and its wiring."""

    wiring: Wiring
    weights: dict[str, torch.Tensor]

    @classmethod
    def of(cls, model: ActorCritic, wiring: Wiring) -> "Brain":
        return cls(wiring, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})

    def save(self, path: str | Path) -> None:
        torch.save({"wiring": asdict(self.wiring), "weights": self.weights}, path)

    @classmethod
    def load(cls, path: str | Path) -> "Brain":
        raw = torch.load(path, weights_only=True)
        return cls(Wiring(**raw["wiring"]), raw["weights"])

    def model(self) -> ActorCritic:
        """The very same network."""
        model = blank(self.wiring)
        model.load_state_dict(self.weights)
        return model


def blank(wiring: Wiring, initial_std: float = 0.6) -> ActorCritic:
    w = wiring
    return ActorCritic(
        len(w.senses),
        len(w.states),
        len(w.outputs),
        len(w.brains),
        initial_std=initial_std,
        memory=w.memory is not None,
        mirror=w.mirror,
    )


def keep_mirror(wiring: Wiring, old: Wiring) -> Wiring:
    """The wiring of a child whose body lost the symmetry that its parent's brain relies on.

    Half of what such a brain does comes from the mirror image: without it, a child whose body
    barely changed would be born with half a brain.
    """
    if wiring.mirror or not old.mirror:
        return wiring
    senses, signs, muscles = old.mirror
    twin = {name: old.senses[i] for name, i in zip(old.senses, senses, strict=True)}
    twin |= {name: old.outputs[i] for name, i in zip(old.outputs, muscles, strict=True)}
    sign = dict(zip(old.senses, signs, strict=True))

    def other(names: tuple[str, ...]) -> tuple[int, ...]:
        # New parts, and those whose twin is gone, stand for themselves.
        where = {name: i for i, name in enumerate(names)}
        return tuple(where.get(twin.get(name), i) for i, name in enumerate(names))

    signs = tuple(sign.get(name, 1) for name in wiring.senses)
    return replace(wiring, mirror=(other(wiring.senses), signs, other(wiring.outputs)))


@torch.no_grad()
def inherit(parent: Brain, wiring: Wiring) -> ActorCritic:
    """A child's network that behaves like its parent's in the first instant.

    Weights follow the ids of senses, muscles, brains and memory. New senses and new neurons have no
    effect yet, new muscles stay almost relaxed, and whatever a lost organ fed is dropped.
    """
    child, source, old = blank(wiring), parent.model(), parent.wiring
    senses = _matches(wiring.senses, old.senses)
    inputs = _matches(wiring.inputs, old.inputs)
    states = _matches(wiring.states, old.states)
    neurons = _matches(wiring.neurons, old.neurons)
    outputs = _matches(wiring.outputs, old.outputs)
    critic = _matches(range(child.critic[0].out_features), range(source.critic[0].out_features))
    value = _matches(range(1), range(1))

    for mine, theirs, rows, columns in (
        (child.actor[0], source.actor[0], neurons, inputs),
        (child.actor[2], source.actor[2], neurons, neurons),
        (child.actor[4], source.actor[4], outputs, neurons),
        (child.critic[0], source.critic[0], critic, states),
        (child.critic[2], source.critic[2], critic, critic),
        (child.critic[4], source.critic[4], value, critic),
    ):
        _graft(mine, theirs, rows, columns)
    for mine, theirs, columns in (
        (child.obs_norm, source.obs_norm, senses),
        (child.state_norm, source.state_norm, states),
    ):
        for name in ("mean", "var", "count"):
            getattr(mine, name)[columns[0]] = getattr(theirs, name)[columns[1]]
        mine.count.clamp_(max=SHORT_MEMORY)

    if wiring.memory and wiring.memory == old.memory:
        # Its three gates are stacked in the same matrices, and none depends on the senses' order.
        for name, weight in child.memory.named_parameters():
            theirs = getattr(source.memory, name)
            if name == "weight_ih_l0":
                weight.zero_()
                weight[:, senses[0]] = theirs[:, senses[1]]
            else:
                weight.copy_(theirs)

    created = torch.ones(len(wiring.outputs), dtype=torch.bool)
    created[outputs[0]] = False
    child.actor[4].weight[created] = 0.0
    child.actor[4].bias[created] = NEW_MUSCLE
    child.log_std[outputs[0]] = source.log_std[outputs[1]].clamp(min=torch.tensor(OPEN_MIND).log())
    return child


def _matches(mine, theirs) -> tuple[torch.Tensor, torch.Tensor]:
    """Positions of the names both sides share."""
    where = {name: i for i, name in enumerate(theirs)}
    pairs = [(i, where[name]) for i, name in enumerate(mine) if name in where]
    return tuple(torch.tensor(pairs, dtype=torch.long).reshape(-1, 2).T)


def _graft(mine: nn.Linear, theirs: nn.Linear, rows, columns) -> None:
    """Copy shared connections. Kept neurons ignore new inputs; new neurons stay random."""
    mine.weight[rows[0]] = 0.0
    mine.weight[rows[0][:, None], columns[0]] = theirs.weight[rows[1][:, None], columns[1]]
    mine.bias[rows[0]] = theirs.bias[rows[1]]
