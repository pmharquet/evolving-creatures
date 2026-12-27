"""Brains that follow their body: files on disk, and weights handed from parent to child."""

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from types import MappingProxyType

import torch

from .ppo import ActorCritic

NEW_MUSCLE = -2.0  # output of a muscle never used before: about 5% activation
OPEN_MIND = 0.3  # least exploration a child starts with, however settled its parent was
OLD_HABITS = 100_000  # decisions; how much what senses said in another scenery still counts


@dataclass(frozen=True)
class Wiring:
    """What each input and output stands for, by the id of a part of the body."""

    senses: tuple[str, ...]
    states: tuple[str, ...]  # what the critic sees
    outputs: tuple[str, ...]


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
    sizes = len(wiring.senses), len(wiring.states), len(wiring.outputs)
    return ActorCritic(*sizes, initial_std=initial_std)


@torch.no_grad()
def inherit(
    parent: Brain,
    wiring: Wiring,
    moved: bool = False,
    twins: Mapping[str, str] = MappingProxyType({}),
) -> ActorCritic:
    """A child's network that behaves like its parent's in the first instant.

    Weights follow the ids of senses and muscles. New senses have no effect yet, new muscles
    stay almost relaxed unless they are `twins` of an old one, which they then follow, and
    whatever a lost part fed is dropped. What a sense usually says is
    settled by the first creature that had it: children learn from thousands of births at once,
    whose jolts would otherwise change how they read every sense, and with it all they do.
    A creature that `moved` to another scenery can learn it again there.
    """
    child, source, old = blank(wiring), parent.model(), parent.wiring
    senses = _matches(wiring.senses, old.senses)
    states = _matches(wiring.states, old.states)
    commands = list(wiring.outputs)
    for i, name in enumerate(commands):
        while name not in old.outputs and name in twins:
            name = twins[name]
        commands[i] = name
    outputs = _matches(commands, old.outputs)
    for name in ("actor", "critic"):
        getattr(child, name)[2].load_state_dict(getattr(source, name)[2].state_dict())
    child.critic[4].load_state_dict(source.critic[4].state_dict())
    for mine, theirs, columns in (
        (child.actor[0], source.actor[0], senses),
        (child.critic[0], source.critic[0], states),
    ):
        mine.weight.zero_()
        mine.weight[:, columns[0]] = theirs.weight[:, columns[1]]
        mine.bias.copy_(theirs.bias)
    for mine, theirs, columns in (
        (child.obs_norm, source.obs_norm, senses),
        (child.state_norm, source.state_norm, states),
    ):
        for name in ("mean", "var"):
            getattr(mine, name)[columns[0]] = getattr(theirs, name)[columns[1]]
        mine.count[columns[0]] = OLD_HABITS if moved else torch.inf

    created = torch.ones(len(wiring.outputs), dtype=torch.bool)
    created[outputs[0]] = False
    child.actor[4].weight[outputs[0]] = source.actor[4].weight[outputs[1]]
    child.actor[4].bias[outputs[0]] = source.actor[4].bias[outputs[1]]
    child.actor[4].weight[created] = 0.0
    child.actor[4].bias[created] = NEW_MUSCLE
    child.log_std[outputs[0]] = source.log_std[outputs[1]].clamp(min=torch.tensor(OPEN_MIND).log())
    return child


def _matches(mine, theirs) -> tuple[torch.Tensor, torch.Tensor]:
    """Positions of the names both sides share."""
    where = {name: i for i, name in enumerate(theirs)}
    pairs = [(i, where[name]) for i, name in enumerate(mine) if name in where]
    return tuple(torch.tensor(pairs, dtype=torch.long).reshape(-1, 2).T)
