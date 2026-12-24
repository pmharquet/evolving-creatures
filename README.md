# Evolving creatures

3D creatures evolve their bodies through mutation and learn to use them through
reinforcement learning, on a procedural course, on a single RTX 5080.

- **Training** (Python): MuJoCo Warp for physics, PyTorch and PPO for the brains.
- **Archive**: SQLite for lineages, binary files for weights and replays.
- **Viewer** (Rust, Bevy): replays recorded motion, separate from training.

Work advances in phases, each closed by a measurable criterion:

- [Phase 0](docs/phase-0.md), training speed: done.
- [Phase 1](docs/phase-1.md), one creature that moves on flat ground: done.

## Setup

Needs an NVIDIA GPU with driver R580 or newer, and [uv](https://docs.astral.sh/uv/).

```sh
uv sync
uv run pytest
uv run ruff check .
```

Train the ancestor, a two-segment creature, from scratch (about 30 s per seed):

```sh
uv run python -m evolving_creatures.train creatures/ancestor.json
```

Contribution rules are in [AGENTS.md](AGENTS.md).
