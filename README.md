# Evolving creatures

3D creatures evolve their bodies through mutation and learn to use them through
reinforcement learning, on a procedural course, on a single RTX 5080.

- **Training** (Python): MuJoCo Warp for physics, PyTorch and PPO for the brains.
- **Archive**: SQLite for lineages, binary files for weights and replays.
- **Viewer** (Rust, Bevy): replays recorded motion, separate from training.

Work advances in phases, each closed by a measurable criterion. Phase 0, measuring training
speed, is done: see [the results](docs/phase-0.md).

## Setup

Needs an NVIDIA GPU with driver R580 or newer, and [uv](https://docs.astral.sh/uv/).

```sh
uv sync
uv run pytest
uv run ruff check .
```

Contribution rules are in [AGENTS.md](AGENTS.md).
