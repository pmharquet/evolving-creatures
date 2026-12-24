# Evolving creatures

3D creatures evolve their bodies through mutation and learn to use them through
reinforcement learning, on a procedural course, on a single RTX 5080.

- **Training** (Python): MuJoCo Warp for physics, PyTorch and PPO for the brains.
- **Archive**: SQLite for lineages, binary files for weights and replays.
- **Viewer** (Rust, Bevy): replays recorded motion, separate from training.

Work advances in phases, each closed by a measurable criterion. Current phase:
**0, measuring training speed**.

Contribution rules are in [AGENTS.md](AGENTS.md).
