# Evolving creatures

3D creatures evolve their bodies through mutation and learn to use them through
reinforcement learning, on a procedural course, on a single RTX 5080.

- **Training** (Python): MuJoCo Warp for physics, PyTorch and PPO for the brains.
- **Archive**: SQLite for lineages, binary files for weights and replays.
- **Viewer** (Rust, Bevy): replays recorded motion, separate from training.

Work advances in phases, each closed by a measurable criterion:

- [Phase 0](docs/phase-0.md), training speed: done.
- [Phase 1](docs/phase-1.md), one creature that moves on flat ground: done.
- [Phase 2](docs/phase-2.md), the viewer: done.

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

Evolve its body, generation after generation. Stop at any time; the same command resumes:

```sh
uv run python -m evolving_creatures.evolution runs/islands --generations 20
uv run python -m evolving_creatures.evolution runs/flat --generations 20 --ground endless
```

The first one evolves four islands (plain, hills, stairs, lakes), the second an endless flat ground.

## Viewer

Needs [Rust](https://rustup.rs/), not the NVIDIA GPU. The first build takes about 10 minutes,
the next ones a few seconds.

```sh
cargo run --manifest-path viewer/Cargo.toml                       # newest replay in runs/
cargo run --manifest-path viewer/Cargo.toml -- path/to/run.replay
cargo test --manifest-path viewer/Cargo.toml
```

| Key | Action |
| :--- | :--- |
| Space | Play or pause |
| Left, Right | Previous or next recorded frame |
| Up, Down | Speed, from x0.1 to x4 |
| Home | Back to the start |
| F | Follow the creature, or let the camera free |
| C | Show or hide the center of mass |
| Drag, wheel | Turn around, zoom |

`uv run pytest` also compares the viewer with the simulator, once the viewer is built.

Contribution rules are in [AGENTS.md](AGENTS.md).
