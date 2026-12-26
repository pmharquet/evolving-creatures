# Evolving creatures

3D creatures evolve their bodies through mutation and learn to use them through
reinforcement learning, on a procedural course, on a single RTX 5080.

- **Training** (Python): MuJoCo Warp for physics, PyTorch and PPO for the brains.
- **Archive**: SQLite for lineages, binary files for weights and replays.
- **Viewer** (Rust, Bevy): replays recorded motion, separate from training.

A creature is made of blocks of any size with a bone inside, muscles that run from bone to bone
over the joints, and three senses: eyes, balance and touch. Founders are drawn at random, and
nothing in the rules knows about legs, heads or symmetry.

## Setup

Needs an NVIDIA GPU with driver R580 or newer, and [uv](https://docs.astral.sh/uv/).

```sh
uv sync
uv run pytest
uv run ruff check .
```

Evolve bodies, generation after generation. Stop at any time; the same command resumes:

```sh
uv run python -m evolving_creatures.evolution runs/plain --generations 20 --ground flat
```

Each run has one scenery: a round `meadow` with food to find, or a corridor made of the kinds of
ground given: `flat`, `rough`, `up`, `down`, `steps` or `pool`. To get other animals, change the
scenery:

```sh
uv run python -m evolving_creatures.evolution runs/hills --generations 20 --ground rough up down
```

Few random bodies can live in a meadow. Start from creatures of other runs instead, with their
brains:

```sh
uv run python -m evolving_creatures.evolution runs/meadow --ground meadow \
  --from runs/plain/c12 runs/hills/c34
```

Teach one body to walk from scratch, here a quadruped that evolution never sees. It is the
reference for learning, since it surely can walk:

```sh
uv run python -m evolving_creatures.train creatures/quadruped.json
```

## Viewer

Needs [Rust](https://rustup.rs/), not the NVIDIA GPU. The first build takes about 10 minutes,
the next ones a few seconds.

```sh
cargo run --manifest-path viewer/Cargo.toml                       # follows the newest run, live
cargo run --manifest-path viewer/Cargo.toml -- runs/plain         # or this one
cargo run --manifest-path viewer/Cargo.toml -- path/to/run.replay # or plays a single file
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
| V | Show or hide what eyes see |
| PgUp, PgDn | Best creature of the next or previous generation |
| S | Best creature of the next species, in the same generation |
| L | Back to the newest one, live |
| T | Family tree of the run |
| Drag, wheel | Turn around, zoom |

`uv run pytest` also compares the viewer with the simulator, once the viewer is built.

Contribution rules are in [AGENTS.md](AGENTS.md).
