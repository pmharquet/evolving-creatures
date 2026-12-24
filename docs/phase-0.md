# Phase 0: training speed

**Criterion met.** The hardest V1 body reaches about 220,000 decisions per second in short
runs and 170,000 over a full life, learning included. The target was 100,000.

Measured on 2026-12-24 with an RTX 5080 (driver 617.14) on Windows 11, desktop in use,
MuJoCo Warp 4.2.0, Warp 1.20.1 and PyTorch 2.16.0. One decision is four physics steps of
5 ms. Each case runs 2,048 worlds with PPO: 24 decisions per rollout, 4 epochs of 4
minibatches.

| Body | Ground | Decisions/s | Learning share | Evaluation, 64 courses of 60 s | GPU memory |
| --- | --- | ---: | ---: | ---: | ---: |
| 2 segments, 1 muscle | Flat | 438,000 | 64% | 4.7 s | 0.4 GB |
| 6 segments, 10 muscles | Flat | 545,000 | 59% | 3.1 s | 0.2 GB |
| 12 segments, 22 muscles | Flat | 665,000 | 50% | 3.5 s | 0.3 GB |
| 2 segments, 1 eye | Relief | 305,000 | 24% | 12.6 s | 0.5 GB |
| 6 segments, 2 eyes | Relief | 278,000 | 32% | 12.1 s | 0.7 GB |
| 12 segments, 4 eyes | Relief | 221,000 | 24% | 11.8 s | 0.9 GB |

Relief cases also have an inner ear and skin on every segment. Rates moved by up to 25%
between two runs, so small gaps between bodies mean nothing.

## What could have broken the result

All on the 12-segment body with relief:

- **Moving creatures**: 233,000 decisions/s with muscles switched fully on or off at random.
- **A full life**: 170,000 decisions/s over 5 million decisions (29 s).
- **A stricter solver** (20 iterations instead of 5): 169,000, the same as the full life.
- **Contact limits**: never reached, and no unstable episode in any run.
- **World count**: 107,000 with 1,024 worlds, 225,000 with 4,096, 254,000 with 8,192. More
  than 2,048 worlds brings little.

## Cost of a new body

Compilation depends on the number of segments, not on the shape. Starting from an empty
cache, the first body took 14 s and each new segment count 3 to 9 s. A different shape with
a known segment count took 0.5 s or less. The cache is kept on disk, so each segment count
is paid for once.

## Updated budget

Worst case, from the full-life rate: 12 s of learning for 2 million decisions, 12 s of
evaluation and under 1 s of setup.

| Brain | Decisions per life | Time per creature | Creatures per day |
| --- | ---: | ---: | ---: |
| Inherited | 2 million | 25 s | 3,400 |
| Blank | 5 million | 42 s | 2,000 |

## Consequences for the next phases

- **Eyes use our own code.** MuJoCo Warp's rangefinder took 28 of the 31 ms of a decision on
  relief. `GroundRays` reads the heightfield directly, once per decision. It sees the ground
  only, not the creature's own body.
- **Speed is no longer the risk, learning is.** With this simple reward, 5 million decisions
  taught creatures to save energy by barely moving, not to walk. Phase 1 must fix the reward
  and exploration before 2 million decisions per life can be trusted.
- **Evaluation now costs as much as learning.** 64 worlds leave the GPU mostly idle.

Not measured: water, which does not exist yet.

## Reproduce

```sh
uv run python bench/phase0.py                                           # the table
uv run python bench/phase0.py --segments 12 --ground relief --agitated  # moving creatures
uv run python bench/phase0.py --segments 12 --ground relief --worlds 1024 4096 8192
uv run python bench/phase0.py --cold                                    # empty kernel cache
```

Run one measurement at a time: parallel runs share the GPU and distort each other.
