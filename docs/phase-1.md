# Phase 1: one creature that moves

**Criterion met.** The ancestor, two segments and one muscle, moves forward steadily on flat
ground. Six brains trained from scratch with six seeds all reach it.

> Creatures are made of blocks since [phase 3](phase-3.md), and the ancestor is gone. This page
> describes the first version, up to commit 9eff1f2.
>
> Phase 3 found that friction was too weak along diagonals, and that this gait lived off it.
> With exact friction the criterion still holds, at 2.07 to 2.85 m: see
> [Phase 3](phase-3.md#a-flaw-in-phase-1). The numbers below are the original ones.

"Steadily" was defined before tuning, on 64 starts of 60 s never seen in training: at least
95% of runs end ahead of their start, and at least 90% of 5 s windows move forward.

| Seed | Median distance | Worst tenth | Runs forward | 5 s windows forward | Energy spent |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 3.83 m | 3.50 m | 100% | 100% | 443 J |
| 1 | 3.79 m | 3.52 m | 100% | 100% | 423 J |
| 2 | 3.55 m | 3.18 m | 100% | 100% | 419 J |
| 3 | 3.23 m | 3.04 m | 100% | 100% | 371 J |
| 4 | 3.65 m | 3.44 m | 100% | 100% | 420 J |
| 5 | 3.80 m | 3.35 m | 100% | 100% | 418 J |

Each brain took 5 million decisions: 13 s of training and 6 s of evaluation with the GPU to
itself.

## The ancestor

A V lying flat, tip forward: two 0.5 kg segments 55 cm long, a vertical hinge at the tip, a
300 N muscle inside the V and a spring that reopens it. It closes sharply and reopens about
twice a second.

The first idea, two identical segments in a straight line, cannot work. Among 2,048
contraction rhythms, none moved it faster than 1 cm/s: a symmetric body with one muscle pushes
as much forward as backward. The V is symmetric left to right, which keeps it straight, but
not front to back, which lets it advance. It has no sense of direction, so the shape alone
must hold its course.

## What made learning work

- **Noise with memory.** Fresh noise every 20 ms averages out before a muscle reacts, so the
  creature never tried a real contraction. 90% of the noise now carries over.
- **A body many reflexes can drive.** The ancestor has neither clock nor memory, so its rhythm
  must come from a reflex on the joint angle. Bodies were chosen by how many random reflexes
  moved them, not by their single best one.
- **A lighter energy penalty**, 0.0001 per watt instead of 0.002. The heavier one taught
  creatures to lie still. The 500 J limit already rewards economy.
  [Phase 4](phase-4.md#paying-for-effort-taught-small-eaters-to-lie-still) removed it altogether.

## Checks against cheating

- **Finer physics**: in plain MuJoCo with a 1 ms step instead of 5 ms, the six brains cover
  1.0 to 1.3 m in 20 s, the same pace. A finer step could not reveal the friction flaw, which
  both engines share.
- **Rolling**: a straight body pushed at 1 m/s rolled 60 m for free. The ground now resists
  rolling, and the same push stops after about a meter.
- **Tilted births**: a perfectly upright start let bodies balance on edge, which never happens
  in practice. Every start is now slightly tilted.

## Consequences for the next phases

- Evolution must reject bodies that fold onto themselves: joints do not stop a child segment
  from passing through its parent.
- The genome holds segments, muscles, brains and reserves. Other organs come with the phases
  that give them an effect.
- The ancestor spends 370 to 443 of its 500 J in 60 s, so energy will soon limit faster
  descendants.
- Segments weigh 0.14 kg per liter, set by the ancestor's 0.5 kg. In phase 4, everything will
  float.

## Reproduce

```sh
uv run python -m evolving_creatures.train creatures/ancestor.json --seeds 0 1 2 3 4 5
```

Brains, genomes and scores are written to `runs/`.
