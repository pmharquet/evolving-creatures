# Phase 4: sceneries and senses

**Criterion not met yet.** It asks for three lasting species with different strategies, all
sceneries taken together. The sceneries and the senses are ready; evolution has run in one so
far, the flat corridor of [phase 3](phase-3.md).

One run evolves in one scenery. To get other animals, change the scenery.

## Sceneries

A course is a 4 m wide corridor of 10 m blocks, drawn from a seed. Each block starts with 2 m of
flat landing, then holds one of the kinds of ground given to `--ground`. It gets harder until the
third block, since few creatures leave the first:

| Kind | Easiest | Hardest |
| :--- | :--- | :--- |
| `flat` | full grip | one fifth of the grip |
| `rough` | bumps of 2 cm | bumps of 20 cm |
| `up`, `down` | 3 degrees | 25 degrees |
| `steps` | 2 cm | 20 cm |
| `pool` | 3 m wide, 15 cm deep | 7.5 m wide, 1 m deep |

Every training world runs its own course. A creature is scored on 64 courses it has never seen,
the same ones for its whole generation.

**Water** is not a fluid simulation: each piece of a block gets buoyancy and drag. Flesh weighs as
much as the water it displaces, so a body neither floats nor sinks. Nothing is a fin: a flat block
pushes water with its wide faces and slips along the others.

## Senses

| Sense | What it tells | On screen |
| :--- | :--- | :--- |
| Eye | 8 rays over 90 degrees, up to 5 m: distance, water or not | an eye |
| Balance | which way is up, which way is ahead, rotation, acceleration | listed |
| Touch | how hard its block is pressed | listed |

A creature also feels its own body: joints, muscles, energy left. A sense belongs to a block, and
evolution adds, removes or moves it like any other part.

Balance works a little like the inner compass of migrating birds: with "up" alone, a creature
cannot tell that it is turning in circles. We measured no clear gain from it alone.

## Honest contacts

MuJoCo Warp's contacts between a heightfield and a body are tilted wherever the body lies across
a cell edge, even on level ground: a gait learned on a plane lost two thirds of its speed there.
`contacts.py` replaces them. Corners of a block sink into the ground, or ridges of the ground
sink into the block.

- On level relief, contacts are those of the plane.
- On bumps, steps and slopes, compared with an exact but slow search: none of 105 contacts missed,
  none invented, and 95% of depths within 0.5 mm.
- Speed: 0.6 to 0.8 million decisions per second with 2,048 worlds, against 0.7 to 1.2 on a plane.

## Try another scenery

```sh
uv run python -m evolving_creatures.evolution runs/hills --ground rough up down
uv run python -m evolving_creatures.evolution runs/lakes --ground pool
```
