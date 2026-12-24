# Phase 2: the viewer

**Criterion met.** What the viewer draws is what was simulated. Over a full 60 s run, 3,000
frames, every segment is within 0.06 micrometers and 0.00002 degrees of the recorded state:
the rounding of 32-bit numbers, nothing more. The distance on screen at the end is the score.

![The ancestor in the viewer](viewer.jpg)

## How the match is checked

`tests/test_viewer.py` simulates a creature, saves a replay, and asks the viewer where its
parts end up. The viewer answers through the same systems and transform tree as its window.
The answer is compared with positions read directly from the simulator: segments, both ends of
every muscle, center of mass.

Two bodies are tested. The second has branches, tilted joints and organs listed out of order.
It caught a bug the ancestor could not show: MuJoCo lists segments depth first, so two limbs
were swapped.

## Replay files

One run per file, 229 KB for 60 s of the ancestor. A JSON header holds the genome, the course
seed, the score, where each organ sits and how much room it takes. Since phase 4, the heights
and the water of the course follow. Then comes one block of 32-bit numbers per frame:
segment positions and orientations, muscle activations, energy, center of mass. The exact
layout is described in `recording.py`.

- **50 frames per second, not 60.** The creature decides 50 times per second. Saving at that
  rate keeps every frame a state that really happened; 60 would mean inventing frames in
  between. The viewer blends neighbors for a smooth picture, and shows recorded frames
  untouched when paused.
- **The viewer knows nothing about physics.** Organ positions are computed once by Python, so
  a change in how bodies are built never needs a change in Rust.

Training writes the median run of the 64, the one whose distance is the score, to
`runs/<creature>-<seed>/median.replay`.

## What it shows

- Gray checkerboard with 50 cm squares, pale horizon, soft shadows.
- Translucent flesh over blue bones. Muscles go from blue at rest to red at full effort.
- Organs inside the flesh, each taking the room it really has: brain in pink, reserve in yellow,
  memory in purple, ear in orange, float in red. Eyes show their rays, orange on the ground and
  blue on water. Fins are blades, skin a thin sleeve.
- A black dot at the center of mass, and a ring on the ground right below it.
- Score, weight, distance, speed over the last second, energy left, organs of each kind. Dots
  show how hard each muscle pulls.

## Left for later phases

Lineages side by side, the evolutionary tree and opening a creature with a click need an
archive to read, which phase 5 creates.
