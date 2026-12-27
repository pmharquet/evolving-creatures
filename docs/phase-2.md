# Phase 2: the viewer

**Criterion met.** What the viewer draws is what was simulated. Over a full 60 s run, 3,000
frames, every block is within 0.06 micrometers and 0.00002 degrees of the recorded state:
the rounding of 32-bit numbers, nothing more. The distance on screen at the end is the score.

![A creature in the viewer](viewer.jpg)

## How the match is checked

`tests/test_viewer.py` simulates a creature, saves a replay, and asks the viewer where its
parts end up. The viewer answers through the same systems and transform tree as its window.
The answer is compared with positions read directly from the simulator: blocks, the four points
each muscle goes through, center of mass.

Two bodies are tested. The second has branches, tilted joints and parts listed out of order.
It caught a bug a simple chain could not show: MuJoCo lists bodies depth first, so two limbs
were swapped.

## Replay files

One run per file. A JSON header holds the genome, the course seed, the score, and where bones,
muscles and eyes sit in their blocks. The heights and the water of the course follow. Then comes
one group of 32-bit numbers per frame: positions and orientations of the blocks, muscle
activations, energy, center of mass, what eyes see. The exact layout is described in
`recording.py`.

- **50 frames per second, not 60.** The creature decides 50 times per second. Saving at that
  rate keeps every frame a state that really happened; 60 would mean inventing frames in
  between. The viewer blends neighbors for a smooth picture, and shows recorded frames
  untouched when paused.
- **The viewer knows nothing about physics.** Bones and muscle paths are computed once by Python, so
  a change in how bodies are built never needs a change in Rust.

Training writes the median run of the 64, the one whose distance is the score, to
`runs/<creature>-<seed>/median.replay`.

## Following an evolution

Open the viewer without a file and it follows the newest run by itself, whether evolution is still
running or not. It looks at the run's folder every second:

- The panel on the right tells how far the run has got: the generation, how many creatures are
  born in it, and how long is left. After 10 minutes without a birth, it says that the run has
  stopped.
- Below, it lists the best creature of each generation. The newest one is on stage, and under its
  line come the species of that generation, each with its best creature.
- A creature is filmed as soon as it does better than all others of its species in its generation,
  so there is no need to wait for the end of a generation. The best of all takes the stage at once.
- Clicking a line stays on its creature, and so do `PgUp` and `PgDn` for generations and `S` for
  species. From then on, nothing changes by itself: if a better creature of the same species is
  born, its line shows it, and another click brings it on stage. Changing generation keeps the
  species where it exists. `L` or the **Live** button follows the newest again. Pausing keeps the
  creature on stage too.
- When another run starts, the viewer moves to it.

Creatures that inherited the same blocks are of one **species**. Gaining or losing a block starts
another; a change of size, of joint or of muscles does not. Species are numbered in the order they
appeared, and keep their number for the whole run. This is only for the eye: evolution does not look
at species. In the two runs measured, there were 12 to 24 of them per generation after the founders.
Two other definitions were tried: by first ancestor, all creatures soon were of one species or two;
with muscles as well, almost every other creature had its own.

Nothing tells the viewer what to show: it reads the headers of the replays, which hold the genome
and the score, `progress.json`, which evolution writes in the run's folder after each birth, and the
archive of the run for the family tree.

## The family tree

`T`, or the **Tree** button, shows every creature ever born in the run, from left to right in order
of birth. It works on finished runs, and grows after each birth on live ones.

![The family tree of 576 creatures](tree.jpg)

- A line goes from each creature to its children. The line of the best creature of the run is on top,
  and the founders who never had a child are at the bottom.
- The further a creature goes, the darker and larger its dot. A ring marks one that gained or lost a
  block.
- In red, the creature on stage and all its ancestors, or those of the creature under the pointer,
  whose score, body and mutations are then told.
- A click puts a creature on stage. Only the best of each species in each generation are filmed; the
  others say "Not filmed".
- The wheel zooms, dragging moves the tree, `T` or `Esc` closes it.

The viewer reads the tree from `archive.db`, where evolution already stores each birth, so nothing
more has to be saved. It opens the file for reading only, and never makes evolution wait for more
than a moment.

## What it shows

![A whole meadow, cut where its walls stand](cut.jpg)

- A lawn mown in squares of 50 cm, to judge distances by eye. Blades are thinner far away, and lie
  down where a block presses on them. They are only drawn: no creature feels them.
- The ground stops where creatures are stopped, at the walls of a meadow or of a corridor, and shows
  its earth there. A replay recorded without a course has no edge.
- Ponds and pools, bluer where they are deep. Food is a ripe fruit as large as what creatures touch;
  under water, a stalk holds it. It disappears once eaten.
- Pale see-through blocks with fine edges, blue bones inside.
- Muscles that hug the bones, each in one curved piece: a red belly that thins out into a pale
  tendon at both ends. When a muscle pulls, its belly brightens; as it gets shorter, it gets
  thicker, and its tendons keep their length. The curve rounds off the four points of the
  simulated cable, and keeps its two ends and the middle of its passage beside the joint.
- Eyes, sunk in their block. Their rays are hidden until asked for, orange on the ground and blue
  on water. Balance and touch cannot be seen, so the panel lists them.
- On demand, a black dot at the center of mass and a ring on the ground right below it.
- Score, weight, distance, speed over the last second, energy left, parts of the body. Dots show
  how hard each muscle pulls.

Light, ground, water, food and creatures share one shader, `look.wesl`. A frame takes 10 to 15% longer
than with the gray tiles it replaced.

## Sources

- The look comes from the greenhouse of the author's portfolio, without its buildings.
- Even spread of the blades: Martin Roberts, [The Unreasonable Effectiveness of Quasirandom
  Sequences](https://extremelearning.com.au/unreasonable-effectiveness-of-quasirandom-sequences/),
  2018.
- Random numbers of the shader: Mark Jarzynski and Marc Olano, [Hash Functions for GPU
  Rendering](https://jcgt.org/published/0009/03/02/), JCGT 9(3), 2020.
- Filmic curve: Krzysztof Narkowicz, [ACES Filmic Tone Mapping
  Curve](https://knarkowicz.wordpress.com/2016/01/06/aces-filmic-tone-mapping-curve/), 2016.

## Left for later phases

Showing several creatures or several lineages side by side belongs to phase 5.
