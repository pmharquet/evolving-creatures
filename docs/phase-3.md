# Phase 3: evolution

Bodies evolve on flat ground, from random blocks. The criterion was that the median score doubles
within 20 generations: it did in one, and was 34 times higher after eight.

| Generation | Population median | Best | Families alive | Blocks | Weight |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.24 m | 3.46 m | 64 | 4.0 | 5.0 kg |
| 1 | 1.04 m | 6.16 m | 13 | 4.9 | 7.3 kg |
| 2 | 3.96 m | 7.72 m | 2 | 4.4 | 4.9 kg |
| 3 | 6.22 m | 8.15 m | 2 | 4.2 | 4.8 kg |
| 4 | 6.75 m | 9.19 m | 1 | 4.1 | 4.7 kg |
| 5 | 6.85 m | 9.19 m | 1 | 4.2 | 4.6 kg |
| 6 | 6.57 m | 9.75 m | 1 | 4.2 | 4.6 kg |
| 7 | 6.82 m | 10.64 m | 1 | 4.2 | 4.7 kg |
| 8 | **8.92 m** | 12.83 m | 1 | 4.4 | 5.7 kg |

576 creatures, about 22 minutes per generation. Scores are distances covered in 60 s, in a 4 m
wide corridor whose grip changes along the way.

Selection keeps lucky scores, so generation 0 and the living population were scored again on
courses that no generation had seen: 0.26 m and 8.86 m. The three best also ran for 20 s with
physics five times finer, and went 4 to 9% further.

![Two random founders, the founder of the winning family, and the champion of generation 8](evolved.jpg)

From left to right: two of the 64 random founders, the one whose family won (4 blocks, 6 muscles,
3.46 m), and its descendant c571, 21 births later (4 blocks, 5 muscles, 12.83 m). It shuffles
forward: two blocks stand upright at the back and rock, one reaches the ground in front. Its
lineage lost three muscles and gained two, and more than half of its progress came with births
that only tuned sizes, forces or angles.

**One family takes everything, and keeps its shape.** The founder that learned best had outlived
all others by generation 4. Its descendants refine that body without changing its plan: see
[Why bodies keep their shape](#why-bodies-keep-their-shape).

## Blocks, bones, muscles, three senses

A first version piled up organs: brains, reserves, memory, floats, fins, skin. It evolved well,
from 2.52 to 5.99 m in four generations, but its bodies made no sense to look at, and rules such
as mirrored limbs, repeated parts and separate islands decided what could appear. It was replaced.

- A body is a tree of **blocks** of any size. Each has a bone inside, and turns around a hinge
  on the block that carries it.
- A **muscle** starts on one bone, passes the joint and ends on the next. It can only pull.
- Three **senses**: eye, balance, touch. See [phase 4](phase-4.md#senses).

Mutations change, add or remove one of these, and nothing else. They know nothing of legs, heads,
left or right. Since the [second evolution](#a-second-evolution-new-blocks-start-small), a new block
starts at 40% of the dimensions founders get, and sizes vary more from parent to child.

**A limb can also be copied whole**, or lost whole: a block, all it carries, and the muscles that move
them. The copy is a mirror image across one of the three middles of the block that holds both, or grows
anywhere else on it. It starts at half the size of the first. This allows pairs of limbs without asking
for any: a copy that does not help is dropped. It came with
[one body, polished over and over](phase-4.md#one-body-polished-over-and-over).

## How a generation works

The first generation is 64 random bodies of 2 to 6 blocks. Later ones are 64 children, four at a
time on the GPU:

1. The parent is drawn from the half of the living creatures that brings the most that better ones
   do not, see below.
2. The body gets one to three mutations. A body that breaks a rule is drawn again.
3. The child inherits the parent's brain and trains for 12 million decisions, 67 hours of its time.
4. Its score is the median distance of 256 runs of 60 s, on the same 256 courses for all creatures
   of all generations. Training never sees them.
5. It joins the population, and the creature that brings the least leaves.

**Creatures compete with those that live like them, on the same skeleton.** Each life is summed up in a
few numbers: how it moves, and in a meadow where it finds its food
([ways.py](../src/evolving_creatures/ways.py)). Bodies are compared by the blocks they inherited from the
same ancestor, which count by their length: two unrelated bodies are as far from each other as two
opposite ways of living. A creature is worth its score, times the mean gap to the three creatures most
like it among those that do better. So one with a better twin leaves first, however good it is, and a
clumsy one can stay as long as nobody does better in its own way or with its own skeleton. Nothing sets
how many of either there should be, nor which ones.

**One birth in four can be a new kind of body** (`--newcomers`): half are random, half are living
bodies changed beyond recognition, with two to four large changes among a full-size block added, a
block cut with all it carries, and a block with other dimensions. All start with a blank brain, so
that bodies are compared, and not what their ancestors learned.

**The evolutions below used other rules.** The parent was the best of four creatures drawn at random,
the oldest one left, and each generation was scored on 64 courses of its own. Children trained for 3
million decisions, and those whose muscles had changed lived a second life from a blank brain, 6
million long, to keep the better one. In the third evolution,
newcomers had a shelter: for three generations, a wave of 16 only competed with itself.

A child can become a parent as soon as it has joined. A score that beats all living creatures is only
trusted once physics five times finer confirms it; none was rejected. Every creature ever born stays
in `archive.db`.

Species are not used to select anything. The viewer only tells them apart to show them; see
[phase 2](phase-2.md#following-an-evolution).

## What made learning work

The first random bodies learned nothing: 0.29 m in 60 s for the best. A plain quadruped,
`creatures/quadruped.json`, learned nothing either, so bodies were not to blame. Evolution never
sees it; it is there to check learning.

- **Strength relative to weight.** Muscles that hug bones have a lever of about 2 cm, and could not
  lift the body. Their strength is now drawn as a torque: 3 to 20 times what holds the whole
  body up.
- **Muscles in pairs.** A new block comes with two opposed muscles, since a muscle cannot push.
  Evolution may then remove one.
- **A rhythm.** Every brain gets slow waves at 1, 2 and 3 Hz, like the nerve circuits that pace
  walking in animals. Without it, the quadruped stops at 0.85 m.
- **The first 2 s do not count** when a newborn picks its first reflex. The winners used to throw
  themselves forward, then lie down. With the rhythm, the quadruped went from 0.9 m to 7 m or
  more on most seeds.
- **No time lost lying down.** Training ends a life that has not progressed 15 cm in 3 s.
- **An adaptive learning pace.** Strong reflexes were erased by the very first update. The learning
  rate now starts low and follows how much each update changes the behavior.

**The 7 m do not come back.** Measured again later, with 6 million decisions, the same quadruped covers
0.3 m, the median of 11 seeds, and only one goes past 1 m (3.8 m). The version of the code that had
these changes first does no better. Learning from a blank brain is still weak.

## A flaw in phase 1

MuJoCo approximates friction with a pyramid by default, so a body slides up to a third further
along a diagonal than straight ahead. The first ancestor's published gait lived off that
difference: with friction equal in every direction, the same body learned nothing.

Two changes brought it back, with the same body:

- **Exact friction**: `cone="elliptic"`, checked by sliding a body in several directions.
- **A birth reflex**: a blank brain now starts with the best of 2,048 random reflexes instead
  of doing nothing. Exploration around stillness never found an honest gait.

The phase 1 criterion was measured again, on six seeds and 64 starts of 60 s:

| Seed | Median distance | Runs forward | 5 s windows forward |
| ---: | ---: | ---: | ---: |
| 0 | 2.37 m | 100% | 100% |
| 1 | 2.65 m | 100% | 100% |
| 2 | 2.10 m | 100% | 100% |
| 3 | 2.85 m | 100% | 99% |
| 4 | 2.42 m | 100% | 100% |
| 5 | 2.07 m | 100% | 100% |

## Inheritance or a blank start

| Child | Children | Parent's brain | Blank brain | Inheritance does better |
| :--- | ---: | ---: | ---: | ---: |
| Same muscles as its parent | 32, picked at random | **6.39 m** | 1.60 m | 31 of 32 |
| Muscles added or removed | 199, all of them | 0.90 m | 1.30 m | 105 of 199 |

Distances are medians. A blank brain trains for 6 million decisions, an inherited one for 3.

Inheritance is what makes scores climb, as long as muscles stay the same. Once they change, it is
no better than starting again, which is why these children lived both lives.

**A flaw found later**, which every run above had. A brain reads each sense relative to what it
usually says. A child soon forgot its parent's habits and took its own, from thousands of births at
once, whose jolts make some senses vary 13 times more than usual. That alone, without learning
anything, changed all it did: after one update, c577 went from 14.5 m to 7.3 m, and needed a third
of its life to recover. Inherited senses now keep the habits of the first creature that had them;
only new senses learn theirs.

Mutated children of c571, c574 and c577, each reared both ways, scored on 256 lives:

| Children | At birth | Before | Now | Better now |
| :--- | ---: | ---: | ---: | ---: |
| Same muscles, 17 | 11.7 m | 11.8 m | 11.7 m | 10 of 17 |
| Muscles changed, 19 | 6.3 m | 6.9 m | 8.0 m | 12 of 19 |

The gain is mostly on children whose muscles changed, and could still be luck (1.2 m, give or take
0.8). In a [meadow](phase-4.md), where learning takes longer, it is clearer. The first table was not
measured again.

## Why bodies keep their shape

How far children go, compared with their parent, when that parent covers more than 3 m:

| Change | Children | Share of the parent's distance | Reach 90% of it |
| :--- | ---: | ---: | ---: |
| Sizes, forces, angles or senses only | 272 | 97% | 63% |
| A muscle added or removed | 89 | 85% | 45% |
| A block added | 84 | 18% | 5% |
| A block removed | 11 | 2% | 0% |

A new block arrives at full size with two strong muscles, and breaks the gait it is added to. The
child then competes with cousins that walk well, and leaves no descendants. Evolution can tune a
body, but hardly ever change its plan: the champion has the 4 blocks of its founder.

## A second evolution: new blocks start small

Same 64 founders, same course, two changes: a new block starts at 40% of its dimensions, with
muscles weakened to match, and the size of a block varies by about a quarter from parent to child.

| Generation | Median, first run | Median, small blocks | Best, first run | Best, small blocks | Blocks, first run | Blocks, small blocks |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.24 m | 0.24 m | 3.46 m | 3.46 m | 4.0 | 4.0 |
| 2 | 3.96 m | 4.98 m | 7.72 m | 8.13 m | 4.4 | 5.2 |
| 4 | 6.75 m | 6.57 m | 9.19 m | 10.96 m | 4.1 | 4.3 |
| 6 | 6.57 m | 10.54 m | 9.75 m | 12.53 m | 4.2 | 4.7 |
| 8 | 8.92 m | **12.54 m** | 12.83 m | **14.85 m** | 4.4 | 5.6 |

On courses that no generation had seen, the living population covers 12.36 m (8.86 m in the first
run). The three best also ran for 20 s with physics five times finer, and went 6 to 13% further.

![The founder, then the champions of generations 4, 6 and 8](buds.jpg)

From left to right: the founder, then the champions of generations 4, 6 and 8, with 4, 4, 5 and 6
blocks. The new ones are the small limb raised in front, and a tiny one on the upright block.

**Gaining a block no longer ruins a child.** Compared with a parent that covers more than 3 m:

| Rule | Children with one more block | Share of the parent's distance | Reach 90% of it | Beat it |
| :--- | ---: | ---: | ---: | ---: |
| Full size | 82 | 18% | 4% | 0% |
| Small | 85 | 75% | 35% | 13% |

In the first run, 43 of the 64 living creatures ended with the blocks of their founder, and nothing
more. Here, 57 have gained one to four.

**But these blocks do not help yet.** In the replays of three of the best creatures, no new block
ever touches the ground. The best creatures of twelve species lost their new blocks, kept their
brain, and learned for as long again as the same creatures left whole. On new courses:

| | Median of the 12 | Range | Goes further |
| :--- | ---: | ---: | ---: |
| With their new blocks | 12.7 m | 11.8 to 14.8 m | 6 of 12 |
| Without them | 13.4 m | 9.8 to 14.1 m | 6 of 12 |

New blocks survive because they do no harm. In the line of the champion, the two births that
brought one account for 0.9 m of the 11.4 m gained; most came from fine tuning. One run for each
rule cannot tell whether small blocks caused the higher scores, or whether this run was luckier.

**Still one family.** Everything alive descends from the same founder as in the first run, and
shuffles forward the same way. The others hardly had a chance: 49 of the 64 founders never had a
child. Luck has a large part in it: children of the founder c16 reached 7.5 m here,
and only 0.7 m in the first run.

## A third evolution: a shelter for newcomers

Same 64 founders and same course as the second one, with one birth in four kept for newcomers.

| Generation | Median, no shelter | Median, outside the shelter | Best, no shelter | Best, outside | Best, inside |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 4.98 m | 3.06 m | 8.13 m | 7.75 m | 7.53 m |
| 3 | 5.90 m | 4.66 m | 10.00 m | 8.49 m | **12.93 m** |
| 4 | 6.57 m | 6.50 m | 10.96 m | 11.85 m | 2.09 m |
| 6 | 10.54 m | 8.54 m | 12.53 m | 13.10 m | 4.19 m |
| 8 | **12.54 m** | 9.65 m | **14.85 m** | 14.38 m | 2.52 m |
| 9 | | 9.39 m | | 14.47 m | 4.15 m |

On courses that no generation had seen, the creatures outside the shelter cover 7.66 m, against
12.36 m without a shelter. The best three went as far, within 1%, for 20 s with physics five times
finer.

![The champion of the second evolution, and that of the third](shelter.jpg)

Left, the champion without a shelter: 6 blocks, 9 kg, close to the ground. Right, the champion with
one: 9 blocks, 22 kg, on long legs. Each picture is framed on its animal.

**A newcomer took over.** The random body c87, born in the first wave, covered 2.1 m. Its line
reached 7.5 m, then 12.9 m, before it left the shelter. Three generations later it held 94% of
births, and the family that won both earlier runs was gone.

**But only the first wave got through.** Waves 2 and 3 ended at 4.2 m at best, while the others
already covered 8 to 9 m. Two children were born to the second wave after it left. Three generations
are enough at the start of a run, not later.

**And one family still wins everything.** The shelter changes which one, not how many. A tournament
of 4 among 64 spreads the best line to everyone in about 4 generations (Goldberg and Deb), and only
in 6 with 576 creatures: a larger population would not solve it. Creatures that compete only with
those that resemble them might.

## Limits

- One run for each rule, one seed, one scenery.
- Evolution found one body, not several. New blocks no longer prevent it, but one family still wins.
- The winning family owes its place partly to luck: learning is noisy, and the best of four becomes
  the parent, so a body that learns badly the first time is soon gone.
- In the first run, 145 of the 512 children beat their parent, and 271 do less well than 0.9 times
  it.
- Children with new or lost muscles are 39% of births, and cost two lives instead of one.

## Reproduce

```sh
uv run python -m evolving_creatures.evolution runs/plain --generations 8 --together 4 --ground flat
uv run python bench/doubling.py runs/plain
uv run python bench/inheritance.py runs/plain --children 32
```

A run can be interrupted; the same command resumes it. Brains, and replays of each generation's
best, are in the run's folder. These commands now give small new blocks; the first run used full-size
ones, as `Mutator.add_large_block` still does for founders.

## Sources

What this phase takes from published work:

- Creatures that only compete with better ones that live like them: Bahlous-Boldi, Faldor, Grillotti,
  Janmohamed, Coiffard, Spector and Cully, *Dominated novelty search: rethinking local competition in
  quality-diversity*, 2025, [arXiv:2502.00593](https://arxiv.org/abs/2502.00593). They only count the
  gap. Here it is multiplied by the score: in a first trial of 128 births, creatures that ate nothing
  became parents because nobody else moved like them. Judging a creature against its neighbors, bodies
  included, comes from Lehman and Stanley, *Evolving a diversity
  of virtual creatures through novelty search and local competition*, 2011,
  [doi:10.1145/2001576.2001606](https://doi.org/10.1145/2001576.2001606).
- Telling related bodies apart by the parts they inherited from the same ancestor, so that new kinds
  compete among themselves first: Stanley and Miikkulainen, *Evolving neural networks through augmenting
  topologies*, 2002, [doi:10.1162/106365602320169811](https://doi.org/10.1162/106365602320169811). They
  do it with the genes of brains, sort them into species and share the score within each. Here there
  are no species, only a distance.
- Bodies made of blocks whose parts can be repeated: Sims, *Evolving virtual creatures*, 1994,
  [doi:10.1145/192161.192167](https://doi.org/10.1145/192161.192167). There, one description grows
  several parts; here, a copied limb then evolves on its own.
- Evolution of bodies, with learning during life; in the runs above, also selection by tournaments of
  four, and the oldest that retires: Gupta, Savarese, Ganguli and Fei-Fei, *Embodied intelligence via learning and
  evolution*, 2021, [arXiv:2102.02202](https://arxiv.org/abs/2102.02202). Retiring by age comes from
  Real, Aggarwal, Huang and Le, *Regularized evolution for image classifier architecture search*,
  2018, [arXiv:1802.01548](https://arxiv.org/abs/1802.01548).
- Giving new bodies time before they are judged: Cheney, Bongard, SunSpiral and Lipson, *Scalable
  co-optimization of morphology and control in embodied machines*, 2017,
  [arXiv:1706.06133](https://arxiv.org/abs/1706.06133). They protect each changed body; here a whole
  wave shares a shelter. Groups of like age that only compete with each other come from Hornby,
  *ALPS*, 2006, [doi:10.1145/1143997.1144142](https://doi.org/10.1145/1143997.1144142).
- How fast a tournament spreads the best line: Goldberg and Deb, *A comparative analysis of selection
  schemes used in genetic algorithms*, 1991,
  [doi:10.1016/B978-0-08-050684-5.50008-2](https://doi.org/10.1016/B978-0-08-050684-5.50008-2).
- The learning algorithm, PPO: Schulman, Wolski, Dhariwal, Radford and Klimov, *Proximal policy
  optimization algorithms*, 2017, [arXiv:1707.06347](https://arxiv.org/abs/1707.06347).
