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
left or right.

## How a generation works

The first generation is 64 random bodies of 2 to 6 blocks. Later ones are 64 children, four at a
time on the GPU:

1. Four living creatures are drawn at random; the best is the parent.
2. The body gets one to three mutations. A body that breaks a rule is drawn again.
3. The child inherits the parent's brain and trains for 3 million decisions. If its muscles
   changed, it also lives a second life from a blank brain, 6 million decisions long, and keeps
   the better one.
4. Its score is the median distance of 64 runs of 60 s, on courses shared by the generation.
5. It joins the population, and the oldest member retires, however good it is.

A child can become a parent as soon as it has joined, so a creature alive after 8 generations has
18 ancestors (median). A score that beats all living creatures is only trusted once physics five
times finer confirms it; none was rejected. Every creature ever born stays in `archive.db`.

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

Learning stays noisy: on some seeds, the same quadruped still ends at 0.7 m.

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
no better than starting again, which is why these children live both lives.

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

## Limits

- One run, one seed, one scenery.
- Evolution found one body, not several, for the reason above.
- The winning family owes its place partly to luck: learning is noisy, and the best of four becomes
  the parent, so a body that learns badly the first time is soon gone.
- 145 of the 512 children beat their parent, and 271 do less well than 0.9 times it.
- Children with new or lost muscles are 39% of births, and cost two lives instead of one.

## Reproduce

```sh
uv run python -m evolving_creatures.evolution runs/plain --generations 8 --together 4 --ground flat
uv run python bench/doubling.py runs/plain
uv run python bench/inheritance.py runs/plain --children 32
```

A run can be interrupted; the same command resumes it. Brains, and replays of each generation's
best, are in the run's folder.
