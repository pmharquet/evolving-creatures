# Phase 3: evolution

Bodies now evolve on flat ground. The criterion was that the median score doubles within 20
generations: it did in 3, and held in the next one.

| Generation | Population median | Best | Median of the children born | Species | Segments |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 2.52 m | 2.75 m | 2.60 m | 1 | 2.0 |
| 1 | 2.25 m | 4.26 m | 2.09 m | 4 | 5.3 |
| 2 | 4.17 m | 9.24 m | 3.78 m | 5 | 8.4 |
| 3 | **5.59 m** | 8.72 m | 5.35 m | 5 | 9.7 |
| 4 | **5.99 m** | 11.49 m | 6.41 m | 5 | 9.3 |

The run was stopped there, since the criterion was met: 264 creatures, about two hours.

Selection keeps lucky scores, so generation 0 and the living population were scored again on
starts that no generation had seen: 2.49 m and 5.97 m, 2.4 times more. The best of each species
also ran for 20 s with physics five times finer, and kept 95 to 101% of its distance.

![The ancestor, then the best creatures of two species after 4 generations](evolved.jpg)

From left to right, not at the same scale: the ancestor, the best creature of generation 4 (8
segments, 7 muscles, 11.49 m) and the best of the heaviest species (12 segments, 13 muscles,
8.15 m). Brains are in pink, reserves in yellow.

## How a generation works

64 children are born, three at a time on the GPU. For each one:

1. A species is picked in turn. Four of its members are drawn at random, the best is the parent.
2. The body gets one to three mutations. A body that breaks a rule is drawn again.
3. The child inherits the parent's brain and trains for 2 million decisions.
4. Its score is the median distance of 64 runs of 60 s, on starts shared by the generation.
5. It joins the species its body belongs to, and the oldest member of a full species retires.

A child can become a parent as soon as it has joined, so one generation often holds several
steps of descent: after 4 generations, a living creature has 13 ancestors (median).

A score that beats the record of its species is only trusted once physics five times finer
confirms it. Every creature ever born stays in the archive, `archive.db`, with its brain.

A species groups bodies less than 6 structural differences away from its founder: one per
segment or limb, half per organ. At most five live side by side, with equal places, so that a
new kind of body has time to improve. A species without progress for 15 generations is ended,
except the best one.

## Organs live inside segments

Brains and reserves used to be stuck on the skin. They now have a volume and take up part of a
segment, along its bone. A reserve fills two thirds of an ancestor's segment, a brain a fifth.

Evolution decides who lives with whom. Half of new organs come with their own small segment,
the other half move in with others, and the segment swells to make room. A mutation can later
move an organ to another segment. Muscles stay attached to the skin, since they link two
segments.

## A flaw in phase 1

MuJoCo approximates friction with a pyramid by default, so a body slides up to a third further
along a diagonal than straight ahead. The ancestor's published gait lived off that difference:
with friction equal in every direction, the same body learned nothing.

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

## What made evolution work

- **An adaptive learning pace.** Strong reflexes were erased by the very first update: one body
  went from 1.4 m in 30 s to nothing. The learning rate now starts low and follows how much
  each update changes the behavior.
- **A second life for new muscles.** A gait made for other muscles often jams the new body. One
  body with two more legs stayed still with its parent's brain and reached 3.6 m from scratch;
  another did 1.2 m with it and nothing without. Children whose muscles changed are now
  trained both ways, and the better brain is kept.
- **Symmetry by default.** Most children keep a left and a right side, and a symmetric body
  gets a symmetric brain. Without that, the slightest preference makes it walk in circles.

## Inheritance or a blank start

40 children of the run, picked at random, were trained again from scratch and scored on the
same starts:

| Life | Median distance | Inheritance does better |
| --- | ---: | ---: |
| Parent's brain, 2 million decisions | **3.37 m** | |
| Blank brain, 2 million decisions | 1.23 m | 30 of 40 |
| Blank brain, 5 million decisions | 0.96 m | 32 of 40 |

A blank brain spends its first 2 million decisions looking for a birth reflex, so the second
row is little more than that reflex.

Longer training does not explain it all: bodies matter too. The brains now alive have 25 million
decisions behind them (median), adding up the lives of their lineage. The ancestor's body, trained
as long, reaches 3.53 m (median of six seeds, 2.88 to 4.09 m), against 5.97 m for the population.

Starting again still wins sometimes: in 32 of the 89 children whose muscles changed, mostly in
the first generations. The whole population descends from one of them, c14, which did -0.22 m
with its parent's brain and 2.30 m without.

## Limits

- One run, one seed. Another run may double sooner or later.
- Every species descends from the same brain of generation 0, so they are cousins, not rivals
  that started apart.
- Half of the children do less well than 0.9 times their parent. The 35 born asymmetric fall to
  about a tenth of it, since they walk in circles.
- Children with new muscles are a third of births, and cost two lives instead of one.

## Reproduce

```sh
uv run python -m evolving_creatures.evolution runs/flat --generations 20
uv run python bench/doubling.py runs/flat
uv run python bench/inheritance.py runs/flat --children 40
```

A run can be interrupted; the same command resumes it. Brains and replays of the best of each
species are in `runs/flat`.
