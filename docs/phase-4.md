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

Every training world runs its own course. A creature is scored on 256 courses it has never seen,
the same ones for all generations.

**Water** is not a fluid simulation: each piece of a block gets buoyancy and drag. Flesh weighs as
much as the water it displaces, so a body neither floats nor sinks. Nothing is a fin: a flat block
pushes water with its wide faces and slips along the others.

## A meadow, where food replaces distance

A corridor rewards one thing, going ahead. The meadow (`--ground meadow`) is a square of
16 m, level up to its edges, where invisible walls stop creatures without holding them. Its score is
the number of meals in 60 s. Three places hold 12 pieces of food each:

| Place | Food | What it asks for |
| :--- | :--- | :--- |
| Plain | at least 1 m apart | walking far |
| Hill, 10 to 25 degrees | at least 1 m apart | climbing |
| Pond, 0.4 to 1.1 m deep, banks as gentle as the hill | at least 1 m apart, at any height | crossing water, or swimming |

Food was packed at the top of the hill and in the middle of a steeper pond until the
[pond proved to be a trap](#a-pond-nobody-left). The sections in between tell of that first meadow.

Creatures are born in the middle, half full, facing anywhere. Any block that touches food eats it.
A meal gives 1,000 J to all, so it lasts longer in a light body. Eyes tell on which side the food
is, and how close, unless the ground hides it. Training also pays each meter gained towards the
nearest food; the score does not.

![The same creature in the pond and on the hill of two meadows](meadow.jpg)

The champion of the second evolution of [phase 3](phase-3.md), after learning in the meadow. Green
rays end on food.

The next three sections come from champions of the corridor that learned in the meadow from the brain
they had, before any evolution there. c574, for one, ate 0.2 times a life on arrival.

### Learning to eat takes long

A child learned for 3 million decisions. c574 only starts heading for food after 20 to 30 million,
and keeps improving until 80 million, the longest try: 94% of its lives then find food, against one
in five before. Its meals hold with physics five times finer. Bodies are not what stops them: with
no food around, c574 learned to cover 12 m to its left.

A weak walker does not get there. The test quadruped, from a blank brain, eats 0.05 times a life at
best after 45 million decisions.

**It builds up from parent to child**, slowly. Children used to lose part of what they inherited, 13
to 32% of the meals with the very same body, because of
[a flaw](phase-3.md#inheritance-or-a-blank-start) now corrected. Here the same body lives 8 lives of
3 million decisions, each from the brain of the one before. Mean meals over 256 lives:

| First brain | At first | After 4 lives, before / now | After 8 lives, before / now |
| :--- | ---: | ---: | ---: |
| c574, 40 million decisions | 1.5 | 1.5 / **1.9** | 1.8 / **2.0** |
| Same, another seed | 1.5 | 1.7 / **2.0** | 1.9 / **2.2** |
| c577, 40 million | 1.4 | 1.5 / **1.7** | 1.5 / **2.0** |
| c574, 80 million | 3.5 | 2.9 / **3.8** | 2.8 / **3.1** |

It does better in 31 of the 32 lives. But 8 lives only bring about half a meal, and the best brain
still ends lower than it started.

### Starting from walkers

Random bodies hardly move, so nearly all of them would score 0 in the meadow, and nothing would tell
them apart. An evolution can start from creatures of other runs instead, with their brains: each as
it is, then its children, as many for each.

The three runs of [phase 3](phase-3.md) hold 88 families. Only 6 have a walker that covers 3 m, and
18 one that covers 1 m. The best walker of each of the first 26 was put in the meadow as it is, for
256 lives. These 16 find food in at least 3 lives out of 100:

![The sixteen walkers in a meadow](walkers.jpg)

Meters in the corridor, then meals in the meadow with the brain of the corridor. How far they walk
hardly tells how much they eat.

**Senses in a new scenery.** An eye that only saw flat ground does not know hills: in the meadow,
one of c574's rays was out of its usual range 98% of the time. Mean meals over 256 lives, for two
trainings. Those of c65 vary most: it seldom finds food, but then a lot at once.

| Creature | On arrival | Lives in the meadow | Senses keep their habits | Senses learn new ones |
| :--- | ---: | ---: | ---: | ---: |
| c574 | 0.2 | 5 | 0.1 and 0.2 | **0.4 and 0.4** |
| c577 | 0.6 | 5 | 0.7 and 0.7 | **0.8 and 1.0** |
| c218 | 0.2 | 5 | 0.2 and 0.2 | **0.3 and 0.3** |
| c89 | 0.6 | 3 | 0.7 and 0.7 | **0.8 and 1.1** |
| c65 | 1.2 | 3 | **0.4 and 0.8** | 0.3 and 0.2 |

Learning new habits is better for most, but c65 loses its gait at once. It has no eye and no
balance, so little changes for it. The first generation therefore lives both ways, and keeps the
better. Letting only eyes and balance learn new habits was tried: c577 stopped eating altogether.

### Looking further ahead

Mean number of meals over 256 lives, one number for each training:

| Creature, decisions | Looking 2 s ahead | 7 s ahead | 7 s ahead, food in front first (removed) |
| :--- | ---: | ---: | ---: |
| c574, 40 million | 1.1 and 0.9 | 1.6 and 2.0 | 1.7 and 1.8 |
| c577, 40 million | 1.0 | 1.4 and 1.5 | 1.0 and 1.2 |
| c574, 80 million | 1.1 | 2.7 and 4.0 | 3.4 and 2.6 |

The corridor pays at every step, so learning looks 2 s ahead there. In the meadow, creatures trained
that way stop for good halfway through their life: 73 to 97% no longer move at the end, against 26 to
71% when learning looks 7 s ahead. [Why so many still stop](#why-creatures-stop) was found later.

**Tried and removed: food in front first.** In training, newborns first faced the nearest food, then
looked further away from it as more of them ate. Scores were alike for c574, and lower for c577.

## A first evolution in the meadow

Eleven generations of 64, from the sixteen walkers above, with the rules of
[phase 3](phase-3.md#how-a-generation-works) before creatures competed with those that live like them:

| Generation | Median meals | Best | Families alive among births |
| ---: | ---: | ---: | ---: |
| 0 | 0.12 | 1.41 | 16 |
| 2 | 0.56 | 1.23 | 3 |
| 4 | 0.85 | 1.20 | 3 |
| 6 | 1.61 | 2.12 | 1 |
| 8 | 2.89 | 3.62 | 1 |
| 10 | 2.34 | 3.17 | 1 |

Creatures learned to live there: a median of 0.12 meals became 2.34 or more. But one family of nine
blocks took everything in six generations, and progress stopped at the eighth.

**Each generation had meadows of its own, which hid it.** Champion c548 scores 3.55, 2.44, 2.47 and
2.98 in the meadows of four generations: the peak of the eighth was mostly easier ground. On 64 lives,
a score is also 0.35 meals off, more than most children gain. All generations now share the same 256
meadows, which halves the error for hardly more time.

**Ways of living were lost on the way.** The founder c0 has no eye. It scores 1.0, and finds 69% of
its meals in the pond, against 17% for c548. Its family still had 21 births in the second generation,
one in the fourth, and none after: it was beaten by creatures that live otherwise.

### Creatures were judged before they had learned

Nearly all of this progress was learning, handed down from parent to child, not better bodies. The
champion ends a line of 24 creatures, or some 72 million decisions, which is
[what it takes to learn to eat](#learning-to-eat-takes-long). A single life was 3 million, too short to
gain more than the error of a score. Meals of eight creatures of eight families, which go on
learning with the same body:

| Creature | Before | After 3 million | After 12 million | After 24 million |
| :--- | ---: | ---: | ---: | ---: |
| c124, line of c548 | 3.04 | 3.21 | **3.38** | 3.33 |
| c101 | 1.18 | 1.11 | 1.37 | **2.42** |
| c0 | 1.12 | 0.99 | **1.70** | 0.96 |
| c2 | 0.61 | 0.61 | 0.76 | **0.85** |
| c117 | 0.40 | 0.38 | 0.45 | **0.51** |
| c6 | 0.29 | 0.33 | 0.43 | **0.89** |
| c8 | **0.16** | 0.14 | 0.09 | 0.05 |
| c10 | **0.11** | 0.09 | 0.08 | 0.02 |

A life is now 12 million decisions. Six of eight then do better, and those that hardly eat still do not
learn to. Learning stays uneven: c0 lost in its second half what it had gained in the first.

It takes no more time overall, because children whose muscles changed no longer live a second life from
a blank brain: in the meadow it was the better one for 16 of 205, and never above 0.3 meals.

### Paying for effort taught small eaters to lie still

Training used to take off a little for each watt spent, 0.0001 for 1 m/s. The founder c0 lost 36 points
a life that way, for some 84 from its meals and the way to them; one that ate a third as much lost more
than it won. Of 32 creatures that lived 12 million decisions, two of its family of blind pond eaters
went still. The same births again, with the same seeds:

| Creature | Before | Paying for effort | Not paying |
| :--- | ---: | ---: | ---: |
| c0 | 1.12 | 0.00 | **1.34** |
| c17 | 0.81 | 0.39 | **1.42** |

Over three creatures of this family and two other seeds, the mean is 1.93 meals without the penalty, and
1.48 with it. Three creatures of other families did not change, nor did two in the corridor. The penalty
is gone: effort still drains the energy that a life runs on.

### Why creatures stop

With c548, 58% of lives end with 25 s spent on the spot. It eats 3.9 times in the others, and 2.2 in
these. Over 256 lives:

- **In the pond, 25%**: all lie on their back, and cannot turn over.
- **Against a wall, 19%**: upright, and still pushing, though its eye can see the wall.
- **Elsewhere, 15%**: out of energy.

Training ends a life that gets nowhere for 3 s, so creatures never practice getting out. Letting them
try for 10 s, or for a whole life, changed nothing: 2.9 meals either way after 6 million decisions, and
as many trapped, with one training each. This is left for evolution to solve, with bodies that turn over or do not tip.

## A second evolution, with several ways of living

Same meadow, with the three changes above and creatures that
[compete with those that live like them](phase-3.md#how-a-generation-works). It starts from 32 creatures
of the runs before, which descend from six of the first sixteen walkers.

| Generation | Median meals | Best | Children that beat their parent | First families alive |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.76 | 3.52 | 16 of 32 | 6 |
| 1 | 1.80 | 4.37 | 30 of 64 | 5 |
| 2 | 3.41 | 5.70 | 32 of 64 | 5 |
| 3 | 4.74 | 7.16 | 31 of 64 | 5 |
| 4 | 5.20 | 9.68 | 29 of 64 | 4 |
| 5 | 5.77 | 10.19 | 21 of 64 | 4 |
| 6 | 5.92 | **10.37** | 23 of 64 | 3 |

Two generations were enough to pass the first evolution. After the third one, three ways of living
were left, with a leader each:

![A nine-block jumper, a blind worm and a small upright hopper](ways.jpg)

| Leader | Body | Meals | Found on the plain, hill, pond | Alike |
| :--- | :--- | ---: | ---: | ---: |
| c183 | 9 blocks, 1 eye, 28 kg | 5.70 | 45%, 27%, 29% | 55 |
| c174 | 8 blocks, no eye, 27 kg | 3.25 | 18%, 0%, 82% | 6 |
| c177 | 7 blocks, 2 eyes, 11 kg | 1.93 | 93%, 7%, 0% | 3 |

The first eats everywhere, the second hops into the pond blind, the third stays upright and out of
the water. Leaders of these three ways one generation earlier keep their score elsewhere: 4.27, 2.65 and
1.77 meals in 256 other meadows, for 4.37, 2.66 and 1.68. With physics five times finer, they keep 88
to 98% of it.

**Creatures stopped getting trapped, without any rule for it.** With champion c328, 11 to 15% of lives
end on the spot, for 58% with c548. It eats 10.7 times in 256 other meadows, for 10.2 at home.

**They live by their eyes.** Evolution started from creatures with two eyes at most, and its best ones
have three or four. When food becomes invisible to them, c250 falls from 7.16 to 0.76 meals, and the
small hopper c243 from 2.41 to 0.22. Blind ones stay near 3: they bump into the food that fills the pond.

### One body, polished over and over

After seven generations, the twelve best creatures all came from c12, and eleven had no block that it
did not have. 62 of the 64 living ones had the same outline, a trunk with two free ends. Learning and
fine tuning had done nearly everything.

- **There was no room left.** Champion c421 weighs 27 kg, for a limit of 30, and 23 of them are muscle.
  On it, nine new blocks out of ten were refused as too heavy, and seven accepted ones were all stubs
  of 6 cm.
- **Weight was a battery.** The reserve of energy grew with weight, muscles included. With the reserve
  of a creature of 10 kg, c421 falls from 10.4 to 3.9 meals; one of 10 kg gains nothing from a larger
  one, 3.2 for 3.0.
- **A new limb first costs meals.** A full copy of one of its limbs brings c421 down to nearly nothing
  at birth, then to 4.1, 4.7 and 5.5 meals after each of three lives. Judged against bodies that have
  practiced for fifteen, it would soon be gone.
- **It costs less when it starts small.** Six limbs copied onto champion c48, which eats 9.95 times, after
  one life each:

| How the copy starts | Mean meals | From the worst to the best |
| :--- | ---: | ---: |
| Full size, with the commands of the first limb | 2.2 | 0.1 to 4.8 |
| Full size, muscles relaxed | 3.2 | 0.0 to 6.8 |
| Half size, with the commands of the first limb | 6.0 | 1.8 to 9.2 |
| **Half size, muscles relaxed** | **6.5** | 2.5 to 9.2 |

So bodies may now weigh 60 kg and have 16 blocks, all have the same reserve, limbs can be copied at half
size, and creatures are judged against those with as many limbs. The limit was 12 blocks, and the first
four-limbed creatures to rank high had reached it. A body of 16 takes 8% more time to rear.

Exploration noise grows from life to life, up to 34 where a command of 3 already saturates a muscle. It
looked like a flaw, but commands grow with it: with less noise, the same four-limbed child stays at
0.4 meals instead of 5.5.

## A pond nobody left

The best creatures seemed to throw themselves into the pond and to crawl at its bottom. They did: over
256 lives of six creatures of the third evolution (`runs/pre-4`, with the changes above), 18 to 53%
went into the pond, and not one came out. It paid all the same: the champion ate 11.5 times in these
lives, and 9.8 in the others. Two causes, both in the meadow:

- **The banks were at 45 degrees**, on ground where anything slides from there on. Without water, still
  no life left the pond. With gentle banks and no water, 15% did.
- **It held a life's worth of food in 2 m.** With gentle banks and two lives to learn them, creatures
  crossed the water three to nine times faster, and stayed: the next piece was always in the pond.

The pond is now the hill upside down, and food is spread over all of both. After two lives there:

| Creature | Limbs | Meals, before and now | Meals of lives in the pond, and out of it | Leave the pond |
| :--- | ---: | ---: | ---: | ---: |
| c213 | 2.5 | 10.6, 5.6 | 3.0, 8.5 | 2% |
| c315 | 4.1 | 8.5, 5.6 | 5.2, 6.1 | 1% |
| c295 | 4.9 | 6.7, 5.4 | 5.3, 5.4 | 9% |

The lead of the body with fewer limbs is gone: it is the slowest in water, at 9 cm/s for 21 to 24. Few
creatures leave the pond yet, and they do not walk further than before. That is what the next evolution
starts from.

## A fourth evolution, in the new meadow

It starts from 32 creatures of the third one (`runs/pre-5`). Best births, in meals, by number of limbs:

| Generation | 2 limbs | 3 limbs | 4 limbs | 5 or more | Under 14 kg | Children that beat their parent |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 5.53 | 5.23 | 5.50 | 5.29 | 2.43 | 7 of 32 |
| 3 | 5.87 | 6.30 | 5.15 | 6.11 | 3.61 | 16 of 64 |
| 6 | 6.38 | 6.32 | 5.63 | 6.95 | 4.58 | 17 of 64 |
| 9 | 6.10 | 7.02 | none | 7.15 | 5.11 | 16 of 64 |
| 12 | 4.42 | **8.09** | 5.60 | 7.27 | 5.36 | 7 of 64 |

Four leaders, on 256 lives each:

![A frugal traveler, a fast one with extra limbs, a hill dweller and a small one](skeletons.jpg)

| Leader | Body | Meals | Found on the plain, hill, pond | Lives | Leave the pond |
| :--- | :--- | ---: | ---: | ---: | ---: |
| c790 | 9 blocks, 19 kg | 8.09 | 26%, 37%, 37% | 60 s | 27% |
| c807 | 14 blocks, 31 kg | 7.27 | 28%, 27%, 45% | 48 s | 1% |
| c601 | 7 blocks, 28 kg | 6.77 | 36%, 50%, 14% | 48 s | 2% |
| c737 | 13 blocks, 12 kg | 5.39 | 35%, 35%, 30% | 60 s | 24% |

- **Creatures travel.** c790 covers 18 m in a life and eats as much on land as in lives with the pond.
  c807 still ends its life in the water, but eats more there than on land: 7.3 meals for 6.6.
- **Being frugal pays.** c790 is slower than c807 on land, 31 cm/s for 37, but does not run out of energy.
  Its first ancestor here ate 4.20 times, among the lowest of the 32.
- **Scores are real.** The leaders keep 95 to 102% of theirs in 256 other meadows, and 89 to 98% with
  physics five times finer.
- **Learning is used up.** Neither an energy price that adapts during training (5.78 meals for 5.79) nor
  a brain averaged over the end of a life (6.07 for 6.01) helped. Only new bodies bring more.

### Two skeletons, whatever the start

These leaders look varied by weight, limbs and habits. Their blocks, which keep their name from parent
to child, say otherwise: the first three share the same seven, which make 90 to 100% of their volume. Of
the 64 living creatures, 51 have at least five of these seven, the twenty best included. The 13 others,
c737 among them, share another skeleton. Every evolution so far ended that way:

| Evolution | Ground | Skeletons at the start | Left at the end |
| :--- | :--- | ---: | ---: |
| `runs/petits-blocs` | plane | 64 | 1 |
| `runs/abri` | plane | 88 | 2 |
| `runs/pre` | meadow | 16 | 1 |
| `runs/pre-3` | meadow | 6 | 3 |
| `runs/pre-4` | meadow | 3 | 2 |
| `runs/pre-5` | meadow | 2 | 2 |

Mutations add to a skeleton and never make a new one: only the first creatures of a run do. Each run
started from the best of the one before, and so from fewer of them. Competing with those that live
alike does not help, since one skeleton can learn several ways of living.

So creatures are now judged against those with the same skeleton, instead of the same number of limbs
([how a generation works](phase-3.md#how-a-generation-works)). Given the births of `runs/pre-3` in the
same order, this keeps five skeletons out of six where the former rule kept three, and two births of 64
from the sixteen walkers keep all sixteen instead of twelve.

## A fifth evolution, from unrelated skeletons

It starts from the best walker of each of the 18 skeletons that had learned to cover 1 m or more on a
plane (`runs/squelettes`). None had ever eaten. Scores are in meals:

| Generation | Best | Median birth | Skeletons alive | Children that beat their parent |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 1.57 | 0.21 | 18 | 11 of 46 |
| 1 | 1.67 | 0.55 | 14 | 25 of 64 |
| 3 | 2.79 | 1.09 | 11 | 32 of 64 |
| 5 | 3.52 | 1.41 | 11 | 17 of 64 |
| 7 | 3.40 | 1.83 | 11 | 24 of 64 |
| 9 | 4.13 | 2.07 | 11 | 14 of 64 |
| 11 | 4.75 | 2.29 | 11 | 18 of 64 |
| 13 | **5.10** | 2.46 | 11 | 15 of 64 |
| 15 | 4.72 | 2.68 | 11 | 9 of 64 |

**Eleven skeletons are left, and ten still have parents of a next generation.** No two share a block, and
the most common one has 16 creatures out of 64. The seven others ate 0.18 times or less after their first
life. The eleventh is about to go: it has had no child since generation 7.

![The best creature of each of the eleven skeletons, and its meals](unrelated.jpg)

| Leader | Body | First ancestor | Meals | In other meadows | With finer physics |
| :--- | :--- | ---: | ---: | ---: | ---: |
| c888 | 8 blocks, 8 kg, 3 eyes | 1.54 | 5.10 | 4.92 | 5.07 |
| c937 | 14 blocks, 14 kg, 3 eyes | 0.58 | 4.62 | 4.59 | 4.46 |
| c1004 | 14 blocks, 26 kg, 2 eyes | 1.29 | 3.86 | 3.82 | 3.89 |
| c974 | 8 blocks, 10 kg, 3 eyes | 0.39 | 3.57 | 3.48 | 3.24 |
| c1016 | 8 blocks, 10 kg, 1 eye | 0.23 | 3.55 | 3.65 | **2.04** |
| c940 | 7 blocks, 12 kg, 3 eyes | 0.76 | 3.08 | 3.14 | 2.94 |

- **The start says little about the end.** c888 comes from a walker that covered 1.55 m, for 14.85 with the
  best, and that no selection by distance would have kept. The skeleton that made 51 of the 64 last
  creatures of `runs/pre-5` is third, with c1004.
- **A blind line gained an eye.** The skeleton of c1016 stayed under 1.2 meals for eleven generations. It
  got an eye in generation 11, and tripled its score in five.
- **One score is not quite real.** c1016 keeps 57% of its meals with physics five times finer, so it lives
  off a flaw of the coarse one. The five others keep 91 to 101%, and all six keep 96 to 103% in 256 other
  meadows.
- **The pond still holds them.** 17 to 28% of the lives that enter it leave it.
- **It slows down.** Only 9 of the last 64 children beat their parent. A copied limb did in 21 cases out of
  42 up to generation 5, and in 15 out of 71 since. A new sense went from 21 of 37 to 29 of 75.
- **Variety has a price.** Births are shared between eleven skeletons. The best eats 5.10 times, for 8.11 in
  `runs/pre-5`, whose creatures had lived through three evolutions before.

### Learning to turn to food

Halfway, food was in sight of the leaders 73 to 99% of the time, but they hardly turned to it. Over 256
lives each, with three leaders of `runs/pre-5` to compare:

| Creature | Meals | Meals when food is invisible | Food passed within 1.5 m, and eaten | Turn to food, in 2 s |
| :--- | ---: | ---: | ---: | ---: |
| c282, generation 4 | 3.61 | 1.84 | 37% | 4% of the angle |
| c437, generation 6 | 3.19 | 2.96 | 34% | 4% |
| c442, generation 6 | 2.50 | 1.65 | 41% | 6% |
| **c888**, same skeleton as c282 | 5.03 | **0.09** | 48% | 11% |
| **c974**, same as c437 | 3.34 | 3.43 | 33% | 7% |
| **c1004**, same as c442 | 3.83 | 2.03 | 51% | 8% |
| **c937** | 4.62 | **0.00** | 59% | 12% |
| `pre-5` c790 | 8.07 | 4.68 | 66% | 23% |
| `pre-5` c807 | 6.91 | 3.78 | 66% | 10% |
| `pre-5` c737 | 5.28 | 0.20 | 60% | 23% |

Training was the first suspect. Mean meals of c282, c403 and c437, which start at 3.00, with the same body
and one seed:

| Change | After one life | After two |
| :--- | ---: | ---: |
| None | 3.15 | 3.19 |
| Senses wired to the brain 10 times faster | 3.15 | |
| Food alone wired 30 times faster | 3.09 | |
| Credit for a reward reaches 2 s back, not 0.4 s | 3.09 | 3.23 |
| The critic knows the way to food from the trunk | 3.25 | 3.18 |
| The creature itself is told the way to the nearest food | 3.49 | 3.72 |

- **More lives are not enough.** Six leaders gain 4% on average in two more lives, from -14 to +18%.
- **No change to training helps** by more than the error of these scores, so none was kept.
- **Evolution found it alone, with nothing changed.** Seven births after c282, with one more block and one
  more eye, c888 lives by its eyes. c974 still does not: it eats as much without seeing food.

### Rejected bodies do not catch up

Children with a new block, muscle or limb are worth 83% of their parent after one life since generation 6,
for 95% when they are only tuned. They could have been judged too early, as Cheney and others found
([phase 3](phase-3.md#sources)). So 21 children of generations 8 to 14, worth 50 to 100% of their parent and
left without a child, were given two more lives:

| Children | After one life | After two | After three | As good as their parent in the end |
| :--- | ---: | ---: | ---: | ---: |
| 12 with a new part | 81% | 81% | 82% | 2 |
| 9 only tuned | 85% | 89% | 91% | 1 |

New bodies gain no more than tuned ones, so waiting for them would cost births for nothing.

## Senses

| Sense | What it tells | On screen |
| :--- | :--- | :--- |
| Eye | 8 rays over 90 degrees, up to 5 m: distance, water or not, food | an eye |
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

In the meadow, start from walkers of other runs, given by folder and name:

```sh
uv run python -m evolving_creatures.evolution runs/meadow --ground meadow \
  --from runs/plain/c12 runs/hills/c34
```

## Sources

What this phase takes from published work:

- Surroundings that shape bodies: Miras, Ferrante and Eiben, *Environmental influences on evolvable
  robots*, 2020, [doi:10.1371/journal.pone.0233848](https://doi.org/10.1371/journal.pone.0233848).
- Creatures that live on several pieces of food, first placed in an easy way, then more and more at
  random: Chaumont and Adami, *Evolution of sustained foraging in 3D environments with physics*,
  2011, [arXiv:1112.5116](https://arxiv.org/abs/1112.5116). They make it harder from one generation
  to the next. Making it harder during a life was tried here, and removed.
- Paying progress towards a goal, not only the goal: Ng, Harada and Russell, *Policy invariance
  under reward transformations*, 1999,
  [ICML](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgHaradaRussell-shaping-ICML1999.pdf).
- Relearning mostly the first layer when it is what a brain perceives that changes: Lee, Chen, Tajwar and
  others, *Surgical fine-tuning improves adaptation to distribution shifts*, 2023,
  [arXiv:2210.11466](https://arxiv.org/abs/2210.11466). Tried here, and not kept.
