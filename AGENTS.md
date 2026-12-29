## Project rules

Rules learned along the way, from the user's corrections and from past mistakes. They apply to every task, before personal habits or defaults. When a rule and a request from the user conflict, say so in one sentence and follow the user.

### Adding or updating a rule

The agent maintains this list itself; it does not wait to be asked.

- **When**: the user corrects you or points out a mistake; you notice a mistake of your own that could happen again; a decision is settled (in an issue, a review, the chat) that later tasks must follow.
- **How**: one line, imperative, concrete and checkable, followed by its reason and a single source: `- Do X. Why: … (#N)`, not a list of every issue involved. Put it under the matching topic, or add a topic if none fits. Look for an existing rule first and update it rather than add a near-duplicate.
- **Where it lands**: in the same PR as the fix when the rule comes from that task; otherwise in its own `docs(agents): …` PR. Mention the new or changed rule in your reply to the user.
- **Never** remove or weaken a rule unless the user asks. A rule that looks outdated is reported, not edited.
- Rules are written in English like the rest of this file; UI strings are quoted in French, as they appear.

## Writing

How UI text and docs read. Write the English source.

- Keep phase progress out of `README.md`; it belongs in `docs/phase-N.md`. Why: the user had that section removed. (#4)
- Credit every idea or result taken from published work under "Sources" in the doc of its phase, with authors, year and link. Why: the user asked never to forget it. (#13)

## Discovery

- Treat the user's ideas as leads, not orders: weigh them against others, say what you would do and why, and agree on it before coding. Why: a redesign was started from a passing remark, without any thought of its own. (#6)
- Shape the world and what creatures can sense, never the creatures: no rule may favor a body plan or a gait. Why: the goal is to discover varied species, not to design them. (#6)
- When something goes wrong, look for the cause it shares with earlier fixes and remove those fixes, rather than add one more rule. Why: forced symmetry led to mirrored brains, which then cut the brain of every lopsided child in half, and asymmetry looked useless. (#6)
- Before calling a kind of body bad, check that its brain was inherited whole: a creature must do as well untrained as the one it copies. Why: a champion fell from 5.58 to 0.41 m when only the mirroring of its brain was dropped. (#6)
- Keep bodies to blocks, bones, muscles and three senses (eye, balance, touch); any other kind of part needs the user's agreement first. Why: organs piled up until the user no longer saw their project in it. (#6)
- Evolve in one scenery per run, without islands or species quotas; change the scenery to get other animals. Why: the user wants an environment and rules, then to see what comes out. (#6)
- Look at a render next to the reference picture before showing it, from afar and up close: pale blocks, blue bones, red muscles along the bones, each part in one piece. Why: the user found earlier renders careless and parts placed at random. (#6)
- Draw in the viewer only what the simulation holds, its ground, water, food and creatures, under a sky; no building or human object. Why: the user keeps those for their portfolio. (#19)
- Let the viewer find what to show in the run itself, never prepare a selection for it. Why: the user wants to follow an evolution live, without anyone redefining what is on screen. (#7)

## Simulation and measurements

- Cast eye rays with `GroundRays`, never with MuJoCo Warp's `rangefinder` on a heightfield. Why: the rangefinder took 28 of the 31 ms of a decision. (#1)
- Make PyTorch use Warp's CUDA stream (as `BatchSim` does) before sharing arrays between them. Why: on separate streams they race and read half-written state. (#1)
- Run one GPU speed measurement at a time, and check that learning and movement are real before trusting it. Why: parallel runs understated speed several times over, and a flat reward went unnoticed at first. (#1)
- Judge a gait or a body on the median of at least 64 starts, never on the best of a search. Why: a reflex picked among 2,048 showed 0.257 m/s, but 0.058 over 256 starts. (#2)
- Look at how scores spread before quoting a median, and split groups that have nothing in common. Why: a mixed sample of 24 children made inheritance look useless, when it is worth four times a blank brain as long as muscles stay the same. (#6)
- Before crediting a new part of bodies with progress, take it away and let both bodies learn again for as long. Why: evolution gave blocks to its best creatures, and they went as far without them. (#10)
- Replay any new gait with `replay` at a 1 ms step before trusting it. Why: creatures exploit physics flaws, and training runs a coarse 5 ms step. (#2)
- Give every new ground rolling resistance, as `GROUND` does. Why: without it, a straight body pushed once rolls 60 m for free. (#2)
- Get contacts with relief from `ReliefContacts`, never from MuJoCo Warp's heightfield. Why: its contacts are tilted even on level ground, and a gait lost two thirds of its speed there. (#6)
- Check on whole lives that creatures leave every place of a ground, and that no place feeds a whole life. Why: over 1,500 lives none left the pond, with banks at 45 degrees and all its food within 2 m, and the user saw it first. (#24)
- End a ground level, on invisible walls, never by raising it. Why: the user wants maps cut clean at their edges. (#18)
- Compare any new ground, once level, with the plane: same contacts, same distance. Why: that is how the tilted contacts were found. (#6)
- Keep `cone="elliptic"` in every physics model. Why: MuJoCo's default pyramid makes friction uneven by direction, and the first gait lived off that flaw. (#5)
- House every organ that has a volume inside a segment (`housing.py`), and let evolution decide whether organs share one; only skin and fins stay outside. Why: the user wants organs in the body, not stuck on it. (#5)
- After changing how brains learn, check on several mutated bodies that learning ends above the reflex it started from. Why: a fixed learning rate erased strong reflexes at the first update, unseen on the ancestor. (#5)
- Follow the center of mass to see where a creature goes, never one segment. Why: a leg that folds looked like a creature that turns. (#6)
- Look up bodies and actuators by name (`model.body(id)`), never by their rank in the genome. Why: MuJoCo lists segments depth first, so replays swapped two limbs. (#3)
- Test anything that handles bodies on a branched one, not only the ancestor. Why: with two segments, every order is the right one. (#3)
- Check learning on `creatures/quadruped.json` before blaming bodies. Why: random founders that learned nothing hid four flaws of training. (#6)
- Judge what a creature learned on whole lives, never on the rates shown while it trains. Why: a quadruped threw itself at its food and lay down, and training, which cuts such lives after 10 s, showed 2.2 meals a minute for one that eats 0.01 a life. (#14)
- After changing how brains are handed down, score a child after its very first update, not only at the end. Why: thousands of births at once changed how children read their senses, which cost up to half of the parent's score and went unnoticed through three evolutions. (#16)
- Check any rule about inheritance on creatures that change scenery too, and on at least one without eyes. Why: settling inherited senses for good, right within a scenery, held back four of five walkers that entered the meadow. (#17)
- Score all generations in the same places, and compare creatures only on scores from there. Why: each generation had its own meadows, and easier ones were taken for progress. (#22)
- Follow an evolution while it runs: compare each generation with the one before, look for the cause as soon as it stalls, and stop it to fix it. Why: the user found that a run had gone nowhere for hours. (#22)
- Check that one life of learning gains more than the error of a score before blaming the selection. Why: lives were four times too short in the meadow, so progress came from the depth of lines, not from bodies. (#22)
- Count the blocks that creatures share before calling a population varied. Why: four leaders of different weight, limbs and habits passed for four species, when three had the same skeleton. (#24)
- Start an evolution from unrelated skeletons, not from the winners of the last one. Why: mutations never make a new skeleton, and evolutions chained that way went from 16 to 2. (#25)
- When bodies stop changing, first count how many changes the limits refuse, and how large the accepted ones are. Why: nine new blocks out of ten were refused as too heavy, and the others were stubs of 6 cm, while selection was being blamed. (#23)
- Give no creature more of anything for being heavier. Why: energy grew with weight, so muscles were kept as batteries, 23 kg out of 27. (#23)
- Say where creatures eat from all their lives, never from the filmed one. Why: a filmed life is a typical one, so meals on the hill went unseen when they were 28% of all. (#22)
- Repeat a comparison of two trainings with another seed before concluding. Why: placing food in front first won 3.4 meals to 2.7, then lost 2.6 to 4.0. (#14)
- Write why creatures fail in the docs only once a test has shown it. Why: poor aim was put down to too few lives, and two more gained only 4%. (#25)
- Judge a reflex after the first 2 s of its life. Why: the winners otherwise throw themselves forward at birth, then lie down: the quadruped covered 0.8 m in 60 s that way, and 7 m or more this way. (#6)
- Size muscles by their torque against the weight of the whole body, never by force alone. Why: muscles that hug bones have a lever of 2 cm, and founders could not lift themselves. (#6)
- Create no tensor and pass no Python list as an index inside `World.step`, `World.sense` or `Recorder.capture`. Why: each copy to the GPU waits for all its work to end, which cost 40% of the time. (#6)

## Git workflow

**Autonomy on an assigned task**: the agent carries the task through from start to finish without asking for intermediate confirmation. It does the following on its own, without waiting for approval:

- create a working branch from an up-to-date `origin/dev` (when the current branch is `main` or `dev`);
- commit step by step and push its working branch (including every later push);
- open the PR against `dev`, keep it up to date, fix its CI, address review comments;
- create, comment on and label issues (see below);
- make routine decisions: branch name, commit split, titles, labels, PR content.

It only stops to ask when the request is ambiguous enough to change the outcome, or for an action from the reserved list below.

**Reserved for the user**: merging into `dev` or `main`, committing or pushing directly to `dev` or `main`, force-pushing or rewriting already-pushed history, approving a PR, any action on production. A plain question or a requested analysis creates no branch, commit, PR or issue.

**Nothing left over**: an assigned task is carried through to the end. Anything blocked (permission denied, missing access) and non-essential is dropped and reported in one line; never leave the user a list of commands to run.

**Branch state before branching off**: `git fetch --prune`, then compare local and remote (`git worktree list`, `git branch -vv`). A local branch that is only behind is fast-forwarded; an unexplained divergence is reported before going further. Always branch from an up-to-date `origin/dev`.

**Worktrees**: put them inside the project, in `.worktrees/` (ignored by git), never beside it, and remove them once their branch is merged. Why: the user took copies beside the project for other projects. (#20)

**Language**: everything published on GitHub (commits, branches, PRs, issues, comments) is written in English.

**Branch protection**: `main` and `dev` are protected by a GitHub ruleset: changes go through a pull request, at least one approval is required, review conversations must be resolved, force-pushes and deletion are blocked. Do not try to work around it.

### Commits

- Follow **Conventional Commits** (Angular style): `type(scope): description`.
- Types: `feat`, `fix`, `refactor`, `chore`, `docs`, `test`, `style`, `perf`, `build`, `ci`.
- Description in the imperative mood, concise, lowercase (e.g. `fix(api): handle missing project config`).
- One commit is **one precise change**, fully described by its title.
- A breaking change is marked with `!` after the type (`feat(api)!: ...`) and a `BREAKING CHANGE: ...` footer.

### Branches

- Format: `type/kebab-case-description` (e.g. `feat/project-dashboard`, `fix/agent-status-refresh`).
- Types match Conventional Commits: `feat`, `fix`, `chore`, `refactor`, `hotfix`, `docs`, `test`, `perf`, `build`, `ci`.
- Description in **lowercase**, words separated by hyphens; no accents or spaces.
- Branch from `dev` (main development branch) and target `dev` with the PR.
- Long-lived branches are reserved: `dev`, `main`; never recreate them as working branches.
- One branch = one topic. An unrelated topic found along the way goes into another branch or an issue.
- Merged branches are deleted automatically on GitHub. Locally, after `git fetch --prune`, delete working branches whose upstream is gone (`[gone]` in `git branch -vv`) with `git branch -d`; never `-D` a branch that is not merged.
- Local `dev` never stays behind `origin/dev`. Every time you switch to it (in particular after deleting a merged working branch), run `git pull --ff-only`; after any `git fetch` while on another branch, fast-forward it with `git fetch origin dev:dev`. If a fast-forward is impossible, report the divergence instead of merging or resetting.

### Pull requests

**Opening**

- Base `dev`, opened as soon as the task is done and local checks (build, tests, lint) pass.
- Draft (`--draft`) only if something is knowingly unfinished; say so in the description.
- Title in Conventional Commits format, like a commit: `type(scope): description`. When the PR holds several commits, the title sums them up.
- Description: fill in **every** section of `.github/pull_request_template.md`; a section that does not apply gets `N/A`, it is never removed.
- Pass the description through a file to keep the formatting: `gh pr create --base dev --title "..." --body-file <file>`.
- Link the issue being solved with `Closes #N` in the description (one line per issue).
- Assign the PR to yourself (`--assignee @me`) and add at least one label (see **Labels**).

**Size and content**

- One PR = one coherent topic, reviewable in one sitting. If it grows too large, split it into successive PRs.
- No off-topic changes (mass reformatting, opportunistic renames) mixed with the requested work.

**Follow-up**

- After each push, watch the CI; a failure is fixed on the same branch with a new commit.
- Review comments: fix, then reply in the thread naming the commit that addresses the point. A disagreement is explained in the thread; never resolve the comment yourself.
- If the scope changes, update the PR title and description.
- Conflict with `dev`: merge `origin/dev` into the branch (no rebase of an already-pushed branch).
- When PRs are built on each other, ask the user to merge them in order with "Create a merge commit". Why: "Rebase and merge" copies the commits, and the next PR then conflicts with its own work. (#23)
- Never merge, approve or close your own PR; the user merges.

### Issues

**When to create one**

- When the user asks.
- On your own initiative when an out-of-scope problem or improvement is found during a task: create the issue instead of widening the PR, and mention it in your reply.
- Before creating one, look for a duplicate (`gh issue list --state all --search "<keywords>"`). If one exists, comment on it instead of opening a new one.

**Content**

- Short, descriptive title, no type prefix (the label carries the type). E.g. `Agent status does not refresh after restart`.
- Bug: context, steps to reproduce, expected behavior, actual behavior, environment (OS, version, relevant logs).
- Enhancement: problem encountered, proposal, acceptance criteria as checkboxes.
- Pass the body through a file: `gh issue create --title "..." --body-file <file> --label <label>`.

**Lifecycle**

- When taking an issue: assign yourself, then branch and link the PR with `Closes #N`.
- An issue is closed by merging its PR. Close it manually only if the user asks, or if it is a duplicate / invalid, with a comment explaining why.

### Labels and milestones

- At least one real label on every PR and issue; check the list with `gh label list`.
- Mapping to types: `feat` → `enhancement`, `fix` / `hotfix` → `bug`, `docs` → `documentation`. Extra labels when relevant: `accessibility`, `good first issue`, `help wanted`, `question`.
- If no existing label fits (e.g. `refactor`, `ci`, `chore`), create a label named after the type, with a description, then reuse it.
- Milestones only on explicit request.
