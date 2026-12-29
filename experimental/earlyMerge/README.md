# A merge of wall sources that may act before the model is full: the brief

**Status: nothing is measured here yet.** This is the brief of an experiment for a session of its own, written on 2026-12-28 by the session of the fan-out study (W28, `experimental/fanOut/`) at Sean's direction: "This is a great experiment for the next session. Create a detailed brief for the future run." What it cites as measured is in `experimental/faceSources/` (the README's findings 7 to 12 and its section 6; `forTheSolveSession.md`, B, C.8 and F), with the records in the playground's `experiments/results/` on `claude/fan-out-study`. The package does not load this folder, and CI does not run what is in it.

## The goal, in Sean's words

On 2026-12-28, as the study of the sums' wall went on:

- "For large photonics problems keeping the wall count small, e.g. via source merging, is critical for performance."
- "to me all this points the need for a more aggressive wall source merge rule. the finding makes sense---every source we add to the model increases the cost, and we should be loath to over-build."
- "the need to rank up is real, but we want it to somewhat of a last resort"
- "I think our current rule looks at relative field overlaps before deciding to merge or not. That still feels like the right rule. Maybe we just need to change the magnitude where that happens." And, told that the test is an absolute bound: "ah that isn't what I intended! it's a likely cause for major slow downs".
- "Yes, we absolutely need to be packing before the model runs out of space."

The same evening the merge before the model is full turned out to break the programs of dependent families (below), and he decided: "Yes, for now we only put in the sure improvements." Of a merge that could be tried early after all: "This is a great experiment for the next session." And of every part of this work: "wherever possible we want to reuse existing code".

So the question, in this brief's words and not his: is there a merge of wall sources that acts before the model is full, keeps what it gives the sums, a model of half the size, and leaves the programs that need their sources apart as they ship? Find one, with the measurements that say it is safe; or show by measurements why there is none, and what keeps a model small in its place. Either is an answer.

## Where things stand

Three things came out of `experimental/faceSources/`, and Sean decided on each that day:

1. **The source at a rank-up**, to be built by the session on the solve. Where the direction is the vector w of a check that refused a trial, the source is the normalized A⁻¹(w + ηz/√n), z of random signs, by one more column of the slot's solve (his proposal: "the exact eigenvector + some noise followed by another inverse solve"). With η = 1 and nothing else changed, the eight cases of the clocks converge at the shipped capacity, where sum256 and sum257 as shipped do not, and the eighteen dependent programs are as shipped (1892 steps for 1900).
2. **The count where the diagonal is flat**, to be built: "Count, yes let's hand it over. Clear improvement." It is what makes solves of 513 to 2049 variables affordable (`--zeroSet=64` below).
3. **The merge.** As shipped nothing is ever packed: the test is an absolute bound, 10⁻⁶ where the pairings on offer are 2.3 × 10⁻⁴ to 91, and it is tried only where a source finds the model full. Made relative to the fields' own pairings *at the trigger it has*, the test leaves every program converging and changes little (the one cost seen: lifted8, whose model stays full, takes 192 steps for 175 with two packs). *Before every source* it is this brief's subject, and is held back.

Before anything else, see what of 1 to 3 is on the two repositories' `main` by then (the playground's `_rankUp!` in `src/dual/wall.jl`; `_packingReport` in Quadratics' `src/qcqp/barrierModel.jl`; the count's threshold under `src/solve/`), and say in this README which were. Where one is not, `faceSources.jl` has it as an option, by functions defined again in the session.

## Where to start

- **Quadratics.jl**: `claude/fan-out-study` (`02d0ca7` or later) until Sean says where it went; this folder and `experimental/faceSources/` are on it. **subSetSum-playground**: `claude/fan-out-study` (`d80fc22` or later), for `experiments/faceSources.jl` and the records.
- Everything cited here was run on Quadratics `7125d3e` (`claude/restructure-stage3`) with the playground at `ecae646`. On 2026-12-28 Quadratics' `main` (`917282d`) had the same `src/qcqp/` and `src/types/`, and the playground's `main` the same tree as `ecae646`. The solve is being restructured: if the functions named below have moved, find them by name, and run the shipped lines of "The programs and the bar" again before anything is compared with them.
- Read first, in this order: both `CLAUDE.md` files; Quadratics' developer notes §1, "Deflation by fields" and "Two merges", and §10, "The barrier model" with "A full model" and "The open questions, pinned"; the plan's §6.3 (`docs/plans/plan.md`), whose first question, packing's drift, this experiment takes up; `experimental/faceSources/README.md`, the findings and section 6; `forTheSolveSession.md` there, B, C.8 and F; the playground's developer notes on the wall (§5) and the feasibility phase (§3), and its `experiments/README.md`.
- The code. Quadratics, `src/qcqp/barrierModel.jl`: `recentreWalls!`, `consolidateWalls!`, `_observeWall!`, `_packingReport`, `_budgetedColouring`, `_packWalls!`, `_packWeights`, `_blindWeight`, `_coverage`, `_dissolveBlindSpots!`, `_recombineModel!`, `_growWhenFull!`. The playground: `src/dual/wall.jl` (`_rankUp!`, `_seen`, `_unseenWall`, `_addSource!`, `_settle!`), `src/dual/inner/innerSolve.jl` (its two calls of `_rankUp!`), `src/dual/outer/polish.jl` and `lockIn.jl`.

## What must not be touched

Unless Sean says otherwise at the start, the rules of the fan-out study hold, since another session is restructuring the solve and building on it at the same time:

- No change under `src/`, `test/`, `docs/developer-notes.md`, `docs/manual.md` or `docs/plans/` of either repository. If something there looks wrong, write it down with a reproducer and tell Sean; do not fix it.
- The work goes in new files: this folder, whose README then says what was measured, what it shows and what is open, with this brief kept below it or replaced by its answers; and scripts in the playground's `experiments/` with their records in `experiments/results/`, named as the README there says.
- A rule is tried by defining a function of the package, or of the playground's solve, again in the session, from its own text with a line or two replaced. `faceSources.jl` does it for `_packingReport`, `_dissolveBlindSpots!`, `_rankUp!` and the inner policy's `blockSteps` (`hookPacking!`, `hookBlind!`, `hookRankUp!`, `hookBlockSteps!`): nothing of the packages' sources changes, and a record says which lines were replaced.
- Never push to `main`; no pull request unless Sean asks for one; no package `Manifest.toml` committed.

## What is known

All of it at Quadratics `7125d3e` with the playground at `ecae646`, the checks' default bracket, Float64, four Julia and four BLAS threads, the faer backend, one start a program unless starts are named. "Steps/walls" are a solve's accepted steps and the sources it ends with. The records are `experiments/results/faceSources-<commit>-Q7125d3e-Pecae646-<options>.txt`.

### The merge as it ships

- **The test** (`_packingReport`): for the K sources' fields at a solved slot, P[k, l] is the largest of |Re yₖᴴAᵢyₗ| over every family's constraints (`crossPairings!`). Sources k and l may not share a pack where 2P[k, l] > `packTolerance` (the playground passes its policy's `deflation`, 10⁻⁶) or where the pair moves the gap term by more than `gapTolerance`·|D| (10⁻⁷|D|). The packs are the classes of a greedy colouring (`_budgetedColouring`), each class within the same two bounds as a whole. Sources added since the last re-centring are never packed.
- **A pack** (`_packWalls!`): one source, the sum Σⱼμⱼŵⱼ of its members with the weights they had, its field the sum of theirs, with no solve. It takes a column from every later solve. It counts for as many shares of the budget as it has members, and a re-centring sets its magnitude as a whole (`recentreWalls!`: "packs are atomic and keep theirs"), so its members keep the ratio they were packed with while the multipliers move on. Its members' unit directions stay in the model's memory on the host.
- **The trigger** (`_observeWall!`): a compaction with packing is tried only where a new wall direction finds the model full; then the model grows where it may, and else replaces its weakest source. Between stages the playground's `_settle!` consolidates without packing.
- **The way back** (`_dissolveBlindSpots!`): a new wall direction that has a blind weight of `blindSpotFraction` (0.5) or more for a pack dissolves it, its members returning as fresh sources, if the model has room for all of them and the direction. The blind weight is the direction's weight in the span of the pack's members times the share of their sight of it that the superposition lacks.
- **Why it is so** (the notes' §1, "Two merges", and §10, "A full model", 2026-12-10). The first design packed at every consolidation, and: "Packed at every consolidation, late in a solve, sources that a program then needed apart were merged while most of the capacity stood empty." Packing became the compaction of a full model. With the absolute test no pack then formed on any coupled instance, so the plan's question of a pack's drift (§6.3) stayed "open until a program makes the questions bite". With a relative test packs form on coupled programs, and it bites.

### The merge as it was tried

- **The measure** (`--packRelative=ρ`; the normalization is the study's choice and not Sean's): the edge test becomes P[k, l]/√(P[k, k]P[l, l]) > ρ, with the same P. It is 0 to 1 for the sums and can pass 1 where constraints are indefinite (level two: up to 1.07). In these runs a class has no budget of its own, and the gap term no bound unless the next but one is given.
- **The trigger** (`--packFrom=2`): in `_rankUp!`, before every source that has a direction, once the model holds two sources and the slot is solved inside the wall, `consolidateWalls!(L, cur; pack = true)`. "Before every source" below.
- **The gap term's bound** (`--packValue=0.1`): a pack, and a class as a whole, may move the gap term by a tenth of the barrier's energy at the point, which is the fraction of a stage's own test. "Gap term bounded" below.
- **The source**: `--source=noisy --noise=1`, item 1 above.

### What it gives the sums

The noisy source in every line; steps/walls:

| | sum21 | sum81 | sum129 | sum128 | sum256 | sum257 | cut32 | lifted5 |
|---|---|---|---|---|---|---|---|---|
| no merge | 94/12 | 94/12 | 104/16 | 104/16 | 99/14 | 87/13 | 105/7 | 128/7 |
| 0.2, at a full model | 94/12 | 94/12 | 105/13 | 101/14 | 98/10 | 87/8 | 105/7 | 128/7 |
| 0.2, before every source | 99/6 | 88/5 | 110/6 | 114/5 | 138/8 | 111/5 | 102/5 | 146/7 |

With the count at a flat diagonal (`--zeroSet=64`); the seconds were taken while another session's processes ran on the machine's other cores:

| | sum513 | sum1025 | sum2049 |
|---|---|---|---|
| 0.2, at a full model | 78/12, 5.19 s | 118/14, 15.44 s | 85/12, 20.13 s |
| 0.2, before every source | 82/4, 3.49 s | 201/7, 18.04 s | 107/5, 13.40 s |

The gain is the model's size, and with it the cost of a step: 5 walls for 12 at 2049 variables, 125 ms a step for 237. It is not fewer steps: the merged solves take as many or more. With the gap term bounded the six sums are the same to the step (their packs move the gap term by 0.03 to 0.09 of the barrier's energy). From six starts sum256 and sum257 converge 24 times of 24 under the early merge (noise 1 and noise 3) and 12 of 12 with the test at a full model (noise 1).

### What it breaks

The programs of the playground's `dependentConstraints.jl`: a form on each half of the variables and on their sum, each held to an interval (its header: "the case of a photonic design whose power is constrained in each region and in all of them"). `joint` and `own` are the clocks' two. The family is the set `joint` at the width 10⁻⁵, seeds 3 to 20, first start, twelve variables (`faceSources.jl`'s cases `joint3..20`; `joint` is `joint7`), and the same at 24 variables for seeds 3 to 10 (`joint3..10n24`). As shipped the eighteen end with 9 to 11 walls of a capacity of 11, and the eight at 24 variables with 17 to 22.

Four programs, the merge alone (steps/walls):

| | own | joint | lifted6 | lifted7 |
|---|---|---|---|---|
| as shipped | 115/11 | 136/11 | 302/14 | 162/24 |
| 0.2, at a full model | 115/11 | 138/11 | 302/14 | 162/24 |
| 0.05, before every source | 127/11 | 125/11 | 311/14 | 176/24 |
| 0.1, before every source | 115/9 | 133/11 | 311/14 | 176/24 |
| 0.2, before every source | 144/11 | **3291**/11 | 311/14 | 192/24 |
| 0.2, once the model holds 8 | 150/10 | 824/11 | 311/14 | 169/24 |
| 0.2, before every source, gap term bounded | 144/11 | 738/10 | 311/14 | 192/24 |

The family of eighteen (the merge alone unless a source is named; steps of the eighteen together, the largest of one program, the walls at the end):

| | converged | steps | largest | walls | the others ended |
|---|---|---|---|---|---|
| as shipped | 18 | 1900 | 148 | 9 to 11 | |
| 0.2, at a full model | 18 | 1902 | 148 | 9 to 11 | |
| noisy source | 18 | 1892 | 148 | 9 to 11 | |
| noisy source; 0.2, at a full model | 18 | 1894 | 148 | 9 to 11 | |
| before every source, bound 0 (nothing may pack) | 18 | 1908 | 148 | 9 to 11 | |
| before every source, 0.05 | 15 | 2481 | 387 | 4 to 11 | 2 in the polish, 1 at the resolution |
| before every source, 0.1 | 13 | 19108 | 15000 | 4 to 11 | 1 at the step budget, 2 at the resolution, 1 in the polish, 1 `failure` |
| before every source, 0.2 | 15 | 6202 | 3291 | 5 to 11 | 2 in the polish, 1 `failure` |
| the same, gap term bounded | 16 | 3262 | 738 | 5 to 11 | 1 in the polish, 1 `failure` |
| the same, the packing without the truncation | 16 | 4717 | 1647 | 5 to 11 | 1 in the polish, 1 `failure` |
| the same, stopped at the first blind spot | 15 | 3409 | 1324 | 8 to 11 | 3 at the resolution |

The family at 24 variables, seeds 3 to 10:

| | converged | steps | largest | walls | the other ended |
|---|---|---|---|---|---|
| as shipped | 8 | 1004 | 145 | 17 to 22 | |
| before every source, 0.2, gap term bounded | 7 | 1621 | 458 | 11 to 17 | in the polish (residual 2 × 10⁻⁹) |

No bound that was tried is safe before every source, and a smaller bound is not safer: 0.1 does worse than 0.05 and than 0.2. The compaction is not the cause: with a bound of zero, under which nothing packs, the family is as shipped. The packs are. (`failure`: the solve's own word for an end by a guarded step that failed. lifted6 packs nothing at any bound, its pairs' measure being 0.27 at least, and pays 9 steps for the compactions.)

### Why, as far as the traces say

`faceSources.jl --trace` prints a solve's passes with the packs made between them (the records ending `-trace-joint.txt`). Three things, each seen on `joint` and in how the family's solves end; the family's other failures were not traced.

1. **A late pack moves the dual by far more than its stage resolves.** As shipped `joint` holds 11 columns from stage 3 on and takes one short pass a stage. At 0.2 before every source it is on the same track through 109 steps; then three packs at stage 8 move the gap term by 92, 74 and 127 times the barrier's energy there, one at stage 9 by 5320 times, one at stage 10 by 1550. A stage's test is of a tenth of that energy. 3182 of the 3291 steps come after the first of these packs. The measure is relative to the fields, and nothing in it knows the stage. The gap term's bound takes this away (738 steps) and is not enough.
2. **A pack is one rigid column where the program needs several.** With the gap term bounded, `joint` holds 10 packed columns through stages 7 to 9 with its best certified dual 2.2 to 2.6 × 10⁻⁶ above the optimum, where as shipped it is within 6 × 10⁻⁸ at stage 8. The stages' tests pass: the solve has converged for the model it has. Inner solves then run to their 200 steps, and the value falls to the optimum's when an eleventh source goes in, at pass 17. Without the bound, 8 of the 37 wall directions that the model took in fell in a pack's blind spot and 3 packs were dissolved: the model had no room for the others' members.
3. **The feasibility phase fails on a packed model.** `joint9` with the gap term bounded reaches the optimum's dual with five columns of eleven sources and ends `failure` (two polish checks in its ledger, residual 2); `joint14` ends in the polish, as `joint4` and `joint18` do at 0.05. The phase is Newton's method on the moments of the span of the model's columns (`lockIn.jl`), and a pack has one column where its members had p.

And what the test did not see: the pairs whose packs broke three of the family's programs at 0.05 had measures of 0.05 at most. Small at the point of packing did not mean apart.

### What was tried against it

| | on | result |
|---|---|---|
| a smaller bound | the family | 15 of 18 at 0.05, 13 of 18 at 0.1 |
| the merge only once the model holds 8 (`--packFrom=8`) | `joint` | 824 steps for 136 |
| the gap term bounded by a tenth of the barrier's energy (`--packValue=0.1`) | `joint`; the family; the family at 24 | 738 steps; 16 of 18; 7 of 8 |
| the packing without the truncation before it (`--packOnly`) | the family | 16 of 18, 4717 steps for 1900 |
| the early merge stopped at the model's first blind-spot signal (`--packUntilBlind`) | `joint`; the family | the signal fires at stage 4 and the solve ends at the method's resolution; 15 of 18, the signal firing in all eighteen (1 to 6 times a solve, 27 of 35 packs dissolved) |

And in a merge's place, a later rank-up, the test at a full model:

| | on | result |
|---|---|---|
| a source only after 4 or 8 blocked steps in a row (`--blockSteps`; 2 as shipped) | the eight | fewer walls on the sums (4 sources in all at 21 and 81 variables); lifted5 905 and 4922 steps for 128 |
| a source only where the solve asks along the same wall twice running (`--sameWall`) | the eight; the family | a quarter more steps on the sums, lifted5 235; 17 of 18, one at its budget of 15000 steps |

Every rule so far that keeps the model small without asking whether the program needs the source costs the programs that do: the early pack, a limit on the count, the later rank-up.

## To find out

### Part 1: measure before a rule is built

None of these changes a rule: each is a few lines in a script of the session and a record. They come first because they can strike candidates of Part 2 before any is built, and they are ordered by how much they could strike.

1. **What a pack's members would be apart.** After each pack that the early merge makes, at every later settle, one more solve of the pack's member directions at the verified point: the memory holds their unit directions (a pack's `constituents`, in the memory's coordinates; `_dissolveBlindSpots!` shows how a direction is formed from them), and `faceSources.jl`'s `fieldOf` shows the solve of one more column over the slot's setup. From the members' fields, for each pack and settle: (i) the drift, by the notes' measure, the largest over the smallest of eⱼ = |aⱼ|²ûⱼᴴA⁻¹ûⱼ, which is 1 at equal shares and was 2.4 to 3.5 on the separable model, the one place where packs had formed before; (ii) the members' measure now against what it was at packing; (iii) the gap term's cross term now against the barrier's energy now. On `joint` at 0.2 with and without the gap term bounded, on `joint4`, `joint15` and `joint18` at 0.05, on `joint9` and `joint14` with the bound, and on sum129 and sum257 for contrast. *It decides* whether a pack goes wrong because its weights drift (then setting them again may do), because its members come to interact (then it has to be undone, and new weights will not do), or by neither (then no test on the members sees it, and 3 is the question).
2. **How the measure moves along a solve.** With nothing packed (the bound at zero before every source, so that the compaction's report is taken at every rank-up), the measure's matrix at every report. A re-centring rotates the unpacked sources to the Ritz vectors of their span, so a pair is not the same pair a stage later: the record is of the distribution by stage, how many pairs lie under 0.05, 0.1 and 0.2, and of what the rotation does to a pair that was under the bound. On the family and on the sums. *It decides* whether "small at one point" tells the two kinds of program apart at any bound or stage, and so whether any rule on the measure alone can be safe.
3. **How many columns a program needs.** Three readings. Dense, at the last multipliers of the shipped solve: the dimension of A's near-kernel and the rank of the moment that the solve keeps (the fields' singular values). From the model, at no cost: `barrierReport`'s `faceCount` beside K at every settle. By a probe: `--limit=N` for N from 2 to 11, with the noisy source, on the family and on three sums; the limit takes every later wall for one the barrier sees, so it says whether N sources of the kind the solve happens to take were enough, and proves no lower bound. *It decides* whether the family's programs need their nine to eleven columns, in which case no merge can give them fewer and the safe rule is one that knows such a program and leaves it alone (candidate F), or whether fewer would do and it is the pack's construction that fails (candidates C to E).
4. **The feasibility phase from the packed and from the unpacked model.** At the end of the gap's part of `joint9` and `joint14` (gap term bounded), `joint4` and `joint18` (0.05) and `joint19` (0.2): `polish!` as it is, and from the same point with every pack dissolved first, the model grown where it must (`growWalls!`), by one solve. *It decides* candidate A.
5. **What the trigger costs where nothing packs.** On `own`, 17 compactions take about a second of a solve of 3.1 s (1.3 s as shipped), and on the family a bound of zero costs 8 steps in 1900. Split a compaction's time between the truncation's report, the packing's report and the recombination, on `own`, lifted6 and sum2049, and say what a cheap test ahead of it could skip.

### Part 2: the candidates

In the order this brief would try them; Part 1 may reorder them or strike some. Each is tried on `joint`, on the programs that fail at 0.05, on `joint9` and `joint14`, and on two sums, before any goes to every program. None is built, and none is known to work.

- **A. Packs taken apart before the feasibility phase.** At the end of the gap's part, before `polish!`, every pack that keeps its constituents is dissolved (the loop of `_dissolveBlindSpots!` without its test, the model grown where it must) and the slot is solved once with the members' columns. A pack is then a device of the stages, where a column is paid at every step, and the phase that needs the rank has it. It answers the third mechanism alone. Its cost is one solve of all the members' columns, and their memory on the device at the end: say what that is against what the stages saved.
- **B. The gap term's bound in the barrier's scale, kept on.** A tenth as run: it costs the sums nothing and takes the first mechanism away. Not swept (0.03, 0.3), and a class's own budget (`--packClass`) was never run with the relative measure.
- **C. A pack's weights set again at a re-centring, and its test taken again there.** For each pack that keeps its constituents: its members' fields by one solve of p columns, their unit energies, the weights that give each member one share, and with the fields at hand the pack's own test on its members as they are now; a pack that fails it is dissolved. By the model's own operations: the pack removed (`_removeSource!`), its members added as a dissolution adds them (`_addSource!`), the slot solved, and the members recombined into one column with the new weights (`_recombineModel!`, as `_packWalls!` calls it). This is the notes' "Re-centring inside a pack", not built on 2026-12-12 since "A new weighting is a new direction, outside the span of the sources, whose field takes a solve column: the price of dissolving the pack for one solve", and since the drift had stayed within 3.5 where packs formed at all. They now form on coupled programs. The account to give: the columns solved a stage with it (K at every solve, and the packs' members once) against the model unpacked (the members at every solve). If Part 1's first item says the members must be weighed apart within an inner solve, no new weights between stages will do, and C is struck.
- **D. Room for a pack that must be undone.** `_dissolveBlindSpots!` passes over a pack whose members the model has no room for. Two variants: the model grows for a dissolution as it does for a source (`_growWhenFull!` ahead of the room test), or the pack gives up one member only, the one with the most sight of the direction, and the rest stay packed. On the three programs that `--packUntilBlind` leaves at the resolution (`joint7`, `joint8`, `joint14`) and on the family.
- **E. A pack on probation.** A class that passes the test is recorded and its members keep their columns for a stage, held out of the re-centring's rotation as packs are; at the next settle they become a pack only if they pass again. It costs a stage of the saving and no solve. It is aimed at "small at one point", and Part 1's second item says whether a second point would have told the family's pairs from the sums'.
- **F. A rule that knows which program it is on.** If Part 1's third item says that the family needs its columns and the sums do not, no pack serves both, and the question becomes a signal, read from what the model has, that says which is which before a pack is made. Three to test against that item's answer: the face count beside the number of sources (the notes, of the model's alert: "a face count of all the sources says that the wall needs what the model cannot hold, and a lower one that the model could be compacted"); the share of rank-ups whose direction `_unseenWall` names on a face that the sources span already (8 of 10 and 6 of 13 later sources in the two solves traced); the blind-spot signal, which fires in every one of the family's eighteen, in `joint` by stage 4, and was not counted on the sums under the early merge.
- **G. Fewer sources asked for.** Not a merge: the other way to a small model, and Sean's "last resort". `_seen` tests a direction's weight in the *span* of the sources (`wallCoverage` of 0.75 or more), and where it holds `_unseenWall` looks for another direction of the same face. A test by strength, whether the barrier's term along the direction met, Σₖμₖ²|ŵₖᴴv|², is already what a new source's share would add, would leave the step as one that overshot. `--blockSteps` and `--sameWall` were blunt forms of it and cost the programs that need the source; this one would have to tell them apart. Last in the order.

### Part 3: the rule on every program

What survives Part 2, alone and with B, on every program of the next section, from six starts where its table says so, with the ends audited. Then its cost: columns solved, compactions and their seconds, and the solves of 513 to 2049 variables against the two lines of "What it gives the sums".

## The programs and the bar

As shipped at `7125d3e` (steps/walls), and under the safe rule, the noisy source with the test at 0.2 at a full model:

| | as shipped | safe rule |
|---|---|---|
| sum21, sum81, sum129, sum128 | 93/12, 140/24, 129/20, 106/13 | 94/12, 94/12, 105/13, 101/14 |
| sum256, sum257 | do not converge | 98/10, 87/8 |
| sum513, sum1025, sum2049 (`--zeroSet=64`) | not run | 78/12, 118/14, 85/12 |
| cut32, lifted5 | 90/6, 128/7 | 105/7, 128/7 |
| knap12, lifted3 | 77/2, 65/2 | 82/2, 65/2 |
| own, joint | 115/11, 136/11 | 115/11, 138/11 |
| lifted6, lifted7, lifted8 | 302/14, 162/24, 175/24 | 302/14, 162/24, 192/24 |
| the family, 12 variables | 18 of 18, 1900 steps, 148 at most | 18 of 18, 1894, 148 at most |
| the family, 24 variables | 8 of 8, 1004 steps, 145 at most | not run |

The safe rule is not free on every program. With the noisy source cut32 takes 105 steps for 90 (93 to 114 over the variants that were run), and knap12 82 for 77, the source's rule replacing one of its three sources. And lifted8, the one program here whose model stays full (24 sources after its one growth, with sources replaced), takes 192 for 175: there the test at a full model packs two pairs, at measures of 0.196 and 0.198, and with the bound at 0.15, under which neither packs, the solve is as shipped to the count (175 steps, 210 checks). So a pack costs steps at the package's own trigger too, and the bound of 0.2 is no more settled there than before every source. With the package's bound on the gap term kept beside the relative test (10⁻⁷|D|, `--packGap=1e-7`: the form that Quadratics' pull request 51 builds), neither pair of lifted8 packs and it is as shipped, `joint` too; of the four larger sums under the noisy source only sum256 then packs (98/10), and sum129, sum128 and sum257 are as with no merge (104/16, 104/16, 87/13).

The bar is this brief's proposal, for Sean to change:

1. Every program that converges under the safe rule converges, and every audited end is what its solve says (`--audit`: the end recomputed in BigFloat from the instance's dense terms). No end of a solve under the merge before every source has been audited yet; under a rule that is proposed, the family's eighteen and five sums at least are.
2. The dependent family, at 12 and at 24 variables: all converge, their steps together within 5% of the safe rule's, and no program above one and a half times its own. Where nothing packs the path alone moves the eighteen's total between 1892 and 1908.
3. lifted5, cut32, knap12, level two of 3 and of 6 to 8, own and joint: within 10% of their steps under the safe rule.
4. The sums keep the model: at 513 to 2049 variables no more than 8 walls at the end (the early merge: 4, 7 and 5; the safe rule: 12, 14 and 12), and sum256 and sum257 converge from six starts 12 times of 12.
5. A solve in which the rule packs nothing is within 2% of its steps, and of its seconds in a second solve of the same process.

Not run by anyone yet, and wanted where the session can: a weighted sum; a complex program; the family's other widths (10⁻⁴, 10⁻⁶) and the sets `own` and `parts` of `dependentConstraints.jl`; and something photonic. The playground's `barrierRank.jl` ran the photonic toy with packing at every settle in an earlier round, under the absolute test, and reports K, the face count and a pack's drift along a run: whether it runs at today's `main`, and what it does with the relative measure, was not checked. Whether photonic programs are nearer the sums, whose sources a merge may superpose, or the dependent programs, which it breaks, is the thing nobody knows, and the reason for the bar's first three lines.

## The tools

- `experiments/faceSources.jl` (its header describes every option): `--source=noisy --noise=η`; `--packRelative=ρ`; `--packFrom=N`; `--packValue=κ`; `--packOnly`; `--packUntilBlind`; `--blockSteps=M`; `--sameWall`; `--limit=N`; `--trace` (a solve's passes with its packs); `--seeds=A-B` (starts; 0 is the campaign's first); `--audit`; `--zeroSet=64` (the count at a flat diagonal, for 513 variables and more); `--capacity=N`. Cases: the clocks' names (`sum21` … `sum2049`, `cut32`, `knap12`, `lifted3` and `lifted5` to `lifted8`, `own`, `joint`), `jointS..T` and `ownS..T` for the dependent sets by seed, with `nN` appended for N variables.
- Cases run in the order of the clocks' list, not of the arguments. The first case of each structure in a process carries tens of seconds of compilation (the first count under the margin alone some twenty): compare steps freely, and seconds only between warm lines, or from the second solve of one process (`--seeds=0-1`).
- A new rule is one more option there, or a script beside it that includes it. Records take the script's last commit in their names: commit the script before the run that is to be kept.
- Timings: four Julia and four BLAS threads, one process alone on the machine, and say when it was not. On the machine of the fan-out study the session's queue (`deviceTests/logs/session-2026-12-27/scripts`: `queue.sh`, `checkConvergedRun.sh`) ran one record at a time on the performance cores and wrote the machine's state into each record.
- The environment: the playground's `experiments/README.md`, "A version of Quadratics under development".

## What to hand back

- This README rewritten: what was measured, on what, what it shows, what is open; the brief kept below it or replaced by its answers. Tables with units, medians and worsts where a number varies, and which records each comes from.
- For the plan's §6.3, under a heading of its own: its first two questions (a pack's drift, how often to test again and when dissolving pays; which pack to freeze), each with the answer or "not settled, because".
- For the session on the solve: what it would change, function by function, each with the reproducer that shows it, and what it should leave alone.
- What was not run, and every run that failed. The fan-out brief's rule holds: "Report faithfully. A run that failed, a comparison that was skipped, a number from a busy machine: say so beside it."

## House rules that bite on this work

- Every type and operation supports GPU arrays: arrays are type parameters, operations are broadcasts, reductions and matrix products, never scalar indexing. Prototypes follow it too. (The model's memory and its coordinates are on the host by design; the fields are not.)
- Tolerances are explicit parameters: a bound of a rule is an option with its default said, never a literal in a test.
- Exact references wherever a size allows: the ends by `--audit`, and a dense A where a diagnostic asks for a spectrum.
- camelCase, Greek letters where the notes use them, 80 columns in code, nothing exported, a declared return type on every function.
- Before a numerical change of the solve is proposed: the playground's `experiments/dualSolveProperties.jl` and a few hundred perturbed starts, which CI does not run.

## What this brief is not sure of

- The three mechanisms are read from the traces of one program (`joint` at 0.2, with and without the gap term bounded, and stopped at the first blind spot) and from how the family's solves ended. They are a reading; Part 1 is there to test it.
- Whether a pack goes wrong by its frozen weights or by its members coming to interact was not measured, and neither was how the measure of a pair moves from stage to stage on any program.
- Whether the family's programs need nine to eleven columns, or end with them because nothing takes them away.
- The measure's normalization is the study's. Each pairing is taken at the constraint where it is largest, so the ratio compares the largest cross term with the largest own terms; a ratio taken constraint by constraint, or by the fields' Gram, was not tried.
- The seconds: most records were taken on the performance cores while another session's processes ran on the efficiency cores. Steps, walls and ends do not depend on that; seconds are upper estimates unless a record's sheet says the machine was quiet.
