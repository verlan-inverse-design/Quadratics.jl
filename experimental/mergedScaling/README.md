# The merged solve's scaling and speed

A study (Sean, 2026-12-31): "We need to eliminate anything that doesn't scale with size (supposing diagonal + low rank blocks)", and of the merged solve as it stands, "it's beautifully precise, now make it fast!".
The merged solve is the developer notes' §6, "The merged solve"; its code is `src/solve/merged/`.
The restructuring session's reading of `main` at `9d5b8ea` opened it (its note of 2026-12-31, 17:45 UTC), and this file keeps what the study measures and what it changes.

## What scaling means here

A quadratic of $n$ rows in $K$ blocks, each with its diagonal and a group of $r$ columns, and $g$ columns or equalities that reach many blocks.
- Time of the order $nr^{2}$ plus what the $g$ columns cost, and memory of the order $nr$.
- The work of one block independent of $K$.
- The accuracy of a result and of a certificate independent of $n$.
- Beside these, the constant: a solve of a few dozen rows with a few dozen right-hand sides, which is what a dual solve asks a hundred times, costs no more than the bordered systems' does.

## How it is measured

`measure.jl` (its head has the studies): the second call's seconds and what a call allocates, for the merged solve without a plan and with the package's, beside the bordered systems' whole path and their block path.

```
julia --project=ENV --threads=4 experimental/mergedScaling/measure.jl STUDY [SIZE...]
```

A timing is taken with nothing else running beside it, on one BLAS thread.
The playground's dual solves at the two defaults are the other measure (`experiments/dualSolveProfile.jl`'s ten cases, each default on its own tree).
"The merged default" below is the measurement's: a tree in which `merged = true` is made the default of `DirectSolve` and of `InertiaCount`, so that every slot of a dual solve takes the merged solve. In the package the bordered systems are the default and the merged solve is the option that is asked for accuracy (Sean, 2027-01-01: both solves stay).

## Decided, and next (Sean, 2027-01-01)

Of what the study left for him; it went into `main` that day (PR 94).

- **The sources keep verified rounds** ("Yes keep them verified"). Item 10.
- **Equalities over parts are declined beyond a size** ("the one equality isn't the right move. we need to be clear about this in the manual, but the performance gap is too large"). Built: item 16, and the manual says it first of what the option is not for.
- **Next: each column of a solve settled by itself** ("these points should be pursued"). Item 10, *left*. Taken up by the wall-model session.
- **Next: the wall's check from a merged setup** (the same word). Below, "The dual solves by their starts": a check costs 6 to 20 % more after a merged solve, and it is the larger part of a dual solve after either. Taken up by the wall-model session.
- **The limits become options of `DirectSolve`** ("Limits as an option is good"). Item 6. Built on 2027-01-02, by the restructuring session.

## The items

In the order they were taken. Each has what stood behind it in the code, and what was done or is left.

1. **The raised rows' columns over the rows** (`_sweptRaise`, `src/solve/merged/point.jl`). `B`, $n$ by the raised rows, grown at each round, and two arrays more of its size: with $s$ rows raised, memory $ns$ and time $ns^{2}$ a round. *Done.* Off the raised rows $`\mathbf{B} = -\hat{\mathbf{D}}_{0}^{-1/2}\mathbf{Q}_{E}\mathbf{Y}`$ with $`\mathbf{Y} = \mathbf{T}_{D}^{-1}(\mathbf{P}\mathbf{V})`$, and the one thing read of it is the diagonal of $`\mathbf{B}\,\text{inner}^{-1}\mathbf{B}^{\dagger}`$: $`\text{drop}_{i} = \mathbf{q}_{i}\mathbf{N}\mathbf{q}_{i}^{\dagger}/\hat{d}_{0,i}`$ with $`\mathbf{N} = \mathbf{Y}\,\text{inner}^{-1}\mathbf{Y}^{\dagger}`$ of the columns' order, one product $`\mathbf{Q}_{E}\mathbf{N}`$ over the rows and a sum along each row (the restructuring session's form, `_droppedBy`). Taken beyond as many raised rows as columns; below that the columns are kept, the cheaper form there, and its results stay to the bit.
2. **The raised rows' systems** (`_sweptRaise`'s `inner`, `_raisedCorrection`). Cubic in the raised rows, in the wide type for the correction, and the limit on their number was half the rows, compared after the sweep. *Done.* The limit is 256 (`_GUARD_LIMITS.raised`), counted before a Gram matrix is made and inside each sweep; beyond it the dense solve takes a quadratic of at most 256 directions, the factored form one of at most 512 rows with every row raised that asks for it, and the merged solve declines any other (`:raised`, the bordered systems' solve). A definite quadratic does not reach the limit: with cores of one sign the readings sum to the columns' number at the most, so that at most 16/15 of them are amplified beyond sixteen at any diagonal. The limit holds for the counts at a shift as well (`_shiftedCount`): beyond it a quadratic of more than 256 directions has no certified count at a shift that raises so many rows, where it had one at the cube of their number.
3. **The split over blocks that nothing joins** (`_splitPoint`, `src/solve/merged/solve.jl`). Each part's quadratic was the package's `retract`, which copies and evaluates the parts of all the other blocks: of the order $n$ for each of $K$ parts, 3 GB at 512 blocks. *Done* (the branch `claude/merged-split`, merged): each part's quadratic from the block plan's chunk of its blocks (`_blockChunks`, `_chunkQuadratic`, `_partQuadratic`), the quadratic that `retract` makes but for the constant, which no point reads; a mixed quadratic and one with rule parts still take `retract`. A part costs the same at every $K$ (below, "By the sizes": 59 to 61 µs a block from 64 to 512 blocks, where the block path's chunk costs 9 to 11). *Left:* the parts are solved one after another (they share the held factors' state and stop at the first decline), and `retract`'s `_fixedValue` and `_keptOffsets` stay of the order $K$ a part for the quadratics that still take it.
4. **Columns that reach many blocks** (`_columnSets`, `_asOneGroup`, `_setsFactor`). One column over all the rows puts every group in one set and all the columns on every row: time $nk^{2}$ and memory $nk$ with $k = Kr + g$, and a small system of the order $k$ in the wide type. *Half done.* Where the package's own plan sets groups aside as a border, the merged solve now declines and the bordered systems' block path does the work, as it does under a caller's plan with chunks (`_mergedTakes`). The form that scales here is a point for each chunk and a border of the $g$ columns' order around them, on the model of the rule point (`_rulePoint`: the chunks' solve in the place of the pointwise part's, the border's columns $`\mathbf{Q}_{E}\mathbf{T}_{E}`$, $`\mathbf{Y} = \mathbf{A}_{0}^{-1}\mathbf{Q}_{E}`$ and a system of the border's order in the wide type; the count by Haynsworth's formula from the chunks' certified counts, with the border's part to certify or to take from the block path's certificate). It needs the chunks' quadratic to be solved alone, which a quadratic that is definite only with its border is not. The other form keeps the diagonal as the one thing inverted: the border's columns made orthonormal after the chunks' own, so that the basis is the chunks' side by side and $g$ columns over all the rows; the point's Gram matrix and both triangular factors are then block diagonal with a border of $g$ columns, a chunk's blocks of them that chunk's own, and the small system is the chunks' own systems with a term of rank $g$ between them, $`\boldsymbol{\Delta} + \mathbf{Y}\mathbf{G}\mathbf{Y}^{\dagger}`$ with $\mathbf{G}$ the border's core: the split's parts as they are made now, and a system of order $g$ to join them. *Not built.* Where the columns over all the blocks are equalities' the package's plan keeps the quadratic whole (`blockPlan`: `:auto` with equalities), so that there is no border to decline by, and the merged solve took it as one factor of the rows by all the columns (below, "By the sizes": 2.2 s at 512 blocks, the bordered systems' 0.083): *declined* since 2027-01-01 by the factor's own size (item 16). Equalities are the hard part of either form: the merged solve puts their columns first, so that their coordinates are prescribed, and columns over all the rows put first make every later column dense.
5. **The count's certificate** (`src/solve/merged/count.jl`). Its interval is a priori and grows with the rows (`_γ(n + 4, u)`). The measured remedy is the eliminated count of `experimental/mergedEigen` (the branch `claude/merged-eigen`): every row eliminated through its own entry in the wide type, at one weighted Gram matrix, and the certified inertia of what is left on the columns. *Not taken.*
6. **Limits that are figures in the code**: the dense solve's rows (`_DENSE_ROWS`), the extended solve's work (`_EXTENDED_WORK`), the raised rows' number (`_GUARD_LIMITS.raised`). *Decided* (Sean, 2027-01-01: "Limits as an option is good"): they become options of `DirectSolve`, `_HELD_LIMITS` (item 16) with them. *Built* (2027-01-02): `raisedRows`, `denseFirst`, `denseRows`, `heldTerms`, `heldEntries` and `extendedWork`, of `InertiaCount` and `DirectEigen` too where they read them; the constants are the defaults. `measure.jl` (`tiedStudy`, `denseStudy`) sets a limit for a measurement by the option where it defined the constant again.
7. **A solve's arrays over the rows**, made at every solve and not taken from the workspace. *Done for the solves and their rounds* (`_roundArrays`: one set a solve, looked up once, a task's own where the columns go to tasks; a column's iterates, corrections and errors' remainders formed in them and a host's column refined in its place; the wide products without copies of their operands; the first solve without a copy of the caller's columns nor an array of all of them over the diagonal; the form's unit columns in one array; the guard's reading in one reduction where no row is read): at 100 000 rows under 6 columns a solve made 106 arrays of the rows' order, 160 of its 173 MiB, and makes 17 now, 34 of 40 (`allocations.jl` names each by its line; "The arrays over the rows", below). *Left:* the five arrays of the rows by the columns (the unit columns, the same in the basis's order, $`\mathbf{Q}_{E}`$, its scaled copy for the point's Gram matrix and the columns' adjoint for the wide products: the first two could be one), what the package's own errors allocate inside a round (`_solveErrors!`: the adjoint of each piece of the columns, laid out again at every call, and the three words of each product), and on a device the copies of the whole quadratic to the host (`_hostPoint`, `_hostTwin`).
8. **The rounds' formations.** A right-hand side took three or four formations of its errors, each two or three products of the rows by the columns in the wide type. *Done:* two in the common case (below).
9. **The constant at a few dozen rows.** Measured on the dual solves below: the merged default allocates three to eight times what the bordered systems do, a third of its samples are in dispatch and the runtime, and on Max-Cut at 32 rows a third of the whole dual solve is the small system's products in the wide type, taken one right-hand side at a time and one triangular factor at a time. *Done:* the dense point taken first up to 48 free rows, its condition number read off the working precision's inverse, a system of at most 48 rows solved by its LU factorization in the wide type and a larger one by refinement (the branch `claude/merged-dense`, merged, and `_DENSE_WIDE` after it: refinement at every size made the dual solves' many right-hand sides a quarter to a half dearer; below); and a small system's products with its factors on arrays of its own (`_smallTimes`: the kernel's three words and a column, a task's system its own), one array a product where there were seven, the same result to the bit.
10. **Many right-hand sides** (Sean, 2026-12-31: "the solve should also be capable of accepting multiple right hand sides---with the solve cost per source dropping"). The columns of one solve share the factor, the Gram matrix, the guard and the small system, and their rounds go to tasks on Julia's threads (`_pointRounds`); what does not drop is a column's own rounds, two formations of its errors in the wide type (below, "By the right-hand sides"). *Done:* the tasks (a task of $2^{11}$ terms of work at the least, `_TASK_TERMS`, by measurement), the arrays, the small system's products, the first solve's copies and the columns' adjoint in rows of four (`_laidAdjoint`), all to the bit. A column's result is to the bit its own solve's at a point of the factored form; *left:* where a solution of the solve is open the rounds of every column go on (`_settledSolve!`), and the span's projections and a dense basis's products in the hardware's wide type take all the columns at once (a review of the branch, 2026-12-31). *Decided* (Sean, 2027-01-01): the sources keep verified rounds, and settling each column by itself is the next work (above).
11. **The span's part of a solve** (`_spanPart`, `src/solve/merged/span.jl`). With a wall's span named, $`\mathbf{V}\boldsymbol{\Theta}^{-1}\mathbf{V}^{\dagger}\mathbf{R}`$ in the extended precision by the package's product of two matrices of that type, term by term: a quarter of a slot's solve at 81 rows under a span of 13 columns. *Done:* the kernel's sums on $\mathbf{V}$'s words, which the span's point keeps. `bits.jl` had no solve beside a wall; it has 1152, and all 3624 are the same to the bit.
12. **A small quadratic beside a wall** (`_mergedPoint`, `_DENSE_FIRST`). The dual barrier's small slots name a wall's span at nearly every solve, and the span's point costs a held quadratic's point, the span's fields and a Schur complement in the extended precision before the first right-hand side. *Done:* the dense point is first up to 48 directions wherever a wall's span is named, whatever the columns, two substitutions a right-hand side; beyond its limit on the condition number the span's point as before. It moves the results of those solves (256 of `bits.jl`'s 1152 beside a wall), within what BigFloat shows of either (below).
13. **A refinement's correction beside a wall** (`_heldCorrection`). *A defect, mended.* The dense point answered a slot's correction of stale fields with its own solve of the errors, which are formed in the working precision: the fields' part along the wall, right to a rounding, was left $\varepsilon\kappa(\mathbf{A})$ off ($10^{4}$ to $10^{11}$ roundings at walls of $10^{-3}$ to $10^{-9}$), at a residual that a slot accepts. On `main` for quadratics of at most 16 rows with as many stored columns; items 9 and 12 had widened where it applied. The dense point keeps its wall, and a correction is the held quadratic's, as the span's point makes it. A rule's span point answered the same way (the whole solve; $10^{2}$ to $10^{8}$ roundings off at those walls) and returns the complement's part alone too. No solve moves. The held quadratic's point is made with the solve's own `amplification` and method, and a correction that has none to give reports what every other solve does (it lacked two names that a quadratic in parts reads, and threw there: the same review).
14. **One setup on both sides of a device** (`_heldOn!`). *A defect, mended* (the restructuring session's finding on `main`, 2026-12-31). A slot on a device solved without the wall's span and then with it from one `SolveSetup`, or in the other order, threw: what the setup held from the device was offered on the host, and the reverse. A held factor records its side and is dropped on the other.
15. **One start says little** (`dualStarts.jl`, `tables.jl starts`). The ten cases are one start each, and a dual solve's path turns on its solves' last digits: 115 and 124 steps against 95 and 97 read as a cost of the merged solve on the two dependent programs, and over 24 starts there is none (below). A change is read over starts, by medians.
16. **Equalities over parts** (`_heldApart`, `_HELD_LIMITS`, `src/solve/merged/solve.jl`; Sean, 2027-01-01). An equality joins the blocks that it reaches, and all the columns of what is joined are one factor over all its rows, where the bordered systems form their matrix block by block: the gap to them grows with the parts (below, "Blocks tied by one equality"). *Done:* such a quadratic is declined (`:parts`) where the one factor would be of more than $2^{24}$ terms, the rows by the square of all the columns, and would hold more than twice the entries of the parts' own factors, each with the equalities' columns beside its own. It is asked where the point is made, so that a solve, a Lagrangian's slot and the definite check answer alike whatever plan is given; the structure alone is read. Two parts alike are never declined, nor is a large part with small ones tied to it, nor a dual solve's small slots. The package's block-plan cost model was not the rule: it is the bordered systems', and keeps a few large blocks whole at 28 times their time. *Left:* the form that takes such a quadratic, a plan's chunks on the merged logic with the equalities in their border (item 4).

## What each stage of the rounds buys

`stages.jl`: 1220 right-hand sides of the batteries' quadratics (`test/test_mergedSolve.jl`'s programs, most of them made hard: stiff cores, graded diagonals, equalities, ties, a wall), each solved to a BigFloat reference; errors and corrections in roundings of the solution's length ($\varepsilon\lVert\mathbf{x}\rVert$).

| | median | 90 % | 99 % | largest |
|---|---|---|---|---|
| the first solve | 1.8 | $2.7\times 10^{5}$ | $6.4\times 10^{12}$ | $1.1\times 10^{13}$ |
| after one correction by the factored errors | 0.21 | 0.35 | $9\times 10^{9}$ | $2.4\times 10^{10}$ |
| after one more by the stored errors | 0.21 | 0.29 | $1.3\times 10^{7}$ | $5.7\times 10^{7}$ |

- Where the first correction is at most 64 roundings (1072 of the 1220), the solution after it is within 1.6 roundings in every case and within 0.46 in 99 %; the stored errors' correction then brings the largest to 0.42. A rounded solution's own error is 0.2 by this measure.
- A round was kept where the next correction, formed for that alone, was at most half of its own. The stored errors' first correction, formed at the same solution in any case, says the same in 1110 of the 1112 cases that the factored one keeps.
- Where the first solve is right to a rounding (87 of the 1220; the rule on a well-conditioned quadratic, as `measure.jl`'s are), the next correction is the rounding of the sum, not half of the first, and neither check kept the round: the solve went back to the first solution and took the stored rounds from there, four formations for a solution that was right after one.

So (`_refinedRounds`, 2026-12-31): the form's last round is seen kept by the stored errors' first correction, which the stored rounds then start from; and a round is kept where the correction after it is within a rounding of the solution ($u$ of its length) as well as where it is at most half. Two formations a right-hand side where there were three or four. On the 2440 solves of `bits.jl`: no status and no count changes, 170 solutions differ, by 0.47 of a rounding of their largest entry at the most, no residual is larger, and the products formed fall from 36 674 to 29 506 (with the certificates' own and the solves without rounds among them).

Not taken, and the default's promise would change with either: no round at all where the point's own readings are quiet (no row raised, the small system and the sum's cancellation within 16: 358 of the 1220, the first solve within 26 roundings there); and the factored correction alone where it is at most 64 roundings (1.6 at the most, above).

## Measured

### The dual solves at the two defaults (`main` with #80, 2026-12-31)

The playground's ten cases, one BLAS thread, four performance cores, the least of four solves in each of two rounds by turns; seconds for a whole dual solve, and of its ledger the solves and the checks (bordered / merged).

| case | bordered | merged | merged / bordered | steps | `solve` | `check` |
|---|---|---|---|---|---|---|
| sum21 | 0.258 | 0.541 | 2.10 | 78 / 87 | 0.057 / 0.277 | 0.168 / 0.205 |
| sum81 | 1.216 | 1.835 | 1.51 | 96 / 89 | 0.243 / 0.904 | 0.843 / 0.812 |
| cut32 | 0.314 | 1.594 | 5.07 | 96 / 97 | 0.122 / 1.311 | 0.150 / 0.212 |
| knap12 | 0.153 | 0.143 | 0.94 | 76 | 0.055 / 0.029 | 0.051 / 0.067 |
| lifted3 | 0.271 | 0.250 | 0.92 | 65 | 0.155 / 0.050 | 0.040 / 0.105 |
| lifted5 | 7.361 | 3.639 | 0.49 | 138 / 145 | 5.306 / 0.912 | 1.136 / 1.705 |
| sum21 by products | 0.149 | 0.150 | 1.01 | 100 | 0.048 / 0.049 | 0.047 / 0.047 |
| cut32 by products | 0.343 | 0.340 | 0.99 | 96 | 0.092 / 0.077 | 0.184 / 0.200 |
| own | 1.010 | 1.139 | 1.13 | 95 / 115 | 0.297 / 0.080 | 0.261 / 0.395 |
| joint | 0.811 | 1.739 | 2.14 | 97 / 124 | 0.187 / 0.097 | 0.306 / 0.563 |
| all | 11.88 | 11.37 | 0.96 | | | |

Sampled with the merged default: sum21 allocates 957 MiB a dual solve (311 with the bordered systems), sum81 3190 (1311), cut32 3109 (400). On cut32 the slot solves are 76 % of the samples, `_pointCoordinates` 43 % and the products in the wide type under it 33 %.

### The dual solves with the merged default, `main` beside the branch

`dualTimes.jl` (the playground's ten cases, one BLAS thread, two of Julia's on two performance cores, the least of four solves in each of two rounds by turns; the machine at work beside them, so that a difference of a tenth is not one). Seconds for a whole dual solve, and of its ledger the solves and the checks (`main` / the branch). The branch at `dc1b79a`:

| case | main, s | the branch, s | ratio | steps | columns | `solve` s | `check` s |
|---|---|---|---|---|---|---|---|
| sum21 | 0.556 | 0.387 | 0.70 | 87 | 3553 | 0.312 / 0.151 | 0.196 / 0.200 |
| sum81 | 1.830 | 1.256 | 0.69 | 89 | 6667 | 0.906 / 0.397 | 0.815 / 0.768 |
| cut32 | 1.568 | 0.302 | 0.19 | 97 / 96 | 3622 / 3493 | 1.249 / 0.081 | 0.250 / 0.185 |
| knap12 | 0.143 | 0.127 | 0.89 | 76 | 3626 | 0.028 / 0.027 | 0.066 / 0.057 |
| lifted3 | 0.243 | 0.232 | 0.95 | 65 | 9661 | 0.048 / 0.052 | 0.101 / 0.088 |
| lifted5 | 3.654 | 3.640 | 1.00 | 145 | 112979 | 0.923 / 1.131 | 1.689 / 1.485 |
| sum21 by products | 0.139 | 0.138 | 1.00 | 100 | 6501 | 0.044 / 0.044 | 0.045 / 0.045 |
| cut32 by products | 0.345 | 0.334 | 0.97 | 96 | 3253 | 0.078 / 0.103 | 0.186 / 0.169 |
| own | 1.147 | 1.155 | 1.01 | 115 | 32427 | 0.083 / 0.121 | 0.401 / 0.382 |
| joint | 1.711 | 1.715 | 1.00 | 124 | 35656 | 0.110 / 0.150 | 0.512 / 0.489 |
| all | 11.34 | 9.29 | 0.82 | | | | |

The solves of sum21, sum81 and cut32 are a point's with its rounds: the small system's products on its own arrays, the rounds in the solve's arrays, two formations a right-hand side. Those of knap12, lifted3, lifted5, own and joint are the dense point's, with a few hundred right-hand sides a solve: there the solves were a quarter to a half dearer than on `main`, by the refinement that the dense point had taken up (item 9), while the checks gained by the wide products' copies. The dense point's rule by its size (`_DENSE_WIDE`) answers that:

The dense point's small systems by their factorization in the wide type (`491ec11`):

| case | `dc1b79a`, s | `491ec11`, s | ratio | steps | columns | `solve` s | `check` s |
|---|---|---|---|---|---|---|---|
| sum21 | 0.408 | 0.400 | 0.98 | 87 | 3553 | 0.173 / 0.154 | 0.196 / 0.206 |
| sum81 | 1.282 | 1.316 | 1.03 | 89 | 6667 | 0.442 / 0.418 | 0.725 / 0.799 |
| cut32 | 0.316 | 0.309 | 0.98 | 96 | 3493 | 0.072 / 0.083 | 0.204 / 0.189 |
| knap12 | 0.132 | 0.131 | 0.99 | 76 | 3626 | 0.028 / 0.025 | 0.060 / 0.061 |
| lifted3 | 0.231 | 0.227 | 0.98 | 65 | 9661 | 0.054 / 0.063 | 0.108 / 0.093 |
| lifted5 | 3.676 | 3.467 | 0.94 | 145 | 112979 | 1.084 / 0.907 | 1.591 / 1.542 |
| sum21 by products | 0.132 | 0.129 | 0.98 | 100 | 6501 | 0.042 / 0.041 | 0.043 / 0.043 |
| cut32 by products | 0.323 | 0.334 | 1.03 | 96 | 3253 | 0.087 / 0.074 | 0.178 / 0.199 |
| own | 1.100 | 1.107 | 1.01 | 115 | 32427 | 0.147 / 0.095 | 0.357 / 0.377 |
| joint | 1.640 | 1.596 | 0.97 | 124 | 35656 | 0.145 / 0.095 | 0.440 / 0.455 |
| all | 9.24 | 9.02 | 0.98 | | | | |

The columns' tasks by their work, a task of 2¹² terms at the least where it was one to every two columns (`3c50fc1`): no difference.

| case | `491ec11`, s | `3c50fc1`, s | ratio | steps | columns | `solve` s | `check` s |
|---|---|---|---|---|---|---|---|
| sum21 | 0.403 | 0.398 | 0.99 | 87 | 3553 | 0.139 / 0.166 | 0.226 / 0.193 |
| sum81 | 1.299 | 1.266 | 0.97 | 89 | 6667 | 0.442 / 0.412 | 0.748 / 0.726 |
| cut32 | 0.313 | 0.307 | 0.98 | 96 | 3493 | 0.071 / 0.070 | 0.204 / 0.187 |
| knap12 | 0.124 | 0.126 | 1.02 | 76 | 3626 | 0.023 / 0.024 | 0.058 / 0.058 |
| lifted3 | 0.221 | 0.221 | 1.00 | 65 | 9661 | 0.043 / 0.043 | 0.110 / 0.109 |
| lifted5 | 3.433 | 3.426 | 1.00 | 145 | 112979 | 0.815 / 0.803 | 1.586 / 1.589 |
| sum21 by products | 0.129 | 0.131 | 1.02 | 100 | 6501 | 0.041 / 0.042 | 0.042 / 0.043 |
| cut32 by products | 0.320 | 0.330 | 1.03 | 96 | 3253 | 0.071 / 0.107 | 0.192 / 0.165 |
| own | 1.053 | 1.096 | 1.04 | 115 | 32427 | 0.071 / 0.075 | 0.379 / 0.347 |
| joint | 1.557 | 1.584 | 1.02 | 124 | 35656 | 0.103 / 0.091 | 0.454 / 0.474 |
| all | 8.85 | 8.88 | 1.00 | | | | |

And a task of 2¹⁵ terms at the least, half a millisecond, which leaves the thirteen right-hand sides of a slot's solve at 21 and at 81 rows on one task (sum21, sum81, cut32 and knap12): the slots' solves are the slower without their tasks, so that the rule stays low (2¹¹ terms since `7c0252e`, by the sides below).

| case | 2¹² terms, s | 2¹⁵ terms, s | ratio | steps | columns | `solve` s | `check` s |
|---|---|---|---|---|---|---|---|
| sum21 | 0.407 | 0.412 | 1.01 | 87 | 3553 | 0.150 / 0.192 | 0.215 / 0.180 |
| sum81 | 1.329 | 1.339 | 1.01 | 89 | 6667 | 0.427 / 0.461 | 0.797 / 0.767 |
| cut32 | 0.326 | 0.326 | 1.00 | 96 | 3493 | 0.086 / 0.100 | 0.198 / 0.184 |
| knap12 | 0.130 | 0.128 | 0.98 | 76 | 3626 | 0.024 / 0.024 | 0.060 / 0.059 |
| all | 2.19 | 2.20 | 1.01 | | | | |

The dense point first beside a wall's span up to 48 rows, whatever the columns (sum21 is the one case of the ten that it moves; the others are the control):

| case | `3c50fc1`, s | dense beside a wall, s | ratio | steps | columns | `solve` s | `check` s |
|---|---|---|---|---|---|---|---|
| sum21 | 0.395 | 0.336 | 0.85 | 87 / 81 | 3553 / 4031 | 0.178 / 0.030 | 0.177 / 0.271 |
| sum81 | 1.300 | 1.305 | 1.00 | 89 | 6667 | 0.417 / 0.396 | 0.760 / 0.787 |
| cut32 | 0.322 | 0.315 | 0.98 | 96 | 3493 | 0.074 / 0.084 | 0.194 / 0.193 |
| knap12 | 0.127 | 0.125 | 0.98 | 76 | 3626 | 0.024 / 0.024 | 0.059 / 0.059 |
| own | 1.081 | 1.079 | 1.00 | 115 | 32427 | 0.074 / 0.071 | 0.373 / 0.355 |
| all | 3.23 | 3.16 | 0.98 | | | | |

The bordered default on `main` beside the merged default on the branch at `dc1b79a`, at the same two threads:

| case | bordered, `main`, s | merged, `dc1b79a`, s | ratio | steps | columns | `solve` s | `check` s |
|---|---|---|---|---|---|---|---|
| sum21 | 0.272 | 0.408 | 1.50 | 78 / 87 | 3263 / 3553 | 0.059 / 0.157 | 0.178 / 0.210 |
| sum81 | 1.204 | 1.308 | 1.09 | 96 / 89 | 7453 / 6667 | 0.205 / 0.435 | 0.880 / 0.774 |
| cut32 | 0.325 | 0.317 | 0.98 | 96 | 3493 | 0.135 / 0.073 | 0.145 / 0.205 |
| knap12 | 0.160 | 0.129 | 0.81 | 76 | 3626 | 0.058 / 0.028 | 0.036 / 0.058 |
| lifted3 | 0.320 | 0.241 | 0.75 | 65 | 10660 / 9661 | 0.168 / 0.078 | 0.043 / 0.092 |
| lifted5 | 7.718 | 3.646 | 0.47 | 138 / 145 | 118176 / 112979 | 5.536 / 1.076 | 1.176 / 1.575 |
| sum21 by products | 0.140 | 0.133 | 0.95 | 100 | 6501 | 0.044 / 0.042 | 0.046 / 0.044 |
| cut32 by products | 0.337 | 0.330 | 0.98 | 96 | 3253 | 0.080 / 0.074 | 0.190 / 0.196 |
| own | 1.009 | 1.142 | 1.13 | 95 / 115 | 23278 / 32427 | 0.269 / 0.136 | 0.278 / 0.401 |
| joint | 0.813 | 1.657 | 2.04 | 97 / 124 | 24240 / 35656 | 0.161 / 0.167 | 0.285 / 0.463 |
| all | 12.30 | 9.31 | 0.76 | | | | |

And beside the merged default on the branch at `7c0252e`, the two defaults side by side:

| case | bordered, `main`, s | merged, `7c0252e`, s | ratio | steps | columns | `solve` s | `check` s |
|---|---|---|---|---|---|---|---|
| sum21 | 0.239 | 0.301 | 1.26 | 78 / 81 | 3263 / 4031 | 0.049 / 0.025 | 0.149 / 0.248 |
| sum81 | 1.126 | 1.172 | 1.04 | 96 / 89 | 7453 / 6667 | 0.190 / 0.377 | 0.807 / 0.706 |
| cut32 | 0.292 | 0.281 | 0.96 | 96 | 3493 | 0.088 / 0.088 | 0.169 / 0.162 |
| knap12 | 0.120 | 0.113 | 0.94 | 76 | 3626 | 0.047 / 0.021 | 0.033 / 0.053 |
| lifted3 | 0.237 | 0.194 | 0.82 | 65 | 10660 / 9661 | 0.121 / 0.038 | 0.052 / 0.079 |
| lifted5 | 6.711 | 3.074 | 0.46 | 138 / 145 | 118176 / 112979 | 4.697 / 0.802 | 1.112 / 1.403 |
| sum21 by products | 0.118 | 0.118 | 1.00 | 100 | 6501 | 0.037 / 0.038 | 0.040 / 0.040 |
| cut32 by products | 0.299 | 0.274 | 0.92 | 96 | 3253 | 0.066 / 0.067 | 0.183 / 0.156 |
| own | 0.877 | 0.972 | 1.11 | 95 / 115 | 23278 / 32427 | 0.189 / 0.060 | 0.257 / 0.351 |
| joint | 0.711 | 1.425 | 2.00 | 97 / 124 | 24240 / 35656 | 0.114 / 0.064 | 0.284 / 0.437 |
| all | 10.73 | 7.92 | 0.74 | | | | |

The mends of a refinement's correction beside a wall (items 13 and 14; `main` at `75493f1` merged in between the two commits; a test run and the card's beside these timings): nine of the ten keep their steps and columns, and joint takes another path at this start.

| case | `7c0252e`, s | `30bed7f`, s | ratio | steps | columns | `solve` s | `check` s |
|---|---|---|---|---|---|---|---|
| sum21 | 0.325 | 0.310 | 0.95 | 81 | 4031 | 0.029 / 0.045 | 0.261 / 0.234 |
| sum81 | 1.281 | 1.222 | 0.95 | 89 | 6667 | 0.421 / 0.357 | 0.753 / 0.782 |
| cut32 | 0.300 | 0.306 | 1.02 | 96 | 3493 | 0.072 / 0.084 | 0.189 / 0.174 |
| knap12 | 0.123 | 0.129 | 1.05 | 76 | 3626 | 0.023 / 0.025 | 0.058 / 0.060 |
| lifted3 | 0.219 | 0.206 | 0.94 | 65 | 9661 | 0.043 / 0.041 | 0.107 / 0.083 |
| lifted5 | 3.248 | 3.254 | 1.00 | 145 | 112979 | 0.844 / 0.829 | 1.460 / 1.576 |
| sum21 by products | 0.125 | 0.124 | 1.00 | 100 | 6501 | 0.040 / 0.040 | 0.041 / 0.041 |
| cut32 by products | 0.306 | 0.309 | 1.01 | 96 | 3253 | 0.069 / 0.068 | 0.184 / 0.188 |
| own | 1.008 | 1.021 | 1.01 | 115 | 32427 | 0.064 / 0.084 | 0.361 / 0.342 |
| joint | 1.502 | 1.797 | 1.20 | 124 / 126 | 35656 / 36318 | 0.070 / 0.124 | 0.464 / 0.587 |
| all | 8.44 | 8.68 | 1.03 | | | | |

The bordered default on `main` at `75493f1` beside the merged default on the branch at `c08b54a`, on quiet cores:

| case | bordered, `main`, s | merged, the branch, s | ratio | steps | columns | `solve` s | `check` s |
|---|---|---|---|---|---|---|---|
| sum21 | 0.255 | 0.331 | 1.30 | 78 / 81 | 3263 / 4031 | 0.053 / 0.031 | 0.172 / 0.264 |
| sum81 | 1.173 | 1.299 | 1.11 | 96 / 89 | 7453 / 6667 | 0.180 / 0.444 | 0.841 / 0.746 |
| cut32 | 0.297 | 0.330 | 1.11 | 96 | 3493 | 0.111 / 0.101 | 0.148 / 0.187 |
| knap12 | 0.125 | 0.130 | 1.04 | 76 | 3626 | 0.049 / 0.025 | 0.034 / 0.060 |
| lifted3 | 0.244 | 0.232 | 0.95 | 65 | 10660 / 9661 | 0.135 / 0.046 | 0.037 / 0.095 |
| lifted5 | 7.125 | 3.499 | 0.49 | 138 / 145 | 118176 / 112979 | 5.058 / 0.881 | 1.090 / 1.583 |
| sum21 by products | 0.126 | 0.135 | 1.07 | 100 | 6501 | 0.040 / 0.043 | 0.042 / 0.044 |
| cut32 by products | 0.312 | 0.336 | 1.08 | 96 | 3253 | 0.072 / 0.076 | 0.182 / 0.167 |
| own | 0.953 | 1.117 | 1.17 | 95 / 115 | 23278 / 32427 | 0.243 / 0.077 | 0.236 / 0.388 |
| joint | 0.764 | 1.944 | 2.54 | 97 / 126 | 24240 / 36318 | 0.152 / 0.118 | 0.318 / 0.674 |
| all | 11.38 | 9.35 | 0.82 | | | | |

### The dual solves by their starts

`dualStarts.jl`: own, joint and sum21 from the starts 1 to 24, a dual solve each; the pairs are the first record's and the second's. A dual solve's path turns on its solves' last digits, and one start's steps say little: the timings above are the first start's, where the bordered default takes 95, 97 and 78 steps. The seconds and the rates are medians over the starts at which neither record's solve compiled.

On `main` at `9d5b8ea`, the bordered default and the merged one (`records/starts-main-9d5b8ea`; one efficiency core, so that the seconds are indications):

| case | starts | steps, mean | steps, median | fewer / more | columns, mean | seconds | ms a step | solves, ms a step | checks, ms a check |
|---|---|---|---|---|---|---|---|---|---|
| own | 24 | 113.0 / 114.5 | 106.5 / 105.0 | 13 / 11 | 31766 / 35151 | 2.79 / 2.46 | 25.99 / 23.12 | – / – | – / – |
| joint | 24 | 114.8 / 119.3 | 108.0 / 104.0 | 13 / 9 | 34360 / 35274 | 2.46 / 2.41 | 22.14 / 22.73 | – / – | – / – |
| sum21 | 24 | 91.2 / 93.5 | 89.0 / 92.0 | 8 / 15 | 4131 / 4505 | 0.66 / 1.36 | 7.45 / 14.52 | – / – | – / – |

On two performance cores, the bordered default on `main` and the merged one on the branch at `3c50fc1`:

| case | starts | steps, mean | steps, median | fewer / more | columns, mean | seconds | ms a step | solves, ms a step | checks, ms a check |
|---|---|---|---|---|---|---|---|---|---|
| own | 24 | 113.0 / 114.5 | 106.5 / 105.0 | 13 / 11 | 31766 / 35151 | 1.53 / 1.26 | 14.45 / 12.01 | 3.34 / 0.80 | 3.15 / 3.34 |
| joint | 24 | 114.8 / 120.2 | 108.0 / 104.0 | 13 / 9 | 34360 / 35522 | 1.30 / 1.25 | 11.74 / 11.72 | 1.95 / 0.75 | 3.11 / 3.62 |
| sum21 | 24 | 91.2 / 93.5 | 89.0 / 92.0 | 8 / 15 | 4131 / 4505 | 0.35 / 0.57 | 3.91 / 6.11 | 0.84 / 2.49 | 2.10 / 2.51 |

the merged default on the branch at `3c50fc1` without and with the dense point first beside a wall (own and joint are the control: their slots were the dense point's already):

| case | starts | steps, mean | steps, median | fewer / more | columns, mean | seconds | ms a step | solves, ms a step | checks, ms a check |
|---|---|---|---|---|---|---|---|---|---|
| own | 24 | 114.5 / 114.5 | 105.0 / 105.0 | 0 / 0 | 35151 / 35151 | 1.19 / 1.19 | 11.94 / 12.00 | 0.79 / 0.76 | 3.33 / 3.22 |
| joint | 24 | 120.2 / 120.2 | 104.0 / 104.0 | 0 / 0 | 35522 / 35522 | 1.25 / 1.27 | 11.72 / 11.82 | 0.75 / 0.73 | 3.62 / 3.72 |
| sum21 | 24 | 93.5 / 84.0 | 92.0 / 83.5 | 22 / 2 | 4505 / 3852 | 0.57 / 0.34 | 6.11 / 3.94 | 2.50 / 0.36 | 2.51 / 2.51 |

and the bordered default on `main` beside the merged one with the dense point first beside a wall, the two defaults side by side:

| case | starts | steps, mean | steps, median | fewer / more | columns, mean | seconds | ms a step | solves, ms a step | checks, ms a check |
|---|---|---|---|---|---|---|---|---|---|
| own | 24 | 113.0 / 114.5 | 106.5 / 105.0 | 13 / 11 | 31766 / 35151 | 1.53 / 1.27 | 14.45 / 12.01 | 3.34 / 0.75 | 3.15 / 3.25 |
| joint | 24 | 114.8 / 120.2 | 108.0 / 104.0 | 13 / 9 | 34360 / 35522 | 1.30 / 1.27 | 11.74 / 11.82 | 1.95 / 0.73 | 3.11 / 3.72 |
| sum21 | 24 | 91.2 / 84.0 | 89.0 / 83.5 | 19 / 5 | 4131 / 3852 | 0.37 / 0.34 | 4.04 / 3.94 | 0.81 / 0.36 | 2.16 / 2.51 |

The merged default before and after the mends of a refinement's correction beside a wall (`7c0252e` and `30bed7f`; the card's test run beside them): 4 of the 72 dual solves take another path, by a step or two, and the medians are what they were. The first start of joint is one of the four, which is what the ten cases above show of it.

| case | starts | steps, mean | steps, median | fewer / more | columns, mean | seconds | ms a step | solves, ms a step | checks, ms a check |
|---|---|---|---|---|---|---|---|---|---|
| own | 24 | 114.5 / 114.7 | 105.0 / 106.5 | 1 / 2 | 35151 / 35102 | 1.26 / 1.38 | 12.34 / 12.71 | 0.80 / 0.80 | 3.39 / 3.33 |
| joint | 24 | 120.1 / 120.2 | 104.0 / 104.0 | 0 / 1 | 35483 / 35511 | 1.38 / 1.28 | 12.31 / 12.17 | 0.77 / 0.78 | 3.87 / 3.81 |
| sum21 | 24 | 84.0 / 84.0 | 83.5 / 83.5 | 0 / 0 | 3852 / 3852 | 0.36 / 0.35 | 4.30 / 4.16 | 0.46 / 0.44 | 2.53 / 2.55 |

The bordered default on `main` at `75493f1` and the merged one on the branch at `c08b54a`, on quiet cores:

| case | starts | steps, mean | steps, median | fewer / more | columns, mean | seconds | ms a step | solves, ms a step | checks, ms a check |
|---|---|---|---|---|---|---|---|---|---|
| own | 24 | 113.0 / 114.7 | 106.5 / 106.5 | 13 / 11 | 31766 / 35102 | 1.63 / 1.46 | 15.31 / 13.36 | 3.82 / 0.88 | 3.25 / 3.44 |
| joint | 24 | 114.8 / 120.2 | 108.0 / 104.0 | 13 / 9 | 34360 / 35511 | 1.41 / 1.34 | 13.28 / 12.48 | 2.09 / 0.78 | 3.32 / 3.99 |
| sum21 | 24 | 91.2 / 84.0 | 89.0 / 83.5 | 19 / 5 | 4131 / 3852 | 0.41 / 0.37 | 4.43 / 4.25 | 0.95 / 0.43 | 2.29 / 2.52 |

### Beside the bordered systems, at the study's last commit

`measure.jl rows` and `sides` at `adabcfc`, on a machine at work (`records/adabcfc-2`, two threads; `records/adabcfc-1`, one): what the merged solve costs beside the bordered systems' whole path, which is what the manual states of the option. One block of $n$ rows under 6 columns, one right-hand side, seconds and what a call allocates: 3.5, 4.8, 6.4 and 6.6 times the time, and 9, 14, 16 and 17 times the memory.

| size | merged, no plan | merged, the package's plan | bordered, whole path | bordered, the package's plan |
|---|---|---|---|---|
| 1000 | 205 µs, 0.46 MiB | 215 µs, 0.46 MiB | 59 µs, 0.05 MiB | 59 µs, 0.05 MiB |
| 10000 | 2.1 ms, 4.06 MiB | 1.74 ms, 4.06 MiB | 439 µs, 0.29 MiB | 443 µs, 0.29 MiB |
| 100000 | 23.5 ms, 39.8 MiB | 28.5 ms, 39.8 MiB | 3.7 ms, 2.44 MiB | 3.8 ms, 2.44 MiB |
| 1000000 | 306 ms, 397 MiB | 299 ms, 397 MiB | 46.8 ms, 23.9 MiB | 44.3 ms, 23.9 MiB |

A further right-hand side, two threads (at 10 000 rows 8.6 times the bordered systems' time) and one (18 times):

| rows | merged, no plan | bordered, whole path |
|---|---|---|
| 21 | 5.54 µs | 0.128 µs |
| 81 | 12.6 µs | 0.436 µs |
| 10000 | 624 µs | 72.3 µs |

| rows | merged, no plan | bordered, whole path |
|---|---|---|
| 21 | 8.87 µs | 0.128 µs |
| 81 | 23.4 µs | 0.385 µs |
| 10000 | 1.05 ms | 57 µs |

### How often a dual solve refines stale fields

`dualRefines.jl`: the ten cases, each solved once more with a counting method in front of the package's `_refineFields!`: the refinements of a dual solve, the stale columns that they take, and the milliseconds inside them. A refinement is rare under either default, and what the mended correction costs (`_heldCorrection`: the held quadratic's point made for it, half a millisecond) is one to two milliseconds of a dual solve. (In lifted5 a refinement under the merged default takes two milliseconds, before the mends as after, where the bordered systems' takes 0.4: not looked into.) Each cell: the refinements, the stale columns in all, the milliseconds inside them.

| case | bordered, `main` | merged, `7c0252e` | merged, `30bed7f` |
|---|---|---|---|
| sum21 | none | none | none |
| sum81 | none | none | none |
| cut32 | 1 (1 column), 0.0 ms | none | none |
| knap12 | none | none | none |
| lifted3 | none | none | none |
| lifted5 | 5 (10 columns), 1.8 ms | 6 (8 columns), 15.3 ms | 6 (8 columns), 13.2 ms |
| sum21 by products | none | none | none |
| cut32 by products | 5 (5 columns), 0.5 ms | 5 (5 columns), 0.5 ms | 5 (5 columns), 0.5 ms |
| own | 2 (2 columns), 0.1 ms | 2 (2 columns), 0.0 ms | 3 (3 columns), 1.4 ms |
| joint | 1 (1 column), 0.0 ms | 4 (4 columns), 0.1 ms | 3 (3 columns), 1.8 ms |

### By the sizes

`measure.jl`, Float64, one BLAS thread, two of Julia's on two performance cores, a kept workspace, the least of three calls after the first; the branch at `dc1b79a`, then `main` at `9d5b8ea`, and their ratio. A cell marked † is a solve that the merged method declined, the bordered systems' beneath it. (`records/` has each study's lines, `tables.jl` makes the tables.)

One block of $n$ rows under 6 columns (`rows`), seconds:

| size | merged, no plan | merged, the package's plan | bordered, whole path | bordered, the package's plan |
|---|---|---|---|---|
| 1000 | 204 µs, 400 µs (0.51) | 202 µs, 405 µs (0.50) | 59 µs, 58 µs (1.02) | 57 µs, 58 µs (0.98) |
| 10000 | 1.94 ms, 3.84 ms (0.51) | 1.86 ms, 3.58 ms (0.52) | 444 µs, 440 µs (1.01) | 437 µs, 408 µs (1.07) |
| 100000 | 23.7 ms, 54.7 ms (0.43) | 25.4 ms, 46.7 ms (0.54) | 4.18 ms, 4.11 ms (1.02) | 3.88 ms, 4.22 ms (0.92) |
| 1000000 | 346 ms, 707 ms (0.49) | 301 ms, 652 ms (0.46) | 51.3 ms, 52.7 ms (0.97) | 48.7 ms, 49.5 ms (0.98) |

and what a call allocates:

| size | merged, no plan | merged, the package's plan | bordered, whole path | bordered, the package's plan |
|---|---|---|---|---|
| 1000 | 0.46 MiB, 1.88 MiB (0.24) | 0.46 MiB, 1.88 MiB (0.24) | 0.05 MiB, 0.05 MiB (1.00) | 0.05 MiB, 0.05 MiB (1.00) |
| 10000 | 4.06 MiB, 17.4 MiB (0.23) | 4.06 MiB, 17.4 MiB (0.23) | 0.29 MiB, 0.29 MiB (1.00) | 0.29 MiB, 0.29 MiB (1.00) |
| 100000 | 39.8 MiB, 173 MiB (0.23) | 39.8 MiB, 173 MiB (0.23) | 2.44 MiB, 2.44 MiB (1.00) | 2.44 MiB, 2.44 MiB (1.00) |
| 1000000 | 397 MiB, 1726 MiB (0.23) | 397 MiB, 1726 MiB (0.23) | 23.9 MiB, 23.9 MiB (1.00) | 23.9 MiB, 23.9 MiB (1.00) |

The same with one core of the other sign, so that the status is the count's certificate (`counted`):

| size | merged, no plan | bordered, whole path |
|---|---|---|
| 1000 | 228 µs, 424 µs (0.54) | 57 µs, 59 µs (0.97) |
| 10000 | 2.34 ms, 5.57 ms (0.42) | 444 µs, 417 µs (1.06) |
| 100000 | 25.6 ms, 47.2 ms (0.54) | 3.84 ms, 3.7 ms (1.04) |
| 1000000 | 314 ms, 704 ms (0.45) | 51.3 ms, 50.7 ms (1.01) |

100 000 rows of which $s$ have an entry that is not positive, which the merged solve raises (`raised`; beyond 256 it declines, 4 ms into the solve):

| size | merged, no plan | bordered, whole path |
|---|---|---|
| 0 of 100000 rows | 28.9 ms, 54.5 ms (0.53) | 4.56 ms, 4.26 ms (1.07) |
| 30 of 100000 rows | 29 ms, 47.8 ms (0.61) | 3.91 ms, 3.92 ms (1.00) |
| 100 of 100000 rows | 38.1 ms, 73.8 ms (0.52) | 3.7 ms, 4.12 ms (0.90) |
| 300 of 100000 rows | 8.21 ms, 373 ms (0.02) † | 3.82 ms, 3.88 ms (0.98) |
| 1000 of 100000 rows | 8.29 ms, 22.51 s (0.00) † | 4.03 ms, 4.87 ms (0.83) |
| 3000 of 100000 rows | 7.95 ms † | 3.94 ms |

| size | merged, no plan | bordered, whole path |
|---|---|---|
| 0 of 100000 rows | 39.8 MiB, 173 MiB (0.23) | 2.44 MiB, 2.44 MiB (1.00) |
| 30 of 100000 rows | 41 MiB, 174 MiB (0.24) | 2.44 MiB, 2.44 MiB (1.00) |
| 100 of 100000 rows | 49.1 MiB, 184 MiB (0.27) | 2.44 MiB, 2.44 MiB (1.00) |
| 300 of 100000 rows | 20 MiB, 255 MiB (0.08) † | 2.44 MiB, 2.44 MiB (1.00) |
| 1000 of 100000 rows | 20 MiB, 1022 MiB (0.02) † | 2.44 MiB, 2.44 MiB (1.00) |
| 3000 of 100000 rows | 7.95 ms † | 3.94 ms |

$K$ blocks of 16 rows with 2 columns each, nothing joining them (`blocks`):

| size | merged, no plan | merged, the package's plan | bordered, whole path | bordered, the package's plan |
|---|---|---|---|---|
| 64 blocks, 1024 rows | 3.89 ms, 8.19 ms (0.48) | 598 µs, 578 µs (1.03) † | 1.16 ms, 1.04 ms (1.12) | 631 µs, 603 µs (1.05) |
| 128 blocks, 2048 rows | 7.8 ms, 41.1 ms (0.19) | 1.27 ms, 1.2 ms (1.06) † | 4 ms, 4 ms (1.00) | 1.19 ms, 1.14 ms (1.04) |
| 256 blocks, 4096 rows | 15.7 ms, 203 ms (0.08) | 2.21 ms, 2.55 ms (0.87) † | 21.1 ms, 21.7 ms (0.97) | 2.35 ms, 1.89 ms (1.25) |
| 512 blocks, 8192 rows | 30.1 ms, 970 ms (0.03) | 5.91 ms, 5.64 ms (1.05) † | 123 ms, 127 ms (0.97) | 5.65 ms, 5.78 ms (0.98) |

| size | merged, no plan | merged, the package's plan | bordered, whole path | bordered, the package's plan |
|---|---|---|---|---|
| 64 blocks, 1024 rows | 3.64 MiB, 26 MiB (0.14) | 1.34 MiB, 1.34 MiB (1.00) † | 2.48 MiB, 2.48 MiB (1.00) | 1.34 MiB, 1.34 MiB (1.00) |
| 128 blocks, 2048 rows | 7.26 MiB, 106 MiB (0.07) | 2.68 MiB, 2.68 MiB (1.00) † | 8.16 MiB, 8.16 MiB (1.00) | 2.68 MiB, 2.68 MiB (1.00) |
| 256 blocks, 4096 rows | 14.5 MiB, 526 MiB (0.03) | 5.33 MiB, 5.33 MiB (1.00) † | 29.3 MiB, 29.3 MiB (1.00) | 5.33 MiB, 5.33 MiB (1.00) |
| 512 blocks, 8192 rows | 29.4 MiB, 3051 MiB (0.01) | 11.1 MiB, 11.1 MiB (1.00) † | 112 MiB, 112 MiB (1.00) | 11.1 MiB, 11.1 MiB (1.00) |

The same with one more column over all the rows (`joined`; on the branch alone, seconds and what a call allocates). Without a plan the merged solve took the whole factor on `main`: 13.9 ms, 76 ms, 0.37 s and 2.5 s, and 36 MiB to 2.2 GiB (its first record, `records/main-9d5b8ea`, at four threads).

| size | merged, no plan | merged, the package's plan | bordered, whole path | bordered, the package's plan |
|---|---|---|---|---|
| 64 blocks, 1024 rows | 1.72 ms, 3.1 MiB † | 1.19 ms, 2.65 MiB † | 1.81 ms, 2.95 MiB | 1.22 ms, 2.65 MiB |
| 128 blocks, 2048 rows | 3.48 ms, 6.17 MiB † | 2.26 ms, 5.29 MiB † | 6.05 ms, 9.13 MiB | 2.41 ms, 5.29 MiB |
| 256 blocks, 4096 rows | 6.89 ms, 12.2 MiB † | 5.29 ms, 10.5 MiB † | 17.2 ms, 33.2 MiB | 5.64 ms, 10.5 MiB |
| 512 blocks, 8192 rows | 13.4 ms, 24.8 MiB † | 12.2 ms, 21.3 MiB † | 107 ms, 124 MiB | 10.3 ms, 21.3 MiB |

And with one equality over all the rows (`held`), which the package's plan keeps whole and the merged solve took as one factor (on `main` 16.7 ms, 69 ms, 0.37 s and 2.3 s, and 38 MiB to 2.4 GiB) until it declined such a quadratic (item 16; the next table):

| size | merged, no plan | merged, the package's plan | bordered, whole path | bordered, the package's plan |
|---|---|---|---|---|
| 64 blocks, 1024 rows | 9.81 ms, 23.6 MiB | 8.81 ms, 23.6 MiB | 1.47 ms, 3.06 MiB | 1.41 ms, 3.06 MiB |
| 128 blocks, 2048 rows | 51.2 ms, 92.2 MiB | 51.5 ms, 92.1 MiB | 4.37 ms, 9.59 MiB | 4.45 ms, 9.59 MiB |
| 256 blocks, 4096 rows | 324 ms, 368 MiB | 325 ms, 368 MiB | 14.6 ms, 33.3 MiB | 14.3 ms, 33.3 MiB |
| 512 blocks, 8192 rows | 2.20 s, 1490 MiB | 2.29 s, 1490 MiB | 82.6 ms, 124 MiB | 91.5 ms, 124 MiB |

### Blocks tied by one equality

`measure.jl tied` at `1765641` (`records/1765641-2`, two threads, a quiet machine): $K$ blocks of $m$ rows with $r$ columns each under one equality over all the rows, which nothing else joins. The merged solve with its one factor (the limits of `_heldApart` lifted) and as it is (†: declined, the bordered systems' after it), the bordered systems' whole path, and the merged solve of the same blocks without the equality, which are its parts; seconds and what a call allocates. The one factor takes 8, 12 and 28 times the bordered systems' time on 2, 4 and 8 blocks of 10 000 rows, 13 times on 16 blocks of 256 rows, and 7, 11, 22 and 29 times on 64 to 512 blocks of 16 rows, where one block costs 4 to 7 times. What is declined is what would be a factor of more than $2^{24}$ terms with more than twice the entries of the parts' own (item 16).

| size | merged, one factor | merged, as it is | bordered, whole path | merged, the parts |
|---|---|---|---|---|
| 2 blocks of 10000 rows, 6 columns | 8.33 ms, 27 MiB | 7.36 ms, 27 MiB | 1.1 ms, 1.53 MiB | 3.4 ms, 10.3 MiB |
| 4 blocks of 10000 rows, 6 columns | 32.1 ms, 87.6 MiB | 2.72 ms, 3.06 MiB † | 2.7 ms, 3.05 MiB | 7.45 ms, 20.5 MiB |
| 8 blocks of 10000 rows, 6 columns | 126 ms, 310 MiB | 9.15 ms, 6.2 MiB † | 4.43 ms, 6.19 MiB | 14.1 ms, 41 MiB |
| 3 blocks of 2000 rows, 4 columns | 1.95 ms, 8.11 MiB | 1.94 ms, 8.11 MiB | 272 µs, 0.46 MiB | 873 µs, 2.4 MiB |
| 4 blocks of 1000 rows, 6 columns | 2.23 ms, 9.23 MiB | 2.25 ms, 9.23 MiB | 289 µs, 0.43 MiB | 910 µs, 2.3 MiB |
| 16 blocks of 256 rows, 4 columns | 6.44 ms, 23.7 MiB | 506 µs, 1.09 MiB † | 493 µs, 1.07 MiB | 1.46 ms, 2.53 MiB |
| 8 blocks of 64 rows, 4 columns | 728 µs, 2.38 MiB | 734 µs, 2.38 MiB | 166 µs, 0.36 MiB | 558 µs, 0.72 MiB |
| 32 blocks of 16 rows, 2 columns | 1.92 ms, 6.27 MiB | 1.92 ms, 6.27 MiB | 416 µs, 1.11 MiB | 1.72 ms, 1.81 MiB |
| 64 blocks of 16 rows, 2 columns | 7.88 ms, 23.6 MiB | 1.17 ms, 3.15 MiB † | 1.15 ms, 3.06 MiB | 3.43 ms, 3.64 MiB |
| 128 blocks of 16 rows, 2 columns | 42.7 ms, 92.2 MiB | 3.94 ms, 9.77 MiB † | 3.86 ms, 9.59 MiB | 6.81 ms, 7.26 MiB |
| 256 blocks of 16 rows, 2 columns | 272 ms, 368 MiB | 12.4 ms, 33.6 MiB † | 12.4 ms, 33.3 MiB | 13.6 ms, 14.5 MiB |
| 512 blocks of 16 rows, 2 columns | 1.86 s, 1490 MiB | 79.2 ms, 125 MiB † | 63.6 ms, 124 MiB | 27.9 ms, 29.4 MiB |

A declined solve costs the bordered systems' own. The two cells that read otherwise, the 8 large blocks' 9.15 ms for 4.43 and the 512 small ones' 79 ms for 64, were measured right after the one factor's calls, which allocate 310 MiB and 1.5 GiB each, and waited on the collector. The study has since measured the one factor last (`a16b842`), and its second record, on a machine at work (`records/a16b842-2`), has the declined solves at 0.91 to 1.02 of the bordered systems' time in six of the seven cells and at 1.46 in one (128 small blocks). The bordered systems' own times on the large blocks are up to twice the quiet ones in that record (2.0, 4.0 and 8.9 ms for 1.1, 2.7 and 4.4): the table above is the quiet one for that reason.

### The arrays over the rows

`allocations.jl` on one block of 100 000 rows under 6 columns, a solve with a workspace kept from the one before (`records/allocations`): every array of the rows' order that the solve makes, by the line that asks for it.

| | `main` | the branch |
|---|---|---|
| one right-hand side: allocated | 173 MiB | 40 MiB |
| of the rows' order | 106 arrays, 160 MiB | 17 arrays, 34 MiB |
| eight right-hand sides: allocated | 1130 MiB | 109 MiB |
| of the rows' order | 728 arrays, 1031 MiB | 37 arrays, 60 MiB |

Of the 17: five of the rows by the columns (the unit columns, `_scaledColumns`; the same in the basis's order, `_basisFactor`; $`\mathbf{Q}_{E}`$, `_rightSolve`; its scaled copy for the point's Gram matrix, `_weightedColumnsGram`; the columns' adjoint for the rounds' products, `_laidAdjoint`) and twelve vectors. Each further right-hand side adds 10 MiB: 3.7 in arrays over the rows (the words of the kernel's sums, which the package's entry makes at each product, and the solution's column twice) and 6.2 in the pieces of 4096 rows that the package's errors lay out again at every call.

### By the right-hand sides

`measure.jl sides` (one block of 21, 81 and 10 000 rows under 2, 8 and 6 columns, $m$ right-hand sides of one solve), on one thread, the branch and `main`:

| size | merged, no plan | bordered, whole path |
|---|---|---|
| 21 rows, 1 sides | 47 µs, 64 µs (0.73) | 19 µs, 19 µs (1.00) |
| 21 rows, 2 sides | 57 µs, 75 µs (0.76) | 19 µs, 19 µs (1.00) |
| 21 rows, 4 sides | 74 µs, 109 µs (0.68) | 19 µs, 19 µs (1.00) |
| 21 rows, 8 sides | 111 µs, 182 µs (0.61) | 18 µs, 19 µs (0.95) |
| 21 rows, 16 sides | 203 µs, 337 µs (0.60) | 19 µs, 21 µs (0.90) |
| 21 rows, 40 sides | 394 µs, 747 µs (0.53) | 22 µs, 23 µs (0.96) |
| 81 rows, 1 sides | 84 µs, 111 µs (0.76) | 29 µs, 29 µs (1.00) |
| 81 rows, 2 sides | 106 µs, 160 µs (0.66) | 30 µs, 30 µs (1.00) |
| 81 rows, 4 sides | 149 µs, 266 µs (0.56) | 31 µs, 31 µs (1.00) |
| 81 rows, 8 sides | 235 µs, 402 µs (0.58) | 32 µs, 32 µs (1.00) |
| 81 rows, 16 sides | 393 µs, 715 µs (0.55) | 35 µs, 35 µs (1.00) |
| 81 rows, 40 sides | 898 µs, 1.7 ms (0.53) | 45 µs, 45 µs (1.00) |
| 10000 rows, 1 sides | 1.71 ms, 3.43 ms (0.50) | 418 µs, 414 µs (1.01) |
| 10000 rows, 2 sides | 2.69 ms, 6.02 ms (0.45) | 499 µs, 493 µs (1.01) |
| 10000 rows, 4 sides | 4.71 ms, 14.5 ms (0.33) | 560 µs, 550 µs (1.02) |
| 10000 rows, 8 sides | 8.62 ms, 28.6 ms (0.30) | 708 µs, 701 µs (1.01) |
| 10000 rows, 16 sides | 16 ms, 59.1 ms (0.27) | 1.04 ms, 1.05 ms (0.99) |
| 10000 rows, 40 sides | 39.9 ms, 137 ms (0.29) | 2.45 ms, 2.65 ms (0.92) |

What a further right-hand side costs there:

| rows | merged, no plan | bordered, whole path |
|---|---|---|
| 21 | 8.9 µs, 17.5 µs | 0.0769 µs, 0.103 µs |
| 81 | 20.9 µs, 40.7 µs | 0.41 µs, 0.41 µs |
| 10000 | 980 µs, 3.43 ms | 52.2 µs, 57.5 µs |

On two threads:

| size | merged, no plan | bordered, whole path |
|---|---|---|
| 21 rows, 1 sides | 48 µs, 64 µs (0.75) | 19 µs, 18 µs (1.06) |
| 21 rows, 8 sides | 90 µs, 181 µs (0.50) | 19 µs, 18 µs (1.06) |
| 21 rows, 40 sides | 261 µs, 743 µs (0.35) | 22 µs, 22 µs (1.00) |
| 81 rows, 1 sides | 84 µs, 105 µs (0.80) | 30 µs, 29 µs (1.03) |
| 81 rows, 8 sides | 174 µs, 396 µs (0.44) | 33 µs, 32 µs (1.03) |
| 81 rows, 40 sides | 579 µs, 1.7 ms (0.34) | 46 µs, 44 µs (1.05) |
| 10000 rows, 1 sides | 1.94 ms, 3.61 ms (0.54) | 393 µs, 422 µs (0.93) |
| 10000 rows, 8 sides | 5.45 ms, 29.5 ms (0.18) | 646 µs, 629 µs (1.03) |
| 10000 rows, 40 sides | 26.4 ms, 140 ms (0.19) | 3.65 ms, 2.99 ms (1.22) |

| rows | merged, no plan | bordered, whole path |
|---|---|---|
| 21 | 5.46 µs, 17.4 µs | 0.0769 µs, 0.103 µs |
| 81 | 12.7 µs, 41 µs | 0.41 µs, 0.385 µs |
| 10000 | 627 µs, 3.49 ms | 83.6 µs, 65.9 µs |

And without rounds (`ROUNDS=0`), on one thread, seconds and what a call allocates:

| size | merged, no plan | bordered, whole path |
|---|---|---|
| 21 rows, 1 sides | 37 µs, 0.04 MiB | 17 µs, 0.03 MiB |
| 21 rows, 2 sides | 38 µs, 0.04 MiB | 18 µs, 0.03 MiB |
| 21 rows, 4 sides | 40 µs, 0.05 MiB | 18 µs, 0.03 MiB |
| 21 rows, 8 sides | 47 µs, 0.06 MiB | 18 µs, 0.03 MiB |
| 21 rows, 16 sides | 56 µs, 0.09 MiB | 19 µs, 0.04 MiB |
| 21 rows, 40 sides | 85 µs, 0.17 MiB | 21 µs, 0.05 MiB |
| 81 rows, 1 sides | 60 µs, 0.11 MiB | 28 µs, 0.05 MiB |
| 81 rows, 2 sides | 64 µs, 0.12 MiB | 30 µs, 0.05 MiB |
| 81 rows, 4 sides | 72 µs, 0.13 MiB | 31 µs, 0.06 MiB |
| 81 rows, 8 sides | 84 µs, 0.16 MiB | 31 µs, 0.06 MiB |
| 81 rows, 16 sides | 110 µs, 0.22 MiB | 35 µs, 0.07 MiB |
| 81 rows, 40 sides | 189 µs, 0.39 MiB | 44 µs, 0.1 MiB |
| 10000 rows, 1 sides | 708 µs, 2.51 MiB | 416 µs, 0.29 MiB |
| 10000 rows, 2 sides | 700 µs, 2.67 MiB | 493 µs, 0.36 MiB |
| 10000 rows, 4 sides | 792 µs, 2.98 MiB | 551 µs, 0.52 MiB |
| 10000 rows, 8 sides | 1.06 ms, 3.61 MiB | 703 µs, 0.83 MiB |
| 10000 rows, 16 sides | 1.82 ms, 4.88 MiB | 1.17 ms, 1.45 MiB |
| 10000 rows, 40 sides | 4.29 ms, 8.66 MiB | 2.47 ms, 3.3 MiB |

| rows | merged, no plan | bordered, whole path |
|---|---|---|
| 21 | 1.23 µs | 0.103 µs |
| 81 | 3.31 µs | 0.41 µs |
| 10000 | 91.8 µs | 52.7 µs |

The columns' tasks by their work, a task of 2¹¹ terms at the least (`7c0252e`) beside one of 2¹² (`3c50fc1`), two threads: eight right-hand sides at 21 rows and four at 81 are the two cases that the lower threshold gives a second task.

| size | merged, no plan | bordered, whole path |
|---|---|---|
| 21 rows, 1 sides | 48 µs, 48 µs (1.00) | 18 µs, 17 µs (1.06) |
| 21 rows, 2 sides | 57 µs, 56 µs (1.02) | 19 µs, 17 µs (1.12) |
| 21 rows, 4 sides | 73 µs, 71 µs (1.03) | 18 µs, 17 µs (1.06) |
| 21 rows, 8 sides | 85 µs, 106 µs (0.80) | 18 µs, 17 µs (1.06) |
| 21 rows, 16 sides | 137 µs, 128 µs (1.07) | 20 µs, 18 µs (1.11) |
| 21 rows, 40 sides | 262 µs, 254 µs (1.03) | 22 µs, 20 µs (1.10) |
| 81 rows, 1 sides | 83 µs, 82 µs (1.01) | 28 µs, 27 µs (1.04) |
| 81 rows, 2 sides | 103 µs, 105 µs (0.98) | 30 µs, 29 µs (1.03) |
| 81 rows, 4 sides | 116 µs, 146 µs (0.79) | 30 µs, 29 µs (1.03) |
| 81 rows, 8 sides | 168 µs, 168 µs (1.00) | 32 µs, 30 µs (1.07) |
| 81 rows, 16 sides | 258 µs, 268 µs (0.96) | 35 µs, 33 µs (1.06) |
| 81 rows, 40 sides | 554 µs, 556 µs (1.00) | 43 µs, 42 µs (1.02) |
| 10000 rows, 1 sides | 1.72 ms, 1.83 ms (0.94) | 379 µs, 392 µs (0.97) |
| 10000 rows, 2 sides | 1.59 ms, 1.73 ms (0.92) | 445 µs, 454 µs (0.98) |
| 10000 rows, 4 sides | 2.68 ms, 2.89 ms (0.93) | 936 µs, 508 µs (1.84) |
| 10000 rows, 8 sides | 4.7 ms, 4.81 ms (0.98) | 605 µs, 634 µs (0.95) |
| 10000 rows, 16 sides | 9.63 ms, 9.39 ms (1.03) | 1.06 ms, 1.09 ms (0.98) |
| 10000 rows, 40 sides | 27.5 ms, 26.4 ms (1.04) | 2.46 ms, 2.74 ms (0.90) |

### The rounds' options on the dual solves

Two options for the sources' rounds, each a few lines changed on the branch at `dc1b79a` for the measurement and not kept (`records/dual-unrefined`, `records/dual-one`: the patch beside the records). The machine was at work beside these runs, and the checks' seconds, which neither patch touches, moved by a tenth and more: the steps and the columns are what to read, and the solves' share.

No round for a solve's columns (the stationary solve keeps its own):

| case | verified rounds, s | no rounds for the columns, s | ratio | steps | columns | `solve` s | `check` s |
|---|---|---|---|---|---|---|---|
| sum21 | 0.409 | 0.411 | 1.00 | 87 / 98 | 3553 / 4631 | 0.171 / 0.117 | 0.182 / 0.230 |
| sum81 | 1.259 | 1.289 | 1.02 | 89 / 95 | 6667 / 6953 | 0.406 / 0.290 | 0.741 / 0.846 |
| cut32 | 0.301 | 0.337 | 1.12 | 96 | 3493 | 0.094 / 0.090 | 0.172 / 0.204 |
| knap12 | 0.127 | 0.137 | 1.08 | 76 | 3626 | 0.027 / 0.029 | 0.058 / 0.061 |
| lifted3 | 0.214 | 0.244 | 1.14 | 65 | 9661 | 0.050 / 0.056 | 0.083 / 0.096 |
| lifted5 | 3.486 | 3.858 | 1.11 | 145 | 112979 | 1.070 / 1.150 | 1.486 / 1.641 |
| sum21 by products | 0.136 | 0.127 | 0.93 | 100 | 6501 | 0.043 / 0.040 | 0.044 / 0.042 |
| cut32 by products | 0.339 | 0.324 | 0.95 | 96 | 3253 | 0.076 / 0.072 | 0.184 / 0.180 |
| own | 1.149 | 1.099 | 0.96 | 115 | 32427 | 0.155 / 0.146 | 0.375 / 0.334 |
| joint | 1.717 | 1.619 | 0.94 | 124 | 35656 | 0.135 / 0.172 | 0.494 / 0.464 |
| all | 9.14 | 9.45 | 1.03 | | | | |

The solves of sum21 and sum81 take three tenths less, and the dual solve 11 and 6 steps more: nothing is gained.

The form's correction taken alone where it is at most 64 roundings of the solution, no errors formed to see it kept and no stored round after it (not by turns: the verified rounds' records are the run before):

| case | verified rounds, s | one correction, s | ratio | steps | columns | `solve` s | `check` s |
|---|---|---|---|---|---|---|---|
| sum21 | 0.409 | 0.397 | 0.97 | 87 | 3553 | 0.171 / 0.127 | 0.182 / 0.224 |
| sum81 | 1.259 | 1.283 | 1.02 | 89 | 6667 | 0.406 / 0.315 | 0.741 / 0.824 |
| cut32 | 0.301 | 0.354 | 1.18 | 96 | 3493 | 0.094 / 0.079 | 0.172 / 0.227 |
| knap12 | 0.127 | 0.172 | 1.36 | 76 | 3626 | 0.027 / 0.035 | 0.058 / 0.081 |
| lifted3 | 0.214 | 0.294 | 1.37 | 65 | 9661 | 0.050 / 0.091 | 0.083 / 0.115 |
| lifted5 | 3.486 | 3.861 | 1.11 | 145 | 112979 | 1.070 / 1.092 | 1.486 / 1.633 |
| sum21 by products | 0.136 | 0.160 | 1.17 | 100 | 6501 | 0.043 / 0.051 | 0.044 / 0.050 |
| cut32 by products | 0.339 | 0.339 | 1.00 | 96 | 3253 | 0.076 / 0.080 | 0.184 / 0.169 |
| own | 1.149 | 1.199 | 1.04 | 115 | 32427 | 0.155 / 0.167 | 0.375 / 0.393 |
| joint | 1.717 | 1.757 | 1.02 | 124 | 35656 | 0.135 / 0.141 | 0.494 / 0.546 |
| all | 9.14 | 9.82 | 1.07 | | | | |

Every dual solve takes the steps and the columns that it took, and the solves of sum21, sum81 and cut32 a quarter to a sixth less.

### Beside a wall, against BigFloat

`walledAccuracy.jl`: 1728 drawn quadratics with the wall's span named (8 to 64 rows under 2 and 6 columns; the least eigenvalue on the equalities' directions $10^{-3}$ to $10^{-12}$ from zero, $10^{-3}$ and $10^{-5}$ in single precision, above it and below it; with and without an equality; a span of the least eigenvector alone, with two directions more, and with half as many as the rows), the errors of the solutions of the quadratic's own right-hand side and of three columns in roundings of the reference's length. The branch at `9356eb1`, where the span's point takes every one, and at `584de4c`, where the dense point is first up to 48 rows (`records/walled-accuracy`; `compare` lists beneath the table the quadratics whose largest error grew by more than two roundings and those with another status or count: none):

```
type         points (first file; second file), the largest and the middle error of each
Float64      span 576; factor 345, span 231; 0.427 and 0.246; 0.427 and 0.246
ComplexF64   span 576; factor 348, span 228; 0.362 and 0.235; 0.362 and 0.235
Float32      span 288; factor 81, span 207; 0.365 and 0.244; 0.365 and 0.244
ComplexF32   span 288; factor 78, span 210; 0.333 and 0.233; 0.333 and 0.233
```

### The dense point (item 9)

The dense point (`src/solve/merged/dense.jl`) keeps NᴴAN in the wide type, factors its rounding to the working precision and solves each right-hand side by the small system's rungs (`_solveSmall!`: refinement with residuals in the wide type, GMRES, the wide factorization where neither settles); its condition number is read in the wide type only within $2^{10}$ of the limit.
`measure.jl dense` (one block of $n$ rows under $n$ columns with a positive core), milliseconds, the least of three calls, on four efficiency cores of a machine at work (indications; the two versions back to back, each beside the same test run):

| rows | sides | dense first, before | dense first, after | factored | bordered | point, before | point, after | solves, before | solves, after | count |
|---|---|---|---|---|---|---|---|---|---|---|
| 12 | 1 | 0.177 | 0.176 | 0.235 | 0.088 | 0.071 | 0.043 | 0.001 | 0.004 | 0.012 |
| 12 | 40 | 0.237 | 0.342 | 3.180 | 0.128 | 0.071 | 0.044 | 0.050 | 0.154 | 0.012 |
| 32 | 1 | 1.731 | 0.974 | 1.464 | 0.979 | 0.963 | 0.315 | 0.009 | 0.016 | 0.115 |
| 32 | 8 | 1.727 | 1.144 | 3.927 | 1.021 | 0.949 | 0.309 | 0.067 | 0.129 | 0.116 |
| 32 | 40 | 2.087 | 1.688 | 14.959 | 1.087 | 0.967 | 0.317 | 0.336 | 0.651 | 0.115 |
| 64 | 1 | 10.633 | 5.503 | 5.195 | 3.054 | 6.911 | 2.004 | 0.035 | 0.054 | 0.784 |
| 64 | 40 | 12.005 | 7.778 | 54.043 | 3.083 | 6.873 | 1.872 | 1.316 | 2.150 | 0.780 |

The point is three to four times cheaper; a right-hand side costs about twice what the two triangular solves in the wide type did, since refinement takes two products in the wide type a right-hand side (each of the kernel's three-word sums on A's two words) where those took one pass. With one right-hand side the dense point is the faster up to 48 rows (2.48 against 2.50 ms), with 8 or 40 up to 96 rows at least; with half or a quarter as many columns as rows the factored point is the faster with one right-hand side at every size measured (16 to 96 rows), so `_DENSE_FIRST` is 48 and the condition stays `free <= stored`. Beside the point, the status's counts (`_pointCounter`, two certified counts in the wide type) and the setup's `_factorColumns` and `_pointNormBound` take about as much again: at 64 rows and one right-hand side the counts are 44 % of the solve, the point 37 %, those two 17 %.
The solutions are those of the wide factorization rounded once: on 1010 drawn quadratics (`denseAccuracy.jl`) every error against BigFloat is what it was (at most 0.42 roundings in each of the four machine types), and `bits.jl` finds the same solutions to the bit, the details' steps and solves in the wide type apart (146 solves by the dense point and 208 of quadratics in parts with a dense part); none of its solves changes point at the new `_DENSE_FIRST`. Where the merged solve moves from the factored point to the dense one (17 to 48 rows, as many columns, in the four machine types), its errors against BigFloat are the same, at most 0.31 roundings.

<!-- the dense point's rule -->

Since `491ec11` a dense system of at most 48 rows is solved by its LU factorization in the wide type, made at the first solve and kept (`_DENSE_WIDE`), and a larger one by refinement. On one block of $n$ rows under $n$ columns, an efficiency core (microseconds; the merged solve with one right-hand side, the wide factorization and its share of that solve, a right-hand side by refinement and by the factorization, and the right-hand sides from which the factorization pays):

| rows | solve | wide LU | share | refined | by the LU | pays from |
|---|---|---|---|---|---|---|
| 6 | 77 | 0.8 | 1.0 % | 1.89 | 0.31 | 1 |
| 12 | 157 | 5.0 | 3.2 % | 3.70 | 1.23 | 2 |
| 16 | 233 | 10.6 | 4.6 % | 5.47 | 2.07 | 4 |
| 24 | 507 | 34 | 6.7 % | 10.1 | 4.62 | 7 |
| 32 | 931 | 79 | 8.4 % | 15.7 | 8.19 | 11 |
| 48 | 2427 | 262 | 10.8 % | 31.4 | 18.2 | 20 |
| 64 | 4510 | 616 | 13.7 % | 52.4 | 32.4 | 31 |
| 96 | 11301 | 2060 | 18.2 % | 110 | 71.5 | 54 |

The two ways round the same solution in the wide type: on forty right-hand sides at each of these sizes, on the 1024 drawn quadratics of `denseAccuracy.jl` (the largest errors against BigFloat 0.42, 0.35, 0.38 and 0.37 roundings in the four machine types, before and after) and on the solves of `bits.jl` the solutions are the same to the bit.

### On a device

`measure.jl device` (one block of $n$ rows under 6 columns, an RTX 3090 Ti, two threads on the host), seconds, the branch and `main`:

| size | merged, no plan | bordered, whole path |
|---|---|---|
| 10000 rows, host | 2.05 ms, 5.1 ms (0.40) | 438 µs, 434 µs (1.01) |
| 10000 rows, CuArray | 2.36 ms, 3.21 ms (0.74) | 845 µs, 969 µs (0.87) |
| 100000 rows, host | 20.9 ms, 48.3 ms (0.43) | 3.89 ms, 3.97 ms (0.98) |
| 100000 rows, CuArray | 3.06 ms, 4.66 ms (0.66) | 991 µs, 1.04 ms (0.95) |
| 1000000 rows, host | 342 ms, 939 ms (0.36) | 49 ms, 47.9 ms (1.02) |
| 1000000 rows, CuArray | 15.4 ms, 21 ms (0.73) | 5.36 ms, 5.27 ms (1.02) |

and what a call allocates on the host:

| size | merged, no plan | bordered, whole path |
|---|---|---|
| 10000 rows, host | 4.06 MiB, 17.4 MiB (0.23) | 0.29 MiB, 0.29 MiB (1.00) |
| 10000 rows, CuArray | 0.38 MiB, 0.58 MiB (0.66) | 0.12 MiB, 0.12 MiB (1.00) |
| 100000 rows, host | 39.8 MiB, 173 MiB (0.23) | 2.44 MiB, 2.44 MiB (1.00) |
| 100000 rows, CuArray | 1.76 MiB, 2.64 MiB (0.67) | 0.12 MiB, 0.12 MiB (1.00) |
| 1000000 rows, host | 397 MiB, 1726 MiB (0.23) | 23.9 MiB, 23.9 MiB (1.00) |
| 1000000 rows, CuArray | 15.5 MiB, 23.2 MiB (0.67) | 0.12 MiB, 0.12 MiB (1.00) |
