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

## The items

In the order they were taken. Each has what stood behind it in the code, and what was done or is left.

1. **The raised rows' columns over the rows** (`_sweptRaise`, `src/solve/merged/point.jl`). `B`, $n$ by the raised rows, grown at each round, and two arrays more of its size: with $s$ rows raised, memory $ns$ and time $ns^{2}$ a round. *Done.* Off the raised rows $`\mathbf{B} = -\hat{\mathbf{D}}_{0}^{-1/2}\mathbf{Q}_{E}\mathbf{Y}`$ with $`\mathbf{Y} = \mathbf{T}_{D}^{-1}(\mathbf{P}\mathbf{V})`$, and the one thing read of it is the diagonal of $`\mathbf{B}\,\text{inner}^{-1}\mathbf{B}^{\dagger}`$: $`\text{drop}_{i} = \mathbf{q}_{i}\mathbf{N}\mathbf{q}_{i}^{\dagger}/\hat{d}_{0,i}`$ with $`\mathbf{N} = \mathbf{Y}\,\text{inner}^{-1}\mathbf{Y}^{\dagger}`$ of the columns' order, one product $`\mathbf{Q}_{E}\mathbf{N}`$ over the rows and a sum along each row (the restructuring session's form, `_droppedBy`). Taken beyond as many raised rows as columns; below that the columns are kept, the cheaper form there, and its results stay to the bit.
2. **The raised rows' systems** (`_sweptRaise`'s `inner`, `_raisedCorrection`). Cubic in the raised rows, in the wide type for the correction, and the limit on their number was half the rows, compared after the sweep. *Done.* The limit is 256 (`_GUARD_LIMITS.raised`), counted before a Gram matrix is made and inside each sweep; beyond it the dense solve takes a quadratic of at most 256 directions, the factored form one of at most 512 rows with every row raised that asks for it, and the merged solve declines any other (`:raised`, the bordered systems' solve). A definite quadratic does not reach the limit: with cores of one sign the readings sum to the columns' number at the most, so that at most 16/15 of them are amplified beyond sixteen at any diagonal.
3. **The split over blocks that nothing joins** (`_splitPoint`, `src/solve/merged/solve.jl`). Each part's quadratic was the package's `retract`, which copies and evaluates the parts of all the other blocks: of the order $n$ for each of $K$ parts, 3 GB at 512 blocks. *Done* (the branch `claude/merged-split`, merged): each part's quadratic from the block plan's chunk of its blocks (`_blockChunks`, `_chunkQuadratic`, `_partQuadratic`), the quadratic that `retract` makes but for the constant, which no point reads; a mixed quadratic and one with rule parts still take `retract`. A part costs the same at every $K$ (below, "By the sizes": 59 to 61 µs a block from 64 to 512 blocks, where the block path's chunk costs 9 to 11). *Left:* the parts are solved one after another (they share the held factors' state and stop at the first decline), and `retract`'s `_fixedValue` and `_keptOffsets` stay of the order $K$ a part for the quadratics that still take it.
4. **Columns that reach many blocks** (`_columnSets`, `_asOneGroup`, `_setsFactor`). One column over all the rows puts every group in one set and all the columns on every row: time $nk^{2}$ and memory $nk$ with $k = Kr + g$, and a small system of the order $k$ in the wide type. *Half done.* Where the package's own plan sets groups aside as a border, the merged solve now declines and the bordered systems' block path does the work, as it does under a caller's plan with chunks (`_mergedTakes`). The form that scales here is a point for each chunk and a border of the $g$ columns' order around them, on the model of the rule point (`_rulePoint`: the chunks' solve in the place of the pointwise part's, the border's columns $`\mathbf{Q}_{E}\mathbf{T}_{E}`$, $`\mathbf{Y} = \mathbf{A}_{0}^{-1}\mathbf{Q}_{E}`$ and a system of the border's order in the wide type; the count by Haynsworth's formula from the chunks' certified counts, with the border's part to certify or to take from the block path's certificate). It needs the chunks' quadratic to be solved alone, which a quadratic that is definite only with its border is not. The other form keeps the diagonal as the one thing inverted: the border's columns made orthonormal after the chunks' own, so that the basis is the chunks' side by side and $g$ columns over all the rows; the point's Gram matrix and both triangular factors are then block diagonal with a border of $g$ columns, a chunk's blocks of them that chunk's own, and the small system is the chunks' own systems with a term of rank $g$ between them, $`\boldsymbol{\Delta} + \mathbf{Y}\mathbf{G}\mathbf{Y}^{\dagger}`$ with $\mathbf{G}$ the border's core: the split's parts as they are made now, and a system of order $g$ to join them. *Not built.* And *not declined* where the columns over all the blocks are equalities': the package's plan keeps such a quadratic whole (`blockPlan`: `:auto` with equalities), so that there is no border to decline by, and the merged solve takes it as one factor of the rows by all the columns (below, "By the sizes": 2.2 s at 512 blocks, the bordered systems' 0.083). Equalities are the hard part of either form: the merged solve puts their columns first, so that their coordinates are prescribed, and columns over all the rows put first make every later column dense.
5. **The count's certificate** (`src/solve/merged/count.jl`). Its interval is a priori and grows with the rows (`_γ(n + 4, u)`). The measured remedy is the eliminated count of `experimental/mergedEigen` (the branch `claude/merged-eigen`): every row eliminated through its own entry in the wide type, at one weighted Gram matrix, and the certified inertia of what is left on the columns. *Not taken.*
6. **Limits that are figures in the code**: the dense solve's rows (`_DENSE_ROWS`), the extended solve's work (`_EXTENDED_WORK`), the raised rows' number (`_GUARD_LIMITS.raised`). *Proposed* as options of `DirectSolve`, which is not this study's to change.
7. **A solve's arrays over the rows**, made at every solve and not taken from the workspace. *Done for the solves and their rounds* (`_roundArrays`: one set a solve, looked up once, a task's own where the columns go to tasks; a column's iterates, corrections and errors' remainders formed in them and a host's column refined in its place; the wide products without copies of their operands; the first solve without a copy of the caller's columns nor an array of all of them over the diagonal; the form's unit columns in one array; the guard's reading in one reduction where no row is read): at 100 000 rows under 6 columns a solve made 106 arrays of the rows' order, 160 of its 173 MiB, and makes 17 now, 34 of 40 (`allocations.jl` names each by its line; "The arrays over the rows", below). *Left:* the five arrays of the rows by the columns (the unit columns, the same in the basis's order, $`\mathbf{Q}_{E}`$, its scaled copy for the point's Gram matrix and the columns' adjoint for the wide products: the first two could be one), what the package's own errors allocate inside a round (`_solveErrors!`: the adjoint of each piece of the columns, laid out again at every call, and the three words of each product), and on a device the copies of the whole quadratic to the host (`_hostPoint`, `_hostTwin`).
8. **The rounds' formations.** A right-hand side took three or four formations of its errors, each two or three products of the rows by the columns in the wide type. *Done:* two in the common case (below).
9. **The constant at a few dozen rows.** Measured on the dual solves below: the merged default allocates three to eight times what the bordered systems do, a third of its samples are in dispatch and the runtime, and on Max-Cut at 32 rows a third of the whole dual solve is the small system's products in the wide type, taken one right-hand side at a time and one triangular factor at a time. *Done:* the dense point solved by refinement on a factorization in the working precision and taken first up to 48 free rows (the branch `claude/merged-dense`, merged; below); and a small system's products with its factors on arrays of its own (`_smallTimes`: the kernel's three words and a column, a task's system its own), one array a product where there were seven, the same result to the bit.
10. **Many right-hand sides** (Sean, 2026-12-31: "the solve should also be capable of accepting multiple right hand sides---with the solve cost per source dropping"). The columns of one solve share the factor, the Gram matrix, the guard and the small system, and their rounds go to tasks on Julia's threads (`_pointRounds`); what does not drop is a column's own rounds, two formations of its errors in the wide type (below, "By the right-hand sides"). *Done:* the tasks, the arrays, the small system's products, the first solve's copies and the columns' adjoint in rows of four (`_laidAdjoint`), all to the bit. *For Sean to decide:* whether the sources keep verified rounds.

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

The solves of sum21, sum81 and cut32 are a point's with its rounds: the small system's products on its own arrays, the rounds in the solve's arrays, two formations a right-hand side. Those of knap12, lifted3, lifted5, own and joint are the dense point's, with a few hundred right-hand sides a solve: there the solves were a quarter to a half dearer than on `main`, by the refinement that the dense point had taken up (item 9), while the checks gained by the wide products' copies. The dense point's rule by its size (`_DENSE_WIDE`) answers that, and the columns' tasks by their work (`_TASK_TERMS`) what the profile of sum21 showed (22 % of its solves' samples in the making of tasks and the waits for them, 7 % in the rounds they shared out):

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

And with one equality over all the rows (`held`), which the package's plan keeps whole and the merged solve takes as one factor (on `main` 16.7 ms, 69 ms, 0.37 s and 2.3 s, and 38 MiB to 2.4 GiB):

| size | merged, no plan | merged, the package's plan | bordered, whole path | bordered, the package's plan |
|---|---|---|---|---|
| 64 blocks, 1024 rows | 9.81 ms, 23.6 MiB | 8.81 ms, 23.6 MiB | 1.47 ms, 3.06 MiB | 1.41 ms, 3.06 MiB |
| 128 blocks, 2048 rows | 51.2 ms, 92.2 MiB | 51.5 ms, 92.1 MiB | 4.37 ms, 9.59 MiB | 4.45 ms, 9.59 MiB |
| 256 blocks, 4096 rows | 324 ms, 368 MiB | 325 ms, 368 MiB | 14.6 ms, 33.3 MiB | 14.3 ms, 33.3 MiB |
| 512 blocks, 8192 rows | 2.20 s, 1490 MiB | 2.29 s, 1490 MiB | 82.6 ms, 124 MiB | 91.5 ms, 124 MiB |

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
