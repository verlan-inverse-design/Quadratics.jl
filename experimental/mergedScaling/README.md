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
3. **The split over blocks that nothing joins** (`_splitPoint`, `src/solve/merged/solve.jl`). Each part's quadratic was the package's `retract`, which copies and evaluates the parts of all the other blocks: of the order $n$ for each of $K$ parts, 3 GB at 512 blocks. *Done* (the branch `claude/merged-split`, merged): each part's quadratic from the block plan's chunk of its blocks (`_blockChunks`, `_chunkQuadratic`, `_partQuadratic`), the quadratic that `retract` makes but for the constant, which no point reads; a mixed quadratic and one with rule parts still take `retract`. A part costs the same at every $K$ (below, "The split's parts"). *Left:* the parts are solved one after another (they share the held factors' state and stop at the first decline), and `retract`'s `_fixedValue` and `_keptOffsets` stay of the order $K$ a part for the quadratics that still take it.
4. **Columns that reach many blocks** (`_columnSets`, `_asOneGroup`, `_setsFactor`). One column over all the rows puts every group in one set and all the columns on every row: time $nk^{2}$ and memory $nk$ with $k = Kr + g$, and a small system of the order $k$ in the wide type. *Half done.* Where the package's own plan sets groups aside as a border, the merged solve now declines and the bordered systems' block path does the work, as it does under a caller's plan with chunks (`_mergedTakes`). The form that scales here is a point for each chunk and a border of the $g$ columns' order around them, on the model of the rule point (`_rulePoint`: the chunks' solve in the place of the pointwise part's, the border's columns $`\mathbf{Q}_{E}\mathbf{T}_{E}`$, $`\mathbf{Y} = \mathbf{A}_{0}^{-1}\mathbf{Q}_{E}`$ and a system of the border's order in the wide type; the count by Haynsworth's formula from the chunks' certified counts, with the border's part to certify or to take from the block path's certificate). *Not built.*
5. **The count's certificate** (`src/solve/merged/count.jl`). Its interval is a priori and grows with the rows (`_γ(n + 4, u)`). The measured remedy is the eliminated count of `experimental/mergedEigen` (the branch `claude/merged-eigen`): every row eliminated through its own entry in the wide type, at one weighted Gram matrix, and the certified inertia of what is left on the columns. *Not taken.*
6. **Limits that are figures in the code**: the dense solve's rows (`_DENSE_ROWS`), the extended solve's work (`_EXTENDED_WORK`), the raised rows' number (`_GUARD_LIMITS.raised`). *Proposed* as options of `DirectSolve`, which is not this study's to change.
7. **A solve's arrays over the rows**, made at every solve and not taken from the workspace. *Done for the solves and their rounds* (`_roundArrays`: one set a solve, looked up once, a task's own where the columns go to tasks; a column's iterates, corrections and errors' remainders formed in them and a host's column refined in its place; the wide products without copies of their operands; the first solve without a copy of the caller's columns nor an array of all of them over the diagonal; the form's unit columns in one array; the guard's reading in one reduction where no row is read): at 100 000 rows under 6 columns a solve made 82 vectors over the rows where the bordered systems make 8 (`allocations.jl` names each by its line; "The arrays over the rows", below). *Left:* the factor's four arrays of the rows by the columns (the unit columns, the same in the basis's order, $`\mathbf{Q}_{E}`$ and the columns' adjoint for the wide products: the first two could be one), the Gram matrix's scaled copy, what the package's own errors allocate inside a round (`_solveErrors!`: the adjoint of each piece of the columns, laid out again at every call, and the three words of each product), and on a device the copies of the whole quadratic to the host (`_hostPoint`, `_hostTwin`).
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

### By the sizes, on `main`

(The baseline of `measure.jl`, to be filled.)

### The dense point by refinement (item 8)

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
