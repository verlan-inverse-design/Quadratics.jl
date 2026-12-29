# The columns' basis and the column factor as one construction

A prototype. Nothing in the package loads this folder, and CI does not run its tests. It continues `experimental/columnFactor/` (kept there as a studied option, not ready), and reads the package at `1a84d80` (main, 2026-12-29).

**The questions** (Sean, 2026-12-29). Two things keep the column factor out of the package: it is slow (about twice the time of a dual solve), and where the diagonal spreads over decades it lets in large errors that only its rounds of refinement were seen to hold down. Is the proper guard already there, in a comparison of the basis with the factor? Is the cost that of making the factor as a second step after the basis? Can the two be one construction?

**The answers.**

1. *The basis is a factorization already.* The package takes a group's columns by a Cholesky factorization of their unit Gram matrix with the pivots chosen (`_takeFarthest`, `_takeApart`), and keeps the factor (`_ColumnBasis.L`, with `order`). That factor is the first pass of the column factor's Cholesky QR. Read off the basis, it gives the orthonormal factor of the basis's columns by one triangular solve over the rows and no Gram matrix beyond the basis's own, and it is held from point to point by what holds the basis (`_HeldBasis`). A point then costs one Gram matrix over the rows (one more for each sweep where rows are raised), where the column factor took two and made the basis again.
2. *The loss has a law, and the guard is the comparison.* With a working-precision factor the form $\mathbf{x} = \mathbf{D}^{-1}\mathbf{b} + \text{correction}$ loses $\varepsilon$ times what that sum cancels, whichever of its pieces is made exact. What a row can cancel is $1/|d_i(\mathbf{A}^{-1})_{ii}|$: the row of the held factor against the point's small system, a number the method has at hand. Rows above a bound have their $d_i$ raised and are put right by a small system of their own. Nothing is declined, entries $d_i\le 0$ included, and the count of negative eigenvalues comes with it.
3. *What it costs.* Made at the call, the merged solve takes the time of `solve(q)` (0.96 to 1.07 times at the notes' three sizes), where `columnSolve` takes 1.12 to 1.28. At a point whose basis is held it takes 0.5 to 1.35 times the package's own held point (0.5 to 1.04 with the wide core summed over its entries), and at the points of dual solves 0.56 to 0.91 times `solve(q)`. A round of refinement, which the package's solve has by default, costs two residuals in the wide type on top.
4. *What it does not do yet:* the wall's span (equalities), which nearly every slot solve of a dual solve names. Inside dual solves it therefore solves $\mathbf{A}$ whole, and its solutions there differ from the package's by far more than rounding (*Inside dual solves*, below). That is the next step, not a detail.

| file | what it holds |
|---|---|
| `mergedFactor.jl` | the module `MergedFactor`: `mergedSolve`, and its parts `formOf`, `setupOf`, `coreOf`, `pointFactor`, `solveAt`, `Held` |
| `tests.jl` | its tests, run by hand (152) |
| `accuracy.jl`, `points.jl` | errors against exact solutions: three sets of programs, and the quadratics dumped at every outer step of dual solves |
| `cost.jl` | times beside the package's solve and `columnSolve`, at the notes' sizes and at the dual solves' points |
| `dualSolves.jl` | the earlier study's hook into the playground's dual solves, with the merged solve timed beside the package's slot solves |
| `anatomy.jl`, `rowsStudy.jl`, `raisedStudy.jl`, `heldStudy.jl` | the steps that led here: where the loss comes from, rows taken out, rows raised, the factor held |

`experimental/columnFactor/columnSolve.jl` changed in three places, with none of its results: `reducedForm` takes the package's held bases and returns the basis with the form, the rounds' loop stands alone (`refinedRounds`), and `refine` takes the size to converge to. Its 209 tests pass.

## How the basis and the factor work together now

`columnSolve` asks the package for each group's basis (`reducedForm` → `_groupBasis!`): unit columns $\mathbf{U}'$ and coefficients $\tilde{\mathbf{R}}$ in two words, $\mathbf{U} = \mathbf{U}'\tilde{\mathbf{R}}$. It then scales the rows, $\mathbf{X} = |\mathbf{D}|^{-1/2}\mathbf{U}'$, and factors $\mathbf{X} = \mathbf{Q}\hat{\mathbf{T}}$ by Cholesky QR twice: two Gram matrices and two recombinations over the rows, at every solve, after a basis that is made again at every solve too. The core $\mathbf{W} = \tilde{\mathbf{R}}\mathbf{C}\tilde{\mathbf{R}}^{\dagger}$ goes into the small system $\mathbf{I} + \hat{\mathbf{T}}\mathbf{W}\hat{\mathbf{T}}^{\dagger}$ in the wide type. The basis's own Cholesky factor is not read, the factor is not held, and the two pieces are not compared: the guard is the diagonal's spread ($|d_i| \le \sqrt{\varepsilon}\,d_{\max}$ declines), which neither sees the loss where it occurs nor passes the programs that are safe.

## The merged construction

```
once, with the basis      U = Q_E T_E R̃,   Q_E = U′[:, order] T_E⁻¹,   T_E = Lᴴ · (the columns' norms)
at a point                N = Q_Eᴴ D̂⁻¹ Q_E = T_Dᴴ T_D,   T̂ = T_D T_E,   Ŝ = T̂ W T̂ᴴ,   W = R̃ C R̃ᴴ
                          (I + Ŝ) z = −T̂ (W g + f),   g = U′ᴴ D̂⁻¹ b,   f = R̃ C β̃
                          x = D̂⁻¹ (b + Q_E T_D⁻¹ z)
```

- $\mathbf{Q}_E\mathbf{T}_E = \mathbf{U}'$ holds for any $\mathbf{T}_E$, so the basis's factor decides only how well $\mathbf{N}$ is conditioned, never whether the solve is right. Read off the basis, $\|\mathbf{Q}_E^{\dagger}\mathbf{Q}_E - \mathbf{I}\|$ is $10^{-14}$ to $3\times 10^{-13}$ and $\kappa(\mathbf{T}_E)$ 20 to 260 on the programs measured. A second Gram matrix when the factor is made (`passes = 2`) brings the first to $10^{-15}$ and changes no error.
- $\mathbf{N}$ is what the two pieces say of each other: the held factor in the point's inner product. Its Cholesky factorization is the second pass of a Cholesky QR whose first pass the basis made. $\hat{\mathbf{Q}} = \hat{\mathbf{D}}^{-1/2}\mathbf{Q}_E\mathbf{T}_D^{-1}$ is never formed.
- The two triangular factors act on the wide quantities one after the other, so that their product is not rounded.
- A group that the package folds nothing of has no basis object. Its columns are all apart, and the same factorization of its Gram matrix, the stiffest first, takes them all (`_takeApart`, as `_allApart` runs it).
- Several groups are stacked into one before the basis (`asOneGroup`), so that there is one basis across them. Per-group bases stacked can have more columns than rows (the earlier study's finding 4).
- Held: `Held` keeps the package's `Dict` of `_HeldBasis` and the factor. The factor serves while the package returns the same array of unit columns, which it does while its held basis serves.

## Where a spread diagonal costs the factor

`anatomy.jl` solves each program with one piece at a time made exact: $\mathbf{Q}$ exact and rounded once, the small system and the assembly exact, $\mathbf{K} = \mathbf{Q}^{\dagger}\mathbf{Q}$ exact, the final sum exact. Under a diagonal spread downward the error stays at 0.6 to 2.5 times $\varepsilon\cdot\max_i|b_i/d_i| \,/\, \max_i|x_i|$ in every variant (to $1.6\times 10^{5}\varepsilon$ at 16 decades). The loss is in the form, not in a piece: a large $b_i/d_i$ meets a correction formed from a factor right to $\varepsilon$, and their sum is small. The rounds do not repair it, since a residual multiplied out is rounded at the size of its stiff terms (all rounds refused in those programs). A spread upward costs little, because nothing large is divided by a small entry.

## The guard and the rows raised

With $\hat{\mathbf{A}} = \hat{\mathbf{D}} + \mathbf{U}'\mathbf{W}\mathbf{U}'^{\dagger}$,

```
d̂ᵢ (Â⁻¹)ᵢᵢ = 1 − λᵢ,   λᵢ = q_Eᵢᴴ H q_Eᵢ / d̂ᵢ,   H = T_D⁻¹ (I + Ŝ)⁻¹ Ŝ T_D⁻ᴴ,   ρᵢ = 1/(1 − λᵢ) = 1 + sᵢ/d̂ᵢ
```

where $s_i$ is what the columns hold row $i$ by beside its entry. $|\rho_i|$ is what dividing the row by $d_i$ amplifies of a rounding. A row whose leverage in the held factor times $\|\mathbf{H}\|$ is at most half its entry is amplified by two at the most, one comparison a row; the others are few and are read exactly (on the one program traced, an indefinite one, the readings agreed with BigFloat's to the three digits printed at every sweep). At most about $k\tau/(\tau - 1)$ rows of a positive semidefinite core can exceed $\tau$.

A row with $|\rho_i| > \tau$ (16) has its entry raised: to $s_i$ where the hold is positive, at which it is amplified by two, and to half of $|s_i|$ where cores of negative sign hold it. (Raised to all of a negative hold, the entry cancels it and the raised system is singular along the row: one program of 80 lost $1.6\times 10^{4}\varepsilon$ that way before the rule took the sign.) An entry $d_i \le 0$ starts at the largest entry. Raising one row changes what holds the others, so the rule is swept, six times at most. Then $\mathbf{A} = \hat{\mathbf{A}} - \mathbf{E}_S\boldsymbol{\Delta}\mathbf{E}_S^{\top}$ is solved by the rows' own small system:

```
K y = x⁰_S,   K = diag(dᵢ/(d̂ᵢδᵢ)) − G_Sᴴ M_S,   x = x⁰ + D̂⁻¹ (E_S y + Q_E M_S y),   x_S = Δ⁻¹ y
```

with $\mathbf{G}_S = \mathbf{Q}_{E,S}^{\dagger}\hat{\mathbf{D}}_S^{-1}$ and $\mathbf{M}_S = -\mathbf{T}_D^{-1}(\mathbf{I} + \hat{\mathbf{S}})^{-1}\hat{\mathbf{T}}\mathbf{W}\mathbf{T}_E^{\dagger}\mathbf{G}_S$, in the wide type. $\mathbf{K}$ is $\boldsymbol{\Delta}^{-1} - (\hat{\mathbf{A}}^{-1})_{SS}$ with its two cancelling terms taken together by hand. No row is removed, so the factor keeps its rank; $\hat{\mathbf{D}} \succ 0$ always, so the small system is $\mathbf{I} + \hat{\mathbf{S}}$ always and the column factor's path for negative entries ($\mathbf{J}$, $\mathbf{K}$, GMRES on a nonsymmetric system) is not needed. The count is $i_-(\mathbf{A}) = i_-(\mathbf{I} + \hat{\mathbf{S}}) + i_-(\mathbf{K})$ (Haynsworth), not certified.

Two things that were tried and are not kept: rows taken out of the factor, with $\mathbf{M} = \operatorname{diag}(\mathbf{I}_k, \mathbf{D}_S) + \tilde{\mathbf{U}}\mathbf{W}\tilde{\mathbf{U}}^{\dagger}$ (exact in BigFloat, but in two words a stiff core and a tiny $\mathbf{D}_S$ are summed and up to $2.5\times 10^{11}\varepsilon$ is lost; `rowsStudy.jl`); and $\kappa(\mathbf{N})$ as the guard (it reaches $10^{9}$ after raising with errors of 2 to $7\varepsilon$).

## What it shows

Errors of $\mathbf{x}$ in $\varepsilon$ against BigFloat solutions (320 bits) of the quadratics as stored: median, 90th percentile, worst. Float64, one thread. "No rounds" is the merged solve as it is; "one round" adds one round on the errors of the quadratic as given. The package's `solve` refines once by default.

| | programs | merged, no rounds | merged, one round | `columnSolve` (its rounds) | the package's `solve` |
|---|---|---|---|---|---|
| flat diagonal, `grown` families (`spread`) | 24 | 1.3, 2.1, 3.9 | 0.24, 0.46, 2.4 | 0.24, 1.3, 2.6 | 2.7, 13, 33 |
| the notes' nine lines, flat (`lines`) | 90 | 1.9, 4.0, 8.4 | 0.23, 1.4, 4.4 | 0.26, 2.8, 7.6 | 6.2, 103, 1240 |
| diagonal spread down, 4 to 16 decades | 64 | 3.9, 7.6, 20 | the same (rounds refused in 61) | declines 35; else 18, 272, 4860 | 7.4, 88, 2620 |
| diagonal spread up, 8 and 16 decades | 40 | 4.0, 10, 42 | 0.22, 0.31, 0.74 | declines 27; else 0.21, 0.26, 0.40 | 9.2, 41, 111 |
| entries of the diagonal zero, negative or tiny | 40 | 1.9, 5.2, 12 | 0.24, 1.1, 7.8 | declines 31; else 1.4, 24, $3\times 10^{5}$ | 4.5, 87, 247 |
| the same with cores of both signs | 40 | 1.9, 6.9, 12 | 0.24, 1.1, 8.8 | declines 26; else 0.23, 1.7, $1.5\times 10^{6}$ | 3.7, 84, 854 |
| points of dual solves, 12 and 20 variables | 1085 | 0.8, 2.5, 181 | 0.21, 0.30, 0.79 | 0.21, 0.30, 0.59 | 0.9, 9, $1.4\times 10^{4}$ |

- With every entry of the diagonal divided by (`smallDiagonal = 1e-300`), `columnSolve` reaches $2.9\times 10^{8}\varepsilon$ on the downward spreads and $10^{12}\varepsilon$ where entries are not positive.
- The merged count of negative eigenvalues equals the exact one in all 298 programs (up to 18 negative eigenvalues) and at all 1085 points.
- Rows raised: none on flat programs but where the basis has as many columns as rows (the lines 32/32 and 32/50: all 32, in up to six sweeps); a median of 3 to 4 and at most 34 under a spread; at the points 0 to 2 (the entry that is not positive).
- *The tail at the points is the problems' own.* Without rounds 29 of 1085 points are above $10\varepsilon$ and 2 above 100 (the package's `solve`: 99 and 23). At the five worst, one unit in the last place of the stored diagonal moves the exact solution by 9 to $66\varepsilon$, and of the stored columns by 300 to $49\,000\varepsilon$; the merged error is 50 to 181. At ordinary points both are near 1. The guard reads nothing there (amplification 1 to 1.5): it is conditioning near the wall, and one round against the stored quadratic brings every point under $0.8\varepsilon$.
- Under a spread downward the rounds are refused, as before: the residual multiplied out loses the weak part of the error. The errors there are the guard's own, 4 to $20\varepsilon$ at $\tau = 16$.

## What it costs

`cost.jl`, one Julia thread and one BLAS thread on a performance core with nothing else running, the least of five calls; the package's backend is faer, sequential. Times in ms.

| | 1000 rows, m = 28 | 20 000 rows, m = 92 | 4000 rows, m = 303 |
|---|---|---|---|
| `solve(q)` | 1.5 | 147 | 253 |
| of which the basis (`_solvedForm`) | 0.70 | 0.81 | 0.72 |
| `columnSolve`, its rounds | 1.28 | 1.24 | 1.12 |
| merged, all made at the call | 1.07 | 1.02 | 0.96 |
| merged with one round, all made at the call | 1.16 | 1.02 | 0.97 |
| the package at a point, its bases held (ms) | 0.30 | 25.7 | 43.9 |
| merged at a point, basis and factor held (ms) | 0.41 | 13.7 | 47.5 |
| the same, the wide core by its entries (ms) | 0.31 | 12.7 | 36.4 |
| merged point over the package's point | 1.35 (1.04) | 0.53 (0.50) | 1.08 (0.83) |
| with one round | 2.19 (1.91) | 1.41 (1.36) | 1.47 (1.45) |

Rows two to five are fractions of `solve(q)`; in brackets, with the wide core by its entries. Runs differ by about a tenth at the smallest size.

- The basis is 70 to 80 % of a solve made at the call, for every method. What the merged solve adds to it is one triangular solve (4 to 6 % of `solve(q)`), where the column factor added two Gram matrices and two recombinations.
- At a held point of the largest program: the basis checked 9 ms, $\mathbf{W}$ and $\mathbf{f}$ in the wide type 19.6 ms (8.5 by the entries that are not zero, `coreByEntries`), the Gram matrix, small system and guard 14 ms, the solve 3 ms. The guard's part is of the order of the small system's own.
- A round is two residuals of the quadratic as given in the wide type (the second tells whether the first correction contracted): 22 ms at 20 000 rows, more than the point itself. The package's refinement takes one.

At the points of dual solves (`cost.jl points`, 319 points of 20 dual solves, each solve's points in order, per point):

| | joint, n = 12 | own, n = 12 | joint, n = 20 | own, n = 20 |
|---|---|---|---|---|
| `solve(q)` (ms) | 0.19 | 0.24 | 0.16 | 0.20 |
| `columnSolve`, its rounds | 0.85 | 0.58 | 0.87 | 0.67 |
| merged, all made at the call | 0.90 | 0.68 | 0.91 | 0.69 |
| merged, held, core by its entries | 0.81 | 0.61 | 0.76 | 0.56 |
| merged with one round, the same | 0.91 | 0.68 | 0.90 | 0.65 |

Fractions of `solve(q)`. Holding gains little there: the columns change between outer steps, and the factor was made again at 306 of 319 points. The package's own held point costs what its fresh solve does (0.95 to 1.04).

## Inside dual solves

`dualSolves.jl` runs the playground's dual solves (the sets `own` and `joint` at width $10^{-5}$: 72 solves, 8506 slot solves, 54 852 solves of a caller's columns; four Julia and four BLAS threads) with the merged solve timed after each of the package's slot solves on the same quadratic and right-hand sides, and nothing written back, so that the path is the shipped one. Seconds in the merged solves over seconds in the package's slot solves, per dual solve:

| | median | range |
|---|---|---|
| `joint`, no rounds | 0.90 | 0.58 to 1.84 |
| `own`, no rounds | 0.49 | 0.17 to 0.84 |
| `joint`, one round on every right-hand side | 3.8 | 1.05 to 6.8 |
| `own`, one round on every right-hand side | 1.8 | 0.21 to 2.9 |

The column factor's solves cost 3.6 to 4.3 times the package's there. Two cautions on reading these.

- *The work is not the same.* 99 % of the slot solves name the wall's span, which the package eliminates; it also certifies counts. The merged solve takes $\mathbf{A}$ whole and counts nothing.
- *The solutions are not the same.* The merged solutions differ from the package's by a median of $2\times 10^{-3}$ (`joint`) and $3\times 10^{-4}$ (`own`) of their size without rounds, and $2\times 10^{-4}$ and $4\times 10^{-5}$ with one round, at the worst $10^{-1}$ and $10^{-2}$. These are the wall's fields and the Hessian's columns, right-hand sides along the directions in which $\mathbf{A}$ is nearly singular. Which of the two is nearer the exact solution was not measured here (`experimental/columnFactor/dualSolveErrors.jl` can). That one round moves the difference by a factor of ten suggests that $\mathbf{A}$ whole through a working-precision factor is the one that is off, as the package's notes on the span lead one to expect.

So the merged solve is not a slot solver until it takes the span.

## What is open

- **The wall's span and equalities.** With the equalities' columns first in the factor's order, an equality prescribes the leading coordinates of $\mathbf{z}$ and the small system is the block of the others with one more term on its right-hand side. Derived, not built. The package holds the span as an equality group (`_wallSetup` → `_heldToSpan`), so equalities are what the wall needs.
- **The sweeps.** Each is a Gram matrix over the rows (up to seven at a point, a median of two under a spread). The raised rows are a change of low rank, and what a candidate raise does to the others' amplification follows from the first factorization by the same small matrices; a point would then take two Gram matrices at the most. Subtracting the raised rows from $\mathbf{N}$ instead loses what they dominated.
- **As many columns as rows.** There every row is raised and the correction is a dense system of the rows: a dense solve in the wide type is the honest path, and nothing takes it yet.
- **The rounds under a spread downward** need the residual in factored form (the forces of the stiff columns as unknowns of their own), so that the weak part of the error survives.
- **The count** has no bound on its rounding: it certifies nothing. The column factor's certificate (`certifiedCount`) reads $\mathbf{Q}$, which is not formed here.
- **The wide core.** `wideCore` copies the first half of `_decomposedForm` and sums its term sizes in the wide type. By the entries that are not zero it is 2 to 2.5 times faster; in a dual solve the core is linear in the multipliers, so the families' wide cores on the basis could be formed with the basis and only added at a point.
- **A written column** makes the package's basis join it behind the held columns, whose part of `L` stays. The factor is made again whole here; only the new columns need the triangular solve.
- Couplings, offset parts, rule parts, mixed fields and devices are declined, as in the column factor.

## For the restructure

What a version in the package would touch, read at `1a84d80`:

- `_ColumnBasis.L` and `order` become part of what the solve reads, not only of what the basis's passes read. `_withoutEqualities` drops them, and a group with nothing folded has none: the factor wants them for every group.
- `_decomposedForm` split in two, $\mathbf{W}$ and $\mathbf{f}$ in the extended type before `_completedSquare` rounds them (the column factor's notes ask the same).
- The direct method's seam is `_directSetup(method, q, workspace, plan; …)` (src/solve/direct/solve.jl), which calls `_shifted`, `_partition` and `_borderedSystem` itself; the wall takes of the inner setup only `_setupSolve!`, `_splitSolve!` and `systems`. A setup of this kind needs its own system type with those methods, `_isResolved` and `_inertiaCount`.
- The small set (`smallDiagonal`, `smallPivot`) and the raised rows answer the same question. The guard here reads what a row is held by at the point, where the small set reads the entry alone, or its pivot test the columns' magnitudes.

## Running it

From the repository's root, with an environment that has Quadratics by path (the playground's experiments environment for `dualSolves.jl`):

```
julia --project=ENV experimental/mergedFactor/tests.jl
julia --project=ENV experimental/mergedFactor/accuracy.jl spread|lines|signs OUT [SEEDS]
julia --project=ENV experimental/mergedFactor/points.jl OUT EVERY FILE...
julia --project=ENV experimental/mergedFactor/cost.jl sizes [n:F ...]
julia --project=ENV experimental/mergedFactor/cost.jl points FILE...
COLUMN_FACTOR_PLAYGROUND=ROOT BLAS_THREADS=4 MERGED_ROUNDS=0|1 WIDTHS="(1e-5,)" \
    julia --threads=4 --project=ENV experimental/mergedFactor/dualSolves.jl OUT own joint
```

The records of the tables are in `results/`. The points' files are those of the session of 2026-12-23 (`deviceTests/logs/session-2026-12-22/basis-2026-12-23/families/results/points` on Sean's machine), not in the repository.
