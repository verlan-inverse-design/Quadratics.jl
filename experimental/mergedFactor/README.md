# The columns' basis and the column factor as one construction

A prototype. Nothing in the package loads this folder, and CI does not run its tests. It continues `experimental/columnFactor/` (kept there as a studied option), and reads the package at `1a84d80` (main, 2026-12-29).

**The questions** (Sean, 2026-12-29). Two things keep the column factor out of the package: it is slow (about twice the time of a dual solve), and where the diagonal spreads over decades it lets in large errors that only its rounds of refinement were seen to hold down. Is the proper guard already there, in a comparison of the basis with the factor? Is the cost that of making the factor as a second step after the basis? Can the two be one construction?

**The answers.**

1. *The basis is a factorization already.* The package takes a group's columns by a Cholesky factorization of their unit Gram matrix with the pivots chosen (`_takeFarthest`, `_takeApart`), and keeps the factor (`_ColumnBasis.L`, with `order`). That factor is the first pass of the column factor's Cholesky QR. Read off the basis, it gives the orthonormal factor of the basis's columns by one triangular solve over the rows and no Gram matrix beyond the basis's own, and it is held from point to point by what holds the basis (`_HeldBasis`). A point then costs one Gram matrix over the rows, where the column factor took two and made the basis again.
2. *The loss has a law, and the guard is the comparison.* With a working-precision factor the form $\mathbf{x} = \mathbf{D}^{-1}\mathbf{b} + \text{correction}$ loses $\varepsilon$ times what that sum cancels, whichever of its pieces is made exact. What a row can cancel is $1/|d_i(\mathbf{A}^{-1})_{ii}|$: the row of the held factor, brought into the point's factor, against the point's small system. Rows above a bound (16) have their $d_i$ raised and are put right by a small system of their own. Nothing is declined for its diagonal. Checked against exact amplifications, no row of 298 programs is left beyond the bound.
3. *It is a whole solve.* Equalities; the wall's span, eliminated by the package's own parts; rounds of refinement that hold under a spread and near a wall; a dense solve in the wide type for the quadratics that the factored form does not suit; the count of negative eigenvalues, with a certificate.
4. *What it shows.* With one round every one of 298 programs is within $0.46\varepsilon$ of its exact solution and every one of 1085 points of dual solves within $0.57\varepsilon$; the count is right in all of them.
5. *What it costs* is in the tables below (TIMINGS).

| file | what it holds |
|---|---|
| `mergedFactor.jl` | the module `MergedFactor`: `mergedSolve`, and its parts `pointOf`, `formOf`, `setupOf`, `coreOf`, `pointFactor`, `reducedPoint`, `wallPoint`, `solveAt`, `certifiedCount`, `Held` |
| `tests.jl` | its tests, run by hand (421) |
| `accuracy.jl`, `points.jl` | errors against exact solutions: three sets of programs, and the quadratics dumped at every outer step of dual solves |
| `cost.jl` | times beside the package's solve and `columnSolve`, at the notes' sizes and at the dual solves' points |
| `dualSolves.jl` | the earlier study's hook into the playground's dual solves, with the merged solve timed beside the package's slot solves |
| `anatomy.jl`, `rowsStudy.jl`, `raisedStudy.jl`, `heldStudy.jl` | the steps that led here (where the loss comes from, rows taken out, rows raised, the factor held), as they ran at `55db29c`; not run since |

`experimental/columnFactor/columnSolve.jl` changed in five places, with none of its results: `reducedForm` takes the package's held bases and returns the basis, the equalities' columns and offsets with the form; the rounds' loop stands alone (`refinedRounds`); `refine` takes the size to converge to; the host's unit columns are not copied. Its 209 tests pass (Julia 1.13 and 1.10).

## How the basis and the factor worked together

`columnSolve` asks the package for each group's basis (`reducedForm` → `_groupBasis!`): unit columns $\mathbf{U}'$ and coefficients $\tilde{\mathbf{R}}$ in two words, $\mathbf{U} = \mathbf{U}'\tilde{\mathbf{R}}$. It then scales the rows, $\mathbf{X} = |\mathbf{D}|^{-1/2}\mathbf{U}'$, and factors $\mathbf{X} = \mathbf{Q}\hat{\mathbf{T}}$ by Cholesky QR twice: two Gram matrices and two recombinations over the rows, at every solve, after a basis that is made again at every solve too. The basis's own Cholesky factor is not read, the factor is not held, and the two pieces are not compared: the guard is the diagonal's spread ($|d_i| \le \sqrt{\varepsilon}\,d_{\max}$ declines), which neither sees the loss where it occurs nor passes the programs that are safe.

## The merged construction

```
once, with the basis   [F′ U′] = Q_E T_E,   T_E = Lᴴ · (the columns' norms),   U = U′R̃
at a point             N = Q_Eᴴ D̂⁻¹ Q_E = T_Dᴴ T_D,   T̂ = T_D T_E,   Ŝ = T̂₂₂ W T̂₂₂ᴴ,   W = R̃ C R̃ᴴ
                       z₁ = −T̂₁₁⁻ᴴ (φ′ + F′ᴴ D̂⁻¹ b)
                       (I + Ŝ) z₂ = −T̂₂₂ (W (U′ᴴ D̂⁻¹ b + T̂₁₂ᴴ z₁) + f),   f = R̃ C β̃
                       x = D̂⁻¹ (b + Q_E T_D⁻¹ z)
```

- The equalities' unit columns $\mathbf{F}'$ come first in the basis's order, as the package puts them. An equality prescribes the leading coordinates $\mathbf{z}_1$, and the small system is that of the columns' block with one more term on its right-hand side.
- $\mathbf{Q}_E\mathbf{T}_E = [\mathbf{F}'\ \mathbf{U}']$ holds for any $\mathbf{T}_E$, so the basis's factor decides only how well $\mathbf{N}$ is conditioned, never whether the solve is right. Read off the basis, $\|\mathbf{Q}_E^{\dagger}\mathbf{Q}_E - \mathbf{I}\|$ is $10^{-14}$ to $3\times 10^{-13}$ and $\kappa(\mathbf{T}_E)$ 20 to 260 on the programs measured. A second Gram matrix when the factor is made (`passes = 2`) brings the first to $10^{-15}$ and changes no error.
- $\mathbf{N}$ is what the two pieces say of each other: the held factor in the point's inner product. Its Cholesky factorization is the second pass of a Cholesky QR whose first pass the basis made. $\hat{\mathbf{Q}} = \hat{\mathbf{D}}^{-1/2}\mathbf{Q}_E\mathbf{T}_D^{-1}$ is never formed.
- The two triangular factors act on the wide quantities one after the other, so that their product is not rounded.
- A group that the package folds nothing of has no basis object. Its columns are all apart, and the same factorization of its Gram matrix, the equalities' first and then the stiffest, takes them all (`_takeApart`, as `_allApart` runs it).
- Several groups are stacked into one before the basis (`asOneGroup`), so that there is one basis across them, beside all the equalities as one.
- Held: `Held` keeps the package's `Dict` of `_HeldBasis`, the factor and the last point. The factor serves while the package returns the same array of unit columns, which it does while its held basis serves; held bases are dropped when the equalities change.

## Where a spread diagonal costs the factor

`anatomy.jl` solves each program with one piece at a time made exact: $\mathbf{Q}$ exact and rounded once, the small system and the assembly exact, $\mathbf{Q}^{\dagger}\mathbf{Q}$ exact, the final sum exact. Under a diagonal spread downward the error stays at 0.6 to 2.5 times $\varepsilon\cdot\max_i|b_i/d_i| \,/\, \max_i|x_i|$ in every variant (to $1.6\times 10^{5}\varepsilon$ at 16 decades). The loss is in the form, not in a piece: a large $b_i/d_i$ meets a correction formed from a factor right to $\varepsilon$, and their sum is small. A spread upward costs little, because nothing large is divided by a small entry.

## The guard

With $\hat{\mathbf{A}} = \hat{\mathbf{D}} + \mathbf{U}'\mathbf{W}\mathbf{U}'^{\dagger}$ on the equalities' subspace, $\tilde{\mathbf{x}}_i = \mathbf{q}_{E,i}/\sqrt{\hat d_i}$ and $\mathbf{v}_i = \mathbf{T}_D^{-\dagger}\tilde{\mathbf{x}}_i$, the row of $\hat{\mathbf{Q}}$:

```
1/ρᵢ = d̂ᵢ (Â⁻¹)ᵢᵢ = 1 − vᵢᴴ P vᵢ = (1 − ‖vᵢ‖²) + vᵢ,loᴴ (I + Ŝ)⁻¹ vᵢ,lo,   P = diag(I, (I + Ŝ)⁻¹Ŝ),   ρᵢ = 1 + sᵢ/d̂ᵢ
```

where $s_i$ is what the columns hold row $i$ by beside its entry. $|\rho_i|$ is what dividing the row by $d_i$ amplifies of a rounding. The two terms are what the other rows leave of the row (one less its leverage at the point) and what the cores leave soft.

**The reading.** A row whose leverage in the held factor times $\|\mathbf{H}\|$, $\mathbf{H} = \mathbf{T}_D^{-1}\mathbf{P}\mathbf{T}_D^{-\dagger}$, is at most half its entry is amplified by two at the most: one comparison a row. The others are few and are read by the formula above (`leftOf`): a triangular solve of a vector no longer than one. The first version read $\tilde{\mathbf{x}}_i^{\dagger}\mathbf{H}\tilde{\mathbf{x}}_i$ with $\mathbf{H}$ formed, whose entries are right to $\varepsilon\|\mathbf{T}_D^{-1}\|^2$ and no better, which the row's $1/\hat d_i$ multiplies: for an entry $10^{-15}$ of its row's hold it read amplifications of 25, $-1757$ and $1.5\times 10^{7}$ in three successive factorizations where the exact ones were $5\times 10^{14}$, $2\times 10^{13}$ and $2\times 10^{10}$, and left the row amplified by 1600 ($325\varepsilon$ in $\mathbf{x}$). Read through the row of the point's factor, a row's own reading is right to a few $k\varepsilon$ of one however far the entry is below its hold; the readings of rows held by more than $10^{6}$ times their entries were within $10^{-4}$ of the exact ones in every program.

**Rows raised.** A row with $|\rho_i| > \tau$ (16) has its entry raised: to $s_i$ where the hold is positive, at which it is amplified by two, and to half of $|s_i|$ where cores of negative sign hold it. (Raised to all of a negative hold, the entry cancels it and the raised system is singular along the row.) Then $\mathbf{A} = \hat{\mathbf{A}} - \mathbf{E}_S\boldsymbol{\Delta}\mathbf{E}_S^{\top}$ is solved by the rows' own small system, in the wide type:

```
K y = x⁰_S,   K = diag(dᵢ/(d̂ᵢδᵢ)) − G_Sᴴ M_S,   x = x⁰ + D̂⁻¹ (E_S y + Q_E M_S y),   x_S = Δ⁻¹ y
```

$\mathbf{K}$ is $\boldsymbol{\Delta}^{-1} - (\hat{\mathbf{A}}^{-1})_{SS}$ with its two cancelling terms taken together by hand. No row is removed, so the factor keeps its rank; $\hat{\mathbf{D}} \succ 0$ always, so the small system is $\mathbf{I} + \hat{\mathbf{S}}$ always and the column factor's path for negative entries is not needed.

**Entries not told from zero.** An entry $d_i \le 0$ starts at the largest entry. So does an entry whose row's term in the Gram matrix, $\|\mathbf{q}_{E,i}\|^2/d_i$, would leave the sum of all the others' below its rounding (`drowning`: before anything is factored), and one whose reading is within $8k\varepsilon$ of zero (`unread`: after one factorization). At the largest entry the columns hold a row by $\ell/(1-\ell)$ of it at the most, $\ell$ its leverage in the held factor (cores of one sign), so the row is within the bound there where $\ell \le 1 - 1/\tau$; a row of more leverage is raised by the most a reading raises.

**The sweeps.** Raising one row changes what holds the others. Which rows, and to what, is settled from the first factorization's small matrices and no Gram matrix (`sweptRaise`): in the rows' own scale the inverse after a raise of the rows $S$ is $\hat{\mathbf{G}} - \hat{\mathbf{G}}_{:,S}(\boldsymbol{\Gamma}^{-1} + \hat{\mathbf{G}}_{SS})^{-1}\hat{\mathbf{G}}_{S,:}$, with $\hat{\mathbf{G}}$'s columns of the raised rows taken through their rows of the point's factor. A point takes one Gram matrix where no row is raised, two as a rule where rows are, and three at the most on everything measured (four is the limit).

Two things that were tried and are not kept: rows taken out of the factor (`rowsStudy.jl`: in two words a stiff core and a tiny $\mathbf{D}_S$ are summed and up to $2.5\times 10^{11}\varepsilon$ is lost), and $\kappa(\mathbf{N})$ as the guard (it reaches $10^{10}$ with errors of a few $\varepsilon$).

## Rounds on the errors in factored form

The errors of a solution are split exactly, $\mathbf{b} - \mathbf{A}\mathbf{x} = \boldsymbol{\rho}_0 + \mathbf{F}'\boldsymbol{\sigma}_F + \mathbf{U}'\boldsymbol{\sigma}_U$: $\boldsymbol{\rho}_0$ over the rows, small, formed in the wide type and rounded once, and $\boldsymbol{\sigma}_U$ the stiff columns' forces, which enter the small system in the wide type. Multiplied out over the rows and rounded there, the stiff part rounds the weak rows' errors away, and under a spread downward the rounds on such errors are refused (`residual = :given`).

A round takes the errors of the form on the basis first (`factoredErrors`: the forces are $\mathbf{W}\mathbf{a} + \mathbf{f}$ with $\mathbf{a} = \mathbf{U}'^{\dagger}\mathbf{x}$ in the wide type, never multiplied out), and then those of the quadratic as stored (`storedErrors`: the package's `_refinedErrors`, split the same way). The form is the stored quadratic to the rounding of its columns' representation, which a quadratic near a wall multiplies: with the form's errors alone, 5 of the 1085 points stayed above $\varepsilon$ (the worst at 7.5). The stored errors alone stall on two programs of 256 rows over sixteen decades, where the wide type's own rounding of the stiff terms covers the weak rows': there the second step does not contract and is not kept. The dense solve and the span's part take no rounds.

## The dense solve on the equalities' subspace

Where the columns span half the rows or more the factored form has nothing to gain (every row is raised), and neither has it on a quadratic of a few dozen rows. There $\mathbf{x} = \mathbf{x}_0 + \mathbf{N}\mathbf{y}$ with $\mathbf{N}$ an orthonormal basis of the equalities' complement, $\mathbf{N}^{\dagger}\mathbf{A}\mathbf{N}$ formed from the quadratic as stored and factored by LU, all in the wide type, and $\mathbf{x}$ rounded once (`reducedPoint`). $\mathbf{N}$ is made by Householder's reflections in the wide type: made in the working precision it tilts the subspace by $\varepsilon$, which a stiff column near an equality's multiplies ($45\varepsilon$ on one program, 0.17 after). It is taken for up to 64 free rows, and up to 256 where the columns span half of them or more than half the rows would be raised; not where the matrix's condition number exceeds $\varepsilon/(64\,\varepsilon_w)$, about $7\times 10^{13}$, beyond which the wide type's own rounding shows (stiff families and a wall at once, or a diagonal over many decades): the factored form is the solve there.

## The wall's span

The span is eliminated as the package eliminates it (developer notes §6), by the package's own parts: `_wallSpan` for its basis $\mathbf{Z}$, `_heldToSpan` for the quadratic held to its complement ($\mathbf{Z}$'s columns as equalities, whose solve is the one above), `_wallSchur` and `_wallRefined` for the span's fields on the complement, and `_wallVectors` for the Schur complement diagonalized in the extended precision: $\mathbf{A}^{-1} = \mathbf{B}^{+} + \mathbf{V}\boldsymbol{\Theta}^{-1}\mathbf{V}^{\dagger}$.

$\mathbf{V}$, $\boldsymbol{\Theta}$ and the span's coefficients stay in the extended precision, and a caller's columns are measured along $\mathbf{V}$ there too. The package measures them in the working precision (`_spanMeasure`), where a column nearly orthogonal to the span has its measure to $\varepsilon$ of its own length, which $\boldsymbol{\Theta}^{-1}$ multiplies (*Inside dual solves*, below).

## The count and its certificate

The count is $i_-(\mathbf{A}) = i_-(\mathbf{I} + \hat{\mathbf{S}}) + i_-(\mathbf{K})$ (Haynsworth), with the span's negative values of $\boldsymbol{\Theta}$ where there is one. `count = :certified` certifies it: with the rows raised as columns of their own, $\mathbf{A} = \hat{\mathbf{D}} + [\mathbf{U}'\ \mathbf{E}_S]\operatorname{diag}(\mathbf{W}, -\boldsymbol{\Delta})[\mathbf{U}'\ \mathbf{E}_S]^{\dagger}$, and the inertia is that of a small matrix formed in the wide type, to within $\psi/(1-\psi)$ for the factor's departure from orthonormal and the bounds of its formation entry by entry (`_countWithin`). $\psi$ is bounded entry by entry from the roundings of the triangular solve, the Gram matrix and its Cholesky factorization, without a product over the rows in the wide type. Where the rows raised and the columns outnumber the rows that certificate has no factor to stand on, and for up to 256 free rows the quadratic formed densely in the wide type is certified instead, whatever its condition number.

## What it shows

Errors of $\mathbf{x}$ in $\varepsilon$ against BigFloat solutions (320 bits) of the quadratics as stored: median, 90th percentile, worst. Float64, one thread. "Factored" is the factored form held to (`dense = false`); "one round" adds one round to it; "as it chooses" is the default path with one round. The package's `solve` refines once by default.

| | programs | factored, no rounds | factored, one round | as it chooses, one round | `columnSolve` (its rounds) | the package's `solve` |
|---|---|---|---|---|---|---|
| flat diagonal, `grown` families | 24 | 1.3, 2.4, 3.9 | 0.22, 0.27, 0.46 | 0.22, 0.27, 0.46 | 0.24, 1.7, 2.6 | 2.7, 28, 33 |
| the notes' nine lines, flat | 90 | 1.9, 3.9, 8.4 | 0.21, 0.25, 0.33 | 0.21, 0.25, 0.33 | 0.26, 2.8, 7.6 | 6.2, 103, 1240 |
| diagonal spread down, 4 to 16 decades | 64 | 4.1, 8.8, 21 | 0.20, 0.25, 0.30 | 0.20, 0.25, 0.30 | declines 35; else 18, 339, 4860 | 7.4, 122, 2620 |
| diagonal spread up, 8 and 16 decades | 40 | 4.1, 14, 43 | 0.21, 0.28, 0.32 | 0.21, 0.28, 0.32 | declines 27; else 0.22, 0.32, 0.40 | 9.2, 41, 111 |
| entries of the diagonal zero, negative or tiny | 40 | 1.6, 7.8, 12 | 0.22, 0.29, 0.35 | 0.22, 0.29, 0.35 | declines 31; else 1.4, $3\times 10^{5}$, $3\times 10^{5}$ | 4.5, 87, 247 |
| the same with cores of both signs | 40 | 1.8, 4.0, 12 | 0.20, 0.27, 0.37 | 0.20, 0.26, 0.37 | declines 26; else 0.23, 2.5, $1.5\times 10^{6}$ | 3.7, 84, 854 |
| points of dual solves, 12 and 20 variables | 1085 | 0.81, 2.3, 181 | 0.21, 0.30, 0.57 | 0.21, 0.27, 0.43 | 0.21, 0.35, 0.59 | 0.84, 8.6, $1.4\times 10^{4}$ |
| the same points, the wall's span named | 1085 | 1.0, 6.3, 394 | 0.30, 0.43, 0.88 | | | 0.85, 4.1, $1.0\times 10^{4}$ |

- *The path it chooses:* the dense solve at 1057 of the 1085 points and 46 of the 298 programs, the factored form at the others (every program spread downward: their condition numbers are beyond the dense solve's).
- *The counts.* The count of negative eigenvalues equals the exact one in all 298 programs (up to 22 negative eigenvalues) and at all 1085 points. Certified, it is right in 293 programs and at every point, and never wrong; five programs spread over sixteen decades have no certificate (their least eigenvalue is within the wide matrix's own rounding).
- *The guard against exact amplifications* (`deviceTests` record `guard-readings-exact.tsv`: every factorization of every program, with $\hat d_i(\hat{\mathbf{A}}^{-1})_{ii}$ in BigFloat): at the last factorization the largest exact amplification is 15.9, no reading passed a row amplified by more than twice the bound, and the factorizations were 1 (162 programs), 2 (133) or 3 (3).
- *Rows raised:* none on flat programs but where the basis has as many columns as rows; a median of 3 to 4 and at most 34 under a spread; at the points 0 to 2 (the entries that are not positive).
- *The tail at the points without rounds is the problems' own.* 28 of 1085 points are above $10\varepsilon$ and 2 above 100 (the package's `solve`: 99 and 23). At the five worst, one unit in the last place of the stored diagonal moves the exact solution by 9 to $66\varepsilon$, and of the stored columns by 300 to $49\,000\varepsilon$. The guard reads nothing there (amplification 1 to 1.5): it is conditioning near the wall, which the span or a round answers.
- *The span named at every point* (the eigenvector of the least eigenvalue, which is $3\times 10^{-5}$ at the median and 0.2 at the most). Without rounds the factored form is the worse for it: 91 points above $10\varepsilon$ against 28 without the span, where the package's solve gains from it (47 against 99). With one round every point is under $0.9\varepsilon$. Why the span costs the factored form accuracy before its round was not looked into.
- *A complex field* (six columns under a Hermitian core of stiffnesses 1 to $10^{10}$, of both signs, with an entry of the diagonal at $10^{-10}$, $10^{-300}$ or negative): 0.6 to $7.7\varepsilon$ without rounds, at most 0.26 with one, the counts right and certified. In `tests.jl`; no table.

## What it costs

TIMINGS

## Inside dual solves

DUAL

## What is open

- **Couplings, offset parts, rule parts, mixed fields and devices** are declined, as in the column factor. In the dual solves' hook a slot with a projector of its own (`_slotProjector`) is declined too, though equalities are solved here; none occurred in the 72 dual solves.
- **With a wall the bases are not held.** The span's columns stand beside the basis as equalities and change with every solve, so the basis and the factor are made again. The basis of the families' columns alone could be held, and the span's columns joined behind it, as the package's basis joins a written column behind the held ones.
- **The certificate** has none for five programs spread over sixteen decades, none beyond 256 free rows where the rows raised and the columns outnumber the rows, and the span's values are not certified beyond their signs (the package's `_wallCount` is).
- **The wide core.** `wideCore` copies the first half of `_decomposedForm` and sums its term sizes in the wide type. By the entries that are not zero (`coreByEntries`) it is 2 to 2.5 times faster; in a dual solve the core is linear in the multipliers, so the families' wide cores on the basis could be formed with the basis and only added at a point.
- **A written column** makes the package's basis join it behind the held columns, whose part of `L` stays. The factor is made again whole here; only the new columns need the triangular solve.
- **The rounds' cost.** A round is two residuals of each kind, each a few products over the rows in the wide type. One residual would do where the first correction is known to contract.
- **A row with a tiny entry that the cores leave soft** makes $\kappa(\mathbf{N})$ large without being amplified. Four such programs ($\kappa(\mathbf{N})$ of $10^{9}$ and $10^{12}$) solved to under $\varepsilon$; no bound says they must.

## For the restructure

What a version in the package would touch, read at `1a84d80`:

- `_ColumnBasis.L` and `order` become part of what the solve reads, not only of what the basis's passes read. `_withoutEqualities` drops them, and a group with nothing folded has none: the factor wants them for every group.
- The held basis's array of unit columns keeps its identity from point to point while the basis serves: that identity is how the factor knows that it still serves.
- `_decomposedForm` split in two, $\mathbf{W}$ and $\mathbf{f}$ in the extended type before `_completedSquare` rounds them (the column factor's notes ask the same).
- The direct method's seam is `_directSetup(method, q, workspace, plan; …)` (src/solve/direct/solve.jl), which calls `_shifted`, `_partition` and `_borderedSystem` itself; the wall takes of the inner setup only `_setupSolve!`, `_splitSolve!` and `systems`. A setup of this kind needs its own system type with those methods, `_isResolved` and `_inertiaCount`.
- The wall's parts take any solver of the complement (`_wallRefined` with a closure): they were reused here whole.
- The small set (`smallDiagonal`, `smallPivot`) and the raised rows answer the same question. The guard here reads what a row is held by at the point, where the small set reads the entry alone, or its pivot test the columns' magnitudes.
- `_spanMeasure` in the working precision (*Inside dual solves*).

What it reads of the package: the basis (`_groupBasis!`, `_HeldBasis`, `_heldFor`, `_basisParts`, `_equalitiesBeside`, `_equalityColumns`, `_unitColumns`, `_unitScales`, `_onUnitColumns`, `_gramNorms`, `_columnScales`, `_columnWeights`, `_stiffnesses`, `_takeApart`, `_changedColumns`, `_evenColumns`, `_leftRounding`, `_LEFT_TO`); the wall (`_wallSpan`, `_heldToSpan`, `_wallSchur`, `_wallRefined`, `_wallVectors`, `_stationaryMeasure`, `_offSpan!`, `_extended`, `normBound`); and `extendedType`, `_addTimes!`, `_addTwiceTimes!`, `_refinedErrors`, `_countWithin`, `_isCertain`, `hermitianInertia`, `_supportRows`.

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
