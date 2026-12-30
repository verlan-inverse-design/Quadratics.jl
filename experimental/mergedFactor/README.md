# The columns' basis and the column factor as one construction

A prototype. Nothing in the package loads this folder, and CI does not run its tests. It continues `experimental/columnFactor/` (kept there as a studied option), and reads the package at `1a84d80` (main, 2026-12-29).

**The questions** (Sean, 2026-12-29). Two things keep the column factor out of the package: it is slow (about twice the time of a dual solve), and where the diagonal spreads over decades it lets in large errors that only its rounds of refinement were seen to hold down. Is the proper guard already there, in a comparison of the basis with the factor? Is the cost that of making the factor as a second step after the basis? Can the two be one construction?

**The answers.**

1. *The basis is a factorization already.* The package takes a group's columns by a Cholesky factorization of their unit Gram matrix with the pivots chosen (`_takeFarthest`, `_takeApart`), and keeps the factor (`_ColumnBasis.L`, with `order`). That factor is the first pass of the column factor's Cholesky QR. Read off the basis, it gives the orthonormal factor of the basis's columns by one triangular solve over the rows and no Gram matrix beyond the basis's own, and it is held from point to point by what holds the basis (`_HeldBasis`). A point then costs one Gram matrix over the rows, where the column factor took two and made the basis again.
2. *The loss has a law, and the guard is the comparison.* With a working-precision factor the form $\mathbf{x} = \mathbf{D}^{-1}\mathbf{b} + \text{correction}$ loses $\varepsilon$ times what that sum cancels, whichever of its pieces is made exact. What a row can cancel is $`1/|d_i(\mathbf{A}^{-1})_{ii}|`$: the row of the held factor, brought into the point's factor, against the point's small system. Rows above a bound (16) have their $d_i$ raised and are put right by a small system of their own. Nothing is declined for its diagonal. Checked against exact amplifications, no row of 298 programs is left beyond the bound.
3. *It is a whole solve.* Equalities; the wall's span, eliminated by the package's own parts, beside blocks that nothing joins each part's own piece of it, and with rule parts around the rule's point; rounds of refinement that hold under a spread, near a wall and beside equalities; a dense solve in the wide type for the quadratics that the factored form does not suit; the count of negative eigenvalues, with a certificate; the diagonal in parts with centres, pointwise couplings, mixed real and complex fields, quadratics without a factor group, and rule parts, as a border of the package's own solve of the rule block: on one field or mixed, and beside equalities, which the package's direct solve refuses. It declines what that solve refuses of rule parts (a rule over variable fields, couplings that do not compose), and a quadratic without a positive entry in its diagonal beyond 256 free rows.
4. *What it shows.* With one round every one of 298 programs is within $0.46\varepsilon$ of its exact solution and every one of 1085 points of dual solves within $0.57\varepsilon$; the count is right in all of them.
5. *What it costs.* Made at the call, the time of `solve(q)` (0.96 to 0.99 times at the notes' three sizes, where `columnSolve` takes 1.15 to 1.21); at a point whose basis is held, 0.5 to 1.2 times the package's own held point; inside dual solves, a fifth to a third of the seconds of the package's slot solves. A round of refinement costs 2.2 to 3.1 times a held point (1.16 to 1.23 times `solve(q)` made at the call), and the certificate up to the time of the solve. Offset parts, couplings, a complex field, mixed fields, groups on separate blocks and rule parts each cost about what `solve(q)` costs (0.85 to 1.4 times). With a wall's span named it costs 0.5 to 1.25 times the package's solve with that span.
6. *On a device* the same code runs where the quadratic's arrays are (CuArrays, and JLArrays for the tests): the columns, their factor, the guard's vectors and the rounds' products in the wide type stay over the rows, and everything of the columns' order is on the host. On an RTX 3090 Ti in Float64 it takes 0.80 to 0.91 times the package's solve there made at the call and 0.52 to 0.78 times its held point, neither with a count, and about the package's time with its certificate or a round of refinement included (0.84 to 1.57 times). In Float32 it solves in 48 to 158 ms what takes the package 63 ms to 2.2 s without its count, though its certificate does not hold there at a million rows.

| file | what it holds |
|---|---|
| `mergedFactor.jl` | the module `MergedFactor`: `mergedSolve`, and its parts `pointOf`, `components`, `splitPoint`, `formOf`, `columnSets`, `setupOf`, `coreOf`, `pointFactor`, `reducedPoint`, `wallPoint`, `rulePoint`, `ruleWallPoint`, `solveAt`, `certifiedCount`, `Held` |
| `tests.jl` | its tests, run by hand (1345; Julia 1.13 and 1.10) |
| `devices.jl` | its tests on a device: JLArrays (Julia 1.13 and 1.10), and CuArrays with `QUADRATICS_CUDA=true` (147 on each) |
| `accuracy.jl`, `points.jl` | errors against exact solutions: three sets of programs, and the quadratics dumped at every outer step of dual solves |
| `cost.jl` | times beside the package's solve and `columnSolve`, at the notes' sizes and at the dual solves' points |
| `dualSolves.jl` | the earlier study's hook into the playground's dual solves, with the merged solve timed beside the package's slot solves |
| `packageExamples.jl` | the package's own test helpers and examples, loaded as its runner loads them (rule quadratics of every shape, the photonic shape on mixed fields, the dense references) |
| `ruleExamples.jl`, `wallExamples.jl` | the merged solve with rule parts on those examples against their references; and near a wall, with the wall's span named and without it, rule parts and equalities beside |
| `costParts.jl` | what the parts beyond a diagonal and groups cost beside `solve(q)`, and what a wall's span costs beside the package's solve with it |
| `deviceCost.jl`, `deviceKernels.jl` | on a device: times beside the package's solve there, the launches and transfers of a solve, and the ways a device has to each pass over the rows |
| `guardReadings.jl`, `certifiedCounts.jl`, `crossover.jl`, `spanColumns.jl` | the guard's readings beside exact ones, the certified counts beside exact ones, where the dense solve is the faster, and solves of a caller's columns with a span against exact ones |
| `anatomy.jl`, `rowsStudy.jl`, `raisedStudy.jl`, `heldStudy.jl` | the steps that led here (where the loss comes from, rows taken out, rows raised, the factor held), as they ran at `55db29c`; not run since |

`experimental/columnFactor/columnSolve.jl` changed in seven places, with none of its results: `reducedForm` takes the package's held bases and returns the basis, the equalities' columns and offsets with the form; the rounds' loop stands alone (`refinedRounds`); `refine` takes the size to converge to; the host's unit columns are not copied; `reducedForm` leaves the columns where the quadratic's arrays are when asked (`host = false`); and `rightSolve` on a device is the substitution by blocks of columns (*On a device*). Its 209 tests pass (Julia 1.13 and 1.10).

## How the basis and the factor worked together

`columnSolve` asks the package for each group's basis (`reducedForm` → `_groupBasis!`): unit columns $\mathbf{U}'$ and coefficients $\tilde{\mathbf{R}}$ in two words, $\mathbf{U} = \mathbf{U}'\tilde{\mathbf{R}}$. It then scales the rows, $\mathbf{X} = |\mathbf{D}|^{-1/2}\mathbf{U}'$, and factors $\mathbf{X} = \mathbf{Q}\hat{\mathbf{T}}$ by Cholesky QR twice: two Gram matrices and two recombinations over the rows, at every solve, after a basis that is made again at every solve too. The basis's own Cholesky factor is not read, the factor is not held, and the two pieces are not compared: the guard is the diagonal's spread ($`|d_i| \le \sqrt{\varepsilon}\,d_{\max}`$ declines), which neither sees the loss where it occurs nor passes the programs that are safe.

## The merged construction

```
once, with the basis   [F′ U′] = Q_E T_E,   T_E = Lᴴ · (the columns' norms),   U = U′R̃
at a point             N = Q_Eᴴ D̂⁻¹ Q_E = T_Dᴴ T_D,   T̂ = T_D T_E,   Ŝ = T̂₂₂ W T̂₂₂ᴴ,   W = R̃ C R̃ᴴ
                       z₁ = −T̂₁₁⁻ᴴ (φ′ + F′ᴴ D̂⁻¹ b)
                       (I + Ŝ) z₂ = −T̂₂₂ (W (U′ᴴ D̂⁻¹ b + T̂₁₂ᴴ z₁) + f),   f = R̃ C β̃
                       x = D̂⁻¹ (b + Q_E T_D⁻¹ z)
```

- The equalities' unit columns $\mathbf{F}'$ come first in the basis's order, as the package puts them. An equality prescribes the leading coordinates $`\mathbf{z}_1`$, and the small system is that of the columns' block with one more term on its right-hand side.
- $`\mathbf{Q}_E\mathbf{T}_E = [\mathbf{F}'\ \mathbf{U}']`$ holds for any $`\mathbf{T}_E`$, so the basis's factor decides only how well $\mathbf{N}$ is conditioned, never whether the solve is right. Read off the basis, $`\|\mathbf{Q}_E^{\dagger}\mathbf{Q}_E - \mathbf{I}\|`$ is $10^{-14}$ to $3\times 10^{-13}$ and $`\kappa(\mathbf{T}_E)`$ 20 to 260 on the programs measured. A second Gram matrix when the factor is made (`passes = 2`) brings the first to $10^{-15}$ and changes no error.
- $\mathbf{N}$ is what the two pieces say of each other: the held factor in the point's inner product. Its Cholesky factorization is the second pass of a Cholesky QR whose first pass the basis made. $`\hat{\mathbf{Q}} = \hat{\mathbf{D}}^{-1/2}\mathbf{Q}_E\mathbf{T}_D^{-1}`$ is never formed.
- The two triangular factors act on the wide quantities one after the other, so that their product is not rounded.
- A group that the package folds nothing of has no basis object. Its columns are all apart, and the same factorization of its Gram matrix, the equalities' first and then the stiffest, takes them all (`_takeApart`, as `_allApart` runs it).
- Several groups are stacked into one before the basis (`asOneGroup`), so that there is one basis across them, beside all the equalities as one.
- Held: `Held` keeps the package's `Dict` of `_HeldBasis`, the factor and the last point. The factor serves while the package returns the same array of unit columns, which it does while its held basis serves; held bases are dropped when the equalities change.

## Where a spread diagonal costs the factor

`anatomy.jl` solves each program with one piece at a time made exact: $\mathbf{Q}$ exact and rounded once, the small system and the assembly exact, $\mathbf{Q}^{\dagger}\mathbf{Q}$ exact, the final sum exact. Under a diagonal spread downward the error stays at 0.6 to 2.5 times $`\varepsilon\cdot\max_i|b_i/d_i| \,/\, \max_i|x_i|`$ in every variant (to $1.6\times 10^{5}\varepsilon$ at 16 decades). The loss is in the form, not in a piece: a large $b_i/d_i$ meets a correction formed from a factor right to $\varepsilon$, and their sum is small. A spread upward costs little, because nothing large is divided by a small entry.

## The guard

With $\hat{\mathbf{A}} = \hat{\mathbf{D}} + \mathbf{U}'\mathbf{W}\mathbf{U}'^{\dagger}$ on the equalities' subspace, $`\tilde{\mathbf{x}}_i = \mathbf{q}_{E,i}/\sqrt{\hat d_i}`$ and $`\mathbf{v}_i = \mathbf{T}_D^{-\dagger}\tilde{\mathbf{x}}_i`$, the row of $\hat{\mathbf{Q}}$:

```
1/ρᵢ = d̂ᵢ (Â⁻¹)ᵢᵢ = 1 − vᵢᴴ P vᵢ = (1 − ‖vᵢ‖²) + vᵢ,loᴴ (I + Ŝ)⁻¹ vᵢ,lo,   P = diag(I, (I + Ŝ)⁻¹Ŝ),   ρᵢ = 1 + sᵢ/d̂ᵢ
```

where $s_i$ is what the columns hold row $i$ by beside its entry. $|\rho_i|$ is what dividing the row by $d_i$ amplifies of a rounding. The two terms are what the other rows leave of the row (one less its leverage at the point) and what the cores leave soft.

**The reading.** A row whose leverage in the held factor times $`\|\mathbf{H}\|`$, $`\mathbf{H} = \mathbf{T}_D^{-1}\mathbf{P}\mathbf{T}_D^{-\dagger}`$, is at most half its entry is amplified by two at the most: one comparison a row. The others are few and are read by the formula above (`leftOf`): a triangular solve of a vector no longer than one. The first version read $`\tilde{\mathbf{x}}_i^{\dagger}\mathbf{H}\tilde{\mathbf{x}}_i`$ with $\mathbf{H}$ formed, whose entries are right to $`\varepsilon\|\mathbf{T}_D^{-1}\|^2`$ and no better, which the row's $1/\hat d_i$ multiplies: for an entry $10^{-15}$ of its row's hold it read amplifications of 25, $-1757$ and $1.5\times 10^{7}$ in three successive factorizations where the exact ones were $5\times 10^{14}$, $2\times 10^{13}$ and $2\times 10^{10}$, and left the row amplified by 1600 ($325\varepsilon$ in $\mathbf{x}$). Read through the row of the point's factor, a row's own reading is right to a few $k\varepsilon$ of one however far the entry is below its hold; the readings of rows held by more than $10^{6}$ times their entries were within $10^{-4}$ of the exact ones in every program.

**Rows raised.** A row with $`|\rho_i| > \tau`$ (16) has its entry raised: to $s_i$ where the hold is positive, at which it is amplified by two, and to half of $|s_i|$ where cores of negative sign hold it. (Raised to all of a negative hold, the entry cancels it and the raised system is singular along the row.) Then $`\mathbf{A} = \hat{\mathbf{A}} - \mathbf{E}_S\boldsymbol{\Delta}\mathbf{E}_S^{\top}`$ is solved by the rows' own small system, in the wide type:

```
K y = x⁰_S,   K = diag(dᵢ/(d̂ᵢδᵢ)) − G_Sᴴ M_S,   x = x⁰ + D̂⁻¹ (E_S y + Q_E M_S y),   x_S = Δ⁻¹ y
```

$\mathbf{K}$ is $`\boldsymbol{\Delta}^{-1} - (\hat{\mathbf{A}}^{-1})_{SS}`$ with its two cancelling terms taken together by hand. No row is removed, so the factor keeps its rank; $\hat{\mathbf{D}} \succ 0$ always, so the small system is $\mathbf{I} + \hat{\mathbf{S}}$ always and the column factor's path for negative entries is not needed.

**Entries not told from zero.** An entry $d_i \le 0$ starts at the largest entry. So does an entry whose row's term in the Gram matrix, $`\|\mathbf{q}_{E,i}\|^2/d_i`$, would leave the sum of all the others' below its rounding (`drowning`: before anything is factored), and one whose reading is within $8k\varepsilon$ of zero (`unread`: after one factorization). At the largest entry the columns hold a row by $\ell/(1-\ell)$ of it at the most, $\ell$ its leverage in the held factor (cores of one sign), so the row is within the bound there where $\ell \le 1 - 1/\tau$; a row of more leverage is raised by the most a reading raises.

**The sweeps.** Raising one row changes what holds the others. Which rows, and to what, is settled from the first factorization's small matrices and no Gram matrix (`sweptRaise`): in the rows' own scale the inverse after a raise of the rows $S$ is $`\hat{\mathbf{G}} - \hat{\mathbf{G}}_{:,S}(\boldsymbol{\Gamma}^{-1} + \hat{\mathbf{G}}_{SS})^{-1}\hat{\mathbf{G}}_{S,:}`$, with $\hat{\mathbf{G}}$'s columns of the raised rows taken through their rows of the point's factor. A point takes one Gram matrix where no row is raised, two as a rule where rows are, and three at the most on everything measured (four is the limit).

Two things that were tried and are not kept: rows taken out of the factor (`rowsStudy.jl`: in two words a stiff core and a tiny $`\mathbf{D}_S`$ are summed and up to $2.5\times 10^{11}\varepsilon$ is lost), and $\kappa(\mathbf{N})$ as the guard (it reaches $10^{10}$ with errors of a few $\varepsilon$).

## Rounds on the errors in factored form

The errors of a solution are split exactly, $`\mathbf{b} - \mathbf{A}\mathbf{x} = \boldsymbol{\rho}_0 + \mathbf{F}'\boldsymbol{\sigma}_F + \mathbf{U}'\boldsymbol{\sigma}_U`$: $`\boldsymbol{\rho}_0`$ over the rows, small, formed in the wide type and rounded once, and $`\boldsymbol{\sigma}_U`$ the stiff columns' forces, which enter the small system in the wide type. Multiplied out over the rows and rounded there, the stiff part rounds the weak rows' errors away, and under a spread downward the rounds on such errors are refused (`residual = :given`).

A round takes the errors of the form on the basis first (`factoredErrors`: the forces are $\mathbf{W}\mathbf{a} + \mathbf{f}$ with $\mathbf{a} = \mathbf{U}'^{\dagger}\mathbf{x}$ in the wide type, never multiplied out), and then those of the quadratic as stored (`storedErrors`: the package's `_refinedErrors`, split the same way). The form is the stored quadratic to the rounding of its columns' representation, which a quadratic near a wall multiplies: with the form's errors alone, 5 of the 1085 points stayed above $\varepsilon$ (the worst at 7.5). The stored errors alone stall on two programs of 256 rows over sixteen decades, where the wide type's own rounding of the stiff terms covers the weak rows': there the second step does not contract and is not kept. The dense solve and the span's part take no rounds.

**Beside equalities the stored quadratic's errors are taken on the equalities' set.** A solution rounded to the working precision leaves $`S = \{\mathbf{x} : \mathbf{F}^{\dagger}\mathbf{x} + \boldsymbol{\varphi} = \mathbf{0}\}`$ by $\varepsilon$ of its length. Its errors for the quadratic as stored then hold what the equalities' multipliers and the stiff cores make of that, and near a wall, where the solution is long, the corrections stop at it: a round is not kept, because the correction after it is no smaller. So those errors are taken at the solution moved onto $S$ in the wide type, $\mathbf{x} - \mathbf{F}'\mathbf{G}^{-1}(\mathbf{F}'^{\dagger}\mathbf{x} + \boldsymbol{\varphi}')$ with $\mathbf{G} = \mathbf{F}'^{\dagger}\mathbf{F}'$ formed and factored there (`ontoSet`), and the correction is the move with the solve (*What it shows*, near a wall).

## The dense solve on the equalities' subspace

Where nearly every row would be raised (as many columns as rows) the factored form has nothing to gain: the correction is a dense system of the rows in the wide type. There $`\mathbf{x} = \mathbf{x}_0 + \mathbf{N}\mathbf{y}`$ with $\mathbf{N}$ an orthonormal basis of the equalities' complement, $\mathbf{N}^{\dagger}\mathbf{A}\mathbf{N}$ formed from the quadratic as stored and factored by LU, all in the wide type, and $\mathbf{x}$ rounded once (`reducedPoint`). $\mathbf{N}$ is made by Householder's reflections in the wide type: made in the working precision it tilts the subspace by $\varepsilon$, which a stiff column near an equality's multiplies ($45\varepsilon$ on one program, 0.17 after).

It is taken where more than half the rows would be raised, for up to 256 free rows, and before anything else for up to 16 free rows with as many stored columns (the dual solves' slots), where the columns' basis is most of a solve. Not on size alone: on seven columns it costs 1.6 times `solve(q)` at 12 rows, 12 times at 32 and 61 times at 64, where the factored form stays at 0.9 to 1.2. And not where the matrix's condition number exceeds $`\varepsilon/(64\,\varepsilon_w)`$, about $7\times 10^{13}$, beyond which the wide type's own rounding shows (stiff families and a wall at once, or a diagonal over many decades): the factored form is the solve there.

## The wall's span

The span is eliminated as the package eliminates it (developer notes §6), by the package's own parts: `_wallSpan` for its basis $\mathbf{Z}$, `_heldToSpan` for the quadratic held to its complement ($\mathbf{Z}$'s columns as equalities, whose solve is the one above), `_wallSchur` and `_wallRefined` for the span's fields on the complement, and `_wallVectors` for the Schur complement diagonalized in the extended precision: $\mathbf{A}^{-1} = \mathbf{B}^{+} + \mathbf{V}\boldsymbol{\Theta}^{-1}\mathbf{V}^{\dagger}$.

$\mathbf{V}$, $\boldsymbol{\Theta}$ and the span's coefficients stay in the extended precision, and a caller's columns are measured along $\mathbf{V}$ there too. The package measures them in the working precision (`_spanMeasure`), where a column nearly orthogonal to the span has its measure to $\varepsilon$ of its own length, which $\boldsymbol{\Theta}^{-1}$ multiplies (*Inside dual solves*, below).

**Beside blocks that nothing joins.** Blocks that no group, coupling or rule joins are quadratics of their own, $\mathbf{A}$ their matrices side by side (`components`; `splitPoint`, by the package's `retract`). Each is solved, counted and certified by itself, and held part by part. A span's columns reach every row, and as one basis beside them all the groups were one set again, on every row. But $\mathbf{A}^{-1} = \mathbf{B}^{+} + \mathbf{V}\boldsymbol{\Theta}^{-1}\mathbf{V}^{\dagger}$ holds for any span, and the span of the columns' pieces in each part has the columns' own span in it. So each part eliminates its own piece (`spanWithin`): the columns' rows there, a piece left out that holds less than $\sqrt{\varepsilon}$ of its column or that the part's equalities span, and of the rest an orthonormal basis of the independent ones (the package's `_orthonormalColumns`), at most one fewer than the part has directions. What the caller named is eliminated, at each part's cost, and a span of $K$ columns may eliminate up to $K$ directions in every part.

**With rule parts.** The package's direct method refuses a span beside rule parts, and its span parts take $\mathbf{A}$'s products in the working precision there (`_spanArithmetic`), where a stiff core's terms round at $\varepsilon$ times the core: around a rule point they left the span coupled to its complement at that size, and $\mathbf{x}$ wrong to $10^{-7}$ of its length beside a core of $10^{10}$. So beside rule parts the span's part is formed here (`ruleWallPoint`), from products that take only the rule's term in the working precision and the groups' in the wide type (`ruleStoredErrors`):

```
V = Z − B⁺(A Z),   A V = F μ + Z Θ,   Θ = Vᴴ A V,   x = x_B + V Θ⁻¹ Vᴴ (h − A x_B)
```

- $\mathbf{Z}$ is the span's basis on the directions of the quadratic's own equalities (the package's `_wallBasis`), and $\mathbf{B}^{+}$ the solves of the quadratic held to the span's complement (`_heldToSpan`), whose point is the rule's, the span's columns in its border beside the equalities'.
- $\mathbf{V}$ is kept in the wide type and corrected by $\mathbf{B}^{+}(\mathbf{A}\mathbf{V})$, what is left of its coupling to the complement, while that contracts; $\boldsymbol{\Theta}$ is diagonalized in the extended precision (`_wallVectors`). The span's coefficients at the quadratic's own right-hand side are the fluxes $`\mathbf{V}^{\dagger}(\mathbf{h} - \mathbf{A}\mathbf{x}_B)`$, read at each solve.
- *The equalities' multipliers.* $\mathbf{A}\mathbf{V}$ and $`\mathbf{h} - \mathbf{A}\mathbf{x}_B`$ both hold multipliers of the quadratic's own equalities, of the stiff cores' size, which the span must not see. $\mathbf{V}$ is moved onto the equalities' directions in the wide type (the package's `_projectorIn`): orthogonal to $\mathbf{F}$ in the working precision alone it left $`\varepsilon\|\boldsymbol{\mu}\|`$ in the fluxes, for $\boldsymbol{\Theta}^{-1}$ to multiply (230 to $1.4\times 10^{7}\varepsilon$ in $\mathbf{x}$). And the fluxes are read at $`\mathbf{x}_B`$ moved onto the equalities' set there: read at $`\mathbf{x}_B`$ as rounded, what it leaves of $\mathbf{F}^{\dagger}\mathbf{x} + \boldsymbol{\varphi}$ met $\boldsymbol{\mu}$ ($20\varepsilon$ on one quadratic, 0.26 after).
- *The rounds* are on the whole solution, the errors of the quadratic as stored at the solution on the equalities' set, solved as a column by $\mathbf{B}^{+} + \mathbf{V}\boldsymbol{\Theta}^{-1}\mathbf{V}^{\dagger}$. The package's span points refine the complement's part alone, the span's part being the extended precision's; here a caller may name a part of a wall, the held quadratic is then near a wall still, and $\mathbf{V}$ has the held solves' errors.
- *The count* is the held quadratic's with the negative values of $\boldsymbol{\Theta}$; nothing where the rule gives products alone.
- *What bounds it.* A rule's own term is formed in the working precision unless the rule multiplies in the wide type (the package's dense reference rules do): its part of $\boldsymbol{\Theta}$ is then known to $`\varepsilon\|\mathbf{R}\|`$, which is what places a wall, and the span gains nothing that this rounding does not take back.

## Groups that share no row

Groups that a block joins are one group for the basis, their equalities beside them. Groups that no block joins share no row, and a basis of all the columns over all the rows would cost the rows times the square of all the columns where each set's own costs its rows times the square of its columns, which is what the package's solve pays, each group's basis on its support. So the groups fall into sets (`columnSets`: the groups that a block joins, with the equalities that they meet), each set has its form on the package's basis and its factor on its own rows (`setQuadratic`, `oneForm`, `setsSetup`), held set by set, and the whole is one factor as before: $`\mathbf{Q}_E`$'s columns of different sets share no row, $`\mathbf{T}_E`$ is each set's on its columns with the equalities' columns of all the sets first, and $\mathbf{W}$ is the sets' cores as blocks. The point's Gram matrix is formed part by part, each over its own rows (`pointGram`); everything after it is the small matrices', as before. A coupling joins the rows of its blocks in the basis of the pointwise factorization: the sets' bases stay as they are, and the parts of the Gram matrix are those that still share no row (`partsWithin`). A group on every block makes one set. `apart = false` takes all the groups as one on every row, to compare.

Blocks that nothing joins at all, no group, coupling or rule, are taken apart before any of this (`components`, *The wall's span*): the sets here are those of one such quadratic, whose blocks couplings or a rule join while its groups still share no row. A wall's span beside such sets makes one set of them.

What the stacked basis costs is the package's passes over the rows, not the Gram matrix: at 303 columns on 4000 rows `_groupBasis!` is 186 of the 250 ms of `solve(q)`, 97 % of it `_apartBasis`, and about three quarters of it the error-free remainders by which a column is folded onto those kept (`_remainders`, `_lostTo`: the rows times the columns folded times the columns kept). The Gram matrix is 11 ms of it, 43 at 606 stacked columns, where the basis is 692.

## Offset parts, couplings, mixed fields, rule parts, and no factor group

Each goes by what the package already has for it.

- **The diagonal in parts with centres** ($`-\sum_t(\mathbf{x}-\mathbf{o}_t)^{\dagger}\mathbf{D}_t(\mathbf{x}-\mathbf{o}_t)`$). The diagonal is the parts' sum, which the quadratic keeps, and the right-hand side takes the centres, $`\mathbf{b} + \sum_t\mathbf{D}_t\mathbf{o}_t`$, summed in the wide type and rounded once. The rounds on the stored quadratic's errors are the package's, which keep the centres with $\mathbf{x}$ (`_refinedErrors`).
- **Pointwise couplings.** The pointwise part is $`\mathbf{P} = \mathbf{D} + \boldsymbol{\Xi} = \mathbf{T}\mathbf{D}_T\mathbf{T}^{\dagger}`$ by the package's factorization (`_factorPointwise`: pairs diagonalized in closed form, $\mathbf{T}$ unitary on them; larger components by its sparse factorization). In $\mathbf{T}$'s basis the quadratic is a diagonal $`\mathbf{D}_T`$ with the columns $\mathbf{T}^{-1}\mathbf{U}$, so the point is the one above with $`\tilde{\mathbf{Q}}_E = \mathbf{T}^{-1}\mathbf{Q}_E`$ (`inFactorBasis`, the package's `_transform`), right-hand sides brought in by $\mathbf{T}^{-1}$ and solutions out by $\mathbf{T}^{-\dagger}$. The columns' factor $`\mathbf{Q}_E\mathbf{T}_E`$ does not depend on the pointwise part and is held as without couplings; $`\tilde{\mathbf{Q}}_E`$ is made at each point, at the cost of the rows by the columns. The guard reads the rows of $\mathbf{T}$'s basis, and raises entries of $`\mathbf{D}_T`$: an indefinite pointwise part is raised like a negative entry. The dense solve adds $\boldsymbol{\Xi}$ to its matrix (`_applyCouplings!`). The factored form's certificate is not offered in $\mathbf{T}$'s basis (the rounding of the columns brought into it is not in its bound); the quadratic formed densely is certified, up to 256 free rows.
- **Mixed real and complex fields.** The solve runs on the realification, the real quadratic of the same form on the rows (`_realification`, as the package's solvers take it), and its results are in the mixed quadratic's own vectors. The basis is one of all the realified columns, where the package's own solve takes the groups to their bases in their fields first.
- **Rule parts** ($`-\mathbf{x}_b^{\dagger}\mathbf{R}(\boldsymbol{\vartheta})\mathbf{x}_b`$ on a block, known through its own code). The package's direct method solves $\mathcal{P} = \mathbf{D} + \boldsymbol{\Xi} + \mathbf{R}$: it eliminates the other blocks into the rule's parameter and takes the rule block by the rule's own factorization, or by MINRES where the rule gives products alone (developer notes §11). Here it does that for the quadratic without its factor groups (the package's `_explicitPart`), from one setup that is kept for every right-hand side (`_solveKeepingSetup!`, `_directSolve!`, as a Lagrangian's slot keeps its solve's). The columns are what every other point has, $`[\mathbf{F}'\ \mathbf{U}'] = \mathbf{Q}_E\mathbf{T}_E`$ with $\mathbf{W}$ and $\mathbf{f}$ in the wide type, held from point to point in the same way, and they are a border of $\mathcal{P}$ (`rulePoint`):

  $$\mathbf{Y} = \mathcal{P}^{-1}\mathbf{Q}_E,\quad \mathbf{N} = \mathbf{Q}_E^{\dagger}\mathbf{Y},\quad \mathbf{x} = \mathbf{x}_0 - \mathbf{Y}\boldsymbol{\nu},\quad \mathbf{a} = \mathbf{T}_E^{\dagger}(\mathbf{Q}_E^{\dagger}\mathbf{x}_0 - \mathbf{N}\boldsymbol{\nu}),\quad \mathbf{a}_F + \boldsymbol{\varphi}' = \mathbf{0},\quad \boldsymbol{\nu}_U = \mathbf{T}_{22}(\mathbf{W}\mathbf{a}_U + \mathbf{f}),$$

  a system of the columns' order for $\boldsymbol{\nu}$, which is the other points' $`(\mathbf{I} + \hat{\mathbf{S}})\mathbf{z}_2`$ where $\mathbf{N}$ is the identity: formed and factored (LU) in the wide type, $\mathbf{x}$ summed there and rounded once. The equalities' columns are part of the border, so rule parts beside equalities are solved (the package's direct methods refuse them, and its default there is conjugate gradients on the restricted quadratic). A mixed quadratic's realification holds the package's realified rule, so mixed fields take the same path, an improper parameter included.
  - *The guard.* $\mathcal{P}$ is neither diagonal nor definite, so there is no row to raise and no Cholesky factor of $\mathbf{N}$ to take. What is read in the rows' place is the step itself. The package's solves leave residuals of $`\varepsilon\|\mathcal{P}\|`$ times the lengths of what they return, so $`\mathbf{x} = \mathbf{x}_0 - \mathbf{Y}\boldsymbol{\nu}`$ has a residual of $`\varepsilon\|\mathcal{P}\|(\|\mathbf{x}_0\| + \sum_j\|\mathbf{y}_j\||\nu_j|)`$ in $\mathbf{A}$'s own system, where a solve that rounded nothing but $\mathbf{x}$ would leave $`\varepsilon\|\mathcal{P}\|\|\mathbf{x}\|`$. The ratio is what the step amplifies of a rounding, the rows' $\rho_i$ of the other points, and it costs nothing to read. Where it exceeds the bound (16) the solve takes a round by itself.
  - *The rounds* are on the errors in factored form, as the other points' are (`ruleErrors`, `splitErrors`): $\mathbf{r} = \mathbf{h} - \mathcal{P}\mathbf{x}$ split into a small part over the rows and the columns' forces, which stay in the wide type for the small system. $\mathbf{r}$ is formed in the wide type by the package's errors where every rule's products can be had there (the dense reference rules); for any other rule the pointwise part is formed in the wide type and the rule terms, with the couplings on their ports, in the working precision, which is all that a rule's products promise (`explicitErrors`). The rounds then leave what the rule term rounds, $\varepsilon|\mathbf{R}||\mathbf{x}|$ through $\mathbf{A}^{-1}$, and nothing of the stiff cores. After them, of the rounds asked for, as many are taken on the errors of the quadratic as stored (`ruleStoredErrors`, `ruleStoredSplit`: the pointwise part and the rule as above, the groups' terms multiplied out in the wide type), on the equalities' set, as at the other points: near a wall the form on the basis is not the stored quadratic to a rounding of the solution.
  - *The count* is the package's for $\mathcal{P}$ with the border's by Haynsworth: $i_-(\mathbf{A}\text{ on the subspace}) = i_-(\mathcal{P}) + i_+(\boldsymbol{\Gamma}) - i_+(\mathbf{W}) - p$ with $`\boldsymbol{\Gamma} = [\mathbf{W}^{-1} + \mathbf{G}_{UU}\ \mathbf{G}_{UF};\ \mathbf{G}_{FU}\ \mathbf{G}_{FF}]`$, $`\mathbf{G} = \mathbf{T}_E^{\dagger}\mathbf{N}\mathbf{T}_E`$ and $p$ equalities; none where the rule gives products alone (the package counts nothing there), and not certified.
- **No factor group** (a pointwise part alone, or one held to equalities): the same point with no column of the groups', no core and no small system. **No diagonal entry that is positive:** the factored form has nothing to stand on and declines; the dense solve takes the quadratic, up to 256 free rows.

## The count and its certificate

The count is $i_-(\mathbf{A}) = i_-(\mathbf{I} + \hat{\mathbf{S}}) + i_-(\mathbf{K})$ (Haynsworth), with the span's negative values of $\boldsymbol{\Theta}$ where there is one. `count = :certified` certifies it: with the rows raised as columns of their own, $`\mathbf{A} = \hat{\mathbf{D}} + [\mathbf{U}'\ \mathbf{E}_S]\operatorname{diag}(\mathbf{W}, -\boldsymbol{\Delta})[\mathbf{U}'\ \mathbf{E}_S]^{\dagger}`$, and the inertia is that of a small matrix formed in the wide type, to within $\psi/(1-\psi)$ for the factor's departure from orthonormal and the bounds of its formation entry by entry (`_countWithin`). $\psi$ is bounded entry by entry from the roundings of the triangular solve, the Gram matrix and its Cholesky factorization, without a product over the rows in the wide type. Where the rows raised and the columns outnumber the rows that certificate has no factor to stand on, and for up to 256 free rows the quadratic formed densely in the wide type is certified instead, whatever its condition number.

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
| points of dual solves, 12 and 20 variables | 1085 | 0.81, 2.3, 181 | 0.21, 0.30, 0.57 | 0.21, 0.27, 0.50 | 0.21, 0.35, 0.59 | 0.84, 8.6, $1.4\times 10^{4}$ |
| the same points, the wall's span named | 1085 | 1.0, 6.3, 394 | 0.30, 0.43, 0.88 | | | 0.85, 4.1, $1.0\times 10^{4}$ |

- *The path it chooses:* the dense solve at 935 of the 1085 points (those of 12 variables but for a few whose condition numbers are beyond it) and 11 of the 298 programs (as many columns as rows), the factored form at the others.
- *The counts.* The count of negative eigenvalues equals the exact one in all 298 programs (up to 22 negative eigenvalues) and at all 1085 points. Certified, it is right in 293 programs and at every point, and never wrong; five programs spread over sixteen decades have no certificate (their least eigenvalue is within the wide matrix's own rounding).
- *The guard against exact amplifications* (`guardReadings.jl`: every factorization of every program, with $`\hat d_i(\hat{\mathbf{A}}^{-1})_{ii}`$ in BigFloat): at the last factorization the largest exact amplification is 15.9, no reading passed a row amplified by more than twice the bound, and the factorizations were 1 (162 programs), 2 (133) or 3 (3).
- *Rows raised:* none on flat programs but where the basis has as many columns as rows; a median of 3 to 4 and at most 34 under a spread; at the points 0 to 2 (the entries that are not positive).
- *The tail at the points without rounds is the problems' own.* 28 of 1085 points are above $10\varepsilon$ and 2 above 100 (the package's `solve`: 99 and 23). At the five worst, one unit in the last place of the stored diagonal moves the exact solution by 9 to $66\varepsilon$, and of the stored columns by 300 to $`49\,000\varepsilon`$. The guard reads nothing there (amplification 1 to 1.5): it is conditioning near the wall, which the span or a round answers.
- *The span named at every point* (the eigenvector of the least eigenvalue, which is $3\times 10^{-5}$ at the median and 0.2 at the most). Without rounds the factored form is the worse for it: 91 points above $10\varepsilon$ against 28 without the span, where the package's solve gains from it (47 against 99). With one round every point is under $0.9\varepsilon$. Why the span costs the factored form accuracy before its round was not looked into.
- *The diagonal in parts, couplings, mixed fields, no factor group* (`tests.jl`, two seeds of each; no table). Offset parts, with centres up to $10^{8}$ times the solution: 0.5 to $1.4\varepsilon$ without rounds and 0.18 to 0.28 with one (the package's `solve`: 0.8 to 25). Couplings in pairs, in chains of three blocks, beside offset parts and equalities, and on a complex field: 0.9 to $1.1\varepsilon$ and 0.2 to 0.95; with a pointwise part that is not definite (ten rows raised, seven negative eigenvalues) $133\varepsilon$ without rounds and 0.44 with one (the package: 17). Mixed fields, without a coupling and with one: 0.7 to 1.1 and 0.18 to 0.38. A pointwise part alone or held to equalities: 0.08 to 1.9 and at most 0.45. The counts are right in all of them, and certified.
- *Rule parts* (`ruleExamples.jl`, `results/rule-examples.tsv`: the package's own rule examples against its dense references in BigFloat, three columns of cores $10^{10}$, $10^{5}$ and 1 added across every block; median, 90th percentile, worst):

  | | quadratics | merged, no rounds | one round | the package's `solve` |
  |---|---|---|---|---|
  | the seven shapes its direct methods distinguish, real and complex, definite and not, the rule factored or by products | 112 | 2.7, 18, 67 | 0.21, 0.26, 0.32 | 3.7, 33, 241 |
  | the same held to two equalities | 56 | 2.2, 38, 3190 | 0.20, 0.24, 0.38 | conjugate gradients: see below |
  | the photonic shape on mixed fields, 6 to 48 pixels (a complex field with its port rule, a real density on the rule's port, a complex group across both) | 24 | 12, 77, 389 | 0.21, 0.24, 0.27 | 11, 79, 201 |
  | a rule known by its products in the working precision | 8 | 2.1, 38, 38 | 1.5, 2.1, 9.1 | 1.8, 22, 27 |

  The count equals the exact one in all 124 quadratics whose rule factors (0 to 72 negative eigenvalues) and is nothing in the 76 by products, as the package's. The guard took a round unasked in 26 of the 200. The tail without rounds is that of the quadratics themselves, as the package's own tail shows: these are indefinite, and the worst ($3190\varepsilon$, a step that amplifies 13) is under the bound.
  - *Held to equalities* the package's default is conjugate gradients, which stops at a residual relative to $`\|\mathbf{A}\|`$: with the core of $10^{10}$ it reports `:converged` at a relative error of 0.09 in $\mathbf{x}$ (residual $1.8\times 10^{-12}$), at $2.5\times 10^{-8}$ with a core of $10^{5}$ and $9\times 10^{-16}$ with cores of order one, where the merged solve is at $2\times 10^{-16}$ in all three (one of the shapes, traced). On the 56 held quadratics its solutions are off by 0.0036 to 14 times their length (24 reported `:converged`, off by 0.0036 to 0.9; 32 `:negativeCurvature`).
  - *The guard on a case made for it* (`tests.jl`): a rule block with an eigenvalue of $10^{-6}$ along a direction that a column of core $10^{8}$ holds. The step amplifies $1.9\times 10^{5}$; unguarded the solution is off by $9\times 10^{4}\varepsilon$, with the guard's round by $0.23\varepsilon$ (the package's `solve`: $872\varepsilon$). On Julia 1.10 the same.
  - *A rule known by its products* (the package's test rule of the minimal interface) is left where its own term rounds: 0.4 to $9\varepsilon$ after two rounds asked for, of which none, one or both are kept.
  - *Offset parts beside a rule* (centres to $10^{4}$): 0.8 to $1.5\varepsilon$ without rounds, 0.12 to 0.35 with one (`tests.jl`).
- *A complex field* (six columns under a Hermitian core of stiffnesses 1 to $10^{10}$, of both signs, with an entry of the diagonal at $10^{-10}$, $10^{-300}$ or negative): 0.6 to $7.7\varepsilon$ without rounds, at most 0.26 with one, the counts right and certified. In `tests.jl`; no table.
- *Near a wall* (`wallExamples.jl`, `results/wall-examples.tsv`: 66 quadratics brought to a wall, their least eigenvalue on the equalities' subspace moved to $\delta$, and a second one to $10\delta$ where the table says two, by a group along the eigenvectors; stiff columns of cores to $10^{10}$ beside; least and greatest error in $\varepsilon$):

  | | quadratics | no span, no round | no span, one round | the wall's vectors named | one of two named: no round, one round | the package's solve with the span |
  |---|---|---|---|---|---|---|
  | the package's operator rule and port rule, real and complex, factored or by products, $\delta = 10^{-4}$ | 16 | 324 to $1.9\times 10^{4}$ | 0.15 to 0.27 | 0.15 to 0.27 | | conjugate gradients: $5.7\times 10^{3}$ to $7.8\times 10^{10}$ |
  | the same, $\delta = 10^{-8}$ | 16 | $3.2\times 10^{6}$ to $1.9\times 10^{8}$ | 0.16 to 0.36 | 0.16 to 0.25 | | $10^{7}$ to $9.1\times 10^{9}$ |
  | held to two equalities, two eigenvalues moved, $\delta = 10^{-4}$ | 4 | $4.3\times 10^{3}$ to $2.9\times 10^{4}$ | 0.14 to 0.23 | 0.14 to 0.24 | 39 to 280; 0.14 to 0.23 | $1.3\times 10^{10}$ to $3.3\times 10^{11}$ |
  | the same, $\delta = 10^{-8}$ | 4 | $4.3\times 10^{7}$ to $2.9\times 10^{8}$ | 0.12 to 0.23 | 0.12 to 0.26 | $10^{6}$ to $5.3\times 10^{6}$; 0.27 to 1.04 | $2.8\times 10^{9}$ to $1.2\times 10^{11}$ |
  | the photonic shape on mixed fields, both $\delta$ | 8 | $3.3\times 10^{3}$ to $3\times 10^{8}$ | 0.18 to 0.32 | 0.18 to 0.27 | | throws (*For the restructure*) |
  | a rule known by its products in the working precision, $\delta = 10^{-4}$ | 3 | $4.9\times 10^{3}$ to $8.7\times 10^{3}$ | $2.7\times 10^{3}$ to $8.7\times 10^{3}$ | 58 to $3.2\times 10^{3}$ | | $4.4\times 10^{10}$ to $2.5\times 10^{12}$ |
  | the same, $\delta = 10^{-8}$ | 3 | $4.9\times 10^{7}$ to $8.7\times 10^{7}$ | $2.3\times 10^{7}$ to $6.1\times 10^{7}$ | $6\times 10^{5}$ to $3.2\times 10^{7}$ | | $7.2\times 10^{7}$ to $1.5\times 10^{11}$ |
  | no rule parts: stiff columns and two equalities, two eigenvalues moved, $\delta = 10^{-8}$, 24 and 60 rows, real and complex | 12 | $2\times 10^{7}$ to $3.4\times 10^{8}$ | 0.18 to 0.24 | 0.16 to 0.24 | $5.3\times 10^{3}$ to $1.5\times 10^{6}$; 0.16 to 0.24 | `solve(q; wall)`: 0.28 to 1.12 |

  - *With the span named no round is needed*, on every line but the rule known by its products, and a vector moved off the wall's by $10^{-3}$ of its length does as well as the wall's own (the same figures to three digits, but for that rule). A round changes nothing there.
  - *Without a span one round reaches the same* at these walls: the rounds on the stored quadratic's errors, taken on the equalities' set. Before the errors were taken there, twelve quadratics made as those of the last line (a probe of the session, not in the records) kept none of those rounds on eleven and were left at $8.5\times 10^{4}$ to $3.3\times 10^{6}\varepsilon$, and at 0.2 to $250\varepsilon$ with one vector named and a round; the complex port rule held to two equalities at $\delta = 10^{-8}$ was left at $3.1\times 10^{5}\varepsilon$. The span is what a solve without rounds needs near a wall, what the count needs there, and what is left where a wall is so near that the corrections no longer contract.
  - *One of two vectors named* leaves the held quadratic near a wall: the first pass is as far off as without a span, and the rounds, on the whole solution, take it back.
  - *A rule known by its products in the working precision* is bounded by its own term's rounding, $`\varepsilon\|\mathbf{R}\|/\lambda_{\min}`$, with the span and without (*The wall's span*, with rule parts).
  - *The counts* are right on the 40 quadratics whose rule factors or that have none, and nothing on the 26 by products.
  - *The package's conjugate gradients with the span*, which is its path beside rule parts, end `:converged` or `:unresolvedCurvature` at $5.7\times 10^{3}\varepsilon$ and above (they stop at a residual relative to $`\|\mathbf{A}\|`$, as without a span: *Rule parts*, held to equalities). Without rule parts its direct solve with the span is at 0.28 to $1.12\varepsilon$.
- *A span beside blocks that nothing joins* (`tests.jl`; no table): two and three blocks, equalities on some, a diagonal over eight decades on one, the eigenvector of the least eigenvalue or columns that reach every row named: at most $30\varepsilon$ without rounds and 2 with one (the tests' bounds), the counts right and certified; a rule's block beside a block of its own, at a wall of $10^{-8}$: 0.16 and $0.25\varepsilon$ with the span, $6.4\times 10^{4}$ and $3.8\times 10^{6}$ without.

## What it costs

`cost.jl`, the least of five calls; the package's backend is faer, sequential. The machine was shared with another session (a load of 1 to 4 beside these runs), so the figures move by about a tenth. Times in ms. The tables are of 2026-12-30: the sizes' and the parts' at `b88346d` (the wide core summed over its entries), the points' and the dual solves' at `b17d9c5` (the device's code in).

One Julia thread and one BLAS thread, on a performance core:

| | 1000 rows, m = 28 | 20 000 rows, m = 92 | 4000 rows, m = 303 |
|---|---|---|---|
| `solve(q)` | 1.63 | 153 | 253 |
| of which the basis (`_solvedForm`) | 0.65 | 0.77 | 0.72 |
| `columnSolve`, its rounds | 1.20 | 1.21 | 1.15 |
| merged, all made at the call | 0.98 | 0.99 | 0.96 |
| merged with one round | 1.23 | 1.16 | 1.17 |
| merged with the count certified | 1.38 | 1.22 | 1.95 |
| the package at a point, its bases held (ms) | 0.30 | 28.4 | 46.4 |
| merged at a point, basis and factor held (ms) | 0.37 | 13.4 | 38.8 |
| the same, the wide core by whole products (ms) | 0.46 | 14.6 | 50.7 |
| merged point over the package's point | 1.24 (1.57) | 0.47 (0.51) | 0.84 (1.09) |
| with one round | 3.13 (3.51) | 1.45 (1.82) | 1.85 (1.69) |

Rows two to six are fractions of `solve(q)`; in brackets, with the wide core by whole products in the wide type, which was the default until 2026-12-30 (the parts, below).

Four Julia and four BLAS threads, on four performance cores (the package's backend stays sequential; the merged solve's Gram matrix is OpenBLAS's):

| | 1000 rows | 20 000 rows | 4000 rows |
|---|---|---|---|
| `solve(q)` | 1.68 | 186 | 252 |
| merged, all made at the call | 0.94 | 0.79 | 0.93 |
| merged with one round | 1.21 | 1.00 | 1.07 |
| merged with the count certified | 1.31 | 0.94 | 1.81 |
| the package at a point, its bases held (ms) | 0.32 | 20.0 | 47.1 |
| merged at a point, basis and factor held (ms) | 0.39 | 14.3 | 32.1 |
| the same, the wide core by whole products (ms) | 0.48 | 12.4 | 43.5 |
| merged point over the package's point | 1.24 (1.51) | 0.71 (0.62) | 0.68 (0.92) |
| with one round | 3.76 (4.21) | 2.29 (2.53) | 1.68 (1.96) |

(`solve(q)` at 20 000 rows took longer at four threads than at one, 186 ms against 153, as in the earlier runs, with the other session's load beside it: against 153 ms the merged solve's 146 ms is 0.96.)

- The basis is 72 to 78 % of a solve made at the call, for every method. What the merged solve adds to it is one triangular solve (5 to 8 % of `solve(q)`), a Gram matrix and the small system, where the column factor added two Gram matrices and two recombinations.
- At a held point of the largest program: the basis checked 9.3 ms, $\mathbf{W}$ and $\mathbf{f}$ in the wide type by their entries 8.6 ms (19.7 by whole products), the Gram matrix, small system and guard 14.6 ms, the solve 3.5 ms.
- A round is four residuals with four solves at the point (two of the form's errors and two of the stored quadratic's: of each kind the second tells whether the first correction contracted): 25 ms at 20 000 rows, where the point is 14. The package's refinement takes one residual.
- The certificate costs a third of `solve(q)` at the two smaller sizes and as much as the solve at 303 columns: its congruences in the wide type are of the order of the columns cubed.

At the points of dual solves (`cost.jl points`, 319 points of 20 dual solves, each solve's points in order, per point, one thread; fractions of `solve(q)`):

| | joint, n = 12 | own, n = 12 | joint, n = 20 | own, n = 20 |
|---|---|---|---|---|
| `solve(q)` (ms) | 0.20 | 0.24 | 0.16 | 0.19 |
| the package at a point, its bases held | 1.06 | 1.00 | 1.02 | 0.97 |
| `columnSolve`, its rounds | 0.85 | 0.58 | 0.89 | 0.68 |
| factored form, all made at the call | 0.96 | 0.79 | 1.12 | 0.84 |
| factored form, basis and factor held | 0.94 | 0.78 | 1.04 | 0.76 |
| the same with one round | 1.17 | 0.98 | 1.33 | 1.00 |
| merged as it chooses | 0.55 | 0.40 | 1.07 | 0.81 |

As it chooses, the solve is the dense one at 12 variables (22 stored columns) and the factored form at 20. Holding gains little there: the columns change between outer steps, and the factor was made again at 306 of 319 points. Four threads change none of these by more than 0.08 (`results/cost-points-4threads.txt`).

*These points cost the factored form more than they did the day before.* The table of 2026-12-29 (`c4181fb`) had 0.79, 0.60, 0.78 and 0.57 for the held point and 0.93, 0.72, 0.96 and 0.71 with a round, and 0.53, 0.35, 0.90 and 0.67 as the solve chooses: it was taken before the parts beyond a diagonal and groups, the sets of groups and the device's code were built, and a point of twenty rows, where a solve is 0.16 ms, paid for each. The same record (`joint`, $n = 20$, 65 points) at eight commits of this branch, the folder as it stood at each on the same package (`results/points-by-commit.txt`; ms a point):

| commit | held point (ms) | with one round (ms) | `solve(q)` (ms) |
|---|---|---|---|
| `c4181fb` | 0.125 | 0.154 | 0.162 |
| `264e870` | 0.128 | 0.163 | 0.163 |
| `02adbf3` | 0.143 | 0.178 | 0.167 |
| `b88346d` | 0.147 | 0.189 | 0.161 |
| `6613958` | 0.151 | 0.187 | 0.164 |
| `2c42545` | 0.158 | 0.206 | 0.164 |
| `1d41b5e` | 0.163 | 0.210 | 0.160 |
| `b17d9c5` | 0.165 | 0.213 | 0.166 |

A basis for each set of groups (`02adbf3`) added 0.015 ms to a held point, the arrays over the rows as the host's or a device's (`2c42545`, `1d41b5e`) 0.012 ms, and a round adds 0.048 ms to a held point where it added 0.029 at first and 0.036 before the device's code; `solve(q)` did not move. The device's code changed no record of this folder on the host by a bit, so its part is not arithmetic: it is what the code does around the passes over the rows, which at twenty rows is most of a point. It has not been profiled here, and is the port's to take back (*What is open*).

Where the dense solve is the faster (`crossover.jl`; fractions of `solve(q)`):

| free rows | 12 | 16 | 20 | 24 | 32 | 48 | 64 |
|---|---|---|---|---|---|---|---|
| seven columns: dense | 1.6 | 2.8 | 4.6 | 6.6 | 12 | 29 | 60 |
| seven columns: factored | 0.92 | 0.90 | 0.91 | 0.94 | 0.98 | 1.01 | 1.13 |
| two more columns than rows: dense | 0.35 | 0.51 | 0.82 | 1.11 | 1.57 | 2.9 | 4.3 |
| two more columns than rows: factored, every row raised | 1.5 | 1.7 | 2.5 | 3.0 | 4.0 | 7.2 | 10 |
| two more columns than rows: as it chooses | 0.35 | 0.51 | 1.8 | 2.2 | 2.8 | 4.5 | 6.3 |

On few columns the dense solve is never the faster. With as many independent columns as rows it is the best this solve has at every size, and beyond 16 free rows the default reaches it only after a basis and a point that it throws away (*What is open*).

**The parts beyond a diagonal and groups** (`costParts.jl`, `results/cost-parts-1thread.txt`; one thread, the least of five calls, as fractions of `solve(q)` on the same quadratic; two figures a line, the smaller program and the larger). The first lines are the cost table's programs of 4000 rows with 115 families and of 20 000 rows with 38, given each part; the rule lines are the package's rule shapes and the photonic shape at 128 and 512 pixels with twelve stiff columns added.

| | merged | with one round |
|---|---|---|
| a diagonal and one group (the cost table's program) | 0.91, 0.99 | 1.09, 1.25 |
| an offset part | 0.98, 1.01 | 1.17, 1.35 |
| couplings in pairs | 0.90, 1.05 | 1.09, 1.30 |
| couplings in chains of three | 0.90, 1.04 | 1.08, 1.29 |
| pairs without a factor group (0.1 and 0.4 ms) | 1.59, 1.65 | 5.6, 5.8 |
| two real blocks, one group across both | 1.01, 1.01 | 1.04, 1.22 |
| two real blocks, a group on each | 0.88, 0.85 | 1.08, 1.04 |
| mixed fields, one complex group across both blocks | 1.01, 1.26 | 1.11, 1.43 |
| mixed fields, a group on each block | 1.13, 1.40 | 1.24, 1.61 |
| a complex field on one block (303 columns on 2000 coordinates; 92 on 10 000) | 1.02, 0.96 | 1.28, 1.39 |
| an operator rule, factored | 1.08, 1.03 | 1.22, 1.08 |
| a port rule, factored | 1.04, 0.93 | 1.22, 1.02 |
| the photonic shape on mixed fields, factored | 1.05, 1.01 | 1.25, 1.03 |
| an operator rule, by products (MINRES) | 1.37, 1.41 | 1.78, 1.68 |
| a port rule, by products | 1.24, 1.05 | 1.65, 1.17 |
| the photonic shape, by products | 1.34, 1.06 | 1.83, 1.30 |

Each part costs about what `solve(q)` costs. Three lines had stood apart, and two of them no longer do.

- *A complex field with hundreds of columns* was 3.32 times `solve(q)` at 303 columns on 2000 coordinates (2329 ms against 687). The stages by hand: the basis 587 ms, the factor 23, the point 30, the solve 27, and the wide core 1665. The core was formed by whole products in the wide type (`wideCore`, the first half of the package's `_decomposedForm` as it stood), which for complex numbers are LinearAlgebra's generic products of complex double words; the real ones take 20 ms on the same columns. Summed over the entries of $\tilde{\mathbf{R}}$ and $\mathbf{C}$ that are not zero (`coreByEntries`, as the package's `_wideCore` of its pull request 56 sums it) the complex core takes 34 ms and the real one 9, and the two forms agree to the wide type's rounding with the same entries zero. The entries are the default now: 1.02 and 0.96.
- *Groups on separate blocks* were 3.2 and 3.3 times `solve(q)` on two real blocks, and 3.8 and 4.9 on a real and a complex one, while all the groups were one basis on every row (two groups of $r$ columns on half the rows each cost a basis of $2r$ columns on all of them, four times the two bases that the package makes, and more with more blocks). Blocks that nothing joins are solved by themselves now, and the sets of groups inside a quadratic have a basis each (*Groups that share no row*): 0.88 and 0.85 on two real blocks.
- *A complex block's own group in a mixed quadratic* (1.13 and 1.40 with a group on each block; 1.26 at the larger size with one complex group across both) is realified before its basis is made, which doubles that basis's rows and columns; the package makes it in its field (*What is open*).

**With a wall's span named** (the same record; $K$ random orthonormal columns as the span, which the cost does not ask to be a wall's; ms, and the merged solve over the package's `solve(q; wall)`):

| | 4000 rows, 303 columns | | | 20 000 rows, 92 columns | | |
|---|---|---|---|---|---|---|
| | the package | merged | ratio | the package | merged | ratio |
| one block, one group, $K = 1$ | 620 | 626 | 1.01 | 726 | 445 | 0.61 |
| two blocks, a group on each, $K = 1$ | 738 | 708 | 0.96 | 879 | 430 | 0.49 |
| four blocks, a group on each, $K = 1$ | 867 | 928 | 1.07 | 910 | 442 | 0.49 |
| one block, one group, $K = 4$ | 1013 | 1269 | 1.25 | 1715 | 1063 | 0.62 |
| two blocks, a group on each, $K = 4$ | 1208 | 1403 | 1.16 | 2021 | 1070 | 0.53 |

- A span costs either solver 2.2 to 13 times its solve without one (the span's fields on the complement and its Schur complement in the extended precision, $K$ solves and more), and a round adds 1 to 7 % to the merged one.
- *Before blocks that nothing joins were solved by themselves*, the span's columns made one set of all the groups, on every row: two blocks cost 2.36 and 2.68 times the package's walled solve at 4000 rows ($K = 1$ and 4) and four blocks 7.63 times; at 20 000 rows 1.22, 1.25 and 3.08 (a scratch run of the session at `02adbf3`, the same programs).
- *Beside rule parts* the package's direct method refuses a span, so there is no ratio: the merged solve with a span of one column costs 2.06 and 2.15 times `solve(q)` on an operator rule and a port rule of 128 pixels, 1.44 and 1.34 at 512 pixels.

## Inside dual solves

`dualSolves.jl` runs the playground's dual solves (the sets `own` and `joint` at width $10^{-5}$: 72 solves, 8506 slot solves of which 8434 name a span, 54 852 solves of a caller's columns; four Julia and four BLAS threads) with the merged solve timed after each of the package's slot solves on the same quadratic and right-hand sides (x, the wall's fields, the columns of a caller's `G`), the span that the slot's solve names eliminated, and nothing written back, so that the path is the shipped one. Every slot solve and every column solve was taken; none was declined and none threw. Seconds in the merged solves over seconds in the package's slot solves:

| | per dual solve, median | range | summed |
|---|---|---|---|
| `joint` | 0.29 | 0.16 to 0.65 | 0.34 |
| `own` | 0.15 | 0.08 to 1.09 | 0.21 |

(Left out of `own`: its first solve, in which the package's path compiles for 52 s, and one in which the merged solve's factored path with a span compiles for 8 s. The record is of 2026-12-30 at `b17d9c5`; on 2026-12-29 (`c4181fb`) the medians were 0.27 and 0.14 and the sums 0.29 and 0.19, the slots' points costing the merged solve a tenth less then, as above. With `MERGED_ROUNDS=0` the figures of that day were the same to 0.01. At one BLAS thread on both sides, which the restructuring session asked for since OpenBLAS's threads wait on each other in the basis's small triangular solves (`results/dual-walled-rounds1-blas1.tsv`, of 2026-12-29): medians 0.30 and 0.15, summed 0.32 and 0.20, the package's seconds unchanged; so these are not those waits.) The column factor's solves cost 3.6 to 4.3 times the package's there. Three cautions on reading these.

- *The slots are small.* A slot has 12 variables and 22 stored columns, and 3785 of the 3921 slot solves of `own` took the dense solve (the others, 136, the factored form with the span); so this is mostly the dense solve in the wide type against the package's direct method on a dozen rows. What the factored form costs is in the tables above.
- *The work is not the same.* The package's slot solves also certify their counts, which the merged solve was not asked for there.
- *The solutions are not the same where the span matters.* A merged solution differs from the package's by $2\times 10^{-5}$ to $3\times 10^{-5}$ of its size at the median dual solve, $1.5\times 10^{-3}$ at the 90th percentile and $1.4\times 10^{-2}$ at the most; x and the fields agree to $10^{-13}$ (traced on `own`), and the differences are in the solves of a caller's columns. At 56 such column solves sampled across the dual solves where the two differ by more than $10^{-9}$ (spans of 10 to 11 columns, least eigenvalues $1.4\times 10^{-10}$ to $9\times 10^{-6}$), against exact solutions for the columns as stored: the merged solve is within 0.24 to $0.39\varepsilon$ in every one, and the package's $5.9\times 10^{6}$ to $2.4\times 10^{12}\varepsilon$ away (where the two agree, the package is at 0.4 to $1.7\varepsilon$ and the merged solve at 0.09 to 0.31). The package's slot measures a caller's columns along the span's vectors in the working precision (`_spanMeasure` in `_splitSolve!`), which for a column nearly orthogonal to them is rounding that $\boldsymbol{\Theta}^{-1}$ multiplies. Ten of the sampled solves are in `results/spanColumns.jls`, and `spanColumns.jl` measures them again (`results/spanColumns.txt`): the slot's errors are a fifth to a quarter of what a change of a column in its last place moves its exact solution by ($`\|\mathbf{A}^{-1}\|\|\mathbf{g}\|/\|\mathbf{A}^{-1}\mathbf{g}\|`$, $4\times 10^{7}$ to $2\times 10^{13}$ there), so they are within the columns' own rounding, and whether they change a dual solve's path is not shown: nothing was written back. `solve(q, G; wall)` on the same quadratics is at 0.25 to $0.33\varepsilon$ in five of the eight and at the slot's error in three.

## On a device

`devices.jl`, `deviceCost.jl`, `deviceKernels.jl`; records `results/device-cost.txt`, `device-kernels.txt`, `device-counts.txt` (2026-12-30, `9758b6b`), and `device-cost-before.txt` for the first version that ran there (`2c42545`). One RTX 3090 Ti with CUDA.jl 6.6.0, the machine of `experimental/fanOut/`: its products in Float64 run at about the rate of the host's eight performance cores, and in Float32 some thirty times faster.

**One code, two places.** The same functions run on the host's arrays and on a device's. A quadratic's arrays are all in one place, and what is over the rows stays there: the columns and their factor $`\mathbf{Q}_E`$, the diagonal as given and as raised, the leverages and the guard's readings, the right-hand sides and the solutions. Everything of the columns' order is on the host, in the wide type where the solve needs it ($`\mathbf{T}_E`$, $`\mathbf{T}_D`$, the core, the small system, the raised rows' small matrices), and so are the few rows that the guard reads or raises, which are gathered and written back (`entries`, `gathered`, `setEntries!`, `hostIndices`). The package's helpers carry between the two (`_movedTo`, `_onHost`, `_indexSet`, `_deviceRow`, `multiply`, `_columnSums`). On the host nothing moved: every record of this folder is the same to the bit as before the device's code (the three accuracy sets, the wall examples, the points, the rule examples), and `tests.jl` passes as it did.

**A point's passes over the rows.**

- *The Gram matrix* is $`\mathbf{N} = \mathbf{Q}_E^{\dagger}(\hat{\mathbf{D}}^{-1}\mathbf{Q}_E)`$ there: one array of the columns' size written and one product (`weightedGram`). On the host it is the Gram matrix of $`\hat{\mathbf{D}}^{-1/2}\mathbf{Q}_E`$ by a symmetric update, as it was. A device's symmetric update is slow (cuBLAS's: 31 to 1194 ms where the product takes 7 to 70), and the package's way around it for a Gram matrix is a product with a copy of the array, which the weighted form does not need: 4 % to 29 % the shorter.
- *The guard* is a dozen passes and sums over vectors (each row's share, the rows to read, the entries not told from zero, the rows raised), and for the rows that it reads a gather of their rows of $`\mathbf{Q}_E`$. On the host's one thread those passes cost more than the device's Gram matrix from a million rows on (54 ms beside 32 at $4\times 10^{6}$ rows of 28 columns in Float64, 6.6 beside 3.3 at $10^{6}$ rows of 100 in Float32), so they are taken where the rows are (1.0 and 0.17 ms). The sweep that settles which rows are raised keeps its columns $`\hat{\mathbf{G}}_{\cdot S}`$ over the rows too.
- *A solve* is two thin products and two passes, $`\boldsymbol{\gamma} = \mathbf{Q}_E^{\dagger}\hat{\mathbf{D}}^{-1}\mathbf{b}`$ to the host and $`\mathbf{x} = \hat{\mathbf{D}}^{-1}(\mathbf{b} + \mathbf{Q}_E\mathbf{T}_D^{-1}\mathbf{z})`$ from it: 0.26 to 2.5 ms.

**The factor** $`\mathbf{Q}_E = [\mathbf{F}'\ \mathbf{U}']\mathbf{T}_E^{-1}`$ is made once for a set of columns. On a device it is the substitution by blocks of columns (`rightSolve`): a block less the multiples of the columns before it, one product of the device's, then column by column within the block. Each entry is still its column's entry less a sum of products, divided by the diagonal's, so a row is backward stable as by any order of the substitution (Higham, Lemma 8.4 and Theorem 8.5), which is the bound that the count's certificate reads. A product with $`\mathbf{T}_E^{-1}`$, or with the inverses of its diagonal blocks, is faster still in Float32 and has no such bound; cuBLAS's own triangular solve is the slowest of all at few columns. Times in ms (`deviceKernels.jl`; every way leaves a row of $\mathbf{Q}\mathbf{R}$ within 1 to 3 roundings of $\mathbf{U}$'s on these columns, $\kappa(\mathbf{R}) = 4.6$, so the choice is by the bound and not by what was seen):

| | $10^{5}$ × 100, Float64 | $10^{6}$ × 100, Float64 | $10^{6}$ × 100, Float32 | $10^{5}$ × 300, Float64 | $10^{5}$ × 300, Float32 | $4\times 10^{6}$ × 28, Float64 | $4\times 10^{6}$ × 28, Float32 |
|---|---|---|---|---|---|---|---|
| column by column, each less all before it | 6.17 | 47 | 23.9 | 48.1 | 22.3 | 17.6 | 9.06 |
| blocks, columns within (`rightSolve`) | 4.11 | 32.5 | 8.81 | 24.8 | 4.26 | 20 | 7.32 |
| blocks of 32, their inverses | 3.21 | 29.3 | 5.09 | 22.1 | 2.14 | 20.7 | 4.04 |
| one product with $`\mathbf{T}_E^{-1}`$ | 7.57 | 53.3 | 1.3 | 68.8 | 1.99 | 15 | 1.06 |
| cuBLAS's triangular solve | 7.53 | 72.2 | 8.62 | 32 | 2.99 | 58.2 | 7.57 |

and the point's passes, in the same shapes:

| | $10^{5}$ × 100, Float64 | $10^{6}$ × 100, Float64 | $10^{6}$ × 100, Float32 | $10^{5}$ × 300, Float64 | $10^{5}$ × 300, Float32 | $4\times 10^{6}$ × 28, Float64 | $4\times 10^{6}$ × 28, Float32 |
|---|---|---|---|---|---|---|---|
| Gram matrix of $`\hat{\mathbf{D}}^{-1/2}\mathbf{Q}_E`$, by a copy | 7.66 | 74.5 | 4.17 | 39.5 | 1.9 | 37.7 | 3.58 |
| $`\mathbf{Q}_E^{\dagger}(\hat{\mathbf{D}}^{-1}\mathbf{Q}_E)`$ (`weightedGram`) | 7.17 | 69.6 | 3.26 | 38.1 | 1.6 | 32.3 | 2.55 |
| the same by cuBLAS's symmetric update | 31.2 | 307 | 76.2 | 61.2 | 7.72 | 1194 | 285 |
| a solve's two products and passes | 0.258 | 1.86 | 0.948 | 0.633 | 0.313 | 2.53 | 1.16 |
| the guard's passes on the host, one thread | 0.773 | 12.4 | 6.62 | 0.597 | 0.283 | 54.2 | 28.3 |
| the guard's passes on the device | 0.13 | 0.348 | 0.166 | 0.125 | 0.102 | 1.01 | 0.428 |

**Rounds on the device.** The package's wide type runs in a device's kernels as it does on the host: double words for Float64, Float64 for Float32, and their complex numbers, on `CuArray` and `JLArray`, with the host's values. So a round's products over the rows are passes there. A row's sum of products is one kernel, a row a thread (`timesWide`). The columns' sums (`adjointWide`) are, in double words, sums over runs of 16 rows, a thread a run and a column, and the runs' sums the same way, level after level: the device's own reduction of the terms' broadcast (the package's `_columnSums`, kept for Float32, whose wide type the device has) takes each such sum four to six times slower than a kernel's thread does (63 ms for 11 at $10^{6}$ rows of 100 columns, where the rows' kernel takes 11 and the two plain products 1.8). The errors of the quadratic as stored are formed the same way (`errorsOver`), on the equalities' set (`ontoSet`). A round at a held point is then 1.6 to 4.2 times the point (2.5 to 3.3 in Float64 at 100 columns or fewer); before, it brought the columns and their factor to the host and took the host's kernel over all the rows, 34 to 131 times the point (424 ms where the point took 12 at $10^{5}$ rows of 100 columns, 4.4 s for 82 at $10^{6}$ rows of 96; `device-cost-before.txt`). With couplings (the errors are of the pointwise factorization's basis) and for the errors multiplied out by the package (`residual = :given`) the rounds are still the host's, through a copy of the point there (`hostPoint`), as the package's own refinement of a device's quadratic is.

**What goes to the host whole**: a wall's span, rule parts, and the dense solve in the wide type (`OnHost`: the quadratic is brought over, solved there, and the solution brought back). The first two take the package's own parts and setups around products in the wide type that are host loops still; the dense solve is for a dozen rows.

**The tests** (`devices.jl`) run on `JLArray`, GPUArrays' reference backend with scalar indexing disallowed, so that a path that would be slow or illegal on a device throws, and with `QUADRATICS_CUDA=true` on `CuArray` as well: 147 pass on each. The factored form under a flat diagonal, spreads of eight decades both ways and entries that are zero, negative or tiny (rows raised), cores of both signs, equalities, offset parts, a complex field, couplings, blocks that nothing joins, sets that a coupling joins, mixed fields, a basis held from point to point with rows raised at each, columns of right-hand sides, the count and its certificate, Float32, and what goes to the host. A solution is the device's array, within the host tests' bounds of the exact one, and within $2\varepsilon$ with one round.

**What it costs.** `deviceCost.jl`: `grown(F; n)` programs made on the host and moved to the device; the least of five synchronized calls after a first, in ms. $m$ is the basis's columns. The last rows are the host's, on one thread (one Julia thread, one BLAS thread, faer sequential; the least of two calls, one at $10^{7}$ rows), for the scale and not as a comparison of the hardware: the fan-out study has that, and eight threads take a point about as fast as this card does in Float64.

| | $10^{5}$ × 100, Float64 | $10^{6}$ × 96, Float64 | $10^{6}$ × 96, Float32 | $4\times 10^{6}$ × 34, Float64 | $4\times 10^{6}$ × 34, Float32 | $10^{5}$ × 305, Float64 | $10^{5}$ × 305, Float32 | $10^{7}$ × 34, Float32 |
|---|---|---|---|---|---|---|---|---|
| `solve(q)`, its count certified | 58.2 | 478 | 1944 | 384 | 2028 | 391 | 67.7 | 5486 |
| `solve(q)` without its status' count | 50.6 | 424 | 475 | 321 | 575 | 349 | 62.5 | 2186 |
| merged, made at the call, no count | 44.4 | 384 | 58.5 | 258 | 67.7 | 317 | 47.8 | 158 |
| merged with the count certified | 69.3 | 490 | 65.4 | 401 | 78.8 | 615 | 60 | 189 |
| merged with one round | 61.6 | 504 | 77.4 | 442 | 106 | 357 | 55.7 | 263 |
| the package at a point, its bases held | 24.7 | 158 | 933 | 215 | 954 | 129 | 17.9 | 4093 |
| the same without its status' count | 17 | 108 | 425 | 147 | 414 | 87.7 | 12.7 | 2066 |
| merged at a point, basis and factor held | 11 | 56.8 | 6.85 | 75.9 | 12.3 | 68.2 | 7.86 | 29 |
| merged with one round at a held point | 27.9 | 178 | 25.9 | 253 | 50.6 | 108 | 15.7 | 122 |
| of a merged solve: the basis, made | 31.3 | 299 | 43.7 | 155 | 48.8 | 240 | 36.9 | 109 |
| the basis, held and checked | 1.48 | 5.5 | 1.97 | 10.6 | 5.34 | 9.96 | 0.992 | 13.2 |
| the factor off the basis | 4.46 | 33.7 | 9.79 | 31.4 | 12.9 | 26.6 | 5.14 | 30.7 |
| the point: Gram matrix, small system, guard | 7.94 | 48 | 3.67 | 62.6 | 5.26 | 45.1 | 5.47 | 11.9 |
| the solve at the point | 0.601 | 2.22 | 1.01 | 3.23 | 1.59 | 3.41 | 0.646 | 3.75 |
| on the host, one thread: `solve(q)` | 819 | 9324 | 3997 | 3800 | 2815 | 6370 | 1638 | 12050 |
| on the host, one thread: merged | 746 | 9216 | 2255 | 3631 | 1925 | 5812 | 1282 | 6825 |

As ratios on the device:

| | $10^{5}$ × 100, Float64 | $10^{6}$ × 96, Float64 | $10^{6}$ × 96, Float32 | $4\times 10^{6}$ × 34, Float64 | $4\times 10^{6}$ × 34, Float32 | $10^{5}$ × 305, Float64 | $10^{5}$ × 305, Float32 | $10^{7}$ × 34, Float32 |
|---|---|---|---|---|---|---|---|---|
| merged point / package point, neither with a count | 0.649 | 0.527 | 0.0161 | 0.515 | 0.0297 | 0.777 | 0.621 | 0.0141 |
| merged / solve(q), neither with a count | 0.879 | 0.905 | 0.123 | 0.803 | 0.118 | 0.907 | 0.765 | 0.0725 |
| merged / solve(q), each with its count | 1.19 | 1.02 | 0.0336 | 1.04 | 0.0388 | 1.57 | 0.886 | 0.0345 |
| merged with one round / solve(q) | 1.06 | 1.05 | 0.0398 | 1.15 | 0.0522 | 0.913 | 0.823 | 0.0479 |
| merged held with one round / package point | 1.13 | 1.12 | 0.0278 | 1.18 | 0.053 | 0.84 | 0.875 | 0.0298 |
| one round / none, at a held point | 2.54 | 3.13 | 3.78 | 3.33 | 4.11 | 1.59 | 1.99 | 4.19 |

- *In Float64* the merged solve made at the call takes 0.80 to 0.91 times the package's solve where neither takes a count, and 1.02 to 1.57 times where each certifies its own (the certificate is two more Gram matrices over the rows and the cube of the columns in the wide type on the host: *What is left*). At a held point it takes 0.52 to 0.78 times the package's held point without its counts, as a Lagrangian's slot makes its setup, and 0.35 to 0.53 times that point with them. With a round, 0.91 to 1.15 times the package's solve and 0.84 to 1.18 times its held point with its counts.
- *In Float32* the merged solve takes 48 to 158 ms where the package's takes 63 ms to 2.2 s without its count and 68 ms to 5.5 s with it; at a held point 7 to 29 ms for 13 ms to 2.1 s. The two are not the same work with the count. These programs' cores reach $10^{15}$, and the package certifies its count by forming the count's matrices again in Float64 (two reformations at each size from $10^{6}$ rows); where the rest of its time goes there, without a count, was not looked into. The merged solve's certificate does not hold in Float32 at these sizes: its bound grows with $n\varepsilon$, 0.06 at a million rows, and it returns no certified count (the count by the small systems' inertias is right in each). What a certificate formed in Float64 would cost here is not built (*What is left*).
- *The errors* against the host's merged solve with two rounds, in $\varepsilon$: the device's merged solve 0.2 to 1.1 in Float64 and 0.9 to 3.8 in Float32 without rounds, at most 0.3 and 0.006 with one; the package's solve there 0.5 to 22 and 2.6 to 14.
- *What a call allocates on the device*, summed (the pool's growth from empty over a call, which the collector cuts short at the largest sizes; not what is alive at once): 14 to 44 times the quadratic's own bytes for the package's solve and 15 to 42 for the merged solve, made at the call. Held between points on the device: the columns in the factor's order and $`\mathbf{Q}_E`$, beside what the package's held basis keeps; a point writes one array of the columns' size.

**Launches and transfers** of a solve on `JLArray`, which do not depend on the machine (`deviceCost.jl counts`; the record has $10^{3}$ rows of 28 columns and Float32 as well):

| $4\times 10^{3}$ rows of 96 columns, Float64 | launches | to the host | to the device |
|---|---|---|---|
| the package's solve | 449 | 81 | 127 |
| the package at a point, its bases held | 64 | 21 | 4 |
| merged, made at the call | 481 | 53 | 73 |
| merged at a point, basis and factor held | 44 | 18 | 2 |
| merged with one round | 567 | 84 | 80 |
| merged with one round at a held point | 130 | 49 | 9 |

A held point is some forty launches, most of them the guard's sums, each of which comes back as a number; small quadratics are launches, as the fan-out study found of the package's solve, and belong on the host.

**What is left on a device.**

- *In Float64 this card's products are the time*: the point's Gram matrix is most of a held point, at the rate of the host's eight cores. The fan-out study's lever stands (the Gram matrix in Float32 with the rounds in Float64, its question 3), and the rounds on the device are what it needed.
- *The certificate* forms the Gram matrix again and a second product of the magnitudes, where the point's own Gram matrix could be kept and one product would do; and in Float32 it wants its matrices formed in Float64, as the package's count has them, to hold at a million rows.
- *A wall's span and rule parts* are the host's whole. The package's wall parts and rule setups run on a device for its own solves; the products in the wide type around them here are host loops.
- *A round is some ten passes in the wide type*: two residuals of each kind, each two products over the rows. A residual's row and its products could be one kernel, and one residual would do where the first correction is known to contract (as on the host, *What is open*).
- *The basis* is the package's, and most of a solve made at the call on a device as on the host (0.6 to 0.8 of it).
- *Blocks that nothing joins* are solved one after the other, each with its own launches; and groups that are stacked into one for the basis are copied at every point (on the host too).

## What is open

- **A wall's span beside sets that a coupling or a rule joins.** Blocks that nothing joins take the span's pieces part by part (*The wall's span*). Where couplings or a rule join blocks whose groups still share no row, a span's columns make one set of the groups again, one basis on every row. The sets' bases could stay and the span's few columns enter as a border of low rank; that changes what $\mathbf{N}$'s condition number rests on (a span's column nearly along a stiff column is orthogonalized against it today), so it wants measuring, not only building. The small system, the guard's readings and the certificate still take the sets' columns as one dense block, at the cube of all the columns.
- **A complex block's own group in a mixed quadratic** has its basis made after the realification, on twice the columns and twice the rows: 1.13 and 1.40 times `solve(q)` on a real and a complex block with a group each, 1.26 at the larger size with one complex group across both. A complex block that nothing joins is solved by itself, but as a mixed quadratic of one block, realified still (its diagonal may differ between a coordinate's two rows, which no complex quadratic has). A set that lies in complex blocks could be made in its field and realified after, exactly (the factor's diagonal is real), as the package's solved form has it.
- **A wall's span with rule parts, what is left.** A rule known by its products in the working precision places a wall no better than $`\varepsilon\|\mathbf{R}\|/\lambda_{\min}`$, with the span or without (*What it shows*); only products in a wider type would change that. The span's point is made for each span: the held quadratic's rule point, with the span's columns in its border, and the span's fields by three to five of its solves. The count beside a span is not certified, as the rule point's is not.
- **Rule parts, the rest.** The rule block's setup is kept for a point's right-hand sides and made again at every point: from point to point only the columns' factor is held (a `SolveSetup` is the package's way to keep more). The count is not certified. A rule known by its products in the working precision is left at what its term rounds. Declined, as by the package's direct method: a rule over variable fields, couplings that do not compose.
- **On a device** a wall's span, rule parts and the dense solve are made on the host whole, and so are the rounds beside couplings (*On a device*, which has what else is left there).
- **In the dual solves' hook** a slot with a projector of its own (`_slotProjector`) is declined, though equalities are solved here; none occurred in the 72 dual solves.
- **No positive entry in the diagonal beyond 256 free rows** is declined (the dense solve takes it below that).
- **With a wall the bases are not held.** The span's columns stand beside the basis as equalities and change with every solve, so the basis and the factor are made again. The basis of the families' columns alone could be held, and the span's columns joined behind it, as the package's basis joins a written column behind the held ones.
- **The certificate** has none for five programs spread over sixteen decades, none beyond 256 free rows where the rows raised and the columns outnumber the rows, and the span's values are not certified beyond their signs (the package's `_wallCount` is).
- **The wide core** is summed over the entries that are not zero (`coreByEntries`), 2 to 2.5 times faster than the whole products on real columns and fifty times on complex ones; the package's `_wideCore` (its pull request 56) is that sum and takes both copies' place once it is merged. In a dual solve the core is linear in the multipliers, so the families' wide cores on the basis could be formed with the basis and only added at a point.
- **As many independent columns as rows, on 17 to 256 free rows.** The default makes the basis and a point, finds more than half the rows raised, and only then goes to the dense solve: 1.8 to 6.3 times `solve(q)` at 20 to 64 rows, where the dense solve alone is 0.8 to 4.3. The columns' rank could be told from their Gram matrix before the basis is made. (The stored columns' number does not tell it: at the dual solves' points of 20 variables there are 38 and no row is raised.)
- **A written column** makes the package's basis join it behind the held columns, whose part of `L` stays. The factor is made again whole here; only the new columns need the triangular solve.
- **Points of a dozen or twenty rows** cost the factored form a third more than they did before the parts beyond a diagonal and groups, the sets of groups and the device's code were built: 0.165 ms for a held point of twenty rows where it was 0.125, and 0.213 with a round for 0.154 (*What it costs*, the table by commits). The dual solves' slots are of that size. Where it goes has not been profiled.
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
- `_spanMeasure` in the working precision (*Inside dual solves*; `spanColumns.jl` reproduces it).
- With rule parts the direct method could hold equalities, and with them the wall's span, by taking their columns into the border as here; and the span's arithmetic beside rule parts could split as the errors do here, the rule's term in the working precision and the rest in the extended one (*The wall's span*, with rule parts: built here on that split).
- *Refinement beside equalities near a wall.* A solution rounded to the working precision leaves the equalities' set by $\varepsilon$ of its length, and its residual for the stored quadratic then holds what the multipliers and the stiff cores make of that. Taken at the solution moved onto the set in the wide type, with the correction the move plus the solve, one round reaches $0.2\varepsilon$ where rounds on the residual at the rounded solution kept none and left $10^{5}$ to $10^{6}\varepsilon$ (*What it shows*, near a wall; `tests.jl`, "rounds beside equalities near a wall"). Whether the package's refinement takes its residual on the set was not checked.
- *A defect met on the way.* `solve(q; wall, method = ConjugateGradient(Float64))` on a mixed quadratic with a rule term throws `DimensionMismatch` ("the rule term on block 1 has a parameter of size 6; the block has size 12") in `_restricted`, which rebuilds the realification with the realified rule's parameter (the photonic shape of `test/test_mixedRules.jl` with any wall; `wallExamples.jl` records it in its last column). `Equalities` beside a rule on mixed fields would take the same path.
- *Where a solve's time is.* The basis is 0.7 of `solve(q)` and about three quarters of the basis is the error-free remainders over the rows (*Groups that share no row*): what the merged solve costs made at the call is the package's basis, and it inherits whatever that pass gains.
- The tests and two scripts load the package's own test helpers (`packageExamples.jl`: what `test/runtests.jl` does before it includes `test/helpers.jl`, that file, and `photonicData` out of `test/test_mixedRules.jl`). If those move, that file is the one place to follow them.

What it reads of the package: the stored parts (`q.offsets`, `_couplingsOn`, `_applyCouplings!`), the pointwise factorization (`_factorPointwise`, `_transform`, `PointwiseFactorization`), the realification (`_realification`, `isMixed`); with rule parts the quadratic without its groups and its kept setup (`_explicitPart`, `_solveKeepingSetup!`, `_directSolve!`, `DirectSolve`, `Workspace`, the setup's `negativeCount`), the errors' parts (`_pointwiseErrors!`, `_applyRules!`), the rule types that it tells apart (`DenseRule`, `DensePortRule`, `_RealifiedRule`) and the refusals that it takes as its own (`RuleUnsupportedError`, `RuleCouplingError`); the basis (`_groupBasis!`, `_HeldBasis`, `_heldFor`, `_basisParts`, `_equalitiesBeside`, `_equalityColumns`, `_unitColumns`, `_unitScales`, `_onUnitColumns`, `_gramNorms`, `_columnScales`, `_columnWeights`, `_stiffnesses`, `_takeApart`, `_changedColumns`, `_evenColumns`, `_leftRounding`, `_LEFT_TO`); the wall (`_wallSpan`, `_wallBasis`, `_heldToSpan`, `_wallSchur`, `_wallRefined`, `_wallVectors`, `_stationaryMeasure`, `_offSpan!`, `_orthonormalColumns`, `_extended`, `normBound`); the equalities' projector (`_equalityProjector`, `_projectorIn`, `_ontoEqualities!`); a quadratic's blocks by themselves (`retract`); and `extendedType`, `_addTimes!`, `_addTwiceTimes!`, `_refinedErrors`, `_countWithin`, `_isCertain`, `hermitianInertia`, `_supportRows`.

## Running it

From the repository's root, with an environment that has Quadratics by path (the playground's experiments environment for `dualSolves.jl`), and for `tests.jl`, `ruleExamples.jl`, `wallExamples.jl` and `costParts.jl` the packages of the package's test helpers as well (Adapt, GenericLinearAlgebra, JLArrays):

```
julia --project=ENV experimental/mergedFactor/tests.jl
julia --project=ENV experimental/mergedFactor/accuracy.jl spread|lines|signs OUT [SEEDS]
julia --project=ENV experimental/mergedFactor/points.jl OUT EVERY FILE...
julia --project=ENV experimental/mergedFactor/cost.jl sizes [n:F ...]
julia --project=ENV experimental/mergedFactor/cost.jl points FILE...
COLUMN_FACTOR_PLAYGROUND=ROOT BLAS_THREADS=4 MERGED_ROUNDS=0|1 WIDTHS="(1e-5,)" \
    julia --threads=4 --project=ENV experimental/mergedFactor/dualSolves.jl OUT own joint
julia --project=ENV experimental/mergedFactor/guardReadings.jl spread|lines|signs SEEDS
julia --project=ENV experimental/mergedFactor/certifiedCounts.jl
julia --project=ENV experimental/mergedFactor/crossover.jl
julia --project=ENV experimental/mergedFactor/spanColumns.jl [FILE]
julia --project=ENV experimental/mergedFactor/ruleExamples.jl [OUT]
julia --project=ENV experimental/mergedFactor/wallExamples.jl [OUT]
julia --project=ENV experimental/mergedFactor/costParts.jl [parts] [walls]
julia --project=ENV experimental/mergedFactor/devices.jl
QUADRATICS_CUDA=true julia --project=CUDAENV experimental/mergedFactor/devices.jl
QUADRATICS_CUDA=true julia --project=CUDAENV experimental/mergedFactor/deviceCost.jl sizes [n:F[:T[:once]] ...]
julia --project=ENV experimental/mergedFactor/deviceCost.jl counts
julia --project=CUDAENV experimental/mergedFactor/deviceKernels.jl [n:k[:T] ...]
```

(`CUDAENV`: an environment with CUDA.jl beside the others, as the package's own device tests take one; `devices.jl` and `deviceCost.jl counts` run without it on JLArrays.)

(`MERGED_SAMPLES=FILE` on the dual solves' line keeps solves of a caller's columns for `spanColumns.jl`.)

The records of the tables are in `results/`. The points' files are those of the session of 2026-12-23 (`deviceTests/logs/session-2026-12-22/basis-2026-12-23/families/results/points` on Sean's machine), not in the repository.
