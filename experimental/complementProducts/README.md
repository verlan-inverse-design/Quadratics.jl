# The solves by products on the columns' complement

A prototype of W32 of the plan (`docs/plans/plan.md`, §5.12), which proposes this form for RS19 (`docs/plans/restructure.md`, §5, 18). Nothing in the package loads this folder, and CI does not run its tests. It is built from the package's own functions; where one did not serve as it is, the code says "Misfit" and *What did not fit* below lists it.

**The problem.** Conjugate gradients on a quadratic with stiff cores have the cores in the operator and in the scale of the residual. Beside rule parts no stiff column is held, and solves report `:converged` with a wrong $\mathbf{x}$ (defect 5, `restructure.md`, §2.6).

**The idea.** With $`\mathbf{Q}_{E} = [\mathbf{Q}_{F}\ \mathbf{Q}_{U}]`$ the merged solve's orthonormal factor of the equalities' and the groups' columns, the quadratic without its groups, $\mathcal{P}$, is all that acts on the complement of $`\mathbf{Q}_{E}`$. The columns' block $\mathbf{H}$ is small, holds the cores and is formed in twice the working precision; the wall's span and a caller's deflated directions are columns in it like the others; the iteration runs on its Schur complement $\mathbf{K}$, in which there is no core; and the merged solve's rounds, on the errors of the quadratic as stored, refine the result.

| file | what it holds |
|---|---|
| `complementProducts.jl` | the module `ComplementProducts`: `complementSetup`, `complementSolve`, `complementCheck` |
| `common.jl` | loads the package's test helpers and `mergedProgram` |
| `tests.jl` | its tests against dense references, run by hand (443, all pass) |
| `measureDefect.jl` | measurement 1: defect 5's quadratics; `large`, `alone` for larger ones |
| `measureAlone.jl` | a rule known by its products alone, every product of the rule counted |
| `measurePrograms.jl` | measurement 2: programs without rule parts; `signed` for an indefinite diagonal |
| `measureCheck.jl` | measurement 3: the definite check by products |
| `measureFields.jl` | what the setup takes once, and a right-hand side after it |
| `measureWall.jl` | the wall's span and the deflated directions: `solve`, `check`, `deflation` |

From the repository's root, `ENV` an environment with the test dependencies; the tables go to the screen and, with every solve, to files in the directory that `W32_OUTPUT` names:

```
julia --threads=2 --project=ENV experimental/complementProducts/tests.jl
julia --threads=2 --project=ENV experimental/complementProducts/measureDefect.jl [large | alone]
julia --threads=2 --project=ENV experimental/complementProducts/measureAlone.jl
julia --threads=2 --project=ENV experimental/complementProducts/measurePrograms.jl [signed]
julia --threads=2 --project=ENV experimental/complementProducts/measureCheck.jl
julia --threads=2 --project=ENV experimental/complementProducts/measureFields.jl
julia --threads=2 --project=ENV experimental/complementProducts/measureWall.jl [solve | check | deflation]
```

The seeds are in the scripts. Errors are those of $\mathbf{x}$ relative to its length, in $\varepsilon$, against a solution in BigFloat. Three numbers with slashes are the least, the median and the most. Products are those with $\mathbf{A}$ or $\mathcal{P}$, the setup's and the certificates' among them. "Merged" is `DirectSolve(T; merged = true)`. No times were taken: the machine was shared. The tables are of the form as it is now, with $\mathbf{H}$ in the wide type and errors not split (*The wall's span*, below), but for `measureDefect.jl large` and `alone` and `measureAlone.jl`, which were not run again after that change and are of the first version. They are of the prototype's base (`main` at e413873, of 2026-12-31), but for the two direct solves' columns of the wall's table (a) and what is said of them under it: those are of `main` at 9d5b8ea, after that day's mends of the merged solve (the developer notes' §9, "The merged solve in the package"), where the table's other two columns are the same to every digit shown. The merged solve's rows of the other tables were not run again there.

## What it shows

**The accuracy no longer depends on the cores.** In every measurement where $\mathbf{A}$ is definite and the inner iteration converges, the error is that of the merged direct solve, a few tenths of $\varepsilon$ at the median. It costs more products than the conjugate gradients take today, one and a half to three and a half times as many at the medians, and up to five and a half times without a preconditioner.

**1. Defect 5** (`measureDefect.jl`): 56 quadratics at each set of cores, 13 or 15 rows, real and complex. `solve(q)` reproduces the defect as reported: 24, 23 and 22 `:converged`. One of the 24 has an indefinite $\mathbf{A}$, which it does not say. All the other solves that report `:negativeCurvature` are right to.

| cores | $\mathbf{A}$ | way | right status | error | products |
|---|---|---|---|---|---|
| $10^{10}, 10^{5}, 1$ | definite | `solve(q)` | 23 of 23 | 1.6e13 / 4.7e14 / 3.7e15 | 10 / 13 / 19 |
| | | merged | 23 of 23 | 0.15 / 0.21 / 0.33 | 4 / 4 / 5 |
| | | complement | 23 of 23 | 0.15 / 0.22 / 0.48 | 30 / 36 / 49 |
| | | the same, no rounds | 23 of 23 | 0.22 / 0.67 / 3.7 | 19 / 24 / 26 |
| | indefinite | `solve(q)` | 32 of 33 | | 9 / 13 / 17 |
| | | complement | 33 of 33 | | 12 / 19 / 23 |
| $10^{5}, 10^{2}, 1$ | definite | `solve(q)` | 23 of 23 | 2.4e4 / 9.3e8 / 7.2e9 | 16 / 19 / 23 |
| | | merged | 23 of 23 | 0.14 / 0.22 / 0.29 | 4 / 4 / 5 |
| | | complement | 23 of 23 | 0.14 / 0.22 / 0.51 | 36 / 36 / 50 |
| | indefinite | `solve(q)`, complement | 33 of 33 each | | 10, 19 (medians) |
| $1, 1, 1$ | definite | `solve(q)` | 22 of 22 | 2.2 / 100 / 3.2e4 | 13 / 16 / 19 |
| | | merged | 22 of 22 | 0.15 / 0.22 / 0.32 | 4 / 4 / 5 |
| | | complement | 22 of 22 | 0.15 / 0.22 / 0.41 | 36 / 36 / 52 |
| | indefinite | `solve(q)`, complement | 34 of 34 each | | 8, 19 (medians) |

These quadratics have ten columns or so in 13 or 15 rows, so the complement is a handful of directions and the iterations flatter the form. On blocks of 30, 20 and 16 rows (`large`; 28 quadratics at each set, 24 or 25 of them definite) the error is the same, 0.36 at the most, for 35 / 45 / 58 products, beside 10 / 13 / 20 of `solve(q)` at cores to $10^{10}$, whose error is 5.6e13 or more, and 13 / 18 / 21 at cores of one, with a median error of 3.2e4. The counts are the same at every set of cores. Without a preconditioner (`alone`) they are about 95 / 120 / 150, beside 20 / 22 / 52 to 41 / 57 / 65.

**A rule known by its products alone** (`measureAlone.jl`). The merged solve's rule point solves the rule block by MINRES, and its result leaves those products out: it reports 4 or 5 where the rule multiplied some 300 columns. Counted in the rule, without a preconditioner, over the definite quadratics:

| pixels, cores to | way | right | error | columns the rule multiplied |
|---|---|---|---|---|
| 30, 1 | conjugate gradients | 8 of 8 | 2.5e4 / 1e5 / 2.7e5 | 21 / 24 / 24 |
| | merged | 8 of 8 | 0.21 / 0.25 / 0.49 | 290 / 290 / 320 |
| | complement | 8 of 8 | 0.21 / 0.24 / 1.4 | 53 / 64 / 70 |
| 30, $10^{10}$ | conjugate gradients | 8 of 8 | 5.2e13 / 4.5e14 / 1.5e15 | 12 / 15 / 22 |
| | merged | 8 of 8 | 0.23 / 0.24 / 0.31 | 290 / 320 / 320 |
| | complement | 8 of 8 | 0.23 / 0.26 / 0.5 | 53 / 65 / 70 |
| 200, 1 | merged | 4 of 4 | not known | 330 / 330 / 340 |
| | complement | 4 of 4 | 0.85 / 0.97 / 9.5 from merged | 70 / 74 / 82 |
| 200, $10^{10}$ | merged | 4 of 4 | not known | 330 / 330 / 340 |
| | complement | 4 of 4 | 1.5 / 1.6 / 3.7 from merged | 70 / 74 / 82 |

At 200 pixels there is no dense reference, and which of the two solutions the distance belongs to is not known. The other four quadratics of 200 pixels are indefinite. The complement finds a direction of negative curvature in all of them; the merged solve reports them `:converged`, as the manual says it may (no counts without a factorization); and the conjugate gradients find the direction at cores of one and report the same four `:converged` at $10^{10}$.

**2. Programs without rule parts** (`measurePrograms.jl`): 256, of 48, 300, 1000 and 3000 rows, six columns, zero or two equalities, diagonals over 2 and 6 decades. Every way reports every one `:converged`.

| cores to | way | error | iterations | products |
|---|---|---|---|---|
| 1 | conjugate gradients | 2.1 / 6.2 / 28 and 4.5 / 370 / 7.9e3 | 7 and 11 | 8 and 12 |
| | complement | 0.14 / 0.21 / 0.26 | 6 | 27 and 28 |
| $10^{4}$ | conjugate gradients | 91 / 1.4e3 / 8.7e3 and 82 / 2.7e3 / 2.1e5 | 10 and 14 | 13 and 15 |
| | complement | 0.15 / 0.21 / 0.28 | 6 | 29 and 28 |
| $10^{8}$ | conjugate gradients | 1.7e3 / 2.5e4 / 4.2e5 and 430 / 2.5e4 / 3.8e5 | 8 and 12 | 15 and 21 |
| | complement | 0.13 / 0.21 / 0.29 | 6 | 27 and 28 |
| $10^{12}$ | conjugate gradients | 1.4e3 / 2.9e4 / 1.5e6 and 1.5 / 1.8e4 / 1.3e6 | 6 and 10 | 16 and 20 |
| | complement | 0.13 / 0.21 / 0.27 | 6 | 26 and 27 |

(Two and six decades apart where they differ, medians where one number stands.) The merged direct solve has 0.13 / 0.21 / 0.49 and 4 or 5 products on them all, and is the one to take here: $\mathcal{P}$ is a diagonal, and conjugate gradients have no business but as a comparison. Conjugate gradients at a tolerance of $10\varepsilon$ have the same errors: what limits them is the form that they solve, not the tolerance. Without rounds the complement takes 17 products and its median error is 1.2 to 100 with a worst of 2.1e4 (2.1e3 as the median at cores of one over two decades): that is the inner tolerance. (Rounds on the errors of the form before those of the quadratic added products and gained nothing in the first version, and are gone.)

**Where the diagonal is indefinite and the columns make up for it** (`signed`: two rows below zero, each with a column of core one near its unit vector; of 96 programs, 28 are indefinite by the merged solve and left out):

| way | right | error | products |
|---|---|---|---|
| conjugate gradients | 64 of 68 | 3.1e5 / 2.8e8 / 4.7e10 | 137 / 283 / 882 |
| the same, preconditioned by $\lvert\mathbf{D}\rvert$ | 68 of 68 | 79 / 2.4e6 / 2.3e10 | 19 / 25 / 61 |
| merged | 68 of 68 | 0.11 / 0.21 / 0.42 | 4 / 4 / 5 |
| complement | 64 of 68 | 0.11 / 0.21 / 0.46 | 155 / 389 / 577 |
| the same, preconditioned by $\lvert\mathbf{D}\rvert$ | 68 of 68 | 0.11 / 0.21 / 0.29 | 31 / 36 / 45 |

The default preconditioner, `:auto`, takes none beside a diagonal with an entry below zero. (In the first and fourth lines the errors and products are of the solves that converged.) The four that do not converge, in either, run out of 1000 iterations and say so.

**3. The definite check** (`measureCheck.jl`): 704 quadratics, each kind with its least eigenvalue at $\pm10^{-1}$, $\pm10^{-4}$, $\pm10^{-8}$ and $\pm10^{-11}$, by the reference. "On $\mathbf{A}$" are the package's checks. No check gave a wrong verdict. Right and open, over the eight values:

| | split on $\mathbf{A}$ | Lanczos on $\mathbf{A}$ | complement, split | complement, Lanczos |
|---|---|---|---|---|
| programs, 256 | 183, 73 | 256, 0 | 256, 0 | 248, 8 |
| rules, a core of 1, 224 | 223, 1 | 189, 35 | 224, 0 | 196, 28 |
| rules, a core of $10^{10}$, 224 | 27, 197 | 25, 199 | 224, 0 | 196, 28 |

- *Beside rule parts with a stiff core* the checks on $\mathbf{A}$ decide next to nothing, not even a least eigenvalue of $0.1$, after 130 to 690 products at the median for the split. The complement's verdicts and products are those at a core of one: all right, for 380 to 400 products at the median where definite, 2300 at $10^{-11}$, and 140 where not.
- *Programs with a negative core* were its loss in the first version, 48 open verdicts at $\pm10^{-8}$ and $\pm10^{-11}$, as were 32 beside rule parts at $\pm10^{-11}$. There is none open now. $\mathbf{H}$ is nearly singular on such programs too, and the allowance for $\mathbf{K}$ was that of $\mathbf{H}$ in the working precision times $`(1 + \lVert\mathbf{H}^{-1}\mathbf{B}^{\dagger}\rVert)^{2}`$, with a $\mathbf{B}$ not yet projected. With $\mathbf{H}$ of the stored quadratic in the wide type and $\mathbf{B}$ projected it is that of $\mathcal{P}$'s products, about. Lanczos on $\mathbf{A}$, which counts signs, still decides the programs in fewer products (28 at the median, beside 184 where definite).
- *The certificate is an allowance, not a proof*: `units` is the split certificate's, and no bound was derived for $\mathbf{H}$'s and $\mathbf{K}$'s formation.

**What a right-hand side takes** (`measureFields.jl`; fields, cores to $10^{10}$, 300 rows, and 66 or 68 with rules):

| | columns, $p$ and $m$ | setup, once | iterations | products | conjugate gradients' products | $`\lVert\mathbf{Q}_{E}^{\dagger}\mathbf{Q}_{E} - \mathbf{I}\rVert/\varepsilon`$ |
|---|---|---|---|---|---|---|
| programs | 0, 6 | 12 | 6 / 6 / 8 | 12 / 12 / 16 | 17 / 19 / 21 | 5 to 7 |
| programs | 2, 6 | 14 | 6 / 6 / 8 | 14 / 14 / 19 | 19 / 21 / 23 | 2 to 8 |
| rules | 2, 3 to 8 | 8 to 18 | 16 / 20 / 37 | 24 / 28 / 48 | 26 / 37 / 50 | 2 to 6 |

After the setup a field takes fewer products than the conjugate gradients take today: the products that the form adds are the setup's, once a point. On the rules the fields' errors are 0.18 / 0.22 / 0.29, beside 2.2e3 / 1.9e4 / 1.2e5.

## The wall's span and the deflated directions

`complementSetup(q; wall, deflation)` takes both keywords as `solve` does. The span enters on the basis that `_wallBasis` makes of it, with its refusals; the directions to deflate enter orthonormal and on the equalities' set, dependent ones dropped. Together they are one factor group more whose core is zero, $`\mathbf{Q}_{E} = [\mathbf{Q}_{F}\ \mathbf{Q}_{U}\ \mathbf{Q}_{Z}]`$, and nothing after `_namedColumns` knows of them: the solve, the fields and the check are those of the other columns.

Two things of the first version had to change for a wall, for every column and not for the span's alone:

- $\mathbf{H}$ is $`\mathbf{V}^{\dagger}\mathbf{A}\mathbf{V}`$ of the quadratic as stored, in the wide type (beside a rule whose products are the working precision's, the rule's term in that). The first version formed $`\mathcal{P}\mathbf{Q}_{U}`$ in the working precision, whose rounding, $\varepsilon\lVert\mathbf{A}\rVert$, is the size of a wall's eigenvalue at $10^{-14}$ or more (by that argument: the first version was not run with a span).
- A round's errors go through the elimination whole. Split onto the factor, as the merged solve's rounds have them (`_splitErrors`), a stiff column's force $\boldsymbol{\sigma}$ leaves $`\varepsilon\lVert\mathbf{U}\rVert\lVert\boldsymbol{\sigma}\rVert`$ beside the stored columns, and $`\mathbf{H}^{-1}`$ divides it by the wall's eigenvalue. With the split, 82 of the 112 solves beside a core of $10^{20}$, 44 of the 56 with large weights and 8 of 56 others ended `:unsettled`, and others `:converged` with an error up to 1.6e5. Without it all converge, and the code is shorter.

`measureWall.jl` takes the instances of the tests of `wall` and `deflation` from their own generators, two seeds each: `wallQuadratic` ($n = 24$), the slots of `wallLagrangian` ($n = 24$; plain, with a group on every block, with equalities), `plantedQuadratic` ($n = 60$, two eigenvalues at the wall; alone and beside a stiff column of core $10^{10}$ or $10^{20}$), and the stress campaigns' `wallCase` and `heldWallCase` (in Float64). The distance is $`\lambda_{\min}/\lVert\mathbf{A}\rVert`$ without the stiff column (on the campaigns' quadratics, over the diagonal's largest entry); with it $`\lambda_{\min}/\lVert\mathbf{A}\rVert`$ goes down to $10^{-34}$. The span named is the exact eigenvectors, or those turned by $10^{-6}$, $10^{-3}$ and $0.1$. Not in them: the instance of "the wall's span eliminated" in `test_solve.jl`, which is written out in its testset, has no generator, and holds the wall's vector as a stored column, as the planted ones do. And the campaigns' quadratics have so few rows (3 to 9) that at these seeds the columns take all of them: there the form is the direct solve, and says nothing of the iteration.

**(a) The accuracy** (`measureWall.jl solve`). 34 solves of the point and of two fields in each cell: how many end `:converged`, then the median and the most of the error of $\mathbf{x}$, then of the fields' energies $`\mathbf{w}^{\dagger}\mathbf{A}^{-1}\mathbf{w}`$ relative to the exact ones, both in $\varepsilon$ and over the converged.

| span | distance | complement | conjugate gradients, `wall` | bordered, `wall` | merged, `wall` |
|---|---|---|---|---|---|
| exact | $10^{-2}$ | 34: 0.25 / 0.4, 0.14 / 0.66 | 34: 1.5 / 9e5, 1.3 / 238 | 34: 0.68 / 386, 0.82 / 5.2 | 34: 0.26 / 213, 0.15 / 0.66 |
| exact | $10^{-6}$ | 34: 0.2 / 0.41, 0.17 / 1.8 | 34: 0.75 / 1e6, 0.98 / 11 | 34: 0.52 / 178, 0.73 / 4.3 | 34: 0.22 / 149, 0.17 / 1.8 |
| exact | $10^{-10}$ | 34: 0.21 / 0.42, 0.17 / 2.9 | 34: 0.74 / 1e5, 1.1 / 16 | 30: 0.4 / 1, 0.76 / 9.1 | 30: 0.2 / 0.62, 0.17 / 5.6 |
| exact | $10^{-12}$ | 34: 0.18 / 0.46, 0.17 / 1.3 | 34: 0.78 / 9e5, 1.2 / 1350 | 29: 0.45 / 1.1, 0.82 / 9.5 | 29: 0.18 / 0.58, 0.17 / 0.69 |
| exact | $10^{-14}$ | 34: 0.17 / 0.63, 0.24 / 2.5 | 34: 0.64 / 9e5, 0.98 / 1e5 | 12: 0.47 / 0.6, 0.52 / 9.4 | 12: 0.22 / 0.34, 0.24 / 0.43 |
| $10^{-6}$ | $10^{-10}$ | 34: 0.21 / 0.42, 0.17 / 2.9 | 34: 0.66 / 7e5, 0.9 / 8.8 | 30: 0.45 / 1.3, 0.83 / 6.4 | 30: 0.2 / 0.6, 0.17 / 4.8 |
| $10^{-6}$ | $10^{-14}$ | 34: 0.17 / 0.6, 0.24 / 2.5 | 34: 0.68 / 8e5, 1.1 / 3e4 | 12: 0.44 / 0.96, 1 / 4.4 | 12: 0.22 / 0.34, 0.24 / 0.43 |
| $10^{-3}$ | $10^{-2}$ | 34: 0.24 / 0.4, 0.14 / 0.66 | 34: 1.3 / 3e6, 1.3 / 775 | 34: 0.6 / 348, 0.65 / 3.3 | 34: 0.26 / 230, 0.15 / 0.85 |
| $10^{-3}$ | $10^{-10}$ | 34: 0.21 / 0.42, 0.17 / 2.9 | 34: 5.2 / 2e6, 2.2 / 510 | 30: 0.44 / 1, 0.86 / 3.7 | 30: 0.2 / 0.42, 0.17 / 2 |
| $10^{-3}$ | $10^{-12}$ | 34: 0.19 / 0.46, 0.17 / 1.3 | 34: 2.7 / 7e6, 2.8 / 2e6 | 29: 0.59 / 1.4, 0.85 / 14 | 29: 0.18 / 0.44, 0.17 / 0.69 |
| $10^{-3}$ | $10^{-14}$ | 34: 0.2 / 2.6, 0.27 / 96 | 34: 7.2 / 1e8, 13 / 1e8 | 12: 0.53 / 1.2, 0.67 / 1.7 | 12: 0.22 / 0.34, 0.24 / 0.43 |
| $0.1$ | $10^{-2}$ | 34: 0.25 / 0.4, 0.14 / 0.66 | 34: 1.2 / 9e7, 1.4 / 2e4 | 34: 0.65 / 243, 0.72 / 4.8 | 34: 0.25 / 243, 0.14 / 1.1 |
| $0.1$ | $10^{-4}$ | 34: 0.2 / 0.37, 0.18 / 2.4 | 34: 484 / 4e8, 2 / 6e4 | 34: 0.5 / 197, 0.81 / 10 | 34: 0.2 / 189, 0.18 / 2.4 |
| $0.1$ | $10^{-6}$ | 34: 0.2 / 0.41, 0.17 / 1.8 | 34: 39 / 5e8, 2.7 / 1e5 | 34: 0.54 / 363, 0.92 / 11 | 34: 0.22 / 155, 0.17 / 1.8 |
| $0.1$ | $10^{-8}$ | 34: 0.21 / 0.44, 0.17 / 3.3 | 34: 545 / 1e7, 2.2 / 5e4 | 34: 0.53 / 175, 0.8 / 5.9 | 34: 0.24 / 198, 0.18 / 3.3 |
| $0.1$ | $10^{-10}$ | 34: 0.21 / 0.42, 0.17 / 2.9 | 34: 149 / 8e8, 2.2 / 3e8 | 30: 0.42 / 1.4, 0.8 / 6.4 | 30: 0.2 / 0.62, 0.17 / 2.7 |
| $0.1$ | $10^{-12}$ | 34: 0.2 / 7.5, 0.25 / 8 | 34: 44 / 7e9, 2.1 / 7e9 | 30: 0.43 / 0.99, 0.84 / 7.9 | 30: 0.18 / 0.44, 0.18 / 0.69 |
| $0.1$ | $10^{-14}$ | 34: 0.22 / 1360, 0.31 / 1350 | 34: 9.9 / 3e9, 4.6 / 3e9 | 12: 0.4 / 0.8, 0.82 / 2 | 12: 0.22 / 0.34, 0.24 / 0.43 |

- *The form has the accuracy of the merged solve*, at any distance and beside any core, wherever the span is good to $10^{-3}$: 0.6 at the most in $\mathbf{x}$ and 3.3 in the energies, but for a span turned by $10^{-3}$ at $10^{-14}$ (2.6 and 96). All 952 solves end `:converged`.
- *What it loses is a poor span very near the wall.* Turned by $0.1$, at $10^{-14}$, `wallQuadratic`'s errors are up to 1.4e3, in $\mathbf{x}$ and in the energies (seeds 1 and 2, real and complex), and at $10^{-12}$ up to 8. The direct solves do not lose there: they report `:singular` at $10^{-14}$, with an $\mathbf{x}$ good to 0.7. The reason is the order of the elimination: they take the complement out first and the span's Schur complement holds the wall, whatever the angle; here $\mathbf{H}$ goes first, and what the span misses of the wall's vector is left in $\mathbf{K}$. For an angle $\tau$ and a wall at $\theta$, $\mathbf{K}$'s least eigenvalue is about $\theta/(\theta + \tau^{2})$ of the next one, so that a span is good enough where $\tau^{2}$ is not far above $\theta$. (That is an estimate; the iterations below agree with it.)
- *The conjugate gradients with `wall`* have a median of a few units, and errors above 1e4 in 115 of 952 solves that report `:converged`; the worst are 7e9, a relative error of 1.5e-6 (`wallCase`, seed 2, a span turned by $0.1$, at $10^{-12}$). Their tolerance is the package's default.
- *The direct solves* report `:singular` for some definite quadratics, the same 123 of 952 each, all of them within their resolution of $`\varepsilon\lVert\mathbf{A}\rVert`$ ($`\lambda_{\min}/\lVert\mathbf{A}\rVert`$ of $1.5 \cdot 10^{-14}$ at the most). On the prototype's base the merged solve reported 162, ten of them not within it: `wallLagrangian` at a distance of $10^{-2}$ (seed 2 real, seeds 1 and 2 complex), solutions good to 0.2, with a span exact or not. On `main` since its mends of 2026-12-31 it reports none of those: all ten end `:converged`. Beside a core of $10^{20}$ the errors of $\mathbf{x}$ of both have a median near 90 and 100 and go to 520 and 490; the form's stay below 0.5.

**(b) The products**, over the seven distances; the conjugate gradients' point has their setup in it, and their two fields are solved at once:

| quadratics | span | setup | point | a field | conjugate gradients: point | a field |
|---|---|---|---|---|---|---|
| `wallQuadratic` | exact, $10^{-6}$ | 8 / 8 / 10 | 8 / 12 / 23 | 8 / 12 / 24 | 17 / 17 / 27 | 6 / 6 / 7 |
| `wallQuadratic` | $10^{-3}$, $0.1$ | 8 / 8 / 10 | 12 / 18 / 31 | 12 / 17 / 28 | 17 / 17 / 27 | 6 / 6 / 7 |
| Lagrangians | exact, $10^{-6}$ | 14 / 16 / 20 | 21 / 45 / 90 | 21 / 44 / 85 | 26 / 57 / 90 | 11 / 28 / 32 |
| Lagrangians | $10^{-3}$, $0.1$ | 14 / 16 / 20 | 21 / 57 / 166 | 21 / 56 / 149 | 36 / 59 / 88 | 11 / 28 / 32 |
| planted | exact, $10^{-6}$ | 14 / 16 / 16 | 14 / 21 / 30 | 14 / 21 / 28 | 27 / 35 / 35 | 8 / 10 / 10 |
| planted | $10^{-3}$, $0.1$ | 14 / 16 / 16 | 14 / 21 / 28 | 14 / 21 / 28 | 30 / 38 / 41 | 9 / 10 / 12 |
| campaigns' | exact, $10^{-6}$ | 6 / 6 / 6 | 6 / 9 / 12 | 6 / 8 / 12 | 13 / 19 / 19 | 6 / 6 / 6 |
| campaigns' | $10^{-3}$, $0.1$ | 6 / 6 / 6 | 6 / 9 / 12 | 6 / 8 / 12 | 13 / 19 / 19 | 6 / 6 / 6 |

The setup is once a point: two products a column, one an equality. A field takes 1.5 to 2.5 times the conjugate gradients' products at the medians, since every round solves again. A span turned costs the iteration as the estimate has it: on the Lagrangians at $10^{-14}$ a field takes 31, 70, 92 and 122 products at the median with the span exact, turned by $10^{-6}$, $10^{-3}$ and $0.1$, beside 37 at a distance of $10^{-2}$ and 28 of the conjugate gradients anywhere.

**(e) $\mathbf{H}$'s least singular value** $\sigma$ and the errors of the complement's solves, for every span but those turned by $0.1$:

| $`\sigma/\lVert\mathbf{A}\rVert`$ | solves | error of $\mathbf{x}$ | error of the energies |
|---|---|---|---|
| $10^{-4}$ to $1$ | 108 | 0.058 / 0.2 / 0.4 | 0.014 / 0.15 / 0.41 |
| $10^{-8}$ to $10^{-4}$ | 181 | 0.034 / 0.2 / 2.6 | 0.0091 / 0.18 / 96 |
| $10^{-12}$ to $10^{-8}$ | 119 | 0.047 / 0.17 / 0.42 | 0.017 / 0.16 / 2 |
| $10^{-16}$ to $10^{-12}$ | 99 | 0.04 / 0.17 / 0.63 | 0.0096 / 0.21 / 2.4 |
| $10^{-20}$ to $10^{-16}$ | 54 | 0.095 / 0.22 / 0.38 | 0.073 / 0.22 / 1.8 |
| $10^{-26}$ to $10^{-20}$ | 87 | 0.043 / 0.22 / 0.44 | 0.029 / 0.17 / 2.5 |
| $10^{-35}$ to $10^{-26}$ | 66 | 0.046 / 0.22 / 0.6 | 0.023 / 0.17 / 2.9 |

The error does not follow $\sigma$: $\mathbf{H}$ in the wide type is nearly singular by its purpose and does no harm, down to $\sigma$ at the wide type's own $\varepsilon$.

**(c) The definite check** (`measureWall.jl check`): right and open verdicts of 136 on each side of the wall, over the four spans. **No verdict of any method was wrong**, in 7616.

| distance | side | complement | `DirectEigen` | `InertiaCount` | `WallComplement` |
|---|---|---|---|---|---|
| $10^{-2}$ to $10^{-8}$, each | definite | 136, 0 | 136, 0 | 136, 0 | 84 to 112 right |
| $10^{-10}$ | definite | 116, 20 | 120, 16 | 120, 16 | 80, 56 |
| $10^{-12}$ | definite | 116, 20 | 116, 20 | 117, 19 | 80, 56 |
| $10^{-14}$ | definite | 112, 24 | 116, 20 | 48, 88 | 0, 136 |
| $10^{-2}$ to $10^{-8}$, each | not | 136, 0 | 136, 0 | 136, 0 | 112 to 116 right |
| $10^{-10}$ | not | 116, 20 | 120, 16 | 120, 16 | 112, 24 |
| $10^{-12}$ | not | 116, 20 | 119, 17 | 120, 16 | 112, 24 |
| $10^{-14}$ | not | 112, 24 | 118, 18 | 80, 56 | 112, 24 |

- The complement decides what `DirectEigen` decides, but for a few of the campaigns' large weights. All its open verdicts are $\mathbf{H}$'s, within the wide type's allowance: those beside a core of $10^{20}$ from $10^{-10}$ on, and of the large weights from $10^{-10}$ on. Among the methods by products it decides where `WallComplement` does not: 1776 of 1904 beside 1328.
- It takes more products to say definite: 131 / 299 / 1321 where $\mathbf{K}$ is checked, beside 20 / 108 / 297 of `WallComplement`, for $\mathbf{K}$'s check is a split certificate's. Beyond the wall it is $\mathbf{H}$ that says so in most cases (716 of 888), and the setup is all it takes, 6 / 14 / 20; `WallComplement` takes 20 / 110 / 287.
- The allowance is still no proof (`units`); the one of $\mathbf{H}$ is now the package's for the wall's span (`_termsRounding`), at eight times its count of operations.

**(d) The deflated directions** (`measureWall.jl deflation`): the instances of the tests of `deflation`, four seeds, real and complex; the errors of two fields, every solve `:converged`:

| quadratics | way | error without | with | setup | products of a field, without | with |
|---|---|---|---|---|---|---|
| `definiteOnS` | complement | 0.13 / 0.21 / 0.35 | 0.13 / 0.21 / 0.31 | 8, 12 | 14 / 17 / 23 | 7 / 9 / 13 |
|  | conjugate gradients | 0.39 / 0.94 / 13 | 0.36 / 0.86 / 1.4 |  | 9 / 10 / 10 | 8 / 8 / 8 |
| `positiveOnS` | complement | 0.12 / 0.22 / 0.37 | 0.12 / 0.23 / 0.5 | 7, 11 | 15 / 17 / 23 | 9 / 14 / 14 |
|  | conjugate gradients | 0.41 / 0.74 / 0.96 | 0.5 / 0.71 / 1.5 |  | 6.5 / 6.5 / 6.5 | 7.5 / 7.5 / 7.5 |
| Lagrangian | complement | 0.084 / 0.14 / 0.27 | 0.084 / 0.14 / 0.27 | 12, 14 | 54 / 60 / 72 | 48 / 55 / 69 |
|  | conjugate gradients | 35 / 68 / 3300 | 20 / 400 / 1300 |  | 24 / 28 / 30 | 24 / 28 / 30 |
| Lagrangian, wall | complement | 0.052 / 0.22 / 0.34 | 0.052 / 0.21 / 0.34 | 14, 16 | 45 / 51 / 58 | 46 / 50 / 57 |
|  | conjugate gradients | 0.68 / 10 / 39 | 0.84 / 3.2 / 36 |  | 41 / 42 / 46 | 41 / 42 / 46 |
| Lagrangian, equalities | complement | 0.14 / 0.19 / 0.34 | 0.14 / 0.19 / 0.25 | 14, 16 | 54 / 56 / 60 | 51 / 53 / 62 |
|  | conjugate gradients | 4.9 / 110 / 1400 | 5 / 36 / 610 |  | 27 / 29 / 30 | 28 / 28 / 30 |
| planted, wall | complement | 0.089 / 0.23 / 0.41 | 0.089 / 0.24 / 0.33 | 14, 18 | 14 / 18 / 21 | 14 / 18 / 22 |
|  | conjugate gradients | 26 / 560 / 870 | 12 / 360 / 650 |  | 19 / 19 / 19 | 20 / 20 / 20 |
| planted, the span deflated | complement | 0.089 / 0.23 / 0.33 | 0.089 / 0.24 / 0.33 | 10, 14 | 12 / 14 / 18 | 14 / 18 / 21 |
|  | conjugate gradients | 2e8 / 5e8 / 2e9 | 8e7 / 3e8 / 6e8 |  | 21 / 22 / 24 | 18 / 19 / 19 |

As columns they work, alone and with a span, and leave the error as it is. They save products where they are good directions and the quadratic is small ($n = 9$, two of nine directions: 17 to 9 and 17 to 14), and next to nothing where they are random ones, as in the tests on the Lagrangians; each costs two products of the setup. On the last line the wall's own span is given as directions to deflate, not as `wall`: the form does not distinguish the two, while the conjugate gradients, for which it is no span, keep errors of 1e8. (Its vectors are stored columns, so that the form has the wall in $\mathbf{H}$ without being told, as the line without shows.)

## Whether it replaces the three

`stiff.jl`, `restricted.jl` and `wallProducts.jl` hold stiff columns, equalities and the wall's span each with a way back of its own.

- *Stiff columns*: yes. Every column is held, there is no threshold, and rule parts are no exception.
- *Equalities*: yes, as $`\mathbf{Q}_{F}`$, with one part of `restricted.jl` kept: the restricted quadratic and its held preconditioner are what $\mathbf{K}$ runs on here, and became the operator of all three rather than going away.
- *The wall's span*: yes, as further columns with no core, with the numbers above: the merged solve's accuracy at every distance to $10^{-14}$ where the span is good to $10^{-3}$, no wrong verdict, and no code of its own but the one function that names the columns. It asks for $\mathbf{H}$ of the stored quadratic in the wide type and for rounds whose errors are not split. What it gives up: a field takes about twice the products of the conjugate gradients with `wall` at the medians, and up to five times with a span turned by $0.1$ at $10^{-14}$; and with such a span on `wallQuadratic` it loses up to four digits, where the order of `wall.jl`, the complement first, loses none. A caller whose span is that poor can turn it by one step of inverse iteration; that was not tried.
- *The deflated directions*: yes, as columns, and there is then no difference between a direction to deflate and one of the wall. They seldom pay for their two products each.

For RS19 this suggests: the factor of the equalities, the columns and the span kept with the columns; $\mathbf{B}$, $\mathbf{H}$ and the held preconditioner once a point, $\mathbf{H}$ from the stored quadratic in the wide type; one elimination and one way back, in the wide type; and one certificate, the estimate of the outermost rounds, with the status taken from it and not from a residual relative to $\lVert\mathbf{A}\rVert$.

## What did not fit

- `_restricted` takes a product with every held column, $\mathbf{B}$'s among them, and has no argument for them: the setup takes $p + 2m$ products where $p + m$ would do.
- `_restricted` lays the equalities out on every row and holds the pointwise part's difference as one dense group. The sets of columns that share no row (`_columnSets`), which the plan wants kept, are lost in the iteration.
- `_ruleStoredErrors` reads the rule parts as a list and fails without any; `_refinedErrors` is used there (`_wideErrors`), and `_quadraticErrors` takes one or the other.
- `_ruleErrors`, `_ruleStoredSplit` and the merged solve's `_storedErrors` split the errors onto the factor, which at a wall beside a stiff core loses digits, above; `_storedErrors` here leaves them whole. The merged solve's own errors of $\mathbf{x}$ beside a core of $10^{20}$ (a median near 100) may have the same cause; that is a guess, not looked into.
- No function adds columns without a core to a quadratic: `_heldToSpan` adds the span as equalities. `_namedColumns` makes the group, on every row, so that the sets of columns that share no row become one set where a span is named.
- `_callerDirections` is the conjugate gradients' and ends in their preconditioner's space; `_namedColumns` takes its two steps (onto the equalities' set, `_orthonormalColumns`).
- `_spanOnHost` serves as it is for all the columns, but not for none: the setup has a case for that.
- `_termsRounding` is the span's bound and is used for all of $\mathbf{H}$; `_spanGram`, `_wallSchur` and `_WallSetup` were not needed.
- `_refinedRounds` refines one vector, so that right-hand sides are solved one by one and the iteration's blocks are lost.
- `_setupInexact` and `_inexactStatus`, the plan's status, are a `DirectSolve`'s and relative to $\lVert\mathbf{A}\rVert$, which is defect 5 again: the status is the estimate's.
- `_negativeCurvatureSolve!` reads its direction off a deflation space and leaves the equalities' multipliers in the residual: `_result` takes `_solutionCertificates`.
- `_pointGram` was not needed: `_heldPreconditioner` forms the same matrix, and inverts it through eigenvalues.
- `_softDirection` and `_complementDirection` turn a negative curvature of $\mathbf{H}$ or $\mathbf{K}$ into a direction of $\mathbf{A}$'s, for which no function was found.

## What is open

- *A poor span near the wall*, above: refining it first, or the complement first for the span's columns alone, which would be a second elimination.
- *The span beside rule parts*: the setup takes it and the rule's term of $\mathbf{H}$ is then the working precision's where its products are; not measured.
- *A wall with columns that are not few beside the rows* is measured only at an empty complement (the campaigns' quadratics), where the inner solve still runs, on rounding alone.
- *The preconditioner* beside an indefinite $\mathcal{P}$: `:auto` should see that the columns hold its negative directions, or take $\lvert\mathbf{D}\rvert$.
- *Many columns.* At level two $m$ is about $n$, and the complement small or empty: the solve is then the merged one, and the prototype refuses nothing and measures nothing there. The largest $m$ here is 9.
- *Not run*: the accuracy's three sets of 298 and the points of dual solves (measurement 2 names both), photonic data, a device, and high precision types.
- *On a device* the iteration, $\mathbf{B}$, $\boldsymbol{\Pi}$ and the way back are products and thin products; $\mathbf{H}$, its factorization and eigenvalues and the triangular solves are the host's. The prototype itself is for the host: `complementSetup` indexes $`\mathbf{Q}_{E}`$ and forms its arrays there.
