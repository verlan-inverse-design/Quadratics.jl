# The solves by products on the columns' complement

A prototype of W32 of the plan (`docs/plans/plan.md`, §5.12), which proposes this form for RS19 (`docs/plans/restructure.md`, §5, 18). Nothing in the package loads this folder, and CI does not run its tests. It is built from the package's own functions; where one did not serve as it is, the code says "Misfit" and *What did not fit* below lists it.

**The problem.** Conjugate gradients on a quadratic with stiff cores have the cores in the operator and in the scale of the residual. Beside rule parts no stiff column is held, and solves report `:converged` with a wrong $\mathbf{x}$ (defect 5, `restructure.md`, §2.6).

**The idea.** With $`\mathbf{Q}_{E} = [\mathbf{Q}_{F}\ \mathbf{Q}_{U}]`$ the merged solve's orthonormal factor of the equalities' and the groups' columns, the quadratic without its groups, $\mathcal{P}$, is all that acts on the complement of $`\mathbf{Q}_{E}`$. The columns' block $\mathbf{H}$ is small, holds the cores and is formed in twice the working precision; the iteration runs on its Schur complement $\mathbf{K}$, in which there is no core; and the merged solve's rounds, on the errors of the quadratic as stored, refine the result.

| file | what it holds |
|---|---|
| `complementProducts.jl` | the module `ComplementProducts`: `complementSetup`, `complementSolve`, `complementCheck` |
| `common.jl` | loads the package's test helpers and `mergedProgram` |
| `tests.jl` | its tests against dense references, run by hand (92, all pass) |
| `measureDefect.jl` | measurement 1: defect 5's quadratics; `large`, `alone` for larger ones |
| `measureAlone.jl` | a rule known by its products alone, every product of the rule counted |
| `measurePrograms.jl` | measurement 2: programs without rule parts; `signed` for an indefinite diagonal |
| `measureCheck.jl` | measurement 3: the definite check by products |
| `measureFields.jl` | what the setup takes once, and a right-hand side after it |

From the repository's root, `ENV` an environment with the test dependencies; the tables go to the screen and, with every solve, to files in the directory that `W32_OUTPUT` names:

```
julia --threads=2 --project=ENV experimental/complementProducts/tests.jl
julia --threads=2 --project=ENV experimental/complementProducts/measureDefect.jl [large | alone]
julia --threads=2 --project=ENV experimental/complementProducts/measureAlone.jl
julia --threads=2 --project=ENV experimental/complementProducts/measurePrograms.jl [signed]
julia --threads=2 --project=ENV experimental/complementProducts/measureCheck.jl
julia --threads=2 --project=ENV experimental/complementProducts/measureFields.jl
```

The seeds are in the scripts. Errors are those of $\mathbf{x}$ relative to its length, in $\varepsilon$, against a solution in BigFloat. Three numbers with slashes are the least, the median and the most. Products are those with $\mathbf{A}$ or $\mathcal{P}$, the setup's and the certificates' among them. "Merged" is `DirectSolve(T; merged = true)`. No times were taken: the machine was shared.

## What it shows

**The accuracy no longer depends on the cores.** In every measurement where $\mathbf{A}$ is definite and the inner iteration converges, the error is that of the merged direct solve, a few tenths of $\varepsilon$ at the median. It costs more products than the conjugate gradients take today, one and a half to three and a half times as many at the medians, and up to five and a half times without a preconditioner.

**1. Defect 5** (`measureDefect.jl`): 56 quadratics at each set of cores, 13 or 15 rows, real and complex. `solve(q)` reproduces the defect as reported: 24, 23 and 22 `:converged`. One of the 24 has an indefinite $\mathbf{A}$, which it does not say. All the other solves that report `:negativeCurvature` are right to.

| cores | $\mathbf{A}$ | way | right status | error | products |
|---|---|---|---|---|---|
| $10^{10}, 10^{5}, 1$ | definite | `solve(q)` | 23 of 23 | 1.6e13 / 4.7e14 / 3.7e15 | 10 / 13 / 19 |
| | | merged | 23 of 23 | 0.15 / 0.21 / 0.33 | 4 / 4 / 5 |
| | | complement | 23 of 23 | 0.15 / 0.21 / 0.35 | 36 / 36 / 50 |
| | | the same, no rounds | 23 of 23 | 1.1 / 3.4 / 390 | 19 / 24 / 26 |
| | indefinite | `solve(q)` | 32 of 33 | | 9 / 13 / 17 |
| | | complement | 33 of 33 | | 12 / 19 / 23 |
| $10^{5}, 10^{2}, 1$ | definite | `solve(q)` | 23 of 23 | 2.4e4 / 9.3e8 / 7.2e9 | 16 / 19 / 23 |
| | | merged | 23 of 23 | 0.14 / 0.22 / 0.29 | 4 / 4 / 5 |
| | | complement | 23 of 23 | 0.14 / 0.22 / 0.29 | 36 / 36 / 50 |
| | indefinite | `solve(q)`, complement | 33 of 33 each | | 10, 19 (medians) |
| $1, 1, 1$ | definite | `solve(q)` | 22 of 22 | 2.2 / 100 / 3.2e4 | 13 / 16 / 19 |
| | | merged | 22 of 22 | 0.15 / 0.22 / 0.32 | 4 / 4 / 5 |
| | | complement | 22 of 22 | 0.15 / 0.22 / 0.32 | 36 / 36 / 52 |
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

(Two and six decades apart where they differ, medians where one number stands.) The merged direct solve has 0.13 / 0.21 / 0.49 and 4 or 5 products on them all, and is the one to take here: $\mathcal{P}$ is a diagonal, and conjugate gradients have no business but as a comparison. Conjugate gradients at a tolerance of $10\varepsilon$ have the same errors: what limits them is the form that they solve, not the tolerance. Without rounds the complement takes 17 products and its median error is 1.2 to 100 with a worst of 2.1e4 (2.1e3 as the median at cores of one over two decades): that is the inner tolerance. Rounds on the form before those on the quadratic (`formRounds`) add products and gain nothing.

**Where the diagonal is indefinite and the columns make up for it** (`signed`: two rows below zero, each with a column of core one near its unit vector; of 96 programs, 28 are indefinite by the merged solve and left out):

| way | right | error | products |
|---|---|---|---|
| conjugate gradients | 64 of 68 | 3.1e5 / 2.8e8 / 4.7e10 | 137 / 283 / 882 |
| the same, preconditioned by $\lvert\mathbf{D}\rvert$ | 68 of 68 | 79 / 2.4e6 / 2.3e10 | 19 / 25 / 61 |
| merged | 68 of 68 | 0.11 / 0.21 / 0.42 | 4 / 4 / 5 |
| complement | 64 of 68 | 0.11 / 0.21 / 0.42 | 156 / 389 / 670 |
| the same, preconditioned by $\lvert\mathbf{D}\rvert$ | 68 of 68 | 0.11 / 0.21 / 0.29 | 31 / 36 / 45 |

The default preconditioner, `:auto`, takes none beside a diagonal with an entry below zero. (In the first and fourth lines the errors and products are of the solves that converged.) The four that do not converge, in either, run out of 1000 iterations and say so.

**3. The definite check** (`measureCheck.jl`): 704 quadratics, each kind with its least eigenvalue at $\pm10^{-1}$, $\pm10^{-4}$, $\pm10^{-8}$ and $\pm10^{-11}$, by the reference. "On $\mathbf{A}$" are the package's checks. No check gave a wrong verdict. Right and open, over the eight values:

| | split on $\mathbf{A}$ | Lanczos on $\mathbf{A}$ | complement, split | complement, Lanczos |
|---|---|---|---|---|
| programs, 256 | 183, 73 | 256, 0 | 208, 48 | 200, 56 |
| rules, a core of 1, 224 | 223, 1 | 189, 35 | 208, 16 | 188, 36 |
| rules, a core of $10^{10}$, 224 | 27, 197 | 25, 199 | 208, 16 | 188, 36 |

- *Beside rule parts with a stiff core* the checks on $\mathbf{A}$ decide next to nothing, not even a least eigenvalue of $0.1$, after 130 to 690 products at the median for the split. The complement's verdicts and products are those at a core of one: all right down to $\pm10^{-8}$, for 370 products at the median where definite and 120 to 130 where not. At $\pm10^{-11}$ the split decides 20 of 28, a definite one in 2100.
- *It loses on programs with a negative core.* All its 48 open verdicts there have a least eigenvalue of $\pm10^{-8}$ or $\pm10^{-11}$ and a group of negative cores. $\mathbf{H}$ is then nearly singular itself, and the allowance for $\mathbf{K}$, that of $\mathbf{H}$ times $`(1 + \lVert\mathbf{H}^{-1}\mathbf{B}^{\dagger}\rVert)^{2}`$, is larger than the eigenvalue. Lanczos on $\mathbf{A}$, which counts signs, decides them all, in half the products or fewer.
- *The certificate is an allowance, not a proof*: `units` is the split certificate's, and no bound was derived for $\mathbf{H}$'s and $\mathbf{K}$'s formation.

**What a right-hand side takes** (`measureFields.jl`; fields, cores to $10^{10}$, 300 rows, and 66 or 68 with rules):

| | columns, $p$ and $m$ | setup, once | iterations | products | conjugate gradients' products | $`\lVert\mathbf{Q}_{E}^{\dagger}\mathbf{Q}_{E} - \mathbf{I}\rVert/\varepsilon`$ |
|---|---|---|---|---|---|---|
| programs | 0, 6 | 12 | 6 / 6 / 8 | 12 / 12 / 16 | 17 / 19 / 21 | 5 to 7 |
| programs | 2, 6 | 14 | 6 / 6 / 8 | 14 / 14 / 19 | 19 / 21 / 23 | 2 to 8 |
| rules | 2, 3 to 8 | 8 to 18 | 16 / 20 / 37 | 24 / 28 / 48 | 26 / 37 / 50 | 2 to 6 |

After the setup a field takes fewer products than the conjugate gradients take today: the products that the form adds are the setup's, once a point. On the rules the fields' errors are 0.18 / 0.22 / 0.29, beside 2.2e3 / 1.9e4 / 1.2e5.

## Whether it replaces the three

`stiff.jl`, `restricted.jl` and `wallProducts.jl` hold stiff columns, equalities and the wall's span each with a way back of its own.

- *Stiff columns*: yes. Every column is held, there is no threshold, and rule parts are no exception.
- *Equalities*: yes, as $`\mathbf{Q}_{F}`$, with one part of `restricted.jl` kept: the restricted quadratic and its held preconditioner are what $\mathbf{K}$ runs on here, and became the operator of all three rather than going away.
- *The wall's span*: not run. The prototype holds no span and no deflated directions. That they are further columns of $\mathbf{Q}$ is the plan's argument, not a measurement, and the case to fear is the check's loss above: a span's small matrix is nearly singular by its purpose.

For RS19 this suggests: the factor of equalities and columns kept with the columns; $\mathbf{B}$, $\mathbf{H}$ and the held preconditioner once a point; one elimination and one way back, in the wide type; and one certificate, the estimate of the outermost rounds, with the status taken from it and not from a residual relative to $\lVert\mathbf{A}\rVert$.

## What did not fit

- `_restricted` takes a product with every held column, $\mathbf{B}$'s among them, and has no argument for them: the setup takes $p + 2m$ products where $p + m$ would do.
- `_restricted` lays the equalities out on every row and holds the pointwise part's difference as one dense group. The sets of columns that share no row (`_columnSets`), which the plan wants kept, are lost in the iteration.
- `_explicitErrors` reads the rule parts as a list and fails without any; `_refinedErrors` is used there (`_wideErrors`).
- `_ruleErrors`, `_ruleStoredSplit` and `_storedErrors` are one split of the errors, each for its own point's type; `_formErrors` and `_storedErrors` here are that split again.
- `_refinedRounds` refines one vector, so that right-hand sides are solved one by one and the iteration's blocks are lost.
- `_setupInexact` and `_inexactStatus`, the plan's status, are a `DirectSolve`'s and relative to $\lVert\mathbf{A}\rVert$, which is defect 5 again: the status is the estimate's.
- `_negativeCurvatureSolve!` reads its direction off a deflation space and leaves the equalities' multipliers in the residual: `_result` takes `_solutionCertificates`.
- `_pointGram` was not needed: `_heldPreconditioner` forms the same matrix, and inverts it through eigenvalues.
- `_softDirection` and `_complementDirection` turn a negative curvature of $\mathbf{H}$ or $\mathbf{K}$ into a direction of $\mathbf{A}$'s, for which no function was found.

## What is open

- *The span and the deflated directions* as columns, above.
- *The check where the columns' block is nearly singular.* An idea, not tried: check $\mathbf{A} - \delta$ and $\mathbf{A} + \delta$ in this form, with the allowance as the shift, so that it is not multiplied by $`\mathbf{H}^{-1}`$.
- *The preconditioner* beside an indefinite $\mathcal{P}$: `:auto` should see that the columns hold its negative directions, or take $\lvert\mathbf{D}\rvert$.
- *Many columns.* At level two $m$ is about $n$, and the complement small or empty: the solve is then the merged one, and the prototype refuses nothing and measures nothing there. The largest $m$ here is 8.
- *Not run*: the accuracy's three sets of 298 and the points of dual solves (measurement 2 names both), photonic data, a device, and high precision types.
- *On a device* the iteration, $\mathbf{B}$, $\boldsymbol{\Pi}$ and the way back are products and thin products; $\mathbf{H}$, its factorization and eigenvalues and the triangular solves are the host's. The prototype itself is for the host: `complementSetup` indexes $`\mathbf{Q}_{E}`$ and forms its arrays there.
