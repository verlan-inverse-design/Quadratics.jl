# Families that depend on each other, combined before the solve

A prototype. Nothing in the package loads this folder, and CI does not run its tests. The session on W27 of the plan (`docs/plans/plan.md`, §5.8 to §5.10) starts from it.

**The problem.** Where two or more constraint families are heavy beside $\mathbf{D}$ and depend on each other, what each of them brings to a solution is large and nearly cancels, and the rounding of the large parts is the solution's error. The package answers with one basis for the columns of each factor group, and with refinement in twice the working precision against the quadratic as it was given (developer notes §6, "The columns' basis" and "Terms that cancel").

**The idea** (Sean's, 2026-12-26). The solve works on a factored form of its own, beside the families', which stay as they are. In it, heavy families that depend on each other are combined into factors that do not, so that nothing large is left to cancel. Blocks are coupled only where the solution is built.

| file | what it holds |
|---|---|
| `familyForms.jl` | the module `FamilyForms`: `formBasis`, `independentFactors`, `independentForms`, `solveForms` |
| `tests.jl` | its tests, run by hand |
| `measure.jl` | the table below; with `times`, the times |

From the repository's root:

```
julia --project=. experimental/familyForms/tests.jl
julia --project=. --threads=4 experimental/familyForms/measure.jl
julia --project=. --threads=4 experimental/familyForms/measure.jl times
```

## What it does

1. **On each support, independent factors.** The families' columns are taken one after another, the heaviest first. One that is mostly outside those before it joins them; of any other only the residual joins (`formBasis`). Their cores and offsets are added up on these columns in twice the precision, and the sum is factored as $`\mathbf{L}\boldsymbol{\Delta}\mathbf{L}^{\dagger}`$ (`independentFactors`). A direction that holds nothing beside $\mathbf{D}$ gives its force to the linear part.
2. **Across supports, combined forces.** The columns of different supports cannot be merged without coupling their blocks. There a heavy column that lies near the span of heavier ones gives its force to them, and keeps only its residual (`_byWeight`, `_forcesCombined`). Equalities take part as infinitely heavy columns.
3. **One small system** in the working precision for the forces and the few rows of $\mathbf{D}$ that need it (`solveForms`). It gives the solution or the fields, the number of negative eigenvalues, and an estimate of the solution's relative error: how far random errors as large as the rounding of the system's terms move it. A system that is singular to its rounding is reported as `:singular`, and a solution whose estimate is over 1/1000 as `:unsettled`.

`independentForms` stops after the first step and returns an ordinary `Quadratic`, which any method of the package solves. That is enough where the families that depend on each other meet on the same blocks.

## What it shows

**Where families depend on each other** (`measure.jl`). Errors of $\mathbf{x}$ in $\varepsilon$ against the exact solution, median and worst of 200 random quadratics a line, in Float64, beside a diagonal in [1, 2]. The families of the first table have three directions, or one where a single one is named. The package marked none of these solutions.

| one block of 8 rows | the package | the package on independent factors | `solveForms` |
|---|---|---|---|
| one in another's directions, both $10^{8}$ | 0.8, 100 | 0.8, 5.3 | 0.5, 1.0 |
| the same, both $10^{15}$ | 0.9, 47 | 0.9, 3.3 | 0.5, 1.2 |
| $10^{-8}$ of its length outside them, both $10^{8}$ | 1.1, 54 | 0.8, 2.4 | 0.5, 1.3 |
| the same, both $10^{15}$ | 1.0, 130 | 0.7, 2.0 | 0.5, 1.5 |
| one of $10^{8}$ in the directions of a family of $10^{15}$ | 0.7, 2.5 | 0.8, 2.5 | 0.5, 1.2 |
| one of $10^{15}$ in the directions of a family of $10^{8}$ | 1.3, 370 | 1.2, 26 | 0.6, 3.7 |
| one of $10^{15}$ in the directions of a family of $10^{4}$ | 1.3, 230 | 1.2, 47 | 0.6, 3.4 |
| two nearly opposite, $10^{8}$, that leave 1 | 1.0, 3.4 | 0.8, 2.3 | 0.5, 1.1 |
| the same, $10^{15}$ | no digit | 0.8, 2.0 | 0.5, 1.2 |
| five that cancel, $10^{8}$, and leave 1 | 1.1, 2.8 | 0.8, 2.3 | 0.5, 1.1 |
| the same, $10^{15}$ | no digit | 0.8, 2.3 | 0.5, 1.3 |
| two directions of $2^{30}$, and a light family in their span | $`2\times 10^{7}`$, $`1\times 10^{9}`$ | 0.7, 2.9 | 0.5, 1.2 |
| the same, $2^{40}$ | $`3\times 10^{10}`$, $`9\times 10^{12}`$ | 0.7, 4.2 | 0.5, 1.5 |
| the same, $2^{52}$ | no digit | 0.8, 17 | 0.5, 2.0 |

| across blocks, weights $10^{4}$, $10^{8}$ and $10^{12}$ | the package | refined by it | `solveForms` |
|---|---|---|---|
| three blocks of 8, a family across them in the span of two others | 0.2, 0.3 | all | 0.5, 8.5 |
| two blocks of 8, a family of one with $10^{-6}$ of its length on the other | 0.2, 0.4 | all | 0.5, 1.6 |
| 12 blocks of 6, one incident field, 6 families on 10 blocks each | 0.6, 7.3 | none | 0.4, 1.2 |
| the same with 14 families | 0.2, 0.3 | all | 1.3, 9.4 |

Where the package refines, in twice the precision against the quadratic as it was given, it is right to the last digit. `solveForms` comes near that without: no term of its solution is large.

**On random quadratics** of fourteen kinds, 400 seeds each (equalities, couplings, singular and opposite cores, scales far apart, rows without a diagonal; Float32, Float64 and complex). 4324 of them have a solution to twice the working precision. The last two columns count solutions that were given without a mark, by their relative error:

| | quadratics | called singular | off by more than $10^{-3}$ | by more than $10^{-6}$ (single precision: $10^{-4}$) |
|---|---|---|---|---|
| the package, double precision | 2498 | 45 | 7 | 20 |
| `solveForms`, double precision | 2498 | 2 | 0 | 2 |
| the package, single precision | 1826 | 68 | 27 | 47 |
| `solveForms`, single precision | 1826 | 1 | 0 | 1 |

Of the 544 that are singular the package gives a wrong solution for 11, `solveForms` for none. Neither gave a wrong count of negative eigenvalues where the exact one is certain. The estimate of `solveForms` held the error of all but 6 of its 4321 solutions. What it misses has a condition number above $10^{25}$ in double precision and above $10^{10}$ in single.

**At the points of dual solves.** 912 quadratics, one from every outer step of 56 dual solves of subset-sum programs with 12 or 20 variables in two blocks: a form on each block and their sum, each held in a box of width $10^{-3}$ to $10^{-6}$. At the end a family is up to $`4\times 10^{15}`$ times as heavy as $\mathbf{D}$. Errors of $\mathbf{x}$ in $\varepsilon$, the medians of five sets of programs and the worst of all:

| | the package's `solve` | on independent factors | `solveForms` |
|---|---|---|---|
| the families on their own blocks, 455 points | 0.4 to 1.4, $`3\times 10^{4}`$ | 1.5 to 8.8, $`8\times 10^{5}`$ | 0.7 to 1.1, 490 |
| all of them in one group, 457 points | 1.4 to 5.5, $`5\times 10^{12}`$ | 0.8 to 1.2, 340 | 0.6 to 0.9, 380 |

All counts of `solveForms` were right, and its estimate held every error. The package's worst are solutions off by up to $10^{-3}$ of their size and reported as converged; the plan says where they come from, and why the dual solver's own solutions are right at the same points (§5.8, *The wall's span keeps them*).

**Times** in ms (four threads, a quiet machine; families of three columns at $10^{8}$, two of them in another's directions):

| blocks × rows, families | the package's `solve` | on independent factors | `solveForms` |
|---|---|---|---|
| 1 × 100, 8 | 0.3 | 2.8 | 3.9 |
| 1 × 1000, 8 | 0.6 | 24 | 32 |
| 4 × 200, 12 | 0.6 | 6.6 | 23 |
| 4 × 1000, 12 | 1.4 | 30 | 117 |
| 12 × 400, 17 | 1.3 | 8.5 | 231 |

Nothing here is written for speed. Most of the time goes to products in twice the precision, one column at a time, and in the second step over the rows of all blocks. The package has a kernel for such products (`_addTwiceTimes!`), and with the columns of each block compressed first the steps would work on as many rows a block as it has columns. Neither is tried.

## What was learnt on the way

- **A family's columns must not be rounded before all supports are combined.** The first version rounded each support's independent factors, then combined the forces. With three blocks of 8 and a family in the span of two others that lost $`8\times 10^{2}`$, $`8\times 10^{6}`$ and $`8\times 10^{10}\varepsilon`$ at the weights $10^{4}$, $10^{8}$ and $10^{12}$: a column rounded in its last bit is another column to the ones that depend on it. The factors stay in twice the precision until the end now. The same holds for any basis that is rounded on each support and then meets others.
- **The columns have to be taken by the weight that they still have beside those before them**, as in a pivoted factorization. By the number of their blocks, which would keep supports small, a light column hides a heavy one. By their own weights alone, a short residual becomes a cover for later columns, with large coefficients that hide them.
- **What is left of a column may meet more blocks than the column did**: those of the columns that cover it as well. It is one row of the small system, and not a dense group.
- **The small system's scaling decides which quadratics it can solve.** To bring every row's largest entry to one is not a unique scaling: where one row of $\mathbf{D}$ is light, all the forces can be scaled to that row alone, and then nothing tells them apart. By that scaling `solveForms` would call 188 of the 1826 quadratics in single precision singular; with the rows' sums brought to one it is 1.
- **An entry is zero by the rounding of all that went into it**, the terms that the elimination took off with the others. The factorization of the core first judged an entry by the families' own terms, and took pivots of pure rounding for directions. That put 88 of 784 points of dual solves off by more than $`10^{5}\varepsilon`$, all reported as converged, and no random quadratic showed it. A method for dual solves has to be tried on the quadratics that they produce.
- **A singular system need not show in its solution**: any of many solves it, and a refinement agrees with the one it is given. What the factorization makes of a random vector shows it.

## What is open

- **The rows of the small system.** Those of $\mathbf{D}$ below a hundredth of its largest entry stay in it, those that a coupling meets, and all of them where there are few. The system is dense, so that it is slow where these are many.
- **Speed**, as above.
- **The counts** have no bound on their rounding yet, so that they certify nothing.
- **When to combine.** The prototype treats every group and every heavy column. The angles and weights could say when it is needed.
- **Holding it from point to point.** The basis of step 1 depends on the columns alone, and `independentForms` takes one that is kept (`bases`). Step 2 follows the weights.
- **What it does not know**: the wall's span, block plans, rules, real and complex blocks together, devices, conjugate gradients.
