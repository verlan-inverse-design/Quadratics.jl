# Families that depend on each other, combined before the solve

A prototype. Nothing in the package loads this folder, and CI does not run its tests. The session on W27 of the plan (`docs/plans/plan.md`, §5.8 to §5.10) starts from it.

**The problem.** Where two or more constraint families are heavy beside $\mathbf{D}$ and depend on each other, what each of them brings to a solution is large and nearly cancels, and the rounding of the large parts is the solution's error. The package answers with one basis for the columns of each factor group, and with refinement in twice the working precision against the quadratic as it was given (developer notes §6, "The columns' basis" and "Terms that cancel").

**The idea** (Sean's, 2026-12-26). The solve works on a factored form of its own, beside the families', which stay as they are. In it, heavy families that depend on each other are combined into factors that do not, so that nothing large is left to cancel. Blocks are coupled only where the solution is built.

| file | what it holds |
|---|---|
| `familyForms.jl` | the module `FamilyForms`: `formBasis`, `independentFactors`, `independentForms`, `solveForms` |
| `tests.jl` | its tests, run by hand |
| `measure.jl` | the table below; with `times`, the times |
| `fastForms.jl` | the module `FastForms`: the same method at speed, `formsSetup` and `solveFast` (*The fast form*, below) |
| `testsFast.jl`, `measureFast.jl` | its tests, run by hand, and its tables, stress test, times and scaling |
| `basisConditioning.jl` | what the skew of a group's basis costs the package's solve, and what a second pass in the working precision takes back (*In the package*, below) |
| `basisYardstick.jl` | the same as the families grow in number, to 50, beside an orthonormal basis of all their columns |
| `refinementLevels.jl` | the refinement's rounds and a flexible GMRES in their place, from the form's solve, on the stress test, the tables and the families |
| `coreLeaves.jl` | cores that cancel on a column that leaves the basis: how far the package's solved form is from the quadratic as stored, its tail over 30 000 programs, and one program's basis |

From the repository's root:

```
julia --project=. experimental/familyForms/tests.jl
julia --project=. --threads=4 experimental/familyForms/measure.jl
julia --project=. --threads=4 experimental/familyForms/measure.jl times
julia --project=. experimental/familyForms/testsFast.jl
julia --project=. --threads=4 experimental/familyForms/measureFast.jl tables stress times scaling
julia --project=. --threads=4 experimental/familyForms/basisConditioning.jl
julia --project=. --threads=4 experimental/familyForms/basisYardstick.jl [exact]
julia --project=. --threads=4 experimental/familyForms/refinementLevels.jl
julia --project=. experimental/familyForms/coreLeaves.jl [summary] [tails] [seed N]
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

## The fast form

Sean's questions of 2026-12-27: whether twice the precision is needed at all, since it was there to prove the principle; whether the sizes of the terms that cancel can say where it is; and how the method scales, a long setup being no objection. `fastForms.jl` is the prototype written again for them. What is of the columns alone is made once (`formsSetup`) and held. A point after that is solved in the working precision (`solveFast`), and only small matrices whose terms cancel are formed again in twice the precision.

**Where twice the precision is needed.** With every number in the working precision the method loses about $\varepsilon$ times the weight of the families, as the package does without its refinement (the tables' last column). What is lost is of two kinds, and neither is a product over the rows at a point.

1. *What a column leaves outside the columns that hold it.* A heavy column that lies in the span of others to its rounding has $\varepsilon$ of its length outside them, and a solution answers to that part times the column's weight. Formed in the working precision it is the rounding of a product. It is of the columns alone, so it is formed once, in twice the precision, when the basis is made, and is a column of the basis from then on. The coefficients of a column on the basis need no more than the working precision where they are used: their rounding moves the column inside the span of the columns that hold it, where the heavy families hold $\mathbf{x}$ themselves.
2. *The core on the basis and its factors, where their terms cancel*: cores that cancel each other, a core of low rank to its rounding beside a light family, a heavy column on lighter ones, offsets that disagree. These are small matrices. They are formed and factored in the working precision, with the sizes of the terms of every entry carried through the elimination, and again in twice the precision where a pivot's terms are more than 16 times what is left of it and what $\mathbf{D}$ holds along its column, or a force's terms more than 16 times the force and what the arguments bring against it (`_factored!`, `_factors`). Times $\varepsilon$, the same ratio is what the rounding may have taken, and it goes into the solution's uncertainty.

**What else is different from `solveForms`.**

- *One basis for the columns of all supports*, in the place of the forces combined at every point: which column lies in the span of which is of the columns alone as well. The columns are taken by the weights of the point that the setup is made at. At other weights the same basis serves, and the terms say where the order no longer fits: 1000 of the stress test's quadratics are solved on a setup made for other cores.
- *The factors' columns are never formed.* A factor is $`\mathbf{R}\mathbf{l}`$ for a column of $\mathbf{L}$, and the small system has $`\mathbf{L}^{\dagger}\mathbf{G}\mathbf{L}`$ with $`\mathbf{G} = \mathbf{R}^{\dagger}\mathbf{D}^{-1}\mathbf{R}`$ of the columns held. So nothing is rounded outside the span of the basis (the first lesson below), and a family across many blocks costs its own columns on each block, not a dense group.
- *Families that share no column of the basis keep cores of their own* (clusters), and blocks that no support joins are solved apart, each with a small system of its own (parts).
- A coefficient of pure rounding is dropped when the basis is made, so that far blocks are not joined by it.

What a point costs over the rows is $\mathbf{G}$, block by block, and a few products with $\mathbf{R}$, in the working precision and on columns that do not change. Each block's part is independent of the others'.

**Against the prototype** (`measureFast.jl tables`, 100 quadratics a line; errors of $\mathbf{x}$ in $\varepsilon$: the medians of the lines of each kind, and the worst of all their quadratics):

| | the package | `solveForms` | `solveFast` | never twice the precision | cores done in twice the precision |
|---|---|---|---|---|---|
| one block, a family in another's directions (7 lines) | 0.7 to 1.4, 350 | 0.5 to 0.6, 3.5 | 0.6 to 0.8, 6.3 | 0.6 to 1.1, $`1.7\times 10^{3}`$ | 0 to 58 % |
| one block, cores that cancel, or of rank two beside a light family (7 lines) | 1.0 to no digit | 0.5, 3.8 | 0.5 to 0.6, 1.4 | 0.7 to no digit | all |
| across blocks (12 lines) | 0.2 to 0.6, 7.3 | 0.3 to 1.1, 6.2 | 0.3 to 1.0, 4.0 | 0.3 to 1.2, 30 | 0 to 84 % |

Across blocks the working precision alone is nearly enough once the columns are on one basis: what the lines of the first kind lose without twice the precision is in the cores.

**Under stress** (`measureFast.jl stress`): 2000 random quadratics with the hard features at once (one to three blocks, two to six families whose columns are random, in the span of an earlier family's or $10^{-4}$ to $10^{-12}$ off it, weights from $10^{-2}$ to $10^{16}$, cores positive, of rank one, indefinite or the opposite of another's, a light row of $\mathbf{D}$), half of them on a setup made for other cores. Solutions given without a mark, by their relative error:

| | off by more than $10^{-3}$ | $10^{-6}$ | $10^{-10}$ | $10^{-13}$ | marked | median, in $\varepsilon$ |
|---|---|---|---|---|---|---|
| the package's `solve` | 40 | 135 | 232 | 301 | 963 | 0.9 |
| `solveForms` | 0 | 0 | 0 | 0 | 0 | 0.5 |
| `solveFast` | 0 | 0 | 0 | 1 | 0 | 0.5 |
| the same, always in twice the precision | 0 | 0 | 0 | 1 | 0 | 0.5 |
| the same, never | 0 | 52 | 223 | 369 | 281 | 2.5 |

The working precision alone is off by 100 times what twice the precision leaves at 595 of them. `solveFast` forms 1576 of 3738 cores again, and is as the wide type at all 595. Where it is not allowed to, its uncertainty marks every solution that is off by more than $10^{-3}$.

**At the points of dual solves**: 962 quadratics, one from every outer step of 63 dual solves of the playground's `dependentConstraints.jl` with 12 variables in two blocks, a form on each block and their sum, each held in a box of width $10^{-4}$ to $10^{-6}$. Condition numbers reach $`4\times 10^{15}`$, and a family is up to $`2\times 10^{15}`$ times as heavy as $\mathbf{D}$. Errors of $\mathbf{x}$ in $\varepsilon$, median and worst, and the solutions off by more than $`10^{5}\varepsilon`$ without a mark:

| | the package's `solve` | `solveForms` | `solveFast` | never twice the precision |
|---|---|---|---|---|
| the families on their own blocks, 475 points | 1.0, $`5\times 10^{6}`$; 4 | 0.8, 230; none | 0.9, 270; none | 26, $`1\times 10^{8}`$; 37 |
| all of them in one group, 487 points | 2.5, $`1\times 10^{11}`$; 26 | 0.8, 77; none | 0.9, 220; none | 21, $`9\times 10^{7}`$; 58 |

Four cores in five are formed in twice the precision there (771 of 962): a dual solve's cores are of low rank and far heavier than $\mathbf{D}$, which is what the rule looks for. They are of 8 to 22 columns. From one outer step to the next 72 to 75 % of the columns are the same entry for entry, and every column at one step in ten: a dual solve writes some of its families' columns at every step, so that there the setup is part of the point (*What is open in it*).

**Times** (ms, four threads, a quiet machine; `measureFast.jl times scaling`). The setup is not written for speed; a point is.

| blocks × rows, families | the package's `solve` | `solveForms` | the setup | `solveFast` | with one refinement and no estimate |
|---|---|---|---|---|---|
| 1 × 100, 8 | 0.8 | 7.8 | under 10 | 1.7 | 1.2 |
| 1 × 1000, 8 | 1.4 | 57 | 20 | 0.8 | 0.7 |
| 4 × 200, 12 | 1.3 | 43 | 10 | 0.9 | 0.8 |
| 4 × 1000, 12 | 3.5 | 226 | 90 | 1.5 | 1.1 |
| 12 × 400, 17 | 2.8 | 431 | 180 | 1.3 | 0.9 |

| | the package's `solve` | the setup | `solveFast` | with one refinement and no estimate |
|---|---|---|---|---|
| one block of $10^{3}$ rows, 24 columns | 1.4 | 0.02 s | 0.8 | 0.7 |
| $10^{4}$ | 7.2 | 0.13 s | 4.3 | 2.7 |
| $10^{5}$ | 77 | 2.1 s | 47 | 31 |
| $10^{6}$ | 1420 | 24 s | 615 | 426 |
| 8 blocks of 200 rows in pairs, 60 columns | 2.3 | 0.03 s | 1.1 | 0.9 |
| 32 | 6.9 | 0.10 s | 4.8 | 3.9 |
| 128 | 22 | 0.22 s | 20 | 17 |
| 512, 3840 columns | 103 | 1.1 s | 105 | 87 |
| 8 blocks of 200 rows in a chain, 27 columns | 0.9 | 0.04 s | 0.6 | 0.4 |
| 16 | 2.2 | 0.31 s | 1.4 | 1.1 |
| 32 | 4.3 | 2.2 s | 2.1 | 1.6 |
| 64, 237 columns | 12 | 18 s | 4.9 | 3.5 |

A point takes 0.4 to 1.0 times the package's solve, but for the smallest quadratic, of 100 rows, whose rows all stand in the small system (2.1 times), and it grows as the package's does: with the rows, and with the parts. `solveForms` takes 5 to 320 times as long. The solutions agree with the package's to $`4\times 10^{-16}`$ of their size on these quadratics.

**What is open in it.**

- *The setup.* It is dense over the rows of a part and slow (the chain of 64 blocks, 18 s). In the package it would be made from the groups' Gram matrix, which is kept already, with the products in twice the precision for the columns that are covered alone. And it has to be made in parts: a dual solve writes some of its columns at every outer step, and only their part of the basis should be made again, as the columns' basis is held now (`_HeldBasis`).
- *The small system* of a part is dense: a chain of thousands of blocks needs the block plan's order.
- *Equalities*, which `solveForms` has, rows without a diagonal, the certified count, and the rest of *What is open* below.
- *Fanning a solve out* (Sean, 2026-12-27): the products over the rows are independent block by block, and the parts' small systems of each other. Nothing here uses that yet.

## In the package

The first step of the plan's §5.10 is built (2026-12-27; developer notes §6, "The columns' basis", *The core where its terms cancel*, and §9 for the measurements). Where the sizes of the terms that a group's core on its basis was summed from say that the working precision has lost the group, the package forms and factors the core in twice the precision, from coefficients held to twice the precision, and solves on the group's independent factors. It is the fast form's rule with two differences: an entry that is stored counts with no terms, and the threshold is 1024 times what is left where the fast form has 16, so that an ordinary dense core stays as it is (a group formed again comes back on rotated columns, which the plan's next step is to spare). "The package" in the tables above is the package before that step. With it, by the same scripts (errors of $\mathbf{x}$ in $\varepsilon$, median and worst of 100 quadratics a line):

| one block of 8 rows | the package before | now | `solveFast` |
|---|---|---|---|
| two nearly opposite, $10^{15}$, that leave 1 | $`2\times 10^{14}`$, $`2\times 10^{16}`$ | 0.8, 2.0 | 0.5, 0.9 |
| five that cancel, $10^{15}$, and leave 1 | $`1\times 10^{16}`$, $`2\times 10^{18}`$ | 0.8, 1.7 | 0.6, 1.4 |
| two directions of $2^{30}$, $2^{40}$ and $2^{52}$, and a light family in their span | $`3\times 10^{7}`$ to $`8\times 10^{14}`$, $`1\times 10^{16}`$ | 0.7 to 0.8, 6.1 | 0.5, 1.3 |
| one in another's directions, or $10^{-8}$ outside them, both $10^{8}$ or $10^{15}$ (4 lines) | 0.9 to 1.0, 130 | 0.9 to 1.0, 79 | 0.6 to 0.7, 4.7 |
| one of $10^{15}$ in the directions of a family of $10^{8}$, of $10^{4}$ | 1.3 and 1.4, 350 | 1.3 and 1.4, 350 | 0.8 and 0.7, 6.3 |

The last line is not about weights (2026-12-27; `basisConditioning.jl`; developer notes §6, *What the basis's skew costs*). The same errors come at any weights and with every core in twice the precision. They follow the condition number of the factors' columns, whose Gram matrix the small system is, and grow with the family's size: a median of 1.2, 3.0, 6.6 and $8.7\varepsilon$ at 3, 8, 16 and 24 directions, and 350, 850, 670 and 290 at the worst. A second pass of the bordered solve in the working precision, which the package has for its refinement's corrections, leaves 0.8, 1.2, 2.3 and 2.5 at the median and 90, 73, 610 and 220 at the worst; a basis whose rule keeps a column as given only with half of its length outside those before it, where the rule is an eighth, leaves 7.6, 33 and 100 at the worst of the first three, and both together 4.5, 14 and 30. `solveFast` has the first of these levers in its six rounds of refinement, and is at 4.5 and 6.3 on the two lines for that. What skews the basis is its order: among columns of like stiffness it takes them as they come, and the one that leaves is the lightest, whatever its distance from the rest. With the columns of such a class taken by their distance to the span of those taken (a scratch copy of the package's source), the six lines of this table and the first that stood at 11 to $350\varepsilon$ at the worst come to 2.4 to 3.3, and the others do not move.

With many families the order is not all of it (`basisYardstick.jl`; developer notes §6, *As the families grow in number*). At 16 to 50 families of weights from 1 to $10^{15}$, three in five in the directions of earlier ones, the package's solve lost 6 to $140\varepsilon$ in the median and 340 to 13 000 at the worst, and with the order by distance, which it has since 2026-12-28, 3.5 to 54 and 110 to 1800: a heavy family in a lighter one's directions brings its own skew, and no choice among the families' columns mends that. On an orthonormal basis of all the columns, ordered by stiffness and with the core's entries right to their rounding, the same solve is at 1 to $4\varepsilon$ in the median and 9 at the worst, up to 50 families. A second pass leaves 1 to 8 in the median as the basis is. And the refinement's rounds, one solve in two passes on the errors of the quadratic as given in a wide type, bring every solution to 0.2 to $0.4\varepsilon$ in two or three solves wherever the form's solve is right to less than its size (`refinementLevels.jl`: all 2000 of the stress test, the tables, the families). A flexible GMRES in their place gains nothing there, and where the form's solve is off by the solution's size (across blocks at $10^{14}$ and beyond) it takes 13 to 93 solves and misses some, which the package's polishes and its solve in the extended type settle.

Of the stress test's 2000 quadratics the package had 52, 162, 280 and 383 solutions off by more than $10^{-3}$, $10^{-6}$, $10^{-10}$ and $10^{-13}$ of their size, marked or not, and has 0, 0, 0 and 5, the worst by $`9\times 10^{-13}`$. At the points of dual solves no solution of its `solve` is off by more than $`10^{5}\varepsilon`$ without a mark, where 30 were. The last two lines of the table are as they were: the terms there stay under the threshold, and what the working precision loses of them, some tens of $\varepsilon$, is left to it. At the fast form's threshold of 16 the fourth line's worst is 5.9 and the last line's 140. The lines across blocks are as they were too: there the package refines, and the fast form's one basis for all supports is the plan's third step.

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
