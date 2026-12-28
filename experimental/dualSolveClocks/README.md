# The dual solve under clocks

**Status: measured, 2026-12-28.** Asked by the session on the solve, beside its sampling profile of a dual solve (the playground's `experiments/dualSolveProfile.jl`, whose samples in faer's kernels belong to no function): the seconds by entry point for every point of a solve, measured, and how each grows; what a call allocates at steady state, and which arrays of the rows' size are made again at every point; how often a held columns' basis is made again, and what a served point costs beside a made one. Nothing under `src/` is changed. The scripts are in the playground (`experiments/entryClocks.jl`, `dualSolveClocks.jl` and, for the question that the clocks left, `checkJacobi.jl`, on its branch `claude/fan-out-study`), their records in its `experiments/results/`, and this folder has what they say.

Everything is of Quadratics' `claude/epic-franklin-d2cv93` at `52754e0` and the playground's `main` as of `ed27772`, `solveDual!` at the solver's defaults from a case's first start, on an i9-12900K, one process alone on the machine, four Julia and four BLAS threads. The cases are the profile's ten and larger ones of its two families: subset sum at level zero with 129, 257 and 513 variables (odd, as its 21 and 81 are) and with 128, 256 and 512 (even: another regime, since half of an even sum is a subset's sum), and level two with 6, 7 and 8, which converge after 302, 162 and 175 steps in 55, 42 and 145 s. A sum of 256 or 257 variables stops at the 300 outer steps that the profile's driver allows, unconverged, after 1 319 and 1 191 steps and 222 and 201 s; sums of 512 and 513 were not run, their families' last sizes foreseeing seven and three hours.

## What it shows

1. **At level zero a dual solve is its definite checks**: `definiteCheck!` is 74% to 84% of the seconds from 21 to 257 variables. A check is the package's own arithmetic in the extended type, not kernels: 0% to 2% of it is inside faer, BLAS or LAPACK.
2. **A check is some fifty Hermitian eigenvalue problems in Double64**, the wall's, by Jacobi's rotations: 24% to 57% of a whole dual solve at level zero. A count solves the problem of its last matrix twice, the second time for two of its vectors (15% and 18% of a solve at 21 and 81 variables); the rotations take three sweeps for nine when they start from Float64's eigenvectors; and the counts read the eigenvalues only by how many lie below a threshold, which an inertia gives at a fiftieth of the cost. *Which checks are the dear ones*.
3. **The sampling profile does not miss faer**: its share of a whole solve inside the kernels is within five points of the clocks' at each of its ten cases.
4. **At level two a solve is its solves of columns**, 35% to 60% of the seconds with 5 to 8 variables: a point asks for 920 to 3 400 right-hand sides, at 40 to 120 µs each.
5. **A point's cost follows the walls' count K as much as the rows.** At level two it grows as the rows to the power 2.8, and 3.1 times from 7 variables to 8.
6. **Half of the bytes are the five arrays that every product in twice the precision makes**, at both levels, and a check or a point allocates up to 69 and 50 MiB a call. But the collector has 2% to 8% of a check: the bytes are not where the seconds are.
7. **A held basis is seldom served as it was** (0.4% to 15% of a group's points): at 76% to 90% the written columns join it, which costs what making one does. All of it is 4% to 10% of a point's `solve!` and 0.2% to 3% of a solve, so holding it better has little to give at these sizes.

What I would take from it, as a reading and no more: at level zero the seconds to go after are the wall's eigenvalue problems, first the one that a count solves twice, then how the others are solved; at level two the number of right-hand sides a point and the cost of one; a workspace for the twice-precision product is worth its bytes and a few percent of the seconds; the basis is not where a dual solve's time is.

## How it was measured

- **Clocks on entry points** (`entryClocks.jl`). Every function of Quadratics that the playground calls for work (its types' constructors and its accessors are left out), 36 names and 50 methods, has each of its methods wrapped by one of the same signature that notes the call and makes it by the method that was there before; calls by keywords too. A call's seconds, the bytes it allocates and the collector's time in it are measured, not sampled. An entry point that another one calls is not counted twice. A clocked call of nothing costs 35 ns and 48 bytes.
- **The kernels inside them** (`callClocks.jl`, 163 methods): the seconds of faer's, BLAS's and LAPACK's products and factorizations within each entry point's calls. This is what a sampling profile cannot put down to a function.
- **Probes on a group's basis**: on `_groupBasis!` and what it calls, which put every group's basis of a point in a class: made where none was held (`first`); served as it was (`served`); the held one with the columns written since joining it (`joined`); the held one made again because columns had moved (`againMoved`) or because the cores had drifted from it (`againDrift`); a basis of all the columns for this point alone, the written ones weighing too much on the held one (`own`); made with no holder (`unheld`).
- **One call under the allocation profiler**, every allocation sampled: of `solve!`, `definiteCheck!`, `certificates`, `gradient!` and `hessianColumns!`, the call three quarters through a solve's calls of it. An array's memory is counted by the line of either package that asks for it. (A large array's buffer is filed by the profiler under no type; it is counted in words of eight bytes.)

What the clocks cost: a solve under them takes 0.99 to 1.26 times (`knap12`, 0.82 times: its run without clocks spent 42% of its seconds in the collector) the seconds it takes without them (`dualSolveProfile.jl` as it is, on the same commit and machine: the column "seconds, without clocks" below), most where its calls are short and many. A first run of the clocks was stopped at `sum256` and is not in the repository: its report of allocations missed the large arrays, which the profiler files under no type.

## Where a solve's seconds go

Of a solve's seconds under the clocks; a point is a call of `solve!(L, slot)`:

| case | rows | K | points | seconds, without clocks | with | `definiteCheck!` | `solve!` of a point | `solve!` of columns | `certificates` | `updateBarrier!` | the other entry points | outside them |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sum21 | 21 | 12 | 94 | 0.81 | 0.84 | 77% | 13% | 1% | 0% | 1% | 2% | 6% |
| sum81 | 81 | 24 | 154 | 8.68 | 8.62 | 84% | 9% | 1% | 0% | 1% | 0% | 4% |
| cut32 | 32 | 6 | 101 | 0.29 | 0.33 | 44% | 23% | 4% | 1% | 4% | 9% | 16% |
| knap12 | 12 | 2 | 87 | 0.23 | 0.19 | 19% | 26% | 4% | 4% | 1% | 16% | 30% |
| lifted3 | 12 | 2 | 68 | 0.27 | 0.33 | 20% | 28% | 14% | 8% | 2% | 12% | 15% |
| lifted5 | 30 | 7 | 117 | 7.96 | 8.29 | 25% | 9% | 52% | 2% | 1% | 5% | 6% |
| sum21 by products | 21 | 12 | 181 | 0.25 | 0.30 | 50% | 8% | 7% | 3% | 1% | 14% | 16% |
| cut32 by products | 32 | 6 | 105 | 0.35 | 0.38 | 46% | 8% | 15% | 2% | 1% | 18% | 11% |
| own | 12 | 11 | 104 | 1.34 | 1.69 | 40% | 11% | 22% | 1% | 1% | 6% | 19% |
| joint | 12 | 11 | 134 | 2.09 | 2.36 | 40% | 10% | 4% | 1% | 1% | 7% | 38% |
| sum129 | 129 | 20 | 133 |  | 4.09 | 74% | 12% | 2% | 0% | 2% | 1% | 9% |
| sum257 | 257 | 24 | 1255 |  | 201 | 80% | 10% | 1% | 0% | 2% | 0% | 6% |
| sum128 | 128 | 13 | 119 |  | 1.89 | 74% | 12% | 2% | 0% | 1% | 2% | 10% |
| sum256 | 256 | 24 | 1362 |  | 222 | 81% | 10% | 1% | 0% | 2% | 0% | 5% |
| lifted6 | 42 | 14 | 290 |  | 55.2 | 20% | 7% | 60% | 1% | 0% | 6% | 5% |
| lifted7 | 56 | 24 | 183 |  | 41.8 | 31% | 9% | 35% | 2% | 1% | 10% | 12% |
| lifted8 | 72 | 24 | 201 |  | 145 | 18% | 4% | 56% | 1% | 0% | 8% | 12% |

- **At level zero the solve is the definite check.** `definiteCheck!` is 74% to 84% of a subset sum's dual solve at every size from 21 to 257 variables, a point's `solve!` 9% to 13%, no other entry point more than 2%, and 4% to 10% is outside them all: the playground's own code. The two sums that do not converge have the same shares over their 1 255 and 1 362 points.
- **At level two it is the solves of columns**: `solve!(X, L, slot, B)` is 52%, 60%, 35% and 56% of the solve with 5, 6, 7 and 8 variables, the check 25%, 20%, 31% and 18%, and a point's `solve!` 9%, 7%, 9% and 4%. With 3 variables nothing leads (a point's `solve!` 28%, the check 20%, the columns 14%).
- **Elsewhere** (`cut32`, `own`, `joint` and the two solves by products) the check is 40% to 50% and a point's `solve!` 8% to 23%; in `knap12` they are a fifth and a quarter. What is outside every entry point is a fifth to two fifths of `own`, `joint` and `knap12` (19%, 38%, 30%): the playground's own code.

**Of an entry point's own seconds, those inside faer's, BLAS's and LAPACK's kernels, and the collector's** (products over the rows, small products and factorizations together):

| case | `definiteCheck!`: kernels, collector | `solve!` of a point | `solve!` of columns | `certificates` |
|---|---|---|---|---|
| sum21 | 2%, 5% | 3%, 21% | 24%, 0% | 15%, 0% |
| sum81 | 0%, 3% | 2%, 5% | 40%, 0% | 15%, 0% |
| cut32 | 12%, 18% | 25%, 0% | 35%, 0% | 20%, 0% |
| knap12 | 10%, 0% | 12%, 0% | 25%, 0% | 28%, 0% |
| lifted3 | 14%, 15% | 16%, 0% | 21%, 21% | 49%, 0% |
| lifted5 | 8%, 6% | 15%, 5% | 11%, 19% | 47%, 10% |
| sum21 by products | 64%, 17% | 21%, 0% | 30%, 0% | 25%, 0% |
| cut32 by products | 67%, 10% | 39%, 0% | 37%, 0% | 25%, 0% |
| own | 2%, 4% | 6%, 0% | 7%, 55% | 33%, 0% |
| joint | 1%, 3% | 4%, 0% | 19%, 20% | 32%, 0% |
| sum129 | 0%, 7% | 2%, 5% | 33%, 22% | 13%, 0% |
| sum257 | 0%, 3% | 2%, 4% | 49%, 18% | 19%, 0% |
| sum128 | 1%, 8% | 2%, 15% | 36%, 0% | 15%, 0% |
| sum256 | 0%, 2% | 2%, 3% | 49%, 16% | 17%, 0% |
| lifted6 | 5%, 5% | 12%, 8% | 10%, 16% | 50%, 8% |
| lifted7 | 6%, 6% | 10%, 5% | 17%, 15% | 48%, 18% |
| lifted8 | 5%, 4% | 11%, 5% | 12%, 12% | 60%, 4% |

**The kernels' share of a whole solve, by the clocks and by the sampling profile** (the profile's samples by their innermost frame, `dualSolveProfile.jl` on the same commit):

| case | the clocks: inside the entry points | outside them | together | the profile: faer | BLAS and LAPACK | together |
|---|---|---|---|---|---|---|
| sum21 | 2% | 1% | 4% | 1.2% | 1.2% | 2% |
| sum81 | 1% | 2% | 2% | 0.4% | 1.4% | 2% |
| cut32 | 14% | 3% | 17% | 12.1% | 2.7% | 15% |
| knap12 | 9% | 4% | 14% | 6.6% | 5.2% | 12% |
| lifted3 | 18% | 3% | 21% | 12.4% | 3.9% | 16% |
| lifted5 | 11% | 2% | 13% | 6.7% | 2.5% | 9% |
| sum21 by products | 40% | 4% | 44% | 44.8% | 4.3% | 49% |
| cut32 by products | 49% | 2% | 51% | 50.1% | 2.3% | 52% |
| own | 5% | 6% | 11% | 2.7% | 7.5% | 10% |
| joint | 3% | 16% | 19% | 1.8% | 20.7% | 22% |

- **The sampling profile's shares do not miss faer.** Its share of a whole solve inside faer, BLAS and LAPACK is within five points of the clocks' at each of its ten cases (2% for 4%, 15% for 17%, 49% for 44%, 52% for 51%); the clocks count the package's wrapper around a kernel with it, which a sample's innermost frame does not, and their shares are sums of rounded percentages. At level zero a check has 0% to 2% of its seconds inside the kernels and a point's `solve!` 2% to 3%. The time is the package's own Julia, which the profile on the same commit puts under `_extended` (86% and 92% of the samples of `sum21` and `sum81`, `_jacobi!` alone 59% and 60%; timed call by call it is 49% and 57% of those solves): arithmetic in the extended type. At level two the kernels are 5% to 8% of a check, 10% to 15% of a point's `solve!` and 10% to 17% of the columns' (5 to 8 variables).
- **The kernels are most of a check only by products** (64% and 67% in the two cases solved by `ConjugateGradient` and `SplitLanczos`). They are a quarter to a half of the columns' solves at level zero (24% to 49%) and half of `certificates` at level two (47% to 60%, factorizations 28% to 44%).
- **The collector is 0% to 22% of an entry point's seconds**, and 55% of the columns' solves in `own`. Of a check at level zero it is 2% to 8%.

## Which checks are the dear ones: the eigenvalue problems in them

The clocks leave a question: a check's mean is three times its median. A second probe answers it (`checkJacobi.jl`): every call of `_jacobi!`, the Hermitian eigenvalue problem by Jacobi's rotations that the wall takes in the extended type, is timed and put down to the entry point's call that it is in and to the line of the package that asks for it, with the two functions above that line. Six of the cases, each alone at four threads:

| case | K | the checks, of the solve | of their seconds inside eigenvalue problems | problems a check | a point's `solve!`: of the solve, inside, problems | all the problems: number, of the solve | a check's ms: a quarter below, median, three quarters, nine tenths, most | checks with 65 problems or more: of all, their share of the checks' seconds |
|---|---|---|---|---|---|---|---|---|
| sum21 | 12 | 80% | 55% | 44 | 11%, 36%, 4.5 | 5 217, 49% | 0.6, 3.3, 9.8, 15.0, 65 | 29 of 107, 61% |
| sum81 | 24 | 85% | 61% | 52 | 9%, 50%, 4.5 | 10 301, 57% | 5.0, 14.1, 58.4, 100.0, 559 | 64 of 183, 66% |
| sum129 | 20 | 74% | 41% | 49 | 13%, 32%, 4.6 | 8 377, 35% | 3.4, 7.7, 25.4, 59.5, 160 | 51 of 156, 50% |
| sum128 | 13 | 74% | 28% | 45 | 13%, 17%, 4.8 | 6 541, 24% | 1.2, 4.3, 12.0, 30.1, 125 | 30 of 132, 58% |
| cut32 | 6 | 52% | 13% | 17 | 28%, 6%, 4.0 | 2 455, 8% | 0.8, 1.1, 1.3, 2.3, 12 | 3 of 120, 8% |
| lifted5 | 7 | 27% | 24% | 29 | 9%, 10%, 4.0 | 4 437, 7% | 7.2, 10.3, 22.3, 29.0, 105 | 3 of 137, 6% |

- **At level zero a check is some fifty eigenvalue problems**: 44 to 52 a check from 21 to 129 variables, of orders up to the walls' count and one (25 at 81 variables), each taking seven to ten sweeps of rotations in Double64: 0.2 ms at order 13 and 1.5 ms at order 25 for the eigenvalues alone, 0.3 and 2.1 ms with the vectors. They are 28% to 61% of a check's seconds and 24% to 57% of a whole dual solve. A point's `solve!` has four or five of them.
- **The dear checks are those with many.** The checks that hold 65 problems or more, a quarter to a third of all (29 of 107, 64 of 183, 51 of 156, 30 of 132), have 50% to 66% of the checks' seconds. At 81 variables a check of nine to sixteen problems takes 6 ms and one of 65 or more 52 ms (medians).
- **At level two and on the cut a check has fewer and smaller ones** (29 and 17 a check, of orders up to 13 and 6): 7% and 8% of the solve.

Of a solve's seconds, the eigenvalue problems by the line that asks for them, and how many they are:

| the line that asks | sum21 | sum81 | sum129 | sum128 | cut32 | lifted5 |
|---|---|---|---|---|---|---|
| `_wallReadings` (`wall.jl:650`), from `_wallCount:622`: with vectors | 15.3% in 1 520 | 18.4% in 3 112 | 10.0% in 2 470 | 6.8% in 1 829 | 2.9% in 731 | 2.7% in 1 363 |
| `_wallParts` (`wall.jl:755`) from `_wallSchur`, from `_wallCount:602`: eigenvalues alone | 12.4% in 1 633 | 14.4% in 3 309 | 8.1% in 2 639 | 5.5% in 1 975 | 2.7% in 845 | 2.3% in 1 500 |
| the same, from `_wallRefined:793` | 11.9% in 1 261 | 12.8% in 2 273 | 8.6% in 1 978 | 5.6% in 1 484 | 0.9% in 267 | 1.3% in 855 |
| `_wallParts` from `_wallRefined:801` | 5.1% in 275 | 7.0% in 707 | 4.8% in 521 | 4.2% in 598 | 0.0% in 41 | 0.0% in 51 |
| the others (`_wallDiagonalized:239`, `_wallVector:862` and its `_wallSchur`, `_wallInverse:224`, `_wallCheck:509`) | 4.0% in 528 | 4.4% in 900 | 3.5% in 769 | 1.8% in 655 | 2.0% in 571 | 1.0% in 668 |
| all | 48.8% | 56.9% | 35.1% | 23.8% | 8.4% | 7.4% |

- **A count's last matrix has its eigenvalue problem solved twice.** `_wallCount` takes the eigenvalues of S̃ through `_wallParts` (`wall.jl:755`: from its line 602, and from `_wallRefined`'s lines 793 and 801 where the count is refined), and then `_wallReadings` (`wall.jl:650`, from line 622) takes eigenvalues and vectors of the S̃ that the count ended with, whose eigenvalues `_wallParts` had taken. That second time is 15%, 18%, 10% and 7% of a solve at 21, 81, 129 and 128 variables. The eigenvalues of the two are the same bit for bit (`hermitianEigenvalues` is written to give `hermitianEigen`'s: `linalg/julia.jl`, above its definition), and of the vectors the readings use two: the least eigenvalue's, and that of the eigenvalue nearest zero (`rate(1)` and `rate(argmin(abs.(values)))`).
- **The counts read the eigenvalues only by how many lie below a threshold**: `count(<(0), λ)`, and below ∓e in `counted` (`wall.jl:604` to `:614`); a refinement's rounds read them through `settled`, which is `counted` again. The eigenvalues taken for that are 29% and 34% of a solve at 21 and 81 variables, 22% and 15% at 129 and 128.

**A trial on the matrices as they came**, and not a proposal of code: the first matrix of every order from six up, with vectors and without, 124 in all, each solved three ways in its own type (Double64): by the package's rotations from the matrix as it is; by the same rotations from the matrix turned first by the eigenvectors of its rounding to Float64 (LAPACK's, made orthonormal in Double64 by two steps of Newton and Schulz); and, for what a count reads, by the package's own inertia (`hermitianInertia`, Bunch and Kaufman's elimination in Double64). Each one's eigenvalues and vectors are put beside the same rotations in BigFloat:

| case | order | vectors | as it comes: ms, sweeps | turned first: ms, sweeps | the inertia, ms | worst eigenvalue from BigFloat's by its own size: as it comes, turned first | vectors' residual | from orthonormal |
|---|---|---|---|---|---|---|---|---|
| sum81 | 13 | no | 0.224, 8 | 0.180, 3 | 0.004 | 1.1e-30, 4.4e-31 |  |  |
| sum81 | 13 | yes | 0.303, 8 | 0.201, 3 | 0.005 | 1.2e-30, 2.3e-31 | 9.5e-31, 2.2e-32 | 3.6e-30, 9.3e-32 |
| sum81 | 17 | no | 0.457, 9 | 0.288, 3 | 0.009 | 2.1e-30, 7.5e-32 |  |  |
| sum81 | 17 | yes | 0.625, 9 | 0.335, 3 | 0.009 | 2.1e-30, 8.2e-32 | 1.2e-30, 2.9e-32 | 5.6e-30, 1.2e-31 |
| sum81 | 21 | no | 0.916, 9 | 0.497, 3 | 0.017 | 2.5e-30, 6.4e-32 |  |  |
| sum81 | 21 | yes | 1.269, 9 | 0.582, 3 | 0.017 | 2.4e-30, 6.4e-32 | 1.7e-30, 3.8e-32 | 9.1e-30, 1.6e-31 |
| sum81 | 25 | no | 1.513, 9 | 0.786, 3 | 0.030 | 3.2e-30, 6.0e-32 |  |  |
| sum81 | 25 | yes | 2.122, 9 | 0.930, 3 | 0.027 | 3.0e-30, 6.5e-32 | 2.1e-30, 6.0e-32 | 1.2e-29, 1.7e-31 |
| sum129 | 21 | no | 0.994, 10 | 0.502, 3 | 0.017 | 2.2e-30, 4.1e-32 |  |  |
| sum129 | 21 | yes | 1.382, 10 | 0.593, 3 | 0.016 | 2.4e-30, 6.8e-32 | 1.7e-30, 3.8e-32 | 8.7e-30, 1.5e-31 |
| lifted5 | 13 | no | 0.236, 9 | 0.193, 3 | 0.006 | 3.9e-29, 1.6e-29 |  |  |
| lifted5 | 13 | yes | 0.312, 9 | 0.213, 3 | 0.006 | 2.0e-29, 1.4e-29 | 8.5e-31, 4.7e-32 | 3.5e-30, 9.3e-32 |

- **Started from Float64's eigenvectors the rotations take three sweeps where they take seven to ten**, at every order from 6 to 25. From order 16 a problem is 1.6 to 2.0 times faster for the eigenvalues alone and 1.9 to 2.3 times with the vectors (1.2 and 1.5 times at orders 12 to 14, and little or nothing below 10, where LAPACK's part and the two products are what the sweeps save).
- **And its eigenvalues and vectors are nearer BigFloat's**, in each of the four measures on each of the 124 matrices: at 81 variables the worst eigenvalue by its own size is 4e-31 for 4e-30, the vectors' residual 6e-32 for 2e-30, their distance from orthonormal 2e-31 for 1e-29. Fewer sweeps round less. (On matrices graded over many orders of magnitude a turn by LAPACK's vectors loses the small eigenvalues, and the rotations' own vectors are what `experimental/turnedRotations` turns by.)
- **An inertia costs a fiftieth of the eigenvalues**: 0.03 ms for 1.5 at order 25, 40 to 60 times less from order 8. Three of them, for a count's three thresholds, are a seventeenth of one eigenvalue problem there. But none of the 124 matrices has a negative eigenvalue, by BigFloat's rotations or by the inertia: the trial shows what an inertia costs, and not that its counts are the wall's, which rest on the eigenvalues beside an allowance for S̃'s own rounding. Whether an elimination's count can stand in for them is the package's to say.
- **What these would give**, by arithmetic on these tables and not by a solve that was run. The readings' second decomposition is 18% of a solve at 81 variables and 15% at 21: where a count settles at once the vectors could be kept from the first, and elsewhere two vectors are less than a decomposition; how much of it goes depends on how that is arranged. The vectors' problems started from Float64's, and the counts by inertia, would leave the eigenvalue problems about an eighth of the solve where they are 57%: a solve 1.8 times faster at 81 variables, and 1.5 at 21, where the orders are half as large.
- **And by solves that were run since** (`experimental/eigenCore`, section 4; the playground's `experiments/checkInertia.jl`, each case alone at four threads): on this commit as it is, 8.60 s at 81 variables and 0.78 s at 21; with a count's last matrix decomposed once, which the restructuring built (its stage 3 at `7125d3e`), 7.30 and 0.66; with the counts by inertia and the rotations started from Float64's eigenvectors as well, 4.78 and 0.51: 1.80 and 1.54 times. With no decomposition of the extended type left in a count, 3.22 and 0.36 s, by the same steps to the same certified dual.

## A point, and how it grows

Milliseconds a point by entry point, with the calls a point and a call's median in brackets:

*Subset sum at level zero, odd:*

| case | rows | K | points | ms a point | `definiteCheck!` | `solve!` of a point | `solve!` of columns | `certificates` | `gradient!` | `hessianColumns!` | `updateBarrier!` | all the others | outside |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sum21 | 21 | 12 | 94 | 8.91 | 6.840 (1.14 × 2.213) | 1.149 (1.00 × 0.443) | 0.096 (4.69 × 0.018) | 0.032 (2.01 × 0.018) | 0.000 (1.23 × 0.001) | 0.011 (0.99 × 0.006) | 0.096 (0.13 × 0.518) | 0.160 | 0.500 |
| sum81 | 81 | 24 | 154 | 56.0 | 47.3 (1.19 × 12.2) | 5.117 (1.00 × 2.854) | 0.331 (7.62 × 0.040) | 0.045 (2.10 × 0.022) | 0.000 (1.22 × 0.002) | 0.013 (0.91 × 0.011) | 0.656 (0.16 × 2.413) | 0.292 | 2.201 |
| sum129 | 129 | 20 | 133 | 30.8 | 22.7 (1.17 × 6.061) | 3.609 (1.00 × 1.830) | 0.617 (12.19 × 0.033) | 0.045 (2.04 × 0.022) | 0.000 (1.23 × 0.002) | 0.015 (0.97 × 0.011) | 0.571 (0.15 × 1.996) | 0.346 | 2.812 |
| sum257 | 257 | 24 | 1255 | 160 | 127 (1.06 × 51.9) | 16.7 (1.00 × 17.2) | 2.296 (14.33 × 0.123) | 0.092 (2.16 × 0.041) | 0.005 (1.20 × 0.004) | 0.032 (0.95 × 0.035) | 3.245 (0.19 × 17.7) | 0.718 | 9.541 |
| exponent in the rows, sum21 to sum257 | | | | 1.2 | 1.2 | 1.1 | 1.3 | 0.4 |  | 0.4 | 1.4 | | |

*Even:*

| case | rows | K | points | ms a point | `definiteCheck!` | `solve!` of a point | `solve!` of columns | `certificates` | `gradient!` | `hessianColumns!` | `updateBarrier!` | all the others | outside |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sum128 | 128 | 13 | 119 | 15.9 | 11.7 (1.11 × 3.112) | 1.882 (1.00 × 0.694) | 0.235 (9.03 × 0.022) | 0.034 (1.94 × 0.019) | 0.000 (1.19 × 0.001) | 0.008 (0.89 × 0.008) | 0.193 (0.11 × 1.389) | 0.286 | 1.529 |
| sum256 | 256 | 24 | 1362 | 163 | 132 (1.04 × 88.5) | 16.5 (1.00 × 17.1) | 1.876 (12.12 × 0.120) | 0.087 (2.08 × 0.041) | 0.004 (1.19 × 0.004) | 0.033 (0.97 × 0.035) | 3.309 (0.19 × 17.6) | 0.670 | 8.508 |
| exponent in the rows, sum128 to sum256 | | | | 3.4 | 3.5 | 3.1 | 3.0 | 1.4 |  | 2.0 | 4.1 | | |

*Level two:*

| case | rows | K | points | ms a point | `definiteCheck!` | `solve!` of a point | `solve!` of columns | `certificates` | `gradient!` | `hessianColumns!` | `updateBarrier!` | all the others | outside |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lifted3 | 12 | 2 | 68 | 4.82 | 0.956 (1.10 × 0.682) | 1.368 (1.00 × 1.402) | 0.691 (3.12 × 0.071) | 0.397 (1.91 × 0.212) | 0.029 (1.19 × 0.029) | 0.044 (0.96 × 0.041) | 0.088 (0.07 × 1.316) | 0.500 | 0.706 |
| lifted5 | 30 | 7 | 117 | 70.9 | 17.5 (1.17 × 9.817) | 6.197 (1.00 × 6.323) | 37.0 (13.15 × 0.156) | 1.282 (1.92 × 0.613) | 0.085 (1.20 × 0.072) | 0.128 (1.09 × 0.125) | 0.735 (0.12 × 4.647) | 3.427 | 4.496 |
| lifted6 | 42 | 14 | 290 | 190 | 38.2 (1.13 × 20.9) | 13.3 (1.00 × 14.1) | 115 (9.93 × 0.246) | 1.997 (1.76 × 1.057) | 0.124 (1.11 × 0.112) | 0.200 (1.04 × 0.205) | 0.817 (0.08 × 8.708) | 11.6 | 9.617 |
| lifted7 | 56 | 24 | 183 | 229 | 71.4 (1.09 × 52.8) | 21.1 (1.00 × 15.0) | 80.2 (12.42 × 0.378) | 3.350 (1.76 × 1.577) | 0.180 (1.19 × 0.153) | 0.230 (0.89 × 0.263) | 1.858 (0.13 × 11.9) | 22.8 | 27.4 |
| lifted8 | 72 | 24 | 201 | 721 | 131 (1.04 × 74.5) | 31.7 (1.00 × 27.4) | 406 (45.94 × 5.217) | 4.065 (1.73 × 2.270) | 0.239 (1.21 × 0.199) | 0.328 (0.87 × 0.390) | 3.816 (0.16 × 20.7) | 57.0 | 86.7 |
| exponent in the rows, lifted3 to lifted8 | | | | 2.8 | 2.7 | 1.8 | 3.6 | 1.3 | 1.2 | 1.1 | 2.1 | | |

*The profile's other cases:*

| case | rows | K | points | ms a point | `definiteCheck!` | `solve!` of a point | `solve!` of columns | `certificates` | `gradient!` | `hessianColumns!` | `updateBarrier!` | all the others | outside |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cut32 | 32 | 6 | 101 | 3.28 | 1.436 (1.19 × 0.922) | 0.743 (1.00 × 0.748) | 0.119 (4.00 × 0.025) | 0.050 (2.15 × 0.022) | 0.000 (1.15 × 0.001) | 0.010 (0.89 × 0.006) | 0.119 (0.07 × 0.656) | 0.277 | 0.525 |
| knap12 | 12 | 2 | 87 | 2.18 | 0.414 (1.13 × 0.356) | 0.563 (1.00 × 0.581) | 0.092 (4.48 × 0.015) | 0.092 (2.06 × 0.044) | 0.011 (1.13 × 0.011) | 0.011 (0.89 × 0.015) | 0.023 (0.03 × 0.477) | 0.322 | 0.655 |
| sum21 by products | 21 | 12 | 181 | 1.65 | 0.834 (0.76 × 0.925) | 0.138 (1.00 × 0.119) | 0.122 (2.88 × 0.030) | 0.050 (2.08 × 0.017) | 0.000 (1.12 × 0.001) | 0.006 (0.61 × 0.006) | 0.011 (0.07 × 0.167) | 0.227 | 0.260 |
| cut32 by products | 32 | 6 | 105 | 3.63 | 1.667 (1.20 × 0.412) | 0.286 (1.00 × 0.286) | 0.543 (3.94 × 0.124) | 0.057 (2.80 × 0.020) | 0.000 (1.14 × 0.002) | 0.010 (0.92 × 0.006) | 0.029 (0.07 × 0.344) | 0.619 | 0.400 |
| own | 12 | 11 | 104 | 16.2 | 6.462 (1.12 × 3.913) | 1.731 (1.00 × 2.035) | 3.490 (6.12 × 0.051) | 0.221 (1.79 × 0.127) | 0.048 (1.23 × 0.040) | 0.038 (1.11 × 0.040) | 0.212 (0.14 × 1.330) | 0.971 | 3.019 |
| joint | 12 | 11 | 134 | 17.6 | 6.978 (1.06 × 4.096) | 1.672 (1.00 × 1.952) | 0.627 (8.77 × 0.025) | 0.187 (1.63 × 0.121) | 0.045 (1.18 × 0.041) | 0.037 (1.01 × 0.043) | 0.142 (0.11 × 1.298) | 1.157 | 6.784 |

**The solves of columns**, with the right-hand sides that the driver's ledger counts (a point's own among them):

| case | rows | K | right-hand sides a point | calls of the columns' `solve!` a point | a call, ms: mean, median | µs a right-hand side |
|---|---|---|---|---|---|---|
| sum21 | 21 | 12 | 52.4 | 4.7 | 0.021, 0.018 | 1.83 |
| sum81 | 81 | 24 | 152 | 7.6 | 0.043, 0.040 | 2.18 |
| cut32 | 32 | 6 | 31.5 | 4.0 | 0.030, 0.025 | 3.77 |
| knap12 | 12 | 2 | 41.9 | 4.5 | 0.021, 0.015 | 2.19 |
| lifted3 | 12 | 2 | 155 | 3.1 | 0.221, 0.071 | 4.46 |
| lifted5 | 30 | 7 | 917 | 13.2 | 2.813, 0.156 | 40.4 |
| sum21 by products | 21 | 12 | 32.8 | 2.9 | 0.041, 0.030 | 3.71 |
| cut32 by products | 32 | 6 | 34.6 | 3.9 | 0.136, 0.124 | 15.7 |
| own | 12 | 11 | 294 | 6.1 | 0.571, 0.051 | 11.9 |
| joint | 12 | 11 | 375 | 8.8 | 0.071, 0.025 | 1.67 |
| sum129 | 129 | 20 | 176 | 12.2 | 0.050, 0.033 | 3.51 |
| sum257 | 257 | 24 | 404 | 14.3 | 0.160, 0.123 | 5.68 |
| sum128 | 128 | 13 | 78.8 | 9.0 | 0.026, 0.022 | 2.98 |
| sum256 | 256 | 24 | 350 | 12.1 | 0.155, 0.120 | 5.36 |
| lifted6 | 42 | 14 | 1 740 | 9.9 | 11.5, 0.246 | 65.8 |
| lifted7 | 56 | 24 | 1 829 | 12.4 | 6.464, 0.378 | 43.9 |
| lifted8 | 72 | 24 | 3 437 | 45.9 | 8.836, 5.217 | 118 |

- **A point is not a function of the rows alone: the walls' count K sets it as much.** A check's median call is 12 ms at 81 rows and 52 ms at 257, both with K = 24: an exponent of 1.3 in the rows (of its mean, 40 and 120 ms, 1.0). At 128 and 129 rows it is 3.1 ms with K = 13 and 6.1 ms with K = 20: 1.5 in K. A point's `solve!` is 2.9 and 17.2 ms at 81 and 257 rows (1.6 in the rows) and 0.7 and 1.8 ms at K = 13 and 20 (2.3 in K). These are two points each, and no more than that.
- **A check's mean is about three times its median in the converging sums** (2.7 to 3.4 times: 39.8 ms for 12.2 at 81 rows; 2.3 and 1.4 times in the two that do not converge), so that the dearer half of the calls holds five sixths of the checks' seconds or more. They are the checks with the most eigenvalue problems in them (*Which checks are the dear ones*, above).
- **An even sum is the odd one's twin where K is the same**: 256 and 257 variables, both K = 24, have a point within an eighth of each other in every column but the columns' solves (1.9 and 2.3 ms) and the check's median (88 and 52 ms, with means of 127 and 120).
- **At level two a point grows as the rows to the power 2.8** from 3 to 8 variables (12 to 72 rows: 4.8, 71, 190, 229 and 721 ms), K growing from 2 to 24 with them: the columns' solves as 3.6, a check as 2.7, a point's `solve!` as 1.8, and `certificates`, `gradient!` and `hessianColumns!` as 1.1 to 1.3.
- **The columns are the level-two cost, in their number and each one**: a point asks for 920 to 3 400 right-hand sides with 5 to 8 variables (350 and 400 at the largest sums), at 40 to 120 µs a column (2 to 6 µs at level zero). With 5 to 7 variables a call's mean is 17 to 47 times its median: few calls of many columns hold the seconds. The step from 7 to 8 variables, K = 24 at both, is the steepest of all, a point 3.1 times as long for 1.3 times the rows: the columns a point go from 1 830 to 3 440, each from 44 to 118 µs, and their calls from 12 to 46 a point with a median of 5.2 ms for 0.4. Why a column costs 2.7 times as much at 72 rows as at 56 was not taken apart; the profiled call at 8 variables has the twice-precision products first among its bytes (`_addTwiceTimes!` and `multiply!` of `linalg/julia.jl`, 6.4 of 12.6 MB), the one at 7 a quarter (0.9 of 3.5 MB).
- **`certificates`, `gradient!` and `hessianColumns!` are microseconds at level zero**: 18 to 41 µs, 1 to 4 µs and 6 to 35 µs a call from 21 to 257 rows. At level two they are 0.2 to 2.3 ms, 29 to 199 µs and 41 to 390 µs (medians, 3 to 8 variables).

## What a call allocates

MiB a call at steady state (the median of the later half of a solve's calls), then the profiled call's allocations, and how much of them is in arrays of the rows' size or more. The calls are the playground's solver's own, with the `SolveSetup` that it holds for each slot wherever a call takes one:

| case | rows | K | `solve!` of a point | `definiteCheck!` | `solve!` of columns | `certificates` | `gradient!` | `hessianColumns!` |
|---|---|---|---|---|---|---|---|---|
| sum21 | 21 | 12 | 0.699 | 3.081 | 0.047 | 0.015 | 0.001 | 0.003 |
| sum81 | 81 | 24 | 2.585 | 15.183 | 0.125 | 0.017 | 0.001 | 0.003 |
| cut32 | 32 | 6 | 1.020 | 1.325 | 0.054 | 0.028 | 0.001 | 0.003 |
| knap12 | 12 | 2 | 0.574 | 0.447 | 0.024 | 0.066 | 0.024 | 0.015 |
| lifted3 | 12 | 2 | 1.868 | 0.973 | 0.129 | 0.343 | 0.065 | 0.053 |
| lifted5 | 30 | 7 | 10.187 | 9.193 | 0.402 | 1.090 | 0.173 | 0.157 |
| sum21 by products | 21 | 12 | 0.176 | 1.470 | 0.058 | 0.015 | 0.001 | 0.003 |
| cut32 by products | 32 | 6 | 0.384 | 0.449 | 0.244 | 0.028 | 0.001 | 0.003 |
| own | 12 | 11 | 1.622 | 2.135 | 0.079 | 0.276 | 0.109 | 0.028 |
| joint | 12 | 11 | 1.247 | 2.005 | 0.051 | 0.274 | 0.107 | 0.085 |
| sum129 | 129 | 20 | 2.453 | 9.195 | 0.108 | 0.016 | 0.001 | 0.003 |
| sum257 | 257 | 24 | 7.997 | 19.431 | 0.276 | 0.020 | 0.001 | 0.003 |
| sum128 | 128 | 13 | 2.335 | 7.329 | 0.063 | 0.014 | 0.001 | 0.003 |
| sum256 | 256 | 24 | 7.964 | 51.988 | 0.275 | 0.020 | 0.001 | 0.003 |
| lifted6 | 42 | 14 | 18.438 | 16.814 | 0.701 | 1.778 | 0.253 | 0.247 |
| lifted7 | 56 | 24 | 34.312 | 37.731 | 3.064 | 2.730 | 0.367 | 0.337 |
| lifted8 | 72 | 24 | 49.820 | 68.568 | 11.689 | 3.954 | 0.471 | 0.473 |

The profiled call: its MiB in how many allocations; then the share of its bytes in arrays of the rows' size or more, and how many they are:

| case | `solve!` of a point | `definiteCheck!` | `solve!` of columns | `certificates` | `gradient!` | `hessianColumns!` |
|---|---|---|---|---|---|---|
| sum21 | 0.70 in 2 969; 76% in 329 | 0.77 in 2 271; 81% in 361 | 0.04 in 270; 67% in 26 | 0.01 in 342; 0% in 0 | 0.00 in 23; 0% in 0 | 0.00 in 52; 0% in 2 |
| sum81 | 2.30 in 3 177; 92% in 297 | 35.48 in 30 191; 95% in 3 954 | 0.12 in 296; 87% in 26 | 0.02 in 398; 0% in 0 | 0.00 in 23; 0% in 0 | 0.00 in 52; 0% in 0 |
| cut32 | 1.02 in 3 198; 86% in 506 | 0.98 in 2 386; 88% in 556 | 0.05 in 278; 72% in 36 | 0.03 in 309; 54% in 22 | 0.00 in 23; 0% in 0 | 0.00 in 52; 0% in 2 |
| knap12 | 0.53 in 4 994; 61% in 715 | 0.39 in 2 693; 64% in 532 | 0.10 in 300; 87% in 47 | 0.07 in 1 381; 9% in 31 | 0.02 in 510; 0% in 0 | 0.01 in 285; 7% in 7 |
| lifted3 | 1.87 in 24 665; 38% in 2 119 | 1.47 in 15 992; 45% in 1 722 | 0.13 in 2 016; 26% in 95 | 0.34 in 5 634; 25% in 157 | 0.07 in 1 397; 6% in 48 | 0.06 in 1 036; 18% in 79 |
| lifted5 | 10.19 in 78 440; 57% in 4 832 | 19.72 in 106 190; 68% in 10 025 | 0.40 in 4 243; 46% in 134 | 1.09 in 13 613; 39% in 175 | 0.17 in 3 413; 0% in 0 | 0.16 in 2 457; 3% in 10 |
| sum21 by products | 0.21 in 2 531; 43% in 133 | 1.58 in 2 337; 95% in 574 | 0.06 in 635; 45% in 39 | 0.01 in 329; 0% in 0 | 0.00 in 23; 0% in 0 | 0.00 in 52; 0% in 2 |
| cut32 by products | 0.38 in 4 174; 54% in 306 | 0.64 in 2 845; 83% in 674 | 0.24 in 2 931; 47% in 208 | 0.03 in 316; 57% in 22 | 0.00 in 23; 0% in 0 | 0.00 in 52; 0% in 2 |
| own | 1.63 in 12 648; 66% in 1 671 | 2.13 in 7 675; 83% in 1 977 | 0.08 in 954; 56% in 107 | 0.28 in 5 753; 10% in 120 | 0.11 in 2 154; 13% in 80 | 0.03 in 413; 36% in 52 |
| joint | 1.23 in 5 774; 81% in 940 | 14.44 in 33 699; 90% in 9 303 | 1.36 in 325; 99% in 47 | 0.27 in 5 594; 11% in 126 | 0.11 in 2 150; 13% in 80 | 0.09 in 1 284; 33% in 152 |
| sum129 | 2.45 in 3 102; 93% in 321 | 44.38 in 40 712; 95% in 5 683 | 0.11 in 296; 86% in 26 | 0.02 in 374; 0% in 0 | 0.00 in 23; 0% in 0 | 0.00 in 52; 0% in 0 |
| sum257 | 8.00 in 3 067; 98% in 287 | 56.39 in 13 101; 98% in 1 807 | 0.28 in 296; 93% in 26 | 0.02 in 451; 0% in 0 | 0.00 in 23; 0% in 0 | 0.00 in 52; 0% in 0 |
| sum128 | 2.49 in 3 439; 84% in 176 | 2.82 in 3 123; 86% in 229 | 0.06 in 273; 46% in 3 | 0.01 in 331; 0% in 0 | 0.00 in 23; 0% in 0 | 0.00 in 52; 0% in 0 |
| sum256 | 7.96 in 3 067; 98% in 287 | 55.90 in 13 345; 98% in 1 813 | 0.28 in 296; 94% in 26 | 0.02 in 451; 0% in 0 | 0.00 in 23; 0% in 0 | 0.00 in 52; 0% in 0 |
| lifted6 | 18.30 in 105 075; 65% in 5 959 | 14.95 in 62 273; 72% in 4 901 | 0.67 in 5 766; 55% in 154 | 1.78 in 19 056; 46% in 215 | 0.25 in 4 751; 0% in 0 | 0.25 in 3 403; 3% in 8 |
| lifted7 | 35.34 in 170 395; 70% in 8 137 | 279.02 in 759 890; 80% in 66 597 | 3.35 in 31 019; 40% in 457 | 2.73 in 25 651; 51% in 265 | 0.37 in 6 309; 0% in 0 | 0.34 in 4 499; 2% in 8 |
| lifted8 | 54.61 in 225 468; 73% in 11 108 | 65.44 in 169 559; 81% in 14 300 | 11.98 in 43 432; 75% in 2 922 | 3.96 in 33 124; 56% in 319 | 0.47 in 8 088; 0% in 0 | 0.47 in 5 750; 3% in 8 |

- **A check allocates 0.4 to 69 MiB a call and a point's `solve!` 0.2 to 50 MiB**, in 2 000 to 760 000 allocations (the profiled calls); the columns' `solve!` 0.02 to 0.7 MiB, and 3 and 12 MiB with 7 and 8 variables; `certificates` 14 to 28 kB at level zero and 0.3 to 4 MiB at level two; `gradient!` and `hessianColumns!` one and three kilobytes at level zero, in 23 and 52 allocations, and 0.05 to 0.5 MiB in one to eight thousand at level two.
- **At level zero the bytes are arrays of the rows' size, made again at every call**: 84% to 98% of a check's and of a point's `solve!` from 81 rows. They are the wall's products in twice the precision. Every such product copies both operands (`multiply!`, `linalg/julia.jl:29` and `:31`) and makes three arrays for the words of its sums (`_addTwiceTimes!`, `linalg/julia.jl:50` and `:51`): five arrays of the product's size, rows × (K + 1) at the largest, for one product, and 145 products in the one check profiled at 257 rows, 29 of its 56 MiB. Behind them are the wall's own arrays (`_wallSchur`, `solve/wall.jl:734`; `_wallParts`, `:745` and `:748`; `_spanSum`, `:1362`), 19 MiB.
- **At level two the arrays are small and many**: a point's `solve!` makes 78 000 to 225 000 allocations and a check 62 000 to 760 000 (5 to 8 variables). Arrays of the rows' size or more (the rows are 30 to 72 here, so a few hundred bytes) are 57% to 73% of a point's bytes and 68% to 81% of a check's, and the twice-precision products are first again: `_addTwiceTimes!` and `multiply!` of `linalg/julia.jl` have 43% and 47% of a point's bytes with 7 and 8 variables and 54% and 55% of a check's. The rest is in allocations of 50 to 70 bytes: faer's `multiply!` wrapper (`linalg/faer.jl`: 44 000 and 56 000 a point with 7 and 8 variables, 55 bytes each) and `_sharedRuns` (`blocks.jl`: 19 000 and 26 000, 72 bytes each).
- **The bytes are not where the seconds are.** The collector has 2% to 8% of a check at level zero and 4% to 6% with 5 to 8 variables at level two, 3% to 21% of a point's `solve!` at level zero and 5% to 8% at level two, and 12% to 21% of the columns' solves at level two. What a workspace for the five arrays of a twice-precision product would save is of that order, with what making the arrays costs beside the collector, which was not measured.

The lines of the profiled calls that make the most bytes in arrays of the rows' size or more. The largest array is given in rows: its length over the number of rows, in words of eight bytes for a buffer (a large array's memory, whose element type the profiler does not give).

*sum257, `definiteCheck!`, call 998 of 1330: 56.394 MiB in 13 101 allocations, 55.494 MiB of them in 1 807 arrays of the rows' size or more:*

| bytes | arrays | the largest, rows | of | the line |
|---|---|---|---|---|
| 9 523 600 | 290 | 25.0 | a buffer | `_addTwiceTimes! (Q:linalg/julia.jl:50)` |
| 9 523 600 | 145 | 50.0 | a buffer | `multiply! (Q:linalg/julia.jl:29)` |
| 8 069 800 | 87 | 50.0 | a buffer | `_wallSchur (Q:solve/wall.jl:734)` |
| 6 081 648 | 174 | 25.0 | a buffer | `multiply! (Q:linalg/julia.jl:31)` |
| 5 962 400 | 58 | 50.0 | a buffer | `_wallParts (Q:solve/wall.jl:745)` |
| 4 761 800 | 145 | 25.0 | a buffer | `_addTwiceTimes! (Q:linalg/julia.jl:51)` |
| 2 981 200 | 29 | 50.0 | a buffer | `_wallParts (Q:solve/wall.jl:748)` |
| 2 467 200 | 36 | 50.0 | a buffer | `_spanSum (Q:solve/wall.jl:1362)` |
| 1 490 600 | 29 | 25.0 | a buffer | `whole (Q:solve/wall.jl:1029)` |
| 1 351 712 | 101 | 25.0 | a buffer | `_onDeviceOf (Q:linalg/device.jl:118)` |

*sum257, `solve!` of a point, call 942 of 1255: 7.997 MiB in 3 067 allocations, 7.805 MiB of them in 287 arrays of the rows' size or more:*

| bytes | arrays | the largest, rows | of | the line |
|---|---|---|---|---|
| 1 190 800 | 17 | 50.0 | a buffer | `multiply! (Q:linalg/julia.jl:29)` |
| 1 098 000 | 34 | 25.0 | a buffer | `_addTwiceTimes! (Q:linalg/julia.jl:50)` |
| 822 400 | 9 | 50.0 | a buffer | `_wallSchur (Q:solve/wall.jl:734)` |
| 684 648 | 21 | 25.0 | a buffer | `multiply! (Q:linalg/julia.jl:31)` |
| 616 800 | 6 | 50.0 | a buffer | `_wallParts (Q:solve/wall.jl:745)` |
| 549 000 | 17 | 25.0 | a buffer | `_addTwiceTimes! (Q:linalg/julia.jl:51)` |
| 381 400 | 25 | 25.0 | a buffer | `multiply (Q:linalg/backends.jl:108)` |
| 318 400 | 7 | 50.0 | a buffer | `_wallDiagonalized (Q:solve/wall.jl:240)` |
| 308 400 | 3 | 50.0 | a buffer | `_wallParts (Q:solve/wall.jl:748)` |
| 205 600 | 3 | 50.0 | a buffer | `_spanSum (Q:solve/wall.jl:1362)` |

*lifted8, `solve!` of a point, call 151 of 201: 54.613 MiB in 225 468 allocations, 39.865 MiB of them in 11 108 arrays of the rows' size or more:*

| bytes | arrays | the largest, rows | of | the line |
|---|---|---|---|---|
| 9 557 840 | 2 203 | 122.0 | a buffer | `multiply! (Q:linalg/julia.jl:29)` |
| 4 496 640 | 2 816 | 2.8 | Float64 | `_addTwiceTimes! (Q:linalg/julia.jl:50)` |
| 3 439 104 | 940 | 25.0 | a buffer | `_addTwiceTimes! (Q:linalg/julia.jl:50)` |
| 2 248 320 | 1 408 | 2.8 | Float64 | `_addTwiceTimes! (Q:linalg/julia.jl:51)` |
| 1 719 552 | 470 | 25.0 | a buffer | `_addTwiceTimes! (Q:linalg/julia.jl:51)` |
| 1 103 808 | 224 | 12.5 | a buffer | `_measuredRuns (Q:quadratic.jl:2121)` |
| 972 592 | 163 | 42.4 | a buffer | `multiply (Q:linalg/backends.jl:108)` |
| 832 264 | 45 | 63.2 | a buffer | `_onDeviceOf (Q:linalg/device.jl:118)` |
| 665 776 | 30 | 63.2 | a buffer | `_solutionLike (Q:linalg/backends.jl:344)` |
| 601 224 | 7 | 460.1 | a buffer | `factorLU (Q:linalg/faer.jl:64)` |

*lifted8, `definiteCheck!`, call 158 of 210: 65.439 MiB in 169 559 allocations, 53.277 MiB of them in 14 300 arrays of the rows' size or more:*

| bytes | arrays | the largest, rows | of | the line |
|---|---|---|---|---|
| 12 249 200 | 2 946 | 50.0 | a buffer | `multiply! (Q:linalg/julia.jl:29)` |
| 6 916 480 | 4 280 | 2.8 | Float64 | `_addTwiceTimes! (Q:linalg/julia.jl:50)` |
| 6 044 400 | 1 588 | 25.0 | a buffer | `_addTwiceTimes! (Q:linalg/julia.jl:50)` |
| 3 458 240 | 2 140 | 2.8 | Float64 | `_addTwiceTimes! (Q:linalg/julia.jl:51)` |
| 3 022 200 | 794 | 25.0 | a buffer | `_addTwiceTimes! (Q:linalg/julia.jl:51)` |
| 1 646 400 | 280 | 12.5 | a buffer | `_measuredRuns (Q:quadratic.jl:2121)` |
| 1 589 952 | 6 | 460.1 | a buffer | `_factorLBLt (Q:linalg/faer.jl:150)` |
| 1 589 952 | 6 | 460.1 | a buffer | `_inertiaCertificate (Q:linalg/backends.jl:412)` |
| 1 589 952 | 6 | 460.1 | a buffer | `_borderedSystem (Q:solve/bordered.jl:208)` |
| 1 589 952 | 6 | 460.1 | a buffer | `_unitLowerInverse (Q:linalg/backends.jl:636)` |

*lifted8, `solve!` of columns, call 6926 of 9234: 11.984 MiB in 43 432 allocations, 8.992 MiB of them in 2 922 arrays of the rows' size or more:*

| bytes | arrays | the largest, rows | of | the line |
|---|---|---|---|---|
| 2 302 464 | 590 | 16.0 | a buffer | `multiply! (Q:linalg/julia.jl:29)` |
| 1 309 888 | 844 | 2.7 | Float64 | `_addTwiceTimes! (Q:linalg/julia.jl:50)` |
| 674 304 | 208 | 6.0 | a buffer | `_addTwiceTimes! (Q:linalg/julia.jl:50)` |
| 654 944 | 422 | 2.7 | Float64 | `_addTwiceTimes! (Q:linalg/julia.jl:51)` |
| 399 784 | 76 | 25.0 | a buffer | `multiply (Q:linalg/backends.jl:108)` |
| 378 048 | 104 | 12.0 | a buffer | `_measuredRuns (Q:quadratic.jl:2121)` |
| 337 152 | 104 | 6.0 | a buffer | `_addTwiceTimes! (Q:linalg/julia.jl:51)` |
| 333 912 | 35 | 60.7 | a buffer | `_onDeviceOf (Q:linalg/device.jl:118)` |
| 296 096 | 13 | 63.2 | a buffer | `_solutionLike (Q:linalg/backends.jl:344)` |
| 223 232 | 80 | 5.6 | a buffer | `_columnSums (Q:linalg/arrays.jl:155)` |

*lifted8, `certificates`, call 261 of 348: 3.955 MiB in 33 124 allocations, 2.221 MiB of them in 319 arrays of the rows' size or more:*

| bytes | arrays | the largest, rows | of | the line |
|---|---|---|---|---|
| 417 024 | 16 | 45.2 | a buffer | `_balanceByCore! (Q:quadratic.jl:2564)` |
| 262 088 | 1 | 455.0 | a buffer | `_stackedGram (Q:quadratic.jl:2211)` |
| 262 088 | 1 | 455.0 | a buffer | `_balancedGram (Q:quadratic.jl:2525)` |
| 262 088 | 1 | 455.0 | a buffer | `_deviceGram (Q:quadratic.jl:2223)` |
| 221 184 | 72 | 5.3 | a buffer | `_columnSums (Q:linalg/arrays.jl:155)` |
| 208 512 | 8 | 45.2 | a buffer | `_balanceByCore! (Q:quadratic.jl:0)` |
| 208 512 | 8 | 45.2 | a buffer | `_balanceByCore! (Q:quadratic.jl:2565)` |
| 90 720 | 35 | 4.5 | a buffer | `_crossGram (Q:quadratic.jl:2195)` |
| 62 208 | 24 | 4.5 | a buffer | `_balanceByCore! (Q:quadratic.jl:2563)` |
| 54 168 | 37 | 2.5 | Float64 | `_balanceByCore! (Q:quadratic.jl:2547)` |

## A held basis: how often it is made again, and what a served point costs

Calls of `_groupBasis!` by class with the milliseconds of a call in brackets; then a point's `solve!` by whether a basis was made in it (made: some group's basis is `first`, `againMoved`, `againDrift`, `own` or `unheld`; held: every group's is `served` or `joined`), in calls and the median's milliseconds; then what all the groups' bases of a solve cost together:

| case | first | served | joined | againMoved | againDrift | own | unheld | none | a point's `solve!` with a basis made: calls, ms | all held: calls, ms | a made call beside the held ones next to it | all the groups' bases, ms a point | of a point's `solve!` | of the solve |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| knap12 | 3 (0.082) | 14 (0.008) | 71 (0.052) | 2 (0.112) |  |  | 4 (0.096) |  | 5, 0.56 | 82, 0.58 | 1.07 (0.57 to 1.17, 5 calls) | 0.054 | 10% | 2.5% |
| lifted3 | 9 (0.055) | 3 (0.007) | 197 (0.044) | 10 (0.052) |  |  |  |  | 7, 1.20 | 61, 1.41 | 1.09 (0.49 to 1.21, 7 calls) | 0.143 | 10% | 3.0% |
| lifted5 | 15 (0.050) | 10 (0.006) | 524 (0.085) | 20 (0.068) |  | 86 (0.119) | 5 (0.087) | 1 (0.010) | 59, 7.07 | 58, 5.88 | 1.11 (0.47 to 2.03, 59 calls) | 0.491 | 8% | 0.7% |
| own | 12 (0.037) | 42 (0.005) | 282 (0.020) | 13 (0.055) | 8 (0.052) |  | 12 (0.077) |  | 19, 1.00 | 85, 2.21 | 0.98 (0.58 to 1.19, 19 calls) | 0.080 | 5% | 0.5% |
| joint | 4 (0.100) | 12 (0.008) | 114 (0.090) | 8 (0.135) | 6 (0.105) | 3 (0.185) | 2 (0.235) |  | 20, 1.05 | 114, 1.97 | 1.05 (0.55 to 1.29, 20 calls) | 0.101 | 6% | 0.6% |
| lifted6 | 24 (0.067) | 12 (0.006) | 1657 (0.084) | 29 (0.067) |  | 156 (0.111) | 114 (0.095) | 19 (0.022) | 142, 14.35 | 148, 12.51 | 1.04 (0.44 to 2.91, 142 calls) | 0.591 | 4% | 0.3% |
| lifted7 | 28 (0.079) | 7 (0.006) | 1268 (0.098) | 49 (0.121) |  | 90 (0.164) | 7 (0.094) | 1 (0.032) | 76, 33.91 | 107, 12.37 | 1.11 (0.40 to 1.97, 76 calls) | 0.808 | 4% | 0.4% |
| lifted8 | 32 (0.085) | 8 (0.006) | 1561 (0.138) | 56 (0.144) |  | 135 (0.156) |  |  | 99, 46.01 | 102, 19.58 | 0.97 (0.38 to 1.74, 99 calls) | 1.230 | 4% | 0.2% |

- **Level zero holds no basis** (a group of one column), so this is of `knap12`, the level-two cases, `own` and `joint`.
- **A held basis is made again at 1% to 9% of a group's points** (because columns moved; in `own` and `joint` because the cores drifted too, 8 of 369 and 6 of 149), and a point's own basis is made beside the held one at up to 13% (`lifted5`, 86 of 661; 6% to 8% with 6 to 8 variables).
- **But it is served as it was at 0.4% to 15% only. At 76% to 90% the columns written since join it, and a joined basis costs what a made one does**: 20 to 140 µs a group, where the first make is 37 to 100 µs, a basis made again 52 to 144 µs, a point's own 111 to 185 µs, and one served as it was 5 to 8 µs.
- **So a point costs the same whether a basis is made in it or held**: a point's `solve!` in which some group's basis is made (the first, again, its own, or with no holder) takes 0.97 to 1.11 times the calls next to it in which every group's is the held one, served or joined (the medians of 5 to 142 such calls; single calls from 0.4 to 2.9).
- **All the groups' bases of a point are 0.05 to 1.2 ms: 4% to 10% of a point's `solve!` and 0.2% to 3% of the solve.** That is the most that holding them better could save, and what it would save is in the joined points: a held basis that takes its written columns without being built again.

## What is open

- Sums of 512 and 513 variables: not run. The sums of 256 and 257 do not converge within the driver's 300 outer steps; why is the playground's to ask.
- Why a column of the level-two solves costs 2.7 times as much with 8 variables as with 7 was not taken apart.
- The trial's three ways were timed on matrices here and not built into a solve. They have been since, with what a count by inertia decides beside the wall's allowance and what is left of a check outside its eigenvalue problems (39% to 72% of it): `experimental/eigenCore`. The rotations' function with its test is `experimental/turnedRotations`.
- One call of each entry point was profiled for its allocations: the one check profiled with 7 variables is a dear one (279 MiB, where the later half's median is 38). The record has each call's functions by bytes as well as the lines above.
- What making an array costs beside the collector's time was not measured, so the seconds a workspace would save are bounded from one side only.
- On a device nothing was measured: these are host solves.
- The split of the kernels' seconds into products over the rows and small ones means nothing at 12 to 257 rows and is not shown; the record has it.

## Files

| file | what it holds |
|---|---|
| the playground's `experiments/entryClocks.jl` | the wrapping in layers, the entry points' clocks, the probes of a basis, the profiled call |
| the playground's `experiments/dualSolveClocks.jl` | the cases, the tables of a solve, the growth of a family |
| the playground's `experiments/callClocks.jl` | the clocks on faer's, BLAS's and LAPACK's entry points (the fan-out study's) |
| the playground's `experiments/checkJacobi.jl` | the eigenvalue problems inside a solve's calls, by the line that asks; the trial on matrices as they came |
| the playground's `experiments/results/checkJacobi-e167014-Q52754e0.txt` | its record (a first run, whose trial kept only the solve's first matrices, of orders one to five, is not in the repository) |
| the playground's `experiments/results/dualSolveClocks-4364df7-Q52754e0.txt` | the record |
| the playground's `experiments/results/dualSolveProfile-80fbf0f-Q52754e0.txt` | the session on the solve's own profile on the same commit and machine, without clocks |
