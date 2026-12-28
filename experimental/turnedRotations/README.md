# The rotations started from the precision below

**Status: measured, 2026-12-28.** Asked by the session on the solve (its C.7c, after `experimental/dualSolveClocks`' trial on the wall's matrices): the Hermitian eigenvalue problem of an extended type by the package's rotations, started from the eigenvectors of the matrix's rounding to the precision below, as a function with the signatures of `hermitianEigen(::JuliaBackend, A)` and `hermitianEigenvalues`, with its test, so that it can be moved into `src/linalg/julia.jl`. Nothing under `src/` is changed.

- `turnedRotations.jl`: `turnedEigen(A; maxSweeps = 100)` and `turnedEigenvalues(A; maxSweeps = 100)`; with the restructuring's recorded rotations, `turnedRecorded` and `turnedAccumulated`.
- `tests.jl`: 324 assertions (351 where the package records its rotations), which pass on Julia 1.13.5 and 1.10.14 on `main` at `29b1252` and on `claude/restructure-stage3` at `7125d3e`.
- `matrices.jl`, `measure.jl`: the families and the two tables below; `results/`.

## What it does

A in the type T is rounded to the type below, W (Float64 for Double64, Double64 for BigFloat), after a scaling by a power of two; W's eigenvectors are taken by the same rotations, which cost a small part of Double64's in Float64 (and W's own are turned in their turn); they are made orthonormal in T by Newton and Schulz's steps, V ← V(3I − VᴴV)/2, until VᴴV − I is T's rounding (a step or two from Float64 to Double64, more to a BigFloat); H = VᴴAV is formed in T; and the package's rotations run on H, which is diagonal already to W's rounding. The eigenvalues are H's diagonal and the vectors V times the rotations' product.

What it returns is as right as today's: V is orthonormal to T's rounding, so H has A's eigenvalues each to that rounding of its own size (a congruence by I + E moves an eigenvalue by at most 2‖E‖ of itself), and the sweeps on H are the package's own. A matrix is left as it is, and the rotations start from it as today, where its order is below 8, where T has no type below it (Float64, Float32), where it is zero or has an entry that is not finite, and where W's sweeps do not end or its vectors do not become orthonormal (neither was seen).

## By order: what it gains

Hermitian matrices as the wall's (a Gram matrix less a shift, eigenvalues of both signs) in Double64, alone on the machine, one thread, `main` at `29b1252`; milliseconds, the least of five. Turned from every order here, to see where it begins to pay:

| order | with the vectors: as it is, ms | sweeps | turned, ms | sweeps | times | turned by LAPACK's vectors, ms | the eigenvalues alone: as it is, ms | turned, ms | times |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.0001 | 1 | 0.0003 | 1 | – | 0.0005 | under 0.0001 | 0.0002 | – |
| 2 | 0.0003 | 2 | 0.0010 | 2 | 0.30 | 0.0015 | 0.0002 | 0.0009 | 0.22 |
| 3 | 0.0028 | 4 | 0.0043 | 2 | 0.65 | 0.0048 | 0.0022 | 0.0041 | 0.54 |
| 4 | 0.0068 | 6 | 0.0062 | 3 | 1.10 | 0.0077 | 0.0055 | 0.0058 | 0.95 |
| 5 | 0.0134 | 6 | 0.0139 | 3 | 0.96 | 0.0141 | 0.0106 | 0.0129 | 0.82 |
| 6 | 0.0248 | 7 | 0.0230 | 3 | 1.08 | 0.0237 | 0.0196 | 0.0220 | 0.89 |
| 7 | 0.0378 | 7 | 0.0341 | 3 | 1.11 | 0.0341 | 0.0296 | 0.0320 | 0.93 |
| 8 | 0.0668 | 8 | 0.0500 | 3 | 1.34 | 0.0478 | 0.0520 | 0.0472 | 1.10 |
| 10 | 0.133 | 8 | 0.0989 | 3 | 1.35 | 0.0907 | 0.101 | 0.0914 | 1.10 |
| 12 | 0.220 | 8 | 0.172 | 3 | 1.28 | 0.146 | 0.167 | 0.157 | 1.07 |
| 14 | 0.365 | 9 | 0.262 | 3 | 1.39 | 0.235 | 0.274 | 0.239 | 1.15 |
| 16 | 0.556 | 9 | 0.320 | 3 | 1.74 | 0.272 | 0.411 | 0.284 | 1.45 |
| 18 | 0.739 | 8 | 0.463 | 3 | 1.60 | 0.389 | 0.538 | 0.395 | 1.36 |
| 20 | 1.118 | 9 | 0.626 | 3 | 1.79 | 0.494 | 0.812 | 0.551 | 1.47 |
| 22 | 1.498 | 10 | 0.788 | 3 | 1.90 | 0.630 | 1.078 | 0.690 | 1.56 |
| 24 | 1.920 | 9 | 1.004 | 3 | 1.91 | 0.828 | 1.377 | 0.884 | 1.56 |
| 25 | 2.124 | 9 | 1.094 | 3 | 1.94 | 0.916 | 1.524 | 0.964 | 1.58 |

- **With the vectors: 1.3 times faster from order 8, 1.7 at 16, 1.9 at 25**; the eigenvalues alone 1.1, 1.4 and 1.6. Three sweeps for seven to ten.
- **Below order 8 it gains nothing or loses**, so the function does not turn there: at orders 1 to 7 it runs the package's own lines on the same matrix, and returns its bits (the test asserts it).
- **Turned by LAPACK's eigenvectors it would be a tenth to a fifth faster still** (the column beside), since LAPACK's decomposition in Float64 costs less than the rotations'. It is not what the function does, for the reason below.

## By family: where it holds

How far the eigenvalues and vectors are from the same rotations in BigFloat of 2048 bits, as the package has them today, turned, and turned by LAPACK's vectors (the dualSolveClocks trial's way), on 53 matrices of orders 9, 16 and 25 (and 1 to 7, which are not turned): as the wall's; eigenvalues of both signs; one eigenvalue zero; rank deficient by three; a cluster of four within 10⁻²⁰, closer than Float64 resolves; four equal eigenvalues; graded over 30 and 12 orders of magnitude, definite and not, falling and rising along the diagonal; complex Hermitian; and BigFloat's own, with entries of 2¹⁴⁰⁰ and graded over 800 orders of magnitude, past what Double64 holds.

| the family | matrices | the worst eigenvalue by its own size: as it is | turned | by LAPACK's vectors | by the largest's: as it is | turned | the vectors' residual: as it is | turned | from orthonormal: as it is | turned | sweeps: as it is | turned |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| as the wall's | 3 | 3.5e-30 | 1.1e-30 | 4.7e-31 | 2.2e-30 | 4.8e-32 | 9.9e-31 | 3.5e-32 | 4.1e-30 | 1.7e-31 | 7 to 9 | 3 |
| negative and positive, none zero | 3 | 2.8e-30 | 1.4e-31 | 2.5e-31 | 2.2e-30 | 2.2e-32 | 8.9e-31 | 2.1e-32 | 3.5e-30 | 1.7e-31 | 8 to 9 | 3 |
| one eigenvalue zero | 3 | 2.8e-30 | 1.3e-31 | 1.1e-31 | 2.3e-30 | 2.7e-32 | 1.0e-30 | 3.2e-32 | 3.6e-30 | 1.6e-31 | 8 to 9 | 3 |
| three eigenvalues zero | 3 | 2.7e-30 | 9.1e-32 | 8.5e-32 | 2.4e-30 | 3.7e-32 | 1.0e-30 | 2.8e-32 | 3.5e-30 | 4.8e-31 | 10 to 13 | 6 |
| a cluster of four within 1e-20 | 3 | 2.9e-30 | 2.9e-31 | 2.9e-31 | 2.4e-30 | 9.7e-32 | 1.4e-30 | 6.4e-32 | 4.1e-30 | 4.1e-31 | 9 to 11 | 5 |
| four equal eigenvalues | 3 | 2.8e-30 | 1.5e-31 | 7.3e-32 | 2.4e-30 | 4.9e-32 | 1.4e-30 | 3.7e-32 | 3.7e-30 | 2.4e-31 | 8 to 10 | 3 |
| graded over 30 decades, definite | 3 | 3.4e-31 | 6.1e-31 | 8.0e-30 | 9.2e-32 | 1.4e-31 | 9.2e-32 | 1.4e-31 | 3.4e-31 | 6.3e-31 | 3 to 4 | 2 |
| graded over 30 decades, both signs | 3 | 3.6e-31 | 7.3e-31 | 9.3e-28 | 1.2e-31 | 9.9e-32 | 1.2e-31 | 9.9e-32 | 3.7e-31 | 7.3e-31 | 3 to 4 | 2 |
| graded over 30 decades, rising | 3 | 4.6e-31 | 4.0e-31 | 4.2e2 | 1.6e-31 | 8.1e-33 | 1.6e-31 | 8.1e-33 | 5.0e-31 | 3.9e-31 | 6 | 2 |
| graded over 12 decades, definite | 3 | 6.2e-31 | 6.0e-32 | 1.8e-30 | 4.5e-31 | 6.0e-32 | 4.4e-31 | 6.0e-32 | 6.6e-31 | 3.2e-32 | 4 | 2 |
| complex, as the wall's | 3 | 2.7e-30 | 2.7e-31 | 2.6e-31 | 2.3e-30 | 4.6e-32 | 1.2e-30 | 3.4e-32 | 3.6e-30 | 4.3e-31 | 8 to 9 | 3 |
| complex, graded over 30 decades | 3 | 4.0e-31 | 1.0e-31 | 6.9e-30 | 1.3e-31 | 3.9e-33 | 1.3e-31 | 3.9e-33 | 3.3e-31 | 7.4e-32 | 3 to 4 | 2 |
| as the wall's, orders 1 to 7 (not turned) | 7 | 5.7e-31 | 5.7e-31 | 5.8e-32 | 4.9e-31 | 4.9e-31 | 3.4e-31 | 3.4e-31 | 7.3e-31 | 7.3e-31 | 1 to 7 | 1 to 7 |
| BigFloat, as the wall's | 2 | 4.1e-76 | 2.5e-76 | – | 2.6e-76 | 1.6e-76 | 1.7e-76 | 1.0e-76 | 6.7e-76 | 3.7e-76 | 9 to 10 | 3 |
| BigFloat, entries of 2^1400 | 2 | 3.5e-76 | 2.1e-76 | – | 2.3e-76 | 1.4e-76 | 1.5e-76 | 8.4e-77 | 7.0e-76 | 3.2e-76 | 9 to 10 | 3 |
| BigFloat, graded over 30 decades | 2 | 2.9e-76 | 6.6e-77 | – | 1.3e-76 | 6.6e-77 | 1.3e-76 | 6.6e-77 | 3.0e-76 | 8.1e-77 | 4 | 2 to 3 |
| BigFloat, graded over 800 decades | 2 | 1.2e-77 | 1.2e-77 | – | 5.4e-112 | 5.4e-112 | 5.4e-112 | 5.4e-112 | 3.9e-110 | 3.9e-110 | 2 | 2 |
| BigFloat, complex, as the wall's | 2 | 3.7e-76 | 4.2e-76 | – | 2.6e-76 | 1.1e-76 | 1.5e-76 | 5.9e-77 | 7.1e-76 | 3.3e-76 | 9 to 10 | 3 |

Each cell is the worst of its family's matrices; ε of Double64 is 4.9 × 10⁻³², of a BigFloat of 256 bits 1.7 × 10⁻⁷⁷. An eigenvalue is measured by its own size where the matrix is graded, and elsewhere where it is above nε of the largest.

- **Turned, every measure is within nε on every matrix in Double64**, n the order (the worst is 0.93 nε, a graded matrix's small eigenvalue by its own size; today's worst is 3.3 nε), and within 1.5 nε in BigFloat (today's 2.9). The test asserts 16 nε of each.
- **It is the closer of the two on 38 to 41 of the 46 matrices that are turned, depending on the measure, and not on all.** Where the matrix is not graded it is closer by a factor of 9 to 36 at the median: three sweeps' rounding for nine's. On five of the matrices graded over 30 orders of magnitude today's is the closer, by up to 3.7 times (from orthonormal by 6.3 × 10⁻³¹ for 1.7 × 10⁻³¹ at order 16), and on four of BigFloat's by up to 1.6 times.
- **Three sweeps where today takes seven to ten**; five where four eigenvalues lie within 10⁻²⁰ of each other and six where three are zero, for nine to thirteen (Float64's vectors of a cluster are any basis of it, and the block is not diagonal after the turn; four equal eigenvalues take three, their block being a multiple of the identity in any basis); two or three on graded matrices, which take two to six today.
- **The eigenvalues alone are the decomposition's, bit for bit**, on every matrix.
- **LAPACK's vectors must not be used for the turn.** On matrices graded with their large entries last, turning by them leaves the small eigenvalues wrong by 1.1e-12 to 420 times of their own size, where the rotations' turn has them to 10⁻³¹: LAPACK's vectors of a small eigenvalue are right to ε of the largest only, and VᴴAV then rounds a small eigenvalue's entries at the size of a large one's. The rotations' eigenvectors of a graded matrix are graded with it. (With the large entries first, LAPACK's turn loses three to four digits of the small eigenvalues and no more.)

## What moving it into the package takes

- **The two functions as they are** replace `hermitianEigen(::JuliaBackend, A)` and `hermitianEigenvalues`: for Float64 and Float32, and below order 8, they are today's code path.
- **The recorded rotations need their start.** `_recordedEigenvalues` would return the rotations on the turned matrix, and `_accumulatedVectors` would accumulate them on V in place of the identity (`turnedAccumulated`, the same loop: `turnedEigen`'s vectors to the bit). `_JacobiRotations` has no field for V; the playground's `experiments/checkInertia.jl` keeps it beside the rotations to time the dual solves with it.
- **`maxSweeps` bounds both the sweeps of W and those of T.** Where W's do not end within it the matrix is not turned, so the function throws where today's would and nowhere else.
- **One allocation more than today for a turned matrix**: W's copy and its vectors, V in T, and the products of H = VᴴAV, which are LinearAlgebra's generic ones in T (three of order n³).

## What is open

- **The dual solves with it** are timed in the playground (`experiments/checkInertia.jl`, the variants `turned` and `both`; `experimental/eigenCore` has the table). Five of the six take the same steps to the same dual; sum81 takes 143 steps for 140 and ends at a dual of 1.842 × 10⁻⁹ for 1.807 × 10⁻⁹. I put that down to the two numbers that steer a search, which are read from the eigenvalues and differ in their last bits; it was not traced.
- **Orders above 25** were not timed here; `experimental/eigenCore` has the sweeps to order 64, turned and not.
- **A BigFloat of more than 256 bits** takes more of Newton and Schulz's steps, which the function takes by itself; it was tested at 256.
- Not done: a device (these are small matrices on the host), and the complex type's timing (its accuracy is in the table).
