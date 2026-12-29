# A definite check's extended arithmetic, line by line

**Status: measured, 2026-12-28.** Sean's question of that day, after `experimental/dualSolveClocks` (a dual solve spends four fifths of its time in its definite checks, and those in eigenvalue problems of the extended type): go over that code with a fine-toothed comb, and say what of its extended arithmetic is essential to accuracy and what can run in the working precision or on a device. This folder reads the path of a check with the wall's span eliminated, `_wallCheck` down to the Julia backend's loops, on `claude/restructure-stage3` at `7125d3e` (with the playground's `claude/restructure-stage2` at `ecae646`), clocks it by function and by line at five sizes, and measures every change it proposes twice: the kernel alone, and the dual solves with it. Nothing under `src/` is changed: the solves run the package with the functions in question defined again in the session.

- `leanRotations.jl`: `LeanRotations.jacobi!` (the package's sweeps, the same bits, less arithmetic), `vectorsOf` (the eigenvectors of chosen eigenvalues from recorded rotations) and `spanProduct` (S̃'s product by the package's kernel of twice the precision).
- `tests.jl`: 261 assertions, which pass on `claude/restructure-stage3` at `7125d3e` (243 on `main` at `29b1252`, which records no rotations), Julia 1.13.5.
- `measure.jl`: the kernels alone; `results/kernels-Q7125d3e.txt`.
- In the playground's `experiments/`: `checkByFunction.jl` (the clocks and the profile of sections 1 and 2), `checkInertia.jl` (the probe of the counts, and the solves under each change: section 4), `checkLeft.jl` (what is left of a check under a change), `checkTolerance.jl` and `checkSchedule.jl` (the checks' bracket, fixed and tied to the barrier's stage: section 5); their records in `experiments/results/`.

## The findings

1. **A check is its counts' arithmetic in the extended type on the host**: 91 to 97% of it. A check takes 14 to 17 counts and a count forms S̃ twice; a fifth to a half of a check is the rotations that decompose each S̃ (`_jacobi!`), and 8 to 25% is S̃'s product by LinearAlgebra's generic method, the one product of a count that does not go through the package's kernel, and it grows with the rows. *Sections 1 and 2.*
2. **A count needs none of those decompositions.** With its three readings by the inertia, the search's two numbers from Float64's eigenvectors with their eigenvalues as Rayleigh quotients in the extended type, and S̃'s product through the kernel, the four sums are solved 1.4 to 2.3 times faster (sum81: 7.30 to 3.22 s) by the same steps to the same certified dual in all 17 digits; their checks go from 6.3 to 2.6 s. *Section 4.*
3. **Three changes that touch no method give 1.2 to 1.4 times**: the sweeps with their rows mirrored (the same bits, 1.3 to 1.5 times a decomposition), S̃'s product through the kernel (7 to 8 times that line), and two eigenvectors from the recorded rotations for all of them (4 to 32 times that line). *Sections 3 and 4.*
4. **What has to be in the extended type is one kernel over the rows and small problems of the span's order.** Every sum of a count over the rows is then `_addTwiceTimes!`, a product of an array of the working precision with columns of two words: 1 ns a term on one thread, and one thread is what `main`'s threaded kernel gives the products that end in a small matrix. The Gram solves and the inertias do not grow with the rows. On this card a device has nothing over the host's threads for that kernel. *Sections 3 and 5.*
5. **The extended precision serves the end of every search**: four of five S̃ that a count reads need it, because an eigenvalue is still undecided or decided by less than Float64's allowance. That holds at wider brackets too in the sums (seven of ten at 4 500 ε), where a count's first solve near the wall is what leaves it undecided. *Section 5.*
6. **The solves do not need their checks' bracket at 4 ε, and the path is not the bracket's.** 29 of 30 solves at brackets from 9 ε to 4.5 × 10⁵ ε converge by the solve's own test, by other paths; the seconds follow the walls that a path gathers (12 to 15 walls: 1.5 to 3.1 s at 81 to 129 variables; 24, the model's limit: 5.5 s, 7.3 s, and one solve that does not converge). *Section 5.*
7. **With the bracket tied to the barrier's stage** (Sean's suggestion) every solve converges, to the default's gap and residual or better, and a check costs 1.5 to 2.5 times less while the barrier is far from its floor. **The last mile gains nothing from it and is the majority**: the passes under R/s = 10⁻³ and the feasibility phase are 53 to 73% of a sum's seconds with the default and 51 to 80% with a schedule. A late check is dear by what each S̃ costs, as the walls have grown, and not by how many it reads. With 2 as well a check costs about 3 times less before the last pass and 2 times less in it (sum81: 7.2 to 3.8 s; sum21: 0.67 to 0.24 s). *Section 5.*
8. **As it ships the larger sum does not converge; a larger wall model is one way out, and both changes show there** (Sean's advice). sum257 spends its 300 outer passes at the limit of 24 walls; with the larger model (`--capacity=48`: 14 sources that may grow to 96) it converges in 148 s, in 55 s without a decomposition in a count (the same steps), in 9.0 s with the bracket tied to the stage, by a path of 27 walls for 56, and in 5.4 s with both. *Section 4.*
9. **That shorter path is not the bracket's doing, and the sum does not need the larger model** (`experimental/faceSources`, which followed Sean's "dig in here"). A refused check gives the solve a source on one coordinate, and the sum's face cannot be held by such sources short of nearly one a variable; the path with the wide bracket happened to take two spread ones early. With a spread source in the refused check's place the sums of 256 to 2049 variables converge at the shipped capacity with 12 to 14 walls, and with four sources at most sum257 takes 1.6 to 1.7 s. Every end named in sections 4 and 5 for the default, the scheduled and the `none` solves was recomputed in BigFloat there and is as the solve says; the solves of the tolerance sweep and of the single levers were not audited.
10. **At 2049 rows and four walls a check is the extended type's handling of arrays, and the decompositions are nothing.** With the count at a flat diagonal in (`experimental/faceSources`, finding 11) the checks are 77 to 89% of a solve of 2049 variables, and one of them under the profile (0.13 s, 32 counts) is 97% inside `_extended`, with 88% of its innermost frames in Julia outside the packages: `V' * AV` of `_wallParts` has a quarter, and the kernel's lines that split and join its arrays of two words 15%, against 12% for its loop. Without a decomposition in a count and with S̃'s product through the kernel the same check takes 0.13 s still, and the solves 7.7 to 10.3 s for 9.6 to 12.3. *Section 7.*

## 1. What a check is made of

A check (`_wallCheck`, `src/solve/wall.jl`) is a search for λ_min on certified counts. A count at the shift μ (`_wallCount`) factors the held quadratic's structure at ν = μ + δ in the working precision (`_wallShifted`), solves it for the span's K columns, and reads the inertia of S(μ) from S̃ = Ṽᴴ(A − μ)Ṽ and the residual r = P⊥(A − μ)Ṽ, both formed in the extended precision on the host (`_wallSchur`, `_wallParts`): S(μ) = S̃ − rᴴB_μ⁺r, so an eigenvalue of S̃ farther from zero than e = ‖r‖²/δ + the allowance for S̃'s own rounding is decided. Where one is not, the solve is corrected from r and S̃ formed again (`_wallRefined`). The search then reads two numbers of S̃'s eigenvectors that choose its next shift (`_wallReadings`).

Under the clocks (`checkByFunction.jl`; four Julia and four BLAS threads, the machine otherwise idle, the faer backend; a clocked solve is 2 to 9% slower than the same solve under the sampling profile):

| case | rows | K | the solve, s | its checks, s | checks | counts a check | S̃ formed a count | decompositions a check | ms a check | the structure at the shifts, % of the checks |
|---|---|---|---|---|---|---|---|---|---|---|
| sum21 | 21 | 12 | 0.777 | 0.632 | 106 | 14.4 | 1.97 | 29.4 | 6.0 | 5.7 |
| sum81 | 81 | 24 | 7.562 | 6.336 | 182 | 17.2 | 1.92 | 34.1 | 34.8 | 2.1 |
| sum129 | 129 | 20 | 3.821 | 2.811 | 155 | 16.0 | 1.96 | 32.5 | 18.1 | 3.0 |
| sum128 | 128 | 13 | 1.862 | 1.420 | 131 | 14.1 | 2.07 | 30.1 | 10.8 | 4.0 |
| sum257 | 257 | 24 | 174.681 | 137.037 | 1329 | 14.1 | 1.75 | 25.6 | 103.1 | 1.6 |

- **A check takes 14 to 17 counts, a count forms S̃ twice** (the first solve's, and a correction at three counts of five), **and a check runs the rotations 26 to 34 times**: on each S̃ formed with its eigenvalues, twice a count, on the span's own matrix at its start and on the last S̃ at its end. One of a count's decompositions is read for its vectors.
- **91 to 97% of a check's samples are in the extended arithmetic on the host** (under `_extended`); the structure's factorization at the shifts and its solves, which are the working precision's, are the 2 to 6% of the last column. The search itself costs nothing.

## 2. Where its time goes

A function's own seconds as a share of the checks', under the clocks:

| its own seconds, % of the checks | sum21 (21 rows, K = 12) | sum81 (81 rows, K = 24) | sum129 (129 rows, K = 20) | sum128 (128 rows, K = 13) | sum257 (257 rows, K = 24) |
|---|---|---|---|---|---|
| the rotations (`_jacobi!`) | 46.6 | 46.8 | 31.3 | 21.7 | 34.4 |
| `_wallParts` itself, seven to nine tenths of it S̃'s product | 11.5 | 17.8 | 24.5 | 29.1 | 29.0 |
| the kernel of twice the precision (`_addTwiceTimes!`) | 6.5 | 9.9 | 16.3 | 16.5 | 15.2 |
| its wrapper (`multiply!`) | 5.5 | 1.9 | 3.5 | 6.1 | 1.8 |
| the vectors accumulated (`_accumulatedVectors`) | 5.8 | 7.4 | 4.2 | 2.5 | 7.6 |
| the Gram solves (`_gramSolve`) | 6.0 | 6.1 | 4.0 | 2.9 | 5.1 |
| `_wallSchur` itself | 1.0 | 1.6 | 2.3 | 2.9 | 1.1 |
| `_wallCount` itself | 2.1 | 1.3 | 2.8 | 3.1 | 1.6 |
| `_leastResidual!` | 0.7 | 1.1 | 1.8 | 3.7 | 0.2 |
| every other function | 14.3 | 6.1 | 9.3 | 11.5 | 4.0 |
| µs a call: the rotations | 94 | 478 | 175 | 78 | 1386 |
| µs a call: `_wallParts` itself | 24 | 188 | 141 | 108 | 1214 |
| MiB allocated in the checks | 441 | 3284 | 2090 | 1255 | 67358 |

The lines that hold more than 3% of a check's samples (the sampling profile of the same solves without the clocks; sum257's profile filled its buffer before the solve ended, so its lines are those of the solve's first part, and its clocks, which are whole, agree with them):

| a check's samples, %, by the innermost line of Quadratics | sum21 | sum81 | sum129 | sum128 | sum257 |
|---|---|---|---|---|---|
| `_wallParts`, line 752: `St = V' * AV` | 7.9 | 16.0 | 20.2 | 20.4 | 25.4 |
| `_jacobi!`, line 303: a rotation on H's columns | 15.1 | 17.0 | 11.0 | 7.0 | 12.6 |
| `_jacobi!`, line 310: the same on H's rows | 13.5 | 16.4 | 10.1 | 6.6 | 12.0 |
| `_accumulatedVectors`, line 258 | 6.0 | 7.6 | 4.3 | 2.5 | 7.6 |
| `_addTwiceTimes!`, line 60: the result put together from its three words | 2.9 | 2.3 | 4.9 | 6.0 | 3.0 |
| `_jacobi!`, line 291: t, with a square root | 5.3 | 3.4 | 2.9 | 2.7 | 2.1 |
| `_jacobi!`, line 294: c, with a square root | 5.1 | 3.4 | 2.6 | 2.4 | 2.0 |
| `_addTwiceTimes!`, line 57: the kernel's loop | 1.6 | 2.8 | 4.0 | 4.1 | 4.9 |
| `_jacobi!`, line 299: a rotation recorded | 3.6 | 0.8 | 1.0 | 0.9 | 0.6 |
| `multiply!`, line 31: `Matrix(A)` | 0.8 | 0.5 | 1.1 | 3.4 | 0.8 |
| `_substitute!`, line 137: the Gram solves' substitution | 3.2 | 2.8 | 1.7 | 1.5 | 2.5 |

- **The rotations are a fifth to a half of a check** (`_jacobi!`, `src/linalg/julia.jl:267`), and two lines are seven tenths of them: 303, a rotation applied to the columns of H, and 310, the same rotation applied to its rows. H is Hermitian and the rows are the mirror of the columns: line 310 forms again what line 303 has. Lines 291 and 294 are the two square roots of a rotation; the skip test before them (282 to 285) takes a third, in the extended type, for every pair of every sweep, the last sweep's too, which only tests.
- **S̃'s product is the next, and it grows with the rows**: line 752, `St = V' * AV`, 8% of a check at 21 rows, 16% at 81, 20% at 129 and 25% at 257. Both factors are of the extended type, so the product is LinearAlgebra's generic one, 7.5 ns a term (section 3). Every other product over the rows in a check has a factor in the working precision and goes through the package's kernel for that, `_addTwiceTimes!`, at 1 ns a term: A times Ṽ, and the two products of each projection.
- **The eigenvectors of every S̃ that a search reads are accumulated whole** (`_accumulatedVectors`, line 258: 4 to 8%), K of them, for the two that `_wallReadings` takes.
- **The kernel's wrapper copies both factors at every call** (`multiply!`, lines 29 and 31: `Matrix(B)`, `Matrix(A)`; 2 to 6% of a check as its own time), and the kernel allocates three arrays of its result's size (`high`, `low`, `rest`): seven calls for each S̃ formed, 0.5 GiB a solve at sum81 and 14 GiB at sum257. The rotations recorded for the vectors are 0.8 GiB at sum81 and 11 GiB at sum257, a tuple of four entries pushed for every rotation of every decomposition, of which one in two is read.
- **The Gram solves of the projections** (`_gramSolve`, by `_substitute!`: 3 to 6%) are substitutions of the extended type in a system of the span's order, two for each S̃ formed.
- **What is not there**: the collector is 2 to 5% of a check's samples, dispatch under 2%, BLAS and faer under 2% together.

## 3. The kernels alone

`measure.jl` on `claude/restructure-stage3` at `7125d3e`, the machine alone, one Julia thread; the least of five.

**The sweeps** (`LeanRotations.jacobi!`): the rows of H after a rotation copied from its columns, the pair's own 2 × 2 block formed as it was, and the skip test decided on the entries' leading words wherever it is not within a factor of two of its threshold. The matrices are as the wall's; ms as the package has them, lean, and the ratio:

| type | order | the eigenvalues alone: as it is, ms | lean, ms | times | with the vectors: as it is, ms | lean, ms | times | turned, with the vectors: as it is, ms | lean, ms | times |
|---|---|---|---|---|---|---|---|---|---|---|
| Double64 | 4 | 0.0055 | 0.0049 | 1.11 | 0.0068 | 0.0059 | 1.14 | 0.0019 | 0.0016 | 1.17 |
| Double64 | 8 | 0.0516 | 0.0410 | 1.26 | 0.0664 | 0.0562 | 1.18 | 0.0183 | 0.0138 | 1.32 |
| Double64 | 12 | 0.1633 | 0.1238 | 1.32 | 0.2202 | 0.1786 | 1.23 | 0.0559 | 0.0449 | 1.25 |
| Double64 | 16 | 0.4105 | 0.2904 | 1.41 | 0.5565 | 0.4347 | 1.28 | 0.1281 | 0.0992 | 1.29 |
| Double64 | 20 | 0.7774 | 0.5378 | 1.45 | 1.0749 | 0.8285 | 1.30 | 0.2479 | 0.1912 | 1.30 |
| Double64 | 24 | 1.3294 | 0.8933 | 1.49 | 1.8598 | 1.4166 | 1.31 | 0.4720 | 0.3509 | 1.35 |
| Double64 | 32 | 3.2069 | 2.0836 | 1.54 | 4.5362 | 3.4210 | 1.33 | 1.0924 | 0.8167 | 1.34 |
| Double64 | 48 | 10.9646 | 6.8868 | 1.59 | 15.8370 | 11.7081 | 1.35 | 3.6786 | 2.7016 | 1.36 |
| Double64 | 64 | 26.7041 | 17.9306 | 1.49 | 38.3952 | 29.9566 | 1.28 | 8.6079 | 6.6824 | 1.29 |
| complex Double64 | 8 | 0.2599 | 0.2082 | 1.25 | 0.3283 | 0.2764 | 1.19 | 0.0730 | 0.0615 | 1.19 |
| complex Double64 | 16 | 2.0864 | 1.4885 | 1.40 | 2.8134 | 2.2077 | 1.27 | 0.7104 | 0.5581 | 1.27 |
| complex Double64 | 24 | 6.7112 | 4.4618 | 1.50 | 9.2552 | 7.0252 | 1.32 | 2.3578 | 1.7900 | 1.32 |
| BigFloat | 8 | 0.9876 | 0.6926 | 1.43 | 1.2820 | 0.9768 | 1.31 | 0.3365 | 0.2560 | 1.31 |
| BigFloat | 16 | 8.6265 | 5.3462 | 1.61 | 12.2562 | 9.0665 | 1.35 | 2.6837 | 1.9668 | 1.36 |
| BigFloat | 24 | 30.4271 | 17.7542 | 1.71 | 43.2466 | 30.2578 | 1.43 | 9.1781 | 6.3369 | 1.45 |

- **The same bits in every line**, of H, of the vectors and of the rotations recorded: the test asserts it on every family of `experimental/turnedRotations`, with entries that are not numbers too. A product and a sum of two do not depend on their terms' order, in a double word either, and conjugation is exact, so the mirrored rows are the bits that line 310 computes.
- **1.3 to 1.5 times for the eigenvalues alone from order 8, 1.2 to 1.35 with the vectors**, the same on a matrix turned by `experimental/turnedRotations`, and more in BigFloat, where an operation costs more beside the loop.

**Two eigenvectors from recorded rotations** (`vectorsOf`): the rotations applied from the last back to two unit vectors, four products a rotation, where `_accumulatedVectors` applies each to all K rows of K columns.

| order | rotations recorded | `_accumulatedVectors`, ms | `vectorsOf` for two, ms | times | the two apart, ε |
|---|---|---|---|---|---|
| 4 | 25 | 0.0013 | 0.0007 | 1.9 | 0.4 |
| 8 | 154 | 0.0177 | 0.0046 | 3.9 | 1.1 |
| 12 | 402 | 0.0560 | 0.0091 | 6.2 | 1.0 |
| 16 | 749 | 0.1418 | 0.0174 | 8.1 | 0.8 |
| 20 | 1345 | 0.3241 | 0.0319 | 10.2 | 1.0 |
| 24 | 2013 | 0.5687 | 0.0468 | 12.2 | 2.0 |
| 32 | 3681 | 1.3870 | 0.0843 | 16.4 | 1.6 |
| 48 | 8916 | 4.9990 | 0.2063 | 24.2 | 1.7 |
| 64 | 16812 | 12.5850 | 0.3890 | 32.4 | 1.2 |

- **4 times at order 8, 12 at 24, 32 at 64**, and the two vectors are the accumulated ones' columns to 2 ε or less (the products are taken in another order).

**S̃'s product** (`spanProduct`): VᴴW with V's leading words as the factor in the working precision of the package's kernel, and one product in double precision for V's trailing words, whose own rounding is ε² of the terms.

| rows | columns | the generic product, ms | ns a term | `spanProduct`, ms | ns a term | times | off the product in BigFloat, ε of \|V\|ᵀ\|W\|: the generic | `spanProduct` |
|---|---|---|---|---|---|---|---|---|
| 21 | 12 | 0.0255 | 8.43 | 0.0058 | 1.93 | 4.4 | 0.36 | 0.16 |
| 81 | 24 | 0.3608 | 7.73 | 0.0480 | 1.03 | 7.5 | 0.35 | 0.36 |
| 129 | 20 | 0.3968 | 7.69 | 0.0509 | 0.99 | 7.8 | 0.45 | 0.28 |
| 257 | 24 | 1.1149 | 7.53 | 0.1322 | 0.89 | 8.4 | 0.39 | 0.21 |
| 10000 | 24 | 41.9251 | 7.28 | 5.7036 | 0.99 | 7.4 | 0.43 | 0.03 |
| 100000 | 24 | 417.8338 | 7.25 | 55.8523 | 0.97 | 7.5 | not taken | not taken |
| 100000 | 96 | 6688.5327 | 7.26 | 841.0644 | 0.91 | 8.0 | not taken | not taken |

- **7.4 to 8.4 times from 81 rows, at 1 ns a term for 7.3 to 7.7**, and as near the product in BigFloat as the generic one (under half an ε of |V|ᵀ|W| in every entry, both).
- **At the sizes the photonics problems have, this line alone is seconds a count**: 0.42 s at 10⁵ rows and 24 columns and 6.7 s at 96 columns as it is, 0.06 and 0.84 s by the kernel, on one thread.
- **On `main` at `29b1252` the three tables are the same** (`results/kernels-Q29b1252.txt`; it records no rotations), and four Julia threads give this product nothing: `main`'s kernel takes its pieces by the rows of its result, of which a product that ends in a K by K matrix has K (`results/kernels-Q29b1252-t4.txt`: 835 ms for 838).

## 4. The dual solves with each change

`experiments/checkInertia.jl` defines the functions in question again in a session (the text of `_wallCount`, `_wallParts` and `_wallReadings` read from the package in use, the lines named replaced; the script stops where a line is not as it was at `7125d3e`) and solves checkJacobi.jl's six cases once to compile and once for the seconds. The machine alone, four Julia and four BLAS threads. Two runs of the package as it is, forty minutes apart, differ by under 2% in five cases and by 14% in cut32, whose quarter of a second is not the checks'; the lines marked ¹ are of the earlier run, and their ratio is to that run's own 7.313 s.

| | sum21, s | sum81, s | sum129, s | sum128, s | cut32, s | lifted5, s | sum81, times | the steps and the dual |
|---|---|---|---|---|---|---|---|---|
| the package as it is | 0.660 | 7.301 | 3.581 | 1.687 | 0.272 | 7.741 | 1.00 | – |
| `lean`: the sweeps by `LeanRotations.jacobi!` | 0.610 | 6.393 | 3.297 | 1.607 | 0.239 | 7.572 | 1.14 | as it is, to the 17 digits |
| `product`: S̃'s product by `spanProduct` | 0.668 | 6.595 | 3.123 | 1.459 | 0.233 | 7.794 | 1.11 | lifted5: the same steps, the dual −0.2499999954713 for −0.2499999954773; the others as it is |
| `vectors`: the readings from two eigenvectors of the recorded rotations | 0.648 | 6.889 | 3.462 | 1.643 | 0.241 | 7.617 | 1.06 | as it is, to the 17 digits |
| the three together | 0.553 | 5.161 | 2.764 | 1.349 | 0.259 | 7.776 | 1.41 | lifted5: the same steps, the dual −0.2499999954713 for −0.2499999954773; the others as it is |
| `inertia`: a count's three readings by the inertia, one decomposition a count ¹ | 0.534 | 5.773 | 3.054 | 1.501 | 0.241 | 7.497 | 1.27 | as it is, to the 17 digits |
| the four together | 0.441 | 4.107 | 2.420 | 1.198 | 0.235 | 7.610 | 1.78 | lifted5: the same steps, the dual −0.2499999954713 for −0.2499999954773; the others as it is |
| `turned`: the rotations started from Float64's eigenvectors ¹ | 0.628 | 5.677 | 3.286 | 1.649 | 0.241 | 7.516 | 1.29 | sum81: 143 steps for 140, the dual 1.84215344 × 10⁻⁹ for 1.807468647 × 10⁻⁹; the others as it is |
| `inertia` and `turned` ¹ | 0.505 | 4.775 | 2.949 | 1.459 | 0.240 | 7.525 | 1.53 | sum81: 143 steps for 140, the dual 1.84215344 × 10⁻⁹ for 1.807468647 × 10⁻⁹; the others as it is |
| the four and `turned` | 0.459 | 3.811 | 2.363 | 1.289 | 0.237 | 7.619 | 1.92 | sum81: 143 steps for 140, the dual 1.84215344 × 10⁻⁹ for 1.807468647 × 10⁻⁹; lifted5: the same steps, the dual −0.2499999954713 for −0.2499999954773; the others as it is |
| `inertia` and `rayleigh`: no decomposition of the extended type in a count | 0.398 | 4.200 | 2.683 | 1.377 | 0.263 | 7.450 | 1.74 | lifted5: the same steps, the dual −0.2499999954762 for −0.2499999954773; the others as it is |
| those two with `lean` and `product` | 0.363 | 3.223 | 2.147 | 1.208 | 0.231 | 7.476 | 2.27 | lifted5: the same steps, the dual −0.2499999954713 for −0.2499999954773; the others as it is |

- **With no decomposition of the extended type left in a count, the sums are solved 1.4 to 2.3 times faster, by the same steps to the same certified dual in all 17 digits** (the last line: 0.66 to 0.36 s, 7.30 to 3.22, 3.58 to 2.15, 1.69 to 1.21). The counts go by the inertia; the two numbers that steer a search are read from the two eigenvectors of S̃ rounded to double precision (LAPACK's), each eigenvalue its vector's Rayleigh quotient in the extended type; S̃'s product goes through the kernel.
- **The three changes that touch no method give 1.2 to 1.4 times** (`lean`, `product`, `vectors` together: 1.19, 1.41, 1.30 and 1.25 for the four sums), and they add up: at sum81 they save 0.91, 0.71 and 0.41 s alone and 2.14 s together.
- **The counts by inertia give 1.27 at sum81 alone and 1.78 with those three**, with the decomposition that a search's readings take kept as it is: every step and digit as it is.
- **Started from Float64's eigenvectors (`turned`) the rotations give 1.29 alone and 1.92 with the four, and move one solve**: sum81 takes 143 steps for 140 and ends at another certified dual, 1.842 × 10⁻⁹ for 1.807 × 10⁻⁹. Without the decomposition in a count there is nothing for it to speed there.
- **lifted5's certified dual moves in its twelfth digit, at the same steps, under `product` and under `rayleigh`** (−0.24999999547130 and −0.24999999547620 for −0.24999999547731): S̃ and the readings are then right to the same rounding by other operations, and one of that solve's counts or shifts falls the other way. Which was not traced. The probe has an eigenvalue of that solve 2.3 × 10⁴ ε‖S̃‖ from a threshold, the nearest of the six solves. A record compared bit for bit (the session on the solve's harnesses) will show these two changes as moves, and `turned`; not `lean`, and in these six solves not `inertia` or `vectors`.
- **cut32 and lifted5 do not move in time**: their seconds are not in the counts' extended arithmetic (K is 6 and 7; `experimental/dualSolveClocks` has lifted5 in its solves of columns).

**What is left of a check** without a decomposition in its counts (`checkLeft.jl`: `checkByFunction.jl`'s clocks with the last line's functions in; a function's own seconds in the checks of one solve):

| | sum81: as it is | without a decomposition | sum129: as it is | without a decomposition |
|---|---|---|---|---|
| the checks, s (under the clocks) | 6.336 | 2.605 | 2.811 | 1.581 |
| the kernel of twice the precision (`_addTwiceTimes!`), s | 0.630 | 0.771 | 0.459 | 0.507 |
| its wrapper (`multiply!`), s | 0.123 | 0.102 | 0.100 | 0.103 |
| `_wallParts` itself, s | 1.128 | 0.339 | 0.688 | 0.262 |
| the Gram solves (`_gramSolve`), s | 0.384 | 0.422 | 0.112 | 0.120 |
| the inertias (`_bunchKaufman`), s | 0.000 | 0.180 | 0.000 | 0.053 |
| `_wallCount` itself, with the readings, s | 0.083 | 0.161 | 0.078 | 0.116 |
| `_leastResidual!`, s | 0.070 | 0.102 | 0.050 | 0.067 |
| the rotations left (`_jacobi!`), s | 2.967 | 0.090 | 0.880 | 0.036 |
| the vectors accumulated, s | 0.468 | 0.000 | 0.117 | 0.000 |
| every other function, s | 0.483 | 0.438 | 0.327 | 0.317 |

- **The checks of sum81 go from 6.3 to 2.6 s and those of sum129 from 2.8 to 1.6**: the rotations and their vectors, 3.4 and 1.0 s, are 0.09 and 0.04 (a check's first and last decompositions, which stay), and S̃'s product is in the kernel's line, which grows by 0.14 and 0.05 s where `_wallParts`' own falls by 0.79 and 0.43.
- **A third of what is left is the kernel**, then the Gram solves at sum81 (16%) and `_wallParts`' own arrays at sum129 (17%); the three inertias of each S̃ are 7% and 3%, and the readings, with LAPACK's decomposition in them, 6% and 7%.

**At 257 rows.** As it is sum257 does not converge: it stops at its 300 outer passes after 1 191 steps and 169 s, its wall model at 24 sources, the limit that the policy's 12 grow to (the clocks of section 2 are of that solve; `experimental/dualSolveClocks` has it on `52754e0`). With a larger wall model, as Sean advised for the larger sums (`checkSchedule.jl --capacity=48`, which also has the bracket's schedule of section 5). The policy's capacity at 48 does not give a model of 48 sources: its memory of 16 directions, less the reserve of two, caps the model at 14 at the start, and the limit that a full model may grow to, by doubling, goes from 24 to 96:

| sum257 | how it ended | walls | steps, outer passes | checks | s | (the kept moment's value − the best certified dual)/s; the residual | of the passes' seconds under R/s = 10⁻³ and in the feasibility phase |
|---|---|---|---|---|---|---|---|
| the larger model, the checks as they are | converged, the polish feasible | 56 | 281, 71 | 373 | 146.7 | −9.1 × 10⁻⁸; 2.4 × 10⁻¹⁶ | 25% |
| the same with the bracket clamp(10⁻⁵ R/s, 4 ε, 10⁻⁸) | converged, the polish feasible | 27 | 124, 28 | 173 | 9.0 | −7.3 × 10⁻⁸; 5.7 × 10⁻¹⁵ | 62% |
| the larger model, without a decomposition in a count (`none`) | converged, the polish feasible | 56 | 281, 71 | 373 | 54.7 | −9.1 × 10⁻⁸; 2.9 × 10⁻¹⁶ | 24% |
| the same with the bracket clamp(10⁻⁵ R/s, 4 ε, 10⁻⁸) | converged, the polish feasible | 24 | 124, 27 | 172 | 5.4 | −7.7 × 10⁻⁸; 8.1 × 10⁻¹⁴ | 59% |

- **With the larger model it converges**, in 281 steps of 71 outer passes and 148 s; the model grows twice on the way, from 14 to 28 and to 56, and ends with 56 walls.
- **Without a decomposition in a count the same solve takes 55 s**: 2.7 times, by the same 281 steps and 373 checks to the same gap. With 56 walls the rotations, which go as their cube, are more of a check than at 24.
- **With the bracket tied to the stage it takes 9.0 s, by another path**: 124 steps of 28 outer passes and 27 walls. Its first stage ends after 16 passes with 14 walls, where the default bracket's takes 63 passes and adds a wall at nearly every one with little gained in each (the traces are in the two records).
- **With both, 5.4 s.**

The other sums with the larger model (the walls a solve ends with, its steps, its seconds):

| | the policy's model of 12, the checks as they are: walls, steps, s | the larger model, the checks as they are | the larger model, the bracket clamp(10⁻⁵ R/s, 4 ε, 10⁻⁸) |
|---|---|---|---|
| sum81 | 24, 140, 7.23 | 27, 140, 7.64 | 25, 131, 4.64 |
| sum129 | 20, 129, 3.56 | 18, 129, 3.28 | 14, 96, 2.29 |
| sum128 | 13, 106, 1.68 | 13, 106, 1.67 | 14, 106, 2.35 |
| sum256 | not converged in 300 outer passes (`experimental/dualSolveClocks`: 222 s on `52754e0`) | 32, 158, 38.43 | 15, 98, 3.70 |
| sum513, without a decomposition in a count as well | not run (foreseen at three hours) | not run | 29, 147, 18.22 |

- **The larger model leaves the smaller sums' paths as they were** (the same steps; sum81 ends with 27 walls for 24), **and with the schedule they are as in section 5**: 1.6 and 1.4 times faster at sum81 and sum129 with about the same walls, and slower at sum128, whose 106 steps take 27 outer passes for 20. So the fall from 56 walls to 27 at sum257 is not what a wide early bracket does as a rule at these sizes.
- **Why that first stage is so much shorter is `experimental/faceSources`' subject**: the wide bracket's path happens to take two sources spread over the coordinates as its second and third, where the default's takes sources on single coordinates, which cannot hold the sum's face. sum256 and sum513 with the larger model behave as sum257 does: sum256 takes 38 s with the default bracket (32 walls) and 3.7 s with the schedule (15 walls), and sum513 with the schedule and without a decomposition in a count takes 18 s (29 walls). With a spread source in the refused check's place none of them needs the larger model.

## 5. What has to be in the extended precision

**Why a count is in the extended precision at all.** The dual solve asks of a check whether λ_min is above 16 ε of the assembly's scale (`insideWall`, the wall policy's `margin`, with a count under it), and a check by counts brackets λ_min to 4 ε (`DirectEigen`'s tolerance). A count at the distance d from an eigenvalue decides it where S̃'s eigenvalue there, d times its rate ‖Ṽu‖², is above e = ‖r‖²/δ + the allowance for S̃'s own rounding, and the allowance is 8(n + held + 10) ε(|μ| + ‖A‖)‖Ṽ‖² with the ε of the type that S̃ is formed in: 2 × 10⁻¹³ of ‖A‖‖Ṽ‖² in Float64 at 81 rows, where the search closes on λ_min to 10⁻¹⁵. So the extended type is what decides the last two or three decades of every search, and that is where a search spends most of its counts.

`checkInertia.jl`'s probe counts it, on the S̃ that the counts of the six solves read:

| | sum21 | sum81 | sum129 | sum128 | cut32 | lifted5 | all |
|---|---|---|---|---|---|---|---|
| S̃ read by the counts | 3 029 | 6 049 | 4 916 | 3 859 | 1 042 | 2 269 | 21 164 |
| with an eigenvalue that e leaves undecided | 1 419 | 2 816 | 2 363 | 1 949 | 207 | 785 | 9 539 |
| decided | 1 610 | 3 233 | 2 553 | 1 910 | 835 | 1 484 | 11 625 |
| of those, not decided with Float64's ε in the allowance | 974 | 1 881 | 1 562 | 1 223 | 369 | 971 | 6 980 |
| decided with room for the working precision's allowance, of the S̃ read | 21% | 22% | 20% | 18% | 45% | 23% | 22% |

- **Four of five S̃ that a count reads need the extended precision**: at 45% an eigenvalue is undecided even with it (the count then corrects its solve, or the search takes another shift), and at 33% the count is decided by less than Float64's allowance. The fifth is an upper bound for the working precision: it is counted with the residual r as the extended precision has it after its corrections, and r formed in Float64 has a rounding of its own, of the allowance's order.

**What of it is essential, and what is not.**

- **The sums over the rows are, and they are one kernel.** (A − μ)Ṽ, the projections' measures Fᴴ· and their products F·, and S̃ = Ṽᴴ·: their terms cancel down to the size of the eigenvalue that is decided, so their rounding is the allowance. Each is the product of an array of the working precision (A's blocks, the equalities' and the span's columns, Ṽ's leading words) with columns of two words, summed in three: with S̃'s product through it (`spanProduct`, which adds one product of the working precision for Ṽ's trailing words), every sum of a count over the rows is `_addTwiceTimes!`, at 1 ns a term on one thread.
- **Ṽ's two words are**: a round of the correction puts Y's change below Float64's rounding of Ṽ, and r is first order in Ṽ.
- **The problems of the span's order are, and they are small**: the Gram solves of the projections (two substitutions for each S̃ formed, 3 to 6% of a check today) and the three inertias of a count (a fiftieth of a decomposition each: `experimental/dualSolveClocks`). Neither grows with the rows.
- **The decomposition of S̃ in the extended type is not.** A count reads S̃'s eigenvalues by how many lie under three thresholds, which the inertia of S̃ − tI gives: on all 21 164 S̃ that the six solves' counts read, the three counts by inertia are the eigenvalues', and on 2 604 matrices made to have an eigenvalue within a quarter to 1 024 ε‖S̃‖ of zero the inertia is right in every one (the rotations are wrong in 2 of the 372 at a quarter of an ε; `checkInertia.jl`'s probe). A search reads two more numbers, of the least eigenvalue and of the one nearest zero with their vectors, to choose its next shift, and no certificate rests on them: taken from Float64's eigenvectors with the eigenvalues as Rayleigh quotients in the extended type, they leave every step of the four sums and of cut32 as it is. The quotient is then the Rayleigh quotient of A at Ṽu whatever u is, so it bounds λ_min above as today's does. By the probe the two eigenvalues so read are within 0.02 and 0.74 of one rounding of ‖S̃‖ in Float64 from the rotations' on every S̃ (3 to 9 ε of the extended type at the median), and the shift that they give is a Float64. By their own size they can be far off where they are nothing beside ‖S̃‖ (in lifted5 by more than themselves in one S̃ of a hundred), and the rate ‖Ṽu‖² of the eigenvalue nearest zero is off by under 0.6% in 99 of 100 and by 15% at the most. lifted5's dual moves in its twelfth digit with them.
- **A count that is far from an eigenvalue does not need it, and that is at most a fifth of them.** The table's last line: 22% of the S̃ read are decided with room for the allowance that Float64 would need, 18 to 23% in the sums and lifted5 and 45% in cut32. A count formed in the working precision first, by BLAS or on the device, and in the extended one only where that leaves it undecided, would save at most that share of the formations and adds a formation in the working precision to the others. Not built.

**The bracket itself.** `checkTolerance.jl` solves the six cases with the checks' tolerance set and everything else as it is (the machine alone; the wall count the solve ends with, its steps, its seconds):

| the checks' tolerance | sum21: walls, steps, s | sum81: walls, steps, s | sum129: walls, steps, s | sum128: walls, steps, s | cut32: walls, steps, s | lifted5: walls, steps, s |
|---|---|---|---|---|---|---|
| 4 ε (8.9 × 10⁻¹⁶), the default | 12, 93, 0.66 | 24, 140, 7.30 | 20, 129, 3.58 | 13, 106, 1.69 | 6, 90, 0.27 | 7, 128, 7.74 |
| 9 ε (2 × 10⁻¹⁵) | 12, 116, 0.57 | 12, 111, 1.64 | 24, 1623, 156.89 (not converged: the 300 outer passes spent) | 13, 96, 1.85 | 6, 90, 0.23 | 6, 156, 7.07 |
| 45 ε (10⁻¹⁴) | 13, 91, 0.70 | 14, 123, 2.03 | 13, 98, 2.48 | 12, 88, 1.78 | 6, 90, 0.25 | 6, 121, 6.46 |
| 450 ε (10⁻¹³) | 14, 89, 0.70 | 24, 156, 5.47 | 14, 107, 1.70 | 14, 105, 3.08 | 6, 90, 0.24 | 5, 123, 6.41 |
| 4 500 ε (10⁻¹²) | 12, 97, 0.51 | 12, 128, 1.49 | 21, 147, 4.14 | 15, 99, 2.98 | 6, 90, 0.20 | 5, 160, 8.46 |
| 4.5 × 10⁵ ε (10⁻¹⁰) | 12, 90, 0.49 | 20, 128, 2.63 | 12, 105, 1.66 | 22, 130, 4.17 | 6, 90, 0.21 | 10, 145, 7.92 |

| the best certified dual | sum21 | sum81 | sum129 | sum128 | cut32 | lifted5 |
|---|---|---|---|---|---|---|
| 4 ε | 5.031 × 10⁻¹⁰ | 1.807 × 10⁻⁹ | 2.406 × 10⁻⁹ | 2.408 × 10⁻⁹ | 152.9910884236061 | −0.24999999548 |
| 9 ε | 5.978 × 10⁻¹¹ | 1.858 × 10⁻⁹ | 0.66505755320 | 2.860 × 10⁻⁹ | 152.9910884236060 | −0.24999999348 |
| 45 ε | 5.113 × 10⁻¹⁰ | 2.075 × 10⁻⁹ | 3.127 × 10⁻⁹ | 3.296 × 10⁻⁹ | 152.9910884236061 | −0.24999999563 |
| 450 ε | 4.629 × 10⁻¹⁰ | 1.888 × 10⁻⁹ | 3.451 × 10⁻⁹ | 2.981 × 10⁻⁹ | 152.9910884236061 | −0.24999999375 |
| 4 500 ε | 4.880 × 10⁻¹⁰ | 1.962 × 10⁻⁹ | 2.789 × 10⁻⁹ | 2.689 × 10⁻⁹ | 152.9910884236061 | −0.24999999437 |
| 4.5 × 10⁵ ε | 4.575 × 10⁻¹⁰ | 1.744 × 10⁻⁹ | 2.921 × 10⁻⁹ | 2.238 × 10⁻⁹ | 152.9910884236064 | −0.24999998262 |

- **The solves do not need the bracket at 4 ε to converge, and one of them does not converge at 9 ε.** Of the 30 solves at wider brackets 29 end converged, at certified duals within the scatter of the solve's own stop (its ε_gap is 10⁻⁷): the sums' between 6.0 × 10⁻¹¹ and 3.5 × 10⁻⁹ where the default's are 5.0 × 10⁻¹⁰ to 2.4 × 10⁻⁹, cut32's the same to 14 digits, lifted5's 4.4 to 6.5 × 10⁻⁹ above −¼ down to 4 500 ε and 1.7 × 10⁻⁸ above at 4.5 × 10⁵ ε, where its last inner solve stalls. The thirtieth, sum129 at 9 ε, spends its 300 outer passes: 1 623 steps and 157 s, a certified dual of 0.67 where the others end at 3 × 10⁻⁹.
- **The path is another one at each bracket, and the seconds follow the walls that it gathers**, not the bracket. Of the 18 solves at 81, 129 and 128 variables, the eleven that end with 12 to 15 walls take 1.5 to 3.1 s, the four with 20 to 22 take 2.6 to 4.2 s, and the three with 24 take 5.5 s, 7.3 s (sum81 as it is) and the 157 s that do not converge; 24 is twice the wall policy's capacity, the limit that a full model grows to, and where sum257 stops too. Nothing orders that by the bracket: sum81 fills its model at 4 and 450 ε and not at 9, 45 or 4 500. On a path that stays (cut32: 90 steps and 6 walls at every bracket) the two widest take 0.20 and 0.21 s for 0.23 to 0.27. So the seconds of this table say what a path costs, and a bracket's own price is in the counts (below). Sean's reading (2026-12-28): the path is not essential, and the bracket can be tightened as a solve approaches convergence where accuracy degenerates.
- **A wider bracket alone does not take the extended precision out of a count.** At 4 500 ε the counts read fewer S̃ (cut32, whose path stays: 753 for 1 042), but in the sums four in ten of them still leave an eigenvalue undecided and half of the decided ones still need the extended allowance (the probe at that bracket: `results/checkTolerance-*-1e-12-probe.txt`): a count's first S̃ carries the working precision's solve in ‖r‖²/δ whatever the bracket, and the correction that brings it down is the extended precision's.

**The bracket tied to the barrier's stage** (`checkSchedule.jl`; Sean's suggestion on seeing the table above). Every check of the session reads its tolerance from one place, which the solve's `onOuter` sets at each pass of the outer loop to clamp(θ R/s, 4 ε, 10⁻⁸): R is the barrier's energy and s the dual's scale, a stage ends on R/s, which falls by ten a stage down to ε_gap = 10⁻⁷, and at the end of a solve λ_min is 10⁻¹¹ (the sums) to 3 × 10⁻⁸ (cut32), so that with θ = 10⁻⁶ the bracket is under a tenth of the distance that the barrier keeps from the wall, and with 10⁻⁵ about that distance. Once the gap's part is done the tolerance is 4 ε, for the feasibility phase. The machine alone; the default's line is the same solve by the same script.

| the checks' bracket | sum21: walls, steps, checks, s | sum81: walls, steps, checks, s | sum129: walls, steps, checks, s | sum128: walls, steps, checks, s | cut32: walls, steps, checks, s | lifted5: walls, steps, checks, s |
|---|---|---|---|---|---|---|
| the default: 4 ε throughout | 12, 93, 115, 0.67 | 24, 140, 191, 7.23 | 20, 129, 163, 3.56 | 13, 106, 137, 1.68 | 6, 90, 124, 0.24 | 7, 128, 138, 7.60 |
| 10⁻¹⁰ throughout | 12, 90, 111, 0.48 | 20, 128, 172, 2.66 | 12, 105, 140, 1.68 | 22, 130, 176, 4.29 | 6, 90, 124, 0.22 | 10, 145, 476, 7.96 |
| clamp(10⁻⁵ R/s, 4 ε, 10⁻⁸), 4 ε for the feasibility phase | 12, 94, 108, 0.45 | 24, 128, 183, 4.41 | 13, 99, 130, 1.88 | 21, 115, 167, 4.17 | 6, 90, 124, 0.22 | 6, 113, 127, 5.02 |
| clamp(10⁻⁶ R/s, 4 ε, 10⁻⁸), 4 ε for the feasibility phase | 12, 94, 110, 0.47 | 24, 128, 201, 9.25 | 13, 98, 129, 1.90 | 21, 115, 167, 4.00 | 6, 90, 124, 0.20 | 6, 113, 127, 5.05 |
| the same, without a decomposition in a count (`none`) | 12, 94, 110, 0.24 | 24, 128, 201, 3.82 | 13, 98, 129, 1.14 | 21, 115, 167, 2.19 | 6, 90, 124, 0.21 | 6, 113, 127, 4.98 |

| the end: (the kept moment's value − the best certified dual)/s; the residual | sum21 | sum81 | sum129 | sum128 | cut32 | lifted5 |
|---|---|---|---|---|---|---|
| the default: 4 ε throughout | −8.8 × 10⁻⁸; 1.0 × 10⁻¹⁶ | −8.1 × 10⁻⁸; 1.7 × 10⁻¹⁶ | −6.8 × 10⁻⁸; 2.5 × 10⁻¹⁶ | −6.8 × 10⁻⁸; 1.8 × 10⁻¹¹ | −2.0 × 10⁻⁸; 8.8 × 10⁻¹⁴ | −2.6 × 10⁻⁸; 9.3 × 10⁻¹¹ |
| 10⁻¹⁰ throughout | −8.0 × 10⁻⁸; 1.3 × 10⁻¹⁶ | −7.8 × 10⁻⁸; 1.6 × 10⁻¹⁶ | −8.2 × 10⁻⁸; 6.0 × 10⁻¹³ | −6.3 × 10⁻⁸; 2.0 × 10⁻¹⁶ | −2.0 × 10⁻⁸; 8.8 × 10⁻¹⁴ | −6.9 × 10⁻⁸; 1.7 × 10⁻¹¹ |
| clamp(10⁻⁵ R/s, 4 ε, 10⁻⁸), 4 ε for the feasibility phase | −8.1 × 10⁻⁸; 1.6 × 10⁻¹⁶ | −9.0 × 10⁻⁸; 2.3 × 10⁻¹⁶ | −8.7 × 10⁻⁸; 8.2 × 10⁻¹⁵ | −6.9 × 10⁻⁸; 2.7 × 10⁻¹⁶ | −2.0 × 10⁻⁸; 8.8 × 10⁻¹⁴ | −2.7 × 10⁻⁸; 4.5 × 10⁻¹⁶ |
| clamp(10⁻⁶ R/s, 4 ε, 10⁻⁸), 4 ε for the feasibility phase | −8.1 × 10⁻⁸; 9.5 × 10⁻¹⁷ | −7.7 × 10⁻⁸; 2.2 × 10⁻¹⁶ | −8.2 × 10⁻⁸; 8.3 × 10⁻¹⁷ | −6.9 × 10⁻⁸; 1.7 × 10⁻¹⁶ | −2.0 × 10⁻⁸; 8.8 × 10⁻¹⁴ | −2.7 × 10⁻⁸; 4.7 × 10⁻¹⁶ |
| the same, without a decomposition in a count (`none`) | −8.1 × 10⁻⁸; 9.5 × 10⁻¹⁷ | −7.7 × 10⁻⁸; 2.2 × 10⁻¹⁶ | −8.2 × 10⁻⁸; 8.3 × 10⁻¹⁷ | −6.9 × 10⁻⁸; 2.1 × 10⁻¹⁶ | −2.0 × 10⁻⁸; 8.8 × 10⁻¹⁴ | −2.7 × 10⁻⁸; 4.7 × 10⁻¹⁶ |

The passes of two sums whose paths stay near the default's, by where the barrier is when a pass begins (the checks in them, their seconds, and the seconds over the checks):

| sum81: the passes that begin with | 4 ε: checks, s, ms a check | θ = 10⁻⁵: checks, s, ms a check | θ = 10⁻⁶: checks, s, ms a check | θ = 10⁻⁶, `none`: checks, s, ms a check |
|---|---|---|---|---|
| before the first wall | 12, 0.011, 0.9 | 13, 0.007, 0.5 | 13, 0.008, 0.6 | 13, 0.008, 0.6 |
| R/s at least 10⁻³ | 140, 3.167, 22.6 | 139, 2.136, 15.4 | 139, 2.121, 15.3 | 139, 1.178, 8.5 |
| R/s from 10⁻³ down to 10⁻⁶ | 21, 1.736, 82.7 | 20, 1.172, 58.6 | 19, 1.112, 58.5 | 19, 0.497, 26.2 |
| R/s under 10⁻⁶ | 7, 0.645, 92.1 | 5, 0.732, 146.4 | 5, 0.528, 105.6 | 5, 0.220, 44.0 |
| the feasibility phase | 10, 1.671, 167.1 | 5, 0.359, 71.8 | 24, 5.478, 228.2 | 24, 1.918, 79.9 |
| all, s | 7.232 | 4.408 | 9.249 | 3.822 |
| of them under R/s = 10⁻³ and in the feasibility phase | 56% | 51% | 77% | 69% |

| sum21: the passes that begin with | 4 ε: checks, s, ms a check | θ = 10⁻⁵: checks, s, ms a check | θ = 10⁻⁶: checks, s, ms a check | θ = 10⁻⁶, `none`: checks, s, ms a check |
|---|---|---|---|---|
| before the first wall | 14, 0.008, 0.6 | 16, 0.009, 0.6 | 16, 0.010, 0.6 | 16, 0.009, 0.6 |
| R/s at least 10⁻³ | 71, 0.253, 3.6 | 60, 0.084, 1.4 | 60, 0.084, 1.4 | 60, 0.072, 1.2 |
| R/s from 10⁻³ down to 10⁻⁶ | 22, 0.317, 14.4 | 24, 0.224, 9.3 | 24, 0.238, 9.9 | 24, 0.101, 4.2 |
| R/s under 10⁻⁶ | 7, 0.087, 12.4 | 7, 0.128, 18.3 | 7, 0.122, 17.4 | 7, 0.048, 6.9 |
| the feasibility phase | 0, 0.001, – | 0, 0.001, – | 2, 0.016, 8.0 | 2, 0.010, 5.0 |
| all, s | 0.668 | 0.448 | 0.472 | 0.243 |
| of them under R/s = 10⁻³ and in the feasibility phase | 61% | 79% | 80% | 66% |

- **Every solve converges, to the default's gap and residual or better**: the kept moment's value is within 6.3 to 9.0 × 10⁻⁸ s of the best certified dual in the sums under every bracket (10⁻⁷ is asked), and the residuals are 10⁻¹⁶ to 10⁻¹³ under the schedules, where the default leaves 2 × 10⁻¹¹ at sum128 and 9 × 10⁻¹¹ at lifted5. With 10⁻¹⁰ throughout lifted5 makes 476 checks for 138 and ends at 6.9 × 10⁻⁸ s for 2.6: there the bracket is a good part of the distance to the wall (λ_min is 4 × 10⁻¹⁰ at the default's end), which the schedule keeps it under.
- **The gain is in the passes far from the floor.** While R/s is at least 10⁻³ a check's share of its pass costs 1.5 times less at sum81 and sum129 and 2.5 times less at sum21; from 10⁻³ down to 10⁻⁶, 1.4 to 1.8 times less. **The last pass before the stop and the feasibility phase gain nothing**: at sum21 and sum81 the last pass costs more a check than the default's (18 ms for 12, and 106 to 146 for 92) with a bracket a thousand to ten thousand times wider, and the feasibility phase is at 4 ε by the schedule.
- **And the last mile is the majority of a sum's seconds**, which was Sean's question. With the default, the passes under R/s = 10⁻³ and the feasibility phase are 53 to 73% of the passes' seconds in the four sums (50% in cut32, 23% in lifted5), with a fifth to a quarter of the checks: a check there costs three to eight times an early one (sum81: 23 ms a check early, 83 and 92 late, 167 in the feasibility phase). With a schedule they are 51 to 80%.
- **The totals follow the path again.** The two schedules take nearly one path (it is settled in the first stage, where both set 10⁻⁸), which is shorter than the default's for sum129 and lifted5 (13 walls for 20, and 113 steps for 128: 1.9 and 1.5 times faster), takes sum128 to 21 walls for 13 (2.4 times slower), and has sum81's feasibility phase make 5 checks in one run and 24 in the other, 0.4 and 5.5 s, where the default's makes 10 in 1.7 s. On the two paths that stay near the default's, sum21 and sum81 with θ = 10⁻⁵, the solve is 1.5 and 1.6 times faster.
- **With the counts' changes of section 4 as well** (the last line: no decomposition in a count, S̃'s product by the kernel) sum21 takes 0.24 s for 0.67 and sum81 3.8 s for 7.2, on the path that takes 9.2 s with the schedule alone; at those two a check costs 2.7 to 3.4 times less than the default's before the last pass and about 2 times less in it and in the feasibility phase. The two compose where the schedule acts, and only the counts' changes reach the last mile.

- **A late check is dear by what each S̃ costs, not by how many it reads** (the probe by stage, `--probe`). With the default a check of a sum reads 23 to 45 S̃ in every stage: 31 while R/s is at least 10⁻³ at sum81, 36 and 28 after, 50 in the feasibility phase. The seconds of the passes over the S̃ read (in the probe's run, which its notes slow by a quarter) go from 0.9 ms there to 2.9, 4.1 and 4.4, as the walls go from 14 to 24: S̃'s order is the wall count, and of a count's cost today the rotations go as its cube. With the schedule a check reads half as many S̃ before the last pass (16 and 19 for 31 and 36 at sum81; 13 for 29 at sum21 while R/s is at least 10⁻³) and more in it (46 for 28, 35 for 24), where the bracket is about λ_min.
- **Under the schedule half of the S̃ are decided with room for the working precision's allowance**, 37 to 55% in the sums and 80 and 82% in lifted5 and cut32, where the default has a fifth (`results/checkSchedule-*-loose1e-8-ratio1e-5-probe.txt`; an upper bound as above): a first pass of a count in the working precision has more to gain with the bracket moved than without.

**A device.** In a count, what runs on the device today is the structure's factorization at the shift and its solves, 2 to 6% of a check. The sums over the rows could: their arrays are of the working precision (a two-word column is two of them), and the kernel is a loop of products with `fma` and sums of two. Two things bound what that gives. The kernel is some twenty operations a term where a product in the working precision is two, so on this card, whose Float64 is the host's eight cores (`experimental/fanOut`, 500 Gflop/s on a Gram matrix), the device has nothing over the host's threads; on a card whose Float64 is half its Float32 it has the factor that the fan-out study measured for Float32 here, 30 or so. And the kernel's steps are error-free only as written: a product that a compiler fuses into the sum after it (CUDA.jl does, of a bare product; the study's device tests found it) breaks `_twoSum`, so a device's kernel has every product by `fma` or kept from fusing. On the host the kernel is one thread today for the products that end in a small matrix (section 3).

## 6. For the restructuring, in the order I would take them

Each with what it gives at sum81 alone and where its code is; the solves' table has the other cases.

1. **A count's three readings by the inertia** (`countsByInertia!` in `checkInertia.jl`: `_wallCount`'s `counted` by `hermitianInertia` of S̃ − tI, the parts taken without eigenvalues through the correction's rounds). 1.27 times; every step and digit as it is. The allowance is not read from the eigenvalues, so nothing else changes. `_wallInverse`'s `settled` reads the least eigenvalue in magnitude and keeps its decomposition.
2. **A search's readings without a decomposition of the extended type** (`readingPairs`, `readingsByRayleigh!`). With 1: 1.74 times, and with 3 and 5 the 2.27 of the last line. The steps of the four sums and of cut32 are as they are; lifted5's dual moves in its twelfth digit. If the decomposition is to stay instead: the two eigenvectors from the recorded rotations (`vectorsOf`: 1.06 alone), and the rotations started from Float64's eigenvectors (`experimental/turnedRotations`: 1.29 alone, 1.92 with 1, 3, 5 and the two vectors, sum81's path moved).
3. **S̃'s product through the kernel** (`spanProduct`). 1.11 times now, a quarter of a check at 257 rows, and the one line of a count whose cost a term is seven times the others'. lifted5's dual moves in its twelfth digit.
4. **The kernel on several threads for the products that end in a small matrix.** On `main` the kernel takes a product of 2²⁰ terms or more in pieces of 1 024 rows of its result, on Julia's threads (pull request 40). A product that ends in a small matrix has few rows and is one piece: S̃'s, K by n times n by K, takes 835 ms at 10⁵ rows and 96 columns on four threads and 838 ms on one (`results/kernels-Q29b1252-t4.txt`), and the projections' measures Fᴴ· have the same shape. Split over the columns of the second factor, whose sums are independent and keep their order, they would have the threads and their bits. Not built.
5. **The sweeps with their rows mirrored** (`LeanRotations.jacobi!`), for every decomposition of the extended type that is left: the setup's, `_wallVector`'s, the plain check's. The same bits; 1.3 to 1.5 times a decomposition, 1.14 at sum81 as the counts are today.
6. **The kernel's fixed costs.** With 1 to 3 and 5 in, the kernel and its wrapper are a third of a check (33% and 39% at sum81 and sum129: the table of section 4), and at these sizes as much of that is what a call costs around its loop as the loop: the wrapper's copies of both factors, the three arrays made, and the result put together from them (`multiply!`, lines 29 and 31, and `_addTwiceTimes!`, lines 46 and 60: 14% and 21% of a check's samples, where the loop's lines have 20% and 21%). A kernel on arrays that it is given would take most of that; at many rows the loop is all there is. Then come the Gram solves' substitutions in the extended type (16% and 8%), `_wallParts`' own arrays and passes (13% and 17%), the three inertias (7% and 3%) and the readings (6% and 7%). Not built.
7. **A first pass in the working precision** for the counts that are far from an eigenvalue: at most a fifth of a search's formations (section 5); not built.

And two that are the playground's, since the check's method is its solve's to give:

8. **The checks' bracket tied to the barrier's stage** (`checkSchedule.jl`): `DirectEigen`'s tolerance is a number already, and the solve's outer loop knows R/s at every pass. 1.5 to 2.5 times a check while the barrier is far from its floor, the default's accuracy at the end, nothing in the last passes (section 5).
9. **The wall's sources, before its size.** The seconds of a solve follow the walls it gathers, and the solves that reach the limit that a full model grows to are the slow ones and the ones that do not converge (sum129 at 9 ε, sum257 as it is). With the larger model sum257 converges (section 4); with a source spread over the face where the solve takes a refused check's eigenvector it converges with the shipped 12, and with four in a hundredth of the time (`experimental/faceSources`). A check's small problems are of the order of the wall count, so this multiplies everything above.

## 7. A check at 2049 rows

Sections 1 to 4 stop at 257 rows, where a check's small problems, of the order of the walls, are a large part of it. With the count at a flat diagonal in (`faceSources.jl --zeroSet=64`: `experimental/faceSources`, section 7) a sum of 2049 variables is solved in seconds, and its checks can be looked at. Two records of the evening of 2026-12-28, each of one process on the performance cores with no other Julia process running (their sheets): `dearCheck.jl --source=field --limit=4 --zeroSet=64 --nth=60 sum2049`, the solve with a spread source and four sources at most, its sixtieth check under the sampling profile, and the same with `--variant=none`, the levers of section 4 together (the counts by the inertia, the readings by Rayleigh quotients, the lean sweeps, S̃'s product through the kernel). They are `dearCheck-7145105-Q7125d3e-Pecae646-sourcefield-limit4-zeroSet64-nth60-sum2049.txt` and `…-zeroSet64-none-nth60-sum2049.txt` in the playground's `experiments/results/`.

**The checks are most of such a solve, and a check costs by the walls.** From the ledgers of the solves in `experimental/faceSources` (one start each for the first two lines, three for the third; all three beside other Julia processes on the machine's efficiency cores):

| the solve of 2049 variables | steps | walls at the end | seconds | of them checks | a check of the line search |
|---|---|---|---|---|---|
| noisy source, the measure at a full model | 85 | 12 | 20.1 | 80% | 144 ms |
| noisy source, the merge before every source | 107 | 5 | 13.4 | 77% | 75 ms |
| `field`, four sources at most | 82 to 90 | 4 | 9.6 to 12.3 | 86 to 89% | 68 to 95 ms |

**The check under the profile** is a check of the line search (`verify`), at a point certified inside the wall: 0.134 s, 32 counts, 4 walls, 42 bordered systems built of 2049 rows, none of which keeps half of the rows (the core's order is 6). 91 samples.

| | as the counts are | `none` |
|---|---|---|
| the check | 0.134 s | 0.129 s |
| held inside `_extended` | 96.7% | 94.9% |
| innermost frames in Julia outside the packages | 87.9% | 78.2% |
| in the collector | 2.2% | 12.8% |
| `_wallParts` innermost | 41.8% | 34.6% (at the call of the script's own form of it, `wall.jl:742`) |
| of that, `St = V' * AV` (`wall.jl:752`) | 25.3% | through the kernel |
| of that, the shift and the sum of squares (`:751`, `:762`) | 13.2% | |
| `_addTwiceTimes!`, its lines 46 and 60 | 15.4% | 21.8% |
| its loop (`julia.jl:57` and `_twoSum`) | 12.1% | 10.2% |
| `_wallRefined` held | 50.5% | not listed |

Lines 46 and 60 of `src/linalg/julia.jl` are where the kernel makes two arrays of Float64 from its result's two words and puts the result together again from three; `multiply!`'s copies of the factors (its lines 29 and 31) have 4.4% in the first profile and 3.8% in the second.

**What it says.** At 257 rows the decompositions were a fifth to a half of a check (section 2). At 2049 rows with four walls they are not on the profile at all: the check is the products over the rows in the extended type, and more of it is spent around the kernel's loop than in it. Taking the decompositions out of the counts and S̃'s product through the kernel, which is 1.4 to 2.3 times a solve at 21 to 129 rows (section 4), leaves this check where it was, 0.129 s for 0.134 s: the product that left LinearAlgebra's generic method went into the kernel's copies.

**The solves** with and without those levers, three starts each (`faceSources-63ab0f5-…-sourcefield-limit4-zeroSet64-seeds0-2-….txt` and `faceSources-3ec6cb8-…-zeroSet64-none-seeds0-2-sum1025-sum2049.txt`); the steps are the same in every pair, and the checks too in five of the six:

| seconds | sum1025 | sum2049 |
|---|---|---|
| as the counts are (three other Julia processes on the machine) | 3.48, 3.87, 5.65 | 12.26, 9.57, 10.41 |
| `none` (no other Julia process) | 3.43, 3.34, 4.79 | 10.32, 7.72, 9.00 |

The two lines are not of one state of the machine, so the 1.0 to 1.2 times between them is an upper estimate of what the levers give there.

**For the kernel**, then, at many rows and few walls: it takes and returns its two words as two arrays, so that nothing is split or joined at a call (item 6 of section 6, which at 81 and 129 rows was a seventh to a fifth of a check and here is more than the loop); and the shift, the sums of squares and the projection of `_wallParts` are done on that layout, by the kernel's kind of loop, where they are generic broadcasts of the extended type now. Not built, and measured by these two profiles of one check alone.

## What is open

- **Not built**: the kernel on several threads for the wide products, its workspace, a first pass in the working precision, and a device's kernel (section 6, 4, 6 and 7; section 5). Their gains above are shares of the clocks, not solves that were run.
- **Not traced**: why sum81 takes 143 steps with the rotations turned, and which count or shift of lifted5 falls the other way with S̃'s product or the readings taken otherwise. Both end in certified duals.
- **What the solve does with a wider bracket** (section 5) is six cases from one start each at five tolerances: enough to say that the path depends on it and that the solves converge, not what tolerance or margin the playground should take.
- **The counts themselves were not studied**: 14 to 17 a check, with the solve corrected at three of five. Fewer counts a check, or fewer corrections a count, would multiply everything here; the search is the notes' §6, "The walled check's search".
- **Above 257 rows the clocks of sections 1, 2 and 4 were not taken**, and the profile is of one check of one solve at 2049 rows and four walls (section 7): no check with twelve walls there, where a check takes twice as long, and nothing between 257 and 2049 rows. The kernels are measured to 10⁵ rows, on one thread.
- **In the solves only Double64 was run**: the kernels' test covers its complex type and BigFloat.
- **The plain check and the setup**, which decompose in the extended type too, were not clocked: `lean` applies to them as it is.
- sum257's sampling profile filled its buffer before the solve ended; its clocks are whole.
- The four harnesses for stage 3 (the solve session's third item) were not run.
