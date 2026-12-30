# Simplifying and restructuring the code base: the audit of 2026-12-25 and its plan

*The second audit under W22 of `plan.md`, of Quadratics at `90919c6` (`claude/extended-tier-fixes`) and subSetSum-playground at `76829f6` (`claude/polish-restored`).
Read again on 2026-12-26 at the heads that the round's last pull requests left, Quadratics' `main` at `f1999c0` (#33, #34, #35) and the playground's at `5fd4e9a` (#38): §1 says what that reading changed, the profile of §2.1 is of those heads, and file and line references are theirs. And once more on 2026-12-27, after Quadratics' #36 (`ce535c5`, in this branch since `a82ea90`), which built two of this plan's items, RS35 and the first form of RS36: §1, *After #36*.
The map it was read from is `computationalTree.md`; this file holds what the map shows (§2) and what to do about it (§3 to §6).
Items are marked **Q** and **P** as the plan's are, and numbered **RS1** to **RS37**; once one is built, its decisions go to its repository's notes and it leaves this file.
"The notes" are Quadratics' `docs/developer-notes.md`; a path without a repository is under Quadratics' `src/`.*

## 0. In short

- **What was done.** Both `src` trees were read whole, with what W22's first audit left unread; a call graph was extracted (`docs/codeGraph.jl`); the dual solve was profiled. Since 2026-12-27 the removals that Sean decided are built (RS34, §4, stage 1); nothing else in either `src` is changed.
- **The structure** (§2.3, §2.5, §3). Exact copies are few. The code is long because seven concepts have no home of their own: A's structure at a shift (eight builders), directions taken out of an operator (three mechanisms, three ways back), a small subspace's basis and its projected problem (about twenty functions), a solve's setup (an interface that no file declares), a family's kernels (22 structs and 36 kernels in three files), the checks by products (ten names for five loops, three bounds for one pencil), and the dual solve's state (45 fields). A home for each removes about 2 000 lines with no decision and about as many with the decisions of §5; a dozen files that hold several subjects split by moves alone.
- **Linear algebra outside the backends** (§2.2). The dual solve calls none of the interface: its 129 dense calls are `LinearAlgebra`'s, on host copies in Float64. Quadratics has about fifty sites of its own, and writes a symmetrization out 55 times. The interface lacks what these need: a Hermitian product, a triangular solve, a tall QR, and above them a Hermitian pencil and an orthonormal basis.
- **Where the time goes** (§2.1, measured). At subset-sum sizes a direct dual solve spends 64 to 92 % of its time, on the sum and cut instances, in the extended-precision algebra of the walled checks, which runs in the pure-Julia "reference" backend: S̃ diagonalized by Jacobi twice a count, and products by a triple loop. At level two the same backend has another caller since #34: 85 % of a solve of 30 variables is the refinement of the Hessian's columns in twice the working precision, one column at a time, and the solve takes 42 s where it took 10. The factorizations and products of the working precision are under 13 %. By products the same solves are faster, and a third of them is one bisection that asks for eigenvectors it does not read.
- **Work done twice** (§2.4). Thirteen repeats go bit for bit or in their counts alone, the first of them worth up to a fifth of a direct solve; ten more move results within rounding and want a measurement each, among them the two that the profile now puts first: the extended type's products through the kernel that the package already has (a third of a direct solve, in a what-if), and level two's columns refined together.
- **The order** (§4). Removals; moves; repeats; the interface; one concept at a time; the dual solve onto the interface; then what moves results. The round's last alterations are merged (2026-12-26), so it can start. What the next session is to replace, the columns' basis and the refinement between groups (W25 to W27), is moved and not reworked.
- **The extended type** (§2.9). Sean's direction of 2026-12-26: MultiFloats' `Float64x2` in `Double64`'s place. Through the package's own loops it is twice as fast, product and eigenproblem alike; 30 lines of `src` name the type; what the switch has to settle is the rounding bounds that the certified counts rest on, and infinities, which MultiFloats' arithmetic turns into NaN. **Built** (2026-12-28) as `Twice64`, a number type of the package's own around the supplier's arithmetic, with `extendedType` public beside it (the notes' §8, "The extended type's arithmetic").
- **For Sean** (§5). Seventeen decisions. Six were made on 2026-12-26 and six more on 2026-12-27 (the removals, the cone's solvers, and 14 to 17), each recorded there; five wait until the first streamlining is done (5, 7, 9, 12, 13).

## 1. What was read and measured, and how sure each statement is

**Read.** Both `src` trees whole, at Quadratics `90919c6` (`claude/extended-tier-fixes`) and the playground's `76829f6` (`claude/polish-restored`): the dual solve by the session that wrote this, Quadratics by nine readers, one for each subsystem (the direct solve; the methods by products; the Lagrangian's slots; the columns' basis, block plans, the wall's span and the refinement; the quadratic and placement; the backends and the pointwise part; the families and the barrier model; the rule parts' core; the rule solvers and the certificates by products). Each reader had the mechanical extraction of `docs/codeGraph.jl` (2 279 methods, their calls by name, their uses of `LinearAlgebra`) and reported with files and lines.
This covers what W22's audit of 2026-12-21 lists as not read (placement, the pointwise part, `quadratic.jl`, `blocks.jl`, `src/linalg/`, `src/rules/`, the families' bodies, the barrier model, the dual solve's loops). The tests' bodies and the experiments were scanned for the names they call, not read.

**Measured.** A sampling profile of the dual solve on eight cases (§2.1); the routines' calls counted on one; short timings by the readers, each named where it is used. One machine, four cores, no GPU; a ratio is good to 20 or 30 %.

**Not done.** Nothing in either `src` was changed. No test tier and no harness was run: every "bit for bit" below is a reading, to be held by the four harnesses when the change is made, as W22's were.

**Marks.** [V] verified by reading the code; [M] measured here; [I] inferred, to be checked. A finding without a mark in a table carries its section's.

**Read again** (2026-12-26), at Quadratics' `f1999c0` and the playground's `5fd4e9a`, after #33, #34 and #35 there and #38 here: the diffs read whole (20 files of Quadratics' `src`, 1 415 lines added and 732 removed; 5 of the playground's, 211 and 75), the extraction and the profile run again, every reference below moved to the new lines. Quadratics' `src` is 44 343 lines in 2 121 methods where it was 43 660 in 2 083, the playground's 6 122 in 204 where it was 5 986 in 196. The usual solves do the work they did (the same columns and checks, to the count); level two does not (§2.1).

**After #36** (2026-12-27; Quadratics' `ce535c5`, "Several columns take their first rounds of refinement together": three files of `src`, 116 lines added and 45 removed). It builds two of the items below, as its author's prototype had them:

- *RS35.* A slot's further columns take their first rounds of refinement together (`_refinedTogether`, `solve/refinement.jl`: three rounds at most, without polishes, where the set-up's solves see every direction; a column that has not settled is refined alone from where it came). Its notes' measurements (§6, "Terms that cancel", *Several columns*; §9, the record): 40 columns take 0.41, 7.7, 42 and 58 ms for 1.58, 37, 175 and 320, and the 108 dual solves of dependent constraints 218 s for 303 (159 before #32); `bitIdentity`'s 3519 results the same to the bit and 1456 of `heldIdentity`'s 1464, the others within $4\times 10^{-16}$ of themselves but for one residual at its rounding.
- *RS36, its first form.* The kernel is the reference backend's product of a real matrix in the working precision with a matrix in twice it (`multiply!(::JuliaBackend, C, A, B, α, β)` for `Float64` and `Double64`, `linalg/julia.jl`, where `_addTwiceTimes!` lives now). A product with a vector, the complex products (`_addTimes!` for `Complex{Double64}` stays in `solve/bordered.jl`) and an adjoint factor without a copy are what is left of the item.

The profile of §2.1 and the what-ifs are of the heads before it, and so are the lines cited: where a figure is known to have moved, #36's own is beside it.

| what the pull requests changed | what it changes here |
|---|---|
| A border's count takes nothing from the chunks' solves: each chunk is factored with the border's columns on it, an arrow of bordered matrices with a bound on all that was rounded (`_borderColumns!`, `_arrowBlock`, `_arrowCount`, `_eliminated`, `_takenOff`, `_eliminatedAgain`; `_solveRounding`, `_solvedAgain`, `_withoutSolves`, `_withinRounding` and `_reformedCount` are gone). | A and B of §2.3 gain a builder and a path; a count now makes solves that it does not read (§2.4, row 21); defect 2 cannot reach a count any more (§2.6); `blockPlan.jl` and `solve/bordered.jl` in §2.5 |
| A product of a matrix with one in twice its precision, by double-word arithmetic written out (`_addTwiceTimes!`, `solve/bordered.jl`), for the counts formed again. | a routine of `linalg/` that lives outside it, and the one the walled checks' products lack: §2.2 (b), (c); §2.4, row 22; RS36. In `linalg/julia.jl` and behind the reference backend's `multiply!` for real matrices since #36 |
| More is refined, each round in two passes, and the columns of `solve!(Z, L, k, G)` with it, one at a time; a status `:unsettled`; `_isResolved`, one more verb of the setups. | level two's profile (§2.1, 6); §2.4, row 23; RS35 (built by #36: together); H of §2.3 |
| Columns made even by powers of two before anything is formed of them (`_evenColumns`); the search over shifts kept near twice bisection's counts. | `solve/direct.jl` in §2.5 |
| `Quadratic{T}(q)`, public, and `InertiaCount(T; above)`; in the playground a count of the program's own matrix under the margin, on a second Lagrangian in Double64 (`_ownLagrangian`, `_ownReaches`), the default. | two conversions of a quadratic's element type (I of §2.3); `DualState` has 45 fields; the state's algebra is no longer in one precision (§2.2, a) |
| The polish's step by conjugate gradients where the span's shows no decrease (`_polishStep`). | §5, 8: `coneCG` has a second caller |
| Planned for a session of its own (`plan.md`, §5.8 to §5.10): a basis of the families' factored forms (W27), the groups' forces combined in the small system (W26), a light column in the span of heavy ones (W25). | what this plan leaves for it (§4, *Beside W25 to W27*; §5, 14) |

Of the first reading's findings one row has gone (§2.2 (b), `_withinRounding`) and none has become a defect. What this reading measured anew, the profile and two what-ifs in whole solves (§2.4, row 22; §2.9), is of one machine and a few programs, as the first reading's measurements are.

## 2. Findings

### 2.1 Where the time goes

`solveDual!` at its defaults (ε_gap = 10⁻⁷, ε_feas = 10⁻¹⁰, the feasibility phase and all) was profiled on eight cases, built as the playground's tests build them, the exact enumeration left out where 2ⁿ points are too many: subset sum at level zero (`sum21`, `sum81`: s = 1, v = n/2), a maximum cut (`cut32`), a knapsack (`knap12`), and level two of subset sum (`lifted3`, `lifted5`: 12 and 30 variables), by the direct methods, and two of them by products (`ConjugateGradient` with `SplitLanczos`, carried).
Four Julia threads and four BLAS threads, as the tests run; Julia 1.13.5, faer built; a second, compiled solve timed, then sampled every 0.5 ms; shares are of the samples that hold a frame of either package. [M]
The figures are of the merged heads (2026-12-26); "before" is the first reading's, of `90919c6` and `76829f6`, where it differs by more than the two runs do.

| case | n | K | seconds | columns solved | checks | ledger: checks | ledger: solves | under `_extended` |
|---|---|---|---|---|---|---|---|---|
| `sum21` | 21 | 12 | 2.71 | 5 388 | 113 | 85 % | 11 % | 89 % |
| `sum81` | 81 | 17 | 8.51 | 19 294 | 165 | 82 % | 12 % | 92 % |
| `cut32` | 32 | 6 | 1.06 | 3 622 | 140 | 62 % | 30 % | 64 % |
| `lifted5` | 30 | 9 (6) | 42.1 (before: 10.2) | 143 808 (106 568) | 186 (140) | 13 % (45 %) | 81 % (31 %) | 61 % (56 %) |
| `knap12` | 12 | 2 | 0.46 | 3 057 | 126 | 23 % | 31 % | 29 % |
| `lifted3` | 12 | 2 | 0.66 | 10 660 | 75 | 17 % | 53 % | 28 % |
| `sum21` by products | 21 | 12 | 0.45 | 5 080 | 97 | 55 % | 18 % | – |
| `cut32` by products | 32 | 6 | 0.86 | 3 611 | 134 | 69 % | 14 % | – |

The ledger's shares are its seconds by kind over the solve's; "under `_extended`" is the share of samples below `_extended` (`solve/refinement.jl`), the work of twice the working precision on the host.
Seven of the eight solve the columns and take the checks that they did before the pull requests, to the count, in 0.7 to 1.05 of the time (two runs of one machine, a day apart); `lifted5` does not (6).

**1. A direct dual solve at these sizes is its definite checks, and a walled check is algebra in Double64.**
The 3 000 to 20 000 columns solved are 11 to 31 % of the time on the sum, cut and knapsack instances. The rest is `definiteCheck!` → `_wallCheck` → `_wallCount`, which at each count of its search forms Ṽ, AṼ, S̃ and r in Double64 on the host and diagonalizes S̃, in the pure-Julia backend:

| share of samples, exclusive | `sum21` | `sum81` | `cut32` | `lifted5` | `knap12` | `lifted3` |
|---|---|---|---|---|---|---|
| `_jacobi!` (`linalg/julia.jl`): S̃'s eigenproblem | 52 | 34 | 9 | 2 | under 2 | 3 |
| `multiply!` (`linalg/julia.jl`): the triple loop | 21 | 39 | 46 | 34 | 14 | 11 |
| `_wallParts`' own, `_substitute!`, `_termsRounding` | 11 | 14 | 4 | 5 | 8 | 5 |
| faer, every routine | 0.9 | 0.7 | 7.2 | 8.9 | 8.4 | 12 |
| LAPACK and BLAS, called directly | 0.9 | 1.2 | 2.6 | 1.2 | 5.9 | 4.9 |
| Julia's dispatch and type machinery (`gf.c`, `jltypes.c`, `subtype.c`, …) | 4 | 2 | 11 | 11 | 24 | 19 |
| the collector | 2 | 1 | 4 | 14 | 9 | 13 |

Inside a count (inclusive, `sum21` and `sum81`): the two projections off [F Z] in Double64 (`_ontoEqualities!`, 25 and 42 %), `hermitianEigenvalues` of S̃ (35 and 23 %), then `hermitianEigen` of the same S̃ in `_wallReadings` (18 and 11 %), and `_wallRefined`'s rounds around them (43 and 47 %). On `cut32`, whose objective is a dense factor, A·Ṽ in Double64 is 37 %.
One count costs what it costs whatever n is in its eigenproblem (K × K), and grows with n in its products, which run on the host in a triple loop whatever the device: this is what W19 moves, and what the checks of a larger program would pay first.

**2. The structured work of the working precision is small.** The LBLᴴ counts, the LU solves and every product through faer are 0.7 to 12 % of the samples. The direct methods' structure is not where the time is.

**3. By products the same solves take 0.45 s for 2.71 (`sum21`) and 0.86 for 1.06 (`cut32`),** with no extended precision. There `hermitianEigen` on faer is 43 and 50 % of the samples, and 37 and 33 % are `_bisectedBound` alone: the split certificate's bound, a small eigendecomposition with vectors at every bisection step, the vectors unused (§2.4, row 13).

**4. The dual solve's own dense algebra is small when the machine is quiet:** `newtonUnderlying` with `coneSpan` 1 to 13 %, `_restrictedPencil` 0.4 to 5 %, `_svd` under 1 % (51 calls and 0.06 s in `sum81`).
Under load it is not. With one other process busy on the four cores, `lifted3`, `knap12` and `sum81` took 1.31, 0.87 and 15.5 s on four BLAS threads and 0.59, 0.42 and 8.8 s on one, which are their times on a quiet machine: OpenBLAS's threads wait for the busy core at each of these small calls (`sum81`'s 51 singular value decompositions took 3.2 s for 0.06). The first profile of this audit, taken while its readers were running, showed `_svd` at 35 % of `sum81` and the columns' basis's triangular solves at 54 % of `lifted3` for that reason; every figure above is from a quiet machine. faer's routines are called sequentially and are not exposed to this. (Measured at the first reading's heads.)

**5. On the small programs a fifth to a quarter of the time is dispatch and allocation.** `knap12` and `lifted3` spend 24 and 19 % of their samples in Julia's run-time dispatch and type machinery and 9 and 13 % in the collector. The innermost frames of ours there are `_equalityMeasure`, `_sumVectors!` and `_fillGroup!` (a weighted sum over `Vector{Quadratic}`, an abstract element type), `adapt_structure`, `_residualBounds`, `_wallSetup` and `_compress`: the abstract fields and untyped tuples of §2.5. Which of them matter is for a second profile, by allocation. [M for the shares; I for the cause]

**6. At level two a solve is now the refinement of the Hessian's columns** (since #34). `lifted5` takes 42.1 s where it took 10.2, for 1.35 times the columns and 1.33 times the checks (it ends with 9 sources where it ended with 6), and allocates 33 GB where it allocated 4.8.
Of its samples 85 % are under `_hessianColumns!` → `solve!(Z, L, k, G)` → `_slotSolve!` → `_refineCancelled!` → `_refineColumns!` → `_refinedColumn`: each of the Hessian's columns whose terms cancel between factor groups, which at level two is most of them, is refined by itself, in rounds of an error in twice the working precision and two solves.
Under it: the reference backend's `multiply!` 34 % of all samples (the errors' products, a Float64 quadratic on a Double64 column), `_ontoEqualities!` 23 %, `_cancellation`, the measure that decides what is refined, 17 % (with `_sharedRuns` and `_columnSums` under it: dispatch and allocation, not arithmetic), the solves themselves 20 %. The walled checks are 9 %.
`lifted3`, with 12 variables, is hardly touched (14 % under the refinement, 0.66 s for 0.73).
The pull request says so itself (Quadratics' #34, "What it costs": 108 dual solves of constraints that depend on each other across blocks take 303 s where they took 159, a little over half of that the Hessian's columns, 1.7 million of them one at a time), and has a prototype that refines the columns together, three to four times as fast with the same digits, which was left out so that the code stays as it was tested (RS35; §5, 15).
What the next session builds (W26 and W27) is meant to take this refinement's place.

**What the levers of §2.4 were seen to give.** With every routine of the interface wrapped and counted on `sum21` (the first reading; the solve does the same work now): 4 185 calls of `hermitianEigenvalues` in Double64 (1.11 s), 2 054 of `hermitianEigen` (0.61 s) and 28 743 of the reference `multiply!` (0.77 s), against 52 243 of faer's `multiply!` (0.24 s) and 2 513 LBLᴴ factorizations (0.05 s), in a solve of 2.7 s. One decomposition a count (row 1) removes up to half of the first figure, bit for bit. With the Jacobi routine overridden by a tridiagonal QL in Double64 the same solve took 1.6 s for 2.6, its final record the same to every printed digit (row 14; one program, the harnesses not run). [M, by the backends' reader]

**Two what-ifs at the merged heads** (2026-12-26; whole solves at the defaults, the best of three, the machine quiet; each an override in a script, nothing in `src` changed; four programs, the harnesses not run). [M]

| | as it is | the mixed products by the kernel (§2.4, row 22) | `Float64x2` for `Double64` (§2.9) |
|---|---|---|---|
| `sum21` | 2.45 s | 1.65 s; the same steps, columns and checks, the bound the same to 13 digits | 1.00 s; the same 88 steps, 5 934 columns for 5 388 and 119 checks for 113 |
| `cut32` | 0.98 s | 0.59 s; the same record | 0.78 s; the same record |
| `sum81` | 8.34 s | 5.38 s; 125 steps for 122 and 166 checks for 165 | 9.63 s; 135 steps for 122, 24 sources for 17, 192 checks for 165 |
| `lifted5` | 40.7 s | 42.3 s; the same record | 34.8 s; the same record |

The kernel returns a third of a direct solve where the checks are the cost, and nothing at level two: there one solve makes 39 million products in the extended type, each of a single column, and the cost is their number and not their arithmetic (6, and RS35).
The supplier's switch runs end to end with one line overridden, and does the same work faster. But a dual solve's path at the wall follows the last bits of the extended arithmetic: `sum21`'s and `sum81`'s records move under both overrides, every solve converging, and under the second `sum81` takes a longer path with more sources. In the what-if the certified counts' units and the infinities were not yet MultiFloats' own (§2.9, 1 and 3); so it says that the switch has to be measured on the campaigns, as any change that moves results is, and not what the paths will be.

### 2.2 Linear algebra outside the backends

The package's rule is that dense work goes through one interface (`linalg/backends.jl`: `multiply`, `factorLU`, `solveLU`, `hermitianEigen`, `hermitianEigenvalues`, `_factorLBLt`, …), on faer by default, on LAPACK for comparison, on the device for products, and in pure Julia for Double64 and BigFloat.
Three kinds of code go round it. [V]

**(a) The dual solve, all of it.** It calls none of the interface. Its 129 calls of `LinearAlgebra` (norms and inner products included) are on host copies in Float64:

| where (playground `src/dual/`) | what it computes | size | today | through the interface |
|---|---|---|---|---|
| `inner/cap.jl` `_restrictedPencil` (127–159) | a basis of the span [x Y Z], A and the step's A_d on it, the generalized eigenproblem for the cap | n × k host copies, then k × k | pivoted `qr`, `UpperTriangular \`, `cholesky`, `eigen` twice | an orthonormal basis and a Hermitian pencil (below) |
| `inner/cap.jl` `_hostBlock`, `_residualBlock` | the Hessian's blocks GᴴZ | n × m products on host copies | `'*` | `hermitianProduct` on the device |
| `inner/coneStep.jl` `coneNewton`, `boundedQP` | the step of a dense quadratic model on the cone | m × m, m free multipliers | `eigen(Symmetric)`, `Symmetric \` | `hermitianEigen`, `solveLU` |
| `outer/fullDual.jl` `_gramRoot` | B with BBᴴ the pseudo-inverse of ŴᴴŶ | K × K | `eigen` | the pencil's `gramRange` |
| `outer/fullDual.jl` `regularProduct!` | the projections P̃(Q̃ᵀR) and Q̃(P̃ᵀZ) | n × (1 + K), host | `*` on copies | `multiply` on the device: no crossing |
| `outer/fullDual.jl` `_faceRows`, `_wallPreconditioner` | the singular values and left vectors of 𝒱's rows on a face | up to n_c × (1 + K)r | `svd` (`_svd`, with a second algorithm where LAPACK's first fails) | see §5, decision 9 |
| `outer/coneSpan.jl` `_extendSpan!`, `_leastDistance!`, `_workingProjection` | Gram updates of the span, the active rows' QR, triangular solves | multiplier space | `qr`, `UpperTriangular \`, `'*` | `columnQR`, `solveTriangular`, `multiply` |
| `outer/lockIn.jl` `_lockInStep` | the lock-in's Gauss–Newton step | (1 + K)² unknowns | `cholesky`, `eigmin`, `_svd` | `hermitianEigen`, `choleskySolve` |
| `state.jl` `_orthonormalSpan` | an orthonormal basis of the fields and the wall direction | n × (K + 1) on the device, K × K on the host | `eigen` | the same orthonormal basis; Quadratics orthonormalizes what it is given once more |
| `wall.jl` `_onSources` | the sources' Gram, pseudo-inverted | K × K | `eigen` | `gramRange` |

What this costs is not time on a quiet machine (1 to 5 % of a solve, §2.1). It is that the state's own algebra is Float64 on the host whatever the Lagrangian's type and device (since #38 beside a second Lagrangian in twice that precision, for the counts under the margin, which names the package's extended type itself: `Quad.Double64` in `_ownLagrangian`); that OpenBLAS's threads steer it, and stall it under load (§2.1, 4), where the package's default runs faer; and that a backend's failure (LAPACK's divide and conquer on the lock-in's matrices) is caught in the application.

**(b) Quadratics' own sites.**

| where | what | interface routine |
|---|---|---|
| `solve/columnBasis.jl` 581, 693–699 (`_takeApart`, `coefficients`) | triangular solves by `LowerTriangular \`, at every solve of a held basis | `solveTriangular` (missing) |
| `solve/direct.jl` 1382 `_scaledCondition`; `linalg/backends.jl` 636 `_unitLowerInverse` (`LAPACK.trtri!` whatever the backend; since #34 behind every chunk of a composition's count too, `_certifiedInverse`, 457) | a triangular inverse | `solveTriangular` |
| `linalg/backends.jl` 845 `_blockedElimination` | `_factorLBLt(LapackBackend(), …; rook = true)` whatever the backend, from order 48 | faer's rook pivoting; the notes record the choice |
| `solve/direct.jl` 1297 `_columnQR` | two passes of Gram–Schmidt, column by column | `columnQR` (missing; the notes give the reason for a QR, not for this one) |
| `blockPlan.jl` 990–1040 (`_eliminated`, `_takenOff`), 1045 (`_eliminatedAgain`); `linalg/backends.jl` 457 `_certifiedInverse` | the terms and bounds of a composition's count: products of host matrices by plain `*`, among `multiply`'s | `multiply` |
| `solve/bordered.jl` 1035 `_isResolved` | whether the working precision resolves a bordered system: its inverse formed column by column, for `opnorm(·, Inf)` | a condition estimate from the factorization at hand |
| `solve/bordered.jl` 760–827 (`_panels`, `_addTimes!`, `_addTwiceTimes!`) | the product of a matrix with one in twice its precision, double-word arithmetic written out so that it vectorizes: 13 to 21 times the reference backend's loop on the same product (§2.9) [M] | a routine of `linalg/`: it is the reference backend's product for these types (RS30, RS36). `_addTwiceTimes!` is there since #36 (`linalg/julia.jl`), as that product for real matrices; `_panels` and the complex `_addTimes!` are still here |
| `solve/helpers.jl` 190 `_vanishesOnto` | `F' * g`, `F * c` | `multiply` |
| `solve/refinement.jl` 349 `_stiffNegative` | `isposdef(Hermitian(…))` | `isPositiveDefinite`, which exists and has no caller |
| `solve/iterative.jl` 1232, 1263, 1307, 1321, 1332; `refinement.jl` 608 | `inv(…)`, `E \ …`, the same E factored again at each sweep | `factorLU` once, `solveLU` |
| `quadratic.jl` 1121 `_factorBounds`, 2514–2522 `_balanceByCore!`; `solve/restricted.jl` 404–418 | `X' * J * X`, `V * Diagonal * V'` by plain `*` | `multiply` |
| `solve/wall.jl` 240, 261, 270, 746, 863, 1371 | products in Double64 by plain `*` | `multiply` (`hermitianProduct` for Ṽᴴ(AṼ)) |
| `qcqp/walls.jl` 475–500 `_ritzPencil`; `wallComplement.jl` 259–275 `_spanBlocks` | a Hermitian pencil by G^(−1/2), written out | `hermitianPencil` (missing) |
| `splitCertificate.jl` 779–782 `_bisectedBound` (up to about 400 times a bound); `rules/davidson.jl` 216 | `hermitianEigen(…)[1]`, the vectors thrown away | `hermitianEigenvalues` |
| about twenty sites (`walls.jl` 467–469, 531; `splitCertificate.jl` 550, 556, 635; `columnBasis.jl` 184, 583; `iterative.jl` 991, 1064; `direct.jl` 1251, 1389; `helpers.jl` 418, 476; `bordered.jl` 90–118 `_weightedGram`, at each count; …) | XᴴX, UᴴWU, VᴴAV formed in full by a general product, then symmetrized | `hermitianProduct` (missing) |
| about 55 sites, and 7 in the dual solve | `(H + H') / 2` | one helper, `hermitianPart` |
| `rules/reference.jl` 114, 258, 307, 339 | products of the reference rules by plain `*` | `multiply` |
| `rules/conformance.jl` (72 uses) | the kit's dense references | none: independence is the point. Its `opnorm` in Double64 rests on a package that `Project.toml` does not list. |

**(c) The reference backend in production.** `JuliaBackend` is described as "an independent reference for testing, written for clarity over speed" and is what every walled solve and count runs its Double64 work in: triple-loop products, substitution, and a cyclic Jacobi eigendecomposition of S̃ at each count. It is the first cost of a direct dual solve at small n, and since #34 of level two's solves through the refinement of their columns (§2.1, 1 and 6). `linearAlgebraBackend` also returns it, silently, for any mixture of element types and for a view with an index vector; no machine-float product of the profiled solve took that path.
Most of its products are of that mixture: the quadratic in the working precision on columns in twice it (`applyA!` of `span.host` on Ṽ in `_wallParts`; the errors of `_extendedErrors`). For exactly that product the package now has a kernel, where the counts formed again needed one (`_addTwiceTimes!`), and the backend's `multiply!` did not know of it until #36, which gives it the real matrix products (not a product with a vector, nor the complex ones).

**What the interface lacks.** Callers write these out because there is nothing to call. faer 0.24.4 has the first three; a prototype bridge was timed by the backends' reader (Float64, one thread). [M]

| routine | proposed signature | carries | measured |
|---|---|---|---|
| Hermitian part | `hermitianPart(H)` | 62 sites; bit for bit | – |
| Hermitian product | `hermitianProduct(A, B)`, `hermitianProduct!(C, A, B)`: AᴴB known to be Hermitian, the lower triangle formed and mirrored; the device's rule for XᴴX (`_apartFrom`) inside it | the twenty Gram sites, `_weightedGram`, Ṽᴴ(AṼ) | 40 → 30 ms at n = 10⁵, p = 100; nothing for p ≤ 10. The case is one place, not speed, except for wide groups. |
| triangular solve | `solveTriangular(L, B; upper = false, unit = false)` | `columnBasis.jl`, `_scaledCondition`, `_unitLowerInverse`, `coneSpan.jl` | against `solveLU`: 1.0 → 0.2 µs at order 10, 20 → 2.7 µs at 50 |
| tall QR | `columnQR(A)` → thin Q, R | `_columnQR`, `coneSpan.jl`, `_restrictedPencil` | 81 → 22 ms at 10⁴ × 100; nothing at 10⁶ × 5 |
| Hermitian pencil | `hermitianPencil(G, M; tolerance)` → (θ, C, kept) with CᴴMC = I; `gramRange(G; tolerance)` → B with BᴴGB = I. Composed once in Julia from `hermitianEigen`, for every backend. | `_ritzPencil`, `_gramRange`, `_spanBlocks`, and the dual solve's four | – |
| orthonormal basis | `orthonormalBasis(X; against, dependence, outside, finiteOnly)` → Q on X's device | §2.3, C | – |
| singular values | `singularDecomposition(A)` → (U, σ, V), thin; `singularValues(A)` (built, 2026-12-30: §5, 9) | the dual solve's three sites | faer is no faster than LAPACK's up to 200 × 100, and does not wait for OpenBLAS's threads |
| a product in twice the precision | the reference backend's `multiply!` for a matrix in the working precision and one in the extended type, by the kernel (`_addTwiceTimes!`): built for real matrices by #36 | the walled checks' and the refinement's products | 13 to 21 times the triple loop, 21 × 12 to 2 000 × 60 (§2.9) |

A routine added costs 20 to 28 lines of Rust, as many in `faer.jl`, 3 to 8 for LAPACK, 2 to 5 for the device and 10 to 25 for the reference. Passing `_FaerView` by value would shorten the bridge itself (`faer.jl`'s 95 lines of calls to about 45, `lib.rs` 303 to about 170), checked on x86-64 Linux only.

### 2.3 Parallel code

Exact copies are few: among the 552 methods of 150 tokens or more, a comparison of normalized token streams finds 19 pairs that resemble each other, the nearest at 0.78. [M]
What repeats is a path written again with a variation, as W22 found. Read whole, the variations fall under twelve concepts, here by what merging them removes.
"Bit for bit" is a reading, for the four harnesses to confirm.

**A. A's structure at a shift.** [V]
The tuple (pointwise factorization, compressed groups, partition, bordered system) at a shift σ, with its count and its solve, is assembled by hand at eight sites: `structureAt` (direct.jl:832), `solverAt` (direct.jl:1083), `_DirectSetup`'s constructor, `_borderedShift` (blockPlan.jl:752), `_composedCount` (blockPlan.jl:1298, which makes the chunk systems again at every call), `_wallShifts` with `_wallShifted` (wall.jl:936, 988), `_packageSolve` (rules/davidson.jl:576) and `_shiftSystems` (rules/shiftInvert.jl:501).
The bordered matrix itself is assembled in `_borderedSystem` (bordered.jl:193), `_borderSystem` (blockPlan.jl:1094), `_formedAgain` (bordered.jl:648) and, since #34, `_arrowBlock` (blockPlan.jl:882: a chunk's bordered matrix with the border's columns among its own, as columns of Λ = ∞, which is what `_borderedSystem` forms of a compression that holds them, `_withColumns`); `_coupledSystem` (rules/coupled.jl:212) divides the first one's scaling out again to correct it.
*One design:* a provider `_Shifts` (the quadratic, the method, the chunks or the whole, a workspace, the reformations' tally) with `structureAt(shifts, σ)` returning a small struct (factor, compressed, system, error) or `nothing` at a singular shift, and `countAt` and `solveAt` as functions of that struct; `_WallShifts` generalized, as W22 foresaw. The rule sites need the system itself and not only closures (`_innerSystem` copies it with other tolerances), counts that may not exist, and the error returned and not written into a `Ref`.
*Removes:* about 210 lines for 110 at three of the sites, the second count at one shift in several callers, and two defects (§2.6).
*Beside W27:* the form that the solves work on is built at these sites and nowhere else. With one provider it is built in one place, which is where W27's form of the families goes in (`plan.md`, §5.10: "where it lives"); so the provider is designed once that session's prototype has reported, and before the session builds (§5, 14).
*Bits:* identical if the caller allocates the solution, `structureAt` does not tally, and a singular shift still reaches each caller as it does now.

**B. Whole, by chunks, with a border, with a span** (the table of `computationalTree.md`, §5.5). [V]
The loop over chunks is written four times (blockPlan.jl:330, 561, 1172, 1278), and three times more in `_borderedShift` since #34; `_composedSplitSolve!` (1270) is `_splitSolve!` (550) with another elimination; `_borderedCheck` (1322–1385) repeats about forty lines of `_definiteCheck`'s driver; the plain bisection (direct.jl:401–414) is `_acceleratedSearch` without its solves; `_borderColumns!` (blockPlan.jl:824) is `_shiftedSolve!` written out so that the count can read its pieces (Z, G, P).
*One design:* `_onChunks!` for the loop, and the composed variants as methods of the provider of A, so that a check is one driver over `countAt`.
*In the way:* W22 lists "the composed solves beside the bordered ones" as not to be merged; the notes give no reason that the reader found. The outline can be shared and the eliminations kept.

**C. A basis of a small subspace and the operator on it.** [V]
About twenty functions orthonormalize a tall block with a rank decision, project an operator and solve a small Hermitian problem (`computationalTree.md`, §5.2): eleven in the solves, seven in the walls and the barrier model, five in the dual solve. They differ in the threshold (100ε, √ε, 1e-9, 1e-10, Kε), in whether the Gram matrix is scaled to a unit diagonal, in one pass or two, and in what a dependent column becomes (dropped, `nothing`, an empty block).
*One design:* `linalg/subspace.jl` with `gramRange`, `orthonormalBasis`, `hermitianPencil` (§2.2) and `ritzPairs`, each difference an argument; above them a small `SearchSpace` (V, AV, H = VᴴAV; `expand!`, `rotate!`, `ritzVector`) for the three expansion loops of F.
*In the way:* `_orthonormalColumns` onto `_orthonormalize` was declined on 2026-12-12, for the split certificate's re-measurement. The rule solvers' reader found a second difference that the record does not name: one NaN column loses the whole block in `_orthonormalize` and only itself in `_orthonormalColumns`. Not proposed again by itself: the utility carries both behaviours by `finiteOnly`, and the two functions move onto it only in the round that re-measures the split certificate for G. The dual solve's five and the walls' move first.
*Bits:* each site moved changes rounding unless its threshold, scaling and symmetrization are passed as they are.

**D. Directions taken out of an operator.** [V, M]
Equalities, the wall's span and stiff columns are one mechanism (append columns to `Equalities`, form the restricted quadratic, hold the preconditioner) with three hand-written ways back to the full solution: `_heldResult` (restricted.jl:330), `_spanSolve!` (wall.jl:1243), `_addHeldSolution!` (iterative.jl:1295). Around them: the twins `_solve!` and `_solveBoth!`, `_heldSolve!` and `_heldSolveBoth!`; six builders of a solve's result; two conjugate-gradient loops with about ninety lines alike (`_cgIteration!` 573–670, `_deflatedCGSolve!` 786–924); a true-error certificate at each of up to four levels of nesting, of which the outermost is reported.
*One design:* an `Eliminated` operator (the quadratic, the projector, the shift) with one `solveOnComplement!` and one way back, the certificate taken once, outermost.
*Removes:* 150 to 200 lines of wrappers and about 120 of results and twins; one to three products a column of every held solve (a third to a half of all products where a warm solve takes one iteration).
*Bits:* solutions identical with one certificate; the counts of products change.
The caller's deflation (about 250 lines and a keyword through five entry points) is used by the dual solve's option by products alone; W22 holds it until the iterative runs eliminate the span (§5, decision 6).

**E. The families' kernels.** [V]
Seven structures; 22 callable structs hold their data, the update's and the errors' struct of a structure holding the same fields, so that a family adopted by a Lagrangian holds its data twice; six `combine!` methods; five operations (`errors!`, `pairings!`, `crossPairings!`, `errorsAlong!`, `gradientNorms!`) with a driver each and 36 kernels by structure, in three files, found by dispatch on the type of `family.errors!`.
*One design, in three steps.* (1) One data struct for each structure, `ConstraintFamily{Q, D}`, its methods in one file: about 15 structs, half of the 108 lines of `adapt` and `_inPrecision`, and seven of nine type parameters go; bit for bit. (2) One generic `combine!` from the representative and `fixedColumns` (about 35 lines for six methods), and one driver for the five operations (about 70 lines of 142); bit for bit but for a signed zero in β. (3) One bilinear kernel `pairing!(out, data, ĥ₁, ĥ₂)` for the pointwise structures and one for the product structures, returning complex values: `errors!`, `pairings!` and `errorsAlong!` are its uses, 250 to 300 lines go, and the dual solve's `_imaginaryPairings`, K more motions of the factor made because `pairings!` returns real parts, goes with them. This step moves results within rounding (d|x|² against (dx̄)x).
That 𝒱, the errors' derivative along r motions, is a contraction of the pairings tensor was checked on four solved instances (relative differences 2·10⁻¹⁶ to 6·10⁻¹⁴); forming the whole tensor for 𝒱 alone is slower (1.4 to 5 times, n = 12 to 81), so the gain is one kernel and no second route, not time. [M]

**F. Ten checks, five loops.** [V]
Block Lanczos on a congruence (`_lanczosRun`) is the one loop of `PreconditionedLanczos`, `SplitLanczos`, `CarriedSplit`'s refresh, `WallComplement` and `TwoPathDavidson`'s fallback. The expansion of a space (V, AV) by a direction made from a Ritz residual is written three times (`_twoPathCheck`, `ShiftInvertDavidson`'s check, `_carryStages`), each forming H whole at every step and growing V by `hcat`. (`filteredCertificate`, retired on 2026-12-27, was `_normEstimate`'s scalar Lanczos recurrence written a second time.) Smaller: the two starts with witnesses (15 of 17 lines alike), and "confirm with a fresh product" four times.

**G. Three bounds, one pencil.** [V, M]
`_splitBound`, `_complementBound` and `_obliqueBound` bound λ_min from one block pencil [S Eᴴ; E γI] − μ[G Pᴴ; P I]; on a planted 40 × 40 case the split and the oblique bound agreed to the last digit.
*One design:* a bisection kernel `_schurBound(S, G, EE, EP, PP, γ; allowance, lo, hi)`, of which `_splitBound` is the case P = 0. About 25 lines; bit for bit with the same order of operations and each caller's starting guess. A generalized eigenvalue in place of the bisection is a second step that moves rounding.

**H. A slot's solve and the setups.** [V]
`solve!(L, k)` has four branches by method and structure (evalSlots.jl:152–209) and `_slotSolve!` five exits (1719–1800), the last of them now a second writing of `_directSolve!`'s end (the solve, the refinement of what cancels, a broken-down solve taken again, the status `:unsettled`); the certificates of a slot's solve are written out at three sites that `_solutionCertificates` (helpers.jl:316) could carry; three direct setups and the kept iterative one answer the same twelve to fifteen verbs (`_isResolved` since #34), which no file declares; `SolveSetup` is validated by five predicates and mixes what a point's solve made with what is kept across points (`keptGram`, `bases`, `projector`).
*One design:* the verbs declared in one place (`solve/setups.jl`: what a setup must answer, with a default for each), a `_SetupCertificates` struct for what they return, and the slot's branches reduced to "make the setup, solve with it, keep it".

**I. Building a quadratic.** [V, M]
The plain constructor is the mixed one for a layout without fields: one constructor, a shared "plan the structures, then build" (written five times) and one merge of groups by kind (four times) remove 130 to 150 lines, with no arithmetic touched. `evaluate`, `pair` and `hPair` can share one walker (`_energy(q, X, top)`), about 60 lines for 35, bit for bit only if it keeps today's array shapes: `pair` written as `hPair` of a lift changed the bits in 71 to 78 % of 200 random cases.
A quadratic is converted to another element type by two functions since #35: `Quadratic{T}(q)` (quadratic.jl:553, public: through the keyword constructor, which plans the structures again) and `_inPrecision(TE, q)` (refinement.jl:714: the parts widened, the structures shared, no rule parts). One, sharing the structures where the type is wider, serves both and the playground's second Lagrangian.

**J. Rule parts.** [V, M]
The port rule's product exists four times (`_portRuleProduct!`, `_improperPortProduct!`, `_portProductWith!`, `_fieldsProduct!`), equal to the bit on the host in every type tried: `_portProductWith!` with a buffer replaces the first two (about 40 lines). The dispatch "variable fields, shared port values, or the rule's own product" is written three times; `_checkCoupled!` and `_checkMixedCoupled!` share sixty lines of 113 and 111; `_reducedParameters` repeats `_coupledSystem`'s opening.

**K. The backends.** [V]
`hermitianInertia` is `_factorLBLt(…).inertia` with an implementation of its own on every backend and one Rust export in four types (about 60 lines). Two drivers for independent tasks (`_forEachChunk`, `_inRuns`). Six ways to say where an array lives: `Array(…)` at about 45 sites where `_onHost` copies once less, `_onDeviceOf` (always a copy) beside `_movedTo`, `_storage` beside `_dataArray`, and the dual solve's own `_onDevice`.

**L. The dual solve.** [V]
Three solvers of one problem, a convex quadratic on the cone of the inequality multipliers: `boundedQP` (dense active set; the inner step), `coneSpan` (subspace minimization; the outer step) and `coneCG` (conjugate gradients on faces; the outer option, the restoration's step and, since #38, the polish's step where the span's shows no decrease, `_polishStep`). Six loops of one shape, "for each family: allocate, call Quadratics, bring to the host, concatenate" (`_errorsAlong`, `_factorPairings`, `_columnNorms`, `_momentErrors`, `_combineAll`, `_imaginaryPairings`). `_methodFor` and `_freshMethod` rebuild a method field by field (W22's leftover: `_withFields` made public). Three functions read an `ArgumentError`'s arrival as an answer (`_atVerified`, `_readablePoint`, `_seesNegative`).

### 2.4 Work done twice, and work that scales badly

**Bit for bit to remove.** Each of these changes no floating-point operation of a result; some change a count of products or reformations, which the harnesses then show. Rows 1, 2, 9, 10 and 12 are built (2026-12-28; the notes' §9, "Nothing computed twice"), and have left the table.

| | what | where | saving |
|---|---|---|---|
| 3 | `certificates` runs in full at a point that has not changed, at several of its ten call sites in the dual solve (`_noteVerified!` calls it, then again with `refine`). After a check only the lower end of λ_min, the split's correction and the refinement differ. | playground `state.jl` 576, 596, 811, 815; `outerLoop.jl` 125, 207, 247, 304; `polish.jl` 137; `generators.jl` 50 | one product of 1 + K columns and the families' errors each time; `certificates` is 7 and 10 % of the samples on `knap12` and `lifted3` [M] |
| 4 | A check after a solve counts again at shift 0: the setup's count is not handed on (`_WallStart` carries the span and the shifts only). | `solve/wall.jl`, `solve/direct.jl` | one structure and count a check |
| 5 | A plain `solve(q)` forms the groups' Gram matrix twice (`_basisParts`, then `_compress`) and runs `_takeApart` twice for a group that folds; the equalities' Gram is formed twice; `_bracket` compresses from nothing. | `solve/columnBasis.jl`, `compression.jl`, `direct.jl` | a p × p Gram each. The columns' basis is what W27 replaces: its part waits (§4) |
| 6 | A solve by products nested in equalities, a span and stiff columns takes a true-error certificate at each level (§2.3, D). | `solve/restricted.jl`, `wall.jl`, `iterative.jl` | 1 to 3 products a column |
| 7 | One new wall source measures its coverage twice (`_seen`, then `updateBarrier!`), goes to the host three times and is orthogonalized against the memory twice; `_sharesSettable` forms three K × K Gram matrices to test a few diagonal entries, and `recentreWalls!` forms them again. | `qcqp/barrierModel.jl` 704, 1022, 1076, 1232; playground `wall.jl:435` | host transfers of size n; Gram matrices |
| 8 | With rule parts every shift forms a Gram matrix that nothing reads (`_ruleCompression` omits `bracket = false`) and unstacks the groups by a product with the identity; `TwoPathDavidson` structures and counts its package twice at its first shift, and once to no use when deflated; a rule's product looks its method up by `which` at every call. | `rules/coupled.jl` 133, 237; `rules/davidson.jl` 218; `rules/interface.jl` 319 | per shift; per product |
| 11 | A direct refinement ignores the caller's setup and factors anew, up to twice (`_refinementSetup` returns nothing unless the method is conjugate gradients). | `qcqp/evalSlots.jl:1854` | a factorization a refinement |
| 21 | A count through a composition (a block plan with a border) solves each chunk for the border's columns and forms the border's system with the chunks' terms, which only a solve through the composition reads: the count is the arrow's, from (Z, G, P) and the border's own block. `InertiaCount`'s counts, `_widen`'s, the counts around a settled quotient and `_composedCount` read the count alone. (The guard on ‖X_c‖ is the solves' too. The arrow takes its scaling from that system: a count without it scales by the border's own block, so that a certified count is the same number, and which counts are left open may differ.) | `blockPlan.jl:752` `_borderedShift`, 1298, 1322 | an LU of each chunk's bordered matrix, r solves and their n_c × r products, at each such shift [V; the saving I: #34 has a check beside a border at 1.17 to 1.27 of its time before, in the median] |

**Moving results within rounding, or counts within a method's resolution.** Each needs its measurement, and a record in the notes' §9.

| | what | measured | what stands in the way |
|---|---|---|---|
| 13 | The split certificate's bound takes a small eigendecomposition with vectors at every bisection step and discards the vectors (`_bisectedBound`, splitCertificate.jl:779–782, up to about 400 a bound). Eigenvalues alone; then one generalized eigenvalue in place of the bisection (§2.3, G). | 29 to 37 % of a dual solve by products is `_bisectedBound` (§2.1, 3) | the two routines may differ in the last bits; the pencil needs a column scaling on graded clusters; the split certificate is re-measured once |
| 14 | S̃'s eigenvalues by cyclic Jacobi in Double64. A tridiagonal QL in Double64 is 5.5 times faster at order 12 for the values (300 → 54 µs) and 3.4 times with vectors; one LBLᴴ, which is all that a count without a probe needs, is 11 µs. | overriding the Jacobi routine by QL took `sum21` from 2.6 to 1.6 s with the same final record to every printed digit [M, one program] | Jacobi keeps the small eigenvalues of a graded matrix to their own size, QL to the norm's: the count's allowance must be shown to cover that; Double64 results move. Keep Jacobi as BigFloat's and the reference's. |
| 15 | The restricted quadratic writes PAP + σΠ as explicit dense groups, PU_g on every row. | on n = 10⁴ in 1 000 blocks of 10 with rank-2 groups and a span of 4: a product 47 ms for q's 0.51 and the wrapped operator's 0.79; the setup 12.7 s and a solve 2.2 s, for the direct solve's 0.295 [M, one shape] | reverses a recorded choice (the notes' "Why the restricted quadratic stays": some twenty places that touch A would have to know of the equalities); every held result moves within rounding |
| 16 | `spectrumBounds` forms one dense p × p product for each factor group (`_factorBounds`, quadratic.jl:1108), where `normBound` goes by the plan's chunks. | 46 s and 73 GB at 1 000 disjoint 3-column groups, for `normBound`'s 14 ms [M, the extreme case] | by one product the bounds move within rounding; by chunks they may tighten, and `_decreaseBound` turns them into carry-or-refresh decisions |
| 17 | The operations multiply through the zero cores of equality groups. | `applyA!` 0.64 → 2.6 ms with 20 equalities at n = 10⁵ [M] | a recorded choice (notes §2); signed zeros and the propagation of non-finite entries change |
| 18 | `_weightedGram` forms all of UᴴWU at every count and setup. | a Hermitian product gains for p ≥ 100 only (§2.2) | last bits |
| 19 | `Quadratic` has ten type parameters, so that every pattern of parts present is a type and every solver method is compiled for it. | not measured; the notes' §9 records that test time is compilation | erase the rule parameters first and time one test file before and after |
| 20 | One product of the full dual's Hessian crosses between the device and the host four times; the dual solve takes no `Workspace` and allocates at every call (4.8 GB in a level-two solve of 30 variables at the first reading [M]). | – | the dual solve's algebra on the device (§2.2, a) |
| 22 | The products of the extended precision go through the reference backend's triple loop, 21 to 46 % of a direct solve's samples (§2.1), and most of them are the working-precision quadratic on columns in twice it, for which `_addTwiceTimes!` exists. | by an override in a script, whole solves took 0.60 to 0.67 of their time on `sum21`, `cut32` and `sum81`, one of them by another path (125 steps for 122), and 1.04 on `lifted5`, whose 39 million products a solve are of one column each (§2.1, the what-ifs) [M, four programs] | Double64 results move in their last bits (the kernel rounds a term by 21u², the loops by less: the notes' "B formed again"); complex and adjoint products need their forms; with MultiFloats the kernel is written again on its limbs (§2.9). **Built in part by #36**: the real matrix products (its measurement: one solution's refinement takes about half as long, 3.1 ms for 5.8 with 4 blocks of 1000 rows) |
| 23 | The columns of `solve!(Z, L, k, G)` are refined one at a time, each with its own errors in the extended type and its own solves; and `_cancellation`, which decides what is refined, costs 17 % of a level-two solve by itself, in dispatch and allocation over the groups' runs (`_sharedRuns`, `_columnSums`). | 85 % of `lifted5`, which takes 42 s for 10 (§2.1, 6); #34's prototype refines the columns together, three to four times as fast at that, with the same digits [M, by its author] | not taken there so that the code stays as tested; W26 and W27 are meant to take the refinement's place (§5, 15). **Built by #36** (`_refinedTogether`); `_cancellation`'s own cost is as it was |

### 2.5 Structure

**Files that hold several subjects, and the layers.** Split, and the include order made the layers' order, on 2026-12-28 (stage 1; the notes' §9, "The source in layers", has the table of what each file became). Left of it: `rules/shiftInvert.jl`, which stays in `rules/` because it is built on the rules' coupled system; the conformance kit as a submodule (§5, 13, held); `qcqp/barrierModel.jl` at 1 603 lines, `solve/columnBasis.jl` and `solve/refinement.jl`, which later stages rewrite; and the 11 calls that go up the layers beside the types' constructors and the hooks into `rules/`: the entry points' dispatch to the compositions (nine), the norm bound of a planned quadratic, and an option's check.

**Types.** [V]

- `types.jl`, 3 329 lines for 148 types, is `types/` since 2026-12-28, a file for each layer.
- Contracts held as untyped `NamedTuple`s: `details.split` of a check's result, which `CarriedSplit` and the dual solve read and probe by `haskey`; the stiff columns' structure, with four shapes in `_CGKept.stiff::Any`; `_RuleBase.forced`; the two-path method's `deflation`, read by position; in the dual solve the `factor`, a slot's evaluation `ev`, `bestPoint` and the kept `certificate`.
- Wide structs: `DualState` 45 fields (the counters, the checks' memory, the methods and the trace are four structs inside it; the second Lagrangian since #38); `_EvalSlot` built positionally from 21 arguments; `DualCertificates` 27 fields, of which the dual solve reads 11 (three more, `gradientError`, `energyError` and `fieldDisplacement`, are made on request since 2026-12-27); `BarrierModel` 20 fields, about 11 of them diagnostics; `BarrierOptions` 17 options, of which the dual solve sets 7.
- Options repeated: `smallDiagonal`, `smallPivot`, `coreTolerance`, `singularTolerance`, `pointwise`, `ruleSchurLimit` in `DirectSolve`, `DirectEigen` and `InertiaCount`, and again in the two Davidson methods (19 options each), which rebuild a `DirectEigen` from them; `deflation` and `warmStart` are checked and then ignored by the direct methods.

**Names.** "Held" has six meanings in `solve/`; `_GivenParts` marks two different things; "backend" names a library, a precision, a device and a reference on one switch; `CertifiedDavidson` holds no Davidson iteration.

### 2.6 Defects found on the way

None was looked for; each is by reading, and the first was reproduced.

1. **`ShiftInvertDavidson` at a singular shift.** `_shiftSystems` (rules/shiftInvert.jl:508) calls `_solvingSystem` with no guard: where a rule block is exactly singular at the shift and the border is not empty it throws `SingularException` out of `definiteCheck`. `DirectEigen` was mended for the same on 2026-12-16 (`_systemOrNothing`). Reproduced by calling `_shiftSystems` at such a shift; a whole check on that instance converged, so it takes a shift that meets the eigenvalue to the last bit. The caller already handles `nothing`. [V, M]
2. **The border's equilibration.** `_borderSystem` (blockPlan.jl:1138) calls `_equilibration(B, m)` without the terms' magnitudes that `_borderedSystem` passes (bordered.jl:234–236, `_coreMagnitudes`), which are there for a core row that is zero because an equality's terms cancel; a border can hold equality columns. Since #34 no count can go wrong by it: a composition's count is certified with a bound on everything that was rounded, whatever the scaling, and a poor scaling leaves it open at the most. What is left is the pivoting of the border's solves on such a row. Decided (§5, 3): the magnitudes, when A of §2.3 merges the assemblies. [V; the effect on the solves I]
3. **The conformance kit's solves** of a rule without a factorization go through `_WithoutFactorization`, which is not a `PortRule`: the routes that such a port rule takes in use (MINRES with the workspace's buffers, shared port values) are not exercised by them. [V]
4. **The kit's `opnorm` in Double64** works because DoubleFloats loads two packages that `Project.toml` does not list. [M] *Mended* with the supplier's switch (2026-12-28): the kit's dense norms, least eigenvalues and condition numbers go through the package's own eigenvalues in the high-precision types (`_denseNorm`, `_denseLeast`, `_denseCondition`), and the tests name GenericLinearAlgebra for BigFloat's.

### 2.7 Code that subset sum does not reach, and code that nothing reaches

Sizes are in `computationalTree.md`, §4.9. What follows is what each costs the paths that are used, and who decides.

| code | cost to the used paths | status |
|---|---|---|
| rule parts | none at run time: a rule-free quadratic's branches are decided by type, and the typed code of `applyA!`, `evaluate` and `normBound` holds no call into `rules/` [M]. About 600 lines outside `rules/` name a rule; two of `Quadratic`'s ten type parameters. | serves the photonic programs; a bounded directory with its hooks in one table (§2.5) |
| stores and folds | the arguments (ν, Q) of every `combine!`, and M_ν ≥ F multipliers that are always zero, which the dual solve pads at every call (`state.layout`, `_full`) | kept as the design's reserve (2026-12-22), and left (2026-12-27) |
| the barrier model's packs, with `crossPairings!` and its nine kernels | 450 to 500 lines; none at run time unless a model is full | over the notes' 72 solves no pack stood; pinned as open (2026-12-21), and left (2026-12-27) |
| the caller's deflation in conjugate gradients | about 250 lines and a keyword through five entry points | left alone, as likely useful (2026-12-27) |
| `ShiftInvertDavidson` | 642 lines, its struct and counters, and the hardest demands on A | experimental; a candidate for pruning, kept until the photonic programs say (2026-12-26) |
| `TwoPathDavidson`'s paths `:blockwise` and `:both` | about 55 lines | not the default since 2026-12-13; kept, as a possible use for photonics (2026-12-27) |
| `choleskySolve`, `isPositiveDefinite` | public, routines of every backend. `choleskySolve` has one caller since #34 (`_offsetsFor`, `solve/direct.jl`: the offsets that have a lost force), where this row said none until 2026-12-27; `isPositiveDefinite` has none, and one site does its work by hand (`_stiffNegative`) | the caller for `isPositiveDefinite`; `choleskySolve` kept, a model for comparison, on the backends as it is (2026-12-27) |
| in the dual solve: `coneCG` as the outer step's option, `checkResolution` | a second solver of the outer step | L of §2.3 |

Gone since 2026-12-27 (RS34; the notes' §9, the record, "The restructuring's removals"): the host memory outside the sources' span, `filteredCertificate` with the probability beside a slot's label, and the two arguments of `_hMul!` that existed for `traceInner`; and the three fields of `DualCertificates` that no program reads are made on request.

Public operations that the dual solve never calls: `compress!`, `currentEvalSlot`, `multiplierIndices`, `blockPlan(L)`, `barrierModel(L)`, `wallSpan`, `recombineWallSources!`, `wallGrams`, `crossPairings!`, `barrierReport`.

### 2.8 Recorded as declined, and not proposed again

From the notes (§9, "Levers measured and not taken") and W22: one factorization for the count and the solves (built and reverted); rook pivoting for the counts; the bordered matrix formed in the wider type near the wall; the accelerated bisection on shift-invariant paths; small components diagonalized once a call; faer or BLAS by a product's shape; the span's part in the working precision (kept extended, 2026-12-21); a precompile workload; a workspace path for the realified rule; the memory's transfers pinned.
Alike and to stay apart: `_offSpan!` beside `_ontoEqualities!` (the first is for orthonormal columns, with no Gram solve and no round trip to the host, inside Lanczos; that reason is read from the code and belongs in the notes), the walled check's search, the three `_onDirections`, the pivot policies of the four symmetric eliminations (the decisions sit inside each), the five refinement loops (their stopping rules differ), the kit's dense references beside the tests'.

Recorded since by the round's last pull requests, and not proposed again here: the refinement's rounds as generalized conjugate residuals (built and measured on 2026-12-25 on a branch of its own, not taken; whether they take the rounds' place is Sean's to say: W23, f); the columns' arguments held by equalities, and the core on its basis in twice the precision (tried on 90 quadratics, each misses some: `plan.md`, §5.8).

Where this plan does touch a recorded choice it says so: C (the two orthonormalizations, only with the split's re-measurement), B (the composed solves, their outline only), and items 14, 15 and 17 of §2.4.

### 2.9 The extended type's supplier: MultiFloats for DoubleFloats

Sean's direction of 2026-12-26: twice the working precision is to come from MultiFloats.jl (`Float64x2`) where it comes from DoubleFloats.jl (`Double64`) today.
What follows is what was looked up and measured that day; nothing in either `src` was changed.

**Built** (2026-12-28; the notes' §8, "The extended type's arithmetic", and §9's record). The type is `Twice64`, the package's own: its finite arithmetic is `Float64x2`'s word for word, and outside the finite numbers it returns what IEEE arithmetic does (the last part of this section says how each of the eight points was settled). The measurements below were made before, with `Double64` in the package, and stay as that record.

**The package** (its README and registry entry, read on 2026-12-26): version 3.3.2, for Julia 1.6 and later, depending on SIMD.jl and MPFR_jll. `Float64x2`, `Float64x3` and `Float64x4`, and `Float32x2` to `Float32x4` for processors without Float64; arithmetic, `sqrt`, comparisons and the introspection functions in pure Julia, by branch-free algorithms that return normalized results (new with its version 3, with published error bounds); transcendental functions through MPFR; SIMD vector types (`Vec8Float64x2`). Its one caveat: "most arithmetic algorithms treat ±Inf inputs as if they were NaN".

**Where the code names the type.** [V]

| | lines that name `Double64` | what they are |
|---|---|---|
| Quadratics `src` | 30, in 13 files | `_extendedType(Float64)` (refinement.jl:744), the public name (`Quadratics.jl`: 33, 230), the product's kernel and its dispatch (bordered.jl:769–814), the formation's units (bordered.jl:902), and comments |
| Quadratics `test` | 84, in 18 files | the element types of the batteries, `within`, the precision grids |
| Quadratics `docs` | 156, in 5 files | the notes' and the manual's statements, and their records |
| the playground | `src` 2 (`_ownLagrangian`), `test` 1, `docs` 8, `experiments` 244 in 36 files | the count under the margin; scripts and their records |

Everything else reaches the type through `_extendedType` and generic code, which is why a what-if could be run at all (below).

**Measured** (one machine, four threads, quiet; Quadratics' own reference routines called on each type, nothing of them changed). [M]

| | `Double64` | `Float64x2` | |
|---|---|---|---|
| the reference backend's product, 21 × 12 by 12 × 12 | 41 µs | 19 µs | the kernel `_addTwiceTimes!` (Double64): 3.2 µs |
| 81 × 17 by 17 × 17 | 288 µs | 145 µs | 20 µs |
| 200 × 24 by 24 × 24 | 1.43 ms | 0.84 ms | 0.082 ms |
| 2 000 × 60 by 60 × 60 | 93 ms | 54 ms | 4.5 ms |
| S̃'s eigenvalues by Jacobi, order 12 | 274 µs | 145 µs | |
| order 17 | 760 µs | 388 µs | |
| with vectors, order 17 | 1.03 ms | 0.54 ms | |
| LBLᴴ, order 17 | 20 µs | 12 µs | |
| the eigenvalues' largest error against BigFloat, orders 6 to 40 | 8·10⁻³¹ to 3·10⁻²⁹ | 1·10⁻³⁰ to 3·10⁻²⁹ | |

So the type alone is 1.7 to 2 times as fast through the loops as they are, and the product's kernel is 6 to 12 times faster again than the loop on `Float64x2`: the two are separate gains.
`eps` is the same number (2⁻¹⁰⁴); `precision` is 105 for 106. `exponent`, `floatmin`, `floatmax`, `ldexp`, `nextfloat` and `hypot` are defined; `significand` is not.
`Float64x2(Inf) + 1` and `inv(Float64x2(Inf))` are NaN (0 for the second in Double64); `isfinite`, comparisons and `max` treat an infinity as one, and it converts back to `Inf`.

**In whole solves** (§2.1, the what-ifs: `_extendedType(Float64)` overridden to `Float64x2` in a script and nothing else, so that the products fall from the kernel to the loop, and the counts' units to those of an exactly rounded type): the code runs end to end, which says how little of it knows the supplier. `sum21` takes 1.00 s for 2.45, `cut32` 0.78 for 0.98 and `lifted5` 34.8 for 40.7; `sum81` takes 9.63 for 8.34, by a path with 24 sources where it had 17. Each converges to its gap. The paths are not the switch's verdict (the units and the infinities were not yet right), but they are its warning: this is a change that moves results, to be measured on the campaigns' 165 and 864 solves before it is the default.

**Sanity checks of the arithmetic** (2026-12-27; Sean's condition for the kernel, §5, 16: "first do a couple sanity checks to make sure precision isn't mangled". subSetSum-playground's `experiments/extendedSupplier.jl`, `results/extendedSupplier-5fd4e9a-Q74f735e.txt`: MultiFloats 3.3.2 beside DoubleFloats 1.12.0, against BigFloat at 600 bits). [M]

The largest error over 200 000 draws of each of seven classes of operands, in $u^{2} = 2^{-106}$ of the exact value, the unit of double-word arithmetic's proven bounds (3, 5 and 9.8 for a sum, a product and a quotient):

| | `Double64` | `Float64x2` |
|---|---|---|
| a + b, a − b | 2.0 | 1.5 |
| a·b | 3.4 (4.1 for b near −a) | the same |
| a/b | 5.8 (6.2 with low words at half an ulp) | 7.7 (7.8) |
| 1/b | 2.7 | 3.9 (4.3) |
| √a, a·a | 2.9 | the same |
| a Float64 plus a | 1.0 | 1.0 |
| a Float64 times a | 1.5 | 2.3 |

The classes: ordinary operands (exponents from −30 to 30); b = −a(1 + 2⁻ᵏ) up to k = 104, whose sums both types return exactly; graded, |b| = 2⁻ᵏ|a| up to k = 220; low words at half an ulp or zero; low words far below the high ones; and exponents near ±500. Where a product's low word underflows (operands near 2⁻⁵⁰⁰) both lose it alike.

The mixed product Y += MX (M in Float64, X and Y in the extended type), three shapes and four kinds of data (ordinary, from zero, graded by 2^±20, and sums that cancel to 10⁻¹⁶ of their terms), the largest error of an entry in $u^{2}$ of its terms' magnitudes: term by term in the type's own arithmetic 1.5 to 5.6 (`Double64`) and 1.3 to 6.2 (`Float64x2`), and by the kernel 1.9 to 7.0. The kernel's loop written on `Float64x2`'s two words returns the words that `_addTwiceTimes!` returns on `Double64`'s, to the bit on all 194 320 entries: it is arithmetic on two Float64 words and meets the supplier only where it reads and writes them.

So the precision is not mangled: sums are a little tighter, products and square roots the same, and quotients, reciprocals and products by a Float64 1.3 to 1.6 times Double64's errors, which is for item 1 below to bound. And the kernel does not depend on the supplier, so RS36 may be built at any time and is carried over as it is.

**What these checks do not show** (Sean, 2026-12-27, from the session on the fix; the cause corrected the same day, since the one first written here, sums that cancel, was wrong). Where a sum's terms cancel, the kernel on `main` (`_addTwiceTimes!`) is as good as Double64's own arithmetic, which is what the figures above measured: their data included sums that cancel. It is worse where one large number takes many small corrections, as in `_wallSchur`'s projections of columns that are nearly off the span already: there it rounds at every step, about five times Double64's error, and no data of these checks has that shape. Quadratics' #38 makes a sum round once in both cases, by a third word; its measurements are in the notes' §9 on its branch, "Products in twice the precision that round once", and its test in `test/test_linalg.jl`. RS36 and RS37 build on that version and not on `main`'s, and leave its error terms as they are written: none simplified by algebra and none reordered by the compiler (no `@fastmath`, no reassociation), since the order of the operations is the algorithm. Once #38 is merged, a merge of `main` into this branch conflicts in the notes' §9: both entries are kept.

What does differ is outside the finite numbers, and in a few methods:

- `Float64x2` returns NaN for ∞ + 1, 2·∞, 1/0, 1/∞, √∞ and for an overflow (`floatmax`·2, 10²⁰⁰·10²⁰⁰), where `Double64` returns ±∞ (0 for 1/∞); `sum([1, ∞])` is NaN; √(−1) is NaN where `Double64` throws. Comparisons, `isinf`, `isfinite`, `max`, `min` and `maximum` treat an infinity as one, and it converts back to `Inf`.
- `nextfloat(1) − 1` is 2⁻¹⁰⁷⁴, the format's true neighbour, where `Double64` steps by 2⁻¹⁰⁴: `_upperBound` relies on the larger step.
- `significand` and `Int(x)` are not defined; `round(2.5)` is 2 where `Double64` gives 3; `x + big(1)` is a BigFloat where DoubleFloats returns a `Double64`; NaN == NaN is false where DoubleFloats says true.

**What the switch had to settle** (RS37), and how each was settled (2026-12-28; the notes' §8, "The extended type's arithmetic").

1. *The bounds that the certified counts rest on.* A sum and a product by their algorithms' proven bounds ($2u^{2}(1 + 2u)$ and $8u^{2}$: Zhang and Aiken, CAV 2025 and SC 2025), which hold for the networks as the package runs them (three of their sums are taken by three operations where the proof has six: each is exact there, shown in the notes and checked on every pair of numbers of four and of five bits); a reciprocal and a quotient by counts of their operations ($9u^{2}$ and $20u^{2}$, taken as 10 and 24), since the papers prove none. The formation's units come out as they were, and the elimination's constant $(2N + 40)\varepsilon$ holds with them (the notes' §6).
2. *The kernel.* Carried over with its two reads and its write changed, its operations in their order.
3. *Infinities, and overflow.* Not guarded site by site, which is what this plan had: the sites are many (an equality's weight $\Lambda = \infty$ in the bordered system, infinite diagonal entries under a shift, some sixty sentinels of brackets and counts), the type is a working type as well as the extended one, and a guard that the batteries do not reach would be right only by reading. The type itself returns IEEE's results there: where the supplier's result has a first word that is zero or not finite, the operation is done again on the first words in Float64. The price is one comparison of integers an operation and, for a sum or a product, a selection in the place of a branch: 1.1 to 1.5 of the supplier's own time in loops over the type, which leaves the reference backend's routines at a third to two thirds of their times in `Double64`; the kernel works on the words and pays nothing.
4. *The name.* `Twice64`, and `extendedType(T)` public beside it: no caller names the supplier.
5. *What DoubleFloats brought with it.* The kit's dense norms go through the package's own eigenvalues; the tests name GenericLinearAlgebra for BigFloat's dense eigenvalues and singular values. `_upperBound` steps by `eps` of the value. `Int(x)`, `significand`, `fma`, the trigonometric functions and whole powers are methods of the type.
6. *The tests.* `precisionTypes` and the backends' element types name `Twice64`; `within` stays, its reason restated; a testset of the standard tier holds the type's words to the proven networks', its bounds, and its special values to Float64's.
7. *The record.* The notes' §9, with the harnesses' sizes.
8. *A device.* Open, with W19. `Float64x2`'s arithmetic has no branch, and neither have `Twice64`'s sum and product (a selection); its quotient, reciprocal and root branch, which a device's kernels would replace by the same selection.

## 3. The target

The code is not long by copies. It is long because seven concepts have no home of their own, so that each place that needs one builds it again in its own shape. The target gives each a home, and makes the files and the include order follow the layers.

| concept | today | target |
|---|---|---|
| dense linear algebra | an interface that lacks four routines; a reference backend in production, with the one fast kernel of the extended type outside it; the dual solve outside it | the interface complete (§2.2); `linalg/subspace.jl` and `linalg/extended.jl` above it, the second holding the extended type, its supplier (§2.9) and its product; the dual solve calling it as any other code does |
| A's structure at a shift | eight builders, four assemblers of the bordered matrix | one provider with `structureAt`, `countAt`, `solveAt`; whole, by chunks, with a border and with a span as its methods; one driver for a check, one for a solve |
| directions taken out of an operator | three mechanisms with three ways back, a certificate at each level | one eliminated operator, one way back, one certificate |
| the setup of a solve | three structs and eleven to fourteen verbs that no file declares; five predicates on `SolveSetup` | the verbs declared in one file; `SolveSetup` as a point's setup and a memory across points |
| a constraint family | 22 callable structs, 36 kernels in three files | one data struct and one file a structure; a generic `combine!`; two bilinear kernels |
| a check by products | ten names, five loops, three bounds | Lanczos; one `SearchSpace`; one bound; `details.split` a documented struct |
| the dual solve's state | one struct of 45 fields, untyped tuples between its phases | the state in four structs; a typed factor, evaluation and kept certificate |

Sizes, from the readers' estimates: about 2 000 lines leave without any decision (of 44 343 and 6 122 since the round's last pull requests), and about as many again by the decisions of §5. The larger change is in what a reader has to hold: one definition of each concept, files of one subject, and an order to read them in.

What stays as it is, on purpose: the parts of a quadratic kept apart; the methods and their certificates; the four harnesses; the pure-Julia pipeline for BigFloat; the decisions inside each symmetric elimination; everything of §2.8.

## 4. The work, in order

The order puts first what cannot go wrong and what every later step stands on: the removals that are decided, so that nothing is moved that is about to go; moves; then repeats removed bit for bit, then the interface, then one concept at a time, and last what moves results and needs a measurement or a decision.
Every item is one pull request or less, run under the four harnesses (`bitIdentity.jl`, `ruleIdentity.jl`, `heldIdentity.jl`, `dualSolveMoves.jl`) and the debugging tier; an item marked *identical* must leave them identical, one marked *counts* may change the products or reformations that a result reports and nothing else, and one marked *moves* records the size of its moves in the notes' §9, as the certificates-to-rounding rule asks. After any change of a number the playground's `experiments/dualSolveProperties.jl` is run as well (Sean, 2026-12-27): CI does not run it, and it is what caught the kernel's loss where a large number takes many small corrections (§2.9). On 2026-12-27 it fails one of its 3286 tests on `main` (`ce535c5`) and on this branch alike, a polish that is to fail and converges (its line 619). The test was stale and the solve right (diagnosed that day, at Sean's word): a polish allowed no step and no restoration was to leave Max-Cut's locked moment above $10^{-6}$ after the fallback's tighter stages, and since the playground's `b46260c` (2026-12-24), where the wall model takes a second direction at a wall, those stages bring it to $`1.2\times 10^{-7}`$, which the instance's dense terms in BigFloat confirm to its digits; with that direction switched off the old $`1.6\times 10^{-6}`$ comes back. The test asks for $10^{-9}$ since the playground's `83d2587`.
Items are **RS1** to **RS37**, marked **Q** or **P** as the plan's are.

**Beside W25 to W27.** The next session's work (`plan.md`, §5.8 to §5.10) gives the solve a factored form of its own beside the families', and is to take the place of the common basis of a group's columns, of the refinement for terms that cancel within a block, and, with W26, of the refinement between groups. Its prototype is in scripts and touches no source (Sean, 2026-12-26). So this plan and that work meet in three places, and are kept apart in them:

- `solve/columnBasis.jl` and the first half of `solve/refinement.jl` (1 163 and about 700 lines) are moved with their files and not reworked: RS6's part in the columns' basis waits, and nothing here merges or tunes the refinement's loops (RS12's two callers there no longer wait: built with it on 2026-12-30, the basis's type and passes untouched).
- The provider of A's structure at a shift (RS16) is the place where a solve's factored form is built once it exists; its design waits for the prototype's report, and it is built before that session builds, so that the new form goes into one place and not eight.
- The cost that the session is to remove is level two's first (§2.1, 6). Until it does, the columns refined together (RS35; merged since, as #36) is the small change that returns most of it.

Stages 1 to 3 touch none of the three.

### Stage 0. Before the first change

The round's last alterations are merged (Quadratics' #33 to #35 and the playground's #38, 2026-12-26; #36 on 2026-12-27), and no branch of either repository is open against the files that stage 1 moves.

| item | what | ends when |
|---|---|---|
| **RS1** (**Q**, **P**) | The baseline. *Built* (2026-12-27): the profile of §2.1 as an experiment of the playground, `experiments/dualSolveProfile.jl`, on ten cases at the heads that the moves start from (the playground's `8e22221` on Quadratics' `102d901`; results `dualSolveProfile-8e22221-Q102d901.txt`; the playground's notes §6, "Where the time goes"). The two lifted cases are §2.1's, to the count of their columns and checks, and `lifted5` takes 21.3 s where it took 42.1 before #36; the sums, the cut and the knapsack are the campaign's instances where §2.1 has the tests', and two programs of `experiments/dependentConstraints.jl` are added (3.6 and 3.1 s at 12 variables, 54 and 66 % of them under `_extended`). `_jacobi!` is the innermost frame of the packages in 53 and 63 % of the samples of `sum21` and `sum81`, where $K$ is 13 and 24, and in 31 and 37 % of the two programs added: what RS31 holds for later is the largest single share of a direct solve. The compile time of a test file, for RS33: `test_columnBasis.jl` in the standard tier, the largest of it, alone on the machine at four threads, takes 2406 s for its 4791 tests, of which 2205 s, 92 of 100, are compilation and 66 s the collector's. *Left*: the four harnesses' reference files at those heads, which are recorded where the moves are made (a record is a file of the machine it was made on). | the numbers of §2.1 are reproduced from the repository |

### Stage 1. Removals, then moves (*identical*)

Built. The removals that were decided (RS34; §5, 10), on 2026-12-27, each a commit of its own with its tests, its lines of the manual and the notes' record of what it was: Quadratics' notes, §9, "The restructuring's removals". The moves (RS2) and the names (RS3), on 2026-12-28: the files of §2.5 split, the include order made the layers' order, `types.jl` made `types/`; the notes' §9, "The source in layers", has the files, what was not moved and why, and the 11 calls that still go up the layers.

### Stage 2. Nothing computed twice (*identical*, or *counts*)

Built on 2026-12-28 (the notes' §9, "Nothing computed twice"; the playground's notes for RS10): RS4, $`\tilde{\mathbf{S}}`$ decomposed once a count; the first half of RS5, the gradient that `certificates` forms kept and read by the dual solve; RS9, the labels as the pairs labelled `:rule` and `_couplingsAlone` by the constructor that shares structures; RS10, the margin's unit kept with its point. Left:

| item | what (the rows of §2.4) | bits |
|---|---|---|
| **RS5**, second half (**Q**, **P**) | `certificates` not run again at a point that has not changed: a stamp of (assembly, solves, magnitudes, the sources' changes, the check), and the parts that a check changes taken apart (row 3). Held: every way in which a slot changes must move the stamp, and a stale certificate is a wrong bound; what it saves is a part of the 7 and 10 % of `knap12`'s and `lifted3`'s samples that all of `certificates` took. | identical; counts |
| **RS6** (**Q**) | `_bracket` from the compression at hand; the equalities' Gram once (row 5). The groups' Gram matrix formed once in a plain solve waits for W27, which replaces the basis that forms it. | identical |
| **RS7** (**Q**, **P**) | A new source's coverage and host direction passed from `_seen` to `updateBarrier!`; the fresh sources' diagonal entries alone in `_sharesSettable` (row 7). A source is added a few dozen times a solve: last of the stage. | identical |
| **RS8** (**Q**) | Rule parts: `_ruleCompression`'s two keywords; the groups unstacked by a copy; `TwoPathDavidson`'s count handed on, and none when deflated; the guard at `_shiftSystems` (row 8; defect 1). | identical but a signed zero; counts |

### Stage 3. The interface completed

Built on 2026-12-28 (the notes' §9, "The interface completed, its first part"): of RS11, `hermitianPart` at its sites and `_onHost` for `Array(multiply(…))`; of RS14, `gramRange` and `hermitianPencil`, with the walls' and the barrier model's callers; of RS15, the eigenvalues alone where the vectors were discarded.
Built on 2026-12-30 (the notes' §8, "Triangular solves", and §9's record): RS12, `solveTriangular` on the four backends with every caller, those of the columns' basis included (Sean, 2026-12-29), and the inverse of a unit lower triangle as a routine of each backend, where a substitution on the identity would cost half as much again. Left:

| item | what | bits |
|---|---|---|
| **RS11**, the rest (**Q**) | `hermitianInertia` as `_factorLBLt(…).inertia` (one Rust export in four types goes: the bridge is rebuilt); `isPositiveDefinite` given the caller that does its work by hand (`_stiffNegative`, with the refinement's file); `multiply` for the plain products of the composition's count. | identical, but for faer's product in BLAS's place |
| **RS13** (**Q**) | `hermitianProduct`, with the device's rule for XᴴX inside it; the Gram sites, `_weightedGram`, `_wallParts`. | moves where the triangular product rounds otherwise |
| **RS14**, the rest (**Q**) | `orthonormalBasis` and `ritzPairs` public, every threshold an argument, with the dual solve's four sites (stage 5). | identical where the arguments reproduce each site |
| **RS15**, second half (**Q**) | The bisection of `_bisectedBound` replaced (row 13, its second half): with RS27, in stage 6, whose re-measurement of the split certificate it needs. | moves: the bound itself, within its allowance |

### Stage 4. One home for each concept

| item | what (the letters of §2.3) | bits |
|---|---|---|
| **RS16** (**Q**) | A: the provider of A's structure at a shift, its eight callers, one assembler of the bordered matrix, with the terms' magnitudes (§5, 3), a chunk's block of the arrow among its uses, the counts kept by shift (row 4 of §2.4). `ShiftInvertDavidson`'s site is left out (§5, 10). Designed with the prototype of W27 at hand (§5, 14). | identical; counts |
| **RS17** (**Q**) | B: `_onChunks!`; the composed solve and count as the provider's methods, a count taking the arrow alone and a solve asking for the chunks' solves and the border's system (row 21 of §2.4); `_borderColumns!` and `_shiftedSolve!` one function; one driver of a check. | identical; counts |
| **RS18** (**Q**) | H: the setups' verbs declared in `solve/setups.jl`; a slot's solve as "make the setup, solve with it, keep it", its end and `_directSolve!`'s one function; `_solutionCertificates` at the three sites; the direct refinement through the caller's setup (row 11). | identical; counts |
| **RS19** (**Q**) | D: the eliminated operator, one way back, one certificate and one builder of a result; the twins gone (row 6 of §2.4). Agreed by Sean on 2026-12-28 (§5, 18), to be built when it fits in. | identical solutions; counts |
| **RS20** (**Q**) | E, steps 1 and 2: a data struct and a file a structure, a generic `combine!`, one driver for the five operations. The aliases (`DiagonalFamily{T}`, `isa`) keep working. Agreed by Sean on 2026-12-28 (§5, 19), with the manual's examples of a structure that a user writes. **Built** (2026-12-29; the notes' §10, "A family's structure as data", and the manual's §6.8): the functions read off a family (`family.update!` and the like) keep working too, since callers hold them as values, and the one combine rule is the six rules' to the bit, so that the signed zero was not needed; of the five operations' drivers the part after the checks is shared, their checks differing in messages and order. | identical |
| **RS21** (**Q**) | I: one constructor, the shared "plan, then build" and merge by kind, the one walker of the energies; one conversion of a quadratic's element type, behind `Quadratic{T}(q)`. | identical |
| **RS22** (**Q**) | J and K: one port product, the kit's `_checkMethods!`, one driver for independent tasks. **Built** (2026-12-30; the notes' §9, "One port product, and the kit's shared check"): the first two. The one driver is not taken: the package's three (`_forEachChunk`, `_inRuns`, the passes' `_eachRun` and `_sumOfRuns`) each hold a contract the others lack, and what they would share is two lines. | identical |

**RS16, its first two steps built** (2026-12-28; the notes' §9, "The structure at a shift: one value, one provider"). Every site took the same three steps, `_shifted(systems, σ)` for the factorization and the compression, `_solvingSystem` for the bordered or coupled system, and then `_inertiaCount` and a closure over `_shiftedSolve!`: the closures `structureAt` and `solverAt` of `solve/direct/check.jl`, a chunk's part in `_borderedShift` (`solve/border.jl`), the whole quadratic's fall in `_wallShifted` (`solve/wall.jl`), `_packageSolve` (`rules/davidson.jl`) and a chunked setup (`solve/chunked.jl`). The first step is the struct for what those steps return, `_Structure` (the factor, the compression and the system), with `_structureAt(systems, σ[, workspace])`, `_structureOrNothing` at a rule block that may be singular there, and the count, the solve and the solve's element type as methods on it. The second is the provider above it, `_Shifts` (`solve/shifts.jl`): the wall's `_WallShifts` held the whole quadratic's systems or a plan's parts, with the whole's made at the first shift that cannot be composed, and `_borderedCheck` built the same by hand in closures; both read it from `_Shifts` now, and `_composedCount` is its count. The third is the assembly (2026-12-28; the notes' §9, "What a setup answers, the split solve in its layer, one loop over the chunks, one assembly of the bordered matrix"): `_borderedMatrix` for the whole quadratic's system, a chunk's and a border's, the border's small set by `_partition` among its loose coordinates, and the border equilibrated with its terms' magnitudes, its own and the chunks' (§2.6, defect 2; §5, 3). *Left*: `_definiteCheck` on the whole quadratic as the provider's case with no parts (RS17's "one driver of a check"), which is not taken: the two checks share their search and their ladder already, the whole quadratic's has cases around them that the bordered one has not (the trivial structures, a plain bisection where no count factors, A = 0), and the order in which the random start is drawn, on which the bits depend, has to stay; `_directSetup` (`solve/direct/solve.jl`), whose status counts reuse the partition at 0, a matter of form; `_shiftSystems` (`rules/shiftInvert.jl`, left out: §5, 10); the extended type's second formation (`_formedAgain`) and a chunk's block of the arrow (`_arrowBlock`), which put together what is formed already and are not assemblies of the same kind; and the counts kept by shift (row 4 of §2.4), which waited for the span's counts to be rewritten (RS31, the same lines; its counts by inertia are built, §5, 4) and are to be tried next (Sean, 2026-12-28, who agreed to what is left here and wants this one tested). What stays apart: the eliminations themselves (`_composedSolve!` beside `_shiftedSolve!`), and each site's workspaces, which a kept setup's solves own.

**RS18, and the first piece of RS17, built** (2026-12-28; the same record of the notes). Of RS18: the setups' verbs declared in `solve/setups.jl`; a slot's direct solve of given columns as `_splitSolveCertified!` in the solve's layer, with `_solutionCertificates`, so that `_slotSolve!` is the choice of a solve. Not taken: its end and `_directSolve!`'s as one function, which differ by design in what follows the solve, in the status and in what is projected (the notes have each); `_solutionCertificates` at the walls' two sites, whose scale is 1 and whose errors go on to the refinement; and the direct refinement through the caller's setup (row 11), which is rare, runs on the host beside a setup that may be on a device, and would move the last bits by the norm bound that scales its residuals. Of RS17: `_onChunks!`, at the four solves through a plan's chunks. *Left of RS17* (agreed by Sean on 2026-12-28, who wants the first tested eventually): a count through a composition that takes the arrow alone (row 21), which wants a measurement of what the dual solves spend there before it is built, since it changes which counts are left open; `_borderColumns!` stays beside `_shiftedSolve!`, the count's reading of the pieces being the one difference, for which the solve would take a hook.

### Stage 5. The dual solve on the interface (**P**; *moves*, measured by `dualSolveMoves.jl`)

| item | what | bits |
|---|---|---|
| **RS23** (**P**) | `_orthonormalSpan`, `_gramRoot`, `_onSources` and `_restrictedPencil` on `linalg/subspace.jl`; `_selfAdjoint` on `hermitianPart`; `_onDevice` on Quadratics' own. | moves within rounding |
| **RS24** (**Q**, **P**) | The families' operations over every family at once, stacked by Quadratics, which knows the layout (`errors!`, `errorsAlong!`, `pairings!`, `gradientNorms!` without `f`): the dual solve's six loops go, and `regularProduct!` projects on the device (row 20 of §2.4). *Quadratics' part built* (2026-12-30; the notes' §10, "Every family at once"): the four operations without `f`, each family's rows its own call's to the bit. With them, of RS25: the public `withFields` (the notes' §9, "For a dual program"). Left: the dual solve's six loops onto them, and `regularProduct!` on the device, in subSetSum-playground's pull request. | identical values; fewer transfers |
| **RS25** (**P**) | `DualState` (45 fields) in four structs; the factor, a slot's evaluation and the kept certificate typed; a public `withFields` for `_methodFor` and `_freshMethod`; a verdict returned where an `ArgumentError` is caught. | identical |
| **RS26** (**P**) | The cone's solvers behind one interface (§5, 8), their dense steps through the interface, the polish's fall from the span's step to conjugate gradients (`_polishStep`) a case of it. (The wall preconditioner's decomposition is built: §5, 9.) | moves within rounding |

### Stage 6. The checks by products, re-measured once (**Q**; *moves*)

| item | what | bits |
|---|---|---|
| **RS27** | G: `_schurBound` for the split and the oblique bound (identical), then the bisection replaced (row 13, its second half). Measured on 2026-12-28, with the eigenvalues alone already taken (stage 3): the bisection is 0.26 of the 1.01 s of `sum21` by products and 0.14 of the 1.16 s of `cut32`, in 161 and 124 bounds, all of them `_splitBound`'s, of 56 and 60 evaluations in the median (74 at the most) at 19 to 30 µs each; the clusters have up to 20 and 30 Ritz values (20 in 96 of `sum21`'s bounds, 8 in 75 of `cut32`'s), so no closed form of a small order serves. The margin is concave and decreasing below γ, so a secant step with the Illinois rule between a point that is met and one that is not would take about ten evaluations to the bound's allowance and still return a point that is met; one generalized eigenvalue of order 2k would lose the small Ritz values' digits beside a large γ, and serves as a first guess at the most. | the second step moves brackets within the split's resolution |
| **RS28** | F: `SearchSpace` for `_carryStages` and the Davidson loops, H formed whole (identical), then grown. | the growth moves rounding |
| **RS29** | C, the rest: `_orthonormalColumns` and `_orthonormalize` on `orthonormalBasis` with `finiteOnly`, in this round only (§5, 5); `details.split` a documented struct. | moves the split's rounding |

The three share one re-measurement of the split certificate (the notes' tables of §7 and the playground's T2 to T6).

### Stage 7. Twice the working precision as a tier (**Q**, **P**; with W19)

RS30 depends on stage 1 alone, RS36 and RS37 on RS30, and RS35 on nothing here: with Sean's direction for the supplier (§2.9) the stage can follow stage 2, ahead of the concepts, since it is where the measured time is.

| item | what | bits |
|---|---|---|
| **RS30** | `linalg/extended.jl`: the helpers that the wall, the columns' basis, the refinement, the border's count and the slots share (W22's item that waits on W19), with the product in twice the precision and its panels (from `solve/bordered.jl`) and the formation's units; the reference backend described for what it does, and a counter of the silent falls to it. After it the supplier is named in one file. | identical |
| **RS31** | S̃'s eigenproblem by another method (row 14): an inertia count by LBLᴴ where no probe reads vectors, a faster eigen-solver where one does, the count's allowance shown to cover it. *Its first part built* (2026-12-28; §5, 4; the notes' §6, "The span's counts by inertia"): a count's three numbers are inertias, and the rotations run once a count that a search reads. *Its second part built* (2026-12-29; the notes' §6, "The readings from below"): the two eigenpairs that a search reads come from the working precision's vectors with one step of inverse iteration in the extended type, and from the rotations where those do not stand. Left: the rotations started from the precision below, which then serve the span's inverse alone, held. W19's double-word products land in RS30's file. | the counts: identical; the rest would move Double64 results |
| **RS35** | A slot's further columns refined together, as #34's prototype has them (row 23 of §2.4): by its author's pull request, or from it (§5, 15). **Built** by that pull request, #36 (`ce535c5`). | the same digits (its author's measurement: within $1.6\varepsilon$ of the columns refined alone; eight of `heldIdentity`'s results moved) |
| **RS36** | The reference backend's product of a matrix in the working precision with one in the extended type through the kernel (row 22 of §2.4), its adjoint and complex forms with it, on the kernel whose sums keep a third word (§2.9, *What these checks do not show*), its error terms as they are written. The real matrix product is **built** by #36; left are a product with a vector, the complex forms, an adjoint factor without a copy, and the profile taken again to say what the walled checks still spend in the loop. | moves the extended type's results in their last bits; counts only within the method's resolution (§5, 16) |
| **RS37** (**Q**, **P**) | MultiFloats' `Float64x2` in `Double64`'s place (§2.9): the units of the certified counts from its bounds, the kernel on its limbs (the version with the third word, its operations in their order), the infinities guarded, the public name (§5, 17), the tests' types, the documents; the playground's count under the margin and the experiments' environment after it. **Built** (2026-12-28; the notes' §8, "The extended type's arithmetic"): as planned but for the infinities, which the type `Twice64` keeps by itself (§2.9, 3). | moves what passes through the extended type; the sizes in the notes' §9 |

### Stage 8. Measured, and each a decision

| item | what | by |
|---|---|---|
| **RS32** (**Q**) | E, step 3: the two bilinear kernels, complex-valued, `pairings!` and `errorsAlong!` merged in them; `_imaginaryPairings` goes. Moves the families' results within rounding. | decided (§5, 2): after the restructuring |
| **RS33** (**Q**) | Rows 15 to 19 of §2.4, one at a time: the restricted operator; `spectrumBounds` by one product and then by chunks; equality groups skipped in the operations (decided, on its test); the type parameters. | §5, 7, 11, 12 |

## 5. Decisions for Sean

Each changes what the code promises, or reverses something recorded. The first is needed before stage 1, and with it whichever removals of 10 stage 1 is to start with; 14 before stage 4; no other before stage 3.
Those marked **Decided** are Sean's of 2026-12-26, in conversation. The plan was read again that day against the merged heads (§1): 3, 8 and 10 are restated for what the round's last pull requests changed, and 14 to 17 are new.

1. **The layout.** The splits of §2.5 and the layers' include order; and whether `types.jl` stays one file of 3 300 lines or becomes `types/` with a file a layer (the convention "every struct in one place" holds either way). **Decided**: the splits as listed, their names provisional, to be looked at again once the restructured code has been read through; `types/`, a directory.
2. **New public names.** In `linalg/`: `hermitianPart`, `hermitianProduct`, `solveTriangular`, `columnQR`, `gramRange`, `hermitianPencil`, `orthonormalBasis`. For the dual solve: `withFields` on a method, and the families' operations over every family at once. In the families: one complex-valued pairing kernel in place of real `pairings!` and `errorsAlong!` as separate protocols (RS32), which changes what a caller's own family may supply. **Decided**: all three groups, `columnQR` once something moves onto it; `pairings!` and `errorsAlong!` are to be merged, after the restructuring is done. **Built** (2026-12-30; the notes' §8, "The Cholesky factor and a QR factorization"): `columnQR`, which the merged solve's port moves onto, with `factorCholesky`, a name that this list did not have and that the same port needs (the factor returned, and no exception for a matrix that is not positive definite).
3. **The border's equilibration.** With the terms' magnitudes, as `_borderedSystem` has them, or without, as `_borderSystem` does today (defect 2): one of the two when RS16 merges the assemblies. (Since #34 no count depends on the choice, only the border's solves: §2.6.) **Decided**: with the magnitudes. What they are (`_coreMagnitudes`, `_equilibration`): a core row whose terms cancelled to exactly zero, an equality's column over eliminated coordinates of both signs, is scaled by the size of the terms that cancelled, which is the size of its formation's rounding, where without them it takes its scale from the row's other entries. The scales are powers of two and add no rounding of their own, and nothing changes where no row of the core is zero. For the border the magnitudes are of its own terms, the chunks' that are taken off among them.
4. **S̃'s eigenproblem.** Extended precision stays, as decided on 2026-12-21. The question is the method in it: cyclic Jacobi (relative accuracy on graded matrices; the slowest), a tridiagonal QL, or an LBLᴴ count where only the inertia is read. It belongs with W19, which moves the same quantities' formation to the device. **Decided**: Jacobi stays for the time being, the method being sure. Extended precision is to leave wherever it can (W19) and to stay for small systems and for the checks. RS4 stands, being the same method and the same values; RS31's change of method is held, to be revisited later, with its measurements (§2.1; §2.4, row 14) kept for then. **Revisited on 2026-12-28** (Sean, on the fan-out study's measurements): the counts go by inertia, which is built (RS31's first part; the three counts equal on the 21 164 matrices of six dual solves, right on 2604 made to decide it where the rotations were wrong twice, and every solve the same). Jacobi stays for what reads eigenvalues, the two readings of a search and the span's inverse; whether the readings can take their vectors from the working precision is studied next, and the rotations started from the precision below wait for that answer.
5. **One re-measurement of the split certificate.** Stage 6 moves its rounding three times over (the pencil, the grown projection, the orthonormalization declined on 2026-12-12). Taken together they cost one round of the notes' and the playground's measurements; declined, RS27's and RS28's first halves still stand, bit for bit. **Held** (2026-12-27): taken up again once the first streamlining is done.
6. **The caller's deflation** in conjugate gradients (about 250 lines, a keyword through five entry points): retired once the iterative runs eliminate the span, as W22 holds it, or folded into the one loop as a hook. **Decided** (2026-12-27): left alone, as likely useful.
7. **The restricted quadratic as an operator** for conjugate gradients, the explicit form kept for what reads parts. It reverses "Why the restricted quadratic stays"; the measurement is one shape (§2.4, row 15) and wants the notes' held instances. **Held** (2026-12-27): taken up again once the first streamlining is done.
8. **The cone's solvers in the dual solve.** Three stay behind one interface (a dense step for the inner solve, the span's for the outer, conjugate gradients for the restoration), or `coneCG` leaves the outer step's options. Since #38 the polish falls to conjugate gradients where the span's step shows no decrease (`_polishStep`), so the solver stays whatever is decided; what is left to decide is whether `method = :cg` stays an option that a caller sets. **Decided** (2026-12-27): the three stay for now.
9. **The wall preconditioner's singular values** (`_faceRows`): LAPACK's in the dual solve as now, a routine of the interface, or the eigenvalues of 𝒱𝒱ᵀ where its conditioning allows. **Held** (2026-12-27), then **decided** (2026-12-29): a routine of the interface, through faer. **Built** (2026-12-30; the notes' §8, "Singular values"): `singularDecomposition` and `singularValues` on the four backends, with the dual solve's three callers (subSetSum-playground's notes, §6); LAPACK's fall to its QR iteration, written in the dual solve since 2026-12-23, is in LAPACK's backend, and the forms it was found on are among the backends' tests.
10. **Removals**, each by its own word: the barrier model's packs with `crossPairings!` (pinned as open on 2026-12-21); the host memory outside the sources' span; `ShiftInvertDavidson` (and with it the hardest part of RS16; **decided**: it stays, a candidate to prune, its value not known before the photonic programs: it takes RS8's guard, and its site is left out of RS16); `filteredCertificate`; `TwoPathDavidson`'s paths `:blockwise` and `:both`; `traceInner` out of `_hMul!`; `stores = 0`; the three fields of `DualCertificates` that no program reads; `choleskySolve`, public and without a caller, the one site that did its work by hand gone with #34. These are what stage 1 starts with (RS34): each that is decided goes before the moves. (No internal function is without a caller: the extraction's one candidate, `_placeCoupling`, is passed as a value.) **Decided** (2026-12-27), each by its word. Removed: the host memory outside the sources' span, and `filteredCertificate`. `traceInner` stays, without the two arguments that it passed through `_hMul!`. The three fields of `DualCertificates` are made on request. Kept: `TwoPathDavidson`'s two paths, a possible use for photonics, and `choleskySolve`, a model for comparison, on the backends (it is a routine of each already, and has a caller since #34: §2.7). Left for now: the packs with `crossPairings!`, and stores and folds. The four changes are built (RS34, stage 1).
11. **Equality groups skipped in the operations** (their cores are zero): reverses a choice of the notes' §2, changes signed zeros and how non-finite entries spread; it matters for level two, whose identities are equalities. **Decided**: skipped, once a test confirms it (the harnesses identical but for signed zeros, and the lifted instances' time).
12. **`Quadratic`'s type parameters**, ten to about five, after the compile time of the two rule parameters is measured. **Held** (2026-12-27): taken up again once the first streamlining is done.
13. **The conformance kit**: a submodule; and the rule itself always among its routes (defect 3), which adds a solve and may raise a recorded maximum. **Held** (2026-12-27): taken up again once the first streamlining is done.
14. **The order beside W25 to W27** (§4, *Beside W25 to W27*). The prototype of the families' factored forms is in scripts and touches no source. Either this plan starts without waiting: stages 1 to 3 touch nothing that it replaces, the columns' basis and the refinement are moved and not reworked, and RS16 is designed with the prototype's report at hand and built before that session builds, so that the new form goes into one place. Or the session builds first, into the eight sites as they are, and RS16 follows it. **Decided** by its start (2026-12-27): this plan runs without waiting, on the terms of the first alternative. **Confirmed** (2026-12-27, once the form's first step was built, inside `solve/columnBasis.jl`): stages 1 to 3 and RS16 come before the form's next steps, the solve's speed being in no hurry beyond what the tests cost.
15. **The columns refined together** (RS35; §2.1, 6). A level-two solve of 30 variables takes four times as long since #34 (over the pull request's own 108 solves of dependent constraints, twice as long), and its author has the change that returns most of that, with the same digits, held back so that the merged code is the tested code. Taken now, by that pull request, since level two is where the next round works; or left, since W26 and W27 are to take the refinement's place. **Decided** (2026-12-27): agreed to, with the expectation that the new solve arrives before this plan reaches it; nothing is built for it meanwhile. It arrived that day by its author's pull request (#36, `ce535c5`).
16. **The kernel for the extended type's products** (RS36). It moves that type's results in their last bits, and with MultiFloats it is written again on other words: before the switch, on Double64, for what it returns at once; or with the switch, once. **Decided** (2026-12-27): with the switch, after sanity checks that the precision is not mangled. Those are made (§2.9): the arithmetic holds, and the kernel's words are the same under either supplier, so that building it earlier would cost no second writing. (#36 has put the kernel behind the reference backend's real matrix products meanwhile, on Double64's words: the switch changes its two reads and its write, and did, 2026-12-28.)
17. **The extended type's name** (RS37; §2.9, 4). `Double64` is public and the playground asks for it by name. `Float64x2` public in its place; or a name of the package's own for twice the working precision of a type, so that no caller names the supplier. And whether DoubleFloats stays among the tests' dependencies for a time, as a second reference beside BigFloat. **Decided** (2026-12-27): a name of the package's own. **Built** (2026-12-28): `Twice64` for the type, and `extendedType(T)` for twice the precision of any element type; DoubleFloats is no dependency, of the package or of its tests.
18. **The solves by products with one certificate** (RS19). Equalities, the wall's span and stiff columns are one mechanism with three ways back written by hand and a certificate of the true error at each of up to four levels; one eliminated operator with one way back and the certificate taken once, outermost, takes about 300 lines and one to three products a column off every held solve. The solutions stay; the counts of products change. **Decided** (2026-12-28): go ahead, whenever it fits in. The caller's deflation stays (6).
19. **The families as data** (RS20). `ConstraintFamily` has nine type parameters, and 22 callable structs hold the families' data, each family's twice; steps 1 and 2 make the public type one of two parameters, with the aliases and the constructor that takes a caller's own functions kept. **Decided** (2026-12-28): go ahead. The package holds the structures it has; a user who wants another writes it, through that constructor, and what the package owes for it is good examples of how one is written: the manual gets a structure written out from a caller's functions, run with its other examples (`test_manual.jl`). Step 3, the complex pairing kernel, stays for after the restructuring. **Built** (2026-12-29): steps 1 and 2, with the manual's §6.8, "A structure of your own". The functions read off a family (`family.update!` and its like) **stay** (Sean, 2026-12-30): at the least a pattern to cut one's own structure from.
20. **What stage 4 leaves** (the notes' §9, "What a setup answers, …", *Left*). **Agreed** (2026-12-28): the two definite checks keep their own drivers, the slot's solve of columns and the direct solve keep their own ends, the direct refinement stays as it is, and `_borderColumns!` stays beside `_shiftedSolve!`. The count through a border by the arrow alone and the counts kept by shift are to be tested: each is built as a measurement first (what the dual solves spend there, and which counts it leaves open), the counts by shift next, the span's counts being by inertia now.

## 6. What ends it

- Stages 1 and 2 and every item marked *identical* leave the four harnesses identical; every item marked *moves* has its moves, with their sizes, in the notes' §9, and leaves `experiments/dualSolveProperties.jl` passing what it passed before.
- The extraction (`docs/codeGraph.jl`) finds no factorization, eigendecomposition or triangular solve of `LinearAlgebra` called outside `linalg/`, the conformance kit and the tests, in either repository.
- Each concept of §3 has one definition: the extraction's counts of builders, bounds, kernels and ways back are one where they are eight, three, 36 and three.
- The extended type's supplier is named in one source file of Quadratics, and in none of the playground's.
- No source file but the types' holds more than one subject of §2.5, and none calls up the layers.
- The profile of §2.1, run again from the repository, shows what each stage bought, level two among its cases.
- `computationalTree.md` is drawn again from the new extraction, and becomes the students' artifact.
