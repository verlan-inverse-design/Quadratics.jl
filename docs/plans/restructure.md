# Simplifying and restructuring the code base: the audit of 2026-12-25 and its plan

*The second audit under W22 of `plan.md`, of Quadratics at `90919c6` (`claude/extended-tier-fixes`) and subSetSum-playground at `76829f6` (`claude/polish-restored`).
The map it was read from is `computationalTree.md`; this file holds what the map shows (§2) and what to do about it (§3 to §6).
Items are marked **Q** and **P** as the plan's are, and numbered **RS1** to **RS34**; once one is built, its decisions go to its repository's notes and it leaves this file.
"The notes" are Quadratics' `docs/developer-notes.md`; a path without a repository is under Quadratics' `src/`.*

## 0. In short

- **What was done.** Both `src` trees were read whole, with what W22's first audit left unread; a call graph was extracted (`docs/codeGraph.jl`); the dual solve was profiled. Nothing in either `src` was changed.
- **The structure** (§2.3, §2.5, §3). Exact copies are few. The code is long because seven concepts have no home of their own: A's structure at a shift (eight builders), directions taken out of an operator (three mechanisms, three ways back), a small subspace's basis and its projected problem (about twenty functions), a solve's setup (an interface that no file declares), a family's kernels (22 structs and 36 kernels in three files), the checks by products (ten names for five loops, three bounds for one pencil), and the dual solve's state (44 fields). A home for each removes about 2 000 lines with no decision and about as many with the decisions of §5; a dozen files that hold several subjects split by moves alone.
- **Linear algebra outside the backends** (§2.2). The dual solve calls none of the interface: its 129 dense calls are `LinearAlgebra`'s, on host copies in Float64. Quadratics has about fifty sites of its own, and writes a symmetrization out 55 times. The interface lacks what these need: a Hermitian product, a triangular solve, a tall QR, and above them a Hermitian pencil and an orthonormal basis.
- **Where the time goes** (§2.1, measured). At subset-sum sizes a direct dual solve spends 64 to 91 % of its time, on the sum and cut instances, in the extended-precision algebra of the walled checks, which runs in the pure-Julia "reference" backend: S̃ diagonalized by Jacobi twice a count, and products by a triple loop. The factorizations and products of the working precision are under 13 %. By products the same solves are faster, and a third of them is one bisection that asks for eigenvectors it does not read.
- **Work done twice** (§2.4). Twelve repeats go bit for bit, the first of them worth up to a fifth of a direct solve; eight more move results within rounding and want a measurement each.
- **The order** (§4). Moves; repeats; the interface; one concept at a time; the dual solve onto the interface; then what moves results. It starts once the round's last alterations are merged, since the moves conflict with any open branch.
- **For Sean** (§5). Thirteen decisions: the layout before stage 1, and no other before stage 3. Six were made on 2026-12-26 and are recorded there.

## 1. What was read and measured, and how sure each statement is

**Read.** Both `src` trees whole, at Quadratics `90919c6` (`claude/extended-tier-fixes`) and the playground's `76829f6` (`claude/polish-restored`): the dual solve by the session that wrote this, Quadratics by nine readers, one for each subsystem (the direct solve; the methods by products; the Lagrangian's slots; the columns' basis, block plans, the wall's span and the refinement; the quadratic and placement; the backends and the pointwise part; the families and the barrier model; the rule parts' core; the rule solvers and the certificates by products). Each reader had the mechanical extraction of `docs/codeGraph.jl` (2 279 methods, their calls by name, their uses of `LinearAlgebra`) and reported with files and lines.
This covers what W22's audit of 2026-12-21 lists as not read (placement, the pointwise part, `quadratic.jl`, `blocks.jl`, `src/linalg/`, `src/rules/`, the families' bodies, the barrier model, the dual solve's loops). The tests' bodies and the experiments were scanned for the names they call, not read.

**Measured.** A sampling profile of the dual solve on eight cases (§2.1); the routines' calls counted on one; short timings by the readers, each named where it is used. One machine, four cores, no GPU; a ratio is good to 20 or 30 %.

**Not done.** Nothing in either `src` was changed. No test tier and no harness was run: every "bit for bit" below is a reading, to be held by the four harnesses when the change is made, as W22's were.

**Marks.** [V] verified by reading the code; [M] measured here; [I] inferred, to be checked. A finding without a mark in a table carries its section's.

## 2. Findings

### 2.1 Where the time goes

`solveDual!` at its defaults (ε_gap = 10⁻⁷, ε_feas = 10⁻¹⁰, the feasibility phase and all) was profiled on eight cases, built as the playground's tests build them, the exact enumeration left out where 2ⁿ points are too many: subset sum at level zero (`sum21`, `sum81`: s = 1, v = n/2), a maximum cut (`cut32`), a knapsack (`knap12`), and level two of subset sum (`lifted3`, `lifted5`: 12 and 30 variables), by the direct methods, and two of them by products (`ConjugateGradient` with `SplitLanczos`, carried).
Four Julia threads and four BLAS threads, as the tests run; Julia 1.13.5, faer built; a second, compiled solve timed, then sampled every 0.5 ms; shares are of the samples that hold a frame of either package. [M]

| case | n | K | seconds | columns solved | checks | ledger: checks | ledger: solves | under `_extended` |
|---|---|---|---|---|---|---|---|---|
| `sum21` | 21 | 12 | 2.59 | 5 388 | 113 | 84 % | 11 % | 86 % |
| `sum81` | 81 | 17 | 10.6 | 19 294 | 165 | 79 % | 15 % | 91 % |
| `cut32` | 32 | 6 | 1.42 | 3 622 | 140 | 61 % | 30 % | 64 % |
| `lifted5` | 30 | 6 | 10.2 | 106 568 | 140 | 45 % | 31 % | 56 % |
| `knap12` | 12 | 2 | 0.48 | 3 057 | 126 | 25 % | 42 % | 27 % |
| `lifted3` | 12 | 2 | 0.74 | 10 660 | 75 | 19 % | 44 % | 24 % |
| `sum21` by products | 21 | 12 | 0.61 | 5 080 | 97 | 54 % | 15 % | – |
| `cut32` by products | 32 | 6 | 1.19 | 3 611 | 134 | 64 % | 16 % | – |

The ledger's shares are its seconds by kind over the solve's; "under `_extended`" is the share of samples below `_extended` (`solve/refinement.jl`), the work of twice the working precision on the host.

**1. A direct dual solve at these sizes is its definite checks, and a walled check is algebra in Double64.**
The 5 000 to 100 000 columns solved are 11 to 44 % of the time. The rest is `definiteCheck!` → `_wallCheck` → `_wallCount`, which at each count of its search forms Ṽ, AṼ, S̃ and r in Double64 on the host and diagonalizes S̃, in the pure-Julia backend:

| share of samples, exclusive | `sum21` | `sum81` | `cut32` | `lifted5` | `knap12` | `lifted3` |
|---|---|---|---|---|---|---|
| `_jacobi!` (`linalg/julia.jl`): S̃'s eigenproblem | 51 | 34 | 9 | 14 | under 2 | 4 |
| `multiply!` (`linalg/julia.jl`): the triple loop | 19 | 39 | 44 | 26 | 13 | 10 |
| `_wallParts`' own, `_substitute!`, `_termsRounding` | 12 | 14 | 3 | 9 | 6 | under 2 |
| faer, every routine | 1.5 | 0.5 | 6.6 | 10 | 7.8 | 13 |
| LAPACK and BLAS, called directly | 1.1 | 1.3 | 2.4 | 4.2 | 4.8 | 4.2 |
| Julia's dispatch and type machinery (`gf.c`, `jltypes.c`, `subtype.c`, …) | 5 | 3 | 13 | 7 | 29 | 22 |
| the collector | 2 | 1 | 3 | 6 | 9 | 11 |

Inside a count (inclusive, `sum21` and `sum81`): the two projections off [F Z] in Double64 (`_ontoEqualities!`, 25 and 40 %), `hermitianEigenvalues` of S̃ (33 and 22 %), then `hermitianEigen` of the same S̃ in `_wallReadings` (18 and 12 %), and `_wallRefined`'s rounds around them (41 and 45 %). On `cut32`, whose objective is a dense factor, A·Ṽ in Double64 is 37 %.
One count costs what it costs whatever n is in its eigenproblem (K × K), and grows with n in its products, which run on the host in a triple loop whatever the device: this is what W19 moves, and what the checks of a larger program would pay first.

**2. The structured work of the working precision is small.** The LBLᴴ counts, the LU solves and every product through faer are 0.5 to 13 % of the samples. The direct methods' structure is not where the time is.

**3. By products the same solves take 0.61 s for 2.59 (`sum21`) and 1.19 for 1.42 (`cut32`),** with no extended precision. There `hermitianEigen` on faer is 43 and 46 % of the samples, and 37 and 29 % are `_bisectedBound` alone: the split certificate's bound, a small eigendecomposition with vectors at every bisection step, the vectors unused (§2.4, row 13).

**4. The dual solve's own dense algebra is small when the machine is quiet:** `newtonUnderlying` with `coneSpan` 2 to 12 %, `_restrictedPencil` 1 to 4 %, `_svd` under 1 % (51 calls and 0.06 s in `sum81`).
Under load it is not. With one other process busy on the four cores, `lifted3`, `knap12` and `sum81` took 1.31, 0.87 and 15.5 s on four BLAS threads and 0.59, 0.42 and 8.8 s on one, which are their times on a quiet machine: OpenBLAS's threads wait for the busy core at each of these small calls (`sum81`'s 51 singular value decompositions took 3.2 s for 0.06). The first profile of this audit, taken while its readers were running, showed `_svd` at 35 % of `sum81` and the columns' basis's triangular solves at 54 % of `lifted3` for that reason; every figure above is from a quiet machine. faer's routines are called sequentially and are not exposed to this.

**5. On the small programs a fifth to a third of the time is dispatch and allocation.** `knap12` and `lifted3` spend 29 and 22 % of their samples in Julia's run-time dispatch and type machinery and 9 and 11 % in the collector (`lifted5` allocates 4.8 GB in one solve). The innermost frames of ours there are `_equalityMeasure`, `_sumVectors!` and `_fillGroup!` (a weighted sum over `Vector{Quadratic}`, an abstract element type), `adapt_structure`, `_residualBounds`, `_wallSetup` and `_compress`: the abstract fields and untyped tuples of §2.5. Which of them matter is for a second profile, by allocation. [M for the shares; I for the cause]

**What the levers of §2.4 were seen to give.** With every routine of the interface wrapped and counted on `sum21`: 4 185 calls of `hermitianEigenvalues` in Double64 (1.11 s), 2 054 of `hermitianEigen` (0.61 s) and 28 743 of the reference `multiply!` (0.77 s), against 52 243 of faer's `multiply!` (0.24 s) and 2 513 LBLᴴ factorizations (0.05 s), in a solve of 2.7 s. One decomposition a count (row 1) removes up to half of the first figure, bit for bit. With the Jacobi routine overridden by a tridiagonal QL in Double64 the same solve took 1.6 s for 2.6, its final record the same to every printed digit (row 14; one program, the harnesses not run). [M, by the backends' reader]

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

What this costs is not time on a quiet machine (1 to 5 % of a solve, §2.1). It is that the state's own algebra is Float64 on the host whatever the Lagrangian's type and device; that OpenBLAS's threads steer it, and stall it under load (§2.1, 4), where the package's default runs faer; and that a backend's failure (LAPACK's divide and conquer on the lock-in's matrices) is caught in the application.

**(b) Quadratics' own sites.**

| where | what | interface routine |
|---|---|---|
| `solve/columnBasis.jl` 575, 687–693 (`_takeApart`, `coefficients`) | triangular solves by `LowerTriangular \`, at every solve of a held basis | `solveTriangular` (missing) |
| `solve/direct.jl` 1351 `_scaledCondition`; `linalg/backends.jl` 570 `_unitLowerInverse` (`LAPACK.trtri!` whatever the backend) | a triangular inverse | `solveTriangular` |
| `linalg/backends.jl` 779 `_blockedElimination` | `_factorLBLt(LapackBackend(), …; rook = true)` whatever the backend, from order 48 | faer's rook pivoting; the notes record the choice |
| `solve/direct.jl` 1266 `_columnQR` | two passes of Gram–Schmidt, column by column | `columnQR` (missing; the notes give the reason for a QR, not for this one) |
| `blockPlan.jl` 903–910 `_withinRounding` | `cholesky(Hermitian(…))`, `inv`, `opnorm` | `choleskySolve`, `hermitianEigenvalues` |
| `solve/refinement.jl` 277 `_stiffNegative` | `isposdef(Hermitian(…))` | `isPositiveDefinite`, which exists and has no caller |
| `solve/iterative.jl` 1232, 1263, 1307, 1321, 1332; `refinement.jl` 475 | `inv(…)`, `E \ …`, the same E factored again at each sweep | `factorLU` once, `solveLU` |
| `quadratic.jl` 1094 `_factorBounds`, 2487–2495 `_balanceByCore!`; `solve/restricted.jl` 404–418 | `X' * J * X`, `V * Diagonal * V'` by plain `*` | `multiply` |
| `solve/wall.jl` 240, 261, 270, 744, 859, 1367 | products in Double64 by plain `*` | `multiply` (`hermitianProduct` for Ṽᴴ(AṼ)) |
| `qcqp/walls.jl` 475–500 `_ritzPencil`; `wallComplement.jl` 259–275 `_spanBlocks` | a Hermitian pencil by G^(−1/2), written out | `hermitianPencil` (missing) |
| `splitCertificate.jl` 779–782 `_bisectedBound` (up to about 400 times a bound); `rules/davidson.jl` 216 | `hermitianEigen(…)[1]`, the vectors thrown away | `hermitianEigenvalues` |
| about twenty sites (`walls.jl` 467–469, 531; `splitCertificate.jl` 550, 556, 635; `columnBasis.jl` 185, 577; `iterative.jl` 991, 1064; `direct.jl` 1220, 1358; `helpers.jl` 399, 457; `bordered.jl` 90–118 `_weightedGram`, at each count; …) | XᴴX, UᴴWU, VᴴAV formed in full by a general product, then symmetrized | `hermitianProduct` (missing) |
| about 55 sites, and 7 in the dual solve | `(H + H') / 2` | one helper, `hermitianPart` |
| `rules/reference.jl` 114, 258, 307, 339 | products of the reference rules by plain `*` | `multiply` |
| `rules/conformance.jl` (72 uses) | the kit's dense references | none: independence is the point. Its `opnorm` in Double64 rests on a package that `Project.toml` does not list. |

**(c) The reference backend in production.** `JuliaBackend` is described as "an independent reference for testing, written for clarity over speed" and is what every walled solve and count runs its Double64 work in: triple-loop products, substitution, and a cyclic Jacobi eigendecomposition of S̃ at each count. It is the first cost of a direct dual solve at small n (§2.1). `linearAlgebraBackend` also returns it, silently, for any mixture of element types and for a view with an index vector; no machine-float product of the profiled solve took that path.

**What the interface lacks.** Callers write these out because there is nothing to call. faer 0.24.4 has the first three; a prototype bridge was timed by the backends' reader (Float64, one thread). [M]

| routine | proposed signature | carries | measured |
|---|---|---|---|
| Hermitian part | `hermitianPart(H)` | 62 sites; bit for bit | – |
| Hermitian product | `hermitianProduct(A, B)`, `hermitianProduct!(C, A, B)`: AᴴB known to be Hermitian, the lower triangle formed and mirrored; the device's rule for XᴴX (`_apartFrom`) inside it | the twenty Gram sites, `_weightedGram`, Ṽᴴ(AṼ) | 40 → 30 ms at n = 10⁵, p = 100; nothing for p ≤ 10. The case is one place, not speed, except for wide groups. |
| triangular solve | `solveTriangular(L, B; upper = false, unit = false)` | `columnBasis.jl`, `_scaledCondition`, `_unitLowerInverse`, `coneSpan.jl` | against `solveLU`: 1.0 → 0.2 µs at order 10, 20 → 2.7 µs at 50 |
| tall QR | `columnQR(A)` → thin Q, R | `_columnQR`, `coneSpan.jl`, `_restrictedPencil` | 81 → 22 ms at 10⁴ × 100; nothing at 10⁶ × 5 |
| Hermitian pencil | `hermitianPencil(G, M; tolerance)` → (θ, C, kept) with CᴴMC = I; `gramRange(G; tolerance)` → B with BᴴGB = I. Composed once in Julia from `hermitianEigen`, for every backend. | `_ritzPencil`, `_gramRange`, `_spanBlocks`, and the dual solve's four | – |
| orthonormal basis | `orthonormalBasis(X; against, dependence, outside, finiteOnly)` → Q on X's device | §2.3, C | – |
| singular values | none: one user, in the dual solve | – | faer is no faster than LAPACK's up to 200 × 100 |

A routine added costs 20 to 28 lines of Rust, as many in `faer.jl`, 3 to 8 for LAPACK, 2 to 5 for the device and 10 to 25 for the reference. Passing `_FaerView` by value would shorten the bridge itself (`faer.jl`'s 95 lines of calls to about 45, `lib.rs` 303 to about 170), checked on x86-64 Linux only.

### 2.3 Parallel code

Exact copies are few: among the 552 methods of 150 tokens or more, a comparison of normalized token streams finds 19 pairs that resemble each other, the nearest at 0.78. [M]
What repeats is a path written again with a variation, as W22 found. Read whole, the variations fall under twelve concepts, here by what merging them removes.
"Bit for bit" is a reading, for the four harnesses to confirm.

**A. A's structure at a shift.** [V]
The tuple (pointwise factorization, compressed groups, partition, bordered system) at a shift σ, with its count and its solve, is assembled by hand at eight sites: `structureAt` (direct.jl:808), `solverAt` (direct.jl:1052), `_DirectSetup`'s constructor, `_borderedShift` (blockPlan.jl:757), `_composedCount` (blockPlan.jl:1148, which makes the chunk systems again at every call), `_wallShifts` with `_wallShifted` (wall.jl:932, 984), `_packageSolve` (rules/davidson.jl:576) and `_shiftSystems` (rules/shiftInvert.jl:501).
The bordered matrix itself is assembled in `_borderedSystem` (bordered.jl:193), `_borderSystem` (blockPlan.jl:938) and `_formedAgain`, and `_coupledSystem` (rules/coupled.jl:212) divides the first one's scaling out again to correct it.
*One design:* a provider `_Shifts` (the quadratic, the method, the chunks or the whole, a workspace, the reformations' tally) with `structureAt(shifts, σ)` returning a small struct (factor, compressed, system, error) or `nothing` at a singular shift, and `countAt` and `solveAt` as functions of that struct; `_WallShifts` generalized, as W22 foresaw. The rule sites need the system itself and not only closures (`_innerSystem` copies it with other tolerances), counts that may not exist, and the error returned and not written into a `Ref`.
*Removes:* about 210 lines for 110 at three of the sites, the second count at one shift in several callers, and two defects (§2.6).
*Bits:* identical if the caller allocates the solution, `structureAt` does not tally, and a singular shift still reaches each caller as it does now.

**B. Whole, by chunks, with a border, with a span** (the table of `computationalTree.md`, §5.5). [V]
The loop over chunks is written four times (blockPlan.jl:326, 556, 1022, 1128); `_composedSplitSolve!` (1120) is `_splitSolve!` (545) with another elimination; `_borderedCheck` (1172–1236) repeats about forty lines of `_definiteCheck`'s driver; the plain bisection (direct.jl:400–413) is `_acceleratedSearch` without its solves.
*One design:* `_onChunks!` for the loop, and the composed variants as methods of the provider of A, so that a check is one driver over `countAt`.
*In the way:* W22 lists "the composed solves beside the bordered ones" as not to be merged; the notes give no reason that the reader found. The outline can be shared and the eliminations kept.

**C. A basis of a small subspace and the operator on it.** [V]
About twenty functions orthonormalize a tall block with a rank decision, project an operator and solve a small Hermitian problem (`computationalTree.md`, §5.2): eleven in the solves, seven in the walls and the barrier model, five in the dual solve. They differ in the threshold (100ε, √ε, 1e-9, 1e-10, Kε), in whether the Gram matrix is scaled to a unit diagonal, in one pass or two, and in what a dependent column becomes (dropped, `nothing`, an empty block).
*One design:* `linalg/subspace.jl` with `gramRange`, `orthonormalBasis`, `hermitianPencil` (§2.2) and `ritzPairs`, each difference an argument; above them a small `SearchSpace` (V, AV, H = VᴴAV; `expand!`, `rotate!`, `ritzVector`) for the three expansion loops of F.
*In the way:* `_orthonormalColumns` onto `_orthonormalize` was declined on 2026-12-12, for the split certificate's re-measurement. The rule solvers' reader found a second difference that the record does not name: one NaN column loses the whole block in `_orthonormalize` and only itself in `_orthonormalColumns`. Not proposed again by itself: the utility carries both behaviours by `finiteOnly`, and the two functions move onto it only in the round that re-measures the split certificate for G. The dual solve's five and the walls' move first.
*Bits:* each site moved changes rounding unless its threshold, scaling and symmetrization are passed as they are.

**D. Directions taken out of an operator.** [V, M]
Equalities, the wall's span and stiff columns are one mechanism (append columns to `Equalities`, form the restricted quadratic, hold the preconditioner) with three hand-written ways back to the full solution: `_heldResult` (restricted.jl:330), `_spanSolve!` (wall.jl:1239), `_addHeldSolution!` (iterative.jl:1295). Around them: the twins `_solve!` and `_solveBoth!`, `_heldSolve!` and `_heldSolveBoth!`; six builders of a solve's result; two conjugate-gradient loops with about ninety lines alike (`_cgIteration!` 573–670, `_deflatedCGSolve!` 786–924); a true-error certificate at each of up to four levels of nesting, of which the outermost is reported.
*One design:* an `Eliminated` operator (the quadratic, the projector, the shift) with one `solveOnComplement!` and one way back, the certificate taken once, outermost.
*Removes:* 150 to 200 lines of wrappers and about 120 of results and twins; one to three products a column of every held solve (a third to a half of all products where a warm solve takes one iteration).
*Bits:* solutions identical with one certificate; the counts of products change.
The caller's deflation (about 250 lines and a keyword through five entry points) is used by the dual solve's option by products alone; W22 holds it until the iterative runs eliminate the span (§5, decision 6).

**E. The families' kernels.** [V]
Seven structures; 22 callable structs hold their data, the update's and the errors' struct of a structure holding the same fields, so that a family adopted by a Lagrangian holds its data twice; six `combine!` methods; five operations (`errors!`, `pairings!`, `crossPairings!`, `errorsAlong!`, `gradientNorms!`) with a driver each and 36 kernels by structure, in three files, found by dispatch on the type of `family.errors!`.
*One design, in three steps.* (1) One data struct for each structure, `ConstraintFamily{Q, D}`, its methods in one file: about 15 structs, half of the 108 lines of `adapt` and `_inPrecision`, and seven of nine type parameters go; bit for bit. (2) One generic `combine!` from the representative and `fixedColumns` (about 35 lines for six methods), and one driver for the five operations (about 70 lines of 142); bit for bit but for a signed zero in β. (3) One bilinear kernel `pairing!(out, data, ĥ₁, ĥ₂)` for the pointwise structures and one for the product structures, returning complex values: `errors!`, `pairings!` and `errorsAlong!` are its uses, 250 to 300 lines go, and the dual solve's `_imaginaryPairings`, K more motions of the factor made because `pairings!` returns real parts, goes with them. This step moves results within rounding (d|x|² against (dx̄)x).
That 𝒱, the errors' derivative along r motions, is a contraction of the pairings tensor was checked on four solved instances (relative differences 2·10⁻¹⁶ to 6·10⁻¹⁴); forming the whole tensor for 𝒱 alone is slower (1.4 to 5 times, n = 12 to 81), so the gain is one kernel and no second route, not time. [M]

**F. Ten checks, five loops.** [V]
Block Lanczos on a congruence (`_lanczosRun`) is the one loop of `PreconditionedLanczos`, `SplitLanczos`, `CarriedSplit`'s refresh, `WallComplement` and `TwoPathDavidson`'s fallback. The expansion of a space (V, AV) by a direction made from a Ritz residual is written three times (`_twoPathCheck`, `ShiftInvertDavidson`'s check, `_carryStages`), each forming H whole at every step and growing V by `hcat`. `filteredCertificate` and `_normEstimate` are one scalar Lanczos recurrence. Smaller: the two starts with witnesses (15 of 17 lines alike), "confirm with a fresh product" four times, `_withStages` beside `_withFilter`.

**G. Three bounds, one pencil.** [V, M]
`_splitBound`, `_complementBound` and `_obliqueBound` bound λ_min from one block pencil [S Eᴴ; E γI] − μ[G Pᴴ; P I]; on a planted 40 × 40 case the split and the oblique bound agreed to the last digit.
*One design:* a bisection kernel `_schurBound(S, G, EE, EP, PP, γ; allowance, lo, hi)`, of which `_splitBound` is the case P = 0. About 25 lines; bit for bit with the same order of operations and each caller's starting guess. A generalized eigenvalue in place of the bisection is a second step that moves rounding.

**H. A slot's solve and the setups.** [V]
`solve!(L, k)` has four branches by method and structure (evalSlots.jl:152–209) and `_slotSolve!` five exits (1712–1773); the certificates of a slot's solve are written out at three sites that `_solutionCertificates` (helpers.jl:297) could carry; three direct setups and the kept iterative one answer the same eleven to fourteen verbs, which no file declares; `SolveSetup` is validated by five predicates and mixes what a point's solve made with what is kept across points (`keptGram`, `bases`, `projector`).
*One design:* the verbs declared in one place (`solve/setups.jl`: what a setup must answer, with a default for each), a `_SetupCertificates` struct for what they return, and the slot's branches reduced to "make the setup, solve with it, keep it".

**I. Building a quadratic.** [V, M]
The plain constructor is the mixed one for a layout without fields: one constructor, a shared "plan the structures, then build" (written five times) and one merge of groups by kind (four times) remove 130 to 150 lines, with no arithmetic touched. `evaluate`, `pair` and `hPair` can share one walker (`_energy(q, X, top)`), about 60 lines for 35, bit for bit only if it keeps today's array shapes: `pair` written as `hPair` of a lift changed the bits in 71 to 78 % of 200 random cases.

**J. Rule parts.** [V, M]
The port rule's product exists four times (`_portRuleProduct!`, `_improperPortProduct!`, `_portProductWith!`, `_fieldsProduct!`), equal to the bit on the host in every type tried: `_portProductWith!` with a buffer replaces the first two (about 40 lines). The dispatch "variable fields, shared port values, or the rule's own product" is written three times; `_checkCoupled!` and `_checkMixedCoupled!` share sixty lines of 113 and 111; `_reducedParameters` repeats `_coupledSystem`'s opening.

**K. The backends.** [V]
`hermitianInertia` is `_factorLBLt(…).inertia` with an implementation of its own on every backend and one Rust export in four types (about 60 lines). Two drivers for independent tasks (`_forEachChunk`, `_inRuns`). Six ways to say where an array lives: `Array(…)` at about 45 sites where `_onHost` copies once less, `_onDeviceOf` (always a copy) beside `_movedTo`, `_storage` beside `_dataArray`, and the dual solve's own `_onDevice`.

**L. The dual solve.** [V]
Three solvers of one problem, a convex quadratic on the cone of the inequality multipliers: `boundedQP` (dense active set; the inner step), `coneSpan` (subspace minimization; the outer step) and `coneCG` (conjugate gradients on faces; the outer option and the restoration's step). Six loops of one shape, "for each family: allocate, call Quadratics, bring to the host, concatenate" (`_errorsAlong`, `_factorPairings`, `_columnNorms`, `_momentErrors`, `_combineAll`, `_imaginaryPairings`). `_methodFor` and `_freshMethod` rebuild a method field by field (W22's leftover: `_withFields` made public). Three functions read an `ArgumentError`'s arrival as an answer (`_atVerified`, `_readablePoint`, `_seesNegative`).

### 2.4 Work done twice, and work that scales badly

**Bit for bit to remove.** Each of these changes no floating-point operation of a result; some change a count of products or reformations, which the harnesses then show.

| | what | where | saving |
|---|---|---|---|
| 1 | S̃ is decomposed twice at a walled count: its eigenvalues in `_wallParts` (wall.jl:753), then values and vectors of the same matrix in `_wallReadings` (wall.jl:648). The two routines run the same Jacobi sweeps and return the same values to the bit (`linalg/julia.jl`'s comment). In `_wallRefined` the parts taken at wall.jl:797 have their eigenvalues computed and never read. | `solve/wall.jl` | on `sum21` up to half of 4 185 calls of `hermitianEigenvalues`, 1.11 s of a solve of 2.7 s (§2.1) [M] |
| 2 | The gradient is formed twice an evaluation: `certificates` forms it for the gap term (evalSlots.jl:518) and drops it; the dual solve's `_readSlot!` then calls `gradient!`. | `qcqp/evalSlots.jl`, playground `state.jl:554` | one pass of pairs over every representative |
| 3 | `certificates` runs in full at a point that has not changed, at several of its ten call sites in the dual solve (`_noteVerified!` calls it, then again with `refine`). After a check only the lower end of λ_min, the split's correction and the refinement differ. | playground `state.jl` 537, 557, 772, 776; `outerLoop.jl` 122, 204, 244, 294; `polish.jl` 136; `generators.jl` 50 | one product of 1 + K columns and the families' errors each time; `certificates` is 7 and 10 % of the samples on `knap12` and `lifted3` [M] |
| 4 | A check after a solve counts again at shift 0: the setup's count is not handed on (`_WallStart` carries the span and the shifts only). | `solve/wall.jl`, `solve/direct.jl` | one structure and count a check |
| 5 | A plain `solve(q)` forms the groups' Gram matrix twice (`_basisParts`, then `_compress`) and runs `_takeApart` twice for a group that folds; the equalities' Gram is formed twice; `_bracket` compresses from nothing. | `solve/columnBasis.jl`, `compression.jl`, `direct.jl` | a p × p Gram each |
| 6 | A solve by products nested in equalities, a span and stiff columns takes a true-error certificate at each level (§2.3, D). | `solve/restricted.jl`, `wall.jl`, `iterative.jl` | 1 to 3 products a column |
| 7 | One new wall source measures its coverage twice (`_seen`, then `updateBarrier!`), goes to the host three times and is orthogonalized against the memory twice; `_sharesSettable` forms three K × K Gram matrices to test a few diagonal entries, and `recentreWalls!` forms them again. | `qcqp/barrierModel.jl` 703, 1021, 1075, 1231; playground `wall.jl:402` | host transfers of size n; Gram matrices |
| 8 | With rule parts every shift forms a Gram matrix that nothing reads (`_ruleCompression` omits `bracket = false`) and unstacks the groups by a product with the identity; `TwoPathDavidson` structures and counts its package twice at its first shift, and once to no use when deflated; a rule's product looks its method up by `which` at every call. | `rules/coupled.jl` 133, 237; `rules/davidson.jl` 218; `rules/interface.jl` 319 | per shift; per product |
| 9 | `labels`, a K × K matrix of symbols, almost always all `:matrix`, is allocated and scanned in every quadratic. | `blocks.jl:261`, `quadratic.jl:1895` | 128 MB at K = 4 000 [M] |
| 10 | `retract(q, …; at)` plans the pointwise structure again for a quadratic used for one product. | `placement.jl:1753` | 0.71 s of 0.89 s at 3 blocks of 10⁵ [M]; the dual solve passes no `at` |
| 11 | A direct refinement ignores the caller's setup and factors anew, up to twice (`_refinementSetup` returns nothing unless the method is conjugate gradients). | `qcqp/evalSlots.jl:1828` | a factorization a refinement |
| 12 | The margin's unit, `assemblyScale` (a direction quadratic assembled and its `spectrumBounds`), is computed at every `insideWall`: at a trial's check, at the same point's end check, and at the boundary. | playground `wall.jl` 27, 64 | an assembly and a p × p eigenproblem each; 6 % of the samples on `knap12` and `lifted3` [M] |

**Moving results within rounding, or counts within a method's resolution.** Each needs its measurement, and a record in the notes' §9.

| | what | measured | what stands in the way |
|---|---|---|---|
| 13 | The split certificate's bound takes a small eigendecomposition with vectors at every bisection step and discards the vectors (`_bisectedBound`, splitCertificate.jl:779–782, up to about 400 a bound). Eigenvalues alone; then one generalized eigenvalue in place of the bisection (§2.3, G). | 29 to 37 % of a dual solve by products is `_bisectedBound` (§2.1, 3) | the two routines may differ in the last bits; the pencil needs a column scaling on graded clusters; the split certificate is re-measured once |
| 14 | S̃'s eigenvalues by cyclic Jacobi in Double64. A tridiagonal QL in Double64 is 5.5 times faster at order 12 for the values (300 → 54 µs) and 3.4 times with vectors; one LBLᴴ, which is all that a count without a probe needs, is 11 µs. | overriding the Jacobi routine by QL took `sum21` from 2.6 to 1.6 s with the same final record to every printed digit [M, one program] | Jacobi keeps the small eigenvalues of a graded matrix to their own size, QL to the norm's: the count's allowance must be shown to cover that; Double64 results move. Keep Jacobi as BigFloat's and the reference's. |
| 15 | The restricted quadratic writes PAP + σΠ as explicit dense groups, PU_g on every row. | on n = 10⁴ in 1 000 blocks of 10 with rank-2 groups and a span of 4: a product 47 ms for q's 0.51 and the wrapped operator's 0.79; the setup 12.7 s and a solve 2.2 s, for the direct solve's 0.295 [M, one shape] | reverses a recorded choice (the notes' "Why the restricted quadratic stays": some twenty places that touch A would have to know of the equalities); every held result moves within rounding |
| 16 | `spectrumBounds` forms one dense p × p product for each factor group (`_factorBounds`, quadratic.jl:1081), where `normBound` goes by the plan's chunks. | 46 s and 73 GB at 1 000 disjoint 3-column groups, for `normBound`'s 14 ms [M, the extreme case] | by one product the bounds move within rounding; by chunks they may tighten, and `_decreaseBound` turns them into carry-or-refresh decisions |
| 17 | The operations multiply through the zero cores of equality groups. | `applyA!` 0.64 → 2.6 ms with 20 equalities at n = 10⁵ [M] | a recorded choice (notes §2); signed zeros and the propagation of non-finite entries change |
| 18 | `_weightedGram` forms all of UᴴWU at every count and setup. | a Hermitian product gains for p ≥ 100 only (§2.2) | last bits |
| 19 | `Quadratic` has ten type parameters, so that every pattern of parts present is a type and every solver method is compiled for it. | not measured; the notes' §9 records that test time is compilation | erase the rule parameters first and time one test file before and after |
| 20 | One product of the full dual's Hessian crosses between the device and the host four times; the dual solve takes no `Workspace` and allocates at every call (4.8 GB in a level-two solve of 30 variables [M]). | – | the dual solve's algebra on the device (§2.2, a) |

### 2.5 Structure

**Files that hold several subjects.** Each split below is a move of whole functions: no line of logic changes, and the harnesses stay identical. [V]

| file | lines | subjects | after |
|---|---|---|---|
| `solve/direct.jl` | 1 473 | the solve and its setup (1–340); the checks (342–540, 738–1165); the shifted systems (542–735); λ_min without a diagonal (1171–1365); the range by powers of two (1367–1473) | `solve/direct/solve.jl`, `check.jl`, `shifts.jl`, `noDiagonal.jl`, `range.jl` |
| `solve/iterative.jl` | 2 150 | the kept set-ups (95–200); preconditioners (215–530, 1526–1580); conjugate gradients (536–1010); stiff columns (1019–1505); Lanczos (1592–2150) | `solve/iterative/kept.jl`, `preconditioners.jl`, `cg.jl`, `stiff.jl`, `lanczos.jl` |
| `blockPlan.jl` | 2 164 | the plan and its cost model; the chunks; solves by chunks (193–613); the border (615–1142); the shifts (1144–1334) | `blockPlan.jl` (about 650), `chunks.jl`, `solve/chunked.jl`, `solve/border.jl`; the shifts join A of §2.3 |
| `solve/wall.jl` | 1 547 | the span through the structure; the span by products (1058–1311) | `solve/wall.jl`, `solve/wallProducts.jl` |
| `solve/helpers.jl` | 459 | array helpers; the equality projector; a solve's certificates; orthonormalization | `linalg/arrays.jl`; `solve/equalities.jl` (with `restricted.jl`); `solve/certificates.jl`; `linalg/subspace.jl` |
| `qcqp/evalSlots.jl` | 2 190 | the slot's operations; its certificates (1181–1675); the setups' bookkeeping (1776–2127); the assembly | `qcqp/slots.jl`, `slotCertificates.jl`, `setups.jl`, `assembly.jl` |
| `qcqp/families.jl` | 2 310 | seven structures, whose pairings are in `walls.jl` and derivatives in `underlying.jl` | `qcqp/families/`: `family.jl`, `pointwise.jl` (with diagonal), `product.jl` (with definition), `rule.jl`, `lifted.jl`, `scalar.jl`, each with all of its structure's kernels |
| `quadratic.jl` | 2 538 | factor groups and equalities; construction; the operations; norm and spectrum bounds; the dense and trace forms | `quadratic/factored.jl`, `construct.jl`, `operations.jl`, `bounds.jl`, `reference.jl` |
| `placement.jl` | 1 761 | weighted sums; retraction; the combination of rule parameters | `placement.jl`, `retract.jl`, `rules/placement.jl` |
| `linalg/backends.jl` | 969 | the interface (about 345 lines); the inertia certificate (373–605); the pivoted factorization of a core (635–802, 873–955); 2 × 2 kernels | `linalg/backends.jl`, `inertiaCertificate.jl`, `pivotedFactor.jl`, `twoByTwo.jl` |
| `pointwise.jl` | 1 498 | components, pairs, phases, closures (about 800); a sparse LBLᴴ by fronts (about 650) | `pointwise.jl`, `linalg/sparseLBL.jl` |
| `rules/` and its seams | – | rule code in `placement.jl` (520–611, 1404–1500), `mixed.jl` (413–423, 726), `evalSlots.jl` (1586–1677); the package's default methods in `rules/certified.jl` (184–280); `shiftInvert.jl`, which serves any quadratic; the conformance kit | `rules/placement.jl`, `rules/realified.jl`, `rules/norms.jl`; `solve/defaults.jl`; `solve/`; a submodule `Quadratics.Conformance`, the one worth making |
| `solve/hessian.jl` | 134 | no Hessian: the split solve | `solve/splitSolve.jl` |
| `solve/refinement.jl` 583–646 | – | the helpers of twice the working precision, used by the wall, the columns' basis and the slots | `linalg/extended.jl` (W22: waiting on W19) |

**Layers.** The include order is not the layering (`computationalTree.md`, §6.2): `solve/helpers.jl` is called 51 times from `solve/iterative.jl` and 29 times from `solve/direct.jl`, both included before it; `blockPlan.jl` calls 53 names of the direct core included after it; `rules/` loads in two halves around the solves. Nothing breaks, since Julia resolves names at run time, but a reader has no order to read in. The splits above give one: `linalg/` → quadratic → `solve/` core → compositions → methods by products → `rules/` → `qcqp/`.

**Types.** [V]

- `types.jl` is 3 322 lines for 148 types. The convention (every struct in one file) can be kept as one directory, `types/`, a file for each layer.
- Contracts held as untyped `NamedTuple`s: `details.split` of a check's result, which `CarriedSplit` and the dual solve read and probe by `haskey`; the stiff columns' structure, with four shapes in `_CGKept.stiff::Any`; `_RuleBase.forced`; the two-path method's `deflation`, read by position; in the dual solve the `factor`, a slot's evaluation `ev`, `bestPoint` and the kept `certificate`.
- Wide structs: `DualState` 44 fields (the counters, the checks' memory, the methods and the trace are four structs inside it); `_EvalSlot` built positionally from 21 arguments; `DualCertificates` 28 fields, of which the dual solve reads 11, and three (`gradientError`, `energyError`, `fieldDisplacement`) cost a pass over every family for readers in tests and two experiments; `BarrierModel` 23 fields, about 14 of them diagnostics; `BarrierOptions` 18 options, of which the dual solve sets 7.
- Options repeated: `smallDiagonal`, `smallPivot`, `coreTolerance`, `singularTolerance`, `pointwise`, `ruleSchurLimit` in `DirectSolve`, `DirectEigen` and `InertiaCount`, and again in the two Davidson methods (19 options each), which rebuild a `DirectEigen` from them; `deflation` and `warmStart` are checked and then ignored by the direct methods.

**Names.** "Held" has six meanings in `solve/`; `_columnNorms` is two functions (of a Gram matrix's diagonal, of a matrix's columns); `_GivenParts` marks two different things; "backend" names a library, a precision, a device and a reference on one switch; `CertifiedDavidson` holds no Davidson iteration.

### 2.6 Defects found on the way

None was looked for; each is by reading, and the first was reproduced.

1. **`ShiftInvertDavidson` at a singular shift.** `_shiftSystems` (rules/shiftInvert.jl:508) calls `_solvingSystem` with no guard: where a rule block is exactly singular at the shift and the border is not empty it throws `SingularException` out of `definiteCheck`. `DirectEigen` was mended for the same on 2026-12-16 (`_systemOrNothing`). Reproduced by calling `_shiftSystems` at such a shift; a whole check on that instance converged, so it takes a shift that meets the eigenvalue to the last bit. The caller already handles `nothing`. [V, M]
2. **The border's equilibration.** `_borderSystem` (blockPlan.jl:981) calls `_equilibration(B, m)` without the terms' magnitudes that `_borderedSystem` passes (bordered.jl:234–236, `_coreMagnitudes`), which are there for a core row that is zero because an equality's terms cancel; a border can hold equality columns. Whether a count goes wrong by it is not shown. To decide before A of §2.3 merges the two assemblies. [V; the effect I]
3. **The conformance kit's solves** of a rule without a factorization go through `_WithoutFactorization`, which is not a `PortRule`: the routes that such a port rule takes in use (MINRES with the workspace's buffers, shared port values) are not exercised by them. [V]
4. **The kit's `opnorm` in Double64** works because DoubleFloats loads two packages that `Project.toml` does not list. [M]

### 2.7 Code that subset sum does not reach, and code that nothing reaches

Sizes are in `computationalTree.md`, §4.9. What follows is what each costs the paths that are used, and who decides.

| code | cost to the used paths | status |
|---|---|---|
| rule parts | none at run time: a rule-free quadratic's branches are decided by type, and the typed code of `applyA!`, `evaluate` and `normBound` holds no call into `rules/` [M]. About 600 lines outside `rules/` name a rule; two of `Quadratic`'s ten type parameters. | serves the photonic programs; a bounded directory with its hooks in one table (§2.5) |
| stores and folds | the arguments (ν, Q) of every `combine!`, and M_ν ≥ F multipliers that are always zero, which the dual solve pads at every call (`state.layout`, `_full`) | kept as the design's reserve (2026-12-22); `stores = 0` would need Sean's word |
| the barrier model's packs, with `crossPairings!` and its nine kernels | 450 to 500 lines; none at run time unless a model is full | over the notes' 72 solves no pack stood; pinned as open (2026-12-21) |
| the host memory outside the sources' span | about 100 lines, and n_E − K products when the memory fills; no decision reads it since `refreshWalls!` was retired | removable without touching the pinned question |
| the caller's deflation in conjugate gradients | about 250 lines and a keyword through five entry points | W22: waiting on the iterative runs' span |
| `ShiftInvertDavidson` | 642 lines, its struct and counters, and the hardest demands on A | experimental; the notes call it a candidate for pruning |
| `filteredCertificate` | about 200 lines and a failure probability carried by the slot and the certificates | "certified nothing that the split certificate did not" (the notes) |
| `TwoPathDavidson`'s paths `:blockwise` and `:both` | about 55 lines | not the default since 2026-12-13 |
| `traceInner` | about 60 lines, and the `includeLowRank` and `support` arguments of `_hMul!` and three helpers, which exist for it alone | tests and experiments |
| `choleskySolve`, `isPositiveDefinite` | public, no caller; two sites do their work by hand | give them those callers |
| in the dual solve: `coneCG` as the outer step's option, `checkResolution` | a second solver of the outer step | L of §2.3 |

Public operations that the dual solve never calls: `compress!`, `currentEvalSlot`, `multiplierIndices`, `definitenessFailureProbability`, `blockPlan(L)`, `barrierModel(L)`, `wallSpan`, `recombineWallSources!`, `wallGrams`, `crossPairings!`, `barrierReport`.

### 2.8 Recorded as declined, and not proposed again

From the notes (§9, "Levers measured and not taken") and W22: one factorization for the count and the solves (built and reverted); rook pivoting for the counts; the bordered matrix formed in the wider type near the wall; the accelerated bisection on shift-invariant paths; small components diagonalized once a call; faer or BLAS by a product's shape; the span's part in the working precision (kept extended, 2026-12-21); a precompile workload; a workspace path for the realified rule; the memory's transfers pinned.
Alike and to stay apart: `_offSpan!` beside `_ontoEqualities!` (the first is for orthonormal columns, with no Gram solve and no round trip to the host, inside Lanczos; that reason is read from the code and belongs in the notes), the walled check's search, the three `_onDirections`, the pivot policies of the four symmetric eliminations (the decisions sit inside each), the five refinement loops (their stopping rules differ), the kit's dense references beside the tests'.

Where this plan does touch a recorded choice it says so: C (the two orthonormalizations, only with the split's re-measurement), B (the composed solves, their outline only), and items 14, 15 and 17 of §2.4.

## 3. The target

The code is not long by copies. It is long because seven concepts have no home of their own, so that each place that needs one builds it again in its own shape. The target gives each a home, and makes the files and the include order follow the layers.

| concept | today | target |
|---|---|---|
| dense linear algebra | an interface that lacks four routines; a reference backend in production; the dual solve outside it | the interface complete (§2.2); `linalg/subspace.jl` and `linalg/extended.jl` above it; the dual solve calling it as any other code does |
| A's structure at a shift | eight builders, three assemblers of the bordered matrix | one provider with `structureAt`, `countAt`, `solveAt`; whole, by chunks, with a border and with a span as its methods; one driver for a check, one for a solve |
| directions taken out of an operator | three mechanisms with three ways back, a certificate at each level | one eliminated operator, one way back, one certificate |
| the setup of a solve | three structs and eleven to fourteen verbs that no file declares; five predicates on `SolveSetup` | the verbs declared in one file; `SolveSetup` as a point's setup and a memory across points |
| a constraint family | 22 callable structs, 36 kernels in three files | one data struct and one file a structure; a generic `combine!`; two bilinear kernels |
| a check by products | ten names, five loops, three bounds | Lanczos; one `SearchSpace`; one bound; `details.split` a documented struct |
| the dual solve's state | one struct of 44 fields, untyped tuples between its phases | the state in four structs; a typed factor, evaluation and kept certificate |

Sizes, from the readers' estimates: about 2 000 lines leave without any decision (of 43 660 and 5 986), and about as many again by the decisions of §5. The larger change is in what a reader has to hold: one definition of each concept, files of one subject, and an order to read them in.

What stays as it is, on purpose: the parts of a quadratic kept apart; the methods and their certificates; the four harnesses; the pure-Julia pipeline for BigFloat; the decisions inside each symmetric elimination; everything of §2.8.

## 4. The work, in order

The order puts first what cannot go wrong and what every later step stands on: moves, then repeats removed bit for bit, then the interface, then one concept at a time, and last what moves results and needs a measurement or a decision.
Every item is one pull request or less, run under the four harnesses (`bitIdentity.jl`, `ruleIdentity.jl`, `heldIdentity.jl`, `dualSolveMoves.jl`) and the debugging tier; an item marked *identical* must leave them identical, one marked *counts* may change the products or reformations that a result reports and nothing else, and one marked *moves* records the size of its moves in the notes' §9, as the certificates-to-rounding rule asks.
Items are **RS1** to **RS34**, marked **Q** or **P** as the plan's are.

### Stage 0. Before the first change

It starts once the last round of alterations is merged: the moves of stage 1 would conflict with any branch still open.

| item | what | ends when |
|---|---|---|
| **RS1** (**Q**, **P**) | The baseline. The four harnesses' reference files at the merged head; the profile of §2.1 as an experiment of the playground (`experiments/dualSolveProfile.jl`, with its results file), run on the eight cases; the compile time of one file of the debugging tier, for RS33. | the numbers of §2.1 are reproduced from the repository |

### Stage 1. Moves (*identical*)

| item | what | ends when |
|---|---|---|
| **RS2** (**Q**) | The files of §2.5 split, one commit a file, `linalg/backends.jl` first and `rules/`'s seam last; the include order made the layers' order; `types.jl` becomes `types/`, a file a layer (§5, 1). The notes' paragraphs "How the code is organized" (§6, §7, §8), both `CLAUDE.md` and the nightly shards' list follow in the same pull request. | no source file but the types' exceeds about 1 300 lines; no call goes up the include order between layers |
| **RS3** (**Q**) | Names: `solve/hessian.jl` becomes `solve/splitSolve.jl`; the two `_columnNorms` told apart; the reasons that W22 cites and the notes lack (`_offSpan!`) written into the notes. | – |

### Stage 2. Nothing computed twice (*identical*, or *counts*)

| item | what (the rows of §2.4) | bits |
|---|---|---|
| **RS4** (**Q**) | S̃ decomposed once a count; `_wallParts`' eigenvalues formed when read (row 1). | identical |
| **RS5** (**Q**, **P**) | `certificates` keeps its gradient for `gradient!`, and is not run again at a point that has not changed: a stamp of (assembly, solves, magnitudes, the sources' changes), and the parts that a check changes taken apart (rows 2, 3). | identical; counts |
| **RS6** (**Q**) | The groups' Gram matrix formed once in a plain solve; `_bracket` from the compression at hand; the equalities' Gram once (row 5). | identical |
| **RS7** (**Q**, **P**) | A new source's coverage and host direction passed from `_seen` to `updateBarrier!`; the fresh sources' diagonal entries alone in `_sharesSettable` (row 7). | identical |
| **RS8** (**Q**) | Rule parts: `_ruleCompression`'s two keywords; the groups unstacked by a copy; `TwoPathDavidson`'s count handed on, and none when deflated; the guard at `_shiftSystems` (row 8; defect 1). | identical but a signed zero; counts |
| **RS9** (**Q**) | `labels` stored only where a rule is undefined, behind an accessor; `_couplingsAlone` by the constructor that shares structures (rows 9, 10). | identical |
| **RS10** (**P**) | The margin's unit kept with the point it was computed at (row 12). | identical |

### Stage 3. The interface completed

| item | what | bits |
|---|---|---|
| **RS11** (**Q**) | `hermitianPart` at its 62 sites; `_onHost` for `Array(multiply(…))`; `hermitianInertia` as `_factorLBLt(…).inertia` (one Rust export in four types goes); `isPositiveDefinite` and `choleskySolve` given the two callers that do their work by hand. | identical |
| **RS12** (**Q**) | `solveTriangular` on the four backends; its callers `columnBasis.jl`, `_scaledCondition`, `_unitLowerInverse`. | moves: faer for LAPACK in the last bits |
| **RS13** (**Q**) | `hermitianProduct`, with the device's rule for XᴴX inside it; the Gram sites, `_weightedGram`, `_wallParts`. | moves where the triangular product rounds otherwise |
| **RS14** (**Q**) | `linalg/subspace.jl`: `gramRange`, `hermitianPencil`, `orthonormalBasis`, `ritzPairs`, public, every threshold and scaling an argument; the walls' and the barrier model's callers first. | identical where the arguments reproduce each site |
| **RS15** (**Q**) | Eigenvalues alone where the vectors are discarded: `_bisectedBound`, `rules/davidson.jl:216` (row 13, its first half). | moves: the last bits of two routines |

### Stage 4. One home for each concept

| item | what (the letters of §2.3) | bits |
|---|---|---|
| **RS16** (**Q**) | A: the provider of A's structure at a shift, its eight callers, one assembler of the bordered matrix, with the terms' magnitudes (§5, 3), the counts kept by shift (row 4 of §2.4). `ShiftInvertDavidson`'s site is left out (§5, 10). | identical; counts |
| **RS17** (**Q**) | B: `_onChunks!`; the composed solve and count as the provider's methods; one driver of a check. | identical |
| **RS18** (**Q**) | H: the setups' verbs declared in `solve/setups.jl`; a slot's solve as "make the setup, solve with it, keep it"; `_solutionCertificates` at the three sites; the direct refinement through the caller's setup (row 11). | identical; counts |
| **RS19** (**Q**) | D: the eliminated operator, one way back, one certificate and one builder of a result; the twins gone (row 6 of §2.4). | identical solutions; counts |
| **RS20** (**Q**) | E, steps 1 and 2: a data struct and a file a structure, a generic `combine!`, one driver for the five operations. The aliases (`DiagonalFamily{T}`, `isa`) keep working. | identical but a signed zero |
| **RS21** (**Q**) | I: one constructor, the shared "plan, then build" and merge by kind, the one walker of the energies. | identical |
| **RS22** (**Q**) | J and K: one port product, the kit's `_checkMethods!`, one driver for independent tasks. | identical |

### Stage 5. The dual solve on the interface (**P**; *moves*, measured by `dualSolveMoves.jl`)

| item | what | bits |
|---|---|---|
| **RS23** (**P**) | `_orthonormalSpan`, `_gramRoot`, `_onSources` and `_restrictedPencil` on `linalg/subspace.jl`; `_selfAdjoint` on `hermitianPart`; `_onDevice` on Quadratics' own. | moves within rounding |
| **RS24** (**Q**, **P**) | The families' operations over every family at once, stacked by Quadratics, which knows the layout (`errors!`, `errorsAlong!`, `pairings!`, `gradientNorms!` without `f`): the dual solve's six loops go, and `regularProduct!` projects on the device (row 20 of §2.4). | identical values; fewer transfers |
| **RS25** (**P**) | `DualState` in four structs; the factor, a slot's evaluation and the kept certificate typed; a public `withFields` for `_methodFor` and `_freshMethod`; a verdict returned where an `ArgumentError` is caught. | identical |
| **RS26** (**P**) | The cone's solvers behind one interface (§5, 8), their dense steps through the interface; the wall preconditioner's decomposition (§5, 9). | moves within rounding |

### Stage 6. The checks by products, re-measured once (**Q**; *moves*)

| item | what | bits |
|---|---|---|
| **RS27** | G: `_schurBound` for the split and the oblique bound (identical), then one generalized eigenvalue in place of the bisection (row 13, its second half). | the second step moves brackets within the split's resolution |
| **RS28** | F: `SearchSpace` for `_carryStages` and the Davidson loops, H formed whole (identical), then grown. | the growth moves rounding |
| **RS29** | C, the rest: `_orthonormalColumns` and `_orthonormalize` on `orthonormalBasis` with `finiteOnly`, in this round only (§5, 5); `details.split` a documented struct. | moves the split's rounding |

The three share one re-measurement of the split certificate (the notes' tables of §7 and the playground's T2 to T6).

### Stage 7. Twice the working precision as a tier (**Q**; with W19)

| item | what | bits |
|---|---|---|
| **RS30** | `linalg/extended.jl`: the helpers that the wall, the columns' basis, the refinement and the slots share (W22's item that waits on W19); the reference backend described for what it does, and a counter of the silent falls to it. | identical |
| **RS31** | S̃'s eigenproblem by another method (row 14): an inertia count by LBLᴴ where no probe reads vectors, a faster eigen-solver where one does, the count's allowance shown to cover it. Held, to be revisited later (§5, 4); Jacobi stays until then. W19's double-word products land in RS30's file. | would move Double64 results; counts only within the method's resolution |

### Stage 8. Measured, and each a decision

| item | what | by |
|---|---|---|
| **RS32** (**Q**) | E, step 3: the two bilinear kernels, complex-valued, `pairings!` and `errorsAlong!` merged in them; `_imaginaryPairings` goes. Moves the families' results within rounding. | decided (§5, 2): after the restructuring |
| **RS33** (**Q**) | Rows 15 to 19 of §2.4, one at a time: the restricted operator; `spectrumBounds` by one product and then by chunks; equality groups skipped in the operations (decided, on its test); the type parameters. | §5, 7, 11, 12 |
| **RS34** (**Q**, **P**) | The removals of §2.7 that are decided. | §5, 10 |

## 5. Decisions for Sean

Each changes what the code promises, or reverses something recorded. The first is needed before stage 1; no other before stage 3.
Those marked **Decided** are Sean's of 2026-12-26, in conversation; the whole plan is read again against the repositories once the round's last alterations are merged.

1. **The layout.** The splits of §2.5 and the layers' include order; and whether `types.jl` stays one file of 3 300 lines or becomes `types/` with a file a layer (the convention "every struct in one place" holds either way). **Decided**: the splits as listed, their names provisional, to be looked at again once the restructured code has been read through; `types/`, a directory.
2. **New public names.** In `linalg/`: `hermitianPart`, `hermitianProduct`, `solveTriangular`, `columnQR`, `gramRange`, `hermitianPencil`, `orthonormalBasis`. For the dual solve: `withFields` on a method, and the families' operations over every family at once. In the families: one complex-valued pairing kernel in place of real `pairings!` and `errorsAlong!` as separate protocols (RS32), which changes what a caller's own family may supply. **Decided**: all three groups, `columnQR` once something moves onto it; `pairings!` and `errorsAlong!` are to be merged, after the restructuring is done.
3. **The border's equilibration.** With the terms' magnitudes, as `_borderedSystem` has them, or without, as `_borderSystem` does today (defect 2): one of the two when RS16 merges the assemblies. **Decided**: with the magnitudes. What they are (`_coreMagnitudes`, `_equilibration`): a core row whose terms cancelled to exactly zero, an equality's column over eliminated coordinates of both signs, is scaled by the size of the terms that cancelled, which is the size of its formation's rounding, where without them it takes its scale from the row's other entries. The scales are powers of two and add no rounding of their own, and nothing changes where no row of the core is zero. For the border the magnitudes are of its own terms, the chunks' that are taken off among them.
4. **S̃'s eigenproblem.** Extended precision stays, as decided on 2026-12-21. The question is the method in it: cyclic Jacobi (relative accuracy on graded matrices; the slowest), a tridiagonal QL, or an LBLᴴ count where only the inertia is read. It belongs with W19, which moves the same quantities' formation to the device. **Decided**: Jacobi stays for the time being, the method being sure. Extended precision is to leave wherever it can (W19) and to stay for small systems and for the checks. RS4 stands, being the same method and the same values; RS31's change of method is held, to be revisited later, with its measurements (§2.1; §2.4, row 14) kept for then.
5. **One re-measurement of the split certificate.** Stage 6 moves its rounding three times over (the pencil, the grown projection, the orthonormalization declined on 2026-12-12). Taken together they cost one round of the notes' and the playground's measurements; declined, RS27's and RS28's first halves still stand, bit for bit.
6. **The caller's deflation** in conjugate gradients (about 250 lines, a keyword through five entry points): retired once the iterative runs eliminate the span, as W22 holds it, or folded into the one loop as a hook.
7. **The restricted quadratic as an operator** for conjugate gradients, the explicit form kept for what reads parts. It reverses "Why the restricted quadratic stays"; the measurement is one shape (§2.4, row 15) and wants the notes' held instances.
8. **The cone's solvers in the dual solve.** Three stay behind one interface (a dense step for the inner solve, the span's for the outer, conjugate gradients for the restoration), or `coneCG` leaves the outer step's options.
9. **The wall preconditioner's singular values** (`_faceRows`): LAPACK's in the dual solve as now, a routine of the interface, or the eigenvalues of 𝒱𝒱ᵀ where its conditioning allows.
10. **Removals**, each by its own word: the barrier model's packs with `crossPairings!` (pinned as open on 2026-12-21); the host memory outside the sources' span; `ShiftInvertDavidson` (and with it the hardest part of RS16; **decided**: it stays, a candidate to prune, its value not known before the photonic programs: it takes RS8's guard, and its site is left out of RS16); `filteredCertificate`; `TwoPathDavidson`'s paths `:blockwise` and `:both`; `traceInner` out of `_hMul!`; `stores = 0`; the three fields of `DualCertificates` that no program reads.
11. **Equality groups skipped in the operations** (their cores are zero): reverses a choice of the notes' §2, changes signed zeros and how non-finite entries spread; it matters for level two, whose identities are equalities. **Decided**: skipped, once a test confirms it (the harnesses identical but for signed zeros, and the lifted instances' time).
12. **`Quadratic`'s type parameters**, ten to about five, after the compile time of the two rule parameters is measured.
13. **The conformance kit**: a submodule; and the rule itself always among its routes (defect 3), which adds a solve and may raise a recorded maximum.

## 6. What ends it

- Stages 1 and 2 and every item marked *identical* leave the four harnesses identical; every item marked *moves* has its moves, with their sizes, in the notes' §9.
- The extraction (`docs/codeGraph.jl`) finds no factorization, eigendecomposition or triangular solve of `LinearAlgebra` called outside `linalg/`, the conformance kit and the tests, in either repository.
- Each concept of §3 has one definition: the extraction's counts of builders, bounds, kernels and ways back are one where they are eight, three, 36 and three.
- No source file but the types' holds more than one subject of §2.5, and none calls up the layers.
- The profile of §2.1, run again from the repository, shows what each stage bought.
- `computationalTree.md` is drawn again from the new extraction, and becomes the students' artifact.
