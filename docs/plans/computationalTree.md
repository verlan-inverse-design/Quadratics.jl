# The computational tree of the dual solve

*A map of both repositories as they stand on 2026-12-26, after the round's last pull requests: Quadratics' `main` at `f1999c0` and subSetSum-playground's at `5fd4e9a`. (It was first drawn a day earlier, at `90919c6` and `76829f6`, and brought to these heads from the pull requests' diffs and a second extraction.)
It was drawn for the restructuring planned in `restructure.md`, and is meant to become, once the code is simplified and the map drawn again, the students' guide to the mechanics of the two repositories.
File and line references are those of the two commits; "the playground" is subSetSum-playground, and a path without a repository is under Quadratics' `src/`.*

*Since then (2026-12-27) the first removals of `restructure.md` are built (its RS34), and four things on this map are gone or changed: `filteredCertificate` with `certificate.jl`; the barrier model's `_aggregateSplit`, with the Rayleigh–Ritz of its memory outside the sources' span; the two arguments of `_hMul!` that `traceInner` passed; and three fields of the certificates, which are made on request. And Quadratics' #36 (`ce535c5`) refines a slot's further columns together (`_refinedTogether`, beside `_refinedColumn`) and has moved `_addTwiceTimes!` to `linalg/julia.jl`, behind the reference backend's `multiply!` for real matrices. The references below are not moved for any of these: the map is drawn again when the restructuring ends (§7).*

The map is read in two directions.

- **Backward from what the dual solve asks** (§3 and §4): each step of the solve, the operation of Quadratics that it calls, and that operation's stages down to the dense linear algebra of the backends.
- **Forward from the basic types** (§2): what each type holds, who builds it and who reads it.

§1 names the layers, §5 the mechanisms that several branches of the tree share (which is where the code repeats itself, and where `restructure.md` starts), §6 the sizes and the dependencies between files, and §7 how the map is drawn again.

**How it was made.** The dual solve (`src/dual/` of the playground) was read whole, and Quadratics was read whole by nine readers, one for each subsystem, each against a mechanical extraction of both `src` trees: every method with its lines and the names it calls, every type, constant and public name, parsed with `Base.JuliaSyntax` (`docs/codeGraph.jl`).
The extraction is at the level of names. Julia dispatches on types that a parser does not see, so an edge runs from a method to a name, and a name's methods are taken together: reachability by it is an upper bound.
The time shares quoted in §4 are from a sampling profile of the dual solve (`restructure.md`, §2.1).

**How a tree is written.**

```
caller                        file:line   what it computes
├ a callee, in call order
│ └ what that one calls
└ → Q: name                   the step from the playground into Quadratics
```

## 1. The layers

Nine layers, the dual solve on top. An arrow is "calls".

```mermaid
flowchart TD
    DS["Dual solve (playground, src/dual): outer loop, inner solve, feasibility phase, wall control"]
    LG["Lagrangian (qcqp/): evaluation slots, families, wall sources, barrier model"]
    SE["Solves and checks (solve/interface.jl, methods.jl): solve!, definiteCheck!"]
    CO["Compositions: columns' basis, block plan, the wall's span, equalities, refinement"]
    DI["Direct core: compression, partition, bordered system, counts and solves"]
    IT["By products: conjugate gradients, Lanczos, the split certificate"]
    QU["Quadratic and its operations: applyA!, hMul!, evaluate, pair, weightedSum!, norm bounds"]
    PW["Blocks, rows, the pointwise part and its factorization"]
    BE["Backends (linalg/): multiply, LU, LBLt, Hermitian eigen, on faer, LAPACK, a device or pure Julia"]
    RU["Rule parts (rules/): operators given by their products"]
    DS --> LG
    DS --> QU
    LG --> SE
    LG --> QU
    SE --> CO
    CO --> DI
    CO --> IT
    DI --> PW
    IT --> QU
    DI --> QU
    QU --> PW
    PW --> BE
    QU --> BE
    DI --> BE
    IT --> BE
    LG --> BE
    RU -.-> QU
    RU -.-> DI
    RU -.-> IT
```

| layer | files | lines | what it is |
|---|---|---|---|
| dual solve | playground `src/dual/`: `types` 737, `state` 861, `wall` 603, `constraints` 271, `inner/` 473, `outer/` 2 543, `lifted` 313 | 5 801 | the one program that calls Quadratics; subset sum, cuts, knapsacks and their lifts as QCQPs |
| Lagrangian | `qcqp/`: `families` 2 310, `lagrangian` 1 284, `evalSlots` 2 216, `walls` 1 134, `underlying` 692, `barrierModel` 1 708 | 9 344 | the QCQP: constraint families, the assembled quadratic at given multipliers, its solve, check and certificates; the wall sources |
| solves and checks | `solve/interface` 674, `solve/methods` 553 | 1 227 | the four public verbs and the method each one takes |
| compositions | `solve/columnBasis` 1 163, `blockPlan` 2 313, `solve/wall` 1 551, `solve/restricted` 448, `solve/refinement` 950, `solve/hessian` 134 | 6 559 | what is wrapped around the core solve: dependent columns folded, the operator cut into chunks, a near-null space eliminated, equalities held, cancelled solutions refined |
| direct core | `solve/direct` 1 599, `solve/compression` 480, `solve/bordered` 1 068 | 3 147 | A at a shift through its structure: an LBLᴴ inertia count or an LU solve of a small bordered matrix |
| by products | `solve/iterative` 2 150, `splitCertificate` 782, `wallComplement` 313, `certificate` 150, `solve/helpers` 478 | 3 873 | conjugate gradients, Lanczos, and the certificates that turn Ritz pairs into bounds |
| quadratic | `quadratic` 2 565, `placement` 1 761, `mixed` 896, `blocks` 701, `pointwise` 1 498, `workspace` 84 | 7 505 | the type, its operations, sums of quadratics, the pointwise part's factorization |
| rule parts | `rules/` (eleven files) | 6 689 | operators known by their products (the photonic programs'); not reached by subset sum |
| backends | `linalg/`: `backends` 1 035, `faer` 322, `lapack` 134, `device` 302, `julia` 366, `arrays` 237 | 2 396 | one interface for dense work, four implementations |
| types | `types.jl` | 3 329 | every struct of the package |

Quadratics' `src` is 44 343 lines in 2 121 methods (1 536 names, 148 types); the playground's 6 122 lines in 204 methods (17 types).
The dual solve calls 62 of Quadratics' 197 public names (§3.9) and none of the backend interface: all the dense algebra it does itself goes to Julia's `LinearAlgebra` (§5.2).

## 2. Forward: the types

### 2.1 A quadratic

q(x) = c + 2Re(bᴴx) − xᴴAx with A = D + Ξ + Σ_g U_g C_g U_gᴴ + rule parts, the parts kept apart and never summed into a matrix.

| type (`types.jl`) | holds | built by | read by |
|---|---|---|---|
| `BlockLayout` | K blocks: sizes nₖ, offsets oₖ; for a mixed quadratic the field (real or complex) of each block | the constructors | every row helper (`blocks.jl`) |
| `Quadratic{T}` | `n`, `layout`, `c` (mutable), `b`, the diagonal `D` (and its parts with offsets, `offsets`), factor groups `lowRank`, couplings, rule terms; the structures derived from them (`pointwise`, `ruleStructure`); `labels` (K × K) | keyword constructor (`_quadraticParts` or `_mixedParts`), `weightedSum`, `embed`, `retract`, `copy`, `adapt` | everything |
| `LowRank` | a factor group: columns U (n_g × r), offsets β, core C (r × r Hermitian), its support (blocks), `hard` | the caller; `Equalities` (a hard group, core zero: Fᴴx = φ) | `_measure` (Uᴴx), `_addFactorProduct!` (U·), compression, the bordered system |
| `PointwiseCoupling` | a coupling Ξ between two blocks, entry by entry (values ξ) | the caller, `_placeCoupling` | `_applyCouplings!`, `pointwise.jl` |
| `PointwiseStructure`, `PointwiseFactorization` | the pattern of P = D + Ξ (pairs, fronts, components) and its factorization P − σ = T D_T Tᴴ | `_quadraticStructures`; `_factorPointwise` | the direct methods; the preconditioners |
| `Lifted` | a homogeneous array [top; body]: the row of ones or zeros and the n rows | `lift`, `liftedFactor` | `hMul!`, `hPair` |
| `SumPlan`, `PlacedQuadratic` | how terms on blocks of their own add into one quadratic: layout, which groups merge, which coupling patterns | `sumPlan`, `place` | `weightedSum`, `weightedSum!` |
| `EqualityProjector` | the equalities' columns F by groups and the factored Gram FᴴF | `equalityProjector` → `_groupsProjector` | `ontoEqualities!`; every solve of a held quadratic |
| `Workspace` | scratch arrays by role, a `Dict` that never evicts | the caller, or made per call | the solves and the slots |

### 2.2 What a solve derives from a quadratic

| type | holds | built by | read by |
|---|---|---|---|
| `_ColumnBasis`, `_HeldBasis`, `_KeptGram` | a factor group written on a rough basis of its columns; the basis carried from point to point | `_onColumnBasis` → `_groupBasis!` | the solved form of q; `SolveSetup` |
| `BlockPlan`, `_PlanChunk`, `_Border` | chunks (sets of blocks that no part joins) and the border (groups set aside because they would join them) | `blockPlan` → `_structurePlan` | every setup and check |
| `_Compressed`, `_CompressedGroup` | the factor groups stacked and reduced to p independent columns U₊ with one core | `_compress` | every later stage |
| `_ShiftedSystems` | what no shift changes: pairs, groups on them, ‖A‖, d_max | `_ShiftedSystems` | `_shifted(σ)` |
| `_Partition` | the small set S (rows where D − σ is small) and its complement S̄ | `_partition` | `_borderedSystem` |
| `_BorderedSystem`, `_Formation` | the bordered matrix B of order \|S\| + p, its scaling, the rounding of its formation, its LU once a solve asked | `_borderedSystem`; `_borderSystem` (block plan); `_arrowBlock` (a chunk with the border's columns on it, for a composition's count); `_coupledSystem` (rules) | counts, solves |
| `_Count`, `_CountBracket` | the number of eigenvalues below a shift with its certified lower and upper ends; a bracket of λ_min by counts | `_inertiaCount`, `_wallCount`, `_arrowCount`; the searches | the searches, a solve's status |
| `_DirectSetup`, `_ChunkedSetup` (`_BorderedShift`), `_WallSetup` (`_WallSpan`, `_Shifts`) | a factored A at shift 0, whole, by chunks, or with the wall's span eliminated | `_directSetup`, `_chunkedSetup`, `_wallSetup` | `_directSolve!`; kept in a `SolveSetup` |
| `_Restricted` | q held to equalities as an operator of its own, PAP + σΠ | `_restricted` | conjugate gradients and the checks by products on a held quadratic |
| `_CGSetup`, `_CGKept`, `_ColumnsPreconditioner`, `_HeldPreconditioner` | the iteration's norm, preconditioner and deflation space; what is kept of them from solve to solve | `_cgSetup`, `_cgKept` | `_cgSolve!` |

### 2.3 Methods and results

A method is a struct of options; the verb dispatches on it.

| | direct, through the structure | by products |
|---|---|---|
| `SolveMethod` | `DirectSolve` | `ConjugateGradient` |
| `EigenMethod` | `DirectEigen` (bisection by counts, then inverse iteration), `InertiaCount` (one count; with `above`, one count that certifies λ_min ≥ a bound) | `PreconditionedLanczos`, `SplitLanczos`, `CarriedSplit`, `WallComplement`; for rule parts `TwoPathDavidson`, `ShiftInvertDavidson`, `CertifiedDavidson` |

`SolveResult` and `EigenResult` carry the certificates: status, residuals, the dual value, the bracket of λ_min, the vector, the counts of products and reformations, and `details`. A direct solve whose terms cancel and whose refinement did not settle them has the status `:unsettled` (§4.2).
The dual solve uses `DirectSolve` and `DirectEigen` by default, and `ConjugateGradient` with `SplitLanczos` and `CarriedSplit` as its option by products.

### 2.4 The QCQP

| type | holds | built by | read by |
|---|---|---|---|
| `ConstraintFamily` | the n_f constraints of one structure as their representative R(r) = Σᵢ rᵢqᵢ (a `Quadratic`) and functions that never form a single qᵢ: `update!`, `combine!`, `errors!`, and optionally `pairings!`, `crossPairings!`, `errorsAlong!`, `gradientNorms!` | `DiagonalFamily`, `ProductFamily`, `PointwiseFamily`, `RuleFamily`, `ScalarConstraint`, `LiftedFamily`, `DefinitionFamily`, or the caller's own functions | the slot's assembly and the family kernels of `evalSlots.jl`, `walls.jl`, `underlying.jl` |
| `Lagrangian` | the objective q₀, the families, N evaluation slots, the wall sources (unit directions Ŵ, magnitudes μ, K of at most K_max), the barrier model, a workspace | constructor; `embed`, `retract` | every operation at a slot |
| `_EvalSlot` | one multiplier point: its multipliers, the assembled quadratic A_λ, the moments (the point x̃ and the unit fields Ŷ = A_λ⁻¹Ŵ), the stage (`:assembled`, `:solved`, …) and the check's verdict | `_newEvalSlot` | the slot operations |
| `SolveSetup` | the caller's handle on a slot's solve: the factored setup, the span it eliminated, the kept Gram matrix and column bases, the projector | the caller; filled by `solve!(L, k; setup)` | `solve!(Z, L, k, G)`, `definiteCheck!`, `certificates`, `hessianColumns!` |
| `DualCertificates` | 28 fields: the dual value D(λ) and its rounding, the wall-source energy R, the point errors' norm, the gap term λᵀe, the residual bounds, the scale | `certificates(L, k)` | the dual solve reads 11 |
| `BarrierModel`, `BarrierOptions` | the budget of the wall sources' energy, a host memory of directions, shares, indicators | `setBarrier!` | `updateBarrier!`, `recentreWalls!`, `consolidateWalls!`, `shrinkWalls!` |

### 2.5 The dual solve's own

| type (playground `src/dual/types.jl`) | holds |
|---|---|
| `FamilySpec`, `DualProblem` | a program as data: the objective (a `Quadratic`) and each family's kind (`:diagonal`, `:product`, `:scalar`, `:family`), label (`:equality`, `:inequality`), data and blocks |
| `DualPolicy` with `WallPolicy`, `InnerPolicy`, `OuterPolicy`, `PolishPolicy`, `LockInPolicy`, `RestorePolicy`, `SolveTolerances` | every tolerance and switch: ε_gap, ε_feas, the margin, the stages, the budgets |
| `Generator` | a family's representative vector r and its multiplier λ: the underlying multipliers are λ̄ = Σ λr |
| `DualState` | 45 fields: the problem, the policy, the Lagrangian, a second one in twice the precision for the counts under the margin (`own`, made when the first such count asks for it), the two slots (`cur`, `trial`), the generators, the free multipliers, the methods, one `SolveSetup` for each slot, the span and the deflation directions, the kept split certificate, the trace, the ledger |
| `UnderlyingPoint` | the full dual at the current slot: the factor [x Y] on the host and on the device, the point errors ĕ, the implied multipliers λ̄, the A-orthonormal fields Q̃ with their sources P̃, and the wall's factor 𝒱 |
| `Ledger`, `LedgerRow` | the cost of every solve, check and product, by purpose |

```mermaid
flowchart LR
    BLK["BlockLayout"] --> QD["Quadratic"]
    GRP["LowRank, Equalities"] --> QD
    CPL["PointwiseCoupling"] --> QD
    QD --> FAM["ConstraintFamily"]
    QD --> LAG["Lagrangian"]
    FAM --> LAG
    LAG --> SLT["_EvalSlot, N of them"]
    SLT --> SUP["SolveSetup"]
    SLT --> CRT["DualCertificates"]
    LAG --> BAR["BarrierModel"]
    SPEC["FamilySpec, DualProblem"] --> STA["DualState"]
    LAG --> STA
    SUP --> STA
    STA --> UPT["UnderlyingPoint"]
    QD --> SET["_DirectSetup, _ChunkedSetup, _WallSetup, _CGSetup"]
    SET --> SUP
```

## 3. Backward: the dual solve

The dual solve minimizes the penalized dual D̆(λ̄) = D + R over the multipliers λ̄ of the underlying constraints, on the cone where A_λ̄ is positive definite (inside "the wall") and the inequality multipliers are nonnegative.
It keeps two evaluation slots of one Lagrangian, the current point and a trial, and a wall model: K sources along the directions where A_λ̄ has met the wall.
All paths below are the playground's `src/dual/`.

### 3.1 The start

```
startDual(problem, policy, λ₁; r₁, device, solveMethod, eigenMethod)   state.jl:61
├ _buildLagrangian                 state.jl:304   two slots, room for the sources
│ ├ quadraticsFamily (per family)  constraints.jl:39   → Q: DiagonalFamily, ProductFamily,
│ │                                                    ScalarConstraint, ConstraintFamily
│ └ → Q: Lagrangian, updateRepresentative!, setMultipliers!
├ → Q: equalityProjector           the objective's equalities, if any (a lift's identities)
├ _startGenerators, _newSetups     one generator per family instance; one SolveSetup per slot
└ _firstPoint!                     state.jl:242
  ├ _resetBarrier!                 → Q: BarrierOptions, setBarrier!
  ├ _moveTo! → _evaluate!          the first solve (§3.3)
  └ _check!, insideWall            the first point must be certified inside the wall
```

### 3.2 The outer loop

Each pass takes one Newton step of the full dual (every underlying multiplier) at the current sources, realized by an inner solve on a few multipliers.

```
solveDual!(state)                              outer/outerLoop.jl:97
├ _noteVerified!                               state.jl:810   → Q: certificates (again with refine = true
│                                                             where the bound is at its rounding)
└ each pass
  ├ _outerDirection                            outerLoop.jl:317
  │ ├ underlyingPoint                          the full dual at the point (§3.5)
  │ └ newtonUnderlying                         its Newton step on the cone (§3.5)
  ├ _certificates → Q: certificates            the stage's test: decrement against R and ε_gap·s
  ├ _barrierAtFloor → _leastShrink, wallMargin → Q: wallRitz, directionQuadratic!, spectrumBounds
  ├ on a stage's end: _settle!                 wall.jl:512   → Q: consolidateWalls!, recentreWalls!,
  │                                            shrinkWalls!; then the direction taken again
  ├ _boundary!                                 outer/generators.jl:45  (§3.6)
  ├ innerSolve!                                inner/innerSolve.jl:45  (§3.3)
  └ the stall's test, the trace row (_traceRow → Q: barrierBudget, wallCapacity)
then polish!                                   outer/polish.jl:125     (§3.7), unless ε_feas = ∞
finalBound(state)                              outerLoop.jl:297   → Q: definiteCheck!(DirectEigen), certificates
```

`_guarded` (`state.jl:848`) wraps each of these steps: a `ResolutionReached` or a failed solve inside it becomes the solve's `status`.

### 3.3 The inner solve

Newton on the free multipliers (one for each generator) at fixed sources; no step is taken to a point that a definite check has not certified.

```
innerSolve!(state)                             inner/innerSolve.jl:45
each step
├ _readSlot!                                   state.jl:593   → Q: certificates, then gradient!
├ _hessianColumns!                             inner/cap.jl:27
│ ├ → Q: hessianColumns!                       the columns G of the free multipliers' constraints
│ ├ → Q: solve!(Z, L, k, G)                    Z = A⁻¹G with the slot's kept setup: one solve
│ ├ → Q: applyA, linearTerm, ontoEqualities!   the columns' residuals, where the solves are loose
│ └ H = 2Re(GᴴZ) by host products              (_hostBlock, _residualBlock, _spanProducts)
├ coneNewton → boundedQP                       inner/coneStep.jl   the step on the cone: a dense
│                                              active-set QP, eigen and \ of LinearAlgebra
├ _capEstimate                                 inner/cap.jl:112   where the step meets the wall
│ ├ → Q: directionQuadratic!, applyA           A and the direction's A_d on the span [x Y Z]
│ └ _restrictedPencil                          pivoted QR, Cholesky, a generalized eigenproblem (host)
├ _certify!                                    wall.jl:282   → Q: applyA: one product to confirm a
│                                              negative Ritz value
├ the line search, each trial:
│ ├ _evaluate!                                 state.jl:469
│ │ ├ → Q: setMultipliers!, assemble!          the trial's quadratic
│ │ ├ → Q: solve!(L, k; method, deflation, wall = span, setup)   x̃ and Ŷ: 1 + K columns
│ │ ├ _noteUnsettled!                          state.jl:489   a solve that its refinement did not settle
│ │ │                                          (Q's status :unsettled) is an event of the solve
│ │ └ _readSlot!                               → Q: certificates, gradient!
│ ├ _solveVerdict                              → Q: definiteness, wallDirection (a switch)
│ ├ _check!                                    wall.jl:113   → Q: definiteCheck!(L, k; method, setup, …)
│ │ └ _checkMethod                             DirectEigen, SplitLanczos, or CarriedSplit with the
│ │                                            kept certificate (→ Q: multipliers, directionQuadratic!,
│ │                                            spectrumBounds, normBound)
│ ├ insideWall                                 wall.jl:30   the margin: → Q: definiteness, and
│ │ │                                          assemblyScale → directionQuadratic!, spectrumBounds
│ │ └ _ownReaches                              wall.jl:55   under the margin (WallPolicy.count): the
│ │                                            program's own matrix assembled in twice the precision
│ │                                            (_ownLagrangian, state.jl:342 → Q: Quadratic{T}, Lagrangian)
│ │                                            and one count: → Q: updateRepresentative!, setMultipliers!,
│ │                                            assemble!, definiteCheck!(InertiaCount(above))
│ └ _takeTrial!                                → Q: accept! (the slots change places); _setCurrent!
│                                              → _noteSpan!: the next solves' span (§5.3)
├ _rankUp!                                     wall.jl:412   a source along the wall the step met
│ ├ _seen → Q: wallCoverage                    do the sources span it already?
│ ├ _unseenWall                                another direction of the same wall: → Q: definiteCheck
│ │                                            of q held off the sources (_onSources: Quadratic, LowRank)
│ └ _addSource!                                wall.jl:373   → Q: updateBarrier!, setMultipliers!,
│                                              assemble!; _evaluate!
└ _endCheck!                                   the current point checked again (_check!, insideWall)
```

### 3.4 The wall control

`wall.jl` holds what stands between the two loops: the check with its margin, the carried certificate, the rank-up, and the model's upkeep.

| function | asks of Quadratics | for |
|---|---|---|
| `_check!` | `definiteCheck!` | every certification: a trial, an inner solve's end, a boundary |
| `insideWall`, `assemblyScale` | `definiteness`, `directionQuadratic!`, `spectrumBounds` | the margin: the lower end of the bracket at least `margin`·ε times the scale of what the multipliers weigh |
| `_counts`, `_ownReaches` (with `_ownLagrangian`, `_generatorLagrangian` of `state.jl`) | `Quadratic{T}`, `Lagrangian`, `InertiaCount`, `definiteCheck!` | under the margin, a count of the program's own matrix, assembled in twice the precision, in the margin's place (direct checks, no rule parts) |
| `_checkMethod`, `_movedSince`, `_decreaseBound`, `_assemblyRounding` | `CarriedSplit`, `multipliers`, `directionQuadratic!`, `spectrumBounds`, `normBound`, `hasNormBound` | by products: the last split certificate carried to the next point |
| `_certify!`, `_slotNorm` | `applyA`, `ontoEqualities!`, `normBound` | one product to confirm a negative direction |
| `_atVerified`, `_seesNegative`, `_readablePoint` | `wallRitz`, `definiteness` | whether the wall model's own data see a negative direction at a point |
| `_rankUp!`, `_seen`, `_unseenWall`, `_onSources`, `_addSource!` | `wallCoverage`, `definiteCheck`, `updateBarrier!`, `wallCapacity` | a new source |
| `_settle!` | `consolidateWalls!`, `recentreWalls!`, `shrinkWalls!` | a stage's end |
| `wallMargin`, `_barrierAtFloor`, `_leastShrink`, `_dualExcess`, `_shrinkFactor` | `wallRitz` | how far the barrier may shrink: to the margin, or, where a count decides under it, to where the certificate's own correction meets the barrier's energy |

### 3.5 The full dual at a point

The full dual has one multiplier for each underlying constraint, too many for a matrix. Its Hessian H̆ = 2Σₖ GₖᵀA⁻¹Gₖ is applied by products, split into the wall's part (closed form, from the stored fields) and the regular part (one solve).

```
underlyingPoint(state)                         outer/fullDual.jl:63
├ _hostFactor                                  → Q: moments, wallSources     x, Ŷ, μ on the host
├ _momentErrors                                → Q: errors! (per family)     ĕ, the gradient
├ impliedMultipliers                           λ̄ = Σ λr from the generators
├ _gramRoot                                    B with BBᴴ = (ŴᴴŶ)⁺: eigen of a K × K Gram (host)
└ _wallFactor                                  constraints.jl:162   𝒱: r motions, each
                                               → Q: errorsAlong! (per family)

newtonUnderlying(point)                        fullDual.jl:164
├ regularProduct!(point, v)                    fullDual.jl:249   one product of the regular part
│ ├ _combineAll                                → Q: underlyingQuadratic!, lift, hMul   C = [Σᵢ vᵢĝᵢ,ₖ]ₖ
│ ├ R = C − P̃(Q̃ᵀC)                             host
│ ├ → Q: solve!(Z, L, k, R; setup)             1 + K columns, the slot's kept setup
│ ├ Z ← Z − Q̃(P̃ᵀZ)                             host
│ └ _pairAll → _errorsAlong                    → Q: errorsAlong! (per family)
├ wallProduct                                  𝒱(𝒱ᵀv), host
└ coneSpan (default)                           outer/coneSpan.jl:58   subspace minimization on the cone
  │ ├ _wallPreconditioner, _faceRows           M = γI + 𝒱𝒱ᵀ by an SVD of 𝒱's rows (host)
  │ └ _leastDistance!, _workingProjection      an active-set least-distance problem: QR, triangular solves
  or coneCG (method = :cg)                     outer/coneCG.jl:41     conjugate gradients on the cone's faces
```

One Hessian product crosses between the device and the host four times: C comes to the host to be projected, goes back for the solve, Z comes to the host to be projected, and goes back for the pairings (§5.7).

### 3.6 The boundary

The inner solve works on few multipliers. Between two inner solves the generators are written anew, so that the outer direction is one of them.

```
_boundary!(state, point, d, label)             outer/generators.jl:45
├ familyGenerators(λ̄, d)                       for each family, representatives that span λ̄ and d
├ _writeGenerator!                             → Q: updateRepresentative!
├ _moveTo! → _evaluate!                        the same point on the new generators, solved again
├ _check!, insideWall                          and certified again
├ _rebaseCertificate!, _certificateOffset      the carried certificate moved to the new multipliers
└ → Q: accept!
```

### 3.7 The feasibility phase

The stages end on the gap. The moment at their end can be far from feasible, and the phase works on the moment at fixed multipliers first, then on the multipliers.

```
polish!(state)                                 outer/polish.jl:125
├ _recomputeBasis!                             the point solved and certified again on a fresh basis
├ lockIn                                       outer/lockIn.jl:107   the moment re-solved in the span
│ │                                            of its factor: x′ = x + Ym, Y′ = YC
│ ├ _factorPairings                            → Q: pairings! (per family)   the tensor P[i, 1+k, 1+l]
│ ├ _momentErrors                              → Q: errors!
│ └ _lockInStep                                Gauss–Newton in (m, C): SVD, Cholesky, eigmin (host)
├ restoreMoment → _restored                    outer/restore.jl:132   the factor moved by the least
│ │                                            change that removes the errors left
│ ├ _columnNorms                               → Q: gradientNorms!
│ ├ _restoreStep                               coneCG on JJᵀ: _combineAll (→ Q: underlyingQuadratic!,
│ │                                            hMul), _pairAll (→ Q: errorsAlong!), ontoEqualities!
│ └ _slotProduct, _momentReport                → Q: applyA, pair
├ modelPoint → _wallFactor                     the full dual at the locked moment
├ errorsRounding!, _polishStep                 polish.jl:259   the multipliers' Newton step (newtonUnderlying,
│                                              §3.5), by conjugate gradients where the span's shows no decrease
├ _boundary!                                   (§3.6)
└ _polishSearch!                               the line search on the slope of the model's dual:
                                               _evaluate!, _check!, insideWall, lockIn, restoreMoment;
                                               _rankUp! where the wall refuses a trial
```

### 3.8 Level two

`lifted.jl` builds problems, and changes a running one; it adds no numerics of its own.

```
liftedSubsetSum(s, v), liftedAlong(s, v, W)    lifted.jl:35, 107   a DualProblem: the lifted objective
                                               (→ Q: Quadratic, LowRank) held to the lift's identities
                                               (→ Q: Equalities), and FamilySpecs for the lifted families
addDirection(state, w)                         lifted.jl:242   → embedFamilies (state.jl:113)
                                               → Q: embed, updateRepresentative!; the point solved again
removeDirection(state)                         lifted.jl:306   → retractFamilies (state.jl:189)
                                               → Q: retract, blockRange, wallSources
```

### 3.9 The sixty-two names

Everything the dual solve asks of Quadratics, by what it is for. The callers are functions of the playground.

| purpose | Quadratics' names | callers |
|---|---|---|
| building a program | `Quadratic`, `LowRank`, `Equalities`, `ConstraintFamily` (and the built-in families through `quadraticsFamily`), `Lagrangian`, `SolveSetup`, `BarrierOptions`, `DirectSolve`, `DirectEigen`, `InertiaCount`, `ConjugateGradient`, `SplitLanczos`, `CarriedSplit`, `Twice64`, `extendedType` | `startDual`, `_buildLagrangian`, `_generatorLagrangian`, `_ownLagrangian`, `_ownReaches`, `lifted.jl`, `_methodFor`, `_freshMethod`, `_checkMethod` |
| a slot's life | `setMultipliers!`, `assemble!`, `solve!`, `definiteCheck!`, `certificates`, `gradient!`, `accept!`, `updateRepresentative!` | `_evaluate!`, `_check!`, `_readSlot!`, `_takeTrial!`, `_boundary!`, `_writeGenerator!` |
| reading a slot | `moments`, `multipliers`, `quadratic`, `definiteness`, `wallDirection` | throughout |
| the full dual's products | `underlyingQuadratic!`, `directionQuadratic!`, `lift`, `hMul`, `errors!`, `errorsAlong!`, `pairings!`, `gradientNorms!`, `hessianColumns!`, `solve!(Z, L, k, G)` | `constraints.jl`, `fullDual.jl`, `cap.jl`, `lockIn.jl`, `restore.jl` |
| the wall model | `wallSources`, `wallCapacity`, `wallCoverage`, `wallRitz`, `setBarrier!`, `updateBarrier!`, `consolidateWalls!`, `recentreWalls!`, `shrinkWalls!`, `barrierBudget` | `wall.jl`, `state.jl` |
| on a quadratic | `applyA`, `pair`, `linearTerm`, `normBound`, `hasNormBound`, `spectrumBounds`, `ontoEqualities!`, `equalityProjector`, `equalityCount`, `isMixed`, `blockCount`, `blockRange` | `cap.jl`, `wall.jl`, `restore.jl`, `state.jl` |
| changing a program | `embed`, `retract`, `solve`, `definiteCheck` | `embedFamilies`, `retractFamilies`, `addDirection`, `_unseenWall` |

What the dual solve does itself, outside Quadratics: the dense algebra in the multipliers (the cone's quadratic programs, the lock-in's Gauss–Newton step, 𝒱's singular values), and a number of small subspace computations on host copies of n × K arrays (§5.2).

## 4. Backward, continued: inside Quadratics

### 4.1 A slot's life

A slot holds one multiplier point. Its operations must be called in order, and each records the stage it reached; a later change of multipliers, sources or representatives invalidates what follows it. (`ES` is `qcqp/evalSlots.jl`, `WA` `qcqp/walls.jl`, `UN` `qcqp/underlying.jl`, `LG` `qcqp/lagrangian.jl`.)

```mermaid
flowchart LR
    M["setMultipliers!"] --> A["assemble!"]
    A --> S["solve!: the point and the fields"]
    S --> C["definiteCheck!: the wall"]
    S --> E["certificates, gradient!, errors!, pairings!, …"]
    C --> E
    S --> H["solve!(Z, L, k, G), hessianColumns!: more columns with the kept setup"]
```

```
setMultipliers!(L, k, v)           ES:25    copies v; the slot is no longer assembled
assemble!(L, k)                    ES:69    q₀ and Σ_f (λ_f R_f + ν_f Q_f) summed into the slot's quadratic
└ _assembleInto!                   ES:2202
  ├ _familyTerm! (per family)      ES:825   → family.combine!(T, λ, R, ν, Q)        qcqp/families.jl
  └ weightedSum!(quadratic, α, plan)        placement.jl:240: the terms summed in place, by the slot's SumPlan
solve!(L, k; method, wall, setup)  ES:134   x̃ = A_λ⁻¹b and Ŷ = A_λ⁻¹Ŵ: 1 + K columns
├ _solvedForm!                     ES:1980  the quadratic the methods see: its columns made even by powers
│                                           of two (_evenColumns, solve/direct.jl:1410), groups on their
│                                           columns' bases (solve/columnBasis.jl), a mixed quadratic realified
├ by method, four branches         ES:152–209   §4.2 (direct), §4.4 (by products)
└ _keepSetup!                      ES:1898  the setup, its span and kept Gram into the caller's SolveSetup
definiteCheck!(L, k; method, setup)  ES:382   is A_λ positive definite? a bracket of λ_min and its vector
├ _automaticStart                  ES:1098  the start: the last wall direction, the warm start
├ _keptSystems, _keptGram!, _slotRestricted   what the solve's setup already holds
├ _definiteCheckInto!              solve/interface.jl:627   §4.3 (direct), §4.4 (by products)
└ _definitenessLabel               ES:759   :verified, :refuted, …
certificates(L, k; refine)         ES:490   DualCertificates
├ evaluate, pair                   the raw dual and the fields' energies (quadratic.jl)
├ _residualBounds                  ES:1185  E = [b − Ax̃, Ŵ − AŶ]: one product of 1 + K columns
│ └ _refinedBounds                 ES:1375  with refine: errors in twice the precision, a second solve
├ _gradient!                       ES:1684  one pair for each representative
├ _pointErrorNorm (per family)     ES:1069  → family.errors!
└ _dualScale                       ES:1571
gradient!(g, L, k)                 ES:577   _scaledFields and _gradient! again (§5.6)
```

### 4.2 The direct solve

`solve!` with `DirectSolve` and a wall's span, as the dual solve calls it by default. The wall's span Z (the fields and the last wall direction, where A_λ is nearly singular) is eliminated: the quadratic is held to the complement of Z as if Z were equalities, the core solve runs on that well-conditioned B, and the span's own part is a K × K Schur complement S̃ formed and diagonalized in twice the working precision.

```
solve!(L, k) ── direct ──→ _solveKeepingSetup!        solve/direct.jl:51
└ _directSolves!                                      direct.jl:82
  ├ _wallSetup                                        solve/wall.jl:149   (with a span)
  │ ├ _wallSpan                                       wall.jl:67    Z, AZ, ZᴴAZ, ‖A‖
  │ ├ _wallQuadratic → _heldToSpan                    wall.jl:113   q with Equalities(Z) beside its own
  │ ├ _directSetup of the held quadratic              direct.jl:125   ── the core, below
  │ ├ _wallInverse                                    wall.jl:196   Ṽ and S̃ in Twice64 on the host:
  │ │ │                                               applyA!, Ṽᴴ(AṼ), a Jacobi eigendecomposition
  │ │ └ _wallRefined, _leastResidual!                 wall.jl:785   Ṽ corrected against its residual
  │ └ _wallShifts, _wallCount at 0 and at ±window     the solve's status
  ├ _directSetup                                      direct.jl:125   (without a span)
  │ ├ _planOf                                         blockPlan.jl:2261   whole, or chunks with a border
  │ │ └ _chunkedSetup                                 blockPlan.jl:209    a _directSetup for each chunk,
  │ │                                                 _borderParts, _borderedShift, _borderSystem
  │ ├ _ShiftedSystems                                 direct.jl:560   what no shift changes
  │ │ └ _compress                                     solve/compression.jl:41   the groups' columns
  │ │     stacked (_stackedGram), reduced (_reduceColumns), one core (_keptDecomposition):
  │ │     hermitianEigen of a p × p Gram
  │ ├ _shifted(σ = 0)                                 direct.jl:662   _factorPointwise (pointwise.jl:223):
  │ │                                                 P − σ = T D_T Tᴴ; the groups in the factor basis
  │ ├ _partition                                      solve/bordered.jl:134   S: rows where D − σ is small
  │ ├ _borderedSystem                                 bordered.jl:193   B = [D_S − σ, U_S; U_Sᴴ, …] with
  │ │                                                 the weighted Gram of S̄ (_weightedGram), equilibrated
  │ ├ _inertiaCount                                   bordered.jl:408   _factorLBLt of B, the count and its
  │ │                                                 certificate (_inertiaCertificate, linalg/backends.jl)
  │ └ _solveStatus                                    direct.jl:519   one more count
  └ _directSolve! (x, then Ŷ)                         direct.jl:171
    ├ _setupSolve! → _shiftedSolve! → _borderedSolve!   bordered.jl:926
    │ ├ _smallRightHandSide → _smallSolve             factorLU of B (kept), _substitute!
    │ └ _fromSmallSolution!                           back to n rows: products with U and 1/(D − σ)
    ├ the refinement loop, _setupCorrection!          direct.jl:321
    ├ _refineCancelled!                               solve/refinement.jl:225   where the terms of a solution
    │ │                                               cancel between groups (_cancellation), or its residual
    │ │                                               stays above 16ε:
    │ ├ _refineColumns! → _refinedColumn              refinement.jl:277, 453   column by column, rounds of its
    │ │                                               errors in twice the precision (_extendedErrors) and two
    │ │                                               solves, the second with the columns' forces taken off
    │ └ _solvedInExtended                             refinement.jl:633   or the whole solve in that precision,
    │                                                 where it costs little; else the status :unsettled
    └ residuals, the dual value, SolveResult
```

The dense work of a direct solve is therefore: one p × p Hermitian eigendecomposition (the compression), one Gram matrix of the columns on S̄ weighted by 1/(D − σ), one LBLᴴ of the bordered matrix for the count, one LU of it for the solves, and tall products n × p. With the span, add the K × K extended-precision work; where terms cancel between groups, as they do in a program whose constraints depend on each other across blocks, add the refinement's errors and solves, which are then most of the work (`restructure.md`, §2.1, 6).

### 4.3 The direct check

`definiteCheck!` with `DirectEigen`: a search on the shift, each step a count of the eigenvalues below it.

```
definiteCheck!(L, k) → _definiteCheckInto! → _checkedDefiniteCheck     solve/interface.jl:627, 577
├ _wallCheck                                    wall.jl:409   (with a span; from a kept setup, _WallStart)
│ └ the search: take!(σ), step!, close!         wall.jl:436–558
│   ├ _wallCount(shifts, span, μ, probe)        wall.jl:583   #{λ(A) < μ} = #{λ(B) < μ} + #{λ(S(μ)) < 0}
│   │ ├ _wallShifted(shifts, ν)                 wall.jl:988   the held quadratic's structure at ν:
│   │ │                                         _shifted, _partition, _borderedSystem, _inertiaCount
│   │ ├ solve(ΠW)                               Y = B_ν⁺ΠW by that structure: K columns
│   │ ├ _wallSchur → _wallParts                 wall.jl:729, 739   in Twice64 on the host: Ṽ = Z − P⊥Y,
│   │ │                                         applyA!, S̃ = Ṽᴴ(A − μ)Ṽ, r = P⊥(A − μ)Ṽ, and S̃'s
│   │ │                                         eigenvalues (hermitianEigenvalues, JuliaBackend: Jacobi)
│   │ ├ _wallRefined                            wall.jl:785   while ‖r‖²/δ leaves an eigenvalue undecided:
│   │ │                                         a solve for r, _wallSchur again (up to three times a round)
│   │ └ _wallReadings                           wall.jl:647   S̃'s eigenvectors (hermitianEigen, JuliaBackend:
│   │                                           the same matrix decomposed again), the next shift's quotient
│   └ _wallVector                               wall.jl:853   the vector at the end
├ _chunkedCheck                                 blockPlan.jl:394, 457   (a plan with chunks)
│ └ _borderedCheck                              blockPlan.jl:1322   the same search over the composed counts
│   └ _borderedShift(σ)                         blockPlan.jl:752    the composition at a shift:
│     ├ _borderColumns!                         blockPlan.jl:824    each chunk's solve for the border's columns,
│     │                                         and its pieces Z, G, P
│     ├ _borderSystem                           blockPlan.jl:1094   the border's system (for the solves) and its
│     │                                         own block (for the count)
│     └ _arrowBlock, _arrowCount                blockPlan.jl:882, 934   the count: each chunk factored with the
│                                               border's columns on it (_eliminated, _takenOff), with a bound on
│                                               all that was rounded; again in twice the precision where that
│                                               leaves it open (_arrowCountAgain, _eliminatedAgain)
└ _definiteCheck(DirectEigen)                   direct.jl:353   (whole, no span)
  ├ _bracket, _widen                            direct.jl:760, 1013
  ├ bisection, or _acceleratedBisection → _acceleratedSearch      direct.jl:819, 862
  │ └ each step: structureAt(σ) → _shifted, _partition, _borderedSystem, _inertiaCount
  └ _inverseIteration → _ladderIteration        direct.jl:1071, 1110
```

On the subset-sum and cut instances profiled, this branch is where a direct dual solve spends 64 to 92 % of its time: the K × K eigendecompositions and the n × K products in the extended type that `_wallCount` makes at every count, in the pure-Julia backend (`restructure.md`, §2.1).

### 4.4 By products

```
solve! by ConjugateGradient                     solve/iterative.jl:20, 48
├ equalities → _heldSolve!                      solve/restricted.jl:208   the restricted quadratic PAP + σΠ
│                                               (_restricted, restricted.jl:70), then the same iteration on it
├ a span → _wallSetup, _wallSolve! → _spanSolve!    wall.jl:1134, 1223, 1239   the complement by _heldSolve!,
│                                               the span by its Schur complement
├ stiff columns → _stiffHeldSolve!              iterative.jl:1379   the stiff directions held as equalities
└ _keptCGSetup! → _cgSetup → _cgSolve!          iterative.jl:141, 215, 536
  ├ _cgIteration!                               iterative.jl:573   block conjugate gradients, a shrinking block
  ├ _deflatedCGSolve!                           iterative.jl:786   with the caller's directions deflated
  ├ _precondition!                              iterative.jl:1526  none, columns, the pointwise package, held
  └ _cgResult → _trueErrors, _residuals         solve/helpers.jl   the certificate: one more product a column

definiteCheck! by SplitLanczos                  splitCertificate.jl:182
├ PreconditionedLanczos                         iterative.jl:1592  _lanczosRun (2052): block Lanczos on a
│                                               congruence FᴴAF, _lowestRitzPair
└ _splitRounds                                  splitCertificate.jl:380   a cluster Q of soft directions:
  ├ _ritzPairs, _splitBlocks                    QᴴAQ and the residual block (host, hermitianEigen)
  ├ _liftedRun                                  splitCertificate.jl:438   Lanczos on A + τQQᴴ: γ, a lower
  │                                             bound off the cluster
  └ _splitBound → _bisectedBound                the bound on λ_min from the 2 × 2 block pencil
definiteCheck! by CarriedSplit                  splitCertificate.jl:306   the last certificate's cluster and γ
└ _carryStages → _spaceModel, _carriedBound     carried to the new multipliers by Weyl's inequality; a refresh
                                                (_liftedRun) or a fresh SplitLanczos where that fails
```

`WallComplement` (`wallComplement.jl`), the Davidson methods (`rules/davidson.jl`, `rules/shiftInvert.jl`, `rules/certified.jl`) and `filteredCertificate` (`certificate.jl`) are the other checks by products; the dual solve calls none of them.
Ten method names are five loops: block Lanczos on a congruence; the expansion of a space (V, AV) by a direction made from a Ritz residual, written three times; a scalar Lanczos on a filter; bisection on counts with Rayleigh quotient iteration; and Newton on the Rayleigh functional. `SplitLanczos`, `WallComplement` and `CertifiedDavidson` are certificates around the first.

### 4.5 The families' kernels

Every quantity of the full dual is a bilinear form of two homogeneous columns in each underlying constraint, ĥ₁ᴴQ̂ᵢĥ₂, taken for all i of a family at once from the family's data, never from n_f quadratics.

| operation | computes | file |
|---|---|---|
| `errors!(E, L, k, f)` | the point errors E_f (n_f × (1 + K)): each moment column with itself | ES:611 |
| `pairings!(P, L, k, f)` | P[i, 1+k, 1+l]: column k with column l | WA:231 |
| `crossPairings!` | the largest wall–wall pairing over i (the barrier model's packing report alone) | WA:154 |
| `errorsAlong!(dE, L, k, f, Z)` | the derivative of the errors along a motion Z of the factor | UN:110 |
| `gradientNorms!(N, L, k, f)` | ‖Q̂ᵢĥ‖² for each column | UN:169 |
| `underlyingQuadratic!(L, v)`, `directionQuadratic!(L, d)` | Σᵢ vᵢqᵢ over the underlying constraints, and Σ_f d_f R_f, each as one `Quadratic` in a scratch store | UN:~40–110 |
| `hessianColumns!(H, L, k, …)` | the columns [b_j − A_j x̃, −A_j Ŷ] of the free multipliers' representatives | ES:669 |
| `solve!(Z, L, k, G)` | Z = A_λ⁻¹G with the slot's kept setup (`_slotSolve!`, ES:1719, five exits), its columns refined as a direct solve's are where their terms cancel: at level two most of a dual solve's time since #34 | ES:266 |

Each of the first five dispatches on the type of `family.errors!` to a kernel for that structure (seven structures: Diagonal, Pointwise, Product, Rule, Scalar, Lifted, Definition). A structure's formulas are thus in three files: its data, update, combine and errors in `families.jl`, its pairings in `walls.jl`, its derivative and norms in `underlying.jl`.
The dual solve uses Diagonal, Product, Scalar, the real Lifted (of a Diagonal base) and Definition.

### 4.6 The wall sources and the barrier model

```
updateBarrier!(L, k; direction)    qcqp/barrierModel.jl:310   a wall direction arrives
├ _coverage                        :1022   how much of it the sources span already
├ _observeWall!                    :652    compaction when full, growth, _absorb! (Gram–Schmidt against the
│                                          host memory), _addSource!, _rescaleShares!
└ solve! of the anchor slot, recentreWalls!(only = :new)
recentreWalls!                     :426    the sources rotated to the Ritz vectors of (ŴᴴŶ, ŶᴴŶ)
├ _wallGrams, _wallRitz → _ritzPencil → _gramRange     WA:461–514   a Hermitian pencil by hand, two passes
└ _recombineModel! → _recombineSources!                WA:272   Ŵ ← ŴC, Ŷ ← ŶC, refined by a solve at times
consolidateWalls!                  :588    _truncateWalls! (sources whose share is spent), _packWalls!
                                           (several sources into one), _consolidateMemory!
shrinkWalls!                       :499    the budget and μ scaled down
wallCoverage, wallRitz, wallSources, wallCapacity, barrierBudget     reads
```

### 4.7 The quadratic's operations

```
applyA!(out, q, V)        quadratic.jl:950   → _applyStored! (2296): D·, _applyCouplings! (2221),
                                             per group _measure (2088: Uᴴ·) → multiply(C, ·) →
                                             _addFactorProduct! (2113: U·); → _applyRules!
hMul!(Ĝ, q, F̂)            quadratic.jl:905   → _hMul! (2317): the same walk on lifted arrays, with the top row
evaluate, pair, hPair     quadratic.jl:759, 797, 831   the energies: _diagonalEnergy, _couplingEnergy,
                                             _measure with β, _ruleEnergy; lazy centred sums (_sumOf)
weightedSum!(q, α, plan)  placement.jl:240   → _weightedSum! (905): vectors, offsets, groups, couplings, rules
normBound(q)              quadratic.jl:1008   Gershgorin rows of the pointwise part + _factoredNorm (2404):
                                             the largest eigenvalue of the groups' balanced Gram, by chunks
spectrumBounds(q)         quadratic.jl:1051  _pointwiseBounds + _factorBounds (1108): the whole Gram, dense
ontoEqualities!(X, proj)  solve/helpers.jl:158   X ← X − F(FᴴF)⁻¹(FᴴX + φ): one host round trip
embed, retract            placement.jl:50, 99    a quadratic on more blocks, or on fewer
```

`_measure` and `_addFactorProduct!` are the two leaves of all factored work: each loops over the runs of rows that a group and an array share (`_sharedRuns`, `blocks.jl`) with one backend `multiply!` a run.

### 4.8 The backends

```
linearAlgebraBackend(arrays...)    linalg/backends.jl:68   chosen from storage and element type
├ any array on a GPU                           → DeviceBackend   products on the device; the rest on the host
├ strided arrays of one machine float type     → FaerBackend (default) or LapackBackend
└ anything else (Twice64, BigFloat, mixtures)  → JuliaBackend    triple loops, cyclic Jacobi, Bunch–Kaufman
```

| routine | used by |
|---|---|
| `multiply!`, `multiply` | everything (about 250 lines call it) |
| `innerProduct` | the energies of `quadratic.jl` |
| `factorLU`, `solveLU` | the bordered matrix's solves, the equalities' Gram, small host systems |
| `_factorLBLt` | the bordered matrix's inertia count |
| `hermitianEigen`, `hermitianEigenvalues` | the compression, the norm bounds, every small projected problem, S̃ |
| `hermitianInertia`, `choleskySolve`, `isPositiveDefinite` | no caller in `src` outside the rule kits and the tests |
| `_amdOrder` | the ordering of the pointwise part's sparse factorization |
| `_pivotedFactor`, `_inertiaCertificate`, `_certifiedInverse`, `_eigen2` (one Julia code for every backend) | the compression's core, the count's certificate, a chunk's inverse with its bound in a composition's count, pairs |
| `_addTwiceTimes!` (in `solve/bordered.jl`, not in `linalg/`) | the product of a matrix in the working precision with one in twice it, double-word arithmetic written out: the counts formed again; the reference backend's `multiply!` does not use it |

The sparse LBLᴴ of the pointwise part (`pointwise.jl`, about 650 lines of analysis and numeric factorization by fronts) is in effect a fifth, host-only engine; subset sum's quadratics, which have no couplings, never reach it.

### 4.9 What subset sum does not reach

| code | lines | serves |
|---|---|---|
| `rules/` | 6 689 | operators known by their products: the photonic programs; `rules/conformance.jl` (776) is the kit a rule's author runs |
| `mixed.jl`, and the mixed branches elsewhere | 896 and more | real and complex coordinates in one quadratic |
| the sparse factorization of `pointwise.jl`; the pointwise and rule families; the complex and rule lifts | roughly 1 500 | couplings; photonic constraint families |
| `WallComplement`, the Davidson methods, `filteredCertificate` | about 2 600 | other checks by products, with and without rule parts |
| stores and folds (`compress!`, the ν multipliers) | about 150, and two arguments of every `combine!` | a program that keeps a past: the design's reserve |
| the barrier model's packs and host memory | 500 to 700 | a wall model that outgrows its room: never met in the measured solves |

## 5. Where the trees meet

The same mechanism appears in several branches above. Each is one concept that the code writes more than once; `restructure.md` (§2.3 and §3) takes them up one by one.

### 5.1 A's structure at a shift

"Factor the pointwise part at σ, compress the groups, partition, form the bordered matrix, count, and solve with it" is the unit of every direct method. No type holds it. It is assembled by hand in `structureAt` (direct.jl:832), `solverAt` (direct.jl:1083), `_directSetup`, `_borderedShift` (blockPlan.jl:752), `_composedCount` (blockPlan.jl:1298), `_wallShifted` (wall.jl:988), `_packageSolve` (rules/davidson.jl:576) and `_shiftSystems` (rules/shiftInvert.jl:501); the bordered matrix itself in `_borderedSystem`, `_borderSystem`, `_arrowBlock` (a chunk's with the border's columns among its own) and, as a correction of the first, `_coupledSystem`.

### 5.2 A basis of a small subspace and the operator on it

"Orthonormalize a tall block with a rank decision, project an operator onto it, solve the small Hermitian (generalized) eigenproblem" is written about twenty times, each with its own threshold and scaling:

| where | functions |
|---|---|
| Quadratics, the solves | `_orthonormalize`, `_orthonormalAgainst`, `_reprojected`, `_offSpan!` (solve/helpers.jl), `_orthonormalColumns` (iterative.jl:983), `_columnQR` (direct.jl:1297), `_rayleighRitz`, `_ritzPairs`, `_spaceModel`, `_spanBlocks`, `_wallBasis` |
| Quadratics, the walls | `_gramRange`, `_ritzPencil`, `_wallRitz` (walls.jl), `_gramSchmidt`, `_orthonormalBasis`, `_aggregateSplit`, `_packWeights` (barrierModel.jl) |
| the dual solve | `_orthonormalSpan` (state.jl:678), `_gramRoot` (fullDual.jl:384), `_onSources` (wall.jl:475), `_restrictedPencil` (cap.jl:127), `_faceRows` (fullDual.jl:325) |

The dual solve's five call Julia's `LinearAlgebra` directly (`eigen`, `svd`, pivoted `qr`, `cholesky`), as does all of its dense algebra in the multipliers: none of it goes through the backends.

### 5.3 Directions taken out of an operator

Four mechanisms remove directions from A before a solve or a check: equalities of the quadratic's own (`Equalities`, `EqualityProjector`); the wall's span (`wall` keyword: `_heldToSpan` writes it as equalities, the best reuse in the code); stiff columns held as equalities (iterative.jl:1019–1505); and the deflation of a caller's directions inside conjugate gradients (`_deflatedCGSolve!`). The first three are one mechanism with three hand-written ways back to the full solution (`_heldResult`, `_spanSolve!`, `_addHeldSolution!`); the fourth is used only by the dual solve's option by products.

### 5.4 The setup of a solve and its verbs

Three direct setups (`_DirectSetup`, `_ChunkedSetup`, `_WallSetup`) and the kept iterative one (`_CGKept`) answer the same dozen questions (`_setupSolve!`, `_setupCorrection!`, `_setupCheckStart`, the counts, the norm, the span, the error), an interface that no file declares. `SolveSetup` is the caller's handle on one of them, validated by five predicates (`_isSetupOf`, `_sameSetup`, `_servesCG`, `_sameSpan`, `_sharesCompression`).

### 5.5 Whole, by chunks, with a border, with a span

| | solve | split solve | count | check |
|---|---|---|---|---|
| whole | `_setupSolve!` (direct) | `_splitSolve!` (hessian.jl:97) | `_inertiaCount` | `_definiteCheck` |
| chunks | loop over chunks | loop | sum of counts | `_chunkedCheck` |
| chunks and a border | `_composedSolve!` (blockPlan.jl:1156) | `_composedSplitSolve!` (1270) | `_composedCount` (1298) | `_borderedCheck` (1322) |
| the wall's span | `_setupSolve!` (wall.jl:295) | `_splitSolve!` (wall.jl:910) | `_wallCount` | `_wallCheck` |

The loop over chunks is written four times (blockPlan.jl:330, 561, 1172, 1278), and three more in `_borderedShift`.
A composition's count is not composed from the chunks' solves: it is the count of an arrow of bordered matrices, each chunk's with the border's columns on it (`_arrowCount`), which a solve that has lost a direction cannot mislead. The composition still makes the chunks' solves and the border's system at every shift, for the solves that may follow.

### 5.6 A certificate at every level, and values computed again

A solve by products nested four deep (stiff columns, the span, equalities, the iteration) computes a true-error certificate at each level and reports the outermost. `certificates` forms the gradient and drops it, and the dual solve's `_readSlot!` then calls `gradient!`; the dual solve calls `certificates` at ten sites, several of them at an unchanged point. A walled count decomposes S̃ once for its eigenvalues and again for its vectors. A count through a composition solves each chunk for the border's columns, which only a solve reads.

### 5.7 Host and device

The Lagrangian's arrays live on its device; the dual solve's own algebra is on the host in Float64. One product of the full dual's Hessian (`regularProduct!`) moves an n × (1 + K) block across four times, the wall factor (`_wallFactor`) moves r motions up and their derivatives down, and the extended-precision parts of a walled solve and count (Ṽ, AṼ, S̃, r) are formed on the host in Double64 whatever the device.

### 5.8 Twice the working precision

Five users, each with its own helpers: the refinement of cancelled solutions (`refinement.jl`), the wall's span (`wall.jl`: `_wallParts`, `_wallRefined`), the columns' basis, the refined certificates (`evalSlots.jl`: `_refinedBounds`, `_refinedEnergy`), and the counts formed again, a composition's among them (`bordered.jl`: `_formedAgain`, `_formedTimes`; `blockPlan.jl`: `_arrowCountAgain`). They share `_extended`, `_inPrecision` and `_projectorIn` (refinement.jl:714–777), and all run through `JuliaBackend`, the "reference" backend, but for the last, whose products go by a kernel of their own (`_addTwiceTimes!`).
Above them, the playground keeps a whole Lagrangian in that precision for its counts under the margin (`_ownLagrangian`).
The type is `Twice64` since 2026-12-28, the package's own around MultiFloats' `Float64x2` (the notes' §8, "The extended type's arithmetic"), where it was DoubleFloats' `Double64`; `extendedType(T)` names twice the precision of any element type.

## 6. Sizes and dependencies

### 6.1 Files

Lines and methods; a star marks a file that holds several subjects (`restructure.md`, §2.5).

| Quadratics | lines | methods | | Quadratics | lines | methods |
|---|---|---|---|---|---|---|
| `types.jl` | 3 329 | 29 | | `solve/interface.jl` | 674 | 41 |
| `quadratic.jl` * | 2 565 | 147 | | `solve/methods.jl` | 553 | 11 |
| `qcqp/families.jl` * | 2 310 | 126 | | `solve/direct.jl` * | 1 599 | 81 |
| `qcqp/evalSlots.jl` * | 2 216 | 85 | | `solve/compression.jl` | 480 | 21 |
| `blockPlan.jl` * | 2 313 | 95 | | `solve/bordered.jl` * | 1 068 | 61 |
| `solve/iterative.jl` * | 2 150 | 78 | | `solve/columnBasis.jl` | 1 163 | 57 |
| `placement.jl` * | 1 761 | 97 | | `solve/refinement.jl` | 950 | 37 |
| `qcqp/barrierModel.jl` | 1 708 | 61 | | `solve/restricted.jl` | 448 | 14 |
| `solve/wall.jl` * | 1 551 | 64 | | `solve/helpers.jl` * | 478 | 47 |
| `pointwise.jl` * | 1 498 | 62 | | `solve/hessian.jl` | 134 | 2 |
| `qcqp/lagrangian.jl` | 1 284 | 52 | | `splitCertificate.jl` | 782 | 23 |
| `qcqp/walls.jl` | 1 134 | 45 | | `wallComplement.jl` | 313 | 9 |
| `linalg/backends.jl` * | 1 035 | 73 | | `certificate.jl` | 150 | 5 |
| `mixed.jl` | 896 | 46 | | `linalg/` (five more files) | 1 361 | 128 |
| `blocks.jl` | 701 | 68 | | `rules/` (eleven files) | 6 689 | 419 |
| `qcqp/underlying.jl` | 692 | 29 | | `workspace.jl`, `Quadratics.jl` | 358 | 8 |

| playground `src/dual/` | lines | methods | | | lines | methods |
|---|---|---|---|---|---|---|
| `state.jl` | 861 | 53 | | `outer/coneSpan.jl` | 353 | 10 |
| `types.jl` | 737 | 3 | | `outer/restore.jl` | 338 | 9 |
| `wall.jl` | 603 | 37 | | `lifted.jl` | 313 | 5 |
| `outer/outerLoop.jl` | 414 | 9 | | `constraints.jl` | 271 | 16 |
| `outer/fullDual.jl` | 398 | 17 | | `inner/innerSolve.jl` | 232 | 5 |
| `outer/polish.jl` | 413 | 9 | | `outer/coneCG.jl` | 183 | 5 |
| `outer/lockIn.jl` | 357 | 8 | | `inner/cap.jl`, `inner/coneStep.jl`, `outer/generators.jl` | 328 | 12 |

### 6.2 Calls against the include order

Julia resolves names at run time, so a file may call one included after it; the order of `Quadratics.jl`'s includes is then no guide to the layers. The largest counts of distinct calls that go up the include order (names defined in one file only):

| from | to | calls |
|---|---|---|
| `solve/iterative.jl` | `solve/helpers.jl` | 54 |
| `rules/` | `solve/helpers.jl`, `solve/direct.jl`, `solve/bordered.jl` | 36, 30, 23 |
| `blockPlan.jl` | `solve/bordered.jl`, `solve/direct.jl` | 39, 30 |
| `solve/direct.jl` | `solve/helpers.jl`, `solve/bordered.jl` | 31, 23 |
| `quadratic.jl` | `rules/`, `mixed.jl` | 18, 16 |
| `solve/iterative.jl` | `solve/restricted.jl`, `solve/refinement.jl`, `solve/wall.jl` | 11, 8, 6 |
| `types.jl` | `solve/interface.jl` | 10 |
| `qcqp/lagrangian.jl` | `qcqp/barrierModel.jl`, `qcqp/evalSlots.jl` | 7, 5 |

So `solve/helpers.jl` is a low layer included late, `blockPlan.jl` holds solves that sit above the direct core and is included before it, and `rules/` is loaded in two halves around the solves.

### 6.3 What the extraction cannot see

Dispatch (a name's methods are taken together), functions passed as values (`any(Quad.holdsBasis, state.setups)`), and callable structs (a family's `errors!` field called as a function). By names, 1 417 of Quadratics' 1 536 are reachable from the dual solve; the true figure is lower (§4.9).

## 7. Drawing the map again

```
julia docs/codeGraph.jl OUT [path to subSetSum-playground]
```

writes the extraction into `OUT`: `methods.tsv` (every method: file, lines, signature, the names it calls), `edges.tsv` (from a method to a name), `external.tsv` (calls of other modules, `LinearAlgebra`'s among them), `types.tsv`, `consts.tsv`, `public.tsv`, `includes.tsv`, `outside.tsv` (uses in tests, experiments and documents) and `tokens.tsv`.
The tables of §1, §3.9 and §6 are read off these; the trees of §3 and §4 were written by reading, each node checked against a method's row.
After the restructuring the tables are read off again and the trees follow the new files; the students' artifact is then this document with the trees made navigable.
