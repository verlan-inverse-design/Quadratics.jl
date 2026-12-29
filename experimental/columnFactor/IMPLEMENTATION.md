# Implementing the column factor

**New code: 359 lines** of the 399 code lines in `columnSolve.jl` (the rest
of the file is comments). The other 40: 21 copy the first half of
`_decomposedForm` (to be split out, not duplicated), 18 are the
`smallSet = :columns` option (measured, not to be lifted), 1 is the module's
alias. About 55 of the 359 are glue around package functions. References are
to `src/solve` at 6279936 (PR 45); numbers are from the scripts named
(efficiency cores; README.md, "Second round").

## The pieces

| Piece | Label | Package functions; what it replaces or joins |
|---|---|---|
| Basis, unit columns, R̃, β̃ | reused as it is | `_evenColumns`, `_equalitiesBeside`, `_basisParts`, `_groupBasis!`, `_onUnitColumns`, `_leftRounding`, `_supportRows`, `_columnScales`: the calls of `_solvedForm` → `_onColumnBasis` → `_foldedGroup`. The factor branches off after the basis; it joins `_solvedForm`. |
| W = R̃CR̃ᴴ, f = R̃Cβ̃, wide, entries zeroed to their rounding | reused with a change | `_decomposedForm` lines 1488–1504, split out (`wideCore`) and called by it before `_completedSquare`. The nine lines match the prototype to the digit. `_coreOnBasis` stays for the package's path. |
| Groups stacked on all rows | new, 22 lines | `_onColumnBasis` makes one basis a group; nothing stacks them. |
| Factor X = \|D\|^(-1/2)U′ = QT̂ | new, 57 lines | Nothing factors a tall, thin matrix (`_factorLBLt`, the pointwise and bordered factorizations are square; `_pivotedFactor` is a core's eigendecomposition). Thin products on a device, an m × m Cholesky factorization on the host (JLArrays: Q as the host's to 6.5e-16). |
| J = sign(D), K = QᴴJQ | new, 2 lines | |
| Small system (I + SK)z = −T̂(Wg + f) | new, 71 lines | Replaces, for these quadratics, `_compressed`, `_borderedSystem` and `_smallSolve`: order k (the basis's rank) for \|S\| + r, no core inverse. `_minres!` and CG do not serve: I + SK is not Hermitian where K ≠ I, and fl(I + S) is indefinite where cores have both signs. MINRES would need K⁻¹ + S, an \|LBLᴴ\| preconditioner and the wide type. |
| S = T̂WT̂ᴴ, wide | reused as it is | `_addTwiceTimes!`, twice (14 lines of glue). |
| Rounds, wide residuals | reused as it is + about 35 new | `_refinedErrors` (host); new: `wideErrors` (device) and the loop. Joins refinement.jl's second pass (`_refineCancelled!`, `_refinedTogether`): the same errors, corrections through the factor. |
| Count, D ≻ 0, one group | reused as it is + 37 new | `_countWithin`, `_isCertain`, `_Count`, with τ and S's formation bound as `within(z) = τz + Ez`. New: τ (`certifiedCount`, floating point). Replaces `_negativeInertia` and `_certifiedNegativeInertia` here. |
| Small set \|dᵢ\| ≤ √ε·d_max | new, 4 lines | `DirectSolve`'s `smallDiagonal`; declined (`:smallDiagonal`). |
| Tolerances, statuses | reused | √ε; `:converged`, `:notConcave`, `:singular` as the package's. New: `:uncertified`, `:smallDiagonal`, `:unsupported`. |

## The order of the fallbacks

1. **Declined** (x nothing; the package's path): no D or D zero, equality
   groups, a small set. Couplings, rule parts, offsets and mixed quadratics
   were not built (couplings: README, finding 9).
2. **Factor**: CholQR2, shifted CholQR3, Householder on the host. Before
   rounds, on diagonals spread up over 8 to 16 decades, Householder had
   median 8.8 to 4070 ε and worst 1.1e5, CholQR2 3.9 to 10.4 and 40.
3. **Small system**: Cholesky's factorization of fl(I + S) with plain
   refinement (K = I; at most 10 steps, each at most half the last); LU
   with GMRES (at most 60 steps, to 4 eps of the wide type); LU in the
   wide type; `:singular`.
4. **Rounds** on every path, at most 4, each kept where the next correction
   is at most half of it. With no test, a stack with more columns than rows
   went from 4.4 to 757 ε. With the residual as the test, the own points
   went from 0.49 to 64 ε.
5. **Count**: certified or nothing; nothing for several groups or D ⊁ 0.

## What stays, and what the package holds

What stays: `_solvedForm`, the basis, `_completedSquare`, the bordered
system for all that is declined, the dense extended solve as the last
resort, `SolveResult`, `statusCounts` (the status where the factor has no
count). The package already holds the bases and Gram matrices across solves
(`_HeldBasis`, `_KeptGram`, `SolveSetup`), C, β and D. The factor (Q, T̂, K)
depends on D, so it is formed again whenever D or σ moves.

## Costs

README.md, finding 10 (`costFinal.jl`). Without the count, 1.14 to 1.31
times `solve(q)`, of which the basis is most. The count costs 3.4 to 8.5
times `solve(q)`, by operation count mostly in the certificate's two wide
products over the rows (QᴴQ, X − QT̂, generic arithmetic; not profiled).
`_addTwiceTimes!` would take them; not done. Work: O(nk²) for the factor, O(nk) for each solve and each
round, O(nk²) wide plus O(k³) wide for the count. The bordered system is
O(nr²) plus a dense system of order \|S\| + r.

## What PR 46 and PR 47 change

- **PR 46** (3d4c301). `_Structure{F, C, S}` and `_structureAt`
  (src/solve/direct/shifts.jl): the factor becomes a fourth kind of
  structure at a shift (Q, T̂, J, K and fl(I + SK)'s factorization), chosen
  in `_structureAt`. Declined quadratics go to `_borderedMatrix`; the factor
  is held where `_splitSolveCertified!` and src/solve/setups.jl hold setups.
- **PR 47** (1dff7ff). The wide type becomes `Twice64`, public as
  `extendedType(T)`, which `wideType` already reads where it exists.
  `_addTwiceTimes!` keeps a `Twice64` method. PR 47's plan has the kernel
  round a term by 21u², where `wideUnitOf` takes 20u² from the notes at
  6279936: take the supplier's bound. No code here names the double-word
  type.

## Decisions for Sean (listed, not made)

1. Make the factor the default for what it covers, or offer it as a method
   option.
2. The small set: decline it (as now), or build the bordered composition
   in (w, x_S), w = z + V_Sᴴx_S, V_S = U′_S T̂⁻¹:
   [I + S, −V_Sᴴ; −V_S, D_S + V_SV_Sᴴ] (derived for K = I, not built). The
   unit-column composition (`:columns`) reached 5.4e6 ε (the package: 2.9).
3. A count for D ⊁ 0: i₋(A) = i₋(J) − i₋(K) + i₋(K⁻¹ + S). It was exact on
   234 of 234 shifted points as a diagnostic, and has no certificate yet.
4. Several groups: rounds (as now) or one basis across groups.
5. Rounds on every path (as now) or only where needed. Each costs one wide
   residual and one solve. They took a spread diagonal from 47 to 0.2 ε
   and the shifted points from 268 to 0.48 at worst.
6. Householder as the last rung, or decline there.
7. Floating-point norms for the certificate: 306 of 1414 counts certified,
   against 352 with BigFloat, all the difference at gaps of 1e-14 to 1e-13.
8. **The guard, a limit as it stands.** √ε·d_max catches s = 12 and 16 on a
   diagonal 10^(−s·rand) under the families, but not s = 8 (one of ten
   declined): 4860 ε at worst
   (the package 670, median 0.19 to 0.25). The loss is the elimination's
   cancellation between D⁻¹b and the correction where dᵢ is small against
   its coupling. The guard also declines 138 of 180 programs whose diagonal
   spreads up over 8 to 16 decades, which the factor solved within 40 ε.
   Test the cancellation instead (the package's `smallPivot` or
   `_cancellation`) and send those rows to the small set. Not built.
