From the fan-out session, for the session on the solve. The proposal "The
columns' basis after PR 45" (Sean's chat agent's note and its notebook on
cost), checked on the package at PR 45's head, 6279936, by a research
sub-agent of this session at Sean's request, in two rounds: the proposal
against exact references (Part II below), then, at Sean's word ("This will
be a substantial new add for the restructuring agent; complete the work
needed for implementation as far as you can", and of how: "wherever
possible we want to reuse existing code"), a reference implementation that
calls the package's own functions where they serve (Part I). Nothing under
src/, test/ or docs/ is touched.

SEAN'S WORD ON IT (2026-12-28, evening): "The column factor looks somewhat
promising, but I don't like the guard degeneration, or fact that it's
bringing new cost. We would need to check if the improved accuracy
manifests itself in actual dual runs." So it is NOT for building now: it
stays in experimental/ as a studied option, and a third round, the factor
inside the playground's dual solves, is under way. I.4 is the guard, I.3
and II.9 the cost.

WHERE
  Quadratics, claude/fan-out-study from 89569aa on:
    experimental/columnFactor/columnSolve.jl        the reference (module
                                  ColumnSolve, `columnSolve(q)`: a Quadratic
                                  in; x, a status, the count or nothing, and
                                  what was done, out)
    experimental/columnFactor/columnSolveTests.jl   its tests, 209 assertions,
                                  in the shape of a package test file
    experimental/columnFactor/IMPLEMENTATION.md     each piece labelled
                                  (reused as it is / reused with a change /
                                  new), the functions of src/solve it calls
                                  or would replace, the order of the
                                  fallbacks, what PR 46 and PR 47 change, and
                                  eight decisions left to Sean
    experimental/columnFactor/README.md             the findings of both
                                  rounds, the tables, the method, what is open
    experimental/columnFactor/columnFactor.jl       the first round's
                                  prototype (module ColumnFactor)
    experimental/columnFactor/results/              the records
  The scripts run at 6279936 (they call _evenColumns, _basisParts,
  _groupBasis!, _onUnitColumns, _leftRounding, _addTwiceTimes!,
  _refinedErrors, _countWithin), not on the branch's own base.
  Errors are |x^ - x| / (eps |x|) against the exact solution of the
  quadratic as stored (BigFloat), the references validated on a program
  whose answer is known. sigma is a program's own first-order sensitivity
  to rounding of its columns, D and b.

WHAT I CHECKED MYSELF, BESIDE READING IT
  First round:
  - validate.jl, the harness's check on a program whose answer is known:
    all its checks pass here.
  - countReproducer.jl (II.6): its five lines, identical.
  - Twelve programs of the line of 32 rows and 32 families, run again
    with one BLAS thread as its runs were: identical to its records in
    all 38 columns but the two of seconds. With OpenBLAS's default
    threads instead, 10 of the 12 move in their figures (solve(q) on one
    program: 917 for 1237). The errors are in units of eps and follow
    the products' rounding; every table is of one BLAS thread.
  - The prototype's source, read in full.
  Second round:
  - columnSolveTests.jl run again by me: 209 of 209 pass (241 s on one
    efficiency core).
  - dSpread.jl (I.4, the limit) run again: its record of 40 programs,
    identical byte for byte; the figures of I.4 read from my copy.
  - That columnSolve.jl calls the package's functions it says it calls
    (read from its source; IMPLEMENTATION.md's table matches).
  - Not run again by me: the 1414 certified counts, the shifted points,
    the own points, the timings. Not read line by line: columnSolve.jl's
    359 new lines.

PART I. THE REFERENCE IMPLEMENTATION (second round)

I.1 WHAT IT IS
   For one group on the package's basis: unit columns U', the core
   W = R~ C R~' and the force f = R~ C beta~ in the wide type; J = sign(D),
   X = |D|^(-1/2) U' = Q T in the working precision, K = Q' J Q (the
   identity where D > 0), S = T W T', g = U'' D^-1 b; then
       (I + S K) z = -T (W g + f),    x = D^-1 b + |D|^(-1/2) J Q z,
   and for D > 0 the count is the inertia of I + S, certified.
   Its fallbacks, in order (IMPLEMENTATION.md, "The order of the
   fallbacks"):
   - declined, for the package's own path: no D or D zero, equality
     groups, a small set (|d_i| <= sqrt(eps) d_max, the package's
     `smallDiagonal`); couplings, rule parts, offsets: not built;
   - the factor: Cholesky QR twice; shifted Cholesky QR three times;
     Householder on the host;
   - the small system: fl(I + S K) factored in the working precision with
     residuals in the wide type (plain refinement where it is Cholesky's;
     GMRES otherwise or where refinement stops contracting); the system in
     the wide type last; `:singular` where that fails;
   - rounds of refinement on every path (the errors of q as given, in the
     wide type, by the package's `_refinedErrors`), at most four, each kept
     where the next correction is at most half of it;
   - the count: certified or nothing; nothing for several groups or D with
     negative entries.

I.2 WHAT IS THE PACKAGE'S, AND WHAT IS NEW
   Of its 399 code lines, 359 are new and about 55 of those are glue
   around package functions.
   Called as they are: the basis (`_evenColumns`, `_equalitiesBeside`,
   `_basisParts`, `_groupBasis!`, `_onUnitColumns`, `_leftRounding`,
   `_supportRows`, `_columnScales`); `_addTwiceTimes!` for S; the rounds'
   residuals (`_refinedErrors`); the count (`_countWithin`, `_isCertain`,
   `_Count`, with the factor's tau and S's formation bound passed as the
   perturbation `within(z) = tau z + E z`).
   Reused with a change: W and f are the first half of `_decomposedForm`
   (21 lines copied as `wideCore`): to be split out of `_decomposedForm`
   and called by both, not duplicated.
   New: stacking the groups on all rows (22 lines); the factor (57; nothing
   in the package factors a tall, thin matrix); the small system (71); the
   rounds' loop and the errors on a device (about 35); tau in floating
   point (37).
   Does not fit: the package's MINRES and CG (I + S K is not Hermitian
   where K != I, and fl(I + S) is indefinite where cores have both signs).

I.3 WHAT IT MEASURES (the tests and the scripts named in the README)
   - The reused pieces give the prototype's errors: within 1 eps or a
     quarter on 18 programs of the nine lines with the rounds off, to the
     digit on the programs checked by hand.
   - Several groups (153 `own` points of dual solves): median 0.21, worst
     0.54; solve(q) 0.61 and 554.
   - Shifted dual points with A indefinite (117 `joint` points, sigma at
     the median of d, the GMRES path with rounds): median 0.20, worst
     0.48; solve(q) 1.66 and 227.
   - The count without BigFloat, on the 1414 shifted programs: 306
     certified, none wrong (352 with BigFloat norms; the difference is all
     at gaps of 1e-14 and 1e-13; from 1e-12 up every count is certified).
   - On JLArrays the factor agrees with the host to 6.5e-16 and the whole
     solve gives 0.31 eps on one program of 64 rows and 16 families.
   - Cost without the count: 1.31, 1.14 and 1.26 times solve(q) at
     1000/28, 20 000/92 and 4000/303 (rows / reduced columns; efficiency
     cores shared with other work: ratios only), of which the basis is
     most. The count costs 3.4 to 8.5 whole solves as written: its
     certificate's two products over the rows are in generic wide
     arithmetic; `_addTwiceTimes!` would take them. Not done.

I.4 ITS LIMIT AS IT STANDS: THE GUARD ON SMALL DIAGONAL ENTRIES
   The factor itself always held (Cholesky QR twice on 40 of 40 programs
   up to a diagonal spread over 16 decades). What fails is the elimination
   x = D^-1 b + correction, which cancels where d_i is small against its
   coupling; rounds through the same elimination do not remove the loss.
   Families on D = 10^(-s rand), ten programs a spread, error in eps with
   every entry divided by (median, worst), and the package's solve:
       s = 4     6.0     30          the package 10      75
       s = 8     73      4860                    0.23    670
       s = 12    549     7.8e5                   5.9     29
       s = 16    4400    2.9e8                   9.7     252
   The guard |d_i| <= sqrt(eps) d_max declines every program at s = 12 and
   16 and ONE of ten at s = 8: the reference can return 4860 eps there
   without saying so. The same guard declines 138 of 180 programs whose
   diagonal spreads upward (1 to 10^s), which the factor had solved
   within 40 eps. So the guard is wrong in both directions: it should
   test the cancellation (the package's `smallPivot` or `_cancellation`)
   and send those rows to the small set. Not built. The composition with
   a small set that is derived but not built: the bordered one in
   (w, x_S), [I + S, -V_S'; -V_S, D_S + V_S V_S'] with V_S = U'_S T^-1.
   Taking the small set in as unit columns was built and is wrong for the
   solve (5.4e6 eps where the package has 2.9), though its counts were
   right: not to be lifted.

I.5 WHAT IS NOT BUILT
   Pointwise couplings (read: the package holds P - sigma = T D_T T' with
   D_T a real diagonal, `_PointwiseFactor`, and the groups in that basis,
   `_groupInFactorBasis`; the factor becomes X = |D_T|^(-1/2) T^-1 U' with
   J = sign(D_T); tau must then carry the factorization's
   `backwardError`). Rule parts (declined). A certificate for the count
   where D has negative entries (i_-(A) = i_-(J) - i_-(K) + i_-(K^-1 + S)
   for K invertible: exact at 234 of 234 shifted points as a diagnostic).
   The count's cost. Timings on the performance cores or a device.
   Complex and Float32 have two programs each.

I.6 ON STAGE 4 AND PR 47 (IMPLEMENTATION.md, "What PR 46 and PR 47 change")
   The factor would be a fourth kind of structure at a shift beside
   `_Structure`'s three, chosen in `_structureAt`; what it declines goes
   to `_borderedMatrix`. The wide type is read through `extendedType(T)`
   where the package has it; no code there names the double-word type.
   PR 47's plan has the kernel round a term by 21 u^2 where the reference
   takes 20 u^2 from the notes at 6279936: take the kernel's own bound.

I.7 DECISIONS LISTED FOR SEAN, NOT MADE (IMPLEMENTATION.md has all eight)
   The factor as the default for what it covers, or a method option; the
   small set declined or the bordered composition built; a count for D
   with negative entries; several groups by rounds (as now) or one basis
   across groups; rounds on every path or only where needed; Householder
   as the last rung or decline there; floating-point norms for the
   certificate (306 certified of 1414, for 352); and the guard of I.4.

PART II. THE PROPOSAL CHECKED (first round)

II.1 THE PROPOSAL HOLDS ON THE PACKAGE'S BASIS, WITH TWO GRAM MATRICES
   X = D^(-1/2) U' = Q T by Cholesky QR twice in the working precision
   (columns by stiffness), S = T W T' and (I + S) z = -T (W g + f) in two
   words, x = D^-1 b + D^(-1/2) Q z.
   - The notes' nine lines, 300 programs a line at 32 rows and 200 at 128:
     median 1.0 to 3.2, worst 3.6 to 19, never above 1.9 sigma. solve(q)
     on the same programs: 1.2 to 63 and 39 to 3409 (up to 213 sigma); the
     notes' second pass: worst up to 202.
   - The 457 joint points of dual solves: worst 68 (n = 12) and 32
     (n = 20), none beyond 10 sigma; solve(q) 542.
   - Householder's reflections as the factor are worse, by their own
     rounding: worst 12 to 48 on the lines. An exact QR rounded once gives
     1.3 / 7.3 at 32 rows and 32 families, so what is left is the factor.
   - Also within 2.6 sigma: cores of both signs (A indefinite), cancelling
     cores, a diagonal over four decades. Complex: worst 12. Float32 with
     Float64 as the wide type: 75 (one program, whose exact solution after
     the Float32 basis is itself off by 75). 1000 to 20 000 rows with up to
     311 reduced columns: worst 6.8.

II.2 THE SMALL SPACE MUST BE IN TWO WORDS, ALL OF IT
   W in two words rounded once: up to 21 on the lines, 5.6e7 at the
   points. W formed in Float64: 1.7e8 there. S rounded once before a
   Float64 solve: 321 on the lines, 5.7e6 at the points, 1e16 with cores of
   both signs. Without the coefficients' low word: 13 and 3210.

II.3 THE TWO WORDS CAN BE KEPT LOCAL: NO WIDE WORK OF THE ORDER m^3
   Factor fl(I + S) in Float64 and refine with residuals in two words
   formed by products with T and W.
   - Where A is positive definite it equals the wide solve within 5% in
     one or two steps, in all 3954 such programs.
   - Where A is indefinite that refinement FAILS in 69 of 743 programs (3
     to 40% a line). GMRES in two words, right-preconditioned by the same
     Float64 factorization, is within 1.85 times the wide solve's error in
     all 486 indefinite programs it ran on, in 39 steps at most.
   - Cost at m = 303: 1.3% of solve(q) for the refined path, 43% for the
     system in two words.

II.4 SEVERAL GROUPS ON SHARED ROWS ARE OUTSIDE THE PROPOSAL AS WRITTEN
   The dual solves' `own` points (three groups): the per-group forms,
   stacked, depend on each other (condition 1.8e16 to 7.4e18); Cholesky QR
   fails outright at 274 of 455 points, Householder alone is off by up to
   2.3e6. As the solver inside rounds of refinement whose residuals are
   those of the quadratic as given in Double64 it settles every point: at
   most 5.8 after one round, 0.33 after two (solve(q): 1.4e4 at worst).

II.5 A DIAGONAL WITH NEGATIVE ENTRIES
   61 of the 457 joint points have one or two. X = |D|^(-1/2) U' = Q T,
   K = Q' J Q with J = sign(D), (I + S K) z = -T (W g + f) by LU in two
   words, x = D^-1 b + |D|^(-1/2) J Q z: as accurate (section 1's figures
   include those points). No hyperbolic QR was needed.

II.6 COUNTS, AND ONE THING ABOUT THE PACKAGE'S OWN
   - The inertia of I + S is A's count in all 1920 case programs and 912
     points, as the package's is.
   - On 1414 shifted programs with an eigenvalue placed near zero: both
     right at every gap of 1e-15 of the shifted diagonal's scale or more;
     at 1e-16 I + S is wrong in 19 of 122 and the package in 4; below
     that both are near a coin toss.
   - The package returned an integer `negativeCount` at every one of
     those shifts, never `nothing`, and it differs by one from the exact
     count of the quadratic as stored at 261 of them (status
     :notConcave). countReproducer.jl has five. In three the package's
     form on its basis (`_solvedForm`) already has that count: the basis's
     rounding, which the developer notes put outside the certificate
     ("What a certificate covers"). In two (F = 8, seeds 38 and 29) the
     basis form has the stored quadratic's count and the package's count
     differs: the compression's rounding, which the notes also put
     outside, or the certificate. They were not told apart. Whether a
     caller can be misled by an integer there, and whether such a count
     should come back as `nothing`, is yours and Sean's.
   - A certificate for the count of I + S: tau = psi (1 + psi) with
     psi <= |Q'Q - I| + 2 |Q| |X - Q T| |T^-1| + (|X - Q T| |T^-1|)^2, no
     eigenvalue of I + S within tau of zero (two more inertias). It
     certified no wrong count of 1414, 78 of 80 at a gap of 1e-13 and all
     from 1e-12. Its norms were taken in BigFloat: a package needs them
     bounded in floating point.

II.7 WHERE solve(q) LOSES, MORE EXACTLY THAN THE NOTE HAS IT
   The package's basis with all after it exact: at most 0.58 on every
   line, 4.2 at the points: the basis of PR 45 is not at fault. But the
   package's own form on that basis, solved exactly, is already off by up
   to 202 (32 rows, 32 families) and 534 at the points: part of the loss
   is in forming the core on the basis in the working precision, before
   the small system.

II.8 WHAT DOES NOT WORK
   - A factor held from point to point where D spreads: one Gram matrix
     at the point on a held factor, D over four decades: median 12 to 366,
     worst 39 to 1578, against 2.9 to 5.3 and 6.2 to 17 at the point. A
     second Gram matrix at the point repairs it, and then nothing is
     gained by holding.
   - Handing the reduced form to the present bordered small system (U',
     W rounded once, beta' = W^-1 f): W is singular at 307 of the 457
     joint points.

II.9 COST (one program a size, one thread, efficiency cores: ratios only)
                              m = 28      m = 92       m = 303
                              1000 rows   20 000 rows  4000 rows
   solve(q)                   2.9 ms      282 ms       523 ms
   the basis                  0.66        0.80         0.82
   two Gram matrices          0.15        0.15         0.14
   the system in two words    0.08        0.02         0.43
   the refined path           0.018       0.001        0.013
   the prototype after the
   basis, refined path        0.26        0.20         0.31
   So the whole program is about 0.9, 1.0 and 1.2 times solve(q): the
   proposal buys accuracy at about no cost, and the basis itself, two
   thirds to four fifths of a solve, is untouched by it.

NOT TESTED IN EITHER ROUND
   Pointwise couplings and rule parts in D's place. Timings alone on the
   performance cores or on a device. The literature the note leans on
   was not checked against the papers. (The GMRES path on points of dual
   solves with A indefinite, open after the first round, is I.3's shifted
   points.)
