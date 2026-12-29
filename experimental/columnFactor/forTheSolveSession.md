From the fan-out session, for the session on the solve. The proposal "The
columns' basis after PR 45" (Sean's chat agent's note and its notebook on
cost), checked on the package at PR 45's head, 6279936, by a research
sub-agent of this session at Sean's request, in three rounds: the proposal
against exact references (Part II below), then, at Sean's word ("This will
be a substantial new add for the restructuring agent; complete the work
needed for implementation as far as you can", and of how: "wherever
possible we want to reuse existing code"), a reference implementation that
calls the package's own functions where they serve (Part I), then that
implementation inside the playground's dual solves (Part III). Nothing
under src/, test/ or docs/ is touched.

SEAN'S WORD ON IT (2026-12-28, evening): "The column factor looks somewhat
promising, but I don't like the guard degeneration, or fact that it's
bringing new cost. We would need to check if the improved accuracy
manifests itself in actual dual runs." So it is NOT for building now: it
stays in experimental/ as a studied option. I.4 is the guard, I.3 and
II.9 the cost.

THE THIRD ROUND, WHICH HIS LAST SENTENCE ASKED FOR, IS DONE (Part III, at
the end). With the factor taking the slot solves it covers inside the
playground's dual solves (288 solves of the dependent sets, and the
clocks' six small cases), no solve ends better, and no certified dual,
gap or residual improves. Its x is the exact solution rounded where the
package's has up to 3.7 eps, and nothing that was counted in the solves
moves by more than a change of rounding moves it. With the diagonal's
spread as its guard it let one x through that was 3.7e4 eps off; with its
rounds' own estimate as the guard nothing bad was seen. As it was joined
(after the package's solve, without the span) it doubles a dual solve's
seconds at twelve variables. The sub-agent's recommendation, which I
share after checking: not to hand it over.
SEAN, HAVING READ THAT (2026-12-29): "keep the column factor experiment in
the repository. by my reading it's not quite ready yet, but it could be
useful." So the folder stays as it is, a studied option and nothing to
build now; III.5 says what would have to come first if it is taken up.
AND ONE THING FOUND IN CHECKING THAT IS YOURS WHATEVER BECOMES OF THE
FACTOR (III.4): on main's source the dual solves of these sets turn on
the BLAS threads. One solve of the playground's own set does not
converge at the playground's own four threads and converges in 147 steps
at one; another takes 5279 steps at one thread and 212 at four.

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
    experimental/columnFactor/dualSolves.jl         the third round: the
                                  factor in the playground's dual solves
                                  (with dualSolveErrors.jl, dualSolveCase.jl
                                  and dualSummary.py; records in
                                  results/dual/, the control at four BLAS
                                  threads in results/dual/blas4/)
  Playground, claude/fan-out-study:
    experiments/pathByBlasThreads.jl                III.4's reproducer, with
                                  ten records pathByBlasThreads-*.txt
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
  Third round:
  - Its table recomputed from the records by a parser of my own: every
    end, sum and count agrees (two medians of the control differ in the
    second digit, by how its solves that did not converge are counted).
    Its paired step changes by width, its counts and refinements and the
    guard's 22 declines of 34157: recomputed, as it has them.
  - Seven of its runs again: own12s5 at 1e-6 as shipped, with the factor
    and guarded; joint12s13 at 1e-6 with the factor; joint12s12 at 1e-6
    as shipped: identical to its records in every field but the seconds,
    the best certified dual to all its digits. The control on joint12s12
    gives 91 and 100 steps for its 93 and 95: its noise is drawn in the
    order of a process's solves.
  - columnSolveTests.jl after its change of columnSolve.jl: 209 of 209
    pass (297 s).
  - The exact errors of its 93 slot samples computed again
    (dualSolveErrors.jl on its serialized samples): identical.
  - Its shipped mode against the playground's own script: the same to
    the last digit at the same BLAS threads, and not at the round's one
    thread against the playground's four, which is how III.4 was found.
    Then the shipped mode at four BLAS threads on all 294 solves, as a
    second control (III.3, 3), and the three solves of III.4 by the
    playground's script alone, on main's source and on stage 3's.
  - Not run again by me: the 30 column samples' errors, the guard's
    statistics over the 41176 quadratics, the cost's split. Not read
    line by line: dualSolves.jl's 422 lines (its hooks were read, and
    its shipped mode tested as above).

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

PART III. IN DUAL SOLVES (third round)

III.1 WHAT WAS RUN (dualSolves.jl; records in results/dual/)
  The sets of the playground's experiments/dependentConstraints.jl as that
  script solves them: own and joint at its three widths, seeds 3 to 20,
  both starts (108 solves a set); parts (72); and the clocks' six small
  cases at their first start. Quadratics at 6279936, the playground at
  e9b3623. One Julia thread and ONE BLAS THREAD a process, where the
  playground's scripts set four (III.4), up to eight processes at once on
  the efficiency cores: seconds are ratios at best.
  The package's two slot solves, solve!(L, slot) and solve!(Z, L, slot, G),
  are defined again from their own text, as faceSources.jl's hooks are.
  After the package's solve the factor solves the slot's quadratic as
  given, wherever it covers it, and overwrites x, the wall's fields
  Y^ = A^-1 W^ and the caller's Z = A^-1 G (the Hessian's and Newton's
  columns). The setup, the counts, the status and the checks stay the
  package's; the dual solve never asks the factor for a count.
  Four modes:
    shipped   the hooks note the quadratics and change nothing
    factor    as above
    guarded   the factor declines a solve where its rounds' own estimate
              of the error (the last correction formed, relative to |x|)
              is above 4 eps, and the package's solution stands
    jitter    a control: the package's solutions moved by 1e-14 relative
              in each entry (45 eps; the factor's own changes to an x are
              5e-15 at the median)

III.2 THE TABLE (sums over a set's solves; the gap's median in units of the
  gap asked; "counts": points decided by a count under the margin;
  "refines": the certificates' refinements)
                    ends                   steps checks counts refines  gap
   own    shipped   108 converged          11977  13641     75       7 0.56
          factor    107; 1 in the polish   11346  12738    104       1 0.56
          guarded   108 converged          11321  12678     76       2 0.56
          jitter    108 converged          12303  13791     83      53 0.55
   joint  shipped   108 converged          17281  19179    526      29 0.56
          factor    107; 1 in the polish   11306  13146    229       8 0.56
          guarded   108 converged          11297  13033    159       5 0.56
          jitter    107; 1 at resolution   13006  14970    154      72 0.55
   parts  shipped   72 converged            8182   9017     93       7 0.61
          factor    72 converged            8685   9523    102       6 0.78
          guarded   72 converged            8682   9490     87       6 0.72
          jitter    72 converged            8118   8964     91      56 0.68
   clocks shipped   6 converged              592    740      0       0 0.46
          factor    6 converged              622    792      0       0 0.46
          guarded   6 converged              622    792      0       0 0.46
          jitter    4; 1 `rounding`,         464    685      0       0    -
                    1 `stalled`
  joint's shipped line holds one solve of 5279 steps and 379 counts
  (joint12s12 at the width 1e-6, first start), which each other mode takes
  in 91 to 96 steps: III.4. Without it the line is 12002 steps and 147
  counts, and the comparisons below leave it out.

III.3 WHAT IT SHOWS
  1. No solve ends better with the factor, and two end worse. The factor
     ends own12s5 and joint12s13 (both at 1e-6, second start) in the
     polish with a moment that failed (residuals 1.7e-7 and 5.0e-8), where
     shipped converges; its largest change to an x in those two solves was
     2e-15 and 6e-15, rounding's size. The control fails one other solve
     of the dependent sets and two of the clocks' six, and the shipped
     solve itself fails one at four BLAS threads (III.4): ends at the
     rate of one in a hundred turn on rounding here, whatever its
     source. Guarded, all 294 converge.
  2. The certified dual and the gap do not improve. The best certified
     dual moves by about 1e-10 relative at the median under the factor
     and as much under the control (the sub-agent's figure, not
     recomputed); the gap's medians are the table's; the kept moments'
     residuals are under the feasibility tolerance in every mode.
  3. Steps, paired solve by solve against shipped, the control in
     brackets:
                  all widths        1e-4            1e-5            1e-6
       own      -5.3% (+2.7%)   -4.8% (-0.1%)   -4.0% (-1.8%)   -6.8% (+9.1%)
       joint    -6.6% (+7.6%)   +1.3% (+6.4%)   -6.2% (-0.3%)  -13.5% (+15.6%)
       parts    +6.1% (-0.8%)   -0.1% (+0.3%)  +19.4% (-0.0%)   -0.8% (-2.5%)
     (parts' +19.4% is one solve, zero12s5 at 1e-5, second start: 112
     steps to 492; without it parts is +1.5%.) The clocks' six: 622 steps
     for 592. Fewer steps in 65 solves of own and more in 38; 58 and 44
     in joint; 31 and 35 in parts. With the guard the same to a few
     tenths of a per cent.
     A second control changes nothing in the code: the same shipped
     solves at four BLAS threads, the playground's setting, in place of
     the round's one (III.4; results/dual/blas4/, all 294 pairs). Steps
     at four against one:
                  all widths     1e-4      1e-5      1e-6
       own          -3.1%       +0.1%     -3.7%     -5.4%
       joint        +2.9%       +2.1%     +2.0%     +4.5%
       parts        +0.5%       +0.1%     +2.2%     -0.9%
     without three solves that it moves by far more (III.4: 147 steps to
     15000, 5279 to 212, 167 to 457). No solve of the dependent sets takes
     the same path at one and at four BLAS threads; two of the clocks' six
     do. So the factor's 5 to 7% fewer steps are of the size of what a
     change of rounding alone does to these solves, in either direction:
     the steps do not show its accuracy.
  4. Refinements fall a little, counts under the margin rise, and the
     guard takes the rise away.
                    refinements                 counts under the margin
                 shipped factor guarded jitter  shipped factor guarded jitter
       own             7      1       2     53       75    104      76     83
       joint          16      8       5     72      147    229     159    154
       parts           7      6       6     56       93    102      87     91
     (joint without the long solve.) The certificates react to errors of
     45 eps: so moved, the solutions are refined four to eight times as
     often. Between the package's x (3.7 eps at most where sampled) and
     the factor's the difference is small beside what the BLAS threads
     do: shipped at four threads, the refinements are 4, 10 and 7 and
     the counts 70, 77 and 98. The factor's rise in counts is at the
     width 1e-6 (own 55 to 94, joint 136 to 221) and comes from its
     column solutions, which the guard declines (7).
  5. x at the dual points, against the exact solution (BigFloat;
     sampleErrors.tsv, whose 93 lines of slot samples I computed again:
     identical). Where the diagonal's spread is between sqrt(eps) and
     1e-4, the open range of I.4: 25 samples of the dependent sets, the
     factor's x the exact solution rounded in every one (0.09 to 0.25
     eps), the dual solve's own x 0.67 eps at the median and 3.7 at
     most (the package's solve(q) alone, without the dual solve's setup
     and span: 31 and 404). The clocks' sums: the exact solution is
     representable and the factor returns it; the dual solve's x has up
     to 1.8 eps. The factor's only two changes above 1e-12 are in one
     program, own12s4 at 1e-6, both at spreads that the guard of I.4
     calls safe: at the first start the package's x was 2.2e4 eps off and
     the factor's is right; at the second the factor's is 3.7e4 eps off
     and the package's is right (D has negative entries there, the small
     system is as singular as A, cond 4e16, and every round was refused).
  6. The guard. Of the 41176 quadratics handed to slot solves in the
     shipped runs the spread is at least 1e-4 in 41111 and in the open
     range in 65; none is declined. So the regime of I.4 is rare in these
     solves and harmless where it occurs (5), and the one bad answer came
     where that guard sees nothing. What marks it is the rounds' own
     estimate: 4.6e4 eps for an error of 3.7e4, and equal to the error
     (at most 0.25 eps) on the 80 samples where x is correctly rounded.
     With the estimate as the guard (decline above 4 eps) the factor
     declines 22 of 34157 slot solves, and the two polish failures and
     the rise in counts are gone.
  7. The column solves vouch less. Of 8.1 million right-hand sides (the
     fields and the Hessian's and Newton's columns) 0.9 to 1.4% end with
     the estimate above 4 eps, half of those above 1e-12 (the
     sub-agent's figures). Exact errors on 30 of them, all of
     own12s5 at 1e-6, second start: the factor's z is off by 764 to
     1.5e8 eps; the package's own z is off by 1e5 to 2.2e7 eps in 19 of
     the 30 and correctly rounded in 11.
  8. Cost. A dual solve at twelve variables takes about twice the
     seconds with the factor, guarded or not (medians of a solve: own
     2.1, joint 2.2, parts 1.9 times; the clocks' cases 1.08). Both
     solves run in these numbers, the package's and then the factor's;
     with the package's slot and column solves taken out it is still 1.6
     to 2.1 times. The factor forms its basis again at every solve,
     ignores the wall's span (99% of the slot solves came with one), and
     rides on a setup the package still builds for its counts. Its own
     solves cost 3.6 to 4.3 times the package's at twelve variables and
     0.17 times on the clocks' cases (to 81 variables). All of it on
     shared efficiency cores, one thread: ratios only, and not checked
     by me.

III.4 WHAT THE RUNS SAY OF THE SHIPPED DUAL SOLVE (yours whatever becomes
  of the factor)
  The third round ran at one BLAS thread; the playground's scripts set
  four. Checking its shipped mode against the playground's own script
  (the same to the last digit of the dual at the same BLAS threads)
  showed that the thread count alone moves these solves, and three of
  them a long way. Quadratics at 6279936, whose src/ is main's at
  917282d; the playground at e9b3623; four Julia threads; one machine
  (i9-12900K, Julia 1.13.5, faer):
                              four BLAS threads      one BLAS thread
    own12s9, width 1e-4,      15000 steps, ends      147 steps,
      second start            `steps`, the moment    converged
                              failed
    joint12s12, 1e-6,         212 steps              5279 steps, 53 outer
      first start                                    passes, 379 counts;
                                                     converged
    parts12s3, 1e-6,          457 steps, 74 counts;  167 steps, no count;
      second start            converged              converged
  a. The first is at the playground's own setting, with no hook or option
     of this study in it:
         SEEDS=9:9 julia --project=experiments --threads=4 \
             experiments/dependentConstraints.jl own
     At 7125d3e (stage 3, before pull request 45) the same solve ends
     `polish` with a failed moment after 2955 steps, so the failure is
     not that pull request's. The playground's records of the set at
     9ea63fb and 40f12b2 (dependentConstraints-<commit>.txt, four Julia
     and four BLAS threads) have that solve converged in 106 and 151
     steps. Whether the difference is this machine's rounding or a
     change between 40f12b2 and 7125d3e was not determined.
  b. The other two by experiments/pathByBlasThreads.jl on the
     playground's claude/fan-out-study (dependentConstraints.jl's sets
     with BLAS at the threads given), for instance
         SEEDS=12:12 BLAS_THREADS=1 julia --project=ENV --threads=4 \
             experiments/pathByBlasThreads.jl joint
     joint12s12's long solve is main's and not stage 3's (112 and 120
     steps there at four threads and at one). The Julia threads do not
     move it, and any change of the solutions at rounding's level takes
     it away (96 steps with the factor, 91 to 100 under the control).
     parts12s3 at stage 3 and four threads: 134 steps. Ten records,
     pathByBlasThreads-<commit>-blasN-<set><seed>.txt.
  c. Over the sets (results/dual/blas4/control.py): at four BLAS threads
     107 of own's 108 converge, and all of joint, parts and the clocks'
     six; without the three solves above the steps move by -3.1% (own),
     +2.9% (joint) and +0.5% (parts), single solves by much more (233
     steps to 115, 244 to 861, 381 to 115), and the points decided by a
     count under the margin go from 147 to 77 in joint.
  d. Why twelve variables' worth of BLAS calls round differently by the
     thread count was not looked at. One place where threaded BLAS is
     entered is the playground's `_svd` (LAPACK's dgesdd, whose dger runs
     threaded), under `_faceRows` in the polish's `coneSpan`.
  e. A change of 45 eps in the solutions is not harmless either. The
     control (every solution moved by 1e-14 relative) leaves two of the
     clocks' six cases short of convergence (lifted3 `rounding`, lifted5
     `stalled`) and one of the 288 dependent solves at the method's
     resolution, and has the certificates refined four to eight times as
     often.
  f. The package's own column solutions lose digits where the factor's
     do: at the 30 columns sampled in own12s5 at 1e-6 the package's
     z = A^-1 g is off by 1e5 to 2.2e7 eps in 19, and the dual solve
     converges all the same. Not looked at further.
  What this says of the third round itself: its four modes were all run
  at one BLAS thread, so they compare with each other, and its shipped
  line is not the playground's at four threads, where own has the one
  failure above and joint has no long solve.

III.5 THE VERDICT
  The factor's accuracy is real at the level of x and does not show in a
  dual solve: the steps, the counts and the refinements move by no more
  than a change of rounding moves them, and ends, certified duals and
  gaps do not improve. With the spread as its guard
  it let a bad x and bad columns through; with its rounds' estimate as
  the guard it does no harm in these 294 solves. It costs about twice the
  seconds at this size as it is joined here. The sub-agent's
  recommendation, which I share after checking: not to hand it over; if
  it is taken further, the rounds' estimate in the spread test's place
  first, and a version that reuses the package's setup and span before
  any claim on time.

NOT TESTED IN ANY ROUND
   Pointwise couplings and rule parts in D's place. Timings alone on the
   performance cores or on a device. The literature the note leans on
   was not checked against the papers. (The GMRES path on points of dual
   solves with A indefinite, open after the first round, is I.3's shifted
   points.)
