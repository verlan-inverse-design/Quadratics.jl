# The columns' basis after PR 45: the proposal checked on the package

**Status (2026-12-29): a studied option, kept here at Sean's word and not
built into the package.** After the third round below he wrote: "keep the
column factor experiment in the repository. by my reading it's not quite
ready yet, but it could be useful." What would have to come first if it is
taken up: its refinement rounds' own estimate as the guard, in the
diagonal spread's place, and a version that reuses the package's setup and
the wall's span, before any claim on time.

An independent check of the note "The columns' basis after PR 45" (an
orthonormal factor of the reduced columns under D⁻¹ in the working
precision, then the small system in the wide type) on the real package at
PR 45's head (`6279936`), in Julia, with the package's own basis. Every
error is ‖x̂ − x‖/(ε‖x‖) against the exact solution of the quadratic as
stored (BigFloat, 256 bits or more, validated), ε of the working precision.
Records: `results/`; how to run again: the last section.

## Third round: in dual solves

**Checked by the lead session (2026-12-28, night), and one thing that
changes how this section reads.** The table and the paired figures were
recomputed from the records, seven runs and the 93 slot samples' errors
were run again (identical), and the tests pass. But these runs are at one
BLAS thread, and the playground's scripts set four. At four, the shipped
solves take other paths in every program of the dependent sets
(`results/dual/blas4/`, with `control.py`): their steps move by -3.1 %
(own), +2.9 % (joint) and +0.5 % (parts), and three solves by far more.
The 5279-step solve of finding 3 takes 212 steps at four threads;
own12s9 at 1e-4, second start, which converges in 147 steps here, runs to
its budget of 15 000 at four and does not converge; and the refinements
at four threads are 4, 10 and 7. So the fewer steps of finding 3 and the
fewer refinements of finding 4 are of the size of a change of rounding,
and "shipped" below means shipped at one BLAS thread.
`forTheSolveSession.md`, Part III, has the control and the reproducers.

**The question.** With `columnSolve` taking the slot solves it covers inside
the playground's dual solve, does any solve end differently, take fewer or
more steps or checks, need fewer counts or refinements, or certify a better
dual or residual, and at what cost? And how often do the quadratics these
solves pose fall where the guard lets a bad answer through?

**What was run** (`dualSolves.jl`, records in `results/dual/`):
- **Programs.** The sets of experiments/dependentConstraints.jl as that
  script runs them: `own` and `joint` at its three widths, seeds 3 to 20,
  both starts (108 solves a set); `parts` (72 solves); and the clocks' six
  small cases (dualSolveProfile.jl, first start). Nothing was left out.
- **Code.** Quadratics at 6279936 (PR 45's head) and the playground at
  e9b3623.
- **Hooks.** The package's two slot solves, `solve!(L, slot)` and
  `solve!(Z, L, slot, G)`, are defined again from their own text, as
  faceSources.jl's `hookBlind!` does. After the package's solve, the
  factor solves the slot's quadratic as given wherever it covers it, and
  overwrites three things: x, the wall's fields Ŷ = A⁻¹Ŵ, and the caller's
  Z = A⁻¹G (the Hessian's and Newton's columns).
- **What stays the package's.** Its setup, its counts, its status and its
  checks are untouched, and its certificates read the factor's x. The dual
  solve never asks the factor for a count.
- **Four modes on every solve.**
  - `shipped`: the hooks only note the quadratics.
  - `factor`: as above.
  - `guarded`: the factor, but it declines a solve where its rounds' own
    estimate of x's error (the last correction formed, relative to ‖x‖)
    is above 4ε, and the package's solution stands. 4ε is the most the
    dual solve's own x was off on the open range's samples (3.7 ε); the
    bad answer of finding 5 had 4.5e4 ε. Added after finding 5. (A first
    try that declined wherever the rounds had not stopped at u/2 declined
    over half the column solves, whose last corrections sit at x's
    rounding, and was stopped after four solves.)
  - `jitter`, a control: the package's solutions are moved by 1e-14
    relative in each entry. That is the size of the factor's own changes
    (per solve, the largest: median 5.4e-15, 90th percentile 2.3e-14), so
    the control shows what any change at the level of rounding does to
    the path.
- **Exact errors** (`dualSolveErrors.jl`, `results/dual/sampleErrors.tsv`):
  every quadratic in the guard's open range was sampled (up to 60 a run),
  every one where the factor moved x by more than 1e-12, and (in a
  guarded rerun of own and joint, seed 5, width 1e-6) column solves whose
  rounds' estimate was above 1e-12. The samples were taken by reruns
  narrowed by SEEDS and WIDTHS, which reproduce the batch's records
  exactly (ten programs checked, only seconds differ); the serialized
  samples are not committed. `dualSolveCase.jl` takes some of them apart
  (`results/dual/dualSolveCase.txt`).
- **Machine.** One Julia thread and one BLAS thread a process, up to eight
  processes at once on the efficiency cores. Seconds are of a shared
  machine: read them as ratios, without each process's first solve, which
  compiles.

| set | mode | ends | steps | checks | counts | refines | gap | residual | s |
|---|---|---|---|---|---|---|---|---|---|
| own | shipped | 108 converged | 11977 | 13641 | 75 | 7 | 0.558 | 2.1e-11 | 698 |
| own | factor | 107 converged, 1 polish (moment failed) | 11346 | 12738 | 104 | 1 | 0.555 | 1.9e-11 | 1190 |
| own | guarded | 108 converged | 11321 | 12678 | 76 | 2 | 0.555 | 1.9e-11 | 1197 |
| own | jitter | 108 converged | 12303 | 13791 | 83 | 53 | 0.554 | 1.3e-11 | 692 |
| joint | shipped | 108 converged | 17281 | 19179 | 526 | 29 | 0.556 | 2.1e-11 | 807 |
| joint | factor | 107 converged, 1 polish (moment failed) | 11306 | 13146 | 229 | 8 | 0.560 | 1.5e-11 | 1135 |
| joint | guarded | 108 converged | 11297 | 13033 | 159 | 5 | 0.560 | 1.4e-11 | 1225 |
| joint | jitter | 107 converged, 1 resolution (failed) | 13006 | 14970 | 154 | 72 | 0.553 | 1.2e-11 | 771 |
| parts | shipped | 72 converged | 8182 | 9017 | 93 | 7 | 0.605 | 1.9e-13 | 365 |
| parts | factor | 72 converged | 8685 | 9523 | 102 | 6 | 0.782 | 1.4e-13 | 714 |
| parts | guarded | 72 converged | 8682 | 9490 | 87 | 6 | 0.720 | 1.4e-13 | 694 |
| parts | jitter | 72 converged | 8118 | 8964 | 91 | 56 | 0.677 | 2.0e-13 | 321 |
| clocks | shipped | 6 converged | 592 | 740 | 0 | 0 | 0.463 | 6.5e-16 | 99 |
| clocks | factor | 6 converged | 622 | 792 | 0 | 0 | 0.463 | 2.2e-16 | 107 |
| clocks | guarded | 6 converged | 622 | 792 | 0 | 0 | 0.463 | 2.2e-16 | 92 |
| clocks | jitter | 4 converged, 1 rounding, 1 stalled | 464 | 685 | 0 | 0 | 0.755 | 3.9e-15 | 85 |

Column notes:
- **counts**: the ledger's check:margin/count calls, the points decided by a
  count under the margin.
- **refines**: its solve:refine calls.
- **gap**: the median, in units of the gap asked.
- **residual**: the median of the kept moment's residual.
- **s**: warm seconds, summed. Every mode has one solve a process that
  spends 60 to 75 s outside the slot solves (a compile on a path first
  taken there), counted here; the ratios in finding 9 leave them out.

**Findings**

1. **No solve ends better with the factor, and two end worse.**
   - The factor ends 2 of the 294 solves in `polish` with a moment that
     failed (residual 1.7e-7 and 5.0e-8, both at width 1e-6, start 2):
     own12s5 and joint12s13. Shipped and the control converge there.
   - In those two solves the factor's largest change to an x was 2.1e-15
     and 5.8e-15, rounding's size.
   - The control fails one other solve (joint12s7w1e-6/2, `resolution`)
     and two of the six clocks' cases (`rounding`, `stalled`). The factor
     converges on all six.
   - So the factor moves no failure to a success. Its two failures are of
     the kind the control makes with rounding-level changes, and the
     control derails cases the factor does not.
   - With the guard (`guarded`) every solve converges, those two included.
2. **The certified dual and the gap do not change.** The best certified
   dual moves by about 1e-10 relative, median, with or without the factor,
   and by the same amount under the control. The gap is smaller in about
   half the solves and larger in the other half. The kept moments'
   residuals are all under the feasibility tolerance either way. The same
   holds with the guard.
3. **Steps: fewer in `own` and `joint` at the narrow widths, not in
   `parts`.** Paired solve by solve, factor against shipped (the control
   in brackets; with the guard the same within a few tenths of a percent:
   own −5.5 %, joint −6.7 %, parts +6.1 %):
   - own: −5.3 % (+2.7 %), fewer in 65 solves and more in 38 (54:47).
     By width: 1e-4 −4.8 % (−0.1 %), 1e-5 −4.0 % (−1.8 %), 1e-6 −6.8 %
     (+9.1 %).
   - joint: shipped's one 5279-step solve (joint12s12w1e-6/1) is cut to
     96 by the factor and to 93 by the control, so it is left out here.
     Without it, −6.6 % (+7.6 %), 59:44 (53:50). By width: 1e-4 +1.3 %
     (+6.4 %), 1e-5 −6.2 % (−0.3 %), 1e-6 −13.5 % (+15.6 %).
   - parts: +6.1 % (−0.8 %), 31:35 (34:30). One solve makes most of it
     (zero12s5w1e-5/2, 112 → 492 steps); without it +1.5 %.
   - clocks: +30 steps of 592, in two of the six cases.
   - Checks follow the steps. At width 1e-6 in `own` and `joint` the
     factor and the control move the steps in opposite directions, the
     one sign of x's accuracy in the paths.
4. **Refinements fall, counts under the margin rise.**
   - The certificates' refinements fall with the factor: own 7 → 1, joint
     29 → 8, parts 7 → 6. The control raises them to 53, 72 and 56, so the
     certificates react to x's accuracy, and the factor's x is cleaner.
   - The counts under the margin rise with the factor: own 75 → 104,
     joint without the long solve 147 → 229, parts 93 → 102. The control
     gives 83, 154 and 91. The rise is at width 1e-6 (own 55 → 94, joint
     136 → 221); at 1e-5 they fall (own 20 → 10, joint 11 → 7).
   - The rise is the factor's, not rounding's, and the guard removes it:
     own 76, joint 159, parts 87 (refinements 2, 5, 6). Since the guard
     declined no slot solve in `joint` and `parts`, the rise came from the
     column solutions it declines (finding 7).
5. **x at the dual points: correctly rounded where the package's has a few
   ε, with one large gain and one large loss.** Against the exact
   solution (BigFloat), in ε:
   - Open range, `own`, `joint`, `parts`: 25 samples (spread 2.7e-6 to
     1e-4). The factor's x is the exact solution rounded in every one
     (0.09 to 0.25 ε). The dual solve's own x: median 0.67, at most 3.7.
     (The package's `solve(q)` alone, without the dual solve's setup and
     span: median 31, at most 404.)
   - Open range, the clocks' cases: 54 samples of sum21 and sum81. There
     the exact solution is representable, and the factor returns it
     exactly; the dual solve's x has at most 1.8 ε. (The 8 samples of
     lifted5 have equality groups, for which there is no reference.)
   - The factor's only two changes above 1e-12 are in one program,
     own12s4w1e-6, both at spreads the guard calls safe:
     - start 1, spread 0.013: the dual solve's x was 2.2e4 ε off; the
       factor's is the exact solution rounded. The stacked columns are
       dependent (κ(X) 2e17) but the small system is not (κ(I + S) 4e7):
       3673 ε before the rounds, rounded after one.
     - start 2, spread 0.0023, D with negative entries: the factor's x is
       3.7e4 ε off and the dual solve's is the exact solution rounded.
       κ(X) 5e16, κ(I + S) 4e16, κ(A) 1e17: the small system is as
       singular as A, GMRES solves it to 3.7e4 ε, and every round makes
       it worse (corrections growing 7, 19 and 8 times), so all are
       refused. The package's own elimination gets this one right.
6. **The guard on the quadratics the dual solves pose.**
   - Spread d_min/d_max over the 41 176 quadratics handed to slot solves
     in the shipped runs: safe (≥ 1e-4) in 41 111, open (between √ε and
     1e-4) in 65 (own 2, joint 19, parts 3, clocks 41), declined in none.
   - So the guard declined nothing needlessly. Its open range, the s = 8
     regime of the second round, is rare here, and harmless: the factor
     is correctly rounded on all 79 open samples (finding 5).
   - The couplings outweigh the diagonal by far (pivot |dᵢ|/aᵢ median
     3e-8 in `joint` to 1e-5 in `parts`, 1e-2 in the clocks' cases, down
     to 3e-16). Yet the elimination's cancellation max|bᵢ/dᵢ|/‖x‖∞ stays at
     most 1.23 in the dependent sets and 35 in the clocks' cases. A pivot
     test would decline all of these quadratics.
   - The one bad answer came at a safe spread with no cancellation
     (0.29), so neither a spread nor a cancellation test catches it. What
     marks it is that the rounds did not settle: every correction was
     refused, and the rounds' own estimate of x's error (the last
     correction formed) is large.
   - That estimate tracks the error. On the 81 slot samples with exact
     errors, it equals the error where x is correctly rounded (80
     samples, at most 0.25 ε: the last correction is then x's rounding
     itself), and it is 4.6e4 ε at the bad answer (error 3.7e4 ε).
   - In `guarded` mode (decline above 4ε) the factor declined 22 of the
     34 157 slot solves of the dependent sets: ten each in own12s4w1e-6/2
     and own12s5w1e-6/2, one in two others, every estimate between 4ε and
     1e-12. None in the clocks' cases.
7. **The column solves vouch less.** The factor's column solves (the
   wall's fields and the Hessian's and Newton's columns: 8.1 million
   right-hand sides in the dependent sets) end with the estimate above 4ε
   in 0.9 % (own) to 1.4 % (joint, parts), half of those above 1e-12, and
   in none in the clocks' cases. In `factor` mode they went into the dual
   solve unguarded.
   - Exact errors on 30 of them (own12s5w1e-6/2, estimate above 1e-12):
     the factor's z is off by 764 ε to 1.5e8 ε (median 2.9e4), and its
     estimate is 0.6 to 6.9 times that.
   - The package's own z is off too in 19 of the 30, by 1e5 to 2.2e7 ε
     (the factor's is 25 times better there, median). In the other 11 the
     package's is correctly rounded and the factor's has 764 to 2100 ε.
   - So these are solves where both eliminations lose digits, and the
     guard keeps the package's. Why the dual solve copes with Hessian and
     Newton columns this far off was not investigated.
8. **Coverage.** Every slot solve of the dependent sets was the factor's
   to take, and it declined none (own 12486 slot solves and 83342 column
   solves, joint 12713 and 85308, parts 9139 and 57191). In the clocks'
   cases it took 515 of 733 and declined 218 for equalities (lifted3,
   lifted5).
   - 99 % of the slot solves came with the wall's span, which the package
     eliminates and the factor ignores: it solves A whole.
9. **Cost.** The factor about doubles the time of a dual solve at n = 12,
   with the guard or without.
   - Whole solves, median per solve: own 2.1×, joint 2.2×, parts 1.9×,
     the clocks' cases 1.08× (the control 1.0 to 1.1×). Summed, without
     the one-off compiles: own 1.9×, joint 1.9×, parts 2.4×, clocks 1.08×.
     Guarded: 2.15×, 2.21×, 1.96× and 0.91× (the clocks' ratio is noise:
     the same path as the factor's).
   - Both solves run in these measurements, the package's and then the
     factor's. With the package's slot and column solves taken out of the
     factor runs' seconds, it is still 1.6× (own), 1.8× (joint) and 2.1×
     (parts) summed, 1.8 to 2.0× per solve (median).
   - The factor's slot and column solves cost 3.6 to 4.3 times the
     package's at n = 12. It forms the basis again at every solve and
     takes rounds in the wide type, while the package's setup is still
     built for the counts.
   - On the clocks' larger cases (n up to 81) its solves cost 0.17 times
     the package's.
   - The count's cost does not enter, since the dual solve asks the
     package for its counts.
   - The machine was shared: one solve (joint12s13w1e-6/2, factor) took
     39 s in one run and 96 s in another with the same steps.

**Verdict.** In these dual solves the factor's accuracy is real at the
level of x, and reaches the dual solve only a little.
- At the sampled points its x is the exact solution rounded, where the
  dual solve's own x has up to 3.7 ε, and once it corrected a 2.2e4 ε
  miss of the package's.
- In the dual solves this shows as fewer certificate refinements and 5
  to 7 % fewer steps in `own` and `joint` (13 % at `joint`'s narrowest
  width), none in `parts`. Ends, certified duals and gaps do not improve.
- With the spread as its guard, the factor let through a 3.7e4 ε x at a
  spread the guard calls safe and column solutions off by up to 1.5e8 ε,
  and it brought two polish failures and more counts under the margin.
- A guard on the rounds' own estimate of the error (decline above 4ε)
  declines those solutions, and with it the failures and the rise in
  counts are gone in these runs, at no cost. The estimate tracks the
  exact error, within a factor of 7, on every sample.
- What remains is the cost: about twice the seconds per dual solve at
  n = 12. The factor forms its basis again at every solve, ignores the
  package's span elimination, and rides on a setup the package still
  builds.

This does not support handing the factor over now. Leave it in
experimental/ as a studied option. If it is taken further, two things
first: the rounds' estimate as the guard, in place of the spread test;
and a version that reuses the package's setup and span, before any claim
on time.

## Second round: the reference implementation

`columnSolve.jl` takes a `Quadratic{T}` and returns x, a status, the count or
nothing, and what was done (the factor's rung, the small system's path and
steps, the rounds, τ). `columnSolveTests.jl` holds its tests (209
assertions, 247 s on one efficiency core beside other work), and
`IMPLEMENTATION.md` maps it onto `src/solve`. It reuses the package's basis,
W and f (with the package's zeroing), `_addTwiceTimes!`, `_refinedErrors` and
`_countWithin`. Findings, each with the script that produced it:

1. **The package's pieces give the prototype's numbers.** On the nine lines
   with the rounds off, the errors match the prototype's to within 1 ε or a
   quarter (the tests, 18 programs). With the rounds, which now run on every
   path, they are no worse to within 1 ε. With the rounds off, the checked
   programs match to the digit (32/32 seed 1: 3.6 ε; `columnSolveCheck.jl`).
   On JLArrays (`columnSolveCheck.jl jl`, final code), CholQR2 agrees with
   the host to 6.5e-16, and the whole solve gives 0.31 ε on grown 64/16. With
   two negative entries it gives 0.29, against the host's 3.3: the device's
   residuals, by broadcasts, let two rounds pass the contraction test where
   the host's let none.
2. **The count without BigFloat** (`countsCertified.jl`,
   `results/countsCertified/`). The certificate's norms are taken in
   floating point with their rounding carried, and τ enters `_countWithin`
   as the perturbation it covers. On the 1414 shifted programs, 306 counts
   are certified and none is wrong; with BigFloat norms, 352. All of the
   difference is at gaps of 1e-14 (4 certified against 32, of 90) and
   1e-13 (60 against 78, of 80). From 1e-12 up every count is certified
   either way. τ: median 1.0e-13, maximum 5.2e-13.
3. **Shifted dual points, A indefinite** (`shiftedPoints.jl`, 117 joint
   points, every fourth). D − σ with σ the median of d, so entries of both
   signs, on the GMRES path with rounds: median 0.20, 90th percentile 0.33,
   worst 0.48 ε. The package's solve gives 1.66 / 8.98 / 227. Before rounds
   ran on this path, the worst was 268.
4. **An entry within rounding of zero.** At σ = d_k(1 + 4ε), dividing by it
   gave errors of 1e12 to 1e15 ε at all 117 points (before the guard). The
   package's solve gives median 2.1, worst 1.3e3. The solve now declines a
   small set, |dᵢ| ≤ √ε·d_max (the package's own `smallDiagonal`), and
   leaves it to the package. Taking the small set in as unit columns with
   cores dᵢ − d_max (`smallSet = :columns`, `rungs.jl flat`, 100 programs)
   gets every certified count right. On the subset-sum optimum's shape
   (11ᵀ + Diag(μ), one zero) its worst error over the four settings below
   16 decades is 0.24 to 78 ε, against the package's 1.4 at most. With eight
   families on top it reaches 5.4e6 ε (μ over
   seven decades below 1e-9; the package 2.9), and 1e13 to 6e17 where half
   the rows are small. The cancellation moves into I + S, where T̂'s rounding
   limits it. The composition to build is the bordered one (IMPLEMENTATION.md,
   decision 2).
5. **A diagonal spread over decades** (`dSpread.jl`, `rungs.jl flat`).
   The nine lines' families on D = 10^(−s·rand), entries at most 1 and below
   their couplings, 40 programs. Cholesky QR twice never failed (40 of 40,
   up to s = 16), and the three rungs' errors were of the same size. What
   fails is
   the elimination: x = D⁻¹b plus the correction cancels where dᵢ is small
   against its coupling, and rounds through the same elimination do not
   remove the loss. Median and worst errors with every entry divided by:
   - s = 4: 5.7 to 6.3 and 30 ε (the package 4.2 to 18 and 75);
   - s = 8: 30 to 94 and 4860 (the package 0.19 to 0.25 and 670);
   - s = 12: 184 to 1080 and 7.8e5;
   - s = 16: 1660 to 3.2e4 and 2.9e8 (the package at most 252).
   The √ε·d_max guard declines every program at s = 12 and 16 but only one
   of ten at s = 8: **a limit of the reference as it stands** (decision 8 of
   IMPLEMENTATION.md). Upward spreads
   (entries from 1 to 10^s, finding 6) are solved well wherever they are not
   declined. On 11ᵀ + Diag(μ) without zeros, μ over at most seven decades,
   the worst error was 5.9 ε without families (the package's 3.8) and 320
   with eight (the package's 215).
6. **The factor's rungs** (`rungs.jl spread`: the nine lines' families
   on a diagonal 10^(s·rand), s = 8, 12, 16; 180 programs). Before the
   rounds and the small set, Householder's median error was 8.8 to 4070 ε
   and its worst 1.1e5, against CholQR2's 3.9 to 10.4 and 40. Its rows are
   graded, and it is not accurate row by row. With the rounds, all three
   rungs have medians of 0.21 to 0.26 ε on the 42 programs the guard leaves.
   The other 138 have entries below √ε·d_max and are declined, although the
   factor solved them within 40 ε before rounds and the guard. The guard
   costs that coverage (decision 8). The worst errors are 4.3 for
   CholQR2, 7.0 for shifted CholQR3 and 1560 for Householder; the package's
   worst on those 42 is 326. Householder stays the last rung.
7. **Several groups** (`rungs.jl own`, 153 own points, every third): median
   0.21 ε, worst 0.54, against the package's 0.61 and 554. Each rung forced
   gives the same (Householder's worst 0.87). The rungs taken were CholQR2 on
   67 points, shifted CholQR3 on 68 and Householder on 18, with 0 to 3
   rounds, mostly 2. The residual is
   no test of a round. Kept only where the residual fell, 15 points kept no
   round and the worst error went from 0.49 to 64 ε, because along stiff
   columns the residual stays at its rounding while the error falls. The
   test that works is plain refinement's: keep a round where the next
   correction is at most half of it. Without any test, a stack with more
   columns than rows (Householder's trapezoidal factor) went from 4.4 to
   757 ε in four rounds.
8. **The count where D has negative entries.** For K invertible,
   i₋(A) = i₋(J) − i₋(K) + i₋(K⁻¹ + S). As a diagnostic (no certificate),
   it matched the exact count at 234 of 234 shifted points
   (`shiftedPoints.jl`). The package's count matched at all 351.
9. **Couplings** (read, not built). The package holds P − σ = T D_T Tᴴ
   with D_T a real diagonal (`_PointwiseFactor`; its 2 × 2 pivots
   diagonalized), and the groups in that factor basis
   (`_groupInFactorBasis`). The factor's inner product becomes
   U′ᴴT⁻ᴴ|D_T|⁻¹T⁻¹U′: X = |D_T|^(-1/2)T⁻¹U′ and J = sign(D_T), with x through
   `_transform!`. The rounds' errors come from the raw q, as now:
   `_refinedErrors` takes couplings. Missing: τ must carry the pointwise
   factorization's `backwardError`. Rule parts: declined, since their blocks
   have solves of their own.
10. **Time** (`costFinal.jl`, `results/rungs/costFinal.txt`). One thread on
    the efficiency cores, shared with other processes, so read the numbers
    as ratios within a line. At developer notes §9's sizes (1000 rows with
    m = 28, 20 000 with 92, 4000 with 303), the solve without the count costs
    1.31, 1.14 and 1.26 times `solve(q)`. The basis alone is 2.5, 221 and
    502 ms of `solve(q)`'s 3.0, 281 and 521. The factor takes 0.35, 43 and
    74 ms, the small system 0.2, 5 and 25 ms, and the rest is the rounds'
    wide residuals. The count costs 3.4 to 8.5 times a whole `solve(q)`
    (10, 1789 and 4446 ms). By operation count (not profiled), most of that
    is the certificate's two products over the rows in the wide type, QᴴQ
    and X − QT̂ (nk² against k³), done in generic arithmetic. The package's
    kernel (`_addTwiceTimes!`, a
    working-precision matrix times a wide one) or a priori bounds would cut
    it. Not done.

What reuse changed in the first round's numbers: the lines' errors are the
same to the digit on the programs checked, and fewer counts are certified
(306 against 352), none of them wrong either way.

## Findings of the first round, in order of importance

1. **The proposal holds on the package's basis, with two Gram matrices
   (Cholesky QR twice) as the factor.** On the nine lines of the notes'
   table, 300 programs a line at 32 rows and 200 at 128: median 1.0 to 3.2,
   worst 3.6 to 19 ε, never above 1.9 times the program's own sensitivity
   σ; `solve(q)` 1.2 to 63 and 39 to 3409 (up to 213σ). On the 457 joint
   dual-solve points: 0.6 / 68 (n = 12) and 0.83 / 32 (n = 20), none beyond
   10σ, against `solve(q)`'s 542. Within 2.6σ wherever σ was measured
   besides: cores of both signs (A indefinite; 32 and 128 rows), cancelling
   cores, a diagonal over four decades. Where σ was not measured: complex
   programs worst 12, Float32 with Float64 as the wide type 75 (in units of
   Float32's ε; the one program where the exact solution after the Float32
   basis is itself off by 75), 1000 to 20 000 rows with up to 311 reduced
   columns 6.8 (exact references there by Woodbury's identity, checked
   against the dense ones to 1e-62). Householder's reflections as the factor
   are worse by their own rounding (worst 12 to 48 on the lines, 4.7σ), not
   better: claim c holds and more.
2. **The small space must be in two words, all of it.** W = R̃CR̃ᴴ formed in
   two words and rounded once to Float64 loses up to 21 ε on the lines but
   5.6e7 ε at the joint points; formed in Float64 1.7e8. S formed in two
   words and rounded once before a Float64 solve (the note's second failed
   way): up to 321 on the lines, 5.7e6 at the points, 1e16 with cores of
   both signs. The low word of the coefficients matters: without it up to
   13 ε on the lines and 3210 at the points.
3. **The two words can be kept local, with no wide work of order m³** (the
   brief's item 6): factor I + S in Float64 (S = T̂ fl(W) T̂ᴴ in Float64) and
   refine with residuals in two words formed by products with T̂ and W. Where
   A ≻ 0 it equals the wide solve (within 5 %) in one or two steps in all
   3954 such programs (lines, cases, joint points). **Where A is indefinite
   that refinement fails** (error beyond 100 ε, mostly 1e10 to 1e32) in 69
   of 743 programs, 3 to 40 % a line (16 of 40 at 128 rows and 50 families);
   GMRES in two words, right-preconditioned by the same Float64
   factorization, comes within 1.85 times the wide solve's error in all 486
   indefinite programs where it ran, in at most 39 steps (median 4 to 11).
   Cost at m = 303: 1.3 % of `solve(q)` for the refined path against 43 %
   for the system in two words (ratios on efficiency cores).
4. **Several groups on shared rows (the dual solves' `own` points, three
   groups) are outside the proposal as written**: the per-group forms
   stacked depend on each other across groups (κ 1.8e16 to 7.4e18), two Gram
   matrices fail outright (no positive definite Gram matrix at 274 of 455
   points), Householder alone is off by up to 2.3e6 ε. Taken as the solver
   inside rounds of refinement whose residuals are those of the quadratic as
   given in the wide type, it settles every point: after one round ≤ 5.8 ε,
   after two ≤ 0.33 ε (455 points; `solve(q)` worst 1.4e4; the 72 points of
   a further file ≤ 0.3 ε after one round).
5. **13 % of the joint points have a diagonal with negative entries**
   (61 of 457; one or two entries), where D^(-1/2) does not exist.
   X = |D|^(-1/2)U′ = QT̂ by the same Gram matrices, K = QᴴJQ with
   J = sign(D), (I + SK)z = −T̂(Wg + f) solved by LU in two words, and
   x = D⁻¹b + |D|^(-1/2)JQz, is as accurate (the figures in 1 include those
   points). No hyperbolic QR is needed.
6. **Counts.** The inertia of I + S (in two words) is A's count in all 1920
   case programs and 912 points (as is the package's). On 1414 shifted
   programs with an eigenvalue placed near zero (101 programs, cores of both
   signs): right at every shift whose gap is 1e-15 of the shifted
   diagonal's scale or more; at 1e-16 wrong in 19 of 122 (the package in 4);
   below that near a coin toss, for I + S and for the package alike.
   **The package returned an integer count (certified, by its
   documentation) at every shift, and it was wrong by one in 261 of them**
   (reproducer `countReproducer.jl`: five of them, each with status
   `:notConcave`). In three of the five the package's form on its basis
   already has the wrong
   count (the basis's rounding, which the developer notes put outside the
   certificate); in two it has the right one and the package's is still
   wrong (the compression's rounding or the certificate). A certificate for
   the proposal's count, τ = ‖Ψ‖(1 + ‖Ψ‖) with
   ‖Ψ‖ ≤ ‖QᴴQ − I‖ + 2‖Q‖‖X − QT̂‖‖T̂⁻¹‖ + (‖X − QT̂‖‖T̂⁻¹‖)² (no eigenvalue
   of I + S in [−τ, τ], checked by the inertias of I + S ∓ τ), never
   certified a wrong count (0 of 1414), certified 78 of 80 shifts at a gap
   of 1e-13 and every one from 1e-12 up.
7. **Claim a is right about the basis and too narrow about the rest.** The
   package's basis with everything after it exact: ≤ 0.58 ε on every line,
   4.2 at the points. But the package's own form on that basis, solved
   exactly, is already off by up to 202 ε (32 rows, 32 families) and 534 at
   the points: part of `solve(q)`'s loss is in forming the core on the
   basis in the working precision, before the small system.
8. **A factor held from point to point costs accuracy where D spreads**
   (claim f, worse than the note says): one Gram matrix at the point on a
   held Euclidean factor, D over four decades: median 12 to 366, worst 39 to
   1578, against 2.9 to 5.3 and 6.2 to 17 for two Gram matrices at the point
   (which stay within 1.8σ there). A second Gram matrix at the point repairs
   it, but then the point pays for two Gram matrices anyway: holding gains
   nothing.
9. **Handing the reduced form to the package's own small system** (U′,
   W rounded once, β′ = W⁻¹f) is no way out: with the notes' second pass it
   comes near the proposal on the lines (worst 2.9 to 30), but at the joint
   points W is singular in 307 of 457 and in the rest β′ explodes (exact
   solution of that form off by up to 7.5e59 ε).
10. **Cost.** The basis is most of a solve (66 to 82 % of `solve(q)`'s time
    at m = 28, 92, 303), the two Gram matrices over the rows about 15 %; the
    system in two words is 2 to 8 % at m ≤ 92 and 43 % at m = 303; the
    refined path 0.1 to 1.8 %. The prototype's whole solve after the basis
    (W in two words, two Gram matrices, refined path) costs 0.26, 0.20 and
    0.31 of `solve(q)`, i.e. the whole program about 0.9, 1.0 and 1.2 times
    `solve(q)` (single thread, efficiency cores, one program a size).

## The note's claims

| claim | verdict | how |
|---|---|---|
| a. loss after the basis, in the small system | right about the basis (≤ 0.58 ε with the rest exact); the package's own core formation on the basis loses up to 202 ε (lines), 534 (points) before its small system | `lines.jl`: exactForm, solvedForm |
| b. one orthonormalization + wide small system: 1.1-6.4 median, 1.5-23 worst | verified; with the notes' seeds Householder gives 0.94-7.2 / 5.3-34, two Gram matrices 0.84-3.2 / 2.2-13; on 300/200 programs a line 1.0-3.2 / 3.6-19, ≤ 1.9σ | `lines.jl`, `lines-notesSeeds-6279936.txt` |
| c. two Gram matrices as good as Householder | verified, better: orthogonality 3.3 against 8.7 ε, factor consistency 1.5 against 4.2 ε (32/32), errors about half; exact QR rounded once 1.3 / 7.3 | `factorVariants.jl` |
| d. stored columns unusable; remainders in twice the precision | verified for the stored columns (Householder on them: 2e4 to 1e13 median, up to 5e15); the coefficients' low word is needed (without it 13 ε lines, 3210 points); remainders in one word not tested separately (the package's basis forms them in two words) | `lines.jl`: stored, noLow |
| e. cost in the small space; two ways to confine wide work failed | the small system is a small part below m ≈ 100 (2-8 %) and 43 % at m = 303; the basis dominates everywhere. "Core alone in the wide type": our nearest variants (W rounded once, W in Float64) are far better on the lines than the note's 6e3-3e5 (≤ 21 and ≤ 123) but fail at the points (5.6e7, 1.7e8). "One wide congruence rounded once": lines worst 12-321 (not 1e7-4e10), points 5.7e6, signed cores 1e16: fails, as the note says, where it matters. A third way works (finding 3). The note's two untried ideas were not tried: finding 3 makes them unnecessary for cost | `lines.jl`, `cases.jl`, `cost.jl` |
| f. held factor loses where D spreads | verified, larger loss than the note's (finding 8) | `heldFactor.jl` |
| g. uncovered: cores of both signs | covered: wide system fine (≤ 2.6σ); cheap refinement fails in 3-40 %, GMRES needed | `cases.jl`, `signedTail.jl` |
| g. D of both signs, shifted systems of the counts | covered: J, K variant (finding 5); counts (finding 6) | `points.jl`, `counts.jl` |
| g. pointwise couplings and rule parts in D's place | not tested (needs the package's P − σ factorizations in the Gram matrices; Cholesky QR in the (P − σ)⁻¹ inner product is the natural extension) | — |
| g. more reduced columns than rows | cannot arise in one group: the basis keeps a column only at more than 1/8 from the span of those before (m ≤ n in every single-group program here); arises when groups are stacked (own points, m up to 15 on 12 rows): finding 4 | `lines.jl`, `points.jl` |
| g. sizes beyond 128 rows | covered: 1000 rows with 40 and 115 families (m to 311), 4000 with 115, 20 000 with 38: two Gram matrices worst 6.8 | `cases.jl` large |

## The cost picture (`cost.jl`, `results/cost-6279936.txt`)

One program a size (`grown(F; n)`, seed 1), one Julia thread, one BLAS
thread, on the efficiency cores of a shared machine while nothing else of
this study ran: read the ratios, rerun alone on the performance cores
before trusting the absolute times.

| | 1000 rows, m = 28 | 20 000 rows, m = 92 | 4000 rows, m = 303 |
|---|---|---|---|
| `solve(q)` | 2.9 ms | 282 ms | 523 ms |
| the basis (`_solvedForm`; the prototype's `reducedForm` the same) | 0.66 | 0.80 | 0.82 |
| two Gram matrices over the rows (Householder) | 0.15 (0.29) | 0.15 (0.28) | 0.14 (0.22) |
| W = R̃CR̃ᴴ in two words | 0.035 | 0.007 | 0.11 |
| S by the package's kernel, Cholesky and solve in two words | 0.082 | 0.024 | 0.43 |
| Float64 fl(S), Cholesky and two refinement steps by products | 0.018 | 0.001 | 0.013 |
| one refinement step (residual by products, Float64 solve) | 0.009 | 0.0003 | 0.0015 |
| GMRES's Gram–Schmidt against 10 vectors | 0.005 | 0.0002 | 0.0003 |
| prototype after the basis, wide path (generic double words) | 0.33 | 0.29 | 0.92 |
| prototype after the basis, refined path | 0.26 | 0.20 | 0.31 |

All but the first row are fractions of `solve(q)`. The package's kernel for
products in twice the precision (`_addTwiceTimes!`) halves S's congruence
but forms W slower than generic double words (three-word sums). An indefinite
program's GMRES at 24 steps would cost about 24 steps plus their
Gram–Schmidt, about 0.05 of `solve(q)` at m = 303.

## What to tell the restructure agent

Lift `columnSolve.jl`. IMPLEMENTATION.md labels each piece reused, reused
with a change, or new, and gives the order of the fallbacks:

- **The factor** of X = |D|^(-1/2)U′, columns ordered by stiffness: CholQR2,
  then shifted CholQR3, then Householder on the host (the last; rounds
  follow it). J = sign(D) and K = QᴴJQ where D has negative entries.
  Thin products over the rows, checked on JLArrays.
- **W and f** in the wide type from `_decomposedForm`'s first half, split
  out, never rounded to one word.
- **The small system**: Cholesky's factorization of fl(I + S) and plain
  refinement, then LU and GMRES, then LU in the wide type, then
  `:singular`.
- **Rounds** with `_refinedErrors` on every path. A round is kept where the
  next correction is at most half of it; at most 4.
- **The count** by `_countWithin`, with τ in floating point. Nothing for
  several groups or for D ⊁ 0.
- **Declined** to the package's path: a small set (|dᵢ| ≤ √ε·d_max),
  equality groups, rule parts, couplings (until finding 9 is built), mixed
  quadratics.

Avoid:

- Rounding W, f or S to one word (5.6e7 ε at the dual-solve points).
- Holding the factor where D moves (12 to 366 ε median at four decades).
- Plain refinement where I + SK is indefinite (fails in up to 40 %).
- Dividing by an entry within √ε·d_max (1e12 to 1e15 ε).
- Taking the small set in as unit columns (5.4e6 ε with families).
- The guard as it stands, alone: it misses entries small against their
  couplings above √ε·d_max (4860 ε at a diagonal 10^(−8·rand); decision 8).
- The residual as the test of a round (64 ε where 0.49 was reached).

Measure next:

- The bordered composition of the small set (derived, not built) and the
  K route's certificate (exact on 234 of 234, uncertified).
- Couplings in the factor basis (finding 9).
- Timings on the performance cores and on the device. The basis is two
  thirds to four fifths of a solve, and the proposal does not touch it.

## Method

- **Programs.** The notes' `grown(F; n)` (`experimental/familyForms/
  measure.jl`): one group, F families, each a new set of three directions or
  directions in an earlier family's span (with random coefficients), cores
  of weights 10^(15·rand), D in [1, 2]. Variants in `cases.jl`
  (`grownCase`): cores of both signs (half the families negative),
  cancelling cores (a later family −C₀ + small on an earlier one's
  columns), both, complex, Float32 (the program rounded to Float32), D over
  `spread` decades. The dual-solve points: the 13 files of the 2026-12-23
  basis study (`*.jls`, 912 points, joint: one group; own: three groups,
  one a block and their sum), rebuilt as `Quadratic{Float64}` from their
  stored parts (`points.jl`).
- **References.** `exact(q)` of `experimental/familyForms/measure.jl`
  (BigFloat at 400 bits; for one group with rows to 300 the dense
  BigFloat solve, beyond that Woodbury's identity, checked against the
  dense one to 1e-62, `woodburyCheck.jl`). `validate.jl` checks the
  harness on a program whose answer is known (an integer program with a
  dependent family, its offsets agreeing or not): exact(q) to 1e-108, the
  package's basis with the rest exact to 1e-64, a planted error of 1e-12
  reading 1126 ε, a form off by 1e-10 showing, the first-order sensitivity
  against a finite one to 2e-19.
- **Sensitivity σ.** The first-order change of the exact solution of the
  reduced form under perturbations of each column of X by ε of its norm in
  random directions and of D and b by relative ε, the largest of three
  samples (BigFloat). It is a scale, not a floor: good methods sit below it.
- **The prototype** (`columnFactor.jl`). `reducedForm(q)` takes the basis
  exactly as the package makes and holds it (`_evenColumns`,
  `_basisParts`, `_groupBasis!`, `_onUnitColumns` in the wide type), so U′
  is the kept columns as stored and the remainders as the basis forms them,
  R̃ the coefficients in two words on unit columns. `proposalSolve` does the
  rest: the stiffness order, the factor (`:cholQR2`, `:cholQR1`,
  `:householder`, `:exactQR`, `:held1`, `:held2`), S and the small system in
  the wide type (`:wide`), rounded once (`:rounded`), Float64 factorization
  refined with wide residuals (`:refined`, from S formed or by products),
  GMRES (`:gmres`); D of both signs by J and K.
- **The stages** (`lines.jl` columns): `exactForm` the package's basis, all
  after it exact; `noLow` the same without R̃'s low word; `solvedForm` the
  package's own form on its basis (`_solvedForm`) solved exactly;
  `roundedW` W and f in two words rounded once, then exact; `form64` W in
  Float64; `stored` Householder on the stored columns without a basis.
- **Counts** (`counts.jl`). Programs with cores of both signs; the
  eigenvalue of A below the diagonal's least entry nearest zero found to
  1e-35 by bisection on the exact inertia; the program shifted to D − σ
  with σ at 1e-4 to 1e-15 of max(d) on either side of it (D − σ rounded, as
  stored). Exact count (BigFloat LDLᴴ), the package's `negativeCount`, the
  inertia of I + S, and the certificate (norms in BigFloat).

## Tables

The full tables are in `results/`. The nine lines (300 programs a line at
32 rows, 200 at 128; median / worst ε):

| rows/families | two Gram | Householder | `solve(q)` | second pass | `solveForms` | `solveFast` | σ |
|---|---|---|---|---|---|---|---|
| 32/4 | 1.1 / 3.6 | 1.2 / 12 | 1.2 / 39 | 0.69 / 3 | 0.64 / 2.9 | 0.73 / 6.7 | 1.3 / 9.3 |
| 32/8 | 1.4 / 8.3 | 1.9 / 14 | 2.1 / 134 | 0.89 / 5 | 0.82 / 15 | 1 / 9.1 | 1.7 / 15 |
| 32/16 | 2 / 8.7 | 3.4 / 27 | 5.2 / 1112 | 1.4 / 48 | 1.2 / 5.6 | 1.4 / 11 | 3 / 19 |
| 32/32 | 3.1 / 16 | 7.1 / 48 | 32 / 1938 | 4.6 / 202 | 1.4 / 9 | 1.6 / 14 | 6.7 / 49 |
| 32/50 | 3.2 / 19 | 7.2 / 34 | 63 / 3409 | 5.1 / 53 | 1.4 / 8 | 1.6 / 19 | 7 / 62 |
| 128/8 | 1 / 3.8 | 1 / 14 | 1.5 / 132 | 0.64 / 3 | 0.64 / 7.6 | 0.71 / 6.2 | 1.1 / 10 |
| 128/16 | 1.5 / 4.5 | 1.7 / 18 | 2.9 / 437 | 0.93 / 25 | 0.88 / 10 | 1.1 / 13 | 1.4 / 10 |
| 128/32 | 2.1 / 6.2 | 3 / 20 | 7.6 / 494 | 1.4 / 7.3 | 1.3 / 8.8 | 1.7 / 19 | 2.1 / 11 |
| 128/50 | 2.7 / 9.2 | 4.2 / 18 | 14 / 2673 | 1.8 / 80 | 1.9 / 17 | 2.5 / 18 | 2.7 / 17 |

Worst over σ: two Gram matrices 1.4 to 1.9; Householder 2.3 to 4.7;
`solve(q)` 11 to 213; second pass 1.2 to 28. The earlier prototype
(`solveForms`) is as good on the lines but 384 ε at the points (two Gram
matrices 68).

The stages on the same lines (median / worst ε):

| rows/families | exactForm | noLow | solvedForm | roundedW | form64 | S rounded once | stored |
|---|---|---|---|---|---|---|---|
| 32/4 | 0.21 / 0.35 | 0.21 / 0.35 | 0.22 / 0.54 | 0.27 / 5.6 | 0.37 / 13 | 1.3 / 12 | 4e6 / 4e14 |
| 32/8 | 0.21 / 0.42 | 0.22 / 0.76 | 0.23 / 2 | 0.32 / 2.4 | 0.45 / 8.6 | 1.8 / 20 | 2e10 / 4e14 |
| 32/16 | 0.21 / 0.46 | 0.22 / 0.56 | 0.85 / 48 | 0.37 / 10 | 0.63 / 10 | 2.8 / 25 | 3e11 / 3e14 |
| 32/32 | 0.21 / 0.56 | 0.26 / 13 | 3.8 / 202 | 0.6 / 21 | 1.5 / 123 | 4.7 / 90 | 3e8 / 2e14 |
| 32/50 | 0.21 / 0.58 | 0.29 / 1.3 | 4.7 / 55 | 0.67 / 14 | 2.8 / 42 | 5.5 / 97 | 2e4 / 7e12 |
| 128/8 | 0.21 / 0.35 | 0.21 / 0.35 | 0.22 / 1.5 | 0.25 / 2.9 | 0.31 / 4 | 1.2 / 5.4 | 9e9 / 1e15 |
| 128/16 | 0.21 / 0.32 | 0.21 / 0.32 | 0.23 / 14 | 0.29 / 9.1 | 0.42 / 10 | 1.9 / 321 | 6e11 / 3e15 |
| 128/32 | 0.22 / 0.34 | 0.22 / 0.54 | 0.26 / 2.4 | 0.35 / 4.9 | 0.53 / 4.8 | 2.6 / 18 | 4e12 / 5e15 |
| 128/50 | 0.22 / 0.35 | 0.22 / 0.52 | 0.7 / 80 | 0.39 / 14 | 0.61 / 15 | 3.6 / 23 | 1e13 / 5e15 |

The joint dual-solve points (median / worst ε): n = 12 (392 points):
two Gram 0.6 / 68, Householder 0.73 / 375, `solve(q)` 0.95 / 542, second
pass 0.85 / 542, `solveForms` 0.74 / 384, exactForm 0.21 / 4.2, solvedForm
0.51 / 534, noLow 0.22 / 3210, roundedW 5.8 / 5.6e7, form64 18 / 1.7e8,
S rounded once 2.7 / 5.7e6, σ 1.5 / 472. n = 20 (65 points): two Gram
0.83 / 32, `solve(q)` 1.1 / 26, roundedW 45 / 1.4e7.

Cores of both signs (`signedTail-6279936.txt`, A indefinite; median /
worst ε, worst over σ): signed 32/8 (178 programs) two Gram 1.6 / 12 (1.9σ),
`solve(q)` 2.6 / 95 (19σ), second 1 / 69 (17σ), refinement fails in 14,
GMRES 1.6 / 12 in at most 24 steps; signed 32/32 (199): two Gram 3.6 / 583
(2.6σ), `solve(q)` 33 / 6336 (346σ), second 5.7 / 761 (117σ), refinement
fails in 14, GMRES 3.6 / 583 in at most 14 steps; signed and cancelling
32/16 (189): two Gram 1.8 / 41 (2σ), refinement fails in 17, GMRES the
same as two Gram in at most 17 steps; signed 128/50 (40): two Gram 4.8 / 84
(2.3σ), `solve(q)` 22 / 604 (79σ), second 2.8 / 46 (3.1σ), refinement fails
in 16, GMRES within 3.3σ in at most 39 steps; signed and cancelling 128/32
(40): two Gram 2 / 36 (2.2σ), refinement fails in 5, GMRES at most 31 steps.

A diagonal over four decades (`spreadCheck-6279936.txt`; median / worst,
worst over σ): 32/16 two Gram 2.9 / 6.2 (1.6σ), `solve(q)` 4.2 / 737
(50σ); 32/32 5.3 / 17 (0.32σ; σ is 53 / 267 there), `solve(q)` 0.25 / 841
(62σ); 128/32 3.1 / 7.8 (1.8σ), `solve(q)` 4.9 / 590 (25σ). x formed in
two words changes nothing (worst 6.2, 17, 7.7); an exact factor rounded
once gives 5.2, 4.2, 3.8.

## Open

- Pointwise couplings and rule parts in D's place: read (finding 9 of the
  second round), not built or tested.
- The note's two untried ideas for keeping the two words local (remainders
  last with their own coordinates; remainders as forces) were not tried;
  the Float64 factorization with residuals in two words keeps the wide work
  at O(m²) a step without them.
- Literature: not checked against the papers (the brief's item 8, lowest
  priority). The statements leaned on here, from memory: Cholesky QR twice
  is orthogonal to O(ε) for κ(X) up to about ε^(-1/2) (Yamamoto, Nakatsukasa,
  Yanagisawa and Fukaya 2015), shifted Cholesky QR to about ε^(-1)
  (Fukaya et al. 2020); refinement by GMRES preconditioned with a
  low-precision factorization converges where plain refinement does not
  (Carson and Higham 2017, 2018); Cholesky of a graded positive definite
  matrix is accurate in the scaled sense (Demmel and Veselić 1992), which
  fits refinement converging in two steps where I + S ≻ 0 and not
  otherwise.
- The count certificate's norms: in floating point in `columnSolve.jl`
  (second round, finding 2); the first round's scripts take them in
  BigFloat.
- The GMRES path on dual-solve points with A indefinite: second round,
  finding 3.

## Files and how to run

From the repository's root, with the experiments environment (the
playground's, both packages by path):

    julia --project=ENV experimental/columnFactor/validate.jl
    julia --project=ENV experimental/columnFactor/lines.jl n F FIRST LAST OUT
    julia --project=ENV experimental/columnFactor/factorVariants.jl n F FIRST LAST OUT
    julia --project=ENV experimental/columnFactor/formVariants.jl n F FIRST LAST OUT
    julia --project=ENV experimental/columnFactor/cases.jl CASE n F FIRST LAST OUT
    julia --project=ENV experimental/columnFactor/signedTail.jl CASE n F FIRST LAST OUT
    julia --project=ENV experimental/columnFactor/counts.jl n F FIRST LAST OUT
    julia --project=ENV experimental/columnFactor/countReproducer.jl
    julia --project=ENV experimental/columnFactor/points.jl OUT FILE...
    julia --project=ENV experimental/columnFactor/acrossGroups.jl OUT FILE...
    julia --project=ENV experimental/columnFactor/heldFactor.jl n F SPREAD FIRST LAST OUT
    julia --project=ENV experimental/columnFactor/spreadCheck.jl n F SPREAD FIRST LAST OUT
    julia --project=ENV experimental/columnFactor/woodburyCheck.jl
    julia --project=ENV experimental/columnFactor/cost.jl [n:F ...]
    julia --project=ENV experimental/columnFactor/columnSolveTests.jl
    julia --project=ENV experimental/columnFactor/columnSolveCheck.jl KIND
    julia --project=ENV experimental/columnFactor/countsCertified.jl n F FIRST LAST OUT
    julia --project=ENV experimental/columnFactor/rungs.jl own|spread|flat OUT
    (own, and columnSolveCheck.jl's points, read the dual solves' points
    from the directory in COLUMN_FACTOR_POINTS)
    julia --project=ENV experimental/columnFactor/shiftedPoints.jl OUT FILE...
    julia --project=ENV experimental/columnFactor/dSpread.jl OUT
    julia --project=ENV experimental/columnFactor/costFinal.jl [n:F ...]
    julia experimental/columnFactor/summary.jl [SEEDS32 SEEDS128] FILE...
    python3 experimental/columnFactor/tables.py KIND FILE...
    COLUMN_FACTOR_PLAYGROUND=<the playground's root> [SEEDS=…] [WIDTHS=…] \
        julia --project=ENV experimental/columnFactor/dualSolves.jl \
        shipped|factor|guarded|jitter OUT own|joint|parts|clocks...
    julia --project=ENV experimental/columnFactor/dualSolveErrors.jl OUT SAMPLE...
    julia --project=ENV experimental/columnFactor/dualSolveCase.jl REGEX SAMPLE...
    python3 experimental/columnFactor/dualSummary.py

The notes' table itself: `experimental/familyForms/basisYardstick.jl`
(records `results/basisYardstick-6279936.txt`, `-exact-`). Every run here:
one Julia thread, one BLAS thread, the faer backend, on the efficiency
cores (logical CPUs 16 to 23), 16 GB a process.

- `columnSolve.jl`: the reference implementation (module `ColumnSolve`);
  `columnSolveTests.jl` its tests; `IMPLEMENTATION.md` the map onto
  `src/solve`; `columnSolveCheck.jl`, `countsCertified.jl`, `rungs.jl`,
  `shiftedPoints.jl`, `dSpread.jl`, `costFinal.jl` its measurements
  (records in `results/countsCertified/` and `results/rungs/`).
- `dualSolves.jl`: the factor inside the playground's dual solves (the
  third round), `dualSolveErrors.jl` and `dualSolveCase.jl` the exact
  errors and the anatomy of its samples, `dualSummary.py` the tables
  (records in `results/dual/`: one TSV a set, mode and widths; the shipped
  runs' guard records, gzipped; `sampleErrors.tsv`, `dualSolveCase.txt`).
- `columnFactor.jl`: the prototype (module `ColumnFactor`).
- `references.jl`: exact references, the sensitivity, the earlier
  prototypes and the notes' second pass brought in.
- `lines.jl`, `summary.jl`: the nine lines and their tables.
- `factorVariants.jl`, `formVariants.jl`, `heldFactor.jl`,
  `spreadCheck.jl`: the factor's and the form's variants.
- `cases.jl`, `signedTail.jl`: what the note did not cover.
- `points.jl`, `acrossGroups.jl`: the dual-solve points.
- `counts.jl`, `countReproducer.jl`: the counts.
- `cost.jl`: the times.
- `results/<script>-6279936.txt`: the summaries; `results/*/`: the raw
  records, one line a program.
