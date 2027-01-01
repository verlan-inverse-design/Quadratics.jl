# The Davidson methods' solves and counts at a shift, by merged points

A prototype. Nothing in the package loads this folder, and CI does not run its tests. It answers the question of W34 of the plan (`docs/plans/plan.md`, §5.12): whether `TwoPathDavidson` and `ShiftInvertDavidson` can take their solves and certified counts at a shift from the merged solve's points instead of the bordered systems, at what cost, and where they cannot.

**The method.** The two methods run as they are (`src/rules/davidson.jl`, `src/rules/shiftInvert.jl`). What they ask of a quadratic at a shift they ask of a `_ShiftedSystems`; the prototype puts merged points in it, in the field `pairs`, and adds methods for the few functions that read a bordered system. A point is `MergedEigen._pointAt!`'s (`experimental/mergedEigen/`), its solve is `_pointSolve`, its count `_countAt!`, and a count and the solve after it at the same shift share one point. `onMergedPoints(f; options...)` runs `f()` so; its options are the guard's bound (`amplification`, 16), the correction rounds of a solve (`rounds`, 0) and the further counts that an open one may take.

| file | what it holds |
|---|---|
| `mergedDavidson.jl` | the module `MergedDavidson`; comments marked MISFIT say where a function of the package did not serve as it is |
| `references.jl` | the instances with their seeds, the trace of what the method asks, and the references in BigFloat |
| `measure.jl` | the tables below, one mode each; its head lists them |
| `tests.jl` | the tests, run by hand |

Tables give the median and, after the comma, the worst. A solve's error is in $\varepsilon$ times the solution's norm, an eigenvalue's in $\varepsilon\lVert\mathbf{A}\rVert$. *Bordered* is the package as it is. Times are the least of five alternated runs on a loaded machine: an indication. Every instance has a seed of its own, and none was changed after it was seen.

## The answer

For accuracy and certificates, yes, up to 256 free rows with couplings and at any size measured without. `TwoPathDavidson` on merged points converged on all 94 instances of the tests and the stress campaign with the same iterations and products as on the bordered systems, and its bracket held the exact eigenvalue in each. No certified count was wrong. The solves are as accurate as the bordered ones or better, and with one correction round they are accurate to a rounding at the median. Where the package side has a core of stiffness $10^4$ that saves the method most of its work: 12 products instead of 85 to 130.

For time, no. Merged points were slower on every one of these instances: 1.2 to 25 times end to end, and up to 140 times on package sides of 100 and 1000 rows with 20 columns a block. Two costs stand out in the single questions measured below. A third of the method's shifts have entries of the diagonal below them; a point raises every such row, and its time grows roughly as the cube of their number. And a count with couplings takes the dense solve in the wide type. The runs end to end were not profiled.

Three things cannot be done at all: a certified count with couplings beyond 256 free rows (the method then needs 110 to 120 products instead of 8 to 10, and up to 700 times the time), a solve above the whole diagonal beyond 256 free rows, and the parts of the methods that read the bordered systems' compression (below, *What did not fit*).

## What the method asks

The questions of `TwoPathDavidson` as it is on 94 instances, 47 in each of Float64 and ComplexF64: the tests' shapes with rule parts (28), the package's own vector (8), a deflated bottom (4), clusters (6), and 24 seeds of the stress campaign (48). The package side has 7 rows at the median, 12 at the most (`measure.jl ask`).

| asked by | questions | instances | with a solve | no entry of the diagonal below the shift | every entry below | right-hand sides |
|---|---|---|---|---|---|---|
| `_rayleighFunctionalRoot` | 3746 | 94 | 3742 | 2389 | 11 | 2, 10 |
| `_twoPathCheck` | 603 | 94 | 0 | 442 | 61 | |
| `_deflatedRoot` | 161 | 22 | 161 | 161 | 0 | 5, 9 |
| `_clusterSize` | 22 | 22 | 0 | 8 | 0 | |

So 1532 of 4532 questions have entries of the diagonal below the shift. Six entries of the diagonal are within a factor of 16 of the shift at the median. The search for the root of the Rayleigh functional closes in on an eigenvalue of the package side again and again: its shifts reach a condition of $\mathbf{Q} - \sigma$ of $10^{16}$, and twice an eigenvalue exactly.

## A solve at those shifts

Each distinct question that has a solve, answered again by systems made new for it: 3487 of them. The table has the 3483 with a finite reference and a solution on both sides.

| instances | solves | condition of $\mathbf{Q} - \sigma$ | bordered | merged | merged, guard at $\infty$ | merged, one round |
|---|---|---|---|---|---|---|
| shapes | 1168 | 56, 8e6 | 12, 7e5 | 9.2, 8e5 | 9.4, 8e5 | 0.51, 5e4 |
| own vector | 420 | 2e7, 5e15 | 0.07, 0.92 | 0.06, 0.70 | 0.06, 0.70 | 0.06, 0.70 |
| deflated | 196 | 3e6, 3e14 | 3e5, 6e13 | 1.9, 2e8 | 1.9, 2e8 | 0.52, 2e7 |
| clusters | 320 | 1e7, 2e15 | 0, 0.95 | 0, 0.47 | 0, 0.47 | 0, 0.47 |
| stress | 1379 | 1e3, 2e15 | 27, 9e5 | 8.7, 5e5 | 8.7, 5e5 | 0.36, 8e4 |

- Relative to the condition, the merged error is at most 5.8, the bordered at most 162, and one round's at most 0.81.
- The merged solve is worse than the bordered by more than twofold (and by more than one rounding) in 294 questions, by more than tenfold in 27, the most 250 times (stress 21, Float64, condition 4e5: 105 beside 2.6e4). The bordered is worse than the merged by more than twofold in 932, tenfold in 510. With one round the merged is worse by twofold in 22.
- At most 6 rows are raised. A point takes one Gram matrix as a rule (3168 of 3487), 3 at the most, with the guard at $\infty$ 2 at the most.
- The factored form declines in 273 questions, where every entry is below the shift or more than half of the rows would be raised, and the dense solve in the wide type answers there, with 0.28 at the median.

## A count at those shifts

The same 3487 questions, against the eigenvalues in BigFloat.

| count by | certain and right | open | certain and wrong |
|---|---|---|---|
| bordered systems | 3486 | 0 | 1 |
| the point's own certificate | 3397 | 90 | 0 |
| and by the diagonal first | 3485 | 2 | 0 |
| and by the dense solve instead | 3483 | 4 | 0 |
| all of them | 3485 | 2 | 0 |

The two open counts, and the bordered systems' wrong one, are at shifts that agree with an eigenvalue to the last place (conditions of 2e16 and 3e16). The wrong one (stress 17, ComplexF64) has couplings and no factor group: $\sigma = 3.322714175001133$ lies $0.12\varepsilon\lVert\mathbf{A}\rVert$ above the least eigenvalue, and the count is certified as 0 where it is 1. One unit in the last place to either side it is right. The bordered systems count there on the pointwise part as it was factorized in the working precision, which would explain a miss of that size; the points leave the count open.

At a shift that is an entry of the diagonal, as `_deflatedRoot`'s is, the count by the diagonal first came back open, and the methods then took up to 59 products instead of 10. Counting at the two neighbouring numbers instead (`_besideCount`) closes it.

## The method end to end

`measure.jl method`. Every status is `:converged` and every bracket holds the eigenvalue, both ways, and with the guard at $\infty$ and with one round.

| instances | number | iterations | products | error, bordered | error, merged | open counts, merged | time, bordered (ms) | time, merged | ratio |
|---|---|---|---|---|---|---|---|---|---|
| shapes | 28 | 9, 9 | 12, 12 | 0.041, 0.41 | 0.041, 0.25 | 0, 0 | 3.6, 8.6 | 24, 62 | 6.7, 16 |
| own vector | 8 | 7, 7 | 10, 10 | 0.015, 0.70 | 0.015, 0.70 | 0, 0 | 1.7, 1.8 | 4.3, 5.0 | 2.6, 2.9 |
| deflated | 4 | 8, 8 | 11, 11 | 0.22, 0.69 | 0.22, 0.69 | 0, 2 | 2.4, 2.5 | 20, 35 | 8.6, 14 |
| clusters | 6 | 7, 7 | 10, 10 | 0.34, 1.3 | 0.34, 1.3 | 0, 0 | 2.5, 3.1 | 7.4, 13 | 2.7, 4.3 |
| stress | 48 | 5, 7 | 8, 10 | 0.065, 0.53 | 0.043, 0.55 | 0, 5 | 2.5, 6.3 | 12, 45 | 5.4, 25 |

Iterations and products are the same both ways in every instance. The bordered systems left no count open; the merged ones did in 4 instances, 17 counts, without effect on the result. The least ratio of the times is 1.2.

**Without rule parts** (`measure.jl inverted`): `ShiftInvertDavidson` on programs with the least eigenvalue placed at $10^{-2}$, $10^{-8}$ and $-10^{-2}$, stiffness 1 and $10^8$. The trace does not cover this method, so its solves and counts are not in the table.

| rows | instances | iterations, bordered | merged | one round | error, bordered | merged | ratio of times |
|---|---|---|---|---|---|---|---|
| 48 | 12 | 6.5, 17 | 6.5, 11 | 6.5, 25 | 0.015, 0.57 | 0.13, 0.69 | 2.7, 3.9 |
| 300 | 12 | 7, 12 | 7, 8 | 7, 8 | 0.058, 2.3 | 0.14, 2.7 | 2.2, 3.0 |

All converged and held. The iterations differ in two instances (35010: 17, 11 and 25; 35024: 12, 8 and 8). The one with 25 was not looked into.

**A package side of many rows** (`measure.jl long`; no reference, 2 instances a line). The two eigenvalues agree within $0.04\varepsilon\lVert\mathbf{A}\rVert$, no count is open, and iterations and products agree.

| rows | columns a block | time, bordered (ms) | time, merged | ratio |
|---|---|---|---|---|
| 100 | 4 | 4.4, 5.2 | 61, 95 | 13, 18 |
| 100 | 20 | 16, 20 | 1800, 2700 | 110, 140 |
| 1000 | 4 | 11, 14 | 240, 460 | 18, 32 |
| 1000 | 20 | 33, 44 | 2900, 4800 | 77, 110 |
| 10 000 | 4 | 2500, 4200 | 18 000, 31 000 | 6.3, 7.4 |
| 10 000 | 20 | 9200, 15 000 | 27 000, 32 000 | 4.4, 6.6 |

With 20 columns and 100 rows, one round halves the solves that the search for the root takes (109 and 104 to 51 and 49), since its values are no longer moved by the solves' errors. What that saves in time was not measured.

## The limits

**Entries of the diagonal below the shift** (`measure.jl deep`, and `most` for 330 rows; one count and one solve with 4 right-hand sides, 2 instances a line). The part is that of the diagonal's entries below the shift.

| rows | part below | rows raised | error, bordered | merged | one round | time, bordered (ms) | time, merged |
|---|---|---|---|---|---|---|---|
| 100 | 0 | 0 | 0.90, 0.92 | 1.0, 1.1 | 0.27, 0.30 | 0.20 | 0.90 |
| 100 | 0.1 | 10 | 14, 20 | 8.1, 8.5 | 0.25, 0.26 | 0.21 | 1.6 |
| 100 | 0.5 | 51 | 60, 98 | 10, 14 | 0.22, 0.23 | 0.33 | 21 |
| 100 | 0.9 | 90 | 26, 30 | 7.3, 8.7 | 0.26, 0.30 | 0.41 | 85 |
| 100 | 1 | dense | 0.75, 0.85 | 0.25, 0.25 | 0.25, 0.25 | 0.35 | 37 |
| 240 | 0 | 0 | 1.3, 1.6 | 0.78, 0.93 | 0.33, 0.33 | 0.22 | 0.85 |
| 240 | 0.1 | 24 | 20, 26 | 40, 58 | 0.22, 0.23 | 0.24 | 4.5 |
| 240 | 0.5 | 120 | 110, 180 | 23, 34 | 0.28, 0.29 | 0.46 | 170 |
| 240 | 0.9 | 216 | 22, 39 | 7.8, 12 | 0.23, 0.23 | 0.47 | 900 |
| 240 | 1 | dense | 140, 280 | 0.48, 0.69 | 0.48, 0.69 | 0.46 | 420 |
| 330 | 0.1 | 33 | 49, 77 | 19, 22 | 0.22, 0.23 | 0.32 | 8.9 |
| 330 | 0.5 | 166 | 71, 87 | 27, 37 | 0.24, 0.25 | 0.49 | 760 |
| 330 | 0.9 | 297 | 92, 170 | 3.2, 4.3 | 0.23, 0.24 | 0.53 | 3400 |
| 330 | 1 | none | 2.4, 3.7 | no solve | no solve | 0.28 | 1.2 |

The guard at $\infty$ gains nothing here: the rows raised are those whose entries are not positive, which every point must raise, and the times are the same. Every count is certified; above the whole diagonal only by the diagonal first, or up to 256 rows by the dense solve. A block of 330 rows with every entry below the shift has no solve: the factored form needs a positive entry, and the dense solve takes 256 rows. There $\mathbf{A} - \sigma$ negated would have a point; this was not built.

**Couplings on the package side** (`measure.jl coupled`; the same question, 2 instances a line):

| rows | part below | error, bordered | merged | one round | counts, merged | time, bordered (ms) | time, merged |
|---|---|---|---|---|---|---|---|
| 60 | 0 | 1.9, 2.3 | 1.7, 2.0 | 0.61, 0.62 | certified | 0.38 | 19 |
| 60 | 0.1 | 170, 300 | 10, 14 | 1.1, 1.5 | certified | 0.43 | 20 |
| 60 | 0.5 | 170, 330 | 14, 27 | 0.27, 0.29 | certified | 0.35 | 18 |
| 240 | 0 | 1.5, 1.9 | 1.3, 1.7 | 0.45, 0.48 | certified | 0.57 | 750 |
| 240 | 0.1 | 490, 510 | 210, 300 | 0.46, 0.51 | certified | 0.61 | 780 |
| 240 | 0.5 | 80, 92 | 14, 27 | 0.30, 0.33 | certified | 0.62 | 1000 |
| 330 | 0 | 1.3, 1.5 | 1.0, 1.2 | 0.44, 0.44 | **open** | 0.39 | 1.1 |
| 330 | 0.1 | 350, 520 | 47, 57 | 0.51, 0.53 | **open** | 0.39 | 2.5 |
| 330 | 0.5 | 340, 570 | 40, 69 | 0.33, 0.37 | **open** | 0.63 | 43 |

The bordered systems certify all 18. The points certify a count with couplings by the dense solve alone, which is most of their time up to 256 rows and is not there beyond. End to end the open counts cost the method its fast path (`measure.jl longCoupled`, couplings in pairs, 4 columns a block, no reference; 2 instances a line):

| rows | products, bordered | merged | solves, bordered | merged | open counts, merged | ratio of times |
|---|---|---|---|---|---|---|
| 300 | 10, 10 | 111, 114 | 43, 43 | 2, 2 | 4 of 4 questions | 11, 20 |
| 1000 | 8.5, 9 | 114, 120 | 35, 35 | 2, 2 | 4 of 4 questions | 380, 700 |

The search for the root of the Rayleigh functional needs certain counts and gives up on open ones; the method then converges by its other corrections, at some twelve times the products. The eigenvalues still agree within $0.13\varepsilon\lVert\mathbf{A}\rVert$.

**A stiff core on the package side** (`measure.jl stiff`; one more column over all rows, 6 instances a line):

| stiffness | products, bordered | merged | merged, one round | error of the last solve, bordered | merged | one round | ratio of times |
|---|---|---|---|---|---|---|---|
| $10^4$ | 96, 130 | 12, 130 | 12, 12 | 5e4, 1e5 | 0.26, 4e4 | 0.26, 0.46 | 4.5, 8.0 |
| $10^8$ | 92, 133 | 92, 133 | 90, 119 | 2e8, 6e8 | 0.24, 2e8 | 0.24, 0.36 | 4.4, 7.3 |
| $10^{12}$ | 33, 39 | 33, 39 | 33, 39 | 9e3, 3e5 | 0.32, 5e5 | 0.28, 0.50 | 4.8, 10 |

At $10^4$ the bordered solves' error keeps the method from closing on the root of the Rayleigh functional, and it falls back on more products. Four of the six merged runs do not have this, because the dense solve made their points; the two on factored points do, until one round is taken. From $10^8$ on the two ways end alike: the eigenvalue is off by up to $2800\varepsilon\lVert\mathbf{A}\rVert$ in both, inside the bracket each reports.

**Single precision** (`measure.jl single`): 14 instances in each of Float32 and ComplexF32, all converged, all brackets holding, no count open; iterations and products alike at the median and the most; the error 0.060, 0.17 and 0.049, 0.21 beside the bordered 0.068, 0.47 and 0.038, 0.32; the time 2.7, 4.0 and 2.9, 5.0 times the bordered.

## The counts of Lanczos's sign

`PreconditionedLanczos`'s sign takes certified counts at both ends of a window about zero (`_signSystems`). On the family of its tests, one column $2^{20}(1, …, n)$ over a diagonal $\delta$ whose first entry is $\delta$, $2.5 \cdot 10^{-4}\delta$ or $-\delta/4$, for eight $\delta$ from $4 \cdot 10^{-19}$ to 400 and 12 and 300 rows, all 96 counts are certified and right by the bordered systems, by the points alone, by the diagonal first and by the dense solve (`measure.jl sign`). The points would serve there.

## What did not fit

- **The choice cannot be handed in.** `_twoPathCheck`, `_packageBottom` and `ShiftInvertDavidson`'s `_definiteCheck` make their `_ShiftedSystems` themselves, so the prototype switches by a global. In the package, `_ShiftedSystems` would hold either kind of structure, and the return types that name `_BorderedSystem` in `src/solve/direct/shifts.jl` (`_shifted`, `_solvingSystem`) would name an abstract one.
- **`DirectEigen` on the package side.** `_packageEigen` and `_packageLowerBound` call it by name. The option that W30 plans would serve them; the prototype sends these calls to `mergedEigen`.
- **`_bracket` and `_bracketFloor`** read the compression of the bordered systems, which a method on points would no longer make.
- **`_pointAt!`** gives no dense point where the columns are held, since the least eigenvalue's search needs no solve there; the prototype goes on to `_densePoint` itself.
- **`_solverAt`** weighs a solution for the search's reach and takes no rounds; the prototype calls `_pointSolve`.
- **`_eliminatedCount!` at an entry of the diagonal** comes back open where a column has nothing on the other rows, and `_denseCount!` factors the matrix at the shift zero, which is singular where the bottom is deflated ($\tau = -\lambda_1$). `_besideCount` and `_denseCountAt` go around both.
- **Deflation** (`_deflatedPackage`) adds the found vectors as a factor group over all rows, so that each needs a new column factor.
- **The raised rows** are the cost to remove before the methods could move: the bordered systems take the same shifts at a small set and never raise.

## A device

None was run. The points and their solves (`_factoredPoint`, `_mergedPoint`, `_pointSolve`) and the point's own count (`_countModel`, `_modelCount`) are the package's, written for either. The count by the diagonal first is on the host only, the dense solve moves its matrix to the host, and the trace and the references are on the host.

## What is open

- A form for shifts with many entries below them that does not raise them all; the same with the sign turned where every entry is below.
- A certified count with couplings beyond 256 free rows.
- The time with one round, and the instance of `ShiftInvertDavidson` that takes 25 iterations with it.
- Package sides with several blocks solved apart (`blockPlan`): every measurement takes the package side whole.
