# The tail where cores cancel on a column that leaves

**Status: measured, 2026-12-28.** Asked by the session on the solve, whose reproducer this folder runs: on programs whose cores of opposite signs cancel on a column that leaves the basis, a few solved forms in 30 000 are off by thousands to millions of ε of A's largest entry, more of them under the order of the columns by distance (`claude/basis-by-distance`) than under `main`'s, which holds that order up. The cause they gave is the cut on `lowr` in `_projectedOff` (src/solve/columnBasis.jl): what the rounding of a folded column's coefficients lost is kept only above 100 ε times `_leftRounding` times the column's size. They asked for two remedies to be measured, (a) the cut for `lowr` at a part of today's and (b) `lowr` from the remainder of the rounded coefficients formed without rounding, under both orders, in Float32, on the cases that the cut protects, and for what (b) costs.

Nothing under `src/` is changed. `coreTail.jl` reads the package's own text of `_projectedOff` from the package in use, replaces the lines that form `lowr`, and defines the function again in the running session; it stops if those lines are not as they were (they are the same on `main` at `29b1252` and on `claude/basis-by-distance` at `8fbb901`). The programs are those of the solve session's `experimental/familyForms/coreLeaves.jl` at `8fbb901`, whose `tails` this script reproduces line for line.

What Sean decided on these numbers (2026-12-28): the remainder is the fix, and the forms that the working precision's fold leaves at 100 to 300 ε are accepted as they are ("we could play with the pivots but there isn't much of a point"). The price of the remainder led to his question whether the entries' exactness says where it is needed: the last form below, measured the same way.

## In short

- **The tail has three causes, and `lowr` has a part in two.** Of 90 000 programs under each order, 51 forms (`main`) and 73 (by distance) are off by more than 100 ε. A lost part dropped by the cut: 9 and 28, which are 6 of `main`'s 8 forms off by more than 1000 ε and all 22 by distance. A correction that is itself short, on a skew basis: 3 and 2. And 39 and 43 that `lowr` has no part in: a core folded in the working precision by the rule's own allowance (`_PIVOT_TERMS`), 270 ε at most.
- **The remainder closes both of the first two.** With it no form of the 90 000 is off by more than 300 ε under either order (the largest is 270), every form above 100 ε is the working precision's fold, and the two orders are level: 39 and 43, 37 of them the same programs.
- **A lower cut is no fix.** It thins the dropped parts in proportion to itself, leaves the short corrections where they are, and from a hundredth of today's down it lets noise in beside an exact coefficient: with no cut, 27 of 2 000 exact copies on a skew basis are off by more than 100 ε.
- **The order by distance is not at fault.** Its bases are the better conditioned ones, and its coefficients are smaller beside their columns: the cut drops 124 real lost parts in its 90 000 programs for `main`'s 44, where the coefficients' sizes let 2.4 times as many be expected.
- **The remainder costs up to two to three times `solve(q)`** where a quarter of 96 columns leave, since it is formed one kept column after another over all the rows; nothing at 4 columns.
- **It is needed only where a coefficient is inexact, which its bits show.** Formed for those columns alone that leave with a coefficient whose mantissa is not short, it gives the same forms on all 90 000 programs under both orders. Where the columns that leave are sums or differences of two others it is not formed at all, and `solve(q)` takes what it takes today; where they are combinations of many others, the coefficients on the basis that is kept are ratios, the remainder is formed, and the price is the whole one.

## The programs, and what is counted

`coreLeaves.jl`'s program of a seed has 1 to 4 rows and 1 to 3 columns more than rows, of whole numbers from −3 to 3, the last column in the span of the others (Uz = 0 for a z of whole numbers), under a core C = w ccᵀ − w(1 − τ)(c + z)(c + z)ᵀ and a light multiple of the identity: two cores of weight w up to 2⁴⁹ that leave wτ, τ down to 2⁻³⁹. The form's error is the largest entry of the solved form's matrix less the stored quadratic's, both in BigFloat of 1024 bits, in ε of A's largest entry.

Beside `tails`' own lines, `coreTail.jl` puts every form that is off by more than 100 ε under one cause:

- **a part dropped**: the cut dropped, on a column that leaves, a lost part of a hundredth of itself or more (noted with `--lowr=noted`, which is the package's arithmetic with a note of what `withoutSmall!` zeroes);
- **the correction short**: none was dropped, and yet the dependence on the basis, (R + lowR)z, which is zero for exact coefficients whatever the basis is made of, is off zero by more than 2¹⁴ε² (8 × 10⁻²⁸; the extended precision has it to 10⁻²⁹ or better, and a core that leaves wτ moves by 1/(τε) of it);
- **the working precision's fold**: the dependence is right and `_cancels` answered no for the group, so that its core was formed in the working precision;
- **the column kept**: the dependence is z itself, a half or more: the column that is in the span did not leave (Float32 only, below).

## What the tail is made of

| the order | lowr | seeds | off by more than 30 ε | 100 | 300 | 1000 | the largest, ε | a part dropped | the correction short | the working precision's fold |
|---|---|---|---|---|---|---|---|---|---|---|
| main | today's | 1 to 30 000 | 99 | 16 | 2 | 2 | 52 000 | 3 | 0 | 13 |
| main | today's | 30 001 to 60 000 | 87 | 17 | 4 | 3 | 7.4e6 | 3 | 1 | 13 |
| main | today's | 60 001 to 90 000 | 80 | 18 | 3 | 3 | 4.4e5 | 3 | 2 | 13 |
| main | today's | **all 90 000** | **266** | **51** | **9** | **8** | **7.4e6** | **9** | **3** | **39** |
| main | the remainder | 1 to 30 000 | 92 | 13 | 0 | 0 | 201 | – | 0 | 13 |
| main | the remainder | 30 001 to 60 000 | 81 | 13 | 0 | 0 | 191 | – | 0 | 13 |
| main | the remainder | 60 001 to 90 000 | 74 | 13 | 0 | 0 | 270 | – | 0 | 13 |
| main | the remainder | **all 90 000** | **247** | **39** | **0** | **0** | **270** | **–** | **0** | **39** |
| main | the remainder where a coefficient is inexact | 1 to 30 000 | 92 | 13 | 0 | 0 | 201 | – | 0 | 13 |
| main | the remainder where a coefficient is inexact | 30 001 to 60 000 | 81 | 13 | 0 | 0 | 191 | – | 0 | 13 |
| main | the remainder where a coefficient is inexact | 60 001 to 90 000 | 74 | 13 | 0 | 0 | 270 | – | 0 | 13 |
| main | the remainder where a coefficient is inexact | **all 90 000** | **247** | **39** | **0** | **0** | **270** | **–** | **0** | **39** |
| by distance | today's | 1 to 30 000 | 125 | 25 | 8 | 6 | 1.9e6 | 9 | 1 | 15 |
| by distance | today's | 30 001 to 60 000 | 108 | 23 | 8 | 7 | 3.4e7 | 9 | 0 | 14 |
| by distance | today's | 60 001 to 90 000 | 101 | 25 | 9 | 9 | 6.3e6 | 10 | 1 | 14 |
| by distance | today's | **all 90 000** | **334** | **73** | **25** | **22** | **3.4e7** | **28** | **2** | **43** |
| by distance | the remainder | 1 to 30 000 | 114 | 15 | 0 | 0 | 201 | – | 0 | 15 |
| by distance | the remainder | 30 001 to 60 000 | 98 | 14 | 0 | 0 | 191 | – | 0 | 14 |
| by distance | the remainder | 60 001 to 90 000 | 85 | 14 | 0 | 0 | 270 | – | 0 | 14 |
| by distance | the remainder | **all 90 000** | **297** | **43** | **0** | **0** | **270** | **–** | **0** | **43** |
| by distance | the remainder where a coefficient is inexact | 1 to 30 000 | 114 | 15 | 0 | 0 | 201 | – | 0 | 15 |
| by distance | the remainder where a coefficient is inexact | 30 001 to 60 000 | 98 | 14 | 0 | 0 | 191 | – | 0 | 14 |
| by distance | the remainder where a coefficient is inexact | 60 001 to 90 000 | 85 | 14 | 0 | 0 | 270 | – | 0 | 14 |
| by distance | the remainder where a coefficient is inexact | **all 90 000** | **297** | **43** | **0** | **0** | **270** | **–** | **0** | **43** |

(`–`: a dropped part is known with today's form alone.)

**A part dropped.** Seed 21421 under `main` (4 rows, 7 columns, kept 1, 3, 4 and 7; the form off by 52 000 ε, as the solve session has it): the coefficient R[1, 5] is −8/287, whose rounding lost 2.418 × 10⁻²⁰, 0.014 of half its last place and 0.71 of the cut, so `lowR` has zero there; the same coefficient at R[4, 2] lost more and kept it; every other entry of R + lowR is right to 10⁻²⁹. The cut is absolute and a rounding's lost part is anywhere up to half a last place, so an ordinary coefficient loses its correction whenever its lost part happens to be small.

**The correction short.** Seeds 57777, 62244 and 84199 under `main` (13 700, 3 750 and 296 ε) and 14682 and 63529 by distance (326 and 177 ε): no part is dropped, the bases' unit columns have Gram matrices of condition number 744, 1 170, 1 570, 539 and 1 610, and the dependence on the basis is off zero by 2 × 10⁻²³, 1.8 × 10⁻²³, 1.1 × 10⁻²², 1.1 × 10⁻²⁵ and 5 × 10⁻²⁵. The correction is formed from what the Gram matrix's coefficients leave of the column, which in double precision is right to `_leftRounding` of ε of its terms, 4 × 10⁻²² of the column, by the products of the split factors; on a basis as skew as these that is what it leaves in the coefficients. (That reading of the cause is from the code; what is measured is the dependence, and that the remainder repairs them: 57777, 62244 and 14682, run one by one, are off by 0.53, 2.9 and 0.35 ε with it, and none of the five is above 100 ε in its record.) No cut touches them: with no cut 14682 is off by 569 ε.

How common that is, apart from whether a core shows it: programs whose dependence on the basis is off zero by more than 2¹⁴ε², by the condition number of the basis's unit columns' Gram matrix, of 90 000:

| the order | lowr | 1 to 10 | 10 to 100 | 100 to 1000 | 1000 and more | the largest dependence |
|---|---|---|---|---|---|---|
| main | today's | 3 of 32 286 | 25 of 28 827 | 710 of 21 578 | 563 of 3 973 | 4.2 × 10⁻²⁰ |
| main | the remainder | 0 | 0 | 0 | 1 | 2.7 × 10⁻²⁷ |
| by distance | today's | 47 of 51 533 | 51 of 25 576 | 193 of 7 511 | 168 of 2 044 | 1.2 × 10⁻¹⁹ |
| by distance | the remainder | 0 | 0 | 0 | 0 | 9.3 × 10⁻³⁰ |

(The order by distance has the better bases: 51 533 of its 90 000 programs keep columns of condition number under 10, `main` 32 286.)

**The working precision's fold.** For all 39 and 43 `_cancels` answered no, and the dependence on the basis is right, to 4 × 10⁻²⁹ at the worst; 37 of each keep a single column. Seeds 8106 and 12571 (182 and 201 ε): the folded core is a 1 × 1 whose terms are 1 021 and 807 times what is left of it, under `_PIVOT_TERMS` = 1024, the rule's "at most that many times its rounding". No form of `lowr` moves one of them: with the remainder the forms above 100 ε are exactly these programs, under each order. 37 are the same programs under both orders.

## The cut, and why the order by distance shows more

The cut is 100 ε times `_leftRounding` times the column's size, and `_leftRounding` for four columns in double precision is 8 · 4 · 2⁻²⁴ = 1.9 × 10⁻⁶: 4 × 10⁻²⁰ beside a coefficient of 1. A lost part is anywhere up to half the coefficient's last place, so one of a coefficient ĉ (by its column's size over the folded column's) is dropped with probability about 200 `_leftRounding`/ĉ: 4 × 10⁻⁴/ĉ in Float64, and 0.07/ĉ in Float32, where `_leftRounding` is √ε.

| the order | lost parts kept | dropped at a tenth of the cut or more | a hundredth to a tenth | a thousandth to a hundredth | less (noise beside exact coefficients, mostly) | programs with a part dropped at a hundredth or more | expected for generic entries of these sizes |
|---|---|---|---|---|---|---|---|
| main | 221 454 | 42 | 2 | 45 | 148 373 | 42 | 200 of 221 506 |
| by distance | 255 289 | 116 | 8 | 0 | 102 566 | 117 | 472 of 255 429 |

- **The parts dropped are of ordinary coefficients**: of the programs with one dropped, the coefficient's median is 0.006 to 0.012 in each record, and two of them under `main` and one by distance are under 4 × 10⁻⁴. The parts themselves are 0.04 to 1.0 of the cut.
- **Fewer are dropped than generic entries would lose**: 89 parts of a thousandth of the cut or more under `main` for 200 that the sizes let expect, 124 for 472 by distance. These coefficients are ratios of small whole numbers, whose lost part is a multiple of a last place over the denominator and seldom small (−8/287 leaves 2/287 of one). On entries of 53 generic bits the rate would be the expected one.
- **The order by distance drops 2.8 times as many** (124 parts of a hundredth of the cut or more for 44), with 15% more coefficients on the columns that leave and smaller ones: the sizes alone let 2.4 times as many be expected. Its tail above 300 ε is 2.8 times `main`'s, 25 forms for 9. It is the same defect met more often.

## (a) The cut at a part of today's

Seeds 1 to 30 000, with coreLeaves.jl's `solve(q)` line (the solutions where the solve is not refined):

| the order | lowr | off by more than 30 ε | 100 | 300 | 1000 | the largest, ε | of those over 100 ε: the dependence on the basis off | the working precision's fold | solve(q) off by more than 30 ε, 1000 ε |
|---|---|---|---|---|---|---|---|---|---|
| main | today's | 99 | 16 | 2 | 2 | 52 000 | 3 | 13 | 761, 266 |
| main | the cut at 0.3 | 95 | 13 | 0 | 0 | 201 | 0 | 13 | 758, 264 |
| main | at 0.1 | 95 | 13 | 0 | 0 | 201 | 0 | 13 | 758, 264 |
| main | at 0.03 | 95 | 13 | 0 | 0 | 201 | 0 | 13 | 758, 264 |
| main | at 0.01 | 95 | 13 | 0 | 0 | 201 | 0 | 13 | 758, 264 |
| main | no cut | 94 | 13 | 0 | 0 | 201 | 0 | 13 | 763, 265 |
| main | the remainder | 92 | 13 | 0 | 0 | 201 | 0 | 13 | 758, 264 |
| main | the remainder where a coefficient is inexact | 92 | 13 | 0 | 0 | 201 | 0 | 13 | 758, 264 |
| by distance | today's | 125 | 25 | 8 | 6 | 1.9e6 | 10 | 15 | 717, 266 |
| by distance | the cut at 0.3 | 121 | 21 | 4 | 3 | 1.9e6 | 6 | 15 | 712, 264 |
| by distance | at 0.1 | 118 | 18 | 2 | 1 | 7.8e5 | 3 | 15 | 709, 262 |
| by distance | at 0.03 | 116 | 16 | 1 | 0 | 326 | 1 | 15 | 707, 261 |
| by distance | at 0.01 | 116 | 16 | 1 | 0 | 326 | 1 | 15 | 707, 261 |
| by distance | no cut | 116 | 16 | 1 | 0 | 569 | 1 | 15 | 711, 261 |
| by distance | the remainder | 114 | 15 | 0 | 0 | 201 | 0 | 15 | 707, 261 |
| by distance | the remainder where a coefficient is inexact | 114 | 15 | 0 | 0 | 201 | 0 | 15 | 707, 261 |

What the cut protects: 2 000 programs a line of 4 to 6 rows of generic 53-bit entries whose last column is a copy of another, or the exact sum of the first two, each column kept having 0.13, 0.25 or 0.7 of its length outside those before it (an eighth is the least that the rule keeps: the unit columns' Gram matrices have condition numbers of 485 at the median and 4 × 10⁴ at most for the copies at 0.13, 3.9 × 10³ and 1.7 × 10⁶ for the sums), under a core of 2⁴⁰ that leaves 2¹⁰. In each cell: forms off by more than 30 ε, by more than 100 ε, and the largest.

| the order | lowr | a copy, 0.13 outside | 0.25 | 0.70 | a sum, 0.13 outside | 0.25 | 0.70 |
|---|---|---|---|---|---|---|---|
| main | today's | 0, 0, 22.4 | 0, 0, 6.57 | 0, 0, 2.72 | 0, 0, 11.7 | 0, 0, 5.04 | 0, 0, 7.83 |
| main | the cut at 0.3 | 0, 0, 22.4 | 0, 0, 6.57 | 0, 0, 2.72 | 0, 0, 11.7 | 0, 0, 5.04 | 0, 0, 7.83 |
| main | at 0.1 | 0, 0, 22.4 | 0, 0, 6.57 | 0, 0, 2.72 | 0, 0, 11.7 | 0, 0, 5.04 | 0, 0, 7.83 |
| main | at 0.03 | 0, 0, 22.4 | 0, 0, 6.57 | 0, 0, 2.72 | 0, 0, 11.7 | 0, 0, 5.04 | 0, 0, 7.83 |
| main | at 0.01 | 0, 0, 22.4 | 0, 0, 6.57 | 0, 0, 2.72 | 1, 0, 77.9 | 6, 3, 221 | 0, 0, 7.83 |
| main | no cut | 8, 1, 156 | 1, 0, 41.2 | 0, 0, 2.72 | 6, 0, 77.3 | 23, 7, 588 | 10, 0, 85.3 |
| main | the remainder | 0, 0, 22.4 | 0, 0, 6.57 | 0, 0, 2.72 | 0, 0, 5.67 | 0, 0, 5.04 | 0, 0, 7.83 |
| main | the remainder where a coefficient is inexact | 0, 0, 22.4 | 0, 0, 6.57 | 0, 0, 2.72 | 0, 0, 5.67 | 0, 0, 5.04 | 0, 0, 7.83 |
| by distance | today's | 0, 0, 5.93 | 0, 0, 6.57 | 0, 0, 2.72 | 0, 0, 17.4 | 0, 0, 4.76 | 0, 0, 7.83 |
| by distance | the cut at 0.3 | 0, 0, 5.93 | 0, 0, 6.57 | 0, 0, 2.72 | 0, 0, 17.4 | 0, 0, 4.76 | 0, 0, 7.83 |
| by distance | at 0.1 | 0, 0, 5.93 | 0, 0, 6.57 | 0, 0, 2.72 | 0, 0, 17.4 | 0, 0, 4.76 | 0, 0, 7.83 |
| by distance | at 0.03 | 0, 0, 5.93 | 0, 0, 6.57 | 0, 0, 2.72 | 0, 0, 17.4 | 0, 0, 4.76 | 0, 0, 7.83 |
| by distance | at 0.01 | 0, 0, 5.93 | 0, 0, 6.57 | 0, 0, 2.72 | 0, 0, 17.4 | 0, 0, 4.76 | 0, 0, 7.83 |
| by distance | no cut | 111, 27, 678 | 7, 0, 53.8 | 0, 0, 2.72 | 1, 0, 35.4 | 6, 0, 79.6 | 16, 1, 108 |
| by distance | the remainder | 0, 0, 5.93 | 0, 0, 6.57 | 0, 0, 2.72 | 0, 0, 6.29 | 0, 0, 4.76 | 0, 0, 7.83 |
| by distance | the remainder where a coefficient is inexact | 0, 0, 5.93 | 0, 0, 6.57 | 0, 0, 2.72 | 0, 0, 6.29 | 0, 0, 4.76 | 0, 0, 7.83 |

- **Under `main` every part of today's cut from 0.3 down clears the range**, because its three dropped parts there were 0.37 to 0.71 of the cut; by distance the forms above 1000 ε go 6, 3, 1, 0 at 1, 0.3, 0.1 and 0.03 of it. A cut at a part f of today's drops f times as many: it moves the rate, and over 90 000 programs some are left at any f that still protects.
- **The short correction stays**: one form by distance at 326 ε at every level, 569 with no cut.
- **At a hundredth of today's, which is ε times `_leftRounding`, the sums under `main` begin to break** (3 of 2 000 above 100 ε at 0.25 outside), and with no cut the copies too: 27 of 2 000 above 100 ε by distance. The correction's own rounding beside an exact coefficient is what the cut is there to hide, and on these bases it reaches a hundredth of the cut, where the parts that should be kept begin at a twentieth of it.

## (b) The remainder

For the columns that leave, `_remainders(U, basis, lost, J[gone], K, r[:, gone])` (the generic method, by `_lostTo`), its two parts summed, the same `coefficients(...)` of its products with the columns taken, and no cut: `lowr` stays zero where r is zero. An exact coefficient has a remainder that is exactly zero.

- **No form of 90 000 is off by more than 300 ε under either order** (first table: 270 at most), and every one above 100 ε is the working precision's fold.
- **The dependence on the basis is right to 10⁻²⁷ on every basis** (table above): the remainder is a second correction from the coefficients as they are rounded, which is why it also repairs what one correction left.
- **The protected cases are as today or better**: none above 30 ε, and the sums at 0.13 outside go from 11.7 and 17.4 ε at most to 5.7 and 6.3.
- **`solve(q)` where it is not refined hardly moves** (761, 266 to 758, 264 forms off by more than 30 and 1000 ε under `main`): those solutions are off for the solve's own reasons, not the form's.

## Where the remainder is needed: a coefficient's bits

A coefficient that is exactly right (a copy's 1, a sum's ±1, a whole multiple, 3/4) has a short mantissa; one whose rounding lost something has all its bits. `--lowr=whereInexact` forms the remainder for those columns alone that leave with a coefficient that is not exact by its bits: the last half of its mantissa is not zero (26 bits in Float64, 12 in Float32), or the cut kept a lost part beside it. The other columns keep `lowr` as today's form has it, which is zero, under today's cut. The test reads the coefficients, |K| numbers a column, and no row.

- **The same forms on all 90 000 programs under both orders**: the counts above every threshold, the causes, the protected cases and both precisions' lines are the remainder's, and so is the dependence on the basis by condition number, to the digits printed (one median differs, 7.5 × 10⁻⁶¹ for 7.9 × 10⁻⁶¹).
- **In these programs about half the columns that leave have such a coefficient**: 116 144 of 222 549 under `main` and 122 069 of 222 578 by distance in the first range's records (52% and 55%; their `summary` and `protected` sets counted in), 55% and 59% in the other ranges'. Their dependences are ratios of whole numbers on bases chosen by weight, so that coefficients such as −8/287 are common. In the protected cases a quarter do: a copy's coefficient on a basis of condition number 10⁴ comes out one last place off 1, with its lost part kept, and is taken for inexact, which costs a remainder and no accuracy.
- **It is an inference and not a proof.** A coefficient of 53 generic bits has its last 26 zero once in 7 × 10⁷, and its lost part would have to fall under the cut as well (4 × 10⁻⁴ over its size) to be lost. No such case is among the 90 000, which could not show one.

## What the remainder costs

`coreTail.jl cost`, alone on the machine, four Julia and four BLAS threads, faer: one block of whole-number columns from −3 to 3 under a positive core and a diagonal of order one, the last quarter of the columns in the span of the others, as sums or differences of two of them, or as combinations of all of them by whole numbers from −2 to 2. `solve(q)` warm, the least of three, as it is and with the remainder; in one more solve, the seconds of the remainder's own part (`_remainders` and the coefficients of its products) and of the correction that is there today (`_leftOver`). Under `main` at `29b1252`; the record under the order by distance at `8fbb901` has the same ratios.

| the columns that leave | rows | columns | that leave | `solve(q)` as it is, ms | with the remainder | of that, the remainder's own | today's correction (`_leftOver`) | times as long |
|---|---|---|---|---|---|---|---|---|
| sums of two | 10 000 | 4 | 1 | 0.48 | 0.57 | 0.09 | 0.07 | 1.20 |
| sums of two | 10 000 | 24 | 6 | 3.37 | 5.87 | 2.43 | 0.85 | 1.74 |
| sums of two | 10 000 | 96 | 24 | 23.8 | 53.2 | 28.1 | 3.79 | 2.24 |
| sums of two | 100 000 | 4 | 1 | 5.70 | 5.64 | 0.00 | 0.00 | 0.99 |
| sums of two | 100 000 | 24 | 6 | 32.2 | 52.1 | 21.6 | 4.66 | 1.62 |
| sums of two | 100 000 | 96 | 24 | 270 | 552 | 299 | 30.7 | 2.05 |
| sums of two | 1 000 000 | 4 | 1 | 81.8 | 90.3 | 11.6 | 9.84 | 1.10 |
| sums of two | 1 000 000 | 24 | 6 | 533 | 791 | 295 | 100 | 1.48 |
| sums of two | 1 000 000 | 96 | 24 | 2 838 | 5 863 | 3 027 | 583 | 2.07 |
| dense combinations | 10 000 | 4 | 1 | 0.78 | 0.58 | 0.09 | 0.07 | 0.74 |
| dense combinations | 10 000 | 24 | 6 | 6.08 | 9.45 | 11.5 | 1.69 | 1.55 |
| dense combinations | 10 000 | 96 | 24 | 28.4 | 77.7 | 55.2 | 4.59 | 2.73 |
| dense combinations | 100 000 | 4 | 1 | 8.40 | 10.2 | 1.91 | 2.18 | 1.22 |
| dense combinations | 100 000 | 24 | 6 | 61.5 | 97.6 | 38.8 | 14.2 | 1.59 |
| dense combinations | 100 000 | 96 | 24 | 300 | 911 | 582 | 88.8 | 3.04 |
| dense combinations | 1 000 000 | 4 | 1 | 76.0 | 97.2 | 20.0 | 14.3 | 1.28 |
| dense combinations | 1 000 000 | 24 | 6 | 551 | 1 060 | 513 | 184 | 1.92 |
| dense combinations | 1 000 000 | 96 | 24 | 3 274 | 9 460 | 6 261 | 967 | 2.89 |

- **Up to 2.2 times `solve(q)` for sums of two and 3.0 times for dense combinations at 96 columns**; 1.5 to 1.9 at 24; 0.7 to 1.3 at 4, which is the runs' own scatter there.
- **It is five to ten times today's correction**: `_remainders` takes the columns that leave less one kept column's multiples after another, two broadcasts over all the rows for each kept column that some leaving column has a coefficient on, on one thread: 3.0 s for 24 columns on 1 000 000 rows, where `_leftOver`'s three products take 0.58 s.
With the remainder formed where a coefficient is inexact (`--lowr=whereInexact`), the same quadratics in a run of its own (450 of the 920 columns that left in all of its solves had their remainder formed):

| the columns that leave | rows | columns | that leave | `solve(q)` as it is, ms | with the remainder where a coefficient is inexact | of that, the remainder's own | today's correction (`_leftOver`) | times as long |
|---|---|---|---|---|---|---|---|---|
| sums of two | 10 000 | 4 | 1 | 0.49 | 0.48 | 0.00 | 0.07 | 0.98 |
| sums of two | 10 000 | 24 | 6 | 3.40 | 3.44 | 0.00 | 0.44 | 1.01 |
| sums of two | 10 000 | 96 | 24 | 24.4 | 24.7 | 0.00 | 3.76 | 1.01 |
| sums of two | 100 000 | 4 | 1 | 5.94 | 5.22 | 0.00 | 0.00 | 0.88 |
| sums of two | 100 000 | 24 | 6 | 33.3 | 43.1 | 0.00 | 4.73 | 1.29 |
| sums of two | 100 000 | 96 | 24 | 271 | 275 | 0.00 | 38.3 | 1.01 |
| sums of two | 1 000 000 | 4 | 1 | 86.1 | 71.5 | 0.00 | 40.7 | 0.83 |
| sums of two | 1 000 000 | 24 | 6 | 533 | 425 | 0.00 | 88.2 | 0.80 |
| sums of two | 1 000 000 | 96 | 24 | 2 832 | 2 813 | 0.00 | 552 | 0.99 |
| dense combinations | 10 000 | 4 | 1 | 0.81 | 0.46 | 0.00 | 0.07 | 0.56 |
| dense combinations | 10 000 | 24 | 6 | 5.91 | 9.58 | 3.53 | 2.30 | 1.62 |
| dense combinations | 10 000 | 96 | 24 | 28.5 | 81.2 | 54.2 | 4.48 | 2.85 |
| dense combinations | 100 000 | 4 | 1 | 8.41 | 7.98 | 0.00 | 2.24 | 0.95 |
| dense combinations | 100 000 | 24 | 6 | 61.6 | 101 | 37.6 | 19.7 | 1.64 |
| dense combinations | 100 000 | 96 | 24 | 302 | 892 | 570 | 151 | 2.95 |
| dense combinations | 1 000 000 | 4 | 1 | 77.0 | 84.2 | 0.00 | 14.3 | 1.09 |
| dense combinations | 1 000 000 | 24 | 6 | 558 | 999 | 482 | 174 | 1.79 |
| dense combinations | 1 000 000 | 96 | 24 | 3 285 | 9 447 | 6 268 | 970 | 2.88 |

- **Sums of two: no remainder is formed, and `solve(q)` takes what it takes today**, 0.80 to 1.29 times, which is scatter between the two halves of the run and not the form's (the solves as they are come first, the others after the function is defined again; at 1 000 000 rows and 24 columns the second half's is the faster by a fifth with no remainder formed, which was not looked into): every coefficient is ±1.
- **Dense combinations: the remainder is formed at 24 and 96 columns, at its whole price**, 1.6 to 3.0 times. Their coefficients on the basis that is kept are not short. (`costColumns.jl`, at 10 000 rows and 24 columns: the basis keeps the six combinations, the longer columns, of norms 1 040 to 1 340 for 200, and lets six of the columns that they were made of leave, each with 18 coefficients on the kept ones, ratios of whole numbers and none of them short. In the sums' case it keeps the six sums as well, of norms 280 for 200, and a column that leaves is a sum less another column: two or three coefficients of ±1.)

- **In a dual solve it is small either way**: a held basis is 0.2% to 3% of a solve (`experimental/dualSolveClocks`).
- (The remainder's own milliseconds are of one solve and the solve's the least of three, so a row's parts need not add up; at 100 000 rows and 4 columns the one column did not leave by this path in the solve that was clocked.)

## Float32

30 000 programs (coreLeaves.jl's `summary` in both precisions is in every record, 3 000 programs: its lines do not move with `lowr`).

| the order | lowr | off by more than 30 ε | 100 | 300 | 1000 | the largest | a part dropped | the correction short | the working precision's fold | the column kept | programs with a part dropped | parts dropped of those that are no noise |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| main | today's | 267 | 40 | 2 | 1 | 1 190 | 0 | 0 | 36 | 4 | 6739 | 24512 of 111225 |
| main | the remainder | 255 | 40 | 2 | 1 | 1 190 | – | 0 | 36 | 4 | – | – |
| main | the remainder where a coefficient is inexact | 255 | 40 | 2 | 1 | 1 190 | – | 0 | 36 | 4 | – | – |
| by distance | today's | 311 | 38 | 3 | 1 | 1 190 | 1 | 0 | 37 | 0 | 8218 | 20867 of 102415 |
| by distance | the remainder | 255 | 37 | 3 | 1 | 1 190 | – | 0 | 37 | 0 | – | – |
| by distance | the remainder where a coefficient is inexact | 255 | 37 | 3 | 1 | 1 190 | – | 0 | 37 | 0 | – | – |

- **The cut drops far more there**: `_leftRounding` is √ε, the cut 0.035 of a last place of a coefficient of 1, and a fifth of the lost parts that are no noise are dropped, in a quarter of the programs. The dependence on the basis is then off by up to 6 × 10⁻⁸ where the remainder has it to 4 × 10⁻¹¹.
- **It does not show as a tail**, because a Float32 program's cores leave 2⁻¹⁰ of themselves at the least: the dropped parts add forms between 30 and 100 ε (267 and 311 to 255 with the remainder) and none above.
- **Above 100 ε the forms are the working precision's fold**, 36 and 37 of them, 1 190 ε at most (one row, three columns, one kept).
- **Under `main` four more are programs whose dependent column is kept**, which is no matter of `lowr`: in Float32 `main` keeps the column that is in the span in 233 of the 30 000 programs, the order by distance in 13.

## What is open

- **Whether the remainder runs always, where a core's terms cancel, or where a coefficient is inexact** is the solve session's to decide: the three are measured above, and the last two can be had together. `whereInexact` as written here keeps today's cut for the columns it skips; nothing was tried without it.
- **`_remainders` on tasks.** Its broadcasts are over independent rows; in pieces of rows on four tasks it would take a part of the 3 s. Not tried: the basis is the solve session's.
- **The short correction in programs that are not of whole numbers.** The counts by condition number are of these programs; a block of generic columns with a dependent one that is not a copy or a sum does not leave the basis at all (its rounding leaves a remainder), so it was not a case to measure.
- **Float32's kept columns under `main`** (233 of 30 000) were seen and not looked into.
- Not done: the cost in Float32 (there `_leftOver` is `_remainders` already), on a device, and for complex columns.

## Files

- `coreTail.jl`: the forms of `lowr` (`--lowr=asIs|noted|cut:F|remainder|whereInexact[:B]`) and the sets `tails`, `seed`, `summary`, `protected`, `cost`, `theirs`. From the repository's root, with the path of `coreLeaves.jl` first:

      julia --project=ENV experimental/coreTail/coreTail.jl CORELEAVES \
          --lowr=remainder [--seeds=A:B] [--type=Float32] tails summary protected

  ENV is an environment whose Quadratics is the order to measure. `tails` over 30 000 programs takes six minutes on one core.
- `costColumns.jl`: which columns leave in the cost set's quadratics and whether their coefficients are short; `results/costColumns-Q29b1252.txt`.
- `results/`: 36 records of the forms, each named by its sets, its form of `lowr` and the package's commit (`Q29b1252`, `main`; `Q8fbb901`, the order by distance), with the seeds or `Float32` where they are not the first 30 000 in Float64; and the cost's three. Each record's first line has the commit of this script that made it: `2e26893` for the first 22, `88df1a2` for Float32's four of today's form and the remainder (which name the cause `kept`), `9f7ef5c` for `whereInexact`'s eight. The forms' arithmetic is the same in all three; a record's lines differ only by what the later commits added to them.
- The runs were correctness runs, one core each beside others, and no timing; the cost's records were alone on the machine.
