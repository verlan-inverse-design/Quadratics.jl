# The least eigenvalue by a few merged points

A prototype. Nothing in the package loads this folder, and CI does not run its tests. It answers the questions of W30 and W31 of the plan (`docs/plans/plan.md`, §5.12): whether a few points of the merged solve give `DirectEigen`'s least eigenvalue with its certificates, at what cost beside the bordered systems' check, where they cannot, and how far the eigenvalue can be enclosed below the working precision.

**The method.** The search is the package's own (`_acceleratedSearch`, `src/solve/direct/check.jl`), and the prototype is its third caller. Its structure at a shift $\sigma$ is the merged solve's point at $d - \sigma$ on the held factor of the columns: the point's certified count is the search's count, and its solve is the search's step of inverse iteration. The eigenvector is `_ladderIteration`'s, also with merged points for its solves.

| file | what it holds |
|---|---|
| `mergedEigen.jl` | the module `MergedEigen`: `mergedEigen(q)`, which returns `DirectEigen`'s `EigenResult`, and `enclosure(q, w)` |
| `references.jl` | the references in BigFloat, independent of the package's solves: exact counts from the stored parts, and the least eigenvalue by bisection on them |
| `measure.jl` | the tables below, one mode each; its head lists them |
| `tests.jl` | the tests, run by hand |

Errors and widths are in units of $\varepsilon d_{\max}$ unless said otherwise, $d_{\max}$ the largest entry of the diagonal; *miss* is how far the exact eigenvalue lies outside the bracket. Every instance has a seed of its own, and none was changed after it was seen.

## The answer

Yes, for a diagonal with factor groups and equalities. On the programs below a least eigenvalue takes 7 merged points at the median (34 at the most) where `DirectEigen` takes 51 counts, and in time a sixth to nine tenths of `DirectEigen`'s. The bracket held the exact eigenvalue in every instance of every table. How near the returned value lies is another matter: within a few $\varepsilon d_{\max}$ on the programs, but far off on diagonals over many decades and on the largest columns, where the search stops at its certificates' reach.

What a few points do not give by themselves is `DirectEigen`'s bracket of $4\varepsilon d_{\max}$ at many rows. The certificate of a point's count is an a priori bound that grows with the rows, so that beyond the 256 free rows of the dense solve in the wide type the bracket stops at some $7n\varepsilon d_{\max}$ (*Many rows*, below). One further count closes it: the one that eliminates every row through its own entry of the diagonal, in the wide type, at one weighted Gram matrix (`eliminated = true`, *An open count, taken by the diagonal first*). With it every bracket measured is $4\varepsilon d_{\max}$ or narrower, up to $10^6$ rows, and holds the eigenvalue, at 2 to 5 such counts as a rule (12 at the most). That is the form to build on.

It cannot do this with couplings beyond 256 free rows, where no count of a point is certified, nor with rule parts. In both cases it says so and returns no result.

## The points, the errors and the brackets

Programs of the merged solve's tests (`mergedProgram`) with the least eigenvalue placed at $10^{-2}$, $10^{-5}$, $10^{-8}$, $10^{-11}$, $-10^{-2}$ and $-10^{-8}$ of the scale, 0 and 2 equalities, stiffness 1, $10^4$ and $10^8$ ($10^4$ alone at 4000 rows), in Float64 and ComplexF64: 240 instances. Median, and the most after the comma (`measure.jl programs`).

| rows | instances | DirectEigen's counts | merged points | DirectEigen's error of $\lambda$ | merged error | DirectEigen's width | merged width |
|---|---|---|---|---|---|---|---|
| 48 | 72 | 51, 52 | 7, 34 | 0.85, 1.9 | 0.52, 1.5 | 3.1, 4 | 2.4, 3.4 |
| 300 | 72 | 51, 52 | 7, 30 | 0.73, 2.0 | 1.8, 6.6 | 3.4, 4 | 6600, 1.7e5 |
| 1000 | 72 | 51, 52 | 7, 32 | 0.81, 1.9 | 1.6, 5.7 | 2.8, 4 | 2.1e4, 1.6e7 |
| 4000 | 24 | 51, 52 | 7, 21 | 0.83, 2.0 | 1.4, 3.0 | 2.6, 4 | 8.2e4, 2.5e5 |

Every status is `:converged` and no bracket misses. A least eigenvalue at $\pm 10^{-2}$ of the scale takes the most points (15 to 17 at the median from 1000 rows on for $-10^{-2}$), one nearer zero 6 or 7. The number of negative eigenvalues agrees with `DirectEigen`'s but for one instance of 4000 rows with the least eigenvalue at $10^{-11}$: the bracket reaches across zero there and the count at zero is open, so that the prototype gives none (`nothing`), where `DirectEigen` says 0.

`converged` says here that the bracket closed to what the certificates resolve; `details.merged.resolved` says whether that is `DirectEigen`'s own resolution. Asked for that one instead (`reach = false`), the search bisects on open counts: 60 to 70 points at the median from 300 rows on, a bracket hardly narrower, and an eigenvalue off by more than $100\varepsilon d_{\max}$ in 22 of the 240 instances. A search on merged counts has to know their reach.

The tests' subset-sum Lagrangians near the wall (`measure.jl walls`, and `longWalls` with more rows; least eigenvalue at $10^{-5}$, $10^{-8}$, $10^{-11}$ and $-10^{-8}$ of the scale):

| kind | rows | instances | DirectEigen's counts | merged points | DirectEigen's error | merged error | merged width | DirectEigen's miss |
|---|---|---|---|---|---|---|---|---|
| level one | 3 to 9 | 40 | 51, 57 | 6, 30 | 0.77, 3.2 | 0.55, 1.4 | 1.8, 3.3 | 0, 1.6 |
| the same, sizes $10^5$ to $10^6$ | 3 to 9 | 40 | 51, 57 | 6, 78 | 0.91, 3.9 | 0.48, 370 | 400, 1600 | 0, 1.9 |
| compressed families | 3 to 9 | 40 | 51, 58 | 6, 36 | 0.60, 1.8 | 0.78, 1.6 | 2.4, 3.3 | 0, 0.7 |
| lifted | 6 to 12 | 40 | 49, 57 | 7, 8 | 1.0, 2.4 | 1.1, 1.3 | 2.4, 3.1 | 0, 1.1 |
| lifted, complex | 12 to 24 | 40 | 49, 58 | 10, 27 | 0.84, 2.1 | 1.1, 1.6 | 2.6, 3.8 | 0, 0.6 |
| level one | 100 | 12 | 50, 56 | 6, 6 | 2.0, 2.7 | 0.66, 1.3 | 2.4, 3.0 | 0.5, 1.3 |
| level one | 1000 | 12 | 50, 55 | 6, 7 | 1.5, 2.5 | 0.46, 2.0 | 4300, 4700 | 0.2, 1.2 |

- `DirectEigen`'s bracket misses the exact eigenvalue by up to $1.9\varepsilon d_{\max}$ in 52 of these 224 instances. This is what the manual says of it: its bracket is of the compressed factored part. The merged bracket is of the quadratic as it is stored, and missed in none.
- The second line is where the prototype loses. The columns are so large there ($\lVert\mathbf{A}\rVert/d_{\max}$ up to $10^{20}$) that the dense solve in the wide type, which rounds at $\varepsilon_w\lVert\mathbf{A}\rVert$, leaves the count open as well; the bracket stays at what the point's own certificate resolves, up to $1600\varepsilon d_{\max}$, and in four instances the eigenvalue is off by about $300\varepsilon d_{\max}$. An open count also stops the search's quotients, and a few of these take 40 to 78 points. With the count by the diagonal first all 40 take 5 to 7 points and close to $3.3\varepsilon d_{\max}$ (`measure.jl remedyWalls`).
- With the least eigenvector named as the wall's span, `DirectEigen` takes 3 counts at the median (15 at the most) and the prototype 6 or 7 points; with the vector turned by a thousandth, 5 to 7 counts (28 at the most) beside 5 to 7 points. The merged points gain nothing there, except that with the span eliminated their brackets close to $3.6\varepsilon d_{\max}$ at 1000 rows too (72 instances of 48, 300 and 1000 rows).

## Many rows

The interval $c$ within which a point's certificate leaves the count below zero open, relative to the scaled quadratic, and the rows (6 columns, stiffness $10^4$, one negative direction; `measure.jl reach`):

| rows | $c$ | the least eigenvalue nearest zero whose sign the merged count decides | open at | merged width | width with the count by the diagonal first (counts so taken) |
|---|---|---|---|---|---|
| $10^3$ | 6.9e-13 | $10^{-12}$ | $10^{-13}$ | 7.0e3 | 1.0, 0.86 (4, 2) |
| $10^4$ | 6.7e-12 | $10^{-11}$ | $10^{-12}$ | 6.8e4 | 1.7, 1.5 (2, 3) |
| $10^5$ | 6.7e-11 | $10^{-10}$ | $10^{-11}$ | 6.8e5 | 1.9, 2.9 (3, 5) |
| $10^6$ | 6.7e-10 | $10^{-9}$ | $10^{-10}$ | 6.8e6 | 2.9, 3.4 (4, 12) |

The least eigenvalue stands at $10^{-4}$, $10^{-6}$, $10^{-8}$, $10^{-9}$, …, $10^{-13}$ of the scale, and the widths are those at $10^{-6}$ and $10^{-10}$. So $c \approx 3nu$, $u$ the unit roundoff: it is the sum over the rows in the Gram matrix's bound, not a rounding that happens. The eigenvalue itself is within $2.1\varepsilon d_{\max}$ of `DirectEigen`'s up to $10^5$ rows, and at $10^6$ within 5.3 and 96. The bordered count (`InertiaCount`) decides every one of these signs, forming its system again in the wide type at the ones that the merged count leaves open.

**The guard's rows.** A point raises the rows whose solution the held factor would amplify by more than 16. At a shift a little above the least eigenvalue that is up to 2.7% of the rows (2706 of $10^5$), and `_sweptRaise` forms a dense matrix of the rows by the raised rows before `_factoredPoint` compares their number with its limit: at $10^5$ rows it ran out of memory (over 4.9 GB, and the process was stopped). A count does not need these rows raised, and a step of inverse iteration does not either: with `amplification = Inf`, which raises only the entries that are not positive or not told from zero, 36 instances of 300 and 1000 rows gave the same points, errors, brackets and residuals as with 16 (`measure.jl guards`). The tables of $10^5$ and $10^6$ rows and the times below are taken so. The default stays the merged solve's 16.

## An open count, taken by the diagonal first

`_eliminatedCount!` (about sixty lines with its comments) eliminates every row through its own entry $d_i - \sigma$, whatever its sign, and counts the negative eigenvalues of what is left on the columns, with the cores as they are stored. $\mathbf{D}$ and $\mathbf{U}\mathbf{C}\mathbf{U}^{\dagger}$ are never added, so that the count resolves relative to $d_{\max}$ and not to $\lVert\mathbf{A}\rVert$. One weighted Gram matrix over the rows is formed in the wide type, by the package's kernel (`_wideTimes`), and the certified inertia is the package's (`_countWithin`). It is the bordered systems' idea without their compression and small set. On the programs above, every second instance from 300 rows on (`measure.jl remedy`):

| rows | instances | points | counts by the diagonal first | error | width | open |
|---|---|---|---|---|---|---|
| 300 | 36 | 9, 33 | 3, 6 | 0.47, 1.9 | 2.4, 4 | 0 |
| 1000 | 36 | 9, 35 | 3, 5 | 0.36, 1.5 | 2.3, 3.7 | 0 |
| 4000 | 12 | 15, 21 | 3, 4 | 0.16, 1.1 | 2.1, 3.4 | 0 |

It is not taken with couplings (their factor basis would have to be exact enough for the wide type) and has not been run on a device.

## The diagonal far below the norm

The tests' family of signs below the norm's rounding: one column $s = 2^{20}(1, …, n)$ beside the diagonal $\delta$, whose first entry is $\delta$ too, lowered to $2.5 \cdot 10^{-4}\delta$, or negated to $-\delta/4$, for eleven values of $\delta$ from $4 \cdot 10^{-19}$ to $4 \cdot 10^{10}$. $\lVert\mathbf{A}\rVert/d_{\max}$ runs from $2 \cdot 10^{33}$ to $2 \cdot 10^4$ at 12 rows, and from $2 \cdot 10^{37}$ at 300. *Off* is how far the farther end of the bracket lies from the exact eigenvalue; median and most over the eleven (`measure.jl farBelow`).

| rows | diagonal | DirectEigen off, $\varepsilon d_{\max}$ | merged off, $\varepsilon d_{\max}$ | merged off, $\varepsilon\lVert\mathbf{A}\rVert$ | merged counts open | points | by the diagonal first: off, $\varepsilon d_{\max}$ | its counts | open |
|---|---|---|---|---|---|---|---|---|---|
| 12 | constant | 3.8, 4.0 | 3.8, 4.0 | 1e-18, 1e-4 | 1 | 3, 4 | 3.8, 4.0 | 1 | 1 |
| 12 | lowered | 2.3, 2.9 | 65, 65 | 4e-17, 4e-3 | 1 (0 in one) | 8, 8 | 1.8, 1.8 | 2 | 0 |
| 12 | negated | 1.9, 4.0 | 81, 81 | 5e-17, 5e-3 | 1 | 10, 10 | 1.8, 1.8 | 2 | 0 |
| 300 | constant | 3.8, 4.0 | 3.8, 4.0 | 7e-23, 7e-9 | 1 | 3, 4 | 3.8, 4.0 | 1 | 1 |
| 300 | lowered | 2.3, 2.3 | 222, 222 | 9e-21, 9e-7 | 1 | 8, 8 | 1.8, 1.8 | 2 | 0 |
| 300 | negated | 3.4, 3.9 | 278, 278 | 1e-20, 1e-6 | 1 | 10, 10 | 1.8, 1.9 | 2 | 0 |

In all 66 instances every bracket holds the least eigenvalue, every status is `:converged`, and the number of negative eigenvalues is the exact one (0, 0 and 1), for `DirectEigen` and for the prototype with and without the further count.

- **The resolution is relative to $d_{\max}$ throughout.** The merged ends do not move with $\delta$: 65 to 280 $\varepsilon d_{\max}$ over 29 decades of $\lVert\mathbf{A}\rVert/d_{\max}$. `DirectEigen`'s own is kept on the constant diagonal alone. The stress campaign (`wallProbe`) asks that the bracket miss the eigenvalue by no more than $10^3\varepsilon d_{\max}$: it misses by nothing.
- **Why the open band of the merged counter does not appear.** A counter of a point at zero asked for a shift between $d_{\max}$ and $10^{-10}$ is open. The search does not go there: interlacing puts the bracket's upper end at an entry of the diagonal ($p_+ + p + 1$ least, `_bracket`), so that a shift has at most $p_+ + p$ entries below it, and the point is made at $d - \sigma$ itself. A bracket that began above the diagonal would meet the band.
- **What an open count does.** It never moves an end: `_acceleratedSearch` records the shift as undecided and closes the bracket on the shifts that are decided on either side, so that an open count widens a bracket and cannot make it exclude the eigenvalue. The one open count of each search is a quotient that has come within the certificate's reach. With `reach = false` the search goes on for 68 to 72 points and gains no digit in most of them.
- **The remedy** is the count above, and closes the brackets to 1.8 to 4 $\varepsilon d_{\max}$ with one point fewer. On the constant diagonal one count stays open with either, at a shift that is the eigenvalue itself, eleven or 299 times over; the bracket is `DirectEigen`'s there.

## Shifts inside the diagonal's spectrum

Programs with a diagonal graded over 1, 6 or 12 decades and cores of one sign, so that the least eigenvalue lies inside the diagonal's spectrum: 100, 300 and 1000 rows, 2 to 80 columns, 0 and 2 equalities (`measure.jl inside`; 66 instances. 80 columns are not run at 1000 rows, nor anything at 3000, for the cost of the references). *Below* is how many entries of the diagonal lie below the eigenvalue.

| decades | columns | instances | below | DirectEigen's counts | merged points | rows raised | merged error | merged width | by the diagonal first: points | error | width |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2 | 6 | 1, 2 | 43, 46 | 8, 14 | 1, 2 | 6e-4, 0.90 | 1600, 8100 | 7, 13 | 0.90, 0.90 | 1.8, 1.8 |
| 1 | 6 | 6 | 1.5, 2 | 44, 46 | 8, 8 | 2, 3 | 3e-3, 0.90 | 1.3e4, 2.3e4 | 7, 8 | 0.90, 0.92 | 1.8, 1.9 |
| 1 | 24 | 6 | 5.5, 10 | 46, 49 | 7, 10 | 6.5, 10 | 5e-3, 0.88 | 1.3e5, 4.6e5 | 7, 10 | 0.90, 0.91 | 1.8, 2.1 |
| 1 | 80 | 4 | 27, 34 | 50, 51 | 7, 7 | 63, 100 | 0.41, 0.89 | 3.2e6, 7.0e6 | 7, 9 | 0.86, 0.91 | 1.9, 2.2 |
| 6 | 2 | 6 | 1, 2 | 29, 31 | 10, 15 | 2, 4 | 2e-6, 100 | 1700, 8900 | 9.5, 15 | 0.90, 0.90 | 1.8, 2.1 |
| 6 | 6 | 6 | 2, 4 | 29, 32 | 10, 19 | 5, 7 | 3e-6, 1300 | 1.1e4, 3.4e4 | 10, 19 | 0.90, 0.90 | 1.8, 2.9 |
| 6 | 24 | 6 | 7.5, 14 | 32, 39 | 12, 13 | 18, 21 | 8e-7, 0.90 | 2.8e5, 3.4e5 | 11, 12 | 0.90, 0.90 | 1.8, 2.4 |
| 6 | 80 | 4 | 50, 66 | 43, 49 | 9, 14 | 74, 80 | 0.44, 79 | 1.1e7, 5.6e7 | 9, 15 | 0.90, 0.91 | 1.8, 1.8 |
| 12 | 2 | 6 | 1, 4 | 8.5, 13 | 5.5, 9 | 3, 4 | 35, 190 | 75, 590 | 7, 8 | 0.83, 0.90 | 1.8, 3.3 |
| 12 | 6 | 6 | 2.5, 4 | 11, 16 | 5.5, 8 | 5.5, 7 | 140, 8000 | 1400, 1.6e4 | 8.5, 15 | 0.89, 0.90 | 1.8, 2.0 |
| 12 | 24 | 6 | 11, 20 | 14, 24 | 5, 15 | 21, 29 | 2200, 3.9e5 | 1.2e4, 8.9e5 | 11, 21 | 0.90, 0.90 | 1.8, 3.5 |
| 12 | 80 | 4 | 62, 69 | 33, 46 | 5.5, 7 | 89, 100 | 8.1e5, 2.1e6 | 2.2e6, 5.3e6 | 11, 23 | 0.78, 0.90 | 2.0, 2.3 |

`DirectEigen` is within $1.8\varepsilon d_{\max}$ in all of these, at a width of 4 or less, and no bracket misses. The merged search alone loses here: over many decades it stops at its certificates' reach, which grows with the columns, before a quotient has converged, and 15 of the 66 eigenvalues are off by more than $100\varepsilon d_{\max}$, up to $2 \cdot 10^6$. Some of those have 100 rows, where the dense solve in the wide type stands behind the count and leaves it open too. With the count by the diagonal first none is. Over 12 decades `DirectEigen` takes few counts, and the merged search with that count hardly fewer points.

Rows whose entry $d_i - \sigma$ is negative are raised, and a point can do that for nearly all of them. With the number of rows below the shift set (`measure.jl deeper`: 300 and 1000 rows, 6 and 60 columns, up to 900 rows below), every point was made, at one or two Gram matrices, its count certified and right. It raises the rows below the shift and at most seven more. The limit is what the raised rows cost: their dense system in the wide type takes 0.4 ms at 20 rows, 4 ms at 100, 0.2 s at 400, 0.6 s at 600 and 2.3 s at 900 (6 columns, 1000 rows). `mergedEigen` raises at most 1024 (`_MOST_RAISED`) and leaves the count open beyond; no instance reached that but those of *Many rows*. The search needs few of them, since a least eigenvalue has at most $p_+ + p$ entries of the diagonal below it, $p_+$ the cores' positive eigenvalues and $p$ the equalities.

## Couplings and rule parts

The point is factored again at every shift (`measure.jl others`; the tests' quadratics with couplings in pairs, and with components of several rows, one instance of each size in each type):

| quadratic | rows | DirectEigen's counts | merged |
|---|---|---|---|
| pairs, real | 40, 120, 200 | 49, 49, 48 | converged at 18, 21, 19 points; errors 0.12, 0.86, not referenced |
| pairs, complex | 40, 120, 200 | 50, 49, 49 | converged at 13, 15, 12 points; errors 0.49, 0.22, not referenced |
| pairs, both | 400 | 49, 50 | declined, `:uncertified` |
| components, real | 36, 120 | 22, 9 | converged at 29, 28 points; errors 0.17, 0.12 |
| components, complex | 36, 120 | 22, 9 | converged at 29, 46 points; errors 0.30, 1.1 |
| components, both | 300 | 9, 9 | declined, `:uncertified` |
| rule parts, both | 13 | 10, 8 | declined, `:rules` |

With components of several rows the prototype takes more points than `DirectEigen` takes counts, and each is a factorization. Up to 256 free rows the certificate is the dense solve's in the wide type; beyond, `_countModel` refuses couplings and no count is certified, however far below the spectrum. With rule parts no point certifies a count at any size. The prototype returns the reason in both, and never a number.

The merged solve's open count on a definite quadratic with couplings and a least eigenvalue under about $\varepsilon^2$ of its largest entry was not met: no instance here comes so near zero.

## The time

An indication only: the machine was loaded, with two threads. Milliseconds, the least of five; a point is one at zero with its count (`measure.jl times`).

| rows | columns | equalities | least | DirectEigen's counts | merged points | DirectEigen | merged | with the count by the diagonal first | the factor | a point |
|---|---|---|---|---|---|---|---|---|---|---|
| $10^3$ | 6 | 0 | $10^{-2}$ | 51 | 14 | 3.5 | 2.9 | 4.3 | 0.12 | 0.32 |
| $10^3$ | 6 | 0 | $10^{-8}$ | 51 | 7 | 3.7 | 1.8 | 3.8 | 0.12 | 0.38 |
| $10^3$ | 6 | 2 | $10^{-2}$ | 51 | 20 | 5.7 | 5.3 | 13 | 0.28 | 0.63 |
| $10^3$ | 6 | 2 | $10^{-8}$ | 52 | 6 | 6.3 | 2.1 | 3.5 | 0.29 | 0.66 |
| $10^3$ | 30 | 0 | $10^{-2}$ | 52 | 16 | 33 | 31 | 56 | 0.76 | 2.5 |
| $10^3$ | 30 | 0 | $10^{-8}$ | 51 | 7 | 29 | 13 | 30 | 0.79 | 2.6 |
| $10^3$ | 30 | 2 | $10^{-2}$ | 51 | 15 | 36 | 31 | 48 | 1.1 | 3 |
| $10^3$ | 30 | 2 | $10^{-8}$ | 51 | 6 | 38 | 12 | 48 | 1.1 | 3.1 |
| $10^4$ | 6 | 0 | $10^{-2}$ | 52 | 10 | 43 | 15 | 54 | 1 | 1.6 |
| $10^4$ | 6 | 0 | $10^{-8}$ | 51 | 7 | 44 | 11 | 24 | 0.97 | 2.8 |
| $10^4$ | 6 | 2 | $10^{-2}$ | 51 | 14 | 69 | 21 | 36 | 2.1 | 2.8 |
| $10^4$ | 6 | 2 | $10^{-8}$ | 51 | 7 | 69 | 14 | 21 | 2.1 | 3.9 |
| $10^4$ | 30 | 0 | $10^{-2}$ | 52 | 19 | 360 | 150 | 270 | 8.9 | 14 |
| $10^4$ | 30 | 0 | $10^{-8}$ | 52 | 6 | 370 | 53 | 160 | 8.5 | 11 |
| $10^4$ | 30 | 2 | $10^{-2}$ | 51 | 15 | 430 | 140 | 240 | 7 | 12 |
| $10^4$ | 30 | 2 | $10^{-8}$ | 52 | 7 | 420 | 70 | 150 | 7 | 14 |
| $10^5$ | 6 | 0 | $10^{-2}$ | 52 | 14 | 390 | 170 | 280 | 6.8 | 12 |
| $10^5$ | 6 | 0 | $10^{-8}$ | 51 | 7 | 390 | 110 | 230 | 6.3 | 22 |
| $10^5$ | 6 | 2 | $10^{-2}$ | 47 | 15 | 660 | 210 | 370 | 14 | 21 |
| $10^5$ | 6 | 2 | $10^{-8}$ | 52 | 6 | 720 | 140 | 280 | 16 | 40 |
| $10^5$ | 30 | 0 | $10^{-2}$ | 51 | 17 | 3400 | 1300 | 1600 | 77 | 92 |
| $10^5$ | 30 | 0 | $10^{-8}$ | 52 | 6 | 3900 | 590 | 2300 | 74 | 180 |
| $10^5$ | 30 | 2 | $10^{-2}$ | 52 | 25 | 4600 | 2000 | 5100 | 88 | 110 |
| $10^5$ | 30 | 2 | $10^{-8}$ | 52 | 5 | 4500 | 670 | 1400 | 93 | 170 |

The merged search is faster in all 24, by 7% to a factor of 7, the more so at many rows and with the eigenvalue near zero. With the count by the diagonal first it is slower than `DirectEigen` in 9 of them: 7 of the 8 with 1000 rows, and one each at $10^4$ and $10^5$ rows. That count costs as much as many points: its Gram matrix is of the wide type over every row, by plain host code that copies the columns each time.

The naming of a wall's span is not in this table; there `DirectEigen` takes as few counts as the prototype takes points.

## The enclosure below the working precision (W31)

Kato and Temple's interval, from the search's eigenvector and one certified count at a margin; all in the wide type, on the programs of 48, 300 and 1000 rows, the walls, and the tests' wall Lagrangians held to equalities among them (`measure.jl enclosure`). Widths here are relative to $d_{\max}$, without the $\varepsilon$; *digits* are those of the eigenvalue itself, the median and the least.

| kind | instances | holds | width | digits | counts taken for the margin | of them not one |
|---|---|---|---|---|---|---|
| programs | 216 | 216 | 9e-27, 2e-16 | 18, 5.0 | 314 | 148 |
| level one | 40 | 40 | 6e-23, 3e-9 | 14, -1.7 | 38 | 0 |
| compressed families | 40 | 40 | 1e-24, 5e-10 | 15, -1.7 | 38 | 0 |
| lifted | 40 | 40 | 3e-24, 5e-20 | 16, 9.0 | 84 | 44 |
| lifted, complex | 40 | 40 | 5e-13, 2e-3 | 5.1, -8.4 | 234 | 223 |
| wall Lagrangians, 24 rows | 96 | 96 | 4e-29, 6e-28 | 19, 17 | 164 | 76 |

All 472 are enclosed and hold the exact eigenvalue; started from `DirectEigen`'s eigenvector with no margin known, too. The first margin tried, a quarter of the scale, holds more than one eigenvalue as a rule, the next, smaller one does not: 491 of 872 counts were not one, and 304 instances met one that was not.

The enclosure is not always narrower than the bracket. In 41 instances (27 of the complex lifts, 14 of the small walls) it is wider than $4\varepsilon d_{\max}$. Those are the largest columns beside their diagonal and, for the lifts, a second eigenvalue near the first: the residual $\rho$ of an eigenvector rounded in the working precision is, by our reading, some $\varepsilon\lVert\mathbf{A}\rVert$, up to $3 \cdot 10^{-5}d_{\max}$ here, and the width is $\rho^2$ over the gap to the margin, down to $10^{-13}d_{\max}$. The eigenvector would have to be refined in the wide type first, which is not tried. The caller takes the intersection with the bracket.

A cluster, where no margin has a count of one, takes a block of as many columns as the least count found, by Lehmann's bound (`enclosure`'s comment). Two of the 40 complex lifts took one, of two columns (three from `DirectEigen`'s vector), to widths under $10^{-24}d_{\max}$; `tests.jl` has a double eigenvalue.

## What did not fit

What building this into `src/` would have to change. Each is marked `MISFIT` in the code.

- `_acceleratedSearch` takes its resolution as a function of the shift alone, and serves as it is otherwise. The certificate's reach is known only at a point, so that the prototype's resolution reads the last point's.
- `_shiftedCount` makes the point at $d - \sigma$ for its count and drops it, so that the search's solve would make it again; and it makes none with couplings.
- `_mergedPoint` makes the factor, the core, the form and the point at $d$ in one, and gives nothing where $d$ itself has no point, though $d - \sigma$ below the spectrum has one. `_factoredColumns` makes the first three by the same functions, without the point.
- `_pointCounter` certifies for the quadratic it is handed, which at a shift is the one whose diagonal was rounded; `_generalCount` widens it by that rounding. The counter of a wall's span at $\sigma = 0$ does not serve for shifts far from zero, so that a point is made at each.
- The dense solve in the wide type that stands behind an open count is a closure inside `_pointCounter`; `_denseCount!` calls `_densePoint` for it.
- `_pointSolve` with refinement rounds takes the errors of the quadratic it is handed. The search's solves take none.
- `_bracket` reads the bordered systems' compression. `_borderBracket` serves, but without interlacing, and it fails where the quadratic has no factor group. `_bracket` of the prototype adds both. It reads the signs of the cores' computed eigenvalues, as the package's does.
- `_countModel` refuses couplings, and no point certifies with rule parts.
- Where $d - \sigma$ has no positive entry there is no point: at a constant diagonal, any shift from the diagonal up.
- `_sweptRaise` forms the raised rows' columns before their number is limited (*Many rows*).
- `_borderedSystem` with `_Formation` has the elimination by the diagonal first, but reads the compression, the inverse of the cores and a small set by a threshold; `_eliminatedCount!` forms its own.
- `_storedErrors`, which W31 names, returns a solution's errors in two parts for the point's own solve. The enclosure wants the residual itself, and takes `_wallSpan`, `_wallParts` and `_termsRounding`.

## On a device

Nothing of this folder has been run on a device, on JLArrays or on a GPU. By what they call:

- As they are: the points at the shifts (`_factoredPoint`, `_mergedPoint`), their certified counts (`_countModel`, `_modelCount`), the solves (`_pointSolve`), and the search and the ladder, which the package runs on devices already. The dense count moves the quadratic to the host, as the package's does.
- On the host only: `_eliminatedCount!`, which copies the columns to the host at each count (a device would take its one Gram matrix in the wide type by the package's passes of doubles, `_adjointWide` and `_timesWide`), and `enclosure`, whose `_wallSpan` is the host's.

## Running it

From the root of the checkout, in an environment with the package and its test dependencies:

```
julia --project=ENV experimental/mergedEigen/tests.jl
julia --project=ENV experimental/mergedEigen/measure.jl programs walls
```

`measure.jl` takes any of its modes, prints a summary, and writes each table, an instance a line with its seed, to the directory of the environment variable `MERGED_EIGEN_OUT` (the current one if it is not set).

## What is open

- Couplings beyond 256 free rows: a certified model of the count for a point whose diagonal part is factored.
- The count by the diagonal first on a device, and with couplings.
- The search with `eliminated = true` takes a further count for each open one; whether to go to it at once near the end, or to take the last two counts (the bracket's ends) by it alone, was not measured.
- With a wall's span named, `DirectEigen`'s 3 counts are as few as the prototype's points: nothing to gain there but the bracket's truth.
