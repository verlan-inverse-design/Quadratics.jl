# The readings of a count from eigenvectors of the working precision

**Status: measured, 2026-12-28. A prototype; nothing under `src/` is changed.**

Asked by Sean on 2026-12-28 (the question A3 of that day's brief), after the
span's counts went by inertia (developer notes §6, "The span's counts by
inertia"). With them the eigenvalues of S̃ are read in one place of a check:
the two readings that a search takes of a count (`_wallReadings`,
`src/solve/wall.jl`), whose numbers come back in the working precision. The
fan-out study proposed that the two eigenvectors they need come from S̃
rounded to the working precision, each eigenvalue then being its vector's
Rayleigh quotient in the extended type, whose error is the square of the
vector's. That would take the rotations out of a check.

## In short

1. **Not as proposed.** Rayleigh quotients of the working precision's
   vectors give both readings as the rotations do in 7761 of the 11 596
   readings of six dual solves. The quotient is another number in 763, by up
   to 10¹⁰ of its last places, and in every one of those the rotations are
   right by the eigenpairs in BigFloat. On made matrices it is off from five
   orders of grading and wrong from twenty.
2. **With one step of inverse iteration in the extended type, yes.** The
   vector of the working precision, one solve with S̃ less its Rayleigh
   quotient, and the new vector's quotient: both readings are the
   rotations' to the last bit in every one of the 11 596, so that the six
   solves are the solves they were. On made matrices both readings are the
   reference's on every grading up to thirty orders and on clusters down to
   10⁻¹² apart, the least eigenvalue to 10⁻³¹ of itself. A second step adds
   nothing.
3. **Where it ends.** Two eigenvalues closer than the working precision
   resolves: the vector lands on either, the quotient is off by the
   cluster's width (4 × 10⁻¹⁶ of itself at most), and one inertia of S̃
   says so where it is the upper one. And single precision on matrices
   graded over twenty orders or more: 1 to 1.5% of them wrong, with nothing
   to say so.
4. **A reading from any vector is still a valid one.** The quotient
   μ + uᴴS̃u/‖Ṽu‖² is the Rayleigh quotient of A at Ṽu, an upper bound of
   λ_min whatever u is, provided both numbers are taken of the same u in
   the extended type. What a poor vector costs is the search's steps, not
   what it certifies.
5. **What it costs**: a reading by the rotations takes 15 µs at order 4,
   121 at 8, 1081 at 16 and 3487 at 24 (Float64 with Double64, this
   session's machine, the least of 30); from below with one step 7, 23, 98
   and 240: twice as fast at order 4, eleven times at 16, fourteen at 24.
   In six dual solves, alone on the machine, the readings take 0.03 s
   where they took 0.24 (`sum21`), 0.30 for 3.83 (`sum81`), 0.14 for 0.59
   (`sum129`), 0.28 for 1.83 (`sum128`), 0.01 for 0.03 (`cut32`) and 0.08
   for 0.62 (`lifted5`): 4 to 13 times less, which is 1 to 3 seconds in
   ten of a solve at level zero and nothing that shows at level two.

## What a reading is

`_wallReadings` takes two eigenpairs of S̃ = Ṽᴴ(A − μ)Ṽ, the least (θ₁, u₁)
and the one nearest zero (θ₀, u₀), and returns in the working precision

- the quotient μ + θ₁/‖Ṽu₁‖², the next shift that a search tries, and
- the reach e/‖Ṽu₀‖², how near μ the count decides an eigenvalue of A
  (zero where ‖Ṽ‖² exceeds `_WALL_REACH_SCALE`·K‖Ṽu₀‖²).

The package takes the pairs from the rotations in the extended type, S̃
decomposed whole. `spanReadings.jl` has that way (`readingsByRotations`)
and the one from below (`readingsFromBelow`): the eigenvectors of S̃ rounded
to the working precision, by the CPU backend; each vector's Rayleigh
quotient in the extended type; and `steps` steps of inverse iteration there,
(S̃ − θ)y = u by an LU factorization, u ← y/‖y‖, θ its quotient. `leastBound`
is the inertia's word on the least eigenvalue: none of S̃'s eigenvalues lies
below θ − η for η twice the pair's residual (64 roundings of ‖S̃‖ at least),
or the count below it is not zero.

## In the dual solves

`readingsInSolves.jl compare`: each of six dual solves run once as the
package runs it, on stage 4 with the counts by inertia (`3d4c301`), with the
parts of every reading kept; then the readings by each way on those parts,
beside the rotations'. Where a quotient differs, the eigenpairs in BigFloat
of 256 bits say which is right.

Rayleigh quotients alone:

| case | readings, orders | both as the rotations' | quotient differs (the rotations right) | by at most, last places | reach differs |
|---|---|---|---|---|---|
| `sum21` | 1638, 1 to 14 | 1244 | 36 (36) | 1.9 × 10⁷ | 377 |
| `sum81` | 2694, 1 to 25 | 1547 | 248 (248) | 1.1 × 10¹⁰ | 1026 |
| `sum129` | 1968, 1 to 16 | 1271 | 186 (186) | 4.7 × 10⁹ | 581 |
| `sum128` | 2872, 1 to 21 | 1564 | 222 (222) | 5.7 × 10⁸ | 1201 |
| `cut32` | 753, 1 to 6 | 671 | 33 (33) | 1.3 × 10⁸ | 61 |
| `lifted5` | 1671, 1 to 13 | 1464 | 38 (38) | 1.4 × 10⁷ | 180 |

With one step of inverse iteration:

| case | both as the rotations', to the bit | quotient differs | reach differs | least eigenvalue bounded by the inertia within a hundredth of the quotient's last place |
|---|---|---|---|---|
| `sum21` | 1638 of 1638 | 0 | 0 | 1638 |
| `sum81` | 2694 of 2694 | 0 | 0 | 2693 |
| `sum129` | 1968 of 1968 | 0 | 0 | 1961 |
| `sum128` | 2872 of 2872 | 0 | 0 | 2872 |
| `cut32` | 753 of 753 | 0 | 0 | 753 |
| `lifted5` | 1671 of 1671 | 0 | 0 | 1671 |

Every one of the 11 596 readings is the rotations' to the last bit, so that
each solve is the solve it was. With two steps the table is the same, and
the last column 2694 and 1968 where it has 2693 and 1961. In no reading
does the inertia find an eigenvalue below the least one's bound.

*A step that must not be skipped.* The prototype's first version left a
pair as it was where the factorization of S̃ − θ broke down, taking the
vector for exact there. It is not: the quotient's error is the square of
the vector's, so that θ can be the eigenvalue to the extended type's last
bit, and S̃ − θ singular to it, while the vector is right to the working
precision only. With that version the reach was one last place off in 9 of
the 11 596 readings, all of order 2, their rates off by 10⁻¹⁷ of
themselves (`reachCases.jl`; the quotient was the rotations' in all of
them). The step is taken at the quotient moved by eight roundings of ‖S̃‖
there, which is as near the eigenvalue for the iteration.

## On made matrices

`spanReadings.jl made`: S̃ = G W Λ Wᴴ G and Ṽ = Q G in the extended type, W
unitary, Q of orthonormal columns, G a grading of g orders of magnitude,
and Λ with its least eigenvalue at −1, the next at −1 + 10⁻ᶜ where a
cluster is asked, one at 10⁻³ and the others of size 0.1 to 2 with either
sign; 200 matrices a kind, of orders 2 to 24; real and complex; the readings
beside those of the eigenpairs in BigFloat of 256 bits. Float64 with
Double64, real matrices (the complex ones are the same to within a few
counts); a cell is the readings that are the reference's of 200, the most
last places that the quotient is off, and the least eigenvalue's largest
error, of itself:

| grading, cluster | rotations | no step | one step |
|---|---|---|---|
| none | 200, 0, 3 × 10⁻³⁰ | 200, 0, 3 × 10⁻²⁸ | 200, 0, 8 × 10⁻³² |
| 5 orders | 200, 0, 2 × 10⁻³⁰ | 170, 1, 1 × 10⁻²⁷ | 200, 0, 5 × 10⁻³¹ |
| 10 orders | 200, 0, 9 × 10⁻³¹ | 176, 93, 2 × 10⁻²³ | 200, 0, 2 × 10⁻³¹ |
| 20 orders | 200, 0, 6 × 10⁻³¹ | 179, 2 × 10¹⁵, 0.4 | 200, 0, 5 × 10⁻³¹ |
| 30 orders | 200, 0, 7 × 10⁻³¹ | 171, 2 × 10¹⁵, 0.4 | 200, 0, 3 × 10⁻³¹ |
| a cluster 10⁻⁴ apart | 200, 0, 3 × 10⁻³⁰ | 200, 0, 6 × 10⁻²⁷ | 200, 0, 6 × 10⁻³² |
| 10⁻⁸ | 200, 0, 3 × 10⁻³⁰ | 200, 0, 1 × 10⁻²³ | 200, 0, 6 × 10⁻³² |
| 10⁻¹² | 200, 0, 3 × 10⁻³⁰ | 200, 0, 1 × 10⁻¹⁹ | 200, 0, 7 × 10⁻³² |
| 10⁻¹⁶ | 200, 0, 3 × 10⁻³⁰ | 186, 3, 3 × 10⁻¹⁶ | 190, 3, 4 × 10⁻¹⁶ |
| 10⁻²⁴ | 200, 0, 3 × 10⁻³⁰ | 179, 3, 3 × 10⁻¹⁶ | 190, 2, 4 × 10⁻¹⁶ |
| 10 orders and 10⁻⁸ | 200, 0, 1 × 10⁻³⁰ | 181, 74, 1 × 10⁻²⁷ | 200, 0, 1 × 10⁻³¹ |

- *Grading is what the proposal as stated cannot take.* A vector of the
  working precision is right to ε‖S̃‖ over its eigenvalue's gap, and its
  Rayleigh quotient to the square of that times ‖S̃‖: beside an eigenvalue
  ten orders below ‖S̃‖ that is its 23rd digit, and beside one twenty orders
  below, nothing. One step of inverse iteration at the quotient brings the
  vector to the extended type's accuracy whatever the grading, to thirty
  orders here.
- *A cluster below the working precision's resolution* (the last two lines
  of clusters): the working precision cannot tell its two eigenvalues
  apart, the step lands on either, and the quotient is off by the cluster's
  width. `leastBound` finds an eigenvalue below the one returned in 9 and
  10 of those 200, which are the cases where the upper one was taken. A
  search does not tell two eigenvalues that close apart either; the
  rotations do.
- *The inertia's bound is normwise.* It holds the least eigenvalue within
  10⁻¹³ of the quotient's last place where nothing is graded, within half a
  place at ten orders, and says nothing at twenty: an elimination resolves
  ε‖S̃‖, not ε of a small eigenvalue. The rotations and the inverse
  iteration both do better than their bounds there.
- *Single precision* (Float32 with Float64): one step is right on every
  kind but gradings of twenty orders and more, where 2 and 3 of 200 are
  wrong by 10⁵ last places with nothing to say so: Float32's vectors of
  such a matrix are no start. Clusters 10⁻⁸ and 10⁻¹² apart are below its
  resolution and behave as above.

The first run of this campaign took its shift at 1, where the quotient
1 + θ₁/‖Ṽu₁‖² cancels to zero without a grading; its tables counted last
places of nothing and are not kept.

## What it would take in the package

- `_wallReadings` by `readingsFromBelow` with one step, in place of
  `_wallVectors`' decomposition; the rotations then run once a setup, for
  the span's inverse, and nowhere in a check.
- A fall back to the rotations where the step does not hold: the
  factorization of S̃ − θ breaks down with a vector that is not one (the
  prototype keeps the vector it has, which is right when S̃ − θ is singular
  to the last bit because θ is the eigenvalue), or the inertia finds an
  eigenvalue below the least one's bound. Neither happened in the 11 596
  readings of the solves.
- On the six solves it moves nothing: every reading is the rotations' to
  the bit. That is a measurement and not a proof: a reading can differ in
  its last place where a rounding falls on it, and the four harnesses say
  whether one does. The six solves by each way, once each, alone on the
  machine (`results/solve.txt`): with one step every solve takes the same
  steps and readings to the same multipliers, to the bit; with no step
  `lifted5` ends on other multipliers, after 1667 readings for 1671; with
  the inertia's bound added the readings fell back to the rotations once
  in `sum81` and seven times in `sum129`, and the solves are the same.
- The inverse iteration is generic code on the extended type's operators,
  through an LU factorization with partial pivoting; in the package it
  would be the reference backend's.

## What is open

- The rotations started from the precision below (the fan-out study's
  `experimental/turnedRotations`) were held until this was answered. They
  serve what is left of the rotations after it: the span's inverse, once a
  setup.
- Whether the two vectors of the working precision should come from an
  eigendecomposition of S̃ rounded, as here, or from the count's own
  factorizations: the three inertias of a count are eliminations of S̃ less
  a shift, and the one at zero is an inverse iteration's first solve for
  the eigenvalue nearest zero.
- Clusters: a search's quotient from a vector inside a cluster's span is
  as good a shift as the least eigenvector's. Whether the rate of that
  vector serves the reach as well is not measured: the made matrices have
  one rate for every vector where nothing is graded.

## Files

- `spanReadings.jl`: the ways, the bound, the campaign on made matrices
  (`made`) and a reading's time (`timing`). Needs Quadratics alone.
- `readingsInSolves.jl PLAYGROUND [compare] [solve] [asItIs] [CASE...]`: the
  six dual solves, from a checkout of subSetSum-playground and an
  environment of its experiments. `_wallReadings` is defined again in the
  running session; nothing of the source is changed.
- `reachCases.jl PLAYGROUND CASE...`: the readings whose reach differs.
- `results/`: the records of 2026-12-28.
