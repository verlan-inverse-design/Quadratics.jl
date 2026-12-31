# The rule blocks' coupled systems without the small set

A prototype for the plan's W35. The question was whether the systems that couple a quadratic's pointwise part to its rule blocks (`src/rules/coupled.jl`) can be solved and counted on the merged solve's logic, with no small set and no border for it.

They can. On these instances the solves are right to a rounding, no certain count is wrong, and the raise is not what makes the solves accurate: the package's coupled system, border and all, is as accurate once it takes the same rounds on errors in the wide type. The raise costs more solves with the rule and more time. What the prototype adds is a count with a certificate that covers the rule's part. Where a count claims to be certain within a few roundings of an eigenvalue, the package's is sometimes wrong and the prototype's is open.

## What it does

Take $\mathcal{P} = D + \Xi + R(\vartheta)$, a quadratic without its factor groups, at a shift $\sigma$. In the factor basis of the package side, $P - \sigma = TDT^{\dagger}$, the entries of the rows $S$ whose elimination would amplify a rounding are raised by $\Delta$. Every row is then eliminated into the rule's reduced parameter. With $V = TE_S$ and $\hat{M} = \mathcal{P} - \sigma + V\Delta V^{\dagger}$,

```math
(\mathcal{P} - \sigma)^{-1} = \hat{M}^{-1} + \hat{M}^{-1}VK^{-1}V^{\dagger}\hat{M}^{-1},\qquad
K = \Delta^{-1} - V^{\dagger}\hat{M}^{-1}V,\qquad
i_-(\mathcal{P} - \sigma) = i_-(\hat{M}) + i_-(K) - i_-(\Delta).
```

- **The raised quadratic** is the package's coupled system called with an empty small set (`_coupledSystem` at the raised diagonal). The closure, the rule's factorization, MINRES and the refusals are the package's code.
- **Which rows.** The merged solve's rule: a row is raised where $`1/(\hat{d}_i(\hat{M}^{-1})_{ii})`$ exceeds `amplification` (16), by `_raisedBy`. An entry that is zero, or that drowns the rule's own terms, starts at the largest.
- **The way back.** $K$ is formed from the stored quadratic's errors in the wide type, and so are the rounds.
- **The count.** $\hat{M}$ is counted with the rule's blocks shifted to both ends of an interval, which takes two more factorizations of each rule. The count is certain where the ends agree and the interval is wider than the estimated error of the reduced form. $K$ is counted over all matrices within its error bound (`_countWithin`). The certificate rests on two estimates, of $\lVert(\hat{R} - \sigma)^{-1}\rVert$ and of $\lVert T^{-1}\rVert$ (Lanczos, not bounds), and on the rule's own inertia and backward error.

`columnsPoint` puts the columns around this, as `_rulePoint` does.

## Running it

From the root of the repository, in an environment with the test dependencies:

```
julia --project=ENV --threads=2 experimental/mergedRuleBlocks/tests.jl
julia --project=ENV --threads=2 experimental/mergedRuleBlocks/measure.jl OUT
```

The second writes a table per section to `OUT`; section names after it run those alone. The seeds are in `instances.jl` and `measure.jl`.

## The instances

"tests" are the shapes of the package's tests (`RULE_SHAPES`, seeds 3510 and 3511), "stress" the stress campaign's quadratics with rule parts that factor (seeds 1 to 40; 27 are left), and "small" the tests' shapes with about half the package's entries made small, down to $10^{-18}$, some of them zero (seeds 3520 and 3521). They are small: rules of a few pixels. Errors are $\lVert x - x_\star\rVert$ in units of $\varepsilon\lVert x_\star\rVert$ against BigFloat. Pairs are median / worst.

## 1. Where the small set comes from

| family | type | shifts | points | with a small set | rows in it, worst | touching a rule, worst | raised, worst |
|---|---|---|---|---|---|---|---|
| tests | Float64 | 0 | 28 | 0 | 0 | 0 | 1 |
| tests | Float64 | the check's | 445 | 0 | 0 | 0 | 1 |
| stress | Float64 | 0 | 27 | 0 | 0 | 0 | 0 |
| stress | Float64 | the check's | 427 | 23 | 1 | 1 | 1 |
| small | Float64 | 0 | 28 | 12 | 4 | 3 | 3 |
| small | Float64 | the check's | 485 | 13 | 4 | 3 | 3 |
| tests | ComplexF64 | 0 | 28 | 0 | 0 | 0 | 1 |
| tests | ComplexF64 | the check's | 452 | 1 | 1 | 1 | 2 |
| stress | ComplexF64 | 0 | 27 | 0 | 0 | 0 | 0 |
| stress | ComplexF64 | the check's | 399 | 14 | 1 | 1 | 1 |
| small | ComplexF64 | 0 | 28 | 12 | 4 | 3 | 3 |
| small | ComplexF64 | the check's | 464 | 12 | 4 | 3 | 3 |

At zero the package's own families put no row in the small set. The shifts of a definite check do now and then, one row at a time. Each such row costs the border one solve with the rule.

## 2. The solve without the columns

Error, and solves with the rule. Every way solved every instance.

| family | type | instances | coupled | coupled, one wide round | raised, no round | raised, one round | solves: coupled / wide / raised (medians) |
|---|---|---|---|---|---|---|---|
| tests | Float64 | 28 | 1.73 / 363 | 0.177 / 0.258 | 1.73 / 3030 | 0.177 / 0.258 | 1 / 3 / 9 |
| stress | Float64 | 27 | 0.898 / 1040 | 0.167 / 0.395 | 1.12 / 1040 | 0.167 / 0.395 | 1 / 3 / 9 |
| small | Float64 | 28 | 1.08 / 192 | 0.17 / 0.539 | 1.62 / 4870 | 0.17 / 0.579 | 1 / 3 / 14 |
| tests | ComplexF64 | 28 | 1.61 / 905 | 0.211 / 0.305 | 1.65 / 2.01e6 | 0.211 / 0.305 | 1 / 3 / 9 |
| stress | ComplexF64 | 27 | 1.41 / 12.6 | 0.205 / 0.3 | 1.49 / 12.6 | 0.205 / 0.3 | 1 / 3 / 9 |
| small | ComplexF64 | 28 | 1.5 / 32.8 | 0.214 / 0.42 | 1.78 / 32.8 | 0.214 / 0.42 | 1 / 3 / 16 |

- The second column of errors is the control: the coupled system with its border, refined by the prototype's rounds. It is as accurate as the raise. The accuracy is the rounds'.
- Without a round the raise is worse at the worst than the coupled system in three families, and nowhere better.
- With an eigenvalue put at $10^{-8}$ of the norm, the coupled system's error is 536000 / 7.81e7 (tests, Float64). The raise and the control both give 0.19 / 1.24 after one round and 0.19 / 0.431 after two.
- The raise's other solves with the rule go to the estimate of a norm and to reading the rows. A reading costs one solve per row here, where over columns it costs a triangular solve. Reading only the rows whose elimination grows the parameter (`reading = :growth`) saves some and proves nothing about the others.

## 3. The whole solve with the columns

| family (Float64) | instances | `merged = false` | `merged = true` | raised, one round | raised, two | solves (medians) |
|---|---|---|---|---|---|---|
| tests | 28 | 2.44 / 121 | 0.194 / 0.308 | 0.195 / 0.515 | 0.195 / 0.515 | 11 / 15 / 36 / 36 |
| stress | 27 | 1.47 / 1040 | 0.181 / 0.379 | 0.202 / 0.46 | 0.202 / 0.46 | 11 / 15 / 31 / 31 |
| small | 28 | 2.08 / 192 | 0.155 / 0.33 | 0.155 / 0.547 | 0.155 / 0.547 | 12 / 16 / 36 / 37 |
| cores × 1e6 | 48 | 2.29 / 1570 | 0.19 / 0.336 | 0.19 / 0.336 | 0.19 / 0.336 | 12 / 15 / 36 / 37 |
| cores × 1e9 | 48 | 3.82 / 1.12e6 | 0.184 / 0.335 | 0.184 / 0.661 | 0.184 / 0.661 | 12 / 16 / 36 / 38 |
| cores × 1e12 | 48 | 4.74 / 598000 | 0.201 / 0.333 | 0.201 / 0.606 | 0.201 / 0.606 | 12 / 16 / 36 / 37 |
| rule × 1e6 | 48 | 4.28 / 140000 | 0.197 / 0.507 | 0.199 / 0.507 | 0.199 / 0.507 | 11 / 15 / 33 / 33 |
| rule × 1e12 | 48 | 3.98 / 562000 | 0.208 / 543000 | 0.217 / 879000 | 0.203 / 0.493 | 11 / 15 / 33 / 33 |

ComplexF64 reads the same, except that with the rule's weights at $10^{12}$ one of the 48 raised solves stays at 7.98 after two rounds, and its own estimate does not pass it. The merged solve that the package has, around its coupled system, is slightly more accurate at the worst than the prototype and takes less than half its solves. At a rule weight of $10^{12}$ both need a second round, and the package's merged solve a third or more on one ComplexF64 instance (4100 after two, 0.207 after five).

## 4. The count

Shifts between the eigenvalues, at $10^{-6}$, $10^{-10}$ and $10^{-13}$ of the norm beside each, at the package's own entries and at zero; then a second set at $10^{-14}$, $10^{-15}$ and $10^{-16}$ beside each eigenvalue. The families and both types together:

| shifts | way | counts | certain and right | certain and wrong | open | factorizations, median |
|---|---|---|---|---|---|---|
| first set | coupled | 17548 | 17548 | 0 | 0 | 1 |
| first set | raised | 17548 | 17355 | 0 | 193 | 3 |
| closest | coupled | 13172 | 13094 | 78 | 0 | 1 |
| closest | raised | 13172 | 4195 | 0 | 8977 | 1 or 3 |

- Every open count of the first set is within $10^{-12}$ of the norm of an eigenvalue, and no bound given was wrong.
- The coupled system's certificate covers its small matrix, not the rule's factorization: with an empty small set and no columns it has nothing to doubt. The 78 are within $10^{-14}$ of the norm of an eigenvalue, which the developer notes put within a count's rounding. They are wrong only as claims to be certain.
- At those shifts the prototype is cautious: it leaves open two in three, most of which the package counts rightly.
- The wide residuals of the raised rows' solves are 0.05 to 0.32 of $\varepsilon(\lVert\mathcal{P}\rVert\lVert x\rVert + 1)$ at the median and 17.1 at the worst.

## 5. The limits

| case | type | instances | coupled | raised | counts |
|---|---|---|---|---|---|
| no factorization (MINRES) | Float64 | 16 | 1.06 / 9.56 | 0.199 / 0.364 | both refuse |
| the same, small entries | Float64 | 8 | 0.553 / 3.03 | 0.264 / 0.556 | both refuse |
| perturbed pivots | Float64 | 8 | 1.45 / 29.9 | 0.268 / 0.793 | both refuse |
| perturbed pivots | ComplexF64 | 8 | 1.47 / 52.4 | 0.264 / 52.4 | both refuse |
| single precision | Float32 | 27 | 0.951 / 16 | 0.183 / 0.339 | both certain, right |
| single precision | ComplexF32 | 27 | 1.09 / 7.36 | 0.177 / 0.345 | both certain, right |
| mixed | Float64 | 16 | 2.38 / 80.5 | 0.177 / 0.566 | both certain, right |
| mixed, proper parameters only | Float64 | 16 | 3 / 17.3 | 0.69 / 10.7 | coupled right, raised refuses |

- **A rule that factors proper parameters only** still needs the border. The rows that would make its parameter improper stay in the small set today; a finite raise cannot do that, since the raised entry is eliminated too. The prototype falls back to MINRES and has no count.
- **A rule whose products are not wide** (the perturbing rule of the tests is one) leaves errors in the working precision. That is the likely reason for its 52.4 after two rounds; it was not isolated.
- **Rules coupled to each other, a component on two pixels of a rule, a rule over variable fields**: refused in the package's words, by its own checks.
- **Many raised rows** are dear, since $K$ is formed in the wide type. A rule of 200 pixels, zero entries on some of the package rows, seconds for the setup without the count's certificate (best of three on a shared machine, so indications):

| zero rows | coupled | raised | solves with the rule, coupled / raised | error, coupled / raised |
|---|---|---|---|---|
| 0 | 0.023 | 0.024 | 0 / 16 | 17.8 / 0.187 |
| 10 | 0.020 | 0.033 | 10 / 25 | 96 / 0.222 |
| 50 | 0.023 | 0.11 | 50 / 65 | 661 / 0.219 |
| 150 | 0.026 | 0.36 to 1.7 | 150 / 165 | 52.1 / 0.221 |

These are at the weaker coupling (0.05). A solve takes 0.0001 to 0.0003 s coupled and 0.001 to 0.006 s raised, the latter with a round.

## What did not fit

- `_rulePoint` cannot be given another solve of $\mathcal{P}$: it calls `_solveKeepingSetup!` and its method is a `DirectSolve`, a concrete type. `columnsPoint` repeats its body with that call changed; the point it returns, its solves and its count are the package's.
- `_raisedDiagonal` reads its rows through the columns' triangular factor, so the sweep over rule blocks is written again (`_raisedEntries`) on the package's `_raisedBy`, `_restarted` and `_GUARD_LIMITS`.
- `_coupledSystem` takes its small set from the method's thresholds. Setting these to zero empties it, which works and is indirect.
- The count of the whole quadratic with its columns is not certified. One bordered system of the raised rows and the columns together would do it; it is not built.

## What is open

- Whether the certificate at two ends is worth having in the package's own counts. It needs neither the raise nor $K$, only two factorizations more, and it is the part of this prototype that the coupled system lacks.
- Whether `DirectSolve(merged = false)` should take its refinement on wide errors: the control says that this is where the accuracy is.
- Rules of more than 200 pixels, sparse factorizations and rules that report a backward error of their own were not tried.

## On a device

Nothing was run on one. The closure and the solves are the package's and run where its coupled system does. The sweep, $K$, the errors in the wide type and the bounds are written for host arrays (`_explicitErrors` returns one), and `_couplingReach` and `_raisedRowsBound` copy to the host.
