[Developer notes](../developer-notes.md) · §1, page 1 of 3 · next: [1b. Tolerances and rounding](01b-rounding.md)

## 1. The dual and its wall sources

A quadratically constrained program (QCQP) maximizes a quadratic $q_{0}$ subject to quadratic constraints,

```math
  \max_{\mathbf{x}}\; q_{0}\left(\mathbf{x}\right) \quad\text{s.t.}\quad q_{j}\left(\mathbf{x}\right) \geq 0 \;\text{(or} = 0\text{)}, \qquad q_{j}\left(\mathbf{x}\right) = c_{j} + 2\,\mathbf{b}_{j}^{\intercal}\mathbf{x} - \mathbf{x}^{\intercal}\mathbf{A}_{j}\mathbf{x},
```

where the equality case occurs frequently.
With one multiplier per constraint the Lagrangian is the quadratic $q_{\boldsymbol{\lambda}} = q_{0} + \sum_{j}\lambda_{j}q_{j}$, with parts $c_{\boldsymbol{\lambda}}$, $`\mathbf{b}_{\boldsymbol{\lambda}}`$ and $`\mathbf{A}_{\boldsymbol{\lambda}}`$ the same weighted sums of the parts.
For $`\mathbf{A}_{\boldsymbol{\lambda}}\succ 0`$ (and $\lambda_{j}\geq 0$ for the inequalities), noting the negative quadratic convention, the dual function is

```math
  \mathtt{D}\left(\boldsymbol{\lambda}\right) = \max_{\mathbf{x}} q_{\boldsymbol{\lambda}}\left(\mathbf{x}\right) = c_{\boldsymbol{\lambda}} + \mathbf{b}_{\boldsymbol{\lambda}}^{\intercal}\mathbf{A}_{\boldsymbol{\lambda}}^{-1}\mathbf{b}_{\boldsymbol{\lambda}},
```

attained at the stationary point $`\mathbf{x}_{\circledast} = \mathbf{A}_{\boldsymbol{\lambda}}^{-1}\mathbf{b}_{\boldsymbol{\lambda}}`$; it bounds the primal from above and is minimized over $\boldsymbol{\lambda}$, and $`\partial\mathtt{D}/\partial\lambda_{j} = q_{j}\left(\mathbf{x}_{\circledast}\right)`$.
Everything in Quadratics serves this function and its certificates: forming $`\mathbf{A}_{\boldsymbol{\lambda}}`$ from structured parts (§2 to §5), solving with it and deciding whether $`\mathbf{A}_{\boldsymbol{\lambda}}\succ 0`$ (§6 and §7), and the Lagrangian type that holds them together (§10).

### Wall sources: the identity that separates their two roles

Take wall sources $`\mathbf{w}_{1},\dots,\mathbf{w}_{K}`$, their fields $`\mathbf{y}_{k} = \mathbf{A}_{\boldsymbol{\lambda}}^{-1}\mathbf{w}_{k}`$, and the penalized dual

```math
  \breve{\mathtt{D}}\left(\boldsymbol{\lambda}\right) = \mathtt{D}\left(\boldsymbol{\lambda}\right) + \sum_{k} \mathbf{w}_{k}^{\intercal}\mathbf{A}_{\boldsymbol{\lambda}}^{-1}\mathbf{w}_{k}.
```

Then, with $`\mathbf{X} = \mathbf{x}\mathbf{x}^{\intercal} + \sum_{k}\mathbf{y}_{k}\mathbf{y}_{k}^{\intercal}`$ and $\breve{\mathtt{P}}$ the Shor primal objective $`c_{0} + 2\mathbf{b}_{0}^{\intercal}\mathbf{x} - \mathrm{Tr}\left(\mathbf{A}_{0}\mathbf{X}\right)`$:

```math
  \frac{\partial\breve{\mathtt{D}}}{\partial\lambda_j} = e_{j}\left(\mathbf{X}\right) := c_{j} + 2\,\mathbf{b}_{j}^{\intercal}\mathbf{x}_{\circledast} - \mathrm{Tr}\left(\mathbf{A}_{j}\mathbf{X}\right),
```

```math
  \breve{\mathtt{D}}\left(\boldsymbol{\lambda}\right) - \breve{\mathtt{P}}\left(\mathbf{X}\right) = \boldsymbol{\lambda}^{\intercal}\mathbf{e}\left(\mathbf{X}\right) + 2\,\mathbf{R}\left(\mathbf{X},\boldsymbol{\lambda}\right), \qquad \mathbf{R}\left(\mathbf{X},\boldsymbol{\lambda}\right) := \sum_{k} \mathbf{w}^{\intercal}_{k}\mathbf{A}_{\boldsymbol{\lambda}}^{-1}\mathbf{w}_{k} = \mathrm{Tr}\!\left[\mathbf{A}_{\boldsymbol{\lambda}}\left(\mathbf{X} -\mathbf{x}_{\circledast}\mathbf{x}_{\circledast}^{\intercal}\right)\right].
```

Consequences:

- The gradient of the penalized dual is exactly the vector of Shor point errors of a primal matrix of rank $1+K$.
  A solve that ends with large errors has simply stopped before $\nabla\breve{\mathtt{D}} = 0$.
  For the binary constraints $x_{i}(1 - x_{i}) = 0$, $e_{i} = x_{i} - x_{i}^{2} - \sum_{k} y_{k,i}^{2}$.
- When $\mathbf{e}\left(\mathbf{X}\right) = \mathbf{0}$, the Shor optimum is bracketed: $`\breve{\mathtt{D}}\left(\boldsymbol{\lambda}\right) - 2\thinspace \mathbf{R}\left(\mathbf{X},\boldsymbol{\lambda}\right)\le p^{\circledast}_{\text{Shor}} \le \breve{\mathtt{D}}\left(\boldsymbol{\lambda}\right)`$.
- $\mathbf{R}\left(\mathbf{X},\boldsymbol{\lambda}\right)$ is the SDP's complementary-slackness residual: the wall-source energy plays the role of an interior-point barrier parameter.
- **The division of roles.** The source magnitude $`\lVert\mathbf{w}_{k}\rVert`$ is the barrier (the wall) and should go to zero.
  The field $`\mathbf{y}_{k}`$ is the rank and should persist: since $`\mathbf{A}_{\boldsymbol{\lambda}}\succeq 0`$, $\mathbf{R}\left(\mathbf{X},\boldsymbol{\lambda}\right)\to 0$ with $`\mathbf{y}_{k}`$ bounded forces $`\mathbf{A}_{\boldsymbol{\lambda}}\mathbf{y}_k \to \mathbf{0}`$, so the fields settle into the null space of $`\mathbf{A}_{\boldsymbol{\lambda}_{\circledast}}`$.
- $K$ copies amount to a Burer–Monteiro factorization $`\mathbf{X} - \mathbf{x}_{\circledast}\mathbf{x}_{\circledast}^{\intercal} = \mathbf{Y}\mathbf{Y}^{\intercal}`$.
  By Barvinok–Pataki, some optimal Shor solution has moment-matrix rank $r$ with $r(r+1)/2 \le m + 1$ for $m$ constraints (real case), so $K = r - 1 \lesssim \sqrt{2m}$ wall sources always suffice ($\sqrt{m}$ in the complex case).

**In the code.**
The division of roles is the storage: a `Lagrangian` keeps its wall sources as unit directions $\hat{\mathbf{W}}$ with magnitudes $\boldsymbol{\mu}$ ($`\mathbf{w}_{k} = \mu_{k}\hat{\mathbf{w}}_{k}`$), an evaluation slot holds the fields of the unit sources, $`\hat{\mathbf{Y}} = \mathbf{A}_{\boldsymbol{\lambda}}^{-1}\hat{\mathbf{W}}`$, and every pairing uses $\mathbf{Y} = \hat{\mathbf{Y}}\mathrm{diag}(\boldsymbol{\mu})$, so shrinking the barrier (`setWallMagnitudes!`) solves nothing again (§10).
`pair(q, x, Y)` is $c + 2\mathbf{b}^{\intercal}\mathbf{x} - \mathrm{Tr}(\mathbf{A}\mathbf{X})$ with $\mathbf{X} = \mathbf{x}\mathbf{x}^{\intercal} + \mathbf{Y}\mathbf{Y}^{\intercal}$: for a constraint the point error $e_{j}(\mathbf{X})$, for the objective the Shor value $\breve{\mathtt{P}}(\mathbf{X})$ (§2).
`certificates` reports $\mathtt{D}$ (the certified upper end of a bracket whose lower end is the raw dual, "Rounding and residuals" below), $`\mathbf{R} = \sum_{k}\mu_{k}^{2}\hat{\mathbf{w}}_{k}^{\intercal}\hat{\mathbf{y}}_{k}`$, $\breve{\mathtt{D}}$, $\breve{\mathtt{P}}$, $\boldsymbol{\lambda}^{\intercal}\mathbf{e}$, $\lVert\mathbf{e}\rVert_{\infty}$ and the defect $\lvert\breve{\mathtt{D}} - \breve{\mathtt{P}} - \boldsymbol{\lambda}^{\intercal}\mathbf{e} - 2\mathbf{R}\rvert$ of the identity above, zero in exact arithmetic: one number that checks the rounding of the whole evaluation.

### The barrier model: what the sources are (2026-11-30)

The group's design discussion of 2026-11-30 turned the wall sources into a barrier model, built the same day (§10, "The barrier model", has the design, what building it changed, and the measurements; the manual's §6.6 the interface).
This is its theory; $\mathbf{S} = \mathbf{W}\mathbf{W}^{\dagger}$, $\mathbf{Z} = \mathbf{Y}\mathbf{Y}^{\dagger} = \mathbf{A}^{-1}\mathbf{S}\mathbf{A}^{-1}$ and $\mathbf{R} = \mathrm{Tr}(\mathbf{A}^{-1}\mathbf{S})$, with $`\mathbf{A} = \mathbf{A}_{\boldsymbol{\lambda}}`$; per source the unit energy $`\epsilon_{k} = \hat{\mathbf{w}}_{k}^{\dagger}\mathbf{A}^{-1}\hat{\mathbf{w}}_{k}`$ and the energy $`\mathbf{R}_{k} = \mu_{k}^{2}\epsilon_{k}`$; the Grams $\mathbf{G} = \hat{\mathbf{W}}^{\dagger}\hat{\mathbf{Y}}$ (whose diagonal is the first-order form of $\epsilon_{k}$), $\mathbf{M} = \hat{\mathbf{Y}}^{\dagger}\hat{\mathbf{Y}}$ and $\mathbf{N} = \hat{\mathbf{W}}^{\dagger}\hat{\mathbf{W}}$; and $`\mathbf{A}_{0}`$ the objective's quadratic part, $`\mathbf{A}_{j}`$ that of underlying constraint $j$.

**What the dual sees of the sources.**
The penalized dual $\breve{\mathtt{D}} = \mathtt{D} + \mathrm{Tr}(\mathbf{A}^{-1}\mathbf{S})$, its gradient $`e_{j} = q_{j}(\mathbf{x}_{\circledast}) - \mathrm{Tr}(\mathbf{A}_{j}\mathbf{Z})`$, the fields' part of its Hessian $`2\,\mathrm{Re}\,\mathrm{Tr}(\mathbf{Y}^{\dagger}\mathbf{A}_{i}\mathbf{A}^{-1}\mathbf{A}_{j}\mathbf{Y})`$ and the moment $\mathbf{Z}$ are functions of $\mathbf{S}$ alone.
Two consequences carry the whole cost structure: $\mathbf{W}\to\mathbf{W}\mathbf{Q}$ with $\mathbf{Q}$ unitary changes nothing, to rounding; and $\mathbf{A}(\mathbf{Y}\mathbf{T}) = \mathbf{W}\mathbf{T}$ for any $\mathbf{T}$, so every recombination of the sources comes with its fields, without a solve.
Every decision of the model is a change of $\mathbf{S}$.

**A wall source is a cut of the max-eigenvalue barrier.**
For a unit $\hat{\mathbf{w}}$, $`\hat{\mathbf{w}}^{\dagger}\mathbf{A}_{\boldsymbol{\lambda}}^{-1}\hat{\mathbf{w}}\leq\lambda_{\max}(\mathbf{A}_{\boldsymbol{\lambda}}^{-1}) = 1/\lambda_{\min}(\mathbf{A}_{\boldsymbol{\lambda}})`$, with equal value and, by Hellmann–Feynman, equal $\boldsymbol{\lambda}$-gradient where $\hat{\mathbf{w}}$ is the bottom eigenvector: a source added at the wall is a tangent convex minorant of the max-eigenvalue barrier, and an orthonormal memory $\mathbf{E}$ defines the semidefinite model

```math
  \lambda_{\max}\big(\mathbf{E}^{\dagger}\mathbf{A}_{\boldsymbol{\lambda}}^{-1}\mathbf{E}\big) = \max\big\{\mathrm{Tr}(\mathbf{A}_{\boldsymbol{\lambda}}^{-1}\mathbf{E}\mathbf{V}\mathbf{E}^{\dagger})\ :\ \mathbf{V}\succeq 0,\ \mathrm{Tr}\,\mathbf{V} = 1\big\},
```

of which sources with fixed weights in $\mathrm{span}(\mathbf{E})$ are a smooth under-estimate.
This is the structure of Helmberg and Rendl's spectral bundle method [HR00] (with bounds for inequality multipliers in [HK02], second-order information in [HOR14]), moved from the objective's maximum eigenvalue to the barrier: a PSD crash is a null step, where the model was too optimistic, and the eigenvector found there enriches it; the memory's consolidation is their aggregation, the aggregate here being the sources themselves, kept as columns of the compressed memory.
Why solves rather than products: with $\mathbf{v}$ the bottom eigenvector, a source sees the wall through any overlap, $\hat{\mathbf{w}}^{\dagger}\mathbf{A}^{-1}\hat{\mathbf{w}}\geq\lvert\mathbf{v}^{\dagger}\hat{\mathbf{w}}\rvert^{2}/\lambda_{\min}(\mathbf{A})$, whereas a barrier built from products on a subspace, $-\log\det(\mathbf{P}^{\dagger}\mathbf{A}\mathbf{P})$, sees $\mathbf{v}$ only once $\mathbf{v}$ lies in the subspace: that is why a handful of sources holds the wall.

**The fidelity form.**
With $\mathcal{F}(\mathbf{Z}, \mathbf{S}) = \lVert\sqrt{\mathbf{Z}}\sqrt{\mathbf{S}}\rVert_{1}$, the (root) fidelity of quantum information, Alberti's variational formula [A83] gives

```math
  \max_{\mathbf{Z}\succeq 0}\big[2\mathcal{F}(\mathbf{Z}, \mathbf{S}) - \mathrm{Tr}(\mathbf{A}\mathbf{Z})\big] = \mathrm{Tr}(\mathbf{A}^{-1}\mathbf{S}),\qquad\text{attained at }\mathbf{Z} = \mathbf{A}^{-1}\mathbf{S}\mathbf{A}^{-1},
```

so that, under the usual constraint qualification, $\min_{\boldsymbol{\lambda}}\breve{\mathtt{D}} = \max\lbrace\breve{\mathtt{P}}(\mathbf{X}) + 2\mathcal{F}(\mathbf{X} - \mathbf{x}\mathbf{x}^{\dagger}, \mathbf{S}) : \mathbf{e}(\mathbf{X}) = \mathbf{0},\ \mathbf{X}\succeq\mathbf{x}\mathbf{x}^{\dagger}\rbrace$ ($\mathbf{e}\geq\mathbf{0}$ for inequality families): the Shor relaxation plus a reward for moments shaped like $\mathbf{S}$.
At the inner optimum the reward equals $\mathbf{R}$, the $2\mathbf{R}$ of the identity $\breve{\mathtt{D}} - \breve{\mathtt{P}} = \boldsymbol{\lambda}^{\intercal}\mathbf{e} + 2\mathbf{R}$; the bias is at most $`2\sqrt{\mathrm{Tr}\,\mathbf{S}\;\mathrm{Tr}\,\mathbf{Z}}`$; and the reward sees $\mathbf{Z}$ only through its compression onto $\mathrm{range}(\mathbf{S})$, so an $\mathbf{S}$ of rank $K$ rewards at most rank $K$ structure: barrier rank and moment rank are one $K$, and no merge is a barrier decision alone.

**Equal shares: the central weights.**
Along an eigendirection of $\mathbf{A}$ with eigenvalue $\ell$, a source of magnitude $\mu$ contributes $\mu^{2}/\ell$ to the barrier and pushes with force $\mu^{2}/\ell^{2}$; a log barrier $-r\log\ell$ pushes with $r/\ell$.
The two agree when $\mu^{2} = r\ell$, a weight proportional to $\hat{\mathbf{w}}^{\dagger}\mathbf{A}\hat{\mathbf{w}}$, and each source then holds the same energy, $\mu^{2}/\ell = r$: the reciprocal of the weights first proposed, $\mu^{2}\propto(\hat{\mathbf{w}}^{\dagger}\mathbf{A}\hat{\mathbf{w}})^{-1}$.
A majorizer makes it precise: for orthonormal $\mathbf{P}$ ($n\times K$), an anchor $`\mathbf{A}_{\circ}`$ and $`\mathbf{S}_{\circ} = r\,\mathbf{P}(\mathbf{P}^{\dagger}\mathbf{A}_{\circ}\mathbf{P})\mathbf{P}^{\dagger}`$, at every $\boldsymbol{\lambda}$ with $`\mathbf{A}_{\boldsymbol{\lambda}}\succ 0`$

```math
  \mathrm{Tr}(\mathbf{A}_{\boldsymbol{\lambda}}^{-1}\mathbf{S}_{\circ})\ \geq\ -r\log\det(\mathbf{P}^{\dagger}\mathbf{A}_{\boldsymbol{\lambda}}\mathbf{P}) + rK + r\log\det(\mathbf{P}^{\dagger}\mathbf{A}_{\circ}\mathbf{P}),
```

since $\mathbf{P}^{\dagger}\mathbf{A}^{-1}\mathbf{P}\succeq(\mathbf{P}^{\dagger}\mathbf{A}\mathbf{P})^{-1}$ and $`\mathrm{Tr}\,\mathbf{N}^{-1}\geq K - \log\det\mathbf{N}`$ for $\mathbf{N}\succ 0$.
The bound is tight, with equal gradient, at the anchor when $\mathrm{span}(\mathbf{P})$ is invariant under $`\mathbf{A}_{\circ}`$; otherwise its slack there is $r\sum_{k}(\theta_{k}\epsilon_{k} - 1)$, with $\theta_{k}$ and $\epsilon_{k}$ the Rayleigh quotients of $`\mathbf{A}_{\circ}`$ and $`\mathbf{A}_{\circ}^{-1}`$ at the Ritz vectors of $\mathrm{span}(\mathbf{P})$, and $\theta_{k}\epsilon_{k}\geq 1$ by Cauchy–Schwarz, with equality only at eigenvectors.
Each re-centred inner solve is thus a conservative log-barrier step on the source subspace, exactly so for eigenvector sources.
The model sets $\mu_{k}^{2} = p_{k}r/\epsilon_{k}$, equal energies read from the Grams with no product, which is $r\theta_{k}$ for eigenvector sources; re-anchoring the sources to Ritz vectors first makes the two agree up to the Ritz residuals.
In the separable model $\mathtt{D} = \sum_{k}a_{k}\ell_{k}$, whose inner minimizer of $\sum_{k}(a_{k}\ell_{k} + \mu_{k}^{2}/\ell_{k})$ is $\ell_{k} = \mu_{k}/\sqrt{a_{k}}$, reweighting in proportion to energy has gain $-\tfrac{1}{2}$ in $\log\mu_{k}^{2}$, so each reweighting overshoots the last, while the central rule has gain $+\tfrac{1}{2}$ and converges monotonically to $a_{k}\ell_{k} = r$, the log barrier's point.
Measured (2026-12-12; subSetSum-playground's `experiments/barrierWeights.jl`, `results/barrierWeights-cd312f9.txt`, the energy-proportional rule as $`\mu_{k}^{2} = \mathbf{R}_{\star}\epsilon_{k}/\sum_{j}\epsilon_{j}^{2}`$ after the re-centring, which keeps the energy at the budget): on level one (C3's bisection and knapsack at $n = 16$, in the dual loop D1, three starts each) the central weights took fewer solve columns in all six runs (median 9378 against 26570, at most 34115 against 91250), with 50 rank-ups against 118, and under the energy-proportional rule the sources' energies at the inner optima spread apart, by factors of $`7\times 10^{3}`$ to $`2\times 10^{6}`$ in five of the six runs, where the central ones stayed within 10.
On level zero (O1a's stress11 and part10s1) the corner's stalls dominate both rules (three of the six runs stalled under the central weights, two under the other), and the central weights were cheaper in the three runs that both finished.
On the separable model and on L0's negative branch the rules coincide or nearly: one source suffices there but on the separable model with three coordinates on the wall, and with one source both give it the whole budget (with two, 5297 to 5447 columns against 5288 to 8480).
With central weights $\mu_{k}^{2} = r\lambda_{k}(\mathbf{A})\to 0$ while $`\lVert\mathbf{y}_{k}\rVert^{2} = r/\lambda_{k}(\mathbf{A})`$ tends to the optimal moment's eigenvalue along the central path: the magnitudes vanish and the fields persist, as the division of roles asks.
Weights change only between inner solves: re-set continuously, central weights make the barrier the constant $rK$, and energy-proportional ones (with a fixed trace budget $\beta$) make it $\beta\sum_{k}\epsilon_{k}^{2}/\sum_{k}\epsilon_{k}$, convex but not monotone in the unit energies, so no longer convex in $\boldsymbol{\lambda}$.
The budget $`\mathbf{R}_{\star}`$ is split in equal shares, a pack of $p$ constituents taking $p$, and a rank-up shrinks every share by $P/(P + 1)$, $P = \sum_{k}p_{k}$.
$`\mathbf{R}_{\star}`$ is the energy only where the shares are set: within an inner solve the weights are frozen and $\boldsymbol{\lambda}$ moves toward the walls, so the energy $\mathbf{R}$ grows.
In the separable model, re-centring at the last inner optimum $\ell_{k}^{\circ}$ sets $\mu_{k}^{2} = r\ell_{k}^{\circ}$, and the next inner minimizer has $`a_{k}\ell_{k} = \mu_{k}\sqrt{a_{k}} = \sqrt{r\,a_{k}\ell_{k}^{\circ}}`$: the ratio $`c = \mathbf{R}/\mathbf{R}_{\star}`$ at the end of an inner solve follows $c\leftarrow\sqrt{c/\omega}$, the central rule's gain $\tfrac{1}{2}$ chasing the schedule, and tends to $1/\omega$.
At an optimum on the wall the energy is the gap, $`\mathtt{D} - \mathtt{D}_{\star} = \sum_{k}a_{k}\ell_{k} = \mathbf{R}`$ at the inner minimizer, so $\mathbf{R}$, read at the inner optimum before consolidation and re-centring reset it to $`\mathbf{R}_{\star}`$, is the gap term and the stopping test ($\mathbf{R}\leq\varepsilon_{\text{gap}}\lvert\mathtt{D}\rvert$), and $`\mathbf{R}_{\star}`$ is the schedule's variable ($`\mathbf{R}_{\star}\leftarrow\omega\mathbf{R}_{\star}`$).
Measured on subSetSum-playground's wall-control instances (2026-12-06, its `experiments/results/wallControl-78999db.txt` and `wallControlFollowUp-7140a2b.txt`): after five inner solves at $\omega = 0.1$, $c = 7.8$ to $9.1$ with one source and $4.8$ with five, and $`\mathtt{D} - \mathtt{D}_{\star} = (0.91\text{ to }1.00)\,\mathbf{R}`$ at optima on the wall.
Stopped on $`\mathbf{R}_{\star}`$, 35–45% of the runs ending at an optimum on the wall were within $\varepsilon_{\text{gap}}$ of $`\mathtt{D}_{\star}`$, and some up to $5.4\varepsilon_{\text{gap}}$ above it while reporting convergence; stopped on $\mathbf{R}$, every run that converged was within it (95%: the other two, on a symmetric instance, reached the cap on inner solves, and $\mathbf{R}$ cannot see the walls the detectors missed there), for 7–10% more solve columns (median).
Where a source is inactive, the optimum inside its wall, $\mathbf{R}$ overstates the gap (3.1e-5 of $\lvert\mathtt{D}\rvert$ against 2.4e-7 on one instance); it cost no inner solve there, the stop on $`\mathbf{R}_{\star}`$ coming at the same one, and deflation by fields (below) is what removes such a source.

**Deflation by fields.**
By complementary slackness $\mathbf{R} = \mathrm{Tr}[\mathbf{A}(\mathbf{X} - \mathbf{x}\mathbf{x}^{\dagger})]\to 0$ on exactly the sources that carry the optimal rank, so a falling energy cannot tell an inactive source from a converged one.
Removing field $k$ moves every underlying point error by its column of `errors!`, the gap term by $`\mathbf{y}_{k}^{\dagger}(\mathbf{A}_{\boldsymbol{\lambda}} - \mathbf{A}_{0})\mathbf{y}_{k} = \sum_{j}m_{j}\mathbf{y}_{k}^{\dagger}\mathbf{A}_{j}\mathbf{y}_{k}`$ over the active terms $j$ with their multipliers $m_{j}$, and $\breve{\mathtt{D}}$ by $`\mathbf{R}_{k}`$; a source is dropped when, over all families, the first is at most $\varepsilon_{\text{feas}}$ and the other two at most $\varepsilon_{\text{gap}}\lvert\mathtt{D}\rvert$.
Small energy with a large column marks a converged rank direction, which is locked in, not removed.

**Two merges.**
*Truncation* removes redundancy: rotate to the singular vectors of the scaled fields, $\mathbf{Y}^{\dagger}\mathbf{Y} = \mathrm{diag}(\boldsymbol{\mu})\mathbf{M}\mathrm{diag}(\boldsymbol{\mu}) = \mathbf{V}\boldsymbol{\Sigma}^{2}\mathbf{V}^{\dagger}$, and keep $`\mathbf{W}\mathbf{V}_{1}`$, so that $`\mathbf{Y}\mathbf{V}_{1} = \mathbf{U}_{1}\boldsymbol{\Sigma}_{1}`$.
The effects are exact: $\mathbf{Z}$ loses $`\mathbf{U}_{2}\boldsymbol{\Sigma}_{2}^{2}\mathbf{U}_{2}^{\dagger}`$, the least any truncation to that rank can lose [EY36]; the point errors shift by the summed `errors!` columns of $`\mathbf{Y}\mathbf{V}_{2}`$, which add because $\mathbf{Z}$ is the sum of its columns' outer products in any orthonormal recombination; and the energy loses the diagonal of $`\mathbf{V}_{2}^{\dagger}\mathrm{diag}(\boldsymbol{\mu})\mathbf{G}\mathrm{diag}(\boldsymbol{\mu})\mathbf{V}_{2}`$.
The scan starts at the smallest $\sigma$ and applies the deflation test cumulatively, stopping at the first failure: the SVD orders the candidates, the test decides, and deflation by fields is the case $\mathbf{V} = \mathbf{I}$.
Inverse iteration drives the fields of sources aimed at one soft direction parallel; the SVD then returns $`(\mathbf{w}_{1} + \mathbf{w}_{2})/\sqrt{2}`$, whereas a plain sum would double the moment and the energy along the shared direction.
*Packing* superposes sources that do not interact: $`\mathbf{w}_{k} + \mathbf{w}_{l}`$, whose field $`\mathbf{y}_{k} + \mathbf{y}_{l}`$ needs no solve, moves the penalized dual by $`2\,\mathrm{Re}(\mu_{k}\mu_{l}G_{kl})`$ and its gradient by $`-2\,\mathrm{Re}(\mathbf{y}_{k}^{\dagger}\mathbf{A}_{j}\mathbf{y}_{l})`$, since $`\partial_{\lambda_{j}}(\mathbf{w}_{k}^{\dagger}\mathbf{A}_{\boldsymbol{\lambda}}^{-1}\mathbf{w}_{l}) = -\mathbf{y}_{k}^{\dagger}\mathbf{A}_{j}\mathbf{y}_{l}`$.
The test is the cross pairing with every underlying constraint over the two fields' own (since 2026-12-29; §10, "The pack test by the fields' overlap"): with $`P_{kl} = \max_{j}\lvert\mathrm{Re}\,\mathbf{y}_{k}^{\dagger}\mathbf{A}_{j}\mathbf{y}_{l}\rvert`$, two sources may share a pack where $`P_{kl}\leq 0.2\sqrt{P_{kk}P_{ll}}`$ (the option `packOverlap`) and where the pairings' weighted sum, what the pack moves the gap term by, is within $`\varepsilon_{\text{gap}}\lvert\mathtt{D}\rvert`$. Where the pairings vanish the trajectory is unchanged to first order and the value shifts by the objective's cross pairing $`2\,\mathrm{Re}\,\mathbf{y}_{k}^{\dagger}\mathbf{A}_{0}\mathbf{y}_{l}`$, a constant to first order; a pack within the overlap moves a point error by $`2P_{kl}`$ at most, two fifths of what its two fields put there.
On decoupled blocks the pack is exact to all orders; on coupled problems the Hessian differs.
The pairings being bilinear, packs are the colour classes of the interaction graph (an edge where the test fails), the fewest packs its chromatic number, and greedy colouring (DSATUR [Br79]) is enough for tens of sources; a pack of $p$ moves the point errors and the gap term by the sums over its $p(p - 1)/2$ pairs, so each class's move of the gap term is also kept within its tolerance as a whole (§10).
Packing is the lever on cost, each pack removing a column from every slot's solve, and it has a price that its first-order test does not show.
Packs are atomic (re-anchoring and truncation rotate only unpacked sources): a pack's share is set as a whole, so its constituents keep the relative weights they had when they were packed while $\boldsymbol{\lambda}$ moves on, off the log barrier's weighting, and the moment's factor has one column $`\sum_{j}\mathbf{y}_{j}`$ where it had $p$, so the moment holds the cross terms $`\mathbf{y}_{k}\mathbf{y}_{l}^{\dagger}`$: no constraint sees them, but a program that ends in the span of the factor can no longer weigh the constituents apart.
Packing is therefore the compaction of a model that is full, not a merge made at every consolidation (§10, "A full model", with the measurements).
Re-centring inside a pack, its constituents re-weighted to equal shares, is not built (2026-12-12, the plan's question). A new weighting is a new direction, outside the span of the sources, whose field takes a solve column: the price of dissolving the pack for one solve. And the frozen weights drift little where packs form at all: with packing at every settle they formed only on the separable model, whose sources no constraint couples (on every coupled instance of the measurements the budgets refused every pair), and there the constituents' energies under the frozen weights stayed within 2.4 to 3.5 times of one another ($`\max_{j}e_{j}/\min_{j}e_{j}`$, $`e_{j} = \lvert a_{j}\rvert^{2}\mathbf{u}_{j}^{\dagger}\mathbf{A}_{\boldsymbol{\lambda}}^{-1}\mathbf{u}_{j}`$ for constituent directions $`\mathbf{u}_{j}`$ of weights $a_{j}$; 10 observations, subSetSum-playground's `experiments/barrierRank.jl`) while packing saved 6% of the solves (§10, "The number of sources $K$ along a run").
A pack is dissolved at its *blind spot*. The barrier sees a wall direction $\mathbf{v}$, the eigenvector whose eigenvalue $\ell$ goes to zero, through a source $\mathbf{w}$ with the strength $\lvert\mathbf{w}^{\dagger}\mathbf{v}\rvert^{2}$ (its energy grows as $\lvert\mathbf{w}^{\dagger}\mathbf{v}\rvert^{2}/\ell$): through the pack $`\mathbf{w} = \sum_{j}\mathbf{w}_{j}`$ with $`\lvert\sum_{j}\mathbf{w}_{j}^{\dagger}\mathbf{v}\rvert^{2}`$, where its constituents apart would with $`\sum_{j}\lvert\mathbf{w}_{j}^{\dagger}\mathbf{v}\rvert^{2}`$. A crash direction in the span of the constituents of which the pack sees less than half of what they would, the superposition cancelling there, is its blind spot; a direction along one constituent is not, the pack sees it as that constituent does.

**Rank: the cluster dimension.**
With $`\mathcal{Q}_{k}^{(t)}`$ the span of the bottom $k$ Ritz vectors of the field span at accepted point $t$, and $\angle$ the largest principal angle, $`d_{t} = \min\lbrace k : \angle(\mathcal{Q}_{k}^{(t-1)}, \mathcal{Q}_{k}^{(t)})\leq\alpha_{\star}\rbrace`$, and $d_{t} \gt K$ when no $k\leq K$ qualifies: the size of the smallest bottom subspace that moved rigidly.
By Davis–Kahan [DK70] $`\mathcal{Q}_{k}`$ rotates by about $\eta/(\theta_{k+1} - \theta_{k})$, $\eta$ the step's coupling on the bottom subspace, so $d$ is the first index after which a gap opens at the step's resolution: the levels that need degenerate perturbation theory, coupling comparable to splitting.
The coupling between levels is a weighted sum of the underlying cross pairings, so cluster members are exactly the pairs that packing refuses; at $\alpha_{\star} = 15^{\circ}$ a level joins when its gap is below about four times the coupling.
The test depends on the steps by design: near an inner optimum every span is rigid and $d = 1$, so rank decisions belong at barrier reductions, representative updates and crashes.
The package measured $d$ by `observeStep!` until 2026-12-22, when the test was retired with what it fed, a diagnosis and an optional rank-up before a crash: no program called it (§10, "The number of sources $K$ along a run" and "Retired: the refresh, the cluster test and the budget's setter").
*Tapia indicators* are the scale-free cross-check: under strict complementarity, after $`\mathbf{R}_{\star}\to\omega\mathbf{R}_{\star}`$ and re-centring, the Ritz values on the optimal face scale by $\omega$ and the others stay, while with central weights the face's field singular values stay and the others shrink by $\sqrt{\omega}$, so $\rho_{k} = \log(\theta_{k}^{+}/\theta_{k})/\log\omega\to 1$ on the face and $\varsigma_{k} = \log(\sigma_{k}^{+}/\sigma_{k})/\log\sqrt{\omega}\to 1$ off it; with threshold $\tfrac{1}{2}$ they count $`\dim\ker\mathbf{A}_{\boldsymbol{\lambda}^{\star}}`$, the SDP form of the indicators of [EBTZ94].
The fields they mark off the face are the ones truncation removes, so off-face sources deflate without a rule of their own.
*Pataki:* for the aggregated dual ($m$ active multipliers and the homogenizing constraint), some optimal moment has rank $p$ with $p(p + 1)/2\leq m + 1$ ($p^{2}\leq m + 1$ in the complex case) [Ba95, P98], so $K = p - 1$ sources suffice for some optimum; [P98] also proves that eigenvalues must cluster at extreme optimal points once the number of variables is large enough, the multiplicity behind the cluster test, as in the eigenvalue-optimization view of [O92].
The group sees rank about 5 with about $10^{9}$ underlying constraints, so the bound is a diagnostic printed with the alert of a full model, never a cap.

**Burer–Monteiro.**
Burer and Monteiro [BM03, BM05], with the Riemannian staircase [B15], take the factor $\hat{\mathbf{V}}$ as the primary variable and estimate the multipliers from it, make the rank-restricted problem well posed by a quartic augmentation, nonconvex in $\hat{\mathbf{V}}$, rank up at a second-order critical point by appending the bottom eigenvector of the certificate, line-search along it, and truncate a rank-deficient local optimum, which is global [JBAS10], with $p(p + 1)/2 \gt m$ sufficing generically [BVB20].
The wall sources take the multipliers as primary, solve the factor $`[\mathbf{x}\ \mathbf{Y}] = \mathbf{A}_{\boldsymbol{\lambda}}^{-1}[\mathbf{b}_{\boldsymbol{\lambda}}\ \mathbf{W}]`$ from them, make the problem well posed by the linear tilt $`2\,\mathrm{Re}\,\mathrm{Tr}(\mathbf{W}^{\dagger}\mathbf{Y})`$ (one solve, convex in $\boldsymbol{\lambda}$, at the price of a schedule), rank up at the wall with the bottom eigenvector of $`\mathbf{A}_{\boldsymbol{\lambda}}`$, BM's certificate in this convention (its field $\approx(\mu/\lambda_{\min})\mathbf{e}$ is BM's new column), step along it by its magnitude, and truncate dependent fields.
What differs is what follows: BM's columns are free variables, so its optimizer rotates, merges and abandons them unasked; here the sources are fixed and only $`\mathbf{A}_{\boldsymbol{\lambda}}^{-1}`$ moves the fields, and every operation of the barrier model stands in for that missing freedom, which is the deeper reason its criteria act on the fields, the object BM optimizes.
In exchange the dual program keeps a convex outer problem and a bound certified at every checked point, where BM's certificate typically becomes semidefinite only at convergence; the default loop's order, rank up eagerly at every crash that the sources do not already cover and truncate lazily at consolidation, is the staircase's.

*References* (verified on 2026-11-30 against publisher or library records, except those marked "from memory"):
[A83] P. M. Alberti, *Lett. Math. Phys.* 7 (1983) 25–32 (the variational formula for the fidelity);
[Ba95] A. Barvinok, *Discrete Comput. Geom.* 13 (1995) 189–202 (from memory);
[BM03] S. Burer, R. D. C. Monteiro, *Math. Program.* 95(2) (2003) 329–357;
[BM05] S. Burer, R. D. C. Monteiro, *Math. Program.* 103(3) (2005) 427–444;
[B15] N. Boumal, arXiv:1506.00575 (2015) (the Riemannian staircase);
[BVB20] N. Boumal, V. Voroninski, A. S. Bandeira, *Comm. Pure Appl. Math.* 73(3) (2020) 581–608, doi:10.1002/cpa.21830;
[Br79] D. Brélaz, *Commun. ACM* 22(4) (1979) 251–256 (DSATUR; from memory);
[DK70] C. Davis, W. M. Kahan, *SIAM J. Numer. Anal.* 7(1) (1970) 1–46 (from memory);
[EBTZ94] A. S. El-Bakry, R. A. Tapia, Y. Zhang, *SIAM Rev.* 36(1) (1994) 45–72, doi:10.1137/1036003;
[EY36] C. Eckart, G. Young, *Psychometrika* 1 (1936) 211–218 (from memory);
[HK02] C. Helmberg, K. C. Kiwiel, *Math. Program.* 93 (2002) 173–194, doi:10.1007/s101070100270;
[HOR14] C. Helmberg, M. L. Overton, F. Rendl, *Optim. Methods Softw.* 29(4) (2014) 855–876, doi:10.1080/10556788.2013.858155;
[HR00] C. Helmberg, F. Rendl, *SIAM J. Optim.* 10(3) (2000) 673–696, doi:10.1137/S1052623497328987;
[JBAS10] M. Journée, F. Bach, P.-A. Absil, R. Sepulchre, *SIAM J. Optim.* 20(5) (2010) 2327–2351, doi:10.1137/080731359;
[O92] M. L. Overton, *SIAM J. Optim.* 2(1) (1992) 88–120 (from memory);
[P98] G. Pataki, *Math. Oper. Res.* 23(2) (1998) 339–358, doi:10.1287/moor.23.2.339.

### The linear form, and the verlan question (open)

Adding the wall source to the objective's own linear term ($`\mathbf{b}_{0}\to\mathbf{b}_{0} + \mathbf{w}`$) cannot build rank.
Stationarity of the modified dual means $`\mathbf{z} = \mathbf{A}^{-1}_{\boldsymbol{\lambda}}\left(\mathbf{b}_{\boldsymbol{\lambda}} + \mathbf{w}\right)`$ satisfies every original constraint, so $\mathbf{z}$ is a feasible rank-one point, and

```math
  \mathtt{D}\left(\boldsymbol{\lambda}\right) - q_{0}\left(\mathbf{z}\right) = \mathbf{w}^{\intercal}\mathbf{A}_{\boldsymbol{\lambda}}^{-1}\mathbf{w}.
```

So the objective-modification budget is exactly the duality gap between a realizable rank-one point and the bound, while the copy form spends the same budget on rank.
The verlan question becomes: what is the smallest $\mathbf{R}$ for which a rank-one stationary point still exists, and past which one must rank up?
This is the open question of the repository: how far a linear wall-source budget goes before rank is needed.

[Developer notes](../developer-notes.md) · §1, page 1 of 3 · next: [1b. Tolerances and rounding](01b-rounding.md)
