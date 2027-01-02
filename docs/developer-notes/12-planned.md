[Developer notes](../developer-notes.md) · previous: [11d. Rules in a Lagrangian, and measurements](11d-lagrangian.md)

## 12. Planned: dense parts, lifting and the photonic Hessian

What comes next, roughly in the order it is expected; dense parts and the photonic Hessian are not code yet; of lifting, the level-two families (§10) and the block plan's first steps (§6, "Block plans") were built on 2026-12-11, and the identities held exactly and the families of lifted copies along directions on 2026-12-16 and 17 (§2, "Equalities"; §10, "Lifted copies").

### Dense parts

(Direction of 2026-11-23.) The package was first to be called DLRQuadratics, for its diagonal, low-rank and rule parts; a dense part was planned for the update that brought the rule machinery (§11) and left for after it, since a user who wants dense constraints should be able to state them.
What to settle then:

- **Storage.** A dense Hermitian matrix on a block pair, labelled as the rule parts are (`:dense` beside `:matrix` and `:rule`) and additive to the stored parts; on an off-diagonal pair stored once with its mirror implied, as couplings are.
- **Products.** `applyA!`, `hMul!` and the pairings take it as a matrix product per block pair, which keeps the GPU rules; `traceInner` pairs it in closed form with the other parts.
- **Solves and checks.** The dense blocks join the pointwise part, $\mathbf{P} = \mathbf{D} + \boldsymbol{\Xi} + (\text{dense})$, whose components the multifrontal engine of §5 already factors: a dense block is one large front, which makes the panels of §9 (one `multiply!` per panel's Schur update) necessary, and then the factor-basis machinery of §6 and §7 applies unchanged. The iterative methods need nothing beyond `applyA!`.
- **Precision.** A dense part has no offset form, so squares known as such still belong in factor groups (§2); the docstring should say so, as the constructor's does for expanded squares.
- **Cost.** $O(m^{3})$ per factorization for a dense block of $m$ coordinates, against $O(m)$ for the diagonal: the caller's choice.

### Lifting

Lasserre-style, never beyond level 2.
The level-2 variable is stored as plain blocks, an $n\times(n+1)$ matrix $\mathbf{V} = [\mathbf{x}\ x_{1}\mathbf{x}\ \dots\ x_{n}\mathbf{x}]$, rank one at feasible points, so lifted operators are Kronecker-structured and apply as matrix products.
Its strength comes from the moment-consistency constraints (symmetric duplicates, idempotence $x_{i}^{2} = x_{i}$), which are structured families and, for the linear identities since 2026-12-16, equalities that the objective is held to (§2), and new moments enter a Lagrangian by `embed` (§10).
What level 2 costs in the current machinery is measured on L2mock (§9): closures at block granularity are dense, the per-group and per-coupling loops launch $O(n)$ kernels, and the bordered system grows with the number of groups.
Per-group plans, batched couplings and groups, and a sparse factorization of §6's $\mathbf{H}$ with the group columns as variables are the candidates, to be decided with those numbers.
Measured against the number of groups on 2026-12-11 and planned the same day as a block plan with two paths, a block path for few large chunks and a grouped path (that sparse factorization) for many small ones: `docs/plans/blockDecomposition.md`.
Built by 2026-12-13 (§6, "Block plans", "The border", "Many small chunks"): the block path, with a border of groups for those over many blocks or on a shared block, and for many small chunks merged components in place of that sparse factorization; level two's shape stays one chunk, its couplings joining every block.

### The photonic Hessian: what the experiments of 2026-11-18 found

A proposal from the seventh design discussion, for the port to dolphindes, from scratch experiments: a two-dimensional scalar FDFD toy (8 to 32 pixels per wavelength, design regions up to $2\times 2$ wavelengths, synthetic multipliers, dense factorizations), boundary checks with a perfectly matched layer, and dense test matrices.
The rule parts of §11 have since built the part that needs no factorization (a Green function as a `PortRule`, `TwoPathDavidson`, the filtered certificate, retired since, and the photonic toy of `experiments/photonicToy.jl`); what follows is what those experiments found for the routes with one, still open for the port.

**Setting.** With polarization $\mathbf{p}$ and density $\boldsymbol{\rho}$ on the design region $\Omega$, $`\mathbf{A} = \mathbf{A}_{0} + \mathbf{U}\mathbf{C}\mathbf{U}^{\dagger}`$ with
$`\mathbf{A}_{0} = [\mathbf{D}_{p} + \mathbf{P}\mathbf{G}_{0} + \mathbf{G}_{0}^{\dagger}\mathbf{P}^{\dagger},\ \mathbf{G}_{0}^{\dagger}\mathbf{P}_{2}^{\dagger};\ \mathbf{P}_{2}\mathbf{G}_{0},\ \mathbf{D}_{\rho}]`$, $`\mathbf{D}_{p}`$ and $`\mathbf{D}_{\rho}`$ real diagonal, $\mathbf{P}$ and $`\mathbf{P}_{2}`$ complex diagonal, and $`\mathbf{G}_{0}`$ the vacuum Green function on $\Omega$ (dense, complex symmetric; for FDFD $`\mathbf{G}_{0} = k_{0}^{2}\mathbf{I}_{\Omega}\mathbf{L}^{-1}\mathbf{I}_{\Omega}^{\intercal}`$ with $\mathbf{L}$ the Helmholtz operator on a box of $n_{B}$ pixels).
§7's diagonal congruence reaches only the multiplier diagonals: the Green part is dense and of full rank, so it leaves a full-rank remainder rather than rank $r$.

**Exact counts and solves: the augmented system.**
Keeping the field $\boldsymbol{\varphi}$ on the whole box as an unknown, with the constraint $`\mathbf{L}\boldsymbol{\varphi} = k_{0}^{2}\mathbf{I}_{\Omega}^{\intercal}\mathbf{p}`$ and its multiplier, removes $`\mathbf{G}_{0}`$: the sparse matrix $\mathbf{H}$ in $(\mathbf{p}, \boldsymbol{\varphi}, \boldsymbol{\rho}, \boldsymbol{\nu})$ has $\mathbf{A} - \sigma$ as its Schur complement onto $(\mathbf{p}, \boldsymbol{\rho})$, and since $\mathbf{L}$ is nonsingular (Gould 1985, with Haynsworth's additivity) $\mathrm{In}(\mathbf{H}) = \mathrm{In}(\mathbf{A} - \sigma) + (n_{B} + r_{b}, n_{B} + r_{b}, 0)$, $r_{b}$ the rank of an objective bordered on the field.
One factorization of $\mathbf{H}$ thus gives exact counts, exact shift-invert solves, and the eigenvector at $\sigma = \lambda_{\min}$ as a null vector; checked at every shift tried (up to 144 eigenvalues below $\sigma$), provided $\sigma$ enters only the $(\mathbf{p}, \boldsymbol{\rho})$ blocks (18 of 30 counts were wrong otherwise) and the absorbing layer keeps $\mathbf{L}$ nonsingular.
With a dense Bunch–Kaufman factorization the counts were nearly as precise as those of $\mathbf{A} - \sigma$ itself (flipping within $2\times 10^{-16}\lVert\mathbf{A}\rVert$ of $\lambda_{\min}$ in Float64, $10^{-8}$ to $10^{-7}$ in Float32); a sparse factorization with inertia is untested, and its precision as $\mathrm{cond}(\mathbf{L})$ grows (like the square of the pixels per wavelength) is open.
It needs a sparse Hermitian indefinite factorization that reports a true inertia (§9's survey of engines: faer's sparse $\mathbf{L}\mathbf{B}\mathbf{L}^{\intercal}$ does not pivot across supernodes, PARDISO and cuDSS perturb pivots; the multifrontal engine of §5 and MUMPS on the real form are the candidates).

**Sparsifying $`\mathbf{G}_{0}`$ and the boundary.**
A congruence $\mathrm{blockdiag}(\mathbf{G}^{\sharp}, \mathbf{I})$ with a sparse local $\mathbf{G}^{\sharp}$ (a sparsifier in Ying's sense) turns every Green block into a local one, and a Bunch–Kaufman factorization of the result at $\sigma_{F}$ then clusters $`\mathbf{N}_{\sigma}`$ at $\pm 1$ plus rank $r$ (2 of $2n_{\Omega}$ eigenvalues off $\pm 1$ in all 14 instances, about 6 products per run).
On a bounded $\Omega$ no local $\mathbf{G}^{\sharp}$ inverts $`\mathbf{G}_{0}`$, and the closure at the boundary decides the cost: a Dirichlet closure is singular at the interior resonances of $\Omega$ ($\mathrm{cond}(\mathbf{G}^{\sharp})$ from 94 to $6\times 10^{16}$ approaching one), while a first-order absorbing closure has no real resonances ($\mathop{\mathrm{cond}}\approx 44$) and cut the Lanczos steps from 21–46 to 7–15.
Holes in $\Omega$ make $`\mathbf{G}_{0}`$ itself singular at their resonances; the augmented system is unaffected.
Counting through the sparsified matrix squares $\mathrm{cond}(\mathbf{G}^{\sharp})$ and certifies nothing (its inertia differs from $\mathbf{A} - \sigma$'s by up to $2n_{\partial} + r$).

**Shift policies: do not over-tune the congruence.**
A congruence rebuilt at every shift, as §7 rebuilds its diagonal one, failed for the photonic Hessian: the spectral congruence flattens every eigenvalue below the shift to $-1$, so the shift creeps through the spectrum (39 outer iterations where plain Lanczos took 4), and a factorization at an indefinite shift is worse (106).
What worked is lazy refactorization: one factorization of the whole $\mathbf{A} - \sigma_{F}$, accepted only when it certifies $\sigma_{F} \lt \lambda_{\min}$ ($i_{-} = i_{0} = 0$), placed about a tenth of the estimated gap below a converged estimate (on a cold start after one unpreconditioned run, at $\hat{\lambda} - 0.01\lVert\mathbf{A}\rVert$, doubling the margin while the count is positive), and refactored when it has degraded rather than when the estimate drifts (proposed trigger: the convergence ratio $1 - \theta_{2}/\theta_{\max}$ of the last run above 0.5 to 0.8).
It converged in all 320 cold starts of 12 instances, with one factorization in 12 of 12; the parameters (margin, step-down factor, floor of the gap estimate, drift threshold) would be explicit.
Subset sum keeps its diagonal congruence rebuilt at every shift, which no fixed or lazy placement beat from warm starts.

**A congruence without factorization.** Completing the square in the polarization block, $`\boldsymbol{\Gamma} = \mathbf{D}_{p} - \sigma_{F} + \mathbf{P}\mathbf{G}_{0}`$ gives an exact congruence that needs only solves with $\boldsymbol{\Gamma}$ (the operator of the polarization-formulation scattering solves), leaving $\mathrm{sign}$ plus a term second order in $`\mathbf{G}_{0}`$ while $`\lVert\tilde{\mathbf{D}}^{-1}\mathbf{P}\mathbf{G}_{0}\rVert \lt 1`$; eliminating $\boldsymbol{\rho}$ too left 13 eigenvalues of $\mathbf{N}$ off $\pm 1$ by more than 0.01 against 250 with the diagonal scaling (one wavelength a side). It needs $\sigma_{F}$ outside the multiplier diagonals' range and the solves exact to rounding.

**Integral equations and three dimensions.** With an integral-equation $`\mathbf{G}_{0}`$ a sparsifier is approximate: use it at a fixed shift with Euclidean Rayleigh–Ritz extraction (Arnoldi on $`\mathbf{F}\mathbf{F}^{\dagger}(\mathbf{A} - \sigma)`$), and the guard of the shift policy certifies nothing (the FDFD surrogate of the integral-equation toy had $\lambda_{\min} = -5\times 10^{-3}\lVert\mathbf{A}\rVert$ where $\mathbf{A}$ had $+8\times 10^{-5}\lVert\mathbf{A}\rVert$). In three dimensions, and for in-plane fields in two, the dyadic $`\mathbf{G}_{0}`$ has a non-compact part, which no pixel-diagonal scaling clusters; the augmented system with the Yee curl–curl operator handles it (untested).

**Open.** The precision of the augmented counts with a sparse factorization and graded multipliers; real densities, for which the realified form's $\mathbf{A}\succeq 0$ is sufficient but not necessary; the cost of the augmented factorization in three dimensions; the convergence-ratio trigger inside a dual loop; and the cost ratio of a factorization to a product, which decides between the policies above.

[Developer notes](../developer-notes.md) · previous: [11d. Rules in a Lagrangian, and measurements](11d-lagrangian.md)
