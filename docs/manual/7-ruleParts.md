[Quadratics manual](../manual.md) · previous: [6. The Lagrangian](6-lagrangian.md) · next: [8. Errors](8-errors.md)

## 7. Rule parts

A rule part is $`-\mathbf{x}_{b}^{\dagger}\mathbf{R}(\boldsymbol{\vartheta})\mathbf{x}_{b}`$ on one block $b$, in addition to the block's stored parts: a family of Hermitian operators, linear in a parameter $\boldsymbol{\vartheta}$, known only through its own code, such as the Green-function blocks of photonics.
The rule holds what does not change (an operator, its plans and buffers); the parameter holds what the multipliers move and lives in the quadratic, so that weighted sums and Lagrangians combine parameters, $`\lambda\mathbf{R}(\boldsymbol{\vartheta}_{1}) + \nu\mathbf{R}(\boldsymbol{\vartheta}_{2}) = \mathbf{R}(\lambda\boldsymbol{\vartheta}_{1} + \nu\boldsymbol{\vartheta}_{2})`$ (developer notes §11).

### 7.1 Rules and their parameters

A rule is one of three kinds, each with what it must implement:

- `OperatorRule`: $`\mathbf{R}(\boldsymbol{\vartheta}) = w\mathbf{R}_{0} + \mathrm{Diagonal}(\mathbf{d})`$ with $\boldsymbol{\vartheta}$ = `DiagonalParameter(w, d)` (`DiagonalParameter(d)` for $w = 1$); implement `applyOperator!(Y, rule, X)`, $`\mathbf{Y} = \mathbf{R}_{0}\mathbf{X}`$.
- `PortRule`: $`\mathbf{R}(\boldsymbol{\vartheta}) = \sum_{jl}\mathbf{L}_{j}^{\dagger}\mathrm{Diagonal}(\boldsymbol{\vartheta}_{jl})\mathbf{L}_{l}`$ over $r$ ports, $`\mathbf{L}_{1} = \mathbf{I}`$, with $\boldsymbol{\vartheta}$ = `PortParameter(blocks)`, `blocks[i, :, :]` the Hermitian $r\times r$ block of pixel $i$; implement `portCount(rule)`, `applyPort!(Y, rule, j, X)` and `applyPortAdjoint!(Y, rule, j, X)` for $j\geq 2$. This is the photonic form, $`\mathbf{L}_{2} = \mathbf{G}_{0}`$ with every material and multiplier dependence in $\boldsymbol{\vartheta}$.
- Any other `RulePart`: implement `applyRule!(Y, rule, ϑ, X)` and the parameter's protocol, `parameterSize`, `absorbsPorts`, `absorb!` and `combineParameters!` (a `RuleParameter`, with `copy` and `Adapt.adapt_structure`), and optionally `parameterArrays`; §7.4 has an example.
  Such a rule runs wherever the other two do: a quadratic copies its parameter as it is, and the norm estimates and the solvers' buffers take the quadratic's device and element type.

`applyRule!(Y, rule, ϑ, X)` applies any rule, $\mathbf{Y} = \mathbf{R}(\boldsymbol{\vartheta})\mathbf{X}$; `ruleNormBound(rule, ϑ)` bounds $\lVert\mathbf{R}(\boldsymbol{\vartheta})\rVert_{2}$ from the rule's bounds (`operatorNormBound`, `portNormBound`; estimated from products where it gives none, and for a parameter of your own unless the rule defines `ruleNormBound`: by a quadratic's operations on its device and in its element type, and called alone on the device of the parameter's arrays); `absorb!(ϑ, j, l, v)` adds $`\mathbf{L}_{j}^{\dagger}\mathrm{Diagonal}(\mathbf{v})\mathbf{L}_{l}`$ and its adjoint, `combineParameters!(dest, α, sources)` forms $`\sum_{t}\alpha_{t}\boldsymbol{\vartheta}_{t}`$, `parameterSize(ϑ)` is the number of pixels, `absorbsPorts(ϑ, ports)` whether the parameter can take an update on the ports of the sorted tuple `ports`, such as `(1,)` or `(1, 2)`, and `parameterArrays(ϑ)` its arrays, which say where it lives and what it brings to a quadratic's element type (empty by default for a parameter of your own).
Optional methods unlock more routes (the factorization behind a trait that is false by default):

- `rulePreconditioner(rule, ϑ, σ)`, a positive definite $\mathbf{M}\approx\lvert\mathbf{R}(\boldsymbol{\vartheta}) - \sigma\rvert$ given as any object with `ldiv!`; by default Jacobi's when the rule gives its diagonals (`operatorDiagonal` for an operator rule; `portDiagonal(rule, j)` for every port of a port rule, with `portColumnNorms(rule, j)` adding the terms of the port's own block where the rule gives them; for a Green function one probe at a central pixel gives both), and the identity otherwise;
- `ruleFactorization(rule, ϑ, σ)` with `hasRuleFactorization(rule) = true`: a factorization of $\mathbf{R}(\boldsymbol{\vartheta}) - \sigma$ with `ldiv!`, `ruleInertia` and `perturbedPivots` (and optionally `backwardError`), which brings exact solves and counts;
- `ruleWitnesses(rule, ϑ, count)`: candidate vectors for the bottom of $\mathbf{R}(\boldsymbol{\vartheta})$'s spectrum (plane waves at the extremes of a translation-invariant operator's symbol, say), from which `TwoPathDavidson` starts.

`DenseRule(R₀)` and `DensePortRule(L₂, …)` are the reference rules: dense matrices with the norms, factorizations and preconditioners, and for `DenseRule` the diagonals (`factorization = false` withholds the factorization; `preconditioner` chooses `:spectral`, `:diagonal` or `:identity`), for tests and small examples.

```julia
R₀ = [2.0 1.0 0.0; 1.0 2.0 1.0; 0.0 1.0 2.0]
rule = Quad.DenseRule(R₀)                     # the reference OperatorRule
ϑ = Quad.DiagonalParameter(0.5, ones(3))      # R(ϑ) = 0.5·R₀ + I
Quad.applyRule!(zeros(3), rule, ϑ, [1.0, 0.0, 0.0])   # [2.0, 0.5, 0.0]
Quad.ruleNormBound(rule, ϑ)                   # 0.5(2 + √2) + 1 = 2.707106781186547
G₀ = [0.0 0.2 0.0; 0.2 0.0 0.2; 0.0 0.2 0.0]  # a stand-in for a Green function
port = Quad.DensePortRule(G₀)                 # the ports I and G₀
blocks = zeros(3, 2, 2)
blocks[:, 1, 1] .= 2.0                        # 2|xᵢ|²
blocks[:, 1, 2] .= 0.5                        # + Re(conj(xᵢ)(G₀x)ᵢ)
blocks[:, 2, 1] .= 0.5
ϑp = Quad.PortParameter(blocks)               # R(ϑp) = 2I + G₀
Quad.applyRule!(zeros(3), port, ϑp, [1.0, 0.0, 0.0])  # [2.0, 0.2, 0.0]
Quad.parameterSize(ϑp), Quad.portCount(port)  # (3, 2)
```

- **!** The generic methods type only the rule, so a rule's own method, `rulePreconditioner(::MyRule, ϑ, σ)` with the other arguments untyped, is always the more specific one.
- **!** A `PortParameter`'s blocks are Hermitian per pixel: `blocks[i, j, l]` and `conj(blocks[i, l, j])` both hold the cross term, as in the example.
- **!** A parameter of your own keeps its element type, since the package cannot convert it: build it in the quadratic's (one in `Float64` rounds every update of a `Twice64` quadratic to `Float64`).
- **!** Declare a parameter's arrays (`Quad.parameterArrays(ϑ::MyParameter) = (ϑ.d,)`) when it may be all a quadratic holds, as in a family's representative of a constant and a rule term: such a quadratic otherwise says nothing of where it lives, and is not moved to a Lagrangian's device with the other families. Elsewhere the quadratic's other arrays say it.

### 7.2 Rule terms in a quadratic

`RuleTerm(block, rule, ϑ)` puts a rule on a block: `rules` in the constructor, one term or a vector of them, no two on one block, and the block is labelled `:rule`.
`RuleTerm(blocks, rule, ϑ)`, over a range of adjacent blocks of one size, puts a port rule on several *variable fields* at once (developer notes §11, "The rule over variable fields"): field $f$ on `blocks[f]`, each over the rule's pixels, its parameter a `PortParameter` of order $(m + 1)r$ per pixel for $m + 1$ fields and $r$ ports, port $j$ of field $f$ at index $(f - 1)r + j$, so that the term is $`-\sum_{fg}\mathbf{x}_{f}^{\dagger}\mathbf{R}_{fg}\mathbf{x}_{g}`$ with $`\mathbf{R}_{fg} = \sum_{jl}\mathbf{L}_{j}^{\dagger}\mathrm{Diag}(\boldsymbol{\vartheta}_{(f-1)r+j,(g-1)r+l})\mathbf{L}_{l}`$. So far its products and everything built on them take it (`ConjugateGradient`, `PreconditionedLanczos`, its default check); the direct methods and `TwoPathDavidson` throw `RuleUnsupportedError`.
In a sum (`weightedSum`, `place`, `embed`) terms whose blocks overlap meet in one rule over the blocks of them all, each parameter at its own fields' ports; a term's fields stay in order, and blocks of their size between them become fields of the rule that its parameter does not reach (a lifted copy between $\mathbf{x}$ and a second field, §7.5).
The parameter is copied and converted to the quadratic's element type; the rule is shared by `copy`, `weightedSum` and `place`.
Couplings attach to a rule's input as to any block, and to a port rule's outputs with `ports`: `PointwiseCoupling(k, l, rows, cols, ξ; ports = (1, 2))` couples coordinate $r_{i}$ of block $k$ to $`(\mathbf{L}_{2}\mathbf{x}_{l})_{c_{i}}`$, as a density couples to its field $`\mathbf{G}_{0}\mathbf{p}`$.
`evaluate`, `pair`, `hPair`, `hMul`, `applyA`, `normBound`, `weightedSum` and `place` take the rule parts through their products; `traceInner` throws `RuleUnsupportedError`, since a rule gives products, not entries.

```julia
coupling = Quad.PointwiseCoupling(2, 1, [1, 2], [1, 2], [0.3, 0.3];
                                  ports = (1, 2))  # yᵢ ↔ (G₀x)ᵢ
qp = Quad.Quadratic(5; b = ones(5), D = [0.0, 0.0, 0.0, 1.0, 1.0],
                    blockSizes = [3, 2], couplings = coupling,
                    rules = Quad.RuleTerm(1, port, ϑp))
qp.labels                                     # [:rule :matrix; :matrix :matrix]
Quad.evaluate(qp, ones(5))                    # 10 − 6 − 0.8 − 2 − 0.36 ≈ 0.84
Ap = Matrix(Quad.applyA(qp, Matrix(1.0I, 5, 5)))   # the dense A, by products
Quad.evaluate(qp, ones(5)) ≈ 10 - sum(Ap)     # true
```

- **!** Terms that a sum puts on one block must share their rule, whose parameters then combine: the same object, or rules equal by `==`. The reference rules compare their matrices, so that terms moved to a device one by one still combine; build the terms of a rule of your own with one object, or define `==` for it.
- **!** For the direct and Davidson methods, no coupling may join two rule blocks, and each component of the couplings among the other blocks may touch at most one pixel of one rule, through ports its parameter absorbs; a `RuleCouplingError` names what does not compose (products, pairings and sums work regardless; developer notes §11).

### 7.3 Solves and checks with rule parts

- `solve(q)` with `DirectSolve` eliminates the other blocks exactly into the rule's parameter and solves the rule block with its factorization when it has one: exact solves, and exact eigenvalue counts for the status and `negativeCount`.
  A rule without a factorization is solved instead by MINRES preconditioned with its `rulePreconditioner`, to `ruleTolerance` ($\sqrt{\varepsilon}$) within `ruleIterations` (1000), inside up to `ruleRefinementSteps` (10) steps of refinement on the true residual; such a solve has no counts (`negativeCount === nothing`).
- `definiteCheck(q)` with `DirectEigen`, and `InertiaCount`, need the rules' factorizations (a `RuleUnsupportedError` names the route that works otherwise), so `definiteCheck(q)`'s default follows the structure: `DirectEigen` where every rule has a factorization (or there are none), and `CertifiedDavidson` where a rule is known only by its products (below), or where a mixed quadratic's rule factors proper parameters only and the counts cannot keep its parameter proper (§7.6); a rule over variable fields takes `PreconditionedLanczos` first (§7.2), and so does a quadratic held to equalities beside rule parts (§2.8). `solve(q)`'s default stays `DirectSolve`, but for that last case, which takes `ConjugateGradient`.
  `TwoPathDavidson(T; tolerance, maxIterations, blockSize, basisSize, restartSize, paths, couplingCorrection, newtonTolerance, newtonSteps, deflatedNewtonSteps, packageTolerance, poleMargin, ownWeight, marginResolution, smallDiagonal, smallPivot, coreTolerance, pointwise, complexSpan)` needs only the rules' products and preconditioners: generalized Davidson on the rule blocks, with the other blocks eliminated exactly, its directions from the rule's preconditioner at its reduced parameter (`:reduced`, the default), at its own (`:blockwise`) or both (`:both`, about 1.6 times the solves on the photonic toy, developer notes §11).
  Its bracket is $(-\infty, \lambda)$: from products it certifies a negative eigenvalue, never definiteness (only where its root search does not converge does it continue as `PreconditionedLanczos` from its best vector, and the result, its bracket and a slot's label with it, is then that check's). It needs rule parts (an `ArgumentError` otherwise).
  On a mixed quadratic whose rule blocks are all complex (§7.6) its basis takes complex combinations, `complexSpan = true`: each new column's multiple by $i$ joins the space at no rule product and is not stored, its products derived from the column's, so that the space doubles where the products and the stored columns do not (on the photonic toy up to 22% fewer products, and in one run of 24 one more; developer notes §11, "J without copies"). `basisSize` counts the space's real dimensions there, twice the columns stored; `false` keeps the real span.
  The options after `couplingCorrection` steer the search for the Rayleigh functional's root near the other blocks' spectrum (developer notes §11): `newtonSteps` (200) and `deflatedNewtonSteps` (100) cap its steps, and `packageTolerance` ($10^{-8}$) and `poleMargin` ($10^{-6}$) set the lower bound on the other blocks' $\lambda_{\min}$ that Newton starts from; `poleMargin` also sets the window within which the other blocks' lowest eigenvalues count as a cluster (equal blocks, a symmetry) and are deflated together, where the root sits at their pole.
  When the vector it converges to lives on the other blocks alone (the weight of its rule rows at most `ownWeight`, by default the tolerance), its residual says nothing about the rule blocks, and the method verifies them before it stops: it iterates on the rule side until the lowest eigenpair there, at the shift $\lambda$, is resolved above zero (its residual at most `marginResolution`, a tenth, of its eigenvalue through a few expansions, or at most the tolerance), or finds the lower eigenvalue. `details` then holds `verificationSteps`, `ruleMargin`, about how far above $\lambda$ the rule side's lowest eigenvalue lies, and `ruleVector`, that eigenvalue's vector: at the next point of a dual loop, `warmStart = [w ruleVector]` from the last check (`w` its eigenvector) starts the verification near the rule side's bottom, where the eigenvector alone starts it cold, and a Lagrangian's slot makes that start from the two when the program hands them to its check (`lastWall`, `ruleVector`; §6.3; developer notes §11). A negative `ownWeight` turns the verification off, and `marginResolution = 0` carries it to the tolerance.
- `ShiftInvertDavidson(T; tolerance, innerIterations, startMethod, …)`, experimental (kept until its use case, the factored regime on a real problem, decides; developer notes §11), is Davidson on full vectors whose new direction solves $(\mathbf{A} - \sigma)\mathbf{t} = \mathbf{r}$ for the Ritz residual at a shift below the estimate, through `DirectSolve`'s elimination: the other blocks eliminated exactly into the rule's reduced parameter, and the rule block solved by `innerIterations` (2) of MINRES with `rulePreconditioner` there (the preconditioner of `TwoPathDavidson`'s `:reduced` path), or exactly by the rule's factorization.
  By default `TwoPathDavidson` at $10^{-6}$ finds the neighbourhood first (`startMethod`; `nothing` starts cold), and one or two shifts lock in.
  With a factorization of every rule (or without rule parts, the exact shift-and-invert of `DirectEigen`'s systems; on a mixed quadratic, one of a rule's complex form only within `ruleSchurLimit`, §7.6) each shift counts, and the bracket is certified from the eigenvector, as `DirectEigen`'s below, with rule parts and without; where no count finds the least eigenvalue alone, a closing count at $\lambda - \delta$ gives the lower end. On the photonic toy this took two factorizations where `DirectEigen` took 4 to 25 (developer notes §11).
  Without one it certifies nothing below, as `TwoPathDavidson`, and costs about 1.2 times its sparse solves on the photonic toy (cold, 1.5 to 2 times, and a cold start can converge to a higher eigenvalue).
  `details` holds its shifts, factorizations, counts and MINRES iterations, its start's `ruleVector` where the start verified the rule side, how the bracket closed (`enclosure`), and held to equalities `equalityError`; `products` counts the rule products inside MINRES too.
  Held to equalities (§2.8) it checks $\mathbf{A}$ on the directions of $\mathcal{S}$. Given the wall's span (`wall`, §3.3) it starts from the span's least Ritz vector beside its warm start, at the span's $K$ products, and eliminates nothing: its certificate needs no count next to $\lambda_{\min}$.
- Both Davidson methods start from `warmStart` when given (`ShiftInvertDavidson` through its `startMethod`, or itself with `startMethod = nothing`): from the eigenvector of a nearby quadratic they start near the answer. On a Lagrangian's slot `definiteCheck!` makes their start from the last wall direction the program hands it (`lastWall`), and the verification's vector beside it where the last check made one (`ruleVector`, §6.3); on the photonic toy the wall direction took 0.55 to 0.94 of the cold start's solves (developer notes §11).
- **!** What certifies beside rule parts that factor. A count (`InertiaCount`, the status and `negativeCount` of a solve) holds for the error that each rule's factorization reports, its `backwardError`, or where it reports none for an estimate of it from one product: within that error of an eigenvalue a count is not certain, and the result says so (`:singular`, `negativeCount` `nothing`). `DirectEigen` and `ShiftInvertDavidson` report the Rayleigh quotient of `w` as `λ`, and bracket $\lambda_{\min}$ from `w`'s residual and one certified count, taken where exactly one eigenvalue lies below it: a few roundings wide where the rule's products can be had in twice the working precision (the reference rules'), and otherwise by the rounding of the rule's products, about $16(n + 10)\varepsilon\lVert\mathbf{R}\rVert$, which for a user's rule is wider than `tolerance`. Where the two least eigenvalues are closer than a count resolves, the lower end is a shift below which a certified count finds none. Where no certified count finds none, no certificate stands behind the lower end: `DirectEigen` then reports minus its bound on $\lVert\mathbf{A}\rVert$, which is rigorous where every rule gives `operatorNormBound` and an estimate otherwise, and `ShiftInvertDavidson` $-\infty$. `details.enclosure.lower` says which it was: `:enclosed`, `:counted`, `:bound` or `:none`. `ShiftInvertDavidson` closes so without rule parts too, where its shifts are `DirectEigen`'s bordered systems: the bracket is read from its vector on the quadratic as stored, in twice the working precision, with one certified count in the gap above $\lambda_{\min}$ and none next to it, and where no count finds the least eigenvalue alone (a cluster) counts below $\lambda$ close it, as they did before. `DirectEigen`'s `negativeCount` is 0 where the bracket lies at or above zero, and otherwise the certified count at zero, or `nothing`. On a device the bracket is formed on the host, so the rule must move there by `adapt` (developer notes §6, "A count beside rule parts").
- **!** `ShiftInvertDavidson` extracts by Rayleigh–Ritz on products, which round at $\varepsilon\lVert\mathbf{A}\rVert$: on graded subset-sum Lagrangians, whose $\lVert\mathbf{A}\rVert$ dwarfs the gaps at the bottom, it cannot resolve $\lambda_{\min}$ however exact its solves, and ends at `maxIterations` with only its counted bracket; `DirectEigen` is the method there (developer notes §11).
- `CertifiedDavidson(T; search = TwoPathDavidson(T), certificate = SplitLanczos(T))`, or `CertifiedDavidson(search, certificate)`, is that default: the check certified both ways from products, in two stages. `search` runs first, and a $\lambda\leq 0$ it finds stands (a Rayleigh quotient: a negative one certifies a negative eigenvalue); otherwise `certificate`, from its own start, bounds $\lambda_{\min}$ below. The result takes the lower of the stages' $\lambda$ with its vector, the better lower end, both stages' `iterations` and `products`, and in `details` the search's own (its `ruleVector`, a slot's start), `searchProducts`, the certificate's result (`certificate`, `nothing` where the search's $\lambda$ stood) and its `split`. A Lagrangian whose rules give only products takes it as its default `eigenMethod` (§7.5; developer notes §11, "Defaults by structure").
- `ConjugateGradient` and `PreconditionedLanczos` work as without rules: conjugate gradients precondition each rule block with its `rulePreconditioner` (at the block's parameter, its rows of $\mathbf{D}$ absorbed), and Lanczos scales the rule rows of its congruence by a constant, $1/\sqrt{\lVert\mathbf{R}\rVert}$ (developer notes §11). `SplitLanczos` runs on them too, and `CarriedSplit` where the rules bound their norms (`hasNormBound`).

```julia
rp = Quad.solve(qp)
rp.status, rp.negativeCount                   # (:converged, 0)
rp.x ≈ Ap \ ones(5)                           # true
Quad.definiteCheck(qp).λ ≈ eigmin(Symmetric(Ap))   # true
productsOnly = Quad.Quadratic(5; b = ones(5), D = [0.0, 0.0, 0.0, 1.0, 1.0],
                              blockSizes = [3, 2], couplings = coupling,
                              rules = Quad.RuleTerm(1, Quad.DensePortRule(
                                  G₀; factorization = false), ϑp))
rs = Quad.solve(productsOnly)
rs.x ≈ rp.x, rs.negativeCount                 # (true, nothing)
dp = Quad.definiteCheck(productsOnly; method = Quad.TwoPathDavidson())
dp.λ ≈ eigmin(Symmetric(Ap)), dp.bracket[1]   # (true, -Inf)
si = Quad.definiteCheck(productsOnly; method = Quad.ShiftInvertDavidson())
si.λ ≈ eigmin(Symmetric(Ap)), si.bracket[1]   # (true, -Inf)
sf = Quad.definiteCheck(qp; method = Quad.ShiftInvertDavidson())
sf.λ ≈ eigmin(Symmetric(Ap)), isfinite(sf.bracket[1])   # (true, true): counted
dc = Quad.definiteCheck(productsOnly)         # CertifiedDavidson, by structure
dc.λ ≈ eigmin(Symmetric(Ap)), dc.bracket[1] > 0   # (true, true)
try Quad.definiteCheck(productsOnly; method = Quad.DirectEigen()) catch err; err isa Quad.RuleUnsupportedError end   # true
```

- **!** The direct methods take a rule block by its factorization once the other blocks are eliminated into its parameter, so a rule block that is exactly singular at zero there breaks `DirectSolve` down, which it reports as `:singular` with no solution, though $\mathbf{A}$ itself need not be singular (a zero rule block that only a factor group couples to the rest, say). The counts are not affected: `DirectEigen` and `InertiaCount` step past a shift at which a rule block is singular (developer notes §11).

### 7.4 Writing a rule: `checkRule`

A new rule is a subtype and its products; `checkRule(rule, ϑ; σ)` then checks it against references built from its own products and returns a `RuleReport`, printed as a table: Hermitian products, linearity in $\boldsymbol{\vartheta}$, the updates `absorb!` makes, the ports' adjoints, the preconditioner (Hermitian, positive definite, a fixed linear map), the norm bound, the factorization's residual and inertia, and the rule in a small coupled quadratic, solved, counted and checked by the methods above against the dense quadratic.
A complex rule is also checked as a mixed quadratic takes it (§7.6): realified at an improper parameter, against its dense realification, with its improper factorization and preconditioner where it has them, and beside a real block coupled to its ports in a small mixed quadratic.
Run it on every new rule, on the device it will run on, before the rule enters a quadratic.
Each optional method then opens more: a preconditioner speeds MINRES and `TwoPathDavidson`, and a factorization (a sparse direct solver's, through `ldiv!`) brings exact solves, counts and `DirectEigen`.

```julia
# The 1D Laplacian tridiag(−1, 2, −1), matrix-free, by broadcasts alone (so
# that it runs on a GPU too).
struct Laplacian1D <: Quad.OperatorRule end
function Quad.applyOperator!(Y, ::Laplacian1D, X)
    n = size(X, 1)
    Y .= 2 .* X
    view(Y, 2:n, :) .-= view(X, 1:n-1, :)
    view(Y, 1:n-1, :) .-= view(X, 2:n, :)
    return Y
end
Quad.operatorNormBound(::Laplacian1D) = 4.0   # optional: ‖R₀‖₂ ≤ 4
# Optional: Jacobi's preconditioner |2w + d − σ|, floored, as a Diagonal.
Quad.rulePreconditioner(::Laplacian1D, ϑ, σ) =
    Diagonal(max.(abs.(2 .* ϑ.weight .+ ϑ.d .- σ), 1e-12))
ϑl = Quad.DiagonalParameter(1.0, fill(0.5, 8))     # R = R₀ + 0.5I
report = Quad.checkRule(Laplacian1D(), ϑl)
report.passed                                 # true
lap = Quad.Quadratic(10; b = ones(10), D = [zeros(8); 1.0; 1.0],
                     blockSizes = [8, 2],
                     rules = Quad.RuleTerm(1, Laplacian1D(), ϑl),
                     couplings = Quad.PointwiseCoupling(2, 1, [1, 2], [1, 8],
                                                        [0.2, 0.2]))
Quad.solve(lap).status                        # :converged (by MINRES)
Quad.definiteCheck(lap; method = Quad.TwoPathDavidson()).λ   # 0.6148416450840681
# (2 − 2cos(π/9) + 0.5 = 0.6206 for the rule block alone)
```

- **!** A rule's products must be written for matrices `X` of any number of columns (the methods multiply blocks), and with broadcasts and products only if the rule is to run on a GPU.
- **!** Without `operatorNormBound` (or `portNormBound`) the norm is an estimate from products (fifteen Lanczos steps): a scale for tolerances, not a bound, so the certificates that need a trusted norm are not available.

A rule whose parameter fits neither built-in kind brings a parameter of its own (§7.1), such as $`\mathbf{R}(\boldsymbol{\vartheta}) = \sum_{k}\theta_{k}\mathbf{R}_{k} + \mathrm{Diagonal}(\mathbf{d})`$ for fixed Hermitian $`\mathbf{R}_{1}, \dots, \mathbf{R}_{K}`$, whose parameter $(\boldsymbol{\theta}, \mathbf{d})$ absorbs the eliminations' updates on port 1 into $\mathbf{d}$.
It runs through every operation and method above; `ruleNormBound` of its own, as for an operator rule's `operatorNormBound`, makes its norm a bound rather than an estimate.

```julia
# R(ϑ) = Σₖ θₖRₖ + Diagonal(d): a parameter of its own, ϑ = (θ, d).
import Adapt
struct MixRule{TM} <: Quad.RulePart
    operators::Vector{TM}
end
struct MixParameter{TD} <: Quad.RuleParameter
    θ::Vector{Float64}                        # one weight per operator
    d::TD                                     # on the rule's device
end
function Quad.applyRule!(Y, rule::MixRule, ϑ, X)
    Y .= ϑ.d .* X
    for (θₖ, Rₖ) in zip(ϑ.θ, rule.operators)
        Quad.multiply!(Y, Rₖ, X, θₖ, true)    # Y += θₖRₖX
    end
    return Y
end
Quad.parameterSize(ϑ::MixParameter) = length(ϑ.d)
Quad.absorbsPorts(ϑ::MixParameter, ports) = ports == (1,)
Quad.absorb!(ϑ::MixParameter, j, l, v) = (ϑ.d .+= real.(v); ϑ)
function Quad.combineParameters!(dest::MixParameter, α, sources)
    θ = sum(α[t] .* sources[t].θ for t in eachindex(sources))
    d = sum(α[t] .* sources[t].d for t in eachindex(sources))
    dest.θ .= θ                               # dest may be a source: the
    dest.d .= d                               # sums are read before
    return dest
end
Base.copy(ϑ::MixParameter) = MixParameter(copy(ϑ.θ), copy(ϑ.d))
Adapt.adapt_structure(to, ϑ::MixParameter) =
    MixParameter(ϑ.θ, Adapt.adapt(to, ϑ.d))
Quad.parameterArrays(ϑ::MixParameter) = (ϑ.d,)   # optional: where it lives
laplacian = Matrix(SymTridiagonal(fill(2.0, 8), fill(-1.0, 7)))
mix = MixRule([laplacian, fill(1 / 8, 8, 8)])
ϑx = MixParameter([1.0, -0.5], fill(0.5, 8))  # R = L − P/2 + I/2, P = 11ᵀ/8
Quad.checkRule(mix, ϑx; ϑ₂ = MixParameter([0.3, 2.0], ones(8))).passed  # true
qx = Quad.Quadratic(10; b = ones(10), D = [zeros(8); 1.0; 1.0],
                    blockSizes = [8, 2], rules = Quad.RuleTerm(1, mix, ϑx),
                    couplings = Quad.PointwiseCoupling(2, 1, [1, 2], [1, 8],
                                                       [0.2, 0.2]))
Ax = Matrix(Quad.applyA(qx, Matrix(1.0I, 10, 10)))
Quad.solve(qx).x ≈ Ax \ ones(10)              # true (by MINRES)
Quad.definiteCheck(qx; method = Quad.TwoPathDavidson()).λ ≈
    eigmin(Symmetric(Ax))                     # true
```

- **!** `checkRule` checks linearity in $\boldsymbol{\vartheta}$ only with a second parameter `ϑ₂` of the same kind (it draws one for the built-in kinds), and runs on the device of `like` (an array there) when given, else on that of the parameter's arrays, else on the host.

### 7.5 Rules in a Lagrangian

A family whose representative carries a rule term needs nothing new: its `update!` writes the parameter, its `combine!` combines parameters with `combineParameters!` (which reads its sources before writing, so `T === Q` is safe), and every term on one block, the objective's included, shares the block's rule.
With rule parts a slot's solve of a caller's columns, the Hessian's among them (`solve!(Z, L, k, G)`, §6.3), by a direct method is `solve!(Z, q, G)` on its quadratic, with a setup of its own (conjugate gradients go through the caller's `setup` as they do without rules), and a Lagrangian whose rules give only products needs an `eigenMethod` that works from products, since `DirectEigen` refuses them, on a solved slot as on an assembled one: its default is then `CertifiedDavidson(T)` (§7.3), which labels a slot `:violated` by a negative eigenvalue and `:verified` where its certificate bounds $\lambda_{\min}$ above zero, with a certified dual, as `definiteCheck(q)` chooses by the same rule (with rules of both kinds across the families, too). `TwoPathDavidson()` alone labels a slot `:violated` when it finds a negative eigenvalue and otherwise leaves it `:unverified`, its positive $\lambda$ certifying nothing (but for a run that hands over to Lanczos, §7.3), while `SplitLanczos()` and `PreconditionedLanczos()` bound $\lambda_{\min}$ below from products and label a definite slot `:verified`, with a certified dual.

```julia
ϑ₀ = zeros(3, 2, 2)                           # qᵢ = c₀ᵢ − Re(conj(xᵢ)(G₀x)ᵢ)
ϑ₀[:, 1, 2] .= 0.5
ϑ₀[:, 2, 1] .= 0.5
c₀ = fill(0.1, 3)
representative = Quad.Quadratic(3; c = sum(c₀), rules = Quad.RuleTerm(
    1, port, Quad.PortParameter(ϑ₀)))         # the rule of the objective
localUpdate!(R, r) = (R.c = sum(r .* c₀); only(R.rules).ϑ.blocks .= r .* ϑ₀; R)
function localCombine!(T, λ, R, ν, Q)
    T.c = λ * R.c + ν * Q.c
    Quad.combineParameters!(only(T.rules).ϑ, [λ, ν],
                            [only(R.rules).ϑ, only(Q.rules).ϑ])
    return T
end
function localErrors!(E, x, Y)
    E[:, 1] .= c₀ .- real.(conj.(x) .* (G₀ * x))
    E[:, 2:end] .= .-real.(conj.(Y) .* (G₀ * Y))
    return E
end
energy = Quad.ConstraintFamily(representative, localUpdate!, localCombine!,
                               localErrors!; count = 3, label = :equality,
                               into = [1])
Lr = Quad.Lagrangian(qp, energy; multipliers = [0.2])
Quad.assemble!(Lr, 1)
Quad.solve!(Lr, 1)
Quad.definiteCheck!(Lr, 1); Quad.definiteness(Lr, 1)    # :verified
Quad.certificates(Lr, 1).certified            # true
Gr = Quad.hessianColumns!(zeros(5, 1), Lr, 1) # the one active λ's column
Zr = zeros(5, 1)
Quad.solve!(Zr, Lr, 1, Gr).status             # :converged
2 * (Gr' * Zr)[1, 1] > 0                      # true: the Hessian's entry
```

`RuleFamily` (§6.1) is this family built in, with closed forms for its pairings, their derivatives and its gradient norms, and its lifted copies (`LiftedFamily`, §6.1) put the rule between a lift's fields: a slot's quadratic then holds one rule over $\mathbf{x}$'s block and every field's (§7.2), which only the methods of products take so far, `solveMethod = ConjugateGradient(T)` with `PreconditionedLanczos(T)` the default check.

```julia
energy′ = Quad.RuleFamily(port, ϑ₀; c = c₀, label = :equality, into = [1])
energy′ isa Quad.RuleFamily                   # true: `energy`, built in
Lb = Quad.Lagrangian(qp, energy′; multipliers = [0.2])
Quad.assemble!(Lb, 1); Quad.solve!(Lb, 1)
Quad.moments(Lb, 1)[1] ≈ Quad.moments(Lr, 1)[1]   # true: Lr's point
w = [1.0, 0.0, 0.5]                           # a lift along w: y = x(wᵀx)
copies = Quad.LiftedFamily(energy′, nothing, w)   # (wᵀx)·qᵢ(x) = 0
only(copies.representative.rules).blocks      # 1:2, x's block and y's
xl = [1.0, 0.0, 1.0]                          # wᵀxl = 1.5, qᵢ(xl) = 0.1
E = zeros(3, 1)
copies.errors!(E, [xl; 1.5xl], zeros(6, 0)); E    # 1.5·0.1 each
qy = Quad.Quadratic(6; b = ones(6), D = fill(2.0, 6), blockSizes = [3, 3],
                    rules = Quad.RuleTerm(1, port, ϑp))   # on [x; y]
Ly = Quad.Lagrangian(qy, [energy′, copies]; multipliers = [0.2, 0.05],
                     solveMethod = Quad.ConjugateGradient())
Quad.assemble!(Ly, 1)
only(Quad.quadratic(Ly, 1).rules).blocks      # 1:2: one rule over x and y
first(Quad.solve!(Ly, 1)).status              # :converged
Quad.definiteCheck!(Ly, 1); Quad.definiteness(Ly, 1)    # :verified
```

In a dual loop a program keeps the last point's eigenvector, and the verification's vector with it where the last check verified the rule side, and hands them to the next point's check, which makes its start from them (`lastWall` and `ruleVector`, `warmStart = :auto`, §6.3); `warmStart = nothing` starts the method cold, and a vector of your own starts it there.

```julia
davidson = Quad.TwoPathDavidson()
lastCheck = Quad.definiteCheck!(Lr, 1; method = davidson)
wLast = copy(lastCheck.w)                     # the slot's own array: a copy
vLast = get(lastCheck.details, :ruleVector, nothing)    # or none
Quad.setMultipliers!(Lr, 1, [0.21, 0.0])      # the next point, nearby
Quad.assemble!(Lr, 1)
warm = Quad.definiteCheck!(Lr, 1; method = davidson, lastWall = wLast,
                           ruleVector = vLast)    # from the last point
cold = Quad.definiteCheck!(Lr, 1; method = davidson, warmStart = nothing)
warm.λ ≈ cold.λ, warm.products <= cold.products  # (true, true): no more
```

- **!** A family's three functions see the family's own blocks: `update!(R, r)` writes the representative from the vector `r`, `combine!(T, λ, R, ν, Q)` writes $\lambda R + \nu Q$ into `T` within the structure, and `errors!(E, x, Y)` writes the point errors of the underlying constraints at `x` and the fields `Y` (column $k + 1$ for field $k$), the entrywise version of `pair`.

### 7.6 Rules on mixed layouts: `ImproperParameter`, `hasImproperFactorization`

A mixed quadratic (§4.6) takes rule terms as any other: a complex rule on a complex block, a real rule on a block of either field, and on a complex block the parameter stored in `Complex{T}` (a real rule there takes complex parameters, as the eliminations of complex couplings into its ports make them).
Couplings attach to a complex rule's ports from blocks of either field, as a real density $\boldsymbol{\rho}$ couples to its field's $`\mathbf{G}_{0}\mathbf{p}`$; products, pairings, sums and placement act on the rule's complex coordinates, and the solvers and checks run on the realification, where the rule acts on its block's interleaved rows (developer notes §11).

Eliminating a real coordinate into a complex rule leaves what no complex-linear operator holds: $`(\mathrm{Re}\,\bar{z}a)^{2} = \tfrac{1}{2}\lvert a\rvert^{2}\lvert z\rvert^{2} + \tfrac{1}{2}\mathrm{Re}(\bar{a}^{2}z^{2})`$.
The rule block's operator is then real-linear, $`\mathbf{x}\mapsto\mathbf{R}(\boldsymbol{\vartheta})\mathbf{x} + \sum_{jl}\mathbf{L}_{j}^{\dagger}(\overline{\mathbf{K}_{jl}}\circ\overline{\mathbf{L}_{l}\mathbf{x}})`$, the form $`\mathbf{x}^{\dagger}\mathbf{R}(\boldsymbol{\vartheta})\mathbf{x} + \mathrm{Re}\sum_{ijl}(\mathbf{L}_{j}\mathbf{x})_{i}K_{ijl}(\mathbf{L}_{l}\mathbf{x})_{i}`$, with an *improper part* $\mathbf{K}$, $m\times r\times r$ and symmetric at each pixel.
`ImproperParameter(ϑ, K)` is such a parameter, with the fields `proper` and `K` (`ImproperParameter(ϑ)` has none), and a rule term on a complex block of a mixed quadratic may hold one from the start, for a form of real-valued data: $`\lvert\mathrm{Re}\,p_{i}\rvert^{2}`$ is $`\Theta_{i11} = K_{i11} = \tfrac{1}{2}`$.
Where the eliminations are proper, complex coordinates whose two rows pivot as a pair, $\mathbf{K}$ stays exactly zero.
What the direct methods do with the rule block then follows what the rule provides:

- a factorization of the improper form too, `hasImproperFactorization(rule) = true`, its `ruleFactorization(rule, ϑ::ImproperParameter, σ)` solving the realified system for complex vectors and counting in real dimensions (as FDFD's system can, realified; the reference rules do): every method, exact solves and counts included;
- a factorization of the complex form only: exact solves and counts (doubled) where the reduced parameter is proper; where real coordinates would make it improper (or complex ones whose two rows do not pivot as a pair), the direct methods keep their rows out of the eliminations, in their dense bordered system, so that the rule still factors as a complex one, up to `ruleSchurLimit` of them (2048 by default, an option of `DirectSolve`, `DirectEigen`, `InertiaCount` and `ShiftInvertDavidson`; developer notes §11, "Counts at an improper reduced parameter"); beyond it, or where the rule's own parameter or its block's diagonal is improper, MINRES in its place, the counting methods refuse with a `RuleUnsupportedError` naming the limit and the methods that work, and the default check is `CertifiedDavidson`;
- products only, as a volume integral's operator: MINRES with the rule's preconditioner, and the checks from products (§7.3).

MINRES preconditions the rule's block at the improper parameter itself where `hasImproperPreconditioner(rule)` (`false` by default, apart from `hasImproperFactorization`; the reference rules' is `true`) says that `rulePreconditioner(rule, ϑ::ImproperParameter, σ)` takes one, and at `ϑ.proper` otherwise, which ignores $\mathbf{K}$: a strong preconditioner of your own may then take many more iterations near the wall (developer notes §11), so give it a method for an `ImproperParameter` and set the trait. `checkRule` runs a complex rule through all of this (§7.4), and fails one whose trait is set without such a method (`:improperPreconditioner`: the package's identity in its place).

```julia
Gc = [0.0 0.2im 0.0; 0.2im 0.0 0.2im; 0.0 0.2im 0.0]   # complex symmetric
field = Quad.DensePortRule(Gc)                # factors improper parameters
θ = zeros(ComplexF64, 3, 2, 2)
θ[:, 1, 1] .= 2.0                             # 2|pᵢ|²
θ[:, 2, 2] .= 0.5                             # + ½|(Gc p)ᵢ|²
density = Quad.PointwiseCoupling(1, 2, 1:3, 1:3, fill(0.3 + 0.1im, 3);
                                 ports = (2, 1))   # (Gc p)ᵢ ↔ ρᵢ
photonic(rule, ϑ) = Quad.Quadratic(9; b = ones(9), D = [0, 0, 0, 1, 1, 1.0],
                                   blockSizes = [3, 3],
                                   fields = [:complex, :real],
                                   couplings = density,
                                   rules = Quad.RuleTerm(1, rule, ϑ))
qf = photonic(field, Quad.PortParameter(θ))
qf.n, Quad.hasImproperFactorization(field)    # (9, true): 6 rows for p
Af = Matrix(Quad.applyA(qf, Matrix(1.0I, 9, 9)))   # the realified A
Quad.solve(qf).x ≈ Af \ ones(9)               # true: factored
Quad.definiteCheck(qf).λ ≈ eigmin(Symmetric(Af))   # true: counted
vie = Quad.DensePortRule(Gc; factorization = false)   # products only
Quad.hasImproperPreconditioner(vie)           # true: MINRES sees K
qv = photonic(vie, Quad.PortParameter(θ))
rv = Quad.solve(qv)
rv.x ≈ Af \ ones(9), rv.negativeCount         # (true, nothing): MINRES
Quad.definiteCheck(qv).λ ≈ eigmin(Symmetric(Af))   # true: CertifiedDavidson
K = zeros(ComplexF64, 3, 2, 2)
K[:, 1, 1] .= 1.0                             # + Re(pᵢ²): 3Re(pᵢ)² + Im(pᵢ)²
qk = photonic(field, Quad.ImproperParameter(Quad.PortParameter(θ), K))
Ak = Matrix(Quad.applyA(qk, Matrix(1.0I, 9, 9)))
diag(Ak - Af)                                 # [1, -1, 1, -1, 1, -1, 0, 0, 0]
```

- **!** An improper part belongs to a complex block of a mixed quadratic: a pure complex quadratic's operators are complex-linear, and refuse one.
- **!** A rule of your own that factors only its complex form leaves `hasImproperFactorization` false: a mixed quadratic then keeps the real coordinates coupled to it in the direct methods' dense bordered system, an order each, and beyond `ruleSchurLimit` of them solves its block by MINRES while the counting methods refuse; give the improper factorization (FDFD's realified augmented system) for counts at any size.

[Quadratics manual](../manual.md) · previous: [6. The Lagrangian](6-lagrangian.md) · next: [8. Errors](8-errors.md)
