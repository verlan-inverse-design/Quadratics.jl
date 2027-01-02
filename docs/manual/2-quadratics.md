[Quadratics manual](../manual.md) · previous: [1. Getting started](1-gettingStarted.md) · next: [3. Solves and definiteness checks](3-solves.md)

## 2. Quadratics

### 2.1 Building a quadratic: `Quadratic`, `LowRank`, `OffsetDiagonal`, `ComplexQuadratic`

`Quadratic{T}(n; c, b, D, lowRank, couplings, blockSizes, fields, labels, rules, completeSquares = true)` builds

```math
  q(\mathbf{x}) = c + 2\mathrm{Re}(\mathbf{b}^{\dagger}\mathbf{x}) - \sum_{t}(\mathbf{x} - \mathbf{o}_{t})^{\dagger}\mathbf{D}_{t}(\mathbf{x} - \mathbf{o}_{t}) - \sum_{g}\boldsymbol{\zeta}_{g}^{\dagger}\mathbf{C}_{g}\boldsymbol{\zeta}_{g} - \mathbf{x}^{\dagger}\boldsymbol{\Xi}\mathbf{x} - \sum_{b}\mathbf{x}_{b}^{\dagger}\mathbf{R}_{b}(\boldsymbol{\vartheta}_{b})\mathbf{x}_{b}, \qquad \boldsymbol{\zeta}_{g} = \mathbf{U}_{g}^{\dagger}\mathbf{x} + \boldsymbol{\beta}_{g},
```

so that the quadratic part is $-\mathbf{x}^{\dagger}\mathbf{A}\mathbf{x}$ with $`\mathbf{A} = \mathbf{D} + \boldsymbol{\Xi} + \sum_{g}\mathbf{U}_{g}\mathbf{C}_{g}\mathbf{U}_{g}^{\dagger} + \sum_{b}\mathbf{R}_{b}`$ and $`\mathbf{D} = \sum_{t}\mathbf{D}_{t}`$.
Every part is optional: `c` a number, `b` a vector, `D` the diagonal (a vector, a `Diagonal`, or `OffsetDiagonal` parts), `lowRank` the factored part (one `LowRank` or a vector of them, the *factor groups*, those on one support merged into one), `couplings` the pointwise couplings between blocks (§4.2), `blockSizes`, `fields` and `labels` the blocks (§4; `fields` for a mixed quadratic, §4.6), `rules` the rule parts (§7).

```julia
q = Quad.Quadratic(3; c = 1.0, b = [1.0, 0.0, -1.0], D = [2.0, 1.0, 1.0])
x = [1.0, 2.0, 3.0]
Quad.evaluate(q, x)        # 1 + 2(1 − 3) − (2 + 4 + 9) = -18.0
```

- **!** The element type is promoted from the parts: integer data give `Float64`, and `Quadratic{Float32}(…)` converts to `Float32`.
- **!** The parts are copied, but for a rule part's rule, which is shared: changing your arrays afterwards does not change the quadratic.
  Its structure (layout, supports, ranks, coupling patterns, labels, rule terms) is fixed at construction; its values may be overwritten in place (by `weightedSum!` and `scale!`, §2.6, or by writing into `q.b`, `q.D.diag` or a group's arrays; with offsets, each part's `q.offsets[t].d` too, keeping `q.D.diag` their sum), and `q.c` reassigned.

```julia
Quad.Quadratic(2; D = [1, 2]).D.diag         # [1.0, 2.0]: Float64
d = [1.0, 2.0]
qd2 = Quad.Quadratic(2; D = d)
d[1] = 5.0
qd2.D.diag                                   # [1.0, 2.0]: a copy
```

`LowRank(U, β, C; support)` is a factor group: directions $\mathbf{U}$ ($n\times r$), offsets $\boldsymbol{\beta}$ (one per direction) and a Hermitian core $\mathbf{C}$ ($r\times r$); `LowRank(U, C)` has no offsets, and `LowRank(u, β = 0, α = 1)` is the rank-one group $\alpha\thinspace\lvert\mathbf{u}^{\dagger}\mathbf{x} + \beta\rvert^{2}$.
A square is stored as a square, with its centre in the offsets: the subset-sum objective $-\lvert\mathbf{s}^{\intercal}\mathbf{x} - v\rvert^{2}$ is

```julia
s, v = [3.0, 5.0, 7.0], 10.0
objective = Quad.Quadratic(3; lowRank = Quad.LowRank(s, -v))
Quad.evaluate(objective, [1.0, 0.0, 1.0])     # −(3 + 7 − 10)² = 0.0
Quad.evaluate(objective, [0.0, 1.0, 0.0])     # −(5 − 10)² = -25.0
```

which never forms $v^{2}$: in Float64 an expanded $-v^{2}$ is already rounded when it is stored once $v$ exceeds $2^{26.5}$ (developer notes §2).

`LowRank(pairs; weights, blockSizes)` builds a factor group from products of linear or affine forms, $`\sum_{k}\alpha_{k}\mathrm{Re}[\overline{(\mathbf{u}_{k}^{\dagger}\mathbf{x} + \beta_{u})}(\mathbf{v}_{k}^{\dagger}\mathbf{x} + \beta_{v})]`$ entering $\mathbf{A}$ (so $q$ gains $-\alpha_{k}$ times each product), each side a vector or a pair `(vector, offset)`; sides that are the same array (`===`) with the same offset share a column.
The interval constraint $(\mathbf{1}^{\intercal}\mathbf{x} - l)(u - \mathbf{1}^{\intercal}\mathbf{x})\geq 0$, whose product enters with the weight $-1$ for the sign:

```julia
l, u = 1.0, 2.0
interval = Quad.Quadratic(3; lowRank = Quad.LowRank(
    [((ones(3), -l), (-ones(3), u))]; weights = [-1]))
Quad.evaluate(interval, [1.0, 0.5, 0.0])      # (1.5 − 1)(2 − 1.5) = 0.25
```

`OffsetDiagonal(d, o; support)` is a diagonal part centred at $\mathbf{o}$, $-(\mathbf{x} - \mathbf{o})^{\dagger}\mathrm{diag}(\mathbf{d})(\mathbf{x} - \mathbf{o})$, for pointwise terms that are squares about a centre, such as the box $(x_{i} - l)(u - x_{i}) = \left(\tfrac{u - l}{2}\right)^{2} - \left(x_{i} - \tfrac{l + u}{2}\right)^{2}$:

```julia
box = Quad.Quadratic(3; c = 3 * 0.25,
                     D = Quad.OffsetDiagonal(ones(3), fill(0.5, 3)))
Quad.evaluate(box, [0.0, 1.0, 0.5])           # 0 + 0 + 0.25 = 0.25
```

`ComplexQuadratic(n; …)` is a quadratic of complex $\mathbf{x}$ (the form is Hermitian and $q$ real), `Quadratic{Complex{T}}` with real data allowed:

```julia
cq = Quad.ComplexQuadratic(2; b = [0.5im, 1.0im], D = [1.0, 3.0])
Quad.evaluate(cq, [1.0 + 1.0im, 0.5im])       # 2·1.0 − (2 + 0.75) = -0.75
```

### 2.2 Completed squares: `constantTerm`, `linearTerm`

The keyword constructor moves a constant and linear part that complete a factor group's square into the group's offsets where that does not enlarge the constant, so a square expanded by hand is stored as a square again; `completeSquares = false` keeps the parts as given.
`q.c` and `q.b` are then the stored parts, and `constantTerm(q)` and `linearTerm(q)` the quadratic's own constant and linear coefficient, $q(\mathbf{x}) = \mathtt{constantTerm}(q) + 2\mathrm{Re}(\mathtt{linearTerm}(q)^{\dagger}\mathbf{x}) - \mathbf{x}^{\dagger}\mathbf{A}\mathbf{x}$, whatever the storage:

```julia
expanded = Quad.Quadratic(3; c = -v^2, b = v .* s,
                          lowRank = Quad.LowRank([(s, s)]))
expanded.c, only(expanded.lowRank).β          # (0.0, [-10.0]): completed
Quad.constantTerm(expanded)                   # -100.0
Quad.linearTerm(objective)                    # v·s = [30.0, 50.0, 70.0]
```

- **!** Completing a square restores the factored form only to the accuracy of the data you give: once $-v^{2}$ has been rounded, its lost digits are lost (developer notes §2). Give squares as squares.

### 2.3 Evaluation: `evaluate`, `pair`

`evaluate(q, x)` is $q(\mathbf{x})$, part by part (a factored part through its measurements $\boldsymbol{\zeta} = \mathbf{U}^{\dagger}\mathbf{x} + \boldsymbol{\beta}$, so squared residuals stay exact).
`pair(q, x, Y)` pairs $q$ with the moment matrix of a point and its fields, $`\mathbf{X} = \mathbf{x}\mathbf{x}^{\dagger} + \sum_{k}\mathbf{y}_{k}\mathbf{y}_{k}^{\dagger}`$ ($`\mathbf{y}_{k}`$ the columns of `Y`):

```math
  \mathrm{pair}(q, \mathbf{x}, \mathbf{Y}) = c + 2\mathrm{Re}(\mathbf{b}^{\dagger}\mathbf{x}) - \mathrm{Tr}(\mathbf{A}\mathbf{X}).
```

For a constraint this is the point error $e_{j}(\mathbf{X})$, the derivative of the penalized dual; for the objective, the Shor value (developer notes §1).
`pair(q, x, nothing) == evaluate(q, x)`.

```julia
Y = [0.1 0.0; 0.0 0.2; 0.3 0.1]
Quad.pair(q, x, Y)                    # −18 − Σₖ yₖᵀ D yₖ = -18.16
Quad.pair(q, x, nothing) == Quad.evaluate(q, x)    # true
```

### 2.4 The homogeneous form: `lift`, `hPair`, `hMul`, `traceInner`

With $\hat{\mathbf{x}} = (1, \mathbf{x})$, $q(\mathbf{x}) = \hat{\mathbf{x}}^{\dagger}\hat{\mathbf{Q}}\hat{\mathbf{x}}$ for the lifted matrix $\hat{\mathbf{Q}} = [c,\ \mathbf{b}^{\dagger};\ \mathbf{b},\ -\mathbf{A}]$ (with the offsets in its border).
These lower-level names work with it without forming it:

- `Lifted(top, body)`, `lift(x)`, `lift(x, Y)`: lifted arrays, a homogeneous row and a body; `lift(x, Y)` is $`[\hat{\mathbf{x}}\ \hat{\mathbf{y}}_{1} \dots]`$ with $`\hat{\mathbf{y}}_{k} = (0, \mathbf{y}_{k})`$.
- `hPair(q, F̂)` is $\mathrm{Tr}(\hat{\mathbf{F}}^{\dagger}\hat{\mathbf{Q}}\hat{\mathbf{F}})$, so `hPair(q, lift(x, Y)) ≈ pair(q, x, Y)`.
- `hMul(q, F̂)` and `hMul!(Ĝ, q, F̂)` are $\hat{\mathbf{Q}}\hat{\mathbf{F}}$; at `lift(x)` the body is half the gradient of $q$. The Lagrangian builds its gradient directions and Hessian columns with it (the iterative methods use `applyA!`, §2.5).
- `liftedFactor(group)` is the lifted direction block $\hat{\mathbf{U}} = [\boldsymbol{\beta}^{\dagger};\ \mathbf{U}]$ of a factor group.
- `traceInner(q1, q2)` is $`\mathrm{Tr}(\hat{\mathbf{Q}}_{1}\hat{\mathbf{Q}}_{2})`$.
- `homogeneousMatrix(q)` forms $\hat{\mathbf{Q}}$ densely, for tests and small examples.

```julia
F̂ = Quad.lift(x, Y)
Quad.hPair(q, F̂) ≈ Quad.pair(q, x, Y)                    # true
vec(Quad.hMul(q, Quad.lift(x)).body)          # b − Dx = [-1.0, -2.0, -4.0]
Û = Quad.liftedFactor(only(objective.lowRank))
Û.top, vec(Û.body)                            # (β̄, U) = ([-10.0], [3.0, 5.0, 7.0])
Quad.traceInner(q, q) ≈ tr(Quad.homogeneousMatrix(q)^2)   # true
```

- **!** To evaluate $q$, use `evaluate`, not $\hat{\mathbf{f}}^{\dagger}(\hat{\mathbf{Q}}\hat{\mathbf{f}})$ from `hMul`: recombining the product reintroduces the cancellation that the factored storage avoids.
- **!** `traceInner` depends on coordinates: under $\hat{\mathbf{x}} = \mathbf{T}\hat{\mathbf{z}}$ it is preserved only for unitary $\mathbf{T}$ (developer notes §2). It throws `RuleUnsupportedError` for quadratics with rule parts, which give products, not entries.

### 2.5 The operator: `applyA`, `normBound`, `spectrumBounds`, `hasNormBound`

`applyA(q, V)` and `applyA!(out, q, V)` are $\mathbf{A}\mathbf{V}$ for a vector or a matrix, column by column: the only access the iterative methods have to $\mathbf{A}$ (rule parts enter it through their own products, §7).
`normBound(q)` bounds $\lVert\mathbf{A}\rVert_{2}$ by the parts: $\lVert\mathbf{D} + \boldsymbol{\Xi}\rVert$ from row sums plus $`\lVert\mathbf{U}\lvert\mathbf{C}\rvert\mathbf{U}^{\dagger}\rVert`$ for the stacked directions and the cores' absolute values (the norm of the factored part itself where the cores are definite; a core with eigenvalues of both signs has its absolute value taken on its columns scaled to unit norm, so the bound is the same however a group's columns are scaled against its core), plus the rule parts' bounds; the solvers scale their tolerances by it. Where the block plan splits a quadratic into chunks (§4.5) the factored part's term is the plan's, as the direct methods take it: the largest chunk's plus the border groups', at most twice the whole's and equal to it up to rounding without a border, from small Gram matrices instead of one of every column (developer notes §2, "The norm bound").
`spectrumBounds(q)` bounds the spectrum on each side, $\mathtt{lower}\cdot\mathbf{I}\preceq\mathbf{A}\preceq\mathtt{upper}\cdot\mathbf{I}$: Gershgorin's intervals for $\mathbf{D} + \boldsymbol{\Xi}$, the factored part's own extreme eigenvalues (from a small eigenproblem of the order of its columns, on the host; of a chunk's columns where the structure splits into chunks, §4.5; and where groups join the blocks and have a thousand columns or more in all, by certified counts at a cost that grows with the blocks, each end then within about $10^{-6}$ of the part's norm bound: the keywords `searchedFrom = 1024` and `tolerance = 1e-6` set the two) with zero between them, and the rule parts' bounds on both sides. For the change of an operator its lower end, negated, bounds the largest decrease, which is what a carried certificate needs (§3.3).

```julia
Quad.applyA(objective, [1.0, 0.0, 0.0])       # s·s₁ = [9.0, 15.0, 21.0]
Quad.normBound(objective)                     # ‖s‖² = 83.0
lower, upper = Quad.spectrumBounds(objective)
abs(lower) < 1e-12, upper ≈ 83.0              # (true, true): ssᵀ lowers nothing
out = zeros(3, 2)
Quad.applyA!(out, q, [1.0 0.0; 0.0 1.0; 0.0 0.0])   # D's first two columns
```

- **!** `normBound` is an upper bound from the structure, not the norm; for a rule that gives no norm bound it rests on an estimate from products (fifteen Lanczos steps), a scale rather than a bound (§7.1). `hasNormBound(q)` says which: true without rule parts and where every rule gives its bounds, false where one is estimated; a certificate that needs a bound (the change a carried certificate allows for, §3.3) should rest on it only where it is true, which nothing checks.
- **!** `normBound` adds each group's $`\lvert\mathbf{C}_{g}\rvert`$ on its directions, so where the cores' signs cancel, as in a difference of operators, it can exceed the norm by orders of magnitude; `spectrumBounds` does not, and is the bound to use for a difference of operators. Neither is a bound with a rule whose norm is an estimate.
- **!** `out` must not share memory with `V` (an `ArgumentError` otherwise).

### 2.6 Combining: `weightedSum`, `scale`

`weightedSum(α, qs)` is $\sum_{k}\alpha_{k}q_{k}$, formed in one pass; the weights are real and act on the cores only, so directions and offsets are copied, never rounded.
`weightedSum!(dest, α, qs)` overwrites a destination of the sum's structure, for reassembling at new weights.
`scale(α, q)` and `scale!(α, q)` are the one-term case; `+`, `-` and `*` by a real number work too, on quadratics of one layout.

The Lagrangian of subset sum at level zero, $-\lvert\mathbf{s}^{\intercal}\mathbf{x} - v\rvert^{2} + \sum_{i}\lambda_{i}x_{i}(1 - x_{i})$, with $\mathbf{b} = \boldsymbol{\lambda}/2$ and $\mathbf{D} = \mathrm{diag}(\boldsymbol{\lambda})$:

```julia
λ = [20.0, 20.0, 20.0]
constraints = Quad.Quadratic(3; b = λ ./ 2, D = λ)
L0 = Quad.weightedSum([1.0, 1.0], [objective, constraints])
Quad.evaluate(L0, [1.0, 0.0, 1.0])            # at a solution: 0 + 0 = 0.0
Quad.weightedSum!(L0, [1.0, 0.5], [objective, constraints])  # λ/2, in place
Quad.evaluate(Quad.scale(2.0, q), x)          # 2q(x) = -36.0
Quad.evaluate(q + q, x) == Quad.evaluate(2.0 * q, x)        # true
```

- **!** Factor groups on one support concatenate in a sum, so their ranks add (the objective twice is rank 2); a sum plan given `fixedColumns` merges equal columns exactly, within a term as across terms (§5.3).
- **!** `weightedSum!` writes only into a destination of the sum's structure (the same supports, ranks and coupling patterns): give it the result of a `weightedSum` of the same terms, or a plan's.
  `+` and `-` need one layout; quadratics on different blocks meet through `place` (§4.4).

```julia
try Quad.weightedSum!(q, [1.0], [objective]) catch err; err isa ArgumentError end   # true
```

### 2.7 Devices: `adapt`

Every array of a quadratic is a type parameter, so a quadratic lives on the GPU when its arrays do; `adapt(CuArray, q)` moves it there and `adapt(Array, q)` back (`Quad.adapt` is Adapt.jl's).
JLArrays, GPUArrays' reference backend on the CPU, runs the same code without a GPU:

```julia
using JLArrays
qd = Quad.adapt(JLArray, q)
Quad.evaluate(qd, JLArray(x))                 # -18.0, computed by GPU kernels
```

- **!** All arrays of a quadratic live on one device: an argument on another device is copied to the quadratic's on every call, and the parts of something new meet on the GPU, each with a warning the first time it happens in a session (developer notes §9). Keep a dual loop's arrays on the quadratic's device.
- **!** Most work stays on the device, but the small factorizations (cores, bordered systems, Rayleigh–Ritz) and the sparse factorization of coupled components larger than pairs run on the host (developer notes §5, §8).
- **!** `adapt` copies every array of the quadratic to the new device, the index sets of its pointwise and rule structures included (it moves them; it does not build them again), and the result owns its arrays: `adapt(Array, q)` of a quadratic on the host is a copy. A move crosses the bus with all of it, so move a quadratic once, not at every call.

### 2.8 Equalities: `Equalities`, `equalityErrors`, `ontoEqualities!`

A quadratic may be held to linear equalities, $\mathbf{F}^{\dagger}\mathbf{x} + \boldsymbol{\varphi} = \mathbf{0}$: one per column of $\mathbf{F}$, exactly, with no multiplier and no penalty.
`Equalities(F, φ; support)` is an *equality group*, given among the factor groups, with the support of one (§4.1); `Equalities(f, φ)` is one equality from a vector.
It is a factor group whose core is infinite, and is stored as one with a zero core and a mark (`isEquality`), so nothing large is stored.

The equalities do not change the quadratic as a function: `evaluate`, `pair`, the products and the norms are those of the quadratic without them.
They change where it is maximized and tested, the affine subspace $`\mathcal{S} = \{\mathbf{x} : \mathbf{F}^{\dagger}\mathbf{x} + \boldsymbol{\varphi} = \mathbf{0}\}`$: `solve` gives the maximizer over $\mathcal{S}$ and the fields on its directions, and `definiteCheck` the least eigenvalue of $\mathbf{A}$ restricted to the directions of $\mathcal{S}$, $`\{\mathbf{v} : \mathbf{F}^{\dagger}\mathbf{v} = \mathbf{0}\}`$ (§3).
`equalityErrors(q, x)` is $\mathbf{F}^{\dagger}\mathbf{x} + \boldsymbol{\varphi}$, and `equalityCount(q)` the number of equalities by field, `(real = …, complex = …)`: a real quadratic's are real, a complex one's complex, and a mixed one (§4.6) may hold both, a complex equality taking two of its real dimensions.
`ontoEqualities!(X, q)` takes the columns of `X` onto the directions of $\mathcal{S}$, in place: $\mathbf{P}\mathbf{v}$ with $`\mathbf{P} = \mathbf{I} - \mathbf{F}(\mathbf{F}^{\dagger}\mathbf{F})^{-1}\mathbf{F}^{\dagger}`$, the part of a field, a step or a residual that the equalities leave free; with `offsets = true`, onto $\mathcal{S}$ itself, each column's nearest point there.
`equalityProjector(q)` makes the projector once for many calls, an `EqualityProjector` to give in the quadratic's place (the Gram matrix of the equalities' columns, factored on the host; `nothing` without equalities, for which `ontoEqualities!` changes nothing). A mixed quadratic's (§4.6) is on its rows, a complex equality being two real ones there: it takes real arrays of $n$ rows, as the quadratic's vectors are.

The largest of $2\mathbf{b}^{\intercal}\mathbf{x} - \lVert\mathbf{x}\rVert^{2}$ over $x_{1} + x_{2} + x_{3} = 1$, for $\mathbf{b} = (1, 0, -1)$, is at $\mathbf{b} + \tfrac{1}{3}$:

```julia
held = Quad.Quadratic(3; b = [1.0, 0.0, -1.0], D = ones(3),
                      lowRank = Quad.Equalities(ones(3), -1.0))
onS = Quad.solve(held)                        # on S: x₁ + x₂ + x₃ = 1
onS.x ≈ [4/3, 1/3, -2/3]                      # true
onS.equalityError <= 4 * eps()                # true: the equalities' own error
Quad.equalityErrors(held, [1.0, 1.0, 1.0])    # [2.0]: Fᴴx + φ off S
Quad.ontoEqualities!([1.0, 1.0, 1.0], held; offsets = true) ≈
    fill(1/3, 3)                              # true: the nearest point of S
Quad.ontoEqualities!([1.0, 0.0, 0.0], held) ≈
    [2/3, -1/3, -1/3]                         # true: the part on its directions
Quad.evaluate(held, [1.0, 1.0, 1.0])          # -3.0: the function's value
Quad.definiteCheck(held).λ ≈ 1.0              # true: of A on S's directions
byProducts = Quad.solve(held; method = Quad.ConjugateGradient())
byProducts.x ≈ onS.x                          # true: held by products too
Quad.equalityCount(held)                      # (real = 1, complex = 0)
spanned = Quad.solve(held; wall = [1.0, 0.0, 0.0])   # a span, taken on S
spanned.x ≈ onS.x                             # true: exact for any span
```

- **!** The columns of a quadratic's equality groups, all together, must be linearly independent: state each identity once. A dependent set, or a zero column, is refused (an `ArgumentError`) by every method that holds equalities, by `equalityProjector`, and by the constructor of a `Lagrangian` whose objective states one (§6.7).
- **!** A method holds equalities or refuses the quadratic, by name: none treats it as the quadratic without them. The direct methods hold them (`DirectSolve`, `DirectEigen`, `InertiaCount`): on the whole path, which a block plan of a quadratic with equalities is by default, and on the block path where a plan asks for it, the equality groups in its border (§4.5). Conjugate gradients and the Lanczos checks hold them too (`ConjugateGradient`, `PreconditionedLanczos`, `SplitLanczos`), by running on the quadratic restricted to $\mathcal{S}$, an ordinary quadratic whose operator is $\mathbf{A}$ on the directions of $\mathcal{S}$ and $`\lVert\mathbf{A}\rVert`$'s bound on the equalities' span (developer notes §7, "Equalities by products"); their results are stated as the direct methods' are, and a `CarriedSplit` check of a held quadratic is made afresh. Conjugate gradients' preconditioner and Lanczos's congruence are held to the directions too (§3.1, §3.3). Beside rule parts (§7) the methods by products hold them, as they run on any quadratic with rule parts (`ConjugateGradient`, `PreconditionedLanczos`, `SplitLanczos`, `CarriedSplit`, and `WallComplement` through its inner check): the restricted quadratic keeps the rule terms. They are the defaults there: on a quadratic held to equalities beside rule parts `solve` takes `ConjugateGradient(T)` and `definiteCheck` takes `PreconditionedLanczos(T)`. The direct methods refuse equalities beside rule parts, naming those, but for the merged solve (`DirectSolve(T; merged = true)`, §3.1), which has the equalities' columns in the border of the rule block's solves; `ShiftInvertDavidson` holds them too: without rule parts in the shifted systems that it shares with `DirectEigen`, whose border has the equalities' columns, its iteration kept on the directions of $\mathcal{S}$, and beside rule parts on the restricted quadratic, as the Lanczos checks (§7.3). The other methods made for rule parts (`TwoPathDavidson`, `CertifiedDavidson`) hold no equalities.
- **!** In a weighted sum the terms' equalities are all kept, whatever the weights: a sum is held to what each of its terms is. A family's representative holds none: a program's equalities are its objective's (§6).

```julia
try Quad.definiteCheck(held; method = Quad.TwoPathDavidson()) catch err; err isa ArgumentError end   # true
```

[Quadratics manual](../manual.md) · previous: [1. Getting started](1-gettingStarted.md) · next: [3. Solves and definiteness checks](3-solves.md)
