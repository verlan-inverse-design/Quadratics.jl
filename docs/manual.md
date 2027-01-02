# Quadratics manual

Quadratics builds the quadratics of quadratically constrained programs (QCQPs) with their structure kept apart, solves with them and checks their definiteness with certificates, and assembles their Lagrangians, whose duals it evaluates with the certificates of the dual.
This manual is the user's guide: how to install and call the package, then every public name, most with an example, and the points where users tend to trip (marked **!**).
The design, its reasons and its measurements are in the developer notes (`docs/developer-notes.md`), cited as "developer notes §n"; every public name also has a docstring (`?Quad.solve` at the REPL), which lists all its options.

Every example runs as written, in order through the whole manual, after

```julia
import Quadratics as Quad
using LinearAlgebra
```

and the value in a comment is what the line returns (`test/test_manual.jl` runs every example; the values are checked when the manual changes).

## 1. Getting started

### 1.1 Installing

`Pkg.add(url = "https://github.com/verlan-inverse-design/Quadratics.jl")` installs the package, with or without Rust; Julia 1.10 or later.
Its CPU linear algebra runs on [faer](https://github.com/sarah-quinones/faer-rs) through a small Rust library, which the package's build (`Pkg.build("Quadratics")`, run by `Pkg.add`) compiles where Rust's `cargo` is installed (the README says how to install it).
Without `cargo` the build compiles nothing, and the package runs the same routines on LAPACK, through Julia's LinearAlgebra, which needs nothing built (§3.5); `QUADRATICS_BUILD_FAER=false` makes the build skip faer where `cargo` is installed.
`Quad.cpuBackend()` says which is in use.

- **!** The backend is chosen when the package loads: after building the library, restart Julia (or select faer, `Quad.setCPUBackend!(Quad.FaerBackend())`). Nothing rebuilds it after changes to `rust/`: run `Pkg.build()` again, and restart Julia, since a session that has called into faer keeps the library it loaded.
- **!** faer selected without its library (`QUADRATICS_CPU_BACKEND=faer`, `setCPUBackend!` or a `FaerBackend()` argument) stops with "The faer library is not built": for `Float32`, `Float64`, `ComplexF32` and `ComplexF64` on CPU arrays and in GPU arrays' small factorizations, and in every element type for couplings that join three or more coordinates (their ordering). Without the library the default is LAPACK, which needs none of it.

### 1.2 Conventions

**Maximization throughout.**
A quadratic is $q(\mathbf{x}) = c + 2\mathrm{Re}(\mathbf{b}^{\dagger}\mathbf{x}) - \mathbf{x}^{\dagger}\mathbf{A}\mathbf{x}$: it is concave (it has a maximum) exactly when $\mathbf{A}\succeq 0$, a constraint reads $q(\mathbf{x})\geq 0$ or $q(\mathbf{x}) = 0$, and a dual is minimized.
Every part you give enters with the sign of this form, so $\mathbf{A}$ is minus half the Hessian of $q$:

| keyword | $q(\mathbf{x})$ gains | $\mathbf{A}$ gains |
|---|---|---|
| `c` | $c$ | |
| `b` | $2\mathrm{Re}(\mathbf{b}^{\dagger}\mathbf{x})$, twice $\mathbf{b}$ | |
| `D = d` | $-\sum_{i}d_{i}\lvert x_{i}\rvert^{2}$ | $\mathrm{diag}(\mathbf{d})$ |
| `D = OffsetDiagonal(d, o)` | $-\sum_{i}d_{i}\lvert x_{i} - o_{i}\rvert^{2}$ | $\mathrm{diag}(\mathbf{d})$ |
| `lowRank = LowRank(u, β, α)` | $-\alpha\lvert\mathbf{u}^{\dagger}\mathbf{x} + \beta\rvert^{2}$ | $\alpha\mathbf{u}\mathbf{u}^{\dagger}$ |
| `lowRank = LowRank(U, β, C)` | $-(\mathbf{U}^{\dagger}\mathbf{x} + \boldsymbol{\beta})^{\dagger}\mathbf{C}(\mathbf{U}^{\dagger}\mathbf{x} + \boldsymbol{\beta})$ | $\mathbf{U}\mathbf{C}\mathbf{U}^{\dagger}$ |
| `couplings = PointwiseCoupling(…)` | $-\mathbf{x}^{\dagger}\boldsymbol{\Xi}\mathbf{x}$ | entries $\xi$ between blocks (§4.2) |
| `rules = RuleTerm(b, rule, ϑ)` | $`-\mathbf{x}_{b}^{\dagger}\mathbf{R}(\boldsymbol{\vartheta})\mathbf{x}_{b}`$ | $\mathbf{R}(\boldsymbol{\vartheta})$ on block $b$ (§7) |

```julia
q1 = Quad.Quadratic(1; c = 1.0, b = [3.0], D = [2.0])   # 1 + 6x − 2x²
Quad.evaluate(q1, [1.0])                     # 1 + 6 − 2 = 5.0
Quad.solve(q1).x                             # the maximizer A⁻¹b = [1.5]
```

**Names.** Nothing is exported: the module declares its interface `public`, and callers qualify names (`Quad.solve(q)`) or import what they use (`using Quadratics: Quadratic, solve`); generic verbs such as `solve` and `scale!` would clash with other packages otherwise.
Names that start with an underscore are internal.

**Element types.** A quadratic has one element type `T`: `Float32`, `Float64`, their complex types, `Twice64` (the package's double-double type, a pair of `Float64`s with about 32 digits, `Quad.Twice64`) or `BigFloat`. `Quadratic{T}(q)` is a quadratic's copy in another one (§3.5).
Without `T` it is promoted from the parts, and integer data become `Float64`.
Tolerances default to multiples of `eps(real(T))` and are explicit options of every method.

**Devices.** Every type and operation works with GPU arrays (CUDA's `CuArray`, or `JLArray` for testing): the arrays are type parameters, and all arrays of a quadratic live on one device (§2.7).

### 1.3 The big picture

A QCQP maximizes a quadratic subject to quadratic constraints,

```math
  \max_{\mathbf{x}}\; q_{0}(\mathbf{x}) \quad\text{s.t.}\quad q_{j}(\mathbf{x})\geq 0\ \text{(or} = 0\text{)}.
```

Its Lagrangian $q_{\boldsymbol{\lambda}} = q_{0} + \sum_{j}\lambda_{j}q_{j}$ is again a quadratic.
Where its quadratic part is concave ($`\mathbf{A}_{\boldsymbol{\lambda}}\succ 0`$, with $\lambda_{j}\geq 0$ for the inequalities), its maximum is the dual function

```math
  \mathtt{D}(\boldsymbol{\lambda}) = q_{\boldsymbol{\lambda}}(\mathbf{x}_{\circledast}), \qquad \mathbf{A}_{\boldsymbol{\lambda}}\mathbf{x}_{\circledast} = \mathbf{b}_{\boldsymbol{\lambda}},
```

an upper bound on the primal optimum, which a dual solver minimizes over $\boldsymbol{\lambda}$.
At every multiplier point it needs the Lagrangian assembled from its terms, the stationary point $`\mathbf{x}_{\circledast}`$ from a solve with $`\mathbf{A}_{\boldsymbol{\lambda}}`$, whether $`\mathbf{A}_{\boldsymbol{\lambda}}\succ 0`$ (the bound holds only there), and the derivatives, $`\partial\mathtt{D}/\partial\lambda_{j} = q_{j}(\mathbf{x}_{\circledast})`$.
Near the boundary of the feasible multipliers (the PSD wall) it also adds *wall sources* $`\mathbf{w}_{k}`$, whose fields $`\mathbf{y}_{k} = \mathbf{A}_{\boldsymbol{\lambda}}^{-1}\mathbf{w}_{k}`$ give the primal moment matrix rank (developer notes §1).

Quadratics provides all of it, in layers:

1. **Quadratics** (§2): constant, linear, diagonal, factored and pointwise-coupled parts kept apart, so that squares such as $-\lvert\mathbf{s}^{\intercal}\mathbf{x} - v\rvert^{2}$ are stored as squares and never expanded, and every operation uses the structure.
2. **Solves and definiteness checks** (§3) with certificates: direct methods that work through the structure (and count eigenvalues exactly), iterative methods that need only products, and the linear algebra underneath.
3. **Blocks, couplings and placement** (§4): the variable split into blocks (a design variable and its auxiliaries), with terms built on their own blocks and placed into a larger container.
4. **What a dual step needs** (§5): workspaces, in-place and combined solves, sum plans that reassemble a Lagrangian without rebuilding its structure, and the cheap checks.
5. **The Lagrangian** (§6): constraint families with representatives and compressed constraints, evaluation slots that hold the Lagrangian at several multiplier points at once, wall sources, and the certificates, gradients, point errors and Hessian's columns of the dual; and, optionally, a barrier model that manages the wall sources (§6.6).
6. **Rule parts** (§7): operators known only through their own code (a Green function), each on a block of its own and coupled to the other parts.

A dual program alternates the operations of §6.
In outline, with two evaluation slots holding two trial points (the policies, which multipliers to try, when to accept and when to check, belong to the program, not to the package):

```julia
s, v = [3.0, 5.0, 7.0], 10.0
objective = Quad.Quadratic(3; lowRank = Quad.LowRank(s, -v))   # −(sᵀx − v)²
binary = Quad.DiagonalFamily(zeros(3), fill(0.5, 3), ones(3);
                             label = :equality)                # xᵢ(1 − xᵢ) = 0
L = Quad.Lagrangian(objective, binary; multipliers = [20.0])
for (k, λ) in ((1, 20.0), (2, 10.0))          # two trial points, one per slot
    Quad.setMultipliers!(L, k, [λ, 0.0])      # λ, and ν = 0 until a fold
    Quad.assemble!(L, k)                      # L at the slot's multipliers
    Quad.solve!(L, k)                         # x⊛, and the fields of the walls
end
best = argmin(k -> Quad.certificates(L, k).rawDual, 1:2)   # a policy's choice: 2
Quad.accept!(L, best)
Quad.definiteCheck!(L, best).λ > 0            # true: A_λ ≻ 0, labelled :verified
c = Quad.certificates(L, best)
c.rawDual, c.dual, c.certified                # (6.82795698924731, 6.827956989247608, true)
Quad.gradient!(zeros(2), L, best)             # ∂D̆/∂(λ, ν), for the next step
```

### 1.4 Pitfalls at a glance

- **Signs.** `D` and `LowRank` *subtract* from $q$, and `b` enters twice (§1.2). A concave quadratic has $\mathbf{A}\succeq 0$, so its diagonal is *positive*.
- **Statuses.** `solve` returns a stationary point even where $\mathbf{A}$ is indefinite (`:notConcave`, a saddle, not a maximizer), and conjugate gradients may report `:converged` on an indefinite $\mathbf{A}$: read `status`, and certify definiteness with `definiteCheck` (§3.2).
- **Stored and polynomial coefficients.** The constructor moves a constant and linear part that complete a square into the square's offsets, so `q.c` and `q.b` are the stored parts; `constantTerm(q)` and `linearTerm(q)` are the polynomial's (§2.2).
- **Expanding squares loses digits.** $-(\mathbf{s}^{\intercal}\mathbf{x} - v)^{2}$ expanded stores $-v^{2}$, already rounded when it is stored; give the square as a `LowRank` (§2.1).
- **A bound is certified only when the certificates say so**: `certificates(L, k).certified`, after `definiteCheck!` has labelled the slot `:verified` with the multipliers in the cone (§6.3).
- **`dual` is the bound, `rawDual` the value.** The raw dual $q_{\boldsymbol{\lambda}}(\tilde{\mathbf{x}})$ lies *below* the dual function by the solve's residual energy; `dual` adds the correction and is `Inf` until a check bounds $\lambda_{\min}$ below (unless the residual is exactly zero). Minimize `rawDual`, report `dual`, and refine it first (`refine = true`, §6.4).
- **Stages.** A slot's multipliers are set, then it is assembled, then solved; an operation on a slot that has not reached the stage it needs throws `StaleEvalSlotError` (§6.3).
- **Workspaces** serve one call at a time: give concurrent tasks one each; `workspaceArray` returns uninitialized storage (§5.1).
- **Devices.** An argument on another device than the quadratic's is copied over on every call, with a warning the first time (§2.7).
- **Scales.** The solvers multiply entries by entries (Gram matrices, energies, squared norms). The direct methods on a quadratic (`DirectSolve`, `DirectEigen`, `InertiaCount`) rescale it by powers of two, exactly, where such products would leave about $2^{\pm 960}$ in Float64 ($2^{\pm 120}$ in Float32), as they do for parts of $\mathbf{A}$ beyond about $2^{\pm 480}$ ($2^{\pm 60}$), so they hold nearly the whole exponent range; a Lagrangian's evaluation slots refuse a quadratic whose largest part is beyond it with an `ArgumentError`. The units of a factor group's columns are free, for every method: what counts is what $\mathbf{U}$ and $\mathbf{C}$ make together, and columns whose lengths lie far apart, or far from one, are brought to one by powers of two first. For the iterative methods keep the parts' magnitudes well inside the type's range, in Float64 between about $10^{-100}$ and $10^{100}$, so that such products neither overflow nor underflow: a solve that overflowed is `:singular` (§3.2).
- **Rules.** Terms on one block must share their rule, and a new rule should pass `checkRule` before it enters a quadratic (§7).
- **Mixed quadratics** have real vectors, complex blocks realified, and `n` counts their rows (§4.6).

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

## 3. Solves and definiteness checks

### 3.1 `solve`: the stationary point and the fields

`solve(q; method, workspace, deflation, plan, wall)` is the stationary point $`\mathbf{x}_{\circledast} = \mathbf{A}^{-1}(\mathbf{b} - \sum_{g}\mathbf{U}_{g}\mathbf{C}_{g}\boldsymbol{\beta}_{g})`$, the maximizer when $\mathbf{A}\succ 0$; `solve(q, W; …)` is $\mathbf{A}^{-1}\mathbf{W}$, the fields of the wall sources (the columns of `W`).
They return a `SolveResult`: `x` (the solution), `status`, `residual` (the normwise backward error), `iterations`, `products` (products of $\mathbf{A}$ with a vector), `direction` (a direction of negative curvature that conjugate gradients found, or `nothing`), `negativeCount` (the number of negative eigenvalues of $\mathbf{A}$, from the direct method), `factorizationError` (with couplings, §4.2), `coreRank`, `equalityError` (the equalities' own error for a quadratic held to some, §2.8), `reformations`, how many of the direct method's counts formed their bordered system again in the extended precision, where the working precision could not certify its inertia at an order of at most 200 (developer notes §6, "B formed again"): at such an order that flags that something may be going wrong; and `details`, a named tuple of what a method reports of its own work beside these, empty for most solves (`refinement`, where a solution's terms cancel: §3.2).

The methods are objects (a `SolveMethod` or an `EigenMethod`) whose fields are the tolerances, with defaults scaled to the element type `T` you give them (`Float64` when you give none):

- `DirectSolve(T; smallDiagonal, smallPivot, coreTolerance, singularTolerance, refinementSteps, statusCounts, pointwise, merged, amplification, raisedRows, denseFirst, denseRows, heldTerms, heldEntries, extendedWork)`: through the structure, with the eigenvalue counts that give the status (developer notes §6). The default, except for a quadratic held to equalities beside rule parts (`ConjugateGradient`, §2.8). Coordinates whose diagonal is small, $`\lvert d_{i}\rvert\leq\mathtt{smallDiagonal}\cdot d_{\max}`$, go into a small dense system instead of being divided by; `smallPivot` (0, off, by default) adds those whose diagonal is small against what eliminating them couples, $`\lvert d_{i}\rvert < \mathtt{smallPivot}\cdot a_{i}`$ (developer notes §6, "The small set's pivot test"). The direct methods' `smallPivot` is the same option. `refinementSteps` is the most steps of refinement in the working precision, and 0 turns off the one in twice that precision too (§3.2).
  `DirectSolve(T; merged = true)` is the merged solve (developer notes §6, "The merged solve"): the direct solve that is asked for accuracy. The default is the faster (on a large block the merged solve is measured at 4 to 7 times its time with one right-hand side, at 9 to 18 times for each further one, and at 14 to 17 times the memory allocated: developer notes §9, "The merged solve by its sizes"), and the merged solve is worth that where the default loses digits: beside stiff cores, on rows whose entries are small against the diagonal's scale, and where a solution's terms cancel (developer notes §6, "Beside the bordered systems: the merged solve's three steps, user by user"). It is not the solve for a quadratic held to equalities over parts that would be apart without them: an equality joins the blocks that it reaches, all the columns of what is joined are then one factor over all its rows, and beside the default, which forms its matrix block by block, that factor costs 8, 12 and 28 times the default's time on 2, 4 and 8 blocks of 10 000 rows with 6 columns each under one equality, and 7 to 29 times on 64 to 512 blocks of 16 rows with 2 columns (developer notes §9, "The merged solve by its sizes", *Equalities over parts*). Beyond a size the merged solve declines such a quadratic and the default solves it (below, among what it declines); under that size it is taken, at 4 to 8 times the default's time in the cases measured. It takes the factored part's columns, the equalities' first, as an orthonormal factor read off their basis, and solves through it and one small system of the columns' order in twice the working precision. There is no small set: a row whose division by its diagonal entry would amplify a rounding by more than `amplification` (16) has that entry raised, and what the raise changed is taken back exactly by a small system of those rows, on the multipliers in twice the working precision before they are rounded. The bound is on what the factor groups hold of a row. What equalities hold of it is read apart: the rows that they tie to fewer directions are amplified by as much as they are tied, whatever their entries, and a row that they pin has no entry that counts, so that a row is raised against them only to bring it level with the others (`details.merged` has the largest of each part, `left` and `tied`). `refinementSteps` is then the most rounds of each of two kinds, on the solution's errors in factored form and then on those of the quadratic as stored, each kept where the correction after it is at most half of its own or leaves the solution within a rounding (one by default, which leaves $\mathbf{x}$ within about $0.5\varepsilon$ of the quadratic's own solution on the programs measured; 0 for the solve alone, within a few tens of $\varepsilon$ as a rule, beside equalities too. The exceptions measured are rows that equalities hold under an entry many decades from the others' and diagonals spread over eight decades or more beside ties: of 1196 drawn quadratics held to equalities, 17 beyond $64\varepsilon$ in Float64, and 9 of 399 in ComplexF64, half of them `:unsettled` by their residual and most of the others at a residual of a rounding, where the method without the option and without its refinement leaves 190 and 66. Beside equalities on such scales keep the round). A solve's `accuracy` is not read. A residual above $16\varepsilon$ shows a solution lost, as it does to the method without the option. Of a solution that is small against its right-hand side the residual says nothing: where rounds were asked for, such a solution is left open where the rounds leave more than $16\varepsilon$ of it, or where twice the working precision cannot show less (`details.merged.cancellation` is how far the sum that forms $\mathbf{x}$ cancels, and `open` what is left of the columns that cancel). The rounds then go on while they contract; a solution that they still leave open is the whole quadratic's in the extended type where that costs little, as the refinement of the method without the option hands on what it does not settle (`details` then has `refinement` beside `merged`, with the outcome `:extended`); and the status is `:unsettled` in place of `:converged` where neither settles it. A solution that is zero (a right-hand side that the equalities take, a linear part that the offsets cancel) is returned as zero, without a round. `details.merged.estimate` is the last correction's size relative to $\mathbf{x}$. Columns $\mathbf{W}$ are solved from the same factor and small system as $\mathbf{x}$; each column takes its own rounds, on Julia's threads where there are several and the columns' work carries the tasks. At a point of the factored form a column's result is the same to the bit whatever columns are solved with it, as long as no solution of the solve is left open (where one is, the rounds of every column go on); beside a wall's span, and on the basis of a dense solve with equalities in single precision, the columns share products of the library's, which may round another way in the last place. The rounds are the larger part of a column's cost (two formations of its errors in twice the working precision, five to ten times the solve at the point itself in the cases measured: developer notes §9, "The merged solve by its sizes"), so that `refinementSteps = 0` is the choice where many columns are solved and the solve at the point is accurate enough. With `statusCounts` the status and `negativeCount` are as above, by the same rule and the same window of `singularTolerance`, from counts that are certified for the quadratic as given (what the basis leaves of the columns and what the core's formation rounds are in the certificate's interval: the count is certain where the counts at its two ends agree); a positive diagonal whose least entry is beyond the window, beside cores without a negative eigenvalue, is `:converged` by its parts alone. With rule parts the count is read and not certified, and the status is the same rule's on such counts, the window's count taken at one more point of the quadratic less the shift; `negativeCount` is given where that count bears it out, and is `nothing` with an eigenvalue in the window; the rule blocks are solved inside it as the direct method solves them, with its `pointwise` and rule options, and where a rule has no factorization (§7) there is no count and the status is the residual's, `:converged` at or below `ruleTolerance` and `:maxIterations` beyond it. Without `statusCounts`, `negativeCount` is given only where it costs little or finds a negative eigenvalue. It holds equalities beside rule parts and eliminates the wall's span beside them, which the method without the option refuses (§2.8, §7). A Lagrangian's slots take it as their method (§6.3): the slot's solve is of its quadratic as assembled, the caller's `SolveSetup` keeps the columns' factor from one point to the next, and `solve!(Z, L, evalSlot, G)` solves through the kept setup. The result's `details.merged` says what was done: the point's kind (`factor`), the rows raised, the Gram matrices taken, the rounds kept; `residual` is taken against `normBound(q)`, as every solve's, `coreRank` is the rank of the columns that the factor holds, the equalities' and a span's among them, and `products` counts the errors formed, the certificate's and the rounds'. What it declines goes to the bordered systems, with their results, and shows by `details` having no `merged`: an element type beyond Float32, Float64 and their complex types, columns $\mathbf{W}$ of a wider type than the quadratic's or complex ones of a real quadratic, a block plan's chunks (the caller's, and without a plan the package's own where it sets groups aside as a border, §4.5: all the columns of such a quadratic would be one factor over all its rows, where the block path's work is the sum of its chunks'), equalities over parts that would be apart without them, beyond a size (the parts are the sets of blocks that the other groups and the couplings join; the quadratic is declined where the one factor of all its columns over all its rows would be of more than $2^{24}$ terms, the rows by the square of the columns (`heldTerms`), and would hold more than twice the entries of the parts' own factors, each with the equalities' columns beside its own: two parts alike are never declined, nor is a large part with small ones tied to it; whatever plan is given, and in a Lagrangian's slots as in a solve), a diagonal without a positive entry beyond what its dense solve takes, more than 256 rows to raise on more than 512 (`raisedRows`, and twice it; the small system of the raised rows is of their order, and its work their number's cube), equalities beside columns whose basis gives no factor, a singular small system, a point at whose diagonal the columns' factor loses a column (scales beyond the working precision), what the direct method refuses of rule parts, and with `statusCounts` a quadratic whose status its counts leave open: `:singular` is the merged solve's own answer only where its counts certify an eigenvalue within the window, and otherwise the bordered systems decide (so with couplings, where a certified count is the dense solve's in twice the working precision: on more than the 256 directions that this takes (`denseRows`), beside a wall's span on more than 48 (`denseFirst`), and where the diagonal lies further below the norm than that precision resolves). A quadratic of at most 48 directions whose solve names a wall's span is solved densely in twice the working precision, the span unread, where its matrix's condition number allows (at most $\varepsilon$ over 64 of that precision's roundings, $2^{48}$ in double precision): a dual solve's small slots, whose right-hand sides then cost two substitutions each. A wall's span that the method without the option refuses is refused (§2.8). A wall's span beside rule parts is the merged solve's alone: where it declines that, the solve is refused by name, with the reason. A part of $\mathbf{A}$ that is not finite is refused as by every direct method. On a device the factored form's solve stays where the quadratic's arrays are; a wall's span, rule parts and the dense solve of a small quadratic are the host's, and the quadratic is brought there whole at each of their setups. The limits named here are options, each a cost and none a tolerance: `raisedRows` (256), `denseFirst` (48), `denseRows` (256), `heldTerms` ($2^{24}$) and `heldEntries` (2), of `InertiaCount` and `DirectEigen` too, whose setups and checks are shared only between methods of the same limits; and `extendedWork` ($2^{23}$ multiplications), the most that the solve of the whole quadratic in an extended type without hardware may take where a solution is left unsettled, with `merged` or without it.
- `ConjugateGradient(T; tolerance, maxIterations, curvatureTolerance, preconditioner, pointwise, stiffness, coreTolerance, preconditionerColumns, complement, complementRounds, complementContraction, complementColumns)`: products only, preconditioned by default (`preconditioner = :auto`) by $\lvert\mathbf{D}\rvert$ where $\mathbf{D}\succ 0$ and by nothing otherwise, since $\lvert\mathbf{D}\rvert$ slows the iteration where a diagonal has entries of both signs (developer notes §7, "The preconditioner"); `:diagonal` takes $\lvert\mathbf{D}\rvert$ always, `:none` nothing. The factored columns whose share of $\mathbf{A}$, $`\lvert\Lambda_{i}\rvert\lVert\mathbf{u}_{i}\rVert^{2}`$ in the compression of the direct methods, is at least `stiffness` $=1/\sqrt{\varepsilon}$ times $d_{\max}$ are held as the equalities they are in the limit, with their finite cores, on a basis of them where they depend on each other: the solution along them comes from a small exact system, the iteration runs on their complement with the preconditioner held to it and no product through them, and `solve(q)` keeps their offsets factored (developer notes §7, "Stiff columns held"; the result's `details.stiffColumns` counts them). A negative eigenvalue of that small system is a negative curvature of $\mathbf{A}$, returned as `:negativeCurvature` with its direction before any iteration. `stiffness = Inf` turns this off. On a quadratic held to equalities (§2.8), the preconditioner is held to the equalities' directions, as the operator is held: the inverse of $\mathbf{M}$ on the directions and $1/\sigma$ on the equalities' span, made from applications of $\mathbf{M}^{-1}$ alone, so that neither the span nor $\sigma$ enters the iteration (developer notes §7, "The preconditioner held to the directions"). Where the equalities' columns, scaled by $\mathbf{M}^{-1}$, are dependent to rounding there is no such inverse: the iteration then runs without a preconditioner, and the result's `details.preconditioner` is `:refused`. `preconditionerColumns` keeps columns of the factored part in the preconditioner beside the pointwise part $\mathbf{P}$ (developer notes §7, "Columns in the preconditioner"): $`\mathbf{M} = \mathbf{P} + \mathbf{U}_{1}\boldsymbol{\Lambda}_{1}\mathbf{U}_{1}^{\dagger}`$ with columns of the direct methods' compression, applied by the direct solve of that thinned quadratic. `:positive` keeps every column of positive core value, with which $\mathbf{M}\succeq\mathbf{A}$ and the iteration takes about one step for each negative column left out; `:stiff` those the stiffness test calls stiff; a number keeps that many, the positive ones first and the larger shares first among them (0: $\mathbf{P}$ alone); `:none`, the default, is the pointwise part's preconditioner as above. $\mathbf{P}$ enters signed, and $\mathbf{M}$ is taken only under counts: of no eigenvalue within the direct solve's window of zero, so that it has an inverse, and of no negative eigenvalue, or, held to equalities, of none on their directions, where a diagonal with negative entries serves once the equalities and the kept columns take them. The result's `details.preconditionerColumns` holds the number kept and $\mathbf{M}$'s count of negative eigenvalues, or `:refused`, and a refused solve is the solve without the option.
  `complement = true` (off by default) holds every factored column instead, with the equalities', a wall's span and the directions to deflate: their block is solved in twice the working precision, the iteration runs on the complement of their span, where no core acts, and rounds on the errors of the stored quadratic refine the solution, which is then right to a few roundings whatever the cores, beside rule parts and equalities too (developer notes §7, "The columns' complement"). `tolerance` is there the estimate of the solution's relative error up to which it is `:converged`, `:unsettled` beyond, and the result's `details.complement` holds the columns held (`columns`, `named` of them by the caller), the set-up's products, the rounds kept and the estimate. It takes more products, and its memory grows with the rows times the columns and its time with the rows times their square: it is for few columns, and takes at most `complementColumns` (128), the equalities' and the named ones with them, each counted as often as it is given. On blocks that nothing joins the solve goes chunk by chunk, and the limit is each chunk's (below). Up to 128 a solve takes at most about ten times as long as without the option where a third of the cores or more are stiff, and 16 to 330 times where none is (developer notes §9, "The columns' complement in the package"). `complementRounds` (3, at least 1) is the most rounds on the stored errors, and `complementContraction` (1/64, between 0 and 1) the part of its own solution that a run of the iteration after the first may leave where $\mathbf{K}$ is nearly singular (developer notes §7, *A poor span very near the wall*). What it does not take (no column at all, more than `complementColumns`, the high-precision types, couplings or rule parts on a device) is solved as without it, and the result then has no such entry.
  Where the solve holds columns, the stiff ones or with `complement` every one, and the blocks fall into chunks that nothing joins (§4.5), each chunk is solved as a quadratic of its own, so that the cost grows with the number of blocks and not with its square. The chunks are the `plan`'s, or without one the package's own; `details.chunks` counts them, `iterations` and `products` are the most that any chunk took, and the residual is the whole quadratic's (developer notes §7, "Held columns by the chunks"). With `deflation`, a `wall`, equalities, rule parts or through a kept setup the solve stays whole.

`deflation` (a vector or an $n\times k$ matrix, keyword of `solve` and `solve!`) names directions for conjugate gradients to deflate: the bottom of $\mathbf{A}$'s spectrum, which they otherwise resolve by rounding, such as the fields of the wall sources at a nearby point.
The solve takes the Ritz vectors of $\mathbf{A}$ in their span ($k$ products), keeps those whose curvature it resolves, and ends at once with `:negativeCurvature` on one of negative curvature; it converges to the same solution in fewer iterations (developer notes §7). The direct method ignores it.

`wall` (a vector or an $n\times K$ matrix of independent columns, keyword of `solve`, `solve!`, `definiteCheck` and `definiteCheck!`, and of the operations on a Lagrangian's slot, §6.3) names the wall's span, the near-null space of $\mathbf{A}$, such as the span of the wall sources' fields at a nearby point, for the direct methods to eliminate (developer notes §6, "The wall's span eliminated").
With $\mathbf{Z}$ an orthonormal basis of its columns, they run on $\mathbf{A}$ held to the span's complement, $`\mathbf{Z}^{\dagger}\mathbf{x} = \mathbf{0}`$ ($K$ equalities more, held as §2.8's are), which keeps $\mathbf{A}$'s spectrum but the wall's, and take the span by its $K\times K$ Schur complement, formed and diagonalized in the extended precision.
A solve near the wall is then accurate to the rounding of $\mathbf{A}$ where the structured path alone can lose the solution's part along the span, and a count is the complement's with the Schur complement's inertia, certified, so that `DirectEigen`'s bracket resolves $\lambda_{\min}$ at the wall where the structured counts alone leave it undecided.
The elimination is exact for any span, so the columns need not be the wall's own: what they must do is leave no near-null direction in their complement, which a direction turned from the wall's by a tenth of a radian does, and so does a span with columns the wall does not need (developer notes §6, measured).
`DirectEigen`'s check with a span is certified whatever the span, and returns $\lambda_{\min}$'s vector also where it lies outside the span (a wall direction not yet named); its `iterations` are the counts of its search, two to seven with a span near the wall's and up to a few dozen with one that misses it, and `rng` draws the start of the iterate that finds such a vector (developer notes §6, "The walled check's search").
`ConjugateGradient` takes it too, and eliminates it as the direct solve does, its complement by products: the iteration runs on $\mathbf{A}$ held to the span's complement, whose spectrum lies above the wall's whatever the span's accuracy, and the span's part comes from the same Schur complement, from one solve of the span's fields there, $K$ columns more (developer notes §7, "The wall's span by products"). Its result's `details.wall` holds the span's rank, the Schur complement's eigenvalues `θ`, that solve's record (`spanSolve`) and what it left of the span's coupling to its complement (`coupling`); a negative `θ` is a negative curvature of $\mathbf{A}$, returned as `:negativeCurvature` with its direction (one within its rounding gives `:unresolvedCurvature`, and one that is zero or not finite `:singular`). Stiff columns are held first, as without a span (`stiffness`; `details.stiffColumns`), and the span is then eliminated on their directions, its columns taken onto them: `θ` is the Schur complement's spectrum on that span. The span's part is still formed in the span's own precision, from $\mathbf{A}$'s stored parts with the stiff columns among them, so that the solution keeps the wall's digits as it does without a stiff column (the notes' same section, *What it resolves*). `WallComplement` (§3.3) takes it as well, by products: it checks $\mathbf{A}$ held to the span's complement and bounds $\lambda_{\min}$ from that check, solves there and the span's Schur complement. The Lanczos checks ignore it. Beside rule parts the methods by products take it (`ConjugateGradient`, `WallComplement`), with the span's part formed in the working precision, which is all a rule's products give: the span then spares the iteration the wall's directions, but the solution keeps the error of a solve without one, $`\varepsilon\lVert\mathbf{A}\rVert/\lambda_{\min}`$; the direct methods refuse a span there, by name (developer notes §6, "The span's part in the working precision"). A quadratic held to equalities (§2.8) takes it on $\mathcal{S}$, where its wall is: the columns are projected onto $\mathcal{S}$'s directions, and one that the equalities' columns span, which names no direction there, is refused.

With rule parts `DirectSolve` takes three more options, `ruleTolerance`, `ruleIterations` and `ruleRefinementSteps`, for the rules without a factorization (§7.3), and one more that `DirectEigen` and `InertiaCount` take too, `ruleSchurLimit`, for a complex rule on a mixed layout (§7.6).

```julia
λ = [20.0, 20.0, 20.0]
L0 = Quad.weightedSum([1.0, 1.0], [objective,
                                    Quad.Quadratic(3; b = λ ./ 2, D = λ)])
result = Quad.solve(L0)
result.status, result.negativeCount           # (:converged, 0)
dual = Quad.evaluate(L0, result.x)            # D(λ) = 13.786407766990287, ≥ 0
cg = Quad.solve(L0; method = Quad.ConjugateGradient())
cg.x ≈ result.x, cg.iterations                # (true, 2): rank r takes r + 1
fields = Quad.solve(L0, [1.0 0.0; 0.0 1.0; 0.0 0.0])
size(fields.x)                                # A⁻¹W: (3, 2)
deflated = Quad.solve(L0, [1.0 0.0; 0.0 1.0; 0.0 0.0];
                      method = Quad.ConjugateGradient(), deflation = cg.x)
deflated.x ≈ fields.x                         # true
walled = Quad.solve(L0, [1.0 0.0; 0.0 1.0; 0.0 0.0]; wall = [1.0, 1.0, 1.0])
walled.x ≈ fields.x                           # true: exact for any span
```

A stiff core beside the others, by products as they are and on the columns' complement:

```julia
stiff = Quad.Quadratic(4; b = ones(4), D = [1.0, 2.0, 3.0, 4.0],
                       lowRank = Quad.LowRank([1.0 0.0; 1.0 1.0; 1.0 1.0;
                                               1.0 -1.0], [0.0, 0.0],
                                              [1e10 0.0; 0.0 1.0]))
exact = Quad.solve(stiff).x
held = Quad.solve(stiff; method = Quad.ConjugateGradient(; complement = true))
held.x ≈ exact, held.details.complement.columns     # (true, 2)
```

### 3.2 Reading a `SolveResult`: the statuses

The status says what `x` is; read it before using `x`:

| status | method | meaning |
|---|---|---|
| `:converged` | both | `x` solves the system to `residual`; it certifies definiteness only through the direct method's counts (not with `statusCounts = false`, nor for a rule without counts, nor for conjugate gradients) |
| `:unsettled` | direct | the terms of `x` cancel, and its refinement did not settle it (below): `x` may be off by far more than `residual` says; with `merged`, a solution that the rounds leave open (a residual above $16\varepsilon$, or a sum that cancels by more than they settle) and that the extended type's solve does not take; `ConjugateGradient` with `complement`, a solution whose estimated relative error the rounds leave above `tolerance` |
| `:notConcave` | direct | $\mathbf{A}$ has a negative eigenvalue below the window: `x` is a stationary point, a saddle, not a maximizer |
| `:singular` | both | direct: an eigenvalue within $\mathtt{singularTolerance}\cdot d_{\max}$ of zero, a breakdown (`x` is then NaN), or residuals that are not finite; conjugate gradients: a right-hand side that is not finite (`x` is NaN), or a solution that is not (an overflow on the way) |
| `:negativeCurvature` | conjugate gradients | a direction $\mathbf{p}$ with $\mathbf{p}^{\dagger}\mathbf{A}\mathbf{p} \lt 0$ beyond the products' rounding was met, returned in `direction` (a free candidate wall source): $\mathbf{A}$ is not positive definite; `x` is the iterate reached |
| `:unresolvedCurvature` | conjugate gradients | a direction whose curvature $\mathbf{p}^{\dagger}\mathbf{A}\mathbf{p}$ is zero to the products' rounding (`curvatureTolerance` times the scale, developer notes §7): it proves nothing either way, no `direction` is returned, and `x` is the iterate reached; or a column whose $\mathbf{r}^{\dagger}\mathbf{M}^{-1}\mathbf{r}$ is not positive, which the preconditioner does not resolve |
| `:maxIterations` | conjugate gradients; direct with a rule solved by MINRES | the iterations ran out; `x` is the iterate reached |

```julia
saddle = Quad.Quadratic(2; b = [1.0, 2.0], D = [1.0, -1.0])   # A = diag(1, −1)
r = Quad.solve(saddle)
r.status, r.x, r.negativeCount                # (:notConcave, [1.0, -2.0], 1)
rcg = Quad.solve(saddle; method = Quad.ConjugateGradient())
rcg.status, rcg.direction                     # (:negativeCurvature, [0.4472135954999579, 0.8944271909999159])
flat = Quad.Quadratic(2; b = [1.0, 1.0], D = [1.0, -1.0])     # pᴴAp = 0
Quad.solve(flat; method = Quad.ConjugateGradient()).status   # :unresolvedCurvature
Quad.solve(Quad.Quadratic(2)).status          # :singular: A = 0
```

- **!** For a quadratic held to equalities (§2.8) every entry is stated on $\mathcal{S}$: `x` is the maximizer over it (the fields, $`\mathbf{Z}(\mathbf{Z}^{\dagger}\mathbf{A}\mathbf{Z})^{-1}\mathbf{Z}^{\dagger}\mathbf{W}`$ for a basis $\mathbf{Z}$ of its directions), `residual` that of the error projected onto its directions, `negativeCount` and the status the counts of $\mathbf{A}$ restricted to them, and `equalityError` the largest $`\lvert\mathbf{F}^{\dagger}\mathbf{x} + \boldsymbol{\varphi}\rvert`$, the equalities' own error. A check's eigenvector is a direction of $\mathcal{S}$, with $`\lVert\mathbf{F}^{\dagger}\mathbf{w}\rVert_{\infty}`$ in `details.equalityError`.
- **!** Where stiff columns of different factor groups depend on each other (a constraint across the blocks beside constraints on single ones), their terms may pull against each other with far more than the solution holds, and the working precision loses `x` to them under a residual at its rounding. The direct methods see that and refine `x` with its errors in twice the working precision, or solve the whole system in it, a Float32 quadratic in Float64; and so they do where `residual` stays above $16\varepsilon$, as where `x` lies along stiff columns alone. `details.refinement` then holds, for the solutions that were refined, the `cancellation` (the terms' size over what holds `x`), the `rounds` and the `outcome`: `:settled` or `:extended`, `x` either way as right as the working precision is where no terms cancel (to about $\varepsilon$, and to $\varepsilon d/\lambda$ along a direction that $\mathbf{A}$ holds by $\lambda$, less than its diagonal part's $d$), or `:unsettled`, `x` only as near as the rounds brought it. The residual may be at its rounding in every case; the status is `:unsettled` where it would be `:converged`, which cores of opposite signs on shared columns have been seen to do, and columns of two groups that agree at a stiffness near $1/\varepsilon$, both in programs too large to be solved in twice the precision (developer notes §6, "Terms that cancel"). Conjugate gradients hold such columns together, and in Float32 solve in Float64 where they cannot (`:extended`).
- Within a factor group the cores may cancel, or lie far apart on columns that depend on each other: cores of opposite signs on columns near each other, or a light column in the span of heavy ones whose core is singular, or nearly. The solves and checks read that from the sizes of the terms of the group's core on a basis of its columns, and form and factor the core in twice the working precision there, so that `x`, the fields and the counts are the given group's (developer notes §6, "The columns' basis", *The core where its terms cancel*). **!** In Float32 a solve still loses digits between factors that lie more than some ten decades apart (`x` is off by $10^{-4}$ where a heavy core of $2^{40}$ stands beside a light one of 8): solve such a quadratic in Float64.
- **!** `DirectSolve(T; statusCounts = false)` skips the count behind the status and reports the count at zero only (`negativeCount`), with `x` bit for bit; a dual step that checks definiteness separately takes it (§5.4). The status is then `:converged` even where $\mathbf{A}$ is indefinite: read `negativeCount`.
- **!** A method built without `T` has Float64 tolerances: `ConjugateGradient()` asks a Float32 problem for a residual of about $4\times 10^{-11}$, below what Float32 resolves, so it iterates longer than it needs to, up to `maxIterations`. Build methods for the problem's type, `ConjugateGradient(Float32)`, as the defaults of `solve` and `definiteCheck` do.
- **!** Without stiff columns to hold, conjugate gradients form $\mathbf{b} - \mathbf{U}\mathbf{C}\boldsymbol{\beta}$ explicitly, and so lose the precision that the factored offset keeps when offsets are large (subset sum at large weights); the direct method keeps it (developer notes §7).

### 3.3 `definiteCheck`: the minimum eigenvalue

`definiteCheck(q; method, warmStart, rng, workspace, plan, wall)`, with `method` an `EigenMethod`, is the minimum eigenvalue of $\mathbf{A}$ and its eigenvector: $q$ is concave exactly when $\mathbf{A}\succeq 0$, and the eigenvector at the wall is the wall direction, a candidate wall source. `rng` draws the methods' random starts (`Xoshiro(0)` by default, so that a check repeats exactly).
It returns an `EigenResult`: `λ`, `w` (a unit eigenvector), `residual` ($\lVert\mathbf{A}\mathbf{w} - \lambda\mathbf{w}\rVert/\lVert\mathbf{A}\rVert$), `status` (`:converged`, `:stagnated` or `:maxIterations`; `InertiaCount`'s below), `iterations`, `products`, `negativeCount`, `factorizationError`, `coreRank` and `bracket`, the bounds on $\lambda_{\min}$ that the method certifies, `details`, a method's counts of its own work (empty for most), and `reformations`, as `SolveResult`'s, for the counts of `DirectEigen`, `InertiaCount` and `ShiftInvertDavidson`.

- `DirectEigen(T; tolerance, maxBisections, inverseIterations, smallDiagonal, smallPivot, coreTolerance, pointwise, merged, raisedRows, openReach, clusterColumns, denseFirst, denseRows, heldTerms, heldEntries)`: bisection on exact eigenvalue counts, then inverse iteration; $\lambda_{\min}$ to relative accuracy even on graded problems (developer notes §6). The default, except where a rule's counts fail, a rule known only by its products or, on a mixed quadratic, one that factors proper parameters only where the counts cannot keep its parameter proper (`CertifiedDavidson`, §7.3, §7.6), and with a rule over variable fields (§7.2) or equalities beside rule parts (§2.8), where it is `PreconditionedLanczos`.

  `DirectEigen(T; merged = true)` searches on the points of the merged solve (§3.1; developer notes §6, "The least eigenvalue by merged points"), and is not the default. The columns are factored once; at each shift a point gives a certified count and the next vector, so that a few points, seven to fifteen as a rule, take the place of some fifty counts, and a count that a point leaves open is taken in twice the working precision. The result is as without the option, its bracket for the quadratic as it is stored. `details.merged` says what the points took, and in `resolved` whether the bracket closed to `tolerance`. The search's limits are options: `raisedRows` (1024), the most rows that a shift's point raises, a shift beyond it having no point (`details.merged.declined` lists such shifts, whose counts are the elimination's or the dense one's; where that leaves the search no certified count the check is the bordered systems'); `openReach` (2.5), how far beside an eigenvalue the search counts once a count has stayed open, in units of the certificate's interval there; and `clusterColumns` (8), the most columns of a block that encloses a cluster. What the points do not serve goes to the bordered systems, with their result: rule parts, a block plan's chunks, an element type beyond Float32, Float64 and their complex types, a quadratic without factor columns, and couplings on more than 256 free rows (`denseRows`; the merged solve's `denseFirst`, `heldTerms` and `heldEntries` are options here as well).
- `PreconditionedLanczos(T; blockSize, tolerance, krylovDimension, maxIterations, innerTolerance, preconditioner, smallDiagonal, smallPivot, pointwise, signCounts, singularTolerance)`: products only, with a congruence built from the structure and a confirming run that certifies nothing lies below; `warmStart` (a vector or a block) starts it (developer notes §7). Where its certified bracket meets the window $\pm\mathtt{singularTolerance}\cdot d_{\max}$, which products cannot resolve when $d_{\max}\ll\lVert\mathbf{A}\rVert$ (its upper end, a Rayleigh quotient, to within a product's rounding, $100\varepsilon\lVert\mathbf{A}\rVert$), the direct method's structured counts decide the sign (`signCounts = true`), as `InertiaCount` would, and set `negativeCount` and `coreRank`. On a quadratic held to equalities (§2.8), the congruence is held to the equalities' directions: the scaled span is taken off each product and given the value 1, so that neither the span nor its value $\sigma$ sets the run's norm, and with it the rounding of the confirming test (developer notes §7, "Lanczos's congruence held"). Where the scaled columns are dependent to rounding the run goes without a congruence, and the result's `details.preconditioner` is `:refused`. The check on the wall's complement and the split's first run take it through the method they are given.
- `SplitLanczos(T; lanczos, clusterRatio, augmentations, tightness, roundingUnits, lanczosFirst)`: products only, with a lower end tight relative to $\lambda_{\min}$, where Lanczos's is resolved only relative to $\lVert\mathbf{A}\rVert$: a cluster of directions at the bottom (Lanczos's eigenvector and the soft directions of `warmStart`, such as a dual loop's fields, and the directions they miss) is lifted out of the way, a Lanczos run on the lifted operator bounds the rest of the spectrum below by $\gamma$, and $`\lambda_{\min}\geq\ell\approx\theta_{1} - \lVert\mathbf{b}_{1}\rVert^{2}/(\gamma - \theta_{1})`$ (developer notes §7). At about twice Lanczos's products it certifies $\lambda_{\min}$ to a few hundred $\varepsilon\lVert\mathbf{A}\rVert$; its `details.split` carries the split, which `certificates` uses for the dual's correction (§6.3). With `lanczosFirst = true` (a switch, off by default) the cluster of Lanczos's eigenvector alone is tried for one round before the warm start's: inside a wall, where the warm start's soft directions are far from eigenvectors, that round is tight at a fraction of the products, while its certificate carries less far where several eigenvalues near the bottom close in (developer notes §7, "Lanczos's vector first"). `details.split.seeded` says how the warm start's cluster ended, `:tight`, `:loose`, or `:none` where it formed no bound (no warm start, a first round tight before it, or a Ritz value within the allowance), by which a loop can choose the order of its next checks.
- `CarriedSplit(fresh, from, moved; share, foldLoss)`: the split's certificate carried from a nearby operator, for a loop that checks one point after another (developer notes §7, "The carried split"). `from` is the result of a check whose split certified an operator $\mathbf{A}'$ (a `SplitLanczos` check's, or a carried one's), and `moved` bounds the largest decrease since, $\mathbf{A} - \mathbf{A}'\succeq -\mathtt{moved}\cdot\mathbf{I}$, rounding included: for a change with a structure, `-spectrumBounds(change)[1]`, a bound where `hasNormBound(change)` (§2.5). The certified cluster's products (one per vector), and where they do not decide the warm start's directions and a few residuals, bracket $\lambda_{\min}$ on either side of zero with no Lanczos run: a check stands where the bracket is within $1 - \mathtt{share}$ (a half) of $\lvert\lambda\rvert$, beyond the wall as inside it. Where the carried bound is spent, one lifted run refreshes it; where that decides nothing either, the check is `fresh`'s, a `SplitLanczos`. `details.split.start` says which (`:carried`, `:refreshed`, or the fresh split's label), and the result's split is the certificate for the next check.
- `WallComplement(T; inner, solver, roundingUnits)`: products only, for a check given the wall's span (`wall`, as the direct methods take it; developer notes §7, "The check on the wall's complement"). $\mathbf{A}$ held to the span's complement, $\mathbf{B}$, is checked by `inner` (a `PreconditionedLanczos` without its sign counts, by default, or a `SplitLanczos`): its bottom lies above the wall's eigenvalues, where a check's resolution relative to $\lVert\mathbf{A}\rVert$ costs little, and it certifies $`\ell_{B}\leq\lambda_{\min}(\mathbf{B})`$. `solver`'s solves on the complement (conjugate gradients, by default; `nothing` for none) correct the span's basis $\mathbf{Z}$ to $`\tilde{\mathbf{V}} = \mathbf{Z} - \mathbf{B}^{-1}\Pi\mathbf{A}\mathbf{Z}`$, and $\lambda_{\min}\geq\mu$ for the largest $\mu$ below $\ell_{B}$ found with $`\tilde{\mathbf{V}}^{\dagger}\mathbf{A}\tilde{\mathbf{V}} - \mu\tilde{\mathbf{V}}^{\dagger}\tilde{\mathbf{V}} - \mathbf{H}^{\dagger}\mathbf{H}/(\ell_{B} - \mu)\succeq 0`$, $`\mathbf{H} = \Pi(\mathbf{A} - \mu)\tilde{\mathbf{V}}`$, with allowances for the products' rounding. The bound holds for any span and any accuracy of the solves, which set only its tightness. The solves make $\tilde{\mathbf{V}}$'s span $\mathbf{A}^{-1}$ applied to the span's, a step of inverse iteration: a span that holds the soft directions even weakly makes the bound tight, and only one nearly orthogonal to them leaves $\lambda_{\min}$ to the complement's check, whose upper end and vector are then the result's. Without `wall` it is `inner`'s check, bit for bit. `details.wallComplement` holds the complement's bracket (`ℓB`, `θB`), the span's Ritz value `θV`, the solves' work, the complement's vector, and `fallback`, `:none` where the bound was formed and otherwise why the result is `inner`'s check of $\mathbf{A}$ itself (`:complement` where the complement's check decides neither sign of $\mathbf{B}$; `:span` for a span of every direction; `:basis`; `:norm`). A quadratic held to equalities of its own (§2.8) takes the span on $\mathcal{S}$, as the direct methods do: the bound is one on $\lambda_{\min}$ of $\mathbf{A}$ on $\mathcal{S}$'s directions.
- `InertiaCount(T; above, singularTolerance, smallDiagonal, smallPivot, coreTolerance, pointwise, merged, amplification, raisedRows, denseFirst, denseRows, heldTerms, heldEntries)`: one or two counts around zero, the status `:definite`, `:singular` or `:notConcave` (`:singular` too where a count that would decide is not certified, below), and no eigenpair (`λ` and `w` are `nothing`); much cheaper when no wall direction is needed. With `above`, a number, `:definite` says that $\lambda_{\min}$ reaches it: the first count is taken there where it lies above the window, which certifies a bound on $\lambda_{\min}$ known from another check (§6.4).
  `InertiaCount(T; merged = true)` takes its counts from the merged solve (§3.1): certified for the quadratic as given, with the same shifts, statuses and bracket. A Lagrangian's slot that a merged `DirectSolve` solved is checked from the `setup` of that solve, `definiteCheck!(L, k; method, setup)`, with no pass over the rows within the window, so that the check costs next to nothing beside the solve; without such a setup the point is made for the check. The result's `details.merged` says that these counts decided. What they do not decide goes to the bordered systems, with their result: rule parts, a block plan's chunks (the caller's, or the package's own with a border, as for the solve), equalities over parts that would be apart without them, beyond a size (as for the solve, by the same rule), an element type beyond Float32, Float64 and their complex types, and a verdict that a count which is not certified would leave open. The merged solve's limits are its options as they are `DirectSolve`'s.
- `TwoPathDavidson(T; …)`: for quadratics with rule parts, from the rules' products and preconditioners (§7.3).
- `ShiftInvertDavidson(T; …)`, experimental: Davidson on full vectors whose directions solve with $\mathbf{A} - \sigma$ through the direct methods' elimination, inexactly (MINRES on a rule block) or exactly (with a rule's factorization, or without rule parts, when its vector and one certified count above $\lambda_{\min}$ give a certified bracket); it holds equalities, and starts from the wall's span where `wall` names one; for quadratics with rule parts above all (§7.3).

```julia
check = Quad.definiteCheck(L0)
check.λ > 0, check.bracket[1] > 0             # (true, true): certified ≻ 0
lanczos = Quad.definiteCheck(L0; method = Quad.PreconditionedLanczos())
lanczos.λ ≈ check.λ                           # true
split = Quad.definiteCheck(L0; method = Quad.SplitLanczos())
split.λ ≈ check.λ, split.bracket[1] > 0       # (true, true)
change = Quad.Quadratic(3; D = [-0.5, 0.25, 0.0])   # L0 moves, down by ≤ 0.5
moved = -Quad.spectrumBounds(change)[1]       # 0.5
carry = Quad.CarriedSplit(Quad.SplitLanczos(), split, moved)
next = Quad.definiteCheck(Quad.weightedSum([1.0, 1.0], [L0, change]);
                          method = carry)
next.details.split.start, next.products       # (:carried, 1)
next.bracket[1] > 0                           # true: certified ≻ 0
indefinite = Quad.weightedSum([1.0, 1.0], [objective,
                              Quad.Quadratic(3; D = [-30.0, 20.0, 20.0])])
Quad.definiteCheck(indefinite).λ < 0          # true: not concave
counts = Quad.definiteCheck(indefinite; method = Quad.InertiaCount())
counts.status, counts.λ                       # (:notConcave, nothing)
```

- **!** Without a diagonal (or with one that is identically zero) and without couplings, $\mathbf{A} = \mathbf{U}\mathbf{C}\mathbf{U}^{\dagger}$ alone, `DirectEigen` reads the nonzero eigenvalues off a small eigenproblem of the order of the columns instead of bisecting: they round at $\varepsilon$ times $`\lVert\mathbf{U}\lvert\mathbf{C}\rvert\mathbf{U}^{\dagger}\rVert`$, the scale of what the cores' signs cancel, so its `bracket` is `λ` $\mp 100\varepsilon$ times that (of zero width only for $\lambda_{\min} = 0$ exactly). Where that does not resolve a small eigenvalue beside a large one of the other sign, hyperbolic Jacobi gives it to its own relative accuracy, about $\varepsilon$ times the condition of the columns, and the bracket says so. Its `negativeCount` is exact when the columns are independent: by Sylvester's law $\mathbf{A}$ then has the core's inertia (developer notes §6, "Without a diagonal: hyperbolic Jacobi").
- **!** The certificate is the `bracket`, not `λ` alone: `DirectEigen` certifies $\lambda_{\min}\in$ `bracket` by counts, each certified against its factorization's rounding and the rounding with which its bordered system was formed (in the working precision, or formed again in the extended one where that certificate fails at an order of at most 200: `reformations`), so that the bracket holds $\lambda_{\min}$ of the compressed factored part as stored, and $\lambda_{\min}$ of $\mathbf{A}$ to within that compression's rounding, a few $\varepsilon d_{\max}$ (measured: up to 40, where the factored part is $10^{7}$ times $d_{\max}$); beside couplings a count is that of the pointwise part as factored (§4.2), whose backward error is reported beside it, `factorizationError`, and not held by it, so that the bracket holds $\lambda_{\min}$ of $\mathbf{A}$ to within about that error times $`\lVert\mathbf{P} - \sigma\rVert`$ besides, and a count at a shift nearer to an eigenvalue than that can be certain and off by that eigenvalue (measured: 0 for 1 at a shift $0.12\varepsilon\lVert\mathbf{A}\rVert$ above an eigenvalue, and the exact count at every shift farther than $100\varepsilon\lVert\mathbf{P}\rVert$ from one); beside rule parts a count holds for the error that each rule's factorization reports, and `DirectEigen` takes the bracket from its eigenvector, and `λ` with it (§7.3); where a count is not certified the bracket closes on the shifts it could not decide, wider than `tolerance`: about $\varepsilon\lVert\mathbf{A}\rVert$ around zero where the factored part dwarfs $d_{\max}$ near the wall, as on the dense path (`smallDiagonal = Inf`) with a stiff group, and the check then decides nothing within it (developer notes §6, "Certified counts", "The bordered matrix's formation"); `PreconditionedLanczos` certifies the lower end of its confirming run (−Inf without one), narrowed by the structured counts where they decided the sign, and its `λ` is a Rayleigh quotient, accurate to $\mathtt{tolerance}\cdot\lVert\mathbf{A}\rVert$ and no better, so that where the counts ran it can lie outside the bracket they certify (developer notes §7); `SplitLanczos` certifies its split's $\ell$, and its `λ` is the cluster's Rayleigh quotient, rounded at $\varepsilon\lVert\mathbf{A}\rVert$ (where its Lanczos run's counts certified a lower end above that quotient, the run's ends are its own, and `λ` the run's, within them); `CarriedSplit` certifies both ends of its bracket provided `moved` bounds the operator's decrease: with a claim below the true move its lower end certifies nothing, and only the upper end, a Rayleigh quotient of the operator checked, and a negative sign with it, still hold; `TwoPathDavidson`'s bracket is $(-\infty, \lambda)$ (Lanczos's, where its root search fails): from products, a positive `λ` certifies nothing; `ShiftInvertDavidson`'s too, unless its counts serve every rule (each factored, and on a mixed quadratic one that factors its complex form only within `ruleSchurLimit`, §7.6; or there are none), when both ends are certified, from its vector on the quadratic as stored and one certified count, as `DirectEigen`'s beside rule parts (§7.3).

### 3.4 Choosing a method

| need | method | needs from $q$ | certifies |
|---|---|---|---|
| $`\mathbf{x}_{\circledast}`$, precise | `DirectSolve` (default) | the structure | the status by exact counts |
| $`\mathbf{x}_{\circledast}`$, products only | `ConjugateGradient` | `applyA!` | nothing about definiteness |
| $\lambda_{\min}$ and the wall direction | `DirectEigen` (default) | the structure | $\lambda_{\min}$ in its bracket |
| $\lambda_{\min}$, products only | `PreconditionedLanczos` | `applyA!` | no eigenvalue below its confirming shift |
| $\lambda_{\min}$ near the wall, products only | `SplitLanczos` | `applyA!` | $\lambda_{\min}\geq\ell$, tight relative to it |
| $\lambda_{\min}$ at one point after another, products only | `CarriedSplit` | `applyA!`, the last check's split, a bound on the move | $\lambda_{\min}$ in its bracket, on either side of zero, if the move's bound holds |
| $\lambda_{\min}$ near the wall with its span known, products only | `WallComplement` | `applyA!`, the span (`wall`) | $\lambda_{\min}\geq\mu$, tight where the span holds the soft directions |
| definite or not, cheaply | `InertiaCount` | the structure | the sign, by counts |
| $\lambda_{\min}$ with rules known by products | `CertifiedDavidson` (default) | rule products | a negative eigenvalue, or definiteness by its certificate's lower bound |
| $\lambda_{\min}$ with rules known by products, from above | `TwoPathDavidson` | rule products | a negative eigenvalue, never definiteness |
| $\lambda_{\min}$ with rules that factor, in few factorizations | `ShiftInvertDavidson` (experimental) | rule products and factorizations | $\lambda_{\min}$ in its bracket, from its vector and one certified count |

The direct methods are the ground truth and work in $O(n)$ per count on diagonal-plus-factored quadratics; the iterative ones are for problems with no structure to factor (developer notes §6, §7).

A method is a value, and `withFields(method; changes...)` is the method with the named options replaced and every other one as it is, for a program that was given a method and changes one option of it:

```julia
method = Quad.ConjugateGradient(; maxIterations = 500)
loose = Quad.withFields(method; tolerance = 1e-6)
(loose.tolerance, loose.maxIterations)           # (1.0e-6, 500)
```

### 3.5 The linear algebra underneath

The dense work that remains once the structure is used (small factorizations, products with the directions) goes through one interface: `multiply` and `multiply!`, `innerProduct`, `solveLU` and `factorLU`, `solveTriangular` (a substitution with one triangle of a matrix), `choleskySolve`, `factorCholesky` (the factor itself, with whether the matrix was positive definite, where the solve throws), `isPositiveDefinite`, `columnQR` (Householder's factorization $\mathbf{A} = \mathbf{Q}\mathbf{R}$, thin or with the whole unitary factor), `hermitianEigen`, `hermitianEigenvalues` (the eigenvalues alone, where the vectors are not needed), `hermitianInertia`, and `singularDecomposition` with `singularValues` (the thin decomposition $`\mathbf{A} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^{\dagger}`$ of a matrix of any shape, and its values alone); `hermitianPart(H)` is $(\mathbf{H} + \mathbf{H}^{\dagger})/2$, which a product that is Hermitian but for its rounding is taken as before one of them.
Two routines work on the span of columns $\mathbf{X}$ through its Gram matrix $\mathbf{M} = \mathbf{X}^{\dagger}\mathbf{X}$, on the host: `gramRange(M; tolerance)` returns `(scale, B)` with the columns of $`\mathbf{X}\,\mathrm{diag}(\mathtt{scale})\,\mathbf{B}`$ orthonormal, the directions whose eigenvalue is at most `tolerance` times the largest dropped once every column has unit length, and `hermitianPencil(G, M; tolerance)` returns `(θ, C, dropped)`, the pencil $\mathbf{G}\mathbf{c} = \theta\mathbf{M}\mathbf{c}$ on that range with $`\mathbf{C}^{\dagger}\mathbf{M}\mathbf{C} = \mathbf{I}`$: the Ritz pairs of an operator on the span, from $`\mathbf{G} = \mathbf{X}^{\dagger}\mathbf{A}\mathbf{X}`$.
Each takes an optional first argument, the backend (a `LinearAlgebraBackend`), chosen otherwise by `linearAlgebraBackend(arrays...)` from the arrays and element types:

- `FaerBackend`: CPU arrays of machine floats, through the Rust library (the default where it is built);
- `LapackBackend`: the same through Julia's LinearAlgebra (BLAS and LAPACK; the default where the Rust library is not built);
- `DeviceBackend`: GPU arrays (products on the device, small factorizations on the host);
- `JuliaBackend`: everything else, in particular `Twice64` and `BigFloat`, by plain loops, as an independent reference. Machine floats whose element types differ (a real matrix with a complex one, single with double precision), or in an array that is not strided (a view through a vector of indices), go there too, without a word and several times slower: convert or copy them first.

`setCPUBackend!(backend)` chooses between faer and LAPACK for the whole process, and `cpuBackend()` says which is in use.
When the package loads, `QUADRATICS_CPU_BACKEND` (`faer` or `lapack`) chooses; without it, faer where its library is built and LAPACK where it is not (§1.1).

```julia
Quad.cpuBackend()                     # FaerBackend() where its library is built
Quad.linearAlgebraBackend(rand(3, 3)) === Quad.cpuBackend()       # true
Quad.linearAlgebraBackend(rand(Quad.Twice64, 3, 3))    # JuliaBackend()
Quad.hermitianInertia([1.0 0 0; 0 -2.0 0; 0 0 0])     # (i₊, i₋, i₀) = (1, 1, 1)
A = [4.0 1.0; 1.0 3.0]
Quad.solveLU(A, [1.0, 2.0]) ≈ A \ [1.0, 2.0]  # true
F = Quad.factorLU(A)                          # an LUFactorization, to reuse
Quad.solveLU(F, [1.0, 2.0]) == Quad.solveLU(A, [1.0, 2.0])   # true, bit for bit
Quad.choleskySolve(A, [1.0, 2.0]) ≈ A \ [1.0, 2.0]    # true
Quad.solveTriangular(A, [4.0, 7.0]) ≈ [1.0, 2.0]      # true: A's lower triangle
Quad.solveTriangular(A, [6.0, 6.0]; upper = true) ≈ [1.0, 2.0]    # true: its upper one
lower, definite = Quad.factorCholesky(A)      # A = LLᴴ, L lower triangular
lower * lower' ≈ A, definite, Quad.factorCholesky(-A)[2]   # (true, true, false)
Q, R = Quad.columnQR([3.0 1.0; 4.0 1.0; 0.0 1.0])     # 3 × 2: Q thin, R 2 × 2
Q * R ≈ [3.0 1.0; 4.0 1.0; 0.0 1.0], R[1, 1] ≈ 5.0    # (true, true): ‖a₁‖ = 5
size(first(Quad.columnQR([3.0 1.0; 4.0 1.0; 0.0 1.0]; full = true)))   # (3, 3)
U, σ, V = Quad.singularDecomposition([3.0 0.0; 0.0 4.0; 0.0 0.0])  # 3 × 2: thin
σ ≈ [4.0, 3.0], size(U), U * Diagonal(σ) * V' ≈ [3.0 0.0; 0.0 4.0; 0.0 0.0]   # (true, (3, 2), true)
Quad.singularValues([3.0 0.0; 0.0 4.0; 0.0 0.0]) ≈ σ    # true
Quad.isPositiveDefinite(A), first(Quad.hermitianEigen(A)) ≈ eigvals(A)   # (true, true)
Quad.multiply(Quad.JuliaBackend(), A, A) == A * A   # true
Quad.hermitianPart([4.0 2.0; 0.0 3.0]) == [4.0 1.0; 1.0 3.0]   # true
X = [1.0 1.0 2.0; 0.0 1.0 1.0; 0.0 0.0 0.0]   # the third column: the others' sum
scale, B = Quad.gramRange(X' * X; tolerance = 1e-12)
Q = (X .* scale') * B; Q' * Q ≈ I(2)          # true: two directions, orthonormal
θ, C, dropped = Quad.hermitianPencil(X' * Diagonal([1.0, 2.0, 3.0]) * X, X' * X;
                                     tolerance = 1e-12)
θ ≈ [1.0, 2.0], dropped                       # (true, 1)
Quad.innerProduct([1.0im, 2.0], [1.0, 1.0])   # conj(a)ᵀb = 2.0 - 1.0im
```

`Twice64` is twice Float64's precision: its arithmetic is MultiFloats.jl's two-word one, whose rounding is bounded (developer notes §8), with IEEE arithmetic's infinities, zeros and NaN as `Float64` has them, and it converts and prints as any real type. `extendedType(T)` is the type with twice `T`'s precision, in which the package computes what `T`'s rounding would decide: `Float64` for `Float32`, `Twice64` for `Float64`, `BigFloat` beyond, and the complex type of a complex type's parts.
A quadratic in `Twice64` or `BigFloat` takes the reference pipeline throughout, which is how the tests check the machine-float results. `Quadratic{T}(q)` converts one to the element type `T`: a copy of every part as it is stored, exact in a wider type, each number rounded once in a narrower one, a rule term's rule shared and its parameter converted; a complex quadratic has no real copy.

```julia
q64 = Quad.Quadratic{Quad.Twice64}(q)         # §2.1's, in twice the precision
Quad.solve(q64).x                             # [0.5, 0.0, -1.0] in Twice64
```

- **!** `hermitianEigen`, `hermitianEigenvalues`, `hermitianInertia`, `choleskySolve`, `factorCholesky` and `isPositiveDefinite` read only the lower triangle; eigenvalues come in nondecreasing order.
- **!** `solveLU` throws `SingularException` only on an exactly zero pivot or a non-finite solution: it does not estimate the condition number.
- **!** `solveTriangular(A, B; upper = false, adjoint = false, unit = false)` reads one triangle of `A`, the lower one unless `upper = true`, and never the other, so a factor stored beside another serves as it is; `adjoint = true` solves with that triangle's adjoint, and `unit = true` takes its diagonal for ones without reading it. It throws `SingularException` at an exactly zero entry of the diagonal and returns a solution that overflows as it is.
- **!** `singularDecomposition(A)` returns `(U, σ, V)` with $k = \min(m, n)$ columns in `U` and `V`, orthonormal also where a singular value is zero, and the values in nonincreasing order: the first is the largest, where `hermitianEigen`'s first is the least.
- **!** `factorLU` of a singular matrix does not throw; the solves with its factorization do. A right-hand side must convert to the factorization's element type: a complex one needs the matrix factored as complex.
- **!** `hermitianInertia` of a matrix with an entry that is not finite is whatever each backend's pivots give, three different answers for one matrix: check that the matrix is finite first, as the solvers' counts do.
- **!** The reference pipeline is slow by design (written for clarity): a Twice64 eigendecomposition of order 100 takes about 0.2 s.

## 4. Blocks, couplings and placement

### 4.1 Blocks and factor groups on blocks

The variable splits into blocks, one per optimization variable (a design variable and its auxiliaries): `blockSizes` in the constructor, one block by default.
`x`, `b` and `D` stay flat over all blocks; `blockCount`, `blockRange` and `blockView` address them, and `BlockLayout` is the layout itself (`q.layout`).
A factor group lives on some of the blocks, its `support`: its directions hold only those blocks' rows, stacked in block order.

```julia
qb = Quad.Quadratic(5; D = ones(5), blockSizes = [3, 2],
                    lowRank = Quad.LowRank([1.0, 2.0], 0.0; support = [2]))
Quad.blockCount(qb), Quad.blockRange(qb, 2)   # (2, 4:5)
xb = collect(1.0:5.0)
Quad.blockView(xb, qb, 2)                     # [4.0, 5.0]
Quad.evaluate(qb, xb)                         # −Σxᵢ² − (4 + 10)² = -251.0
```

- **!** A group's `U` has the rows of its support only (here 2, not 5): give `LowRank` the support's rows, stacked in block order.

### 4.2 Pointwise couplings

`PointwiseCoupling(k, l, rows, cols, ξ)` couples blocks $k\neq l$ entry by entry, $`\mathbf{A}_{kl}[r_{i}, c_{i}] = \xi_{i}`$ and the mirror $\overline{\xi_{i}}$, so $q$ gains $-2\mathop{\mathrm{Re}}\sum_{i}\overline{x_{k}[r_{i}]}\thinspace\xi_{i}\thinspace x_{l}[c_{i}]$; `PointwiseCoupling(k, l, ξ)` is the identity map, as when an auxiliary copy $\mathbf{y}$ of $\mathbf{x}$ is coupled to it.
Couplings form components with the diagonal, and the solvers factor the pointwise part $\mathbf{P} = \mathbf{D} + \boldsymbol{\Xi}$ as $`\mathbf{P} - \sigma = \mathbf{T}\mathbf{D}_{T}\mathbf{T}^{\dagger}`$ (pairs in closed form, larger components by a sparse factorization; developer notes §5), with its backward error reported as `factorizationError`.
A certified count (`negativeCount`, a `bracket`'s ends) is certified for the pointwise part as factored: that error is beside the certificate, not inside it (§3.3).
`PointwiseStructure` is the structure of the components, built with the quadratic (`q.pointwise`), and `PointwiseFactorization(; pivotThreshold)` the option of every method that sets the factorization's pivoting.
With rule parts a coupling may attach to a rule's outputs, `PointwiseCoupling(…; ports)` (§7.2).

```julia
qc = Quad.Quadratic(6; b = ones(6), D = [2.0, 2, 2, 1, 1, 1],
                    blockSizes = [3, 3],
                    couplings = Quad.PointwiseCoupling(1, 2, fill(0.5, 3)))
qc.pointwise.coupled                          # 6 coupled coordinates, in 3 pairs
rc = Quad.solve(qc)
rc.x ≈ Quad.homogeneousMatrix(qc)[2:end, 2:end] \ -ones(6)   # true (A x = b)
rc.factorizationError < 1e-15                 # true
```

- **!** A coupling joins two *different* blocks; there are no couplings inside a block (put such a pair of coordinates in blocks of their own), and an index may appear once per coupling.
- **!** Couplings among many coordinates form large components, which the sparse factorization handles on the host, at the cost of their fill (developer notes §5).

### 4.3 Rule labels

`labels`, a symmetric $K\times K$ matrix of `:matrix` and `:rule`, marks the blocks that carry rule parts (§7).
A block with a rule term is labelled `:rule` by the constructor; a `:rule` label without one, or off the diagonal outside the blocks of one rule over variable fields (§7.2), makes every operation throw `RuleUndefinedError`, naming the block pair and the fix (constructors, accessors, `copy`, `adapt` and `show` work).

```julia
ruled = Quad.Quadratic(4; D = ones(4), blockSizes = [2, 2],
                       labels = [:rule :matrix; :matrix :matrix])
try Quad.evaluate(ruled, ones(4)) catch err; err isa Quad.RuleUndefinedError end   # true
```

### 4.4 Placement: `place`, `weightedSum` into a container, `embed`, `retract`

A term is built on its own blocks and placed into a larger container: `place(q, into)` makes block $k$ of $q$ block `into[k]` of the container (lazily, a `PlacedQuadratic`), and `weightedSum(α, terms; blockSizes)` sums plain and placed terms on the layout `blockSizes`.
Directions and offsets are copied into their new rows exactly, nothing is padded, and equal supports and coupling patterns merge.
`embed(q, blockSizes, into)` is the one-term case, and `retract(q, blocks; at)` its inverse: the quadratic on the blocks `blocks` alone (block $k$ of it is block `blocks[k]` of $q$), the others fixed at zero, or at their values in `at`, a vector over $q$'s rows. Their parts' values go into $c$, the couplings to them into $\mathbf{b}$ and a factor group's measurements of them into its offsets, so that the group stays factored; without `at` nothing else is formed, and `retract(embed(q, blockSizes, into), into)` is $q$ again, bit for bit as a sum stores it. Parts of the diagonal whose offsets come to agree on the blocks kept merge, as the constructor merges them.
An equality (§2.8) that reaches the blocks left out holds on the blocks kept with those at their values, as a factor group's measurements do (`equalities = :held`, the default); with `equalities = :within` it leaves with them, as when a moment leaves a lifted program, whose identities that name it say nothing of the others. One on the blocks left out alone is dropped either way: check the values fixed with `equalityErrors`.

```julia
onY = Quad.place(objective, [2])              # the objective on block 2
container = Quad.weightedSum([1.0, 1.0],
                             [onY, Quad.Quadratic(5; D = ones(5),
                                                  blockSizes = [2, 3])];
                             blockSizes = [2, 3])
only(container.lowRank).support               # [2]
Quad.evaluate(container, [0.0, 0.0, 1.0, 0.0, 1.0])   # −0 − 2 = -2.0
Quad.embed(objective, [2, 3], [2]).layout.sizes        # [2, 3]
Quad.evaluate(Quad.retract(container, [2]), [1.0, 0.0, 1.0])   # -2.0
Quad.evaluate(Quad.retract(container, [2]; at = ones(5)),
              [1.0, 0.0, 1.0])                # -4.0: block 1 at (1, 1)
```

- **!** `into` must be injective, and each placed block must have the size of its target block; the sizes are checked when the sum is formed, not by `place`.

### 4.5 Block plans: `blockPlan`, `BlockPlan`

The direct methods split a quadratic's blocks into chunks, the connected components of the blocks that its factor groups and couplings join, and solve and check each chunk as a quadratic of its own (developer notes §6, "Block plans").
Factor groups over many blocks (an objective over every item, a knapsack's capacity) and the groups on a block that many share can be set aside first as a border, whose own small system composes the chunks' results (developer notes §6, "The border"), and many small components can share chunks ("Many small chunks" there).
`blockPlan(q; path, border)` works this out once from the structure alone, as a `BlockPlan`, and `solve`, `solve!`, `definiteCheck` and `definiteCheck!` take it as `plan`; a call without one makes one.
`path` is `:auto` (the default: the split a cost model of the structure finds cheapest, the whole quadratic for small ones and with rule parts; developer notes §6, "Who decides the path"), `:blocks` (each component a chunk, with the border where that is cheaper; refused with rule parts), `:grouped` (as `:blocks`, the small components merged into chunks) or `:whole` (the whole quadratic as one chunk); `border` is `:auto` (the groups the structure offers) or the indices of the groups to set aside.
The chunks run in concurrent tasks, each with the whole quadratic's scales, and every certificate (the residual, the eigenpair's residual) is the whole quadratic's.

```julia
qs = Quad.Quadratic(5; b = ones(5), D = [2.0, 2, 2, 1, 1],
                    blockSizes = [3, 2],
                    lowRank = [Quad.LowRank(ones(3), 0.0; support = [1]),
                               Quad.LowRank([1.0, 1.0], 0.0; support = [2])])
split = Quad.blockPlan(qs; path = :blocks)   # two chunks, blocks 1 and 2
whole = Quad.blockPlan(qs; path = :whole)
length(Quad.blockPlan(qs).chunks)             # 1: :auto keeps it whole
Quad.solve(qs; plan = split).x ≈ Quad.solve(qs; plan = whole).x    # true
Quad.definiteCheck(qs; plan = split).λ ≈
    Quad.definiteCheck(qs; plan = whole).λ                          # true
```

- **!** A plan is made for one structure (the layout, the groups' supports, the couplings' patterns): pass it to quadratics of that structure only, whatever their values; another structure is refused.
- A quadratic held to equalities (§2.8) takes the block path with its equality groups in the border, whose system holds their columns as the whole quadratic's does; `border` then names the groups to set aside beside them (an empty vector: the equality groups alone), and where that leaves no split the plan is the whole path's. Its solves, counts and checks are stated on $\mathcal{S}$ as on the whole path. `:auto` keeps such a quadratic whole: ask for `:blocks` or `:grouped`.
- **!** The iterative checks ignore the plan, and conjugate gradients read it for $\lVert\mathbf{A}\rVert$ and, where they hold columns, go by its chunks if it has several and no border (§3.1). A Lagrangian holds one for all its evaluation slots, made when it is constructed (§6.2).

### 4.6 Mixed real and complex quadratics: `fields`, `realified`, `coordinates`

A quadratic may give each block a field of its own, `fields = [:real, :complex, …]`, with `blockSizes` the coordinates of each block: $`\mathbf{x}\in\mathcal{V} = \bigoplus_{k}\mathbb{F}_{k}^{n_{k}}`$, as for a real density beside a complex field.
Its vectors are real, each complex block *realified*: its $n_{k}$ coordinates interleaved, real and imaginary part side by side, in $2n_{k}$ rows.
$n$ is their length, the element type is real, and every count is in real dimensions (but `equalityCount`, which counts the equality groups' columns as given, by field: `(real = 1, complex = 1)` takes three of the $n$).
`isMixed(q)` tells such a quadratic, `blockField` and `blockSize` give a block's field and coordinates, and `realified(q, z)` and `coordinates(q, x)` convert between coordinates and rows.

```julia
qm = Quad.Quadratic(4; blockSizes = [2, 1], fields = [:real, :complex],
                    b = [1.0, 0.0, 0.5 + 0.5im], D = [1.0, 1.0, 2.0])
qm.n, Quad.blockSize(qm, 2)                   # (4, 1): rows, and coordinates
xm = Quad.solve(qm).x                         # [1.0, 0.0, 0.25, 0.25]
Quad.coordinates(qm, xm)                      # [1.0, 0.0, 0.25 + 0.25im]
Quad.evaluate(qm, xm)                         # 1 + |0.5 + 0.5i|²/2 = 1.25
```

The parts are given per coordinate, complex values on complex blocks and real ones on real blocks, or, for `b` and the diagonal, on the rows, which their lengths tell apart; a diagonal entry per coordinate weights $|z_{i}|^{2}$.
A factor group is complex, on the coordinates of its support, when its data are complex, and so are real data given there when the support has a complex block; real data on the rows of its support are a real group there.
A coupling joins coordinates, and is complex where either block is.
Every operation applies: the pairings and products act on the parts as stored, and the solvers and checks run on the realification, the real quadratic of the same form on the rows, so their results are in the mixed quadratic's own vectors (developer notes §3).
A block plan is the realification's too: its factor groups are one per support, the groups of each support merged, and `border` still names `q`'s.
Its chunks keep their pairs' phases (below), and a chunk whose blocks are all complex and whose groups are complex is solved and checked as the complex quadratic it realifies, about twice as fast, its counts doubled (developer notes §6, "Mixed chunks"); such a plan serves real quadratics only.
Two coordinates that a coupling pairs, one of them or both complex, factor there in closed form as real pairs under a phase, as a pair of one field does, when the diagonal is equal on the two rows of every such complex coordinate (developer notes §5, "Phase-normalized pairs").
On $\mathcal{V}$ a form can be definite where its complex embedding is not:

```julia
u = Quad.LowRank(reshape([1.0, 1.0im], 2, 1), [0.0im], fill(-0.6, 1, 1);
                 support = [1])
onV = Quad.Quadratic(4; D = [1.0, 1.0, 2.0], lowRank = u,
                     blockSizes = [2, 1], fields = [:real, :complex])
Quad.definiteCheck(onV).λ                     # 0.4: |r|² − 0.6|r₁ − ir₂|² = 0.4|r|²
embedded = Quad.ComplexQuadratic(3; D = [1.0, 1.0, 2.0], lowRank = u,
                                 blockSizes = [2, 1])
Quad.definiteCheck(embedded).λ                # -0.2: complex r reaches 1 − 1.2
```

`realified(q)` of a pure complex quadratic is the mixed one with every block complex.
`weightedSum`, `sumPlan` and `embed` take the container's `fields` with its `blockSizes`, and each term's blocks go onto blocks of their field (§4.4): a pure complex term onto complex blocks, where it adds what `realified(q)` would.
A Lagrangian of a mixed objective takes constraint families of every field, complex ones reading the complex coordinates of their blocks (§6.2).

- **!** A mixed quadratic's vectors are real: pass `realified(q, z)`, not the coordinates `z`, and read a solution with `coordinates`.
- **!** `n` counts rows, two per complex coordinate; `blockSizes` and a coupling's indices count coordinates.
- **!** Rule parts go on mixed quadratics too, a complex rule on a complex block with couplings to its ports from real blocks: §7.6.

## 5. What a dual step needs

### 5.1 Workspaces

`Workspace()` holds the arrays of size $n$ that the methods fill, kept by role, element type, size and device, so that calls of different shapes share one workspace and a dual loop allocates once.
Nothing numerical carries over between calls (the results are bit for bit those of a fresh workspace), and what a call returns is always a new array.
`workspaceArray(workspace, role, like, T, dims...)` is the accessor, for a caller's own storage (the Lagrangian keeps its arrays under roles that start with `:lagrangian`, `:walls`, `:underlying` or `:barrier`); `empty!(workspace)` releases the arrays.

```julia
ws = Quad.Workspace()
once = Quad.solve(L0; workspace = ws)
again = Quad.solve(L0; workspace = ws)        # reuses the storage
once.x == again.x                             # true
buffer = Quad.workspaceArray(ws, (:mine, :buffer), zeros(3), Float64, 3, 2)
fill!(buffer, 0)                              # it comes uninitialized
size(buffer)                                  # (3, 2)
```

- **!** A workspace serves one call at a time. Computations that run at once, in Julia tasks, take one workspace each; set BLAS to one thread then (`BLAS.set_num_threads(1)`), since its thread count is process-wide.
- **!** A fresh array of size $n$ costs more than the arithmetic that fills it (first-touch page faults), and a call without a workspace makes a fresh one: pass one workspace to every call of a loop.

### 5.2 In-place and combined solves: `solve!`, `definiteCheck!`

`solve!(x, q)`, `solve!(Y, q, W)` and `solve!(x, Y, q, W)` solve into the caller's arrays (views included); the last gives $`\mathbf{x}_{\circledast}`$ and the fields from one setup, as a dual step needs them.
They return the `SolveResult`s, `(stationary, fields)` for the combined solve, bit for bit those of `solve(q)` and `solve(q, W)`.
`definiteCheck!(w, q)` writes the eigenvector into `w`.

```julia
xs, Ys = zeros(3), zeros(3, 2)
W = [1.0 0.0; 0.0 1.0; 0.0 0.0]
stationary, fieldResult = Quad.solve!(xs, Ys, L0, W)
xs == Quad.solve(L0).x && Ys == Quad.solve(L0, W).x    # true
w = zeros(3)
Quad.definiteCheck!(w, L0).λ == Quad.definiteCheck(L0).λ   # true
```

- **!** The outputs must not share memory with each other, with `W`, or with `q`'s linear part or diagonal, offset parts included (an `ArgumentError` otherwise); sharing with its other parts goes undetected.

### 5.3 Sum plans: `sumPlan`, `SumPlan`

`sumPlan(terms; blockSizes, fixedColumns)` builds the structure of a sum once; `weightedSum!(dest, α, plan)` then reassembles at new weights without rebuilding anything, reading the values the terms hold at the call, and `weightedSum(α, plan)` builds a new quadratic from them.
`fixedColumns` declares, per term, the columns of its factor groups that are never written after the plan is built (`:all`, `nothing`, or column lists); equal fixed columns merge exactly into one, within a term as across terms, with the cores summed.

```julia
twice = Quad.Quadratic(3; lowRank = Quad.LowRank(s, -v))       # the same square
plan = Quad.sumPlan([objective, twice]; fixedColumns = [:all, :all])
merged = Quad.weightedSum([1.0, 1.0], plan)
size(only(merged.lowRank).U)                  # (3, 1): one column, not two
Quad.evaluate(merged, [0.0, 1.0, 0.0])        # −2·25 = -50.0
Quad.weightedSum!(merged, [1.0, 2.0], plan)   # reassembled at new weights
Quad.evaluate(merged, [0.0, 1.0, 0.0])        # −3·25 = -75.0
```

- **!** The plan refers to its terms, not copies: overwrite their values and the next sum reads the new ones. A column declared fixed must not change after the plan is built, since the merge was decided by its values then.

### 5.4 Cheap checks: `statusCounts`, `InertiaCount`, `coreRank`, `bracket`

- `DirectSolve(T; statusCounts = false)` skips the count behind the status and reports the count at zero only (`negativeCount`, `nothing` where that count is not certified, §3.3), with $\mathbf{x}$ bit for bit; a dual step that checks definiteness separately takes it. The status is then `:converged` even where $\mathbf{A}$ is indefinite: read `negativeCount`.
- `InertiaCount(T)` is the definite check by counts alone (§3.3): much cheaper than `DirectEigen` when no wall direction is needed. `InertiaCount(T; above = ℓ)` certifies that $\lambda_{\min}\geq\ell$ by one count. After a merged solve of a slot, `InertiaCount(T; merged = true)` with the solve's `setup` reads the counts of the point that the solve made (§3.3).
- `coreRank` (in both results) is the rank of the compressed factored part the direct methods kept: each group is first written on a basis of its columns, those that others span leaving, and each component of a core keeps the values that `coreTolerance` resolves in its own terms, or, where those cancel, the values that twice the working precision resolves (developer notes §6); `bracket` (in an `EigenResult`) the certified bounds on $\lambda_{\min}$.

```julia
quick = Quad.solve(L0; method = Quad.DirectSolve(Float64; statusCounts = false))
quick.x == Quad.solve(L0).x, quick.negativeCount     # (true, 0)
Quad.definiteCheck(L0; method = Quad.InertiaCount()).status   # :definite
ℓ = Quad.definiteCheck(L0).bracket[1]
Quad.definiteCheck(L0; method = Quad.InertiaCount(; above = ℓ / 2)).status
                                              # :definite: λ_min ≥ ℓ/2
Quad.solve(L0).coreRank                       # 1
```

## 6. The Lagrangian

The Lagrangian of an objective $q_{0}$ and $F$ constraint families,

```math
  \mathcal{L}(\boldsymbol{\lambda}, \boldsymbol{\nu}) = q_{0} + \sum_{f}\Bigl(\sum_{i = 1}^{m_{f}}\lambda_{f,i}R_{f,i} + \sum_{j = 1}^{s_{f}}\nu_{f,j}Q_{f,j}\Bigr),
```

holds the storage for assembling, solving and checking it at several multiplier points at once, with the certificates of the dual (developer notes §10).
A family holds many underlying constraints of one structure, stood in for by a representative quadratic $R_{f}$ with a global multiplier $\lambda_{f}$; folds accumulate past representatives into a compressed constraint $Q_{f}$ with its own multiplier $\nu_{f}$.
A family may keep several representatives at once, its *instances* $R_{f,1}, \dots, R_{f,m_{f}}$, and several compressed constraints, its *stores* $Q_{f,1}, \dots, Q_{f,s_{f}}$, each with a multiplier of its own: the instances are what a dual program writes and optimizes, the stores what it keeps of the past, and each fold takes an instance into one store. By default a family has one of each, and the formulas below drop the indices $i$ and $j$.
The multipliers are laid out family by family and instance by instance, $\lambda_{1,1}, \dots, \lambda_{F,m_{F}}$, then family by family and store by store, $\nu_{1,1}, \dots, \nu_{F,s_{F}}$: $M + M_{\nu}$ of them, $M = \sum_{f}m_{f}$ and $M_{\nu} = \sum_{f}s_{f}$, and with one of each per family $\lambda_{1}, \dots, \lambda_{F}, \nu_{1}, \dots, \nu_{F}$.

### 6.1 Constraint families

- `DiagonalFamily(c₀, b₀, d₀; label, into, weights)`: $n$ pointwise constraints $q_{i}(\mathbf{x}) = c_{0i} + 2\mathrm{Re}(\overline{b_{0i}}x_{i}) - d_{0i}\lvert x_{i}\rvert^{2}$ on one block; the representative for a real vector $\mathbf{r}$ is $\sum_{i}r_{i}q_{i}$ (`weights` sets the first $\mathbf{r}$, ones by default).
- `ProductFamily(s, t, a, α; label, into, weights, blockSizes, written)`: $q_{i}(\mathbf{x}) = \mathrm{Re}[\overline{(s_{i}x_{i} + t_{i})}(\mathbf{a}^{\dagger}\mathbf{x} + \alpha)]$, each coordinate's affine form times one fixed affine form; the representative is a rank-2 outer product. With `blockSizes` the variable has several blocks, the coordinates $x_{i}$ are those of the `written` blocks (consecutive ones) and $\mathbf{a}$ spans them all: level two's pivots $`y^{i}_{j}(y^{i}_{k} - x_{k}) = 0`$ are written on $`\mathbf{y}^{i}`$ with the fixed side on $\mathbf{x}$ and $`\mathbf{y}^{i}`$.
- `PointwiseFamily(n; fields, c, b, d, couplings, label, into, weights)`: $n$ pointwise constraints on blocks of $n$ coordinates each, constraint $i$ joining the $i$-th coordinates of every block, $q_{i}(\mathbf{x}) = c_{i} + 2\sum_{k}\mathrm{Re}(\overline{b_{ki}}x_{ki}) - \sum_{k}d_{ki}\lvert x_{ki}\rvert^{2} - 2\sum_{(k,l)}\mathrm{Re}(\overline{x_{ki}}\xi_{kl,i}x_{li})$ with $c_{i}$ and $d_{ki}$ real: `fields` gives the blocks' fields, `c` is a vector or one number, `b` and `d` hold one entry per block (a vector or one number, zero by default), and `couplings` the pairs `(k, l) => ξ` of coupled blocks; the representative is $\sum_{i}r_{i}q_{i}$, a diagonal on each block and a pointwise coupling for each pair. Blocks of different fields make the family mixed (§4.6), such as the envelope $M^{2}\rho_{i} - \lvert p_{i}\rvert^{2} \geq 0$ of a real density $\boldsymbol{\rho}$ beside a complex field $\mathbf{p}$, `PointwiseFamily(n; fields = [:real, :complex], b = [M^2 / 2, 0], d = [0, 1], label = :inequality)`; a field of several components takes a block for each.
- `RuleFamily(rule, Θ; c, b, label, into, weights)`: $n$ constraints on the ports of a port rule (§7.1), one at each of its pixels, on one block of them, $`q_{i}(\mathbf{x}) = c_{i} + 2\mathrm{Re}(\overline{b_{i}}x_{i}) - \sum_{jl}\overline{(\mathbf{L}_{j}\mathbf{x})_{i}}\,\Theta_{i,jl}\,(\mathbf{L}_{l}\mathbf{x})_{i}`$ with $c_{i}$ real and $\boldsymbol{\Theta}$ an $n\times r\times r$ array Hermitian at each pixel, as a `PortParameter`'s blocks are (`c` and `b` a vector or one number, zero by default); the representative is $\sum_{i}r_{i}q_{i}$, the constant $`\sum_{i}r_{i}c_{i}`$, the linear part $`\mathbf{r}\circ\mathbf{b}`$ and the rule term at the parameter $`\mathbf{r}\circ\boldsymbol{\Theta}`$, pixel $i$'s block times $r_{i}$. The local energy constraints $`c_{i} - \mathrm{Re}(\overline{x_{i}}(\mathbf{G}_{0}\mathbf{x})_{i})`$ on the ports $\mathbf{I}$ and $`\mathbf{G}_{0}`$ have $`\Theta_{i,12} = \Theta_{i,21} = \tfrac12`$ (§7.5). Its pairings, their derivatives and its gradient norms have closed forms from the ports' values of the moment's columns, the norms with the Gram of the ports' rows at each pixel, which the family forms once from $(r - 1)n$ adjoint products (developer notes §11, "A rule family and its lifted copies").
- `LiftedFamily(base, w, w′; blockSizes, at, label, into, weights)`: the lifted copies of the constraints of `base`, a `DiagonalFamily` or a `PointwiseFamily` on real blocks or on complex ones, or a `RuleFamily` of real data, between two columns of a lift's moment. A lift along a direction $\mathbf{w}$ adds to $\mathbf{x}$ the variable field $\mathbf{y} = \mathbf{x}(\mathbf{w}^{\intercal}\mathbf{x})$, and beside the point's column $(1, \mathbf{x})$ the column $`(\mathbf{w}^{\intercal}\mathbf{x}, \mathbf{y})`$; the copy of $`q_{i} = c_{i} + 2\mathbf{b}_{i}^{\intercal}\mathbf{x} - \mathbf{x}^{\intercal}\mathbf{A}_{i}\mathbf{x}`$ between two columns is their pairing under its homogeneous matrix, with the scalars $`\mathbf{w}^{\intercal}\mathbf{x}`$ substituted: for `w = nothing` the point's column with that of `w′`, $`c_{i}t' + \mathbf{b}_{i}^{\intercal}\mathbf{y}' + t'\,\mathbf{b}_{i}^{\intercal}\mathbf{x} - \mathbf{x}^{\intercal}\mathbf{A}_{i}\mathbf{y}'`$ with $`t' = \mathbf{w}'^{\intercal}\mathbf{x}`$; for `w == w′` a field's column with itself, $`c_{i}t^{2} + 2t\,\mathbf{b}_{i}^{\intercal}\mathbf{y} - \mathbf{y}^{\intercal}\mathbf{A}_{i}\mathbf{y}`$; and otherwise two fields' columns, $`c_{i}tt' + t\,\mathbf{b}_{i}^{\intercal}\mathbf{y}' + t'\,\mathbf{b}_{i}^{\intercal}\mathbf{y} - \mathbf{y}^{\intercal}\mathbf{A}_{i}\mathbf{y}'`$. At a lifted point each is the scalars' product times $`q_{i}(\mathbf{x})`$. The family's variable is $\mathbf{x}$, every block of it (`blockSizes`, with `at` the blocks that `base` is on, when $\mathbf{x}$ has more blocks than `base`), then the blocks of `base` in each field; the label is that of `base` for an equality and for a column with itself, and is asked for where a copy of an inequality joins two different columns, whose sign is the scalars' product's (developer notes §10, "Lifted copies"). A `RuleFamily`'s copies keep their terms through the rule as a rule term over their columns' blocks (§7.2): for a field's column with itself the rule on the field's block at $`\mathbf{r}\circ\boldsymbol{\Theta}`$, and otherwise a rule over the two columns' blocks at order $2r$, $`\mathbf{r}\circ\boldsymbol{\Theta}/2`$ between them (for the point's column with a field's, the block of `base` must be $\mathbf{x}$'s last); in a Lagrangian they meet the objective's rule in one rule over $\mathbf{x}$'s block and every field's, which the methods of products take (§7.5).
  Complex data, a `base` on complex blocks, lift by the complex lift, along the Hermitian moment: the field is $`\mathbf{y} = \mathbf{x}(\mathbf{x}^{\dagger}\mathbf{w})`$, its column $`(t, \mathbf{y})`$ with $`t = \mathbf{x}^{\dagger}\mathbf{w}`$, and the copy between the columns $`(t, \boldsymbol{\eta})`$ and $`(t', \boldsymbol{\eta}')`$ is $`\overline{t}c_{i}t' + \overline{t}\,\mathbf{b}_{i}^{\dagger}\boldsymbol{\eta}' + (\boldsymbol{\eta}^{\dagger}\mathbf{b}_{i})t' - \boldsymbol{\eta}^{\dagger}\mathbf{A}_{i}\boldsymbol{\eta}'`$, which is $`\overline{t}t'q_{i}(\mathbf{x})`$ at a lifted point. A field's column with itself gives the real $`\lvert t\rvert^{2}q_{i}(\mathbf{x})`$, one constraint for each $q_{i}$; between two different columns a copy is complex and its real and imaginary parts are two equalities, so the family holds $2n$ constraints, the real parts first, and its representative for $`\mathbf{r}\in\mathbb{R}^{2n}`$ is $`\mathrm{Re}\sum_{i}\overline{\rho_{i}}\,\mathrm{copy}_{i}`$ with $`\rho_{i} = r_{i} + \mathrm{i}r_{n+i}`$ (a copy of an inequality there has no sign, and is refused). The representative is a mixed quadratic on complex blocks (§4.6), its element type real, and the family goes into a mixed Lagrangian, a complex program's objective realified (developer notes §10, "Lifted copies", "The complex lift").
- `DefinitionFamily(w; blockSizes, label = :equality, into, weights)`: the definition of a lift's variable field, $`y_{i} = x_{i}(\mathbf{w}^{\intercal}\mathbf{x})`$, one constraint per coordinate of $\mathbf{x}$, on $\mathbf{x}$'s blocks followed by their copies. For a complex `w`, or `DefinitionFamily{T}` with a complex `T`, it is the complex lift's, $`y_{i} = x_{i}(\mathbf{x}^{\dagger}\mathbf{w})`$, whose real and imaginary parts are two constraints: a complex family of $2n$ constraints, the real parts first.
- `ScalarConstraint(q; label, into)`: one constraint as a family of one, with no compressed constraint.
- `ConstraintFamily(representative, update!, combine!, errors!; count, label, into, fixedColumns, crossPairings, pairings, errorsAlong, gradientNorms)`: any other structure, from its three functions (§6.8 writes one out, and §7.5 has one with a rule term), and optionally a fourth, `crossPairings!(P, x, Y)`, the largest cross pairing $`\max_{i}\lvert\mathrm{Re}(\mathbf{y}_{k}^{\dagger}\mathbf{A}_{f,i}\mathbf{y}_{l})\rvert`$ of the fields with the underlying constraints, which the barrier model packs by (§6.6), and a fifth, `pairings!(P, x, Y)`, the pairings $`\mathrm{Re}(\hat{\mathbf{z}}_{k}^{\dagger}\hat{\mathbf{Q}}_{f,i}\hat{\mathbf{z}}_{l})`$ of the moment's columns with each underlying constraint (§6.3), both given the rows of $\mathbf{x}$ and of the fields on the family's blocks, as `errors!` is; without them the pairings come from `errors!` (the cross pairings from the family's `pairings!` where it has one), and the built-in structures have closed forms.
  Two more serve the full dual (§6.3): `errorsAlong!(dE, x, Y, Z)`, the derivative $`2\mathrm{Re}(\hat{\mathbf{g}}_{f,i,k}^{\dagger}\mathbf{z}_{k})`$ of the point errors along a motion $\mathbf{Z}$ of the factor, and `gradientNorms!(N, x, Y)`, the squared norms $`\lVert\hat{\mathbf{g}}_{f,i,k}\rVert^{2}`$; without them the derivative is the polarization of `errors!` and the norms an estimate from eight random motions.

`label` is `:equality` or `:inequality`, and `into` places the family's blocks into the Lagrangian's (as `place` does).
A lift's linear identities, two entries of the lifted variable that are the same moment, are no family: the objective is held to them (`Equalities`, §2.8 and §6.7). Written as constraints, their squares $`-\lvert x_{k}[i] - x_{l}[j]\rvert^{2} = 0`$, they have no strictly feasible moment, and their multipliers grow without end (a run-off; developer notes §10, "Run-off: an identity left as a constraint"); the family of such squares, `DifferenceFamily`, was retired on 2026-12-21.

```julia
n = 3
binary = Quad.DiagonalFamily(zeros(n), fill(0.5, n), ones(n);
                             label = :equality)      # xᵢ(1 − xᵢ) = 0
lower = Quad.ProductFamily(ones(n), zeros(n), ones(n), -1.0;
                           label = :inequality)      # xᵢ(1ᵀx − 1) ≥ 0
between = Quad.ScalarConstraint(Quad.Quadratic(n; lowRank = Quad.LowRank(
    [((ones(n), -1.0), (-ones(n), 2.0))]; weights = [-1]));
    label = :inequality)                             # (1ᵀx − 1)(2 − 1ᵀx) ≥ 0
envelope = Quad.PointwiseFamily(n; fields = [:real, :complex], b = [2.0, 0],
                                d = [0, 1], label = :inequality)
                                                     # 4ρᵢ − |pᵢ|² ≥ 0
w = [1.0, 0.0, 2.0]                                  # a lift along w: y = x(wᵀx)
copies = Quad.LiftedFamily(binary, nothing, w)       # (wᵀx)·xᵢ(1 − xᵢ) = 0
defined = Quad.DefinitionFamily(w)                   # yᵢ − xᵢ(wᵀx) = 0
binary isa Quad.DiagonalFamily, binary.count         # (true, 3)
Quad.blockField(envelope.representative, 2)          # :complex
copies.representative.layout.sizes                   # [3, 3]: x, then y
x = [1.0, 0.0, 1.0]                                  # binary, and wᵀx = 3
E = zeros(n, 1)
defined.errors!(E, [x; 3x], zeros(2n, 0)); E         # zeros: y = 3x is the field
copies.errors!(E, [x; 3x], zeros(2n, 0)); E          # zeros: 3·xᵢ(1 − xᵢ)
circle = Quad.DiagonalFamily(zeros(n), fill(0.5im, n), ones(n);
                             label = :equality)      # Im xᵢ − |xᵢ|² = 0
z = [1.0, 2.0im, 0.0]                                # the complex lift along z
circleCopies = Quad.LiftedFamily(circle, nothing, z) # (xᴴz)·qᵢ(x) = 0
circleCopies.count                                   # 6: real and imaginary parts
circleCopies.representative.layout.fields            # [:complex, :complex]
```

- **!** A `DiagonalFamily`'s constraint is $c_{0i} + 2b_{0i}x_{i} - d_{0i}x_{i}^{2}$, with the same doubled linear term as a quadratic: $x_{i}(1 - x_{i})$ is $b_{0i} = \tfrac{1}{2}$, $d_{0i} = 1$.

### 6.2 `Lagrangian` and its accessors

`Lagrangian(objective, families; multipliers, instances = 1, stores = 1, evalSlots = 2, workspaces = 1, wallCapacity = 0, solveMethod = DirectSolve(T; statusCounts = false), eigenMethod, blockPath = :auto, barrier = nothing)` holds `evalSlots` evaluation slots (each its own multipliers, copies of the families' structures and assembled quadratic), `workspaces` workspaces for the operations on slots, room for `wallCapacity` wall sources, and with `barrier = BarrierOptions(…)` a barrier model that manages them (§6.6); `multipliers` are the initial $\lambda_{f}$, and the $\nu_{f}$ start at zero (inactive until a fold).
`solveMethod` and `eigenMethod` are the defaults of `solve!` and `definiteCheck!` on a slot (§6.3); `eigenMethod` follows the structure, as `definiteCheck(q)`'s default does: `DirectEigen(T)`, or `CertifiedDavidson(T)` where a rule of the objective or of a family is known only by its products, or factors proper parameters only on a complex block of a mixed layout (§7.5, §7.6), or `PreconditionedLanczos(T)` where a rule is over variable fields (§7.2). Both follow it for a program held to equalities beside rule parts, whose defaults are `ConjugateGradient(T)` and `PreconditionedLanczos(T)` (§2.8); otherwise `solveMethod` is direct.
The element type and device are the objective's: the families are converted and moved to them.
A mixed objective (§4.6) takes families of every field, each onto blocks of its fields: a real family onto real blocks, a mixed one by its fields, and a complex one onto complex blocks, where its functions read, and its terms act on, the complex coordinates of its blocks, as in a complex Lagrangian; the slots' vectors, the wall sources and every result are the objective's rows, and the slots solve and check on their quadratics' realification (developer notes §3).
The direct methods of every slot follow one block plan (§4.5), made here from the slots' structure with the path `blockPath` and valid at every multiplier point: on the block path (`:blocks`, `:grouped`, or `:auto` where its cost model finds the split cheaper) the chunks (the components of the blocks that the factor groups and couplings join, the families' terms included) are solved, differentiated and checked as quadratics of their own, in concurrent tasks, and a border's groups compose with them; `:whole` keeps the whole quadratic.

`instances` and `stores` give each family's numbers of representatives and compressed constraints, $m_{f}$ and $s_{f}$: one number for every family that is not a scalar constraint, or one per family (a scalar constraint has one of each, and its store is never active).
The first instance is the family's own representative, with `multipliers`' $\lambda_{f}$; the others start as copies of it at multiplier zero, inactive until `updateRepresentative!(L, f, r; instance = i)` writes them, and each store is inactive until its first fold (§6.5).
A slot keeps one term per family whatever $m_{f}$ and $s_{f}$, the sum of its instances and its stores, so instances and stores add multipliers but no columns: the same representatives as families of their own would each bring theirs.
`multiplierIndices(L, f)` gives family $f$'s places in the layout, the ranges of its $\lambda_{f,i}$ and of its $\nu_{f,j}$.

The accessors: `currentEvalSlot(L)`; `quadratic(L, k)`, the slot's assembled quadratic; `moments(L, k)`, $\mathbf{x}$ and the fields $\hat{\mathbf{Y}}$ of the *unit* wall sources of slot $k$; `multipliers(L, k)`; `multiplierIndices(L, f)`; `activeMultipliers(L)`; `labels(L)`; `definiteness(L, k)` (`:unverified`, `:violated`, `:verified` or `:singular`); `wallDirection(L, k)`, the slot's wall direction at its current multipliers (the eigenvector of its last eigenpair check, or a solve's direction of negative curvature; `nothing` before one, and after an `InertiaCount` check); `wallSources(L)`, the unit directions $\hat{\mathbf{W}}$ and magnitudes $\boldsymbol{\mu}$, and `wallCapacity(L)`, the number of sources there is room for; `barrierModel(L)`, the barrier model or `nothing` (§6.6); and `blockPlan(L)`, the slots' block plan.
At a solved slot, `wallGrams(L, k)` gives the $K\times K$ Grams $(\hat{\mathbf{W}}^{\dagger}\hat{\mathbf{Y}}, \hat{\mathbf{Y}}^{\dagger}\hat{\mathbf{Y}}, \hat{\mathbf{W}}^{\dagger}\hat{\mathbf{W}})$ on the host, the first the matrix of $`\mathbf{A}_{\boldsymbol{\lambda}}`$ on the fields' span: reductions on the device, from which the barrier model works (§6.6).

```julia
L = Quad.Lagrangian(objective, (binary, lower, between);
                    multipliers = [20.0, 1.0, 1.0], wallCapacity = 2)
Quad.multipliers(L, 1)                # [20.0, 1.0, 1.0, 0.0, 0.0, 0.0]
Quad.activeMultipliers(L)             # λ active, ν inactive until a fold
Quad.labels(L)                        # [:equality, :inequality, :inequality, …]
Quad.definiteness(L, 1)               # :unverified
```

- **!** `quadratic(L, k)`, `moments(L, k)` and `wallDirection(L, k)` return the slot's own arrays, and `wallSources(L)` a view of the directions, which later operations overwrite: copy what you keep.

### 6.3 Operations on an evaluation slot

A slot moves through three stages: `setMultipliers!(L, k, m)` (stage `:multipliers`), `assemble!(L, k)` (stage `:assembled`: the slot's quadratic at its multipliers, by its sum plan) and `solve!(L, k)` (stage `:solved`: $\mathbf{x}$ and the fields of the wall sources, from one setup).
An operation on a slot that has not reached the stage it needs throws `StaleEvalSlotError`, and every change to the multipliers, a representative or a compressed constraint sends the slot back to `:multipliers` (a new wall source sends a solved slot back to `:assembled`).
`definiteCheck!(L, k; method, warmStart, lastWall, ruleVector)` is the only operation that labels a slot `:verified` or `:singular`.
Its `warmStart` starts the iterative methods (the direct ones take none).
By default (`:auto`) the start is made from what the program remembers of its last point, which a slot does not keep (new multipliers drop its wall direction): `lastWall`, the wall direction found last (a copy of a check's `w`, or of a solve's direction of negative curvature), and `ruleVector`, the verification's vector of the check that found it, where that check verified the rule side (its eigenvector the other blocks' own, §7.3: the result's `details.ruleVector`).
In a dual loop the bottom of the spectrum moves little from one point to the next (developer notes §11, "A start from the previous point"): the Davidson methods of §7 start from `lastWall`, and a method whose start holds two vectors or more (`blockSize`, 2 by default) from `lastWall` and `ruleVector`, as they are, so that the verification starts near the rule side's bottom (developer notes §11, "The verification's vector, carried to the next point").
When the method starts from the wall direction alone (`blockSize = 1`), the start gains `startPerturbation` (0.05) of its norm along a random direction, so that it reaches every eigenvector; `rng` (`Xoshiro(0)`) draws it and the random vectors that fill a start, as in `definiteCheck` (§3.3).
`PreconditionedLanczos` starts from $[\mathbf{x}\ \hat{\mathbf{Y}}]$ on a solved slot, and `SplitLanczos` and `CarriedSplit` from that and the wall direction.
Without `lastWall` the slot's own wall direction serves where it has one, found at its multipliers as they are; a slot at new multipliers has none, and the Davidson methods then start as in `definiteCheck`.
`solve!(L, k; deflation)` and `solve!(Z, L, k, G; deflation)` pass directions to deflate to the iterative solves (§3.1), the fields at the last point, say.
`wall` passes the wall's span to the methods that eliminate it (§3.1: the direct ones, conjugate gradients and the check on the wall's complement), for each call that names it: `solve!(L, k; wall)`, `definiteCheck!(L, k; wall)`, `solve!(Z, L, k, G; wall)` and `certificates(L, k; refine = true, wall)`; a call given the solve's setup (below) takes that solve's span without naming it.
A slot at the wall then gives its point, its fields, its solves of a caller's columns (the Hessian's, below) and its refined certificates to the rounding of $`\mathbf{A}_{\boldsymbol{\lambda}}`$, where without the span the direct solve loses the part along the wall (at $`\lambda_{\min} = 10^{-13}\lVert\mathbf{A}_{\boldsymbol{\lambda}}\rVert`$ the energies of its solves of the Hessian's columns are off by $`2\times 10^{-7}`$ to $`2.5\times 10^{-4}`$ of themselves without the span and by $`1.7\times 10^{-16}`$ with it; developer notes §10, "With the wall's span").
A slot holds a point, and nothing of how the point was solved: what a solve builds is the caller's to keep, in a `SolveSetup`.
`setup = SolveSetup()`, then `solve!(L, k; wall, setup)`, puts the solve's setup there, by its method and its span, in storage the `SolveSetup` owns (a direct method's factorization; by conjugate gradients what their solves share: the stiff columns' coarse system, the preconditioner's set-up, and with a span the complement's), and the slot's later calls at that point take it by the same keyword: `solve!(Z, L, k, G; setup)`, `definiteCheck!(L, k; setup)` and `certificates(L, k; setup)`, and the recombinations of the wall sources by `setups` (§6.5, §6.6).
A call given a setup takes the span of the setup's solve (`wallSpan(setup)`; `nothing` for none) unless it names another by `wall`, and builds nothing again that the setup holds where the setup serves it: the slot still assembled as it was at that solve, the same span, entry for entry, and a method that compresses and factors as the solve's did (conjugate gradients: the same options, whatever the directions they deflate, and with a span a tolerance no tighter).
Where it does not serve, and without one, the call builds its own, to the same results: only the work differs.
A `SolveSetup` also carries from point to point what outlives one, and checks it against the slot at each: the bases of the factor groups' columns, where columns depend on each other (developer notes §6, "The columns' basis"), and the Gram matrix of a wide factor (§6.4). With a carried basis a point's results are those of a fresh setup to rounding, not bit for bit; `holdsBasis(setup)` says whether it carries one, and a new `SolveSetup` makes the point's own.
A new wall source leaves a setup serving, since the slot's quadratic is the same; an assembly leaves it behind, and the next solve it is given to replaces it. A program keeps one beside each point whose solve it reuses (a dual solve: one for its current point and one for its trial points).
By conjugate gradients the solves on the span's complement run by products, and a `WallComplement` check given the setup of a slot so solved takes the solve's corrected span and makes no solve of its own (`details.wallComplement.shared`), unless that solve held stiff columns, whose span is theirs.
A call with neither `wall` nor `setup` is the call it was.
On a mixed layout (§4.6) the span is given on the realified rows, as the slot's vectors are; there a wall on the complex coordinates of a complex-linear part is a double eigenvalue of the realification, and its span holds both of its columns (a direction and $i$ times it).
On a slot with rule parts the methods by products take it (`ConjugateGradient`, `WallComplement`; §3.1), and of the direct methods the merged solve (`DirectSolve(T; merged = true)`); without that option they refuse it by name. A slot held to equalities (§6.7) takes it on $\mathcal{S}$.
`warmStart = nothing` starts any method from its own start, and a vector or a block with $n$ rows on the quadratic's device starts it there, as in `definiteCheck` (§3.3).
A solved slot gives:

- `certificates(L, k)`, a `DualCertificates`: the certified bound `dual` on $\mathtt{D}(\boldsymbol{\lambda})$, the raw dual `rawDual` $= q_{\boldsymbol{\lambda}}(\tilde{\mathbf{x}})$ at the computed point and the `dualCorrection` and `dualRounding` between them, the `dualScale` of the dual's terms, the wall-source energy `energy` $= \mathbf{R}$, the penalized dual, the Shor value, the gap term `gap` $= \boldsymbol{\lambda}^{\intercal}\mathbf{e}$ and the `gradient` that it is formed from (`gradient!`'s, below), the point errors `pointErrors` $= \lVert\mathbf{e}\rVert_{\infty}$, the `defect` of the identity that ties them, a bound on how far the computed point can be from the exact one of the slot's quadratic as assembled (`displacement`), the label, whether the multipliers are in the cone, `certified` (a bound only then), and the solve's, the refinement's (`refine = true`) and the check's certificates. With `errorBounds = true` it also bounds how far the fields can be from the exact ones and the errors of the gradient and of $\mathbf{R}$ (`fieldDisplacement`, `gradientError`, `energyError`), which are `nothing` otherwise: they take the fields' residuals and a norm bound of every constraint, and nothing else reads them;
- `gradient!(g, L, k)`: the gradient of the penalized dual in the multipliers, in their layout ($M + M_{\nu}$ entries, $2F$ with one instance and one store per family);
- `errors!(E, L, k, f)`: the point errors of family $f$'s underlying constraints, $n_{f}\times(1 + K)$; with `fields = Y′` ($n\times K'$), those of other fields in place of the slot's $\mathbf{Y}$, such as a recombination of the sources would give; without `f`, `errors!(E, L, k)`, those of every family at once, the families' rows one after another in one array of $\sum_{f}n_{f}$ rows, each family's its own call's to the bit, and `pairings!`, `errorsAlong!` and `gradientNorms!` take every family the same way (one array to move for a program whose own algebra is on the host);
- `crossPairings!(P, L, k, f)`: the $K\times K$ largest cross pairings $`\max_{i}\lvert\mathrm{Re}(\mathbf{y}_{k}^{\dagger}\mathbf{A}_{f,i}\mathbf{y}_{l})\rvert`$ of the fields with family $f$'s underlying constraints, half of what superposing sources $k$ and $l$ would move its point errors by;
- `pairings!(P, L, k, f)`: the pairings of the moment's columns $`\hat{\mathbf{z}}_{0} = (1, \mathbf{x})`$ and $`\hat{\mathbf{z}}_{k} = (0, \mathbf{y}_{k})`$ with each of family $f$'s underlying constraints, $`P_{i,1+k,1+l} = \mathrm{Re}(\hat{\mathbf{z}}_{k}^{\dagger}\hat{\mathbf{Q}}_{f,i}\hat{\mathbf{z}}_{l})`$ for $k, l = 0, \dots, K$, into `P` ($n_{f}\times(1 + K)\times(1 + K)$, real, on the Lagrangian's device): symmetric in its last two indices, with the point errors of `errors!` on its diagonal, the point–wall pairings $`\mathrm{Re}((\mathbf{b}_{f,i} - \mathbf{A}_{f,i}\mathbf{x})^{\dagger}\mathbf{y}_{l})`$ in its first row and the wall–wall pairings $`-\mathrm{Re}(\mathbf{y}_{k}^{\dagger}\mathbf{A}_{f,i}\mathbf{y}_{l})`$ below it. The point errors of a moment $`\hat{\mathbf{V}}\hat{\mathbf{M}}\hat{\mathbf{V}}^{\dagger}`$ in the span of the factor $`\hat{\mathbf{V}} = [\hat{\mathbf{z}}_{0}\ \cdots\ \hat{\mathbf{z}}_{K}]`$, for a real symmetric $\hat{\mathbf{M}}$ with $`\hat{M}_{00} = 1`$, are then $`\sum_{k,l}P_{i,1+k,1+l}\hat{M}_{kl}`$, as a lock-in needs them; `fields` and `point` give the pairings at any factor, as for `errors!`. The built-in structures have closed forms, each pairing to rounding relative to its terms; other families polarize `errors!`, which resolves a pairing only to $\varepsilon$ times the constraints' terms at the points it evaluates, unless the family gives its own `pairings!` (developer notes §10, "Pairings per constraint");
- `hessianColumns!(G, L, k; multipliers)`, `solve!(Z, L, k, G)` and `directionQuadratic!(L, d)`: the products a dual program builds its Hessian and its own step rules from (developer notes §10, "Products for a dual program").
  The first writes the Hessian's columns $`\hat{\mathbf{g}}_{j,k}`$ into `G` ($n\times m(1 + K)$ on the Lagrangian's device, column $km + j$; by default every active multiplier, or the `multipliers` chosen, in their order): for term $j$, a written representative or an active store, $`\hat{\mathbf{g}}_{j,0}`$ is half the gradient of $q_{j}$ at $\mathbf{x}$ and $`\hat{\mathbf{g}}_{j,k} = -\mathbf{A}_{j}\mathbf{y}_{k}`$ for source $k$, with zero rows outside the term's family.
  Their solves $`\mathbf{Z} = \mathbf{A}_{\boldsymbol{\lambda}}^{-1}\mathbf{G}`$ are the moment factor's derivatives in the multipliers, and the Hessian of the penalized dual in those multipliers is $`\mathbf{H} = 2\mathrm{Re}\sum_{k}\mathbf{G}_{k}^{\dagger}\mathbf{Z}_{k}`$, $m\times m$, with $`\mathbf{G}_{k}`$ the columns $km + 1, \dots, km + m$: symmetric to rounding (symmetrize it), and positive semidefinite where $`\mathbf{A}_{\boldsymbol{\lambda}}\succ 0`$; $[\mathbf{x}\ \mathbf{Y}\ \mathbf{Z}]$ spans the moment factor and its first-order motion.
  `solve!(Z, L, k, G; setup)` solves for them, or for any right-hand sides, through the setup of the slot's own solve (the `SolveSetup` that solve filled), and returns the `SolveResult`; without `setup` it makes a setup of its own, to the same numbers, and `solve!(Z, quadratic(L, k), G)` gives the same solutions from one of its own as well, several times slower.
  A direct method solves by the energy split of its bordered system with one step of refinement, which keeps the products $`\hat{\mathbf{g}}_{i,k}^{\dagger}\mathbf{z}_{j,k}`$ accurate for columns along the factored directions, and refines the solutions whose terms cancel between groups as `solve(q, W)` does (§3.2, `details.refinement`; the status is `:unsettled` where one of them does not settle); an iterative method solves each column to its tolerance, and the error of $\mathbf{H}$ is then first order in the solves' residuals $`\mathbf{R} = \mathbf{G} - \mathbf{A}_{\boldsymbol{\lambda}}\mathbf{Z}`$, where $`2\mathrm{Re}\sum_{k}(\mathbf{Z}_{k}^{\dagger}\mathbf{G}_{k} + \mathbf{R}_{k}^{\dagger}\mathbf{Z}_{k})`$ misses it by the energy of the solves' errors alone, second order (developer notes §10).
  The package formed the Hessian itself until 2026-12-21 (`hessian!`, `hessianTimes!` and `hessianReport`, retired: no dual solve called them; developer notes §10, "The Hessian", keep their measurements).
  The third assembles $Q(\mathbf{d}) = \sum_{j}d_{j}q_{j}$ for a direction $\mathbf{d}$ in the multipliers ($M + M_{\nu}$ entries in their layout, on the host), the objective left out, into storage of workspace `workspace`, and returns it: $\mathcal{L}(\boldsymbol{\lambda} + t\mathbf{d}) = \mathcal{L}(\boldsymbol{\lambda}) + tQ(\mathbf{d})$, and `applyA(Q, V)` is $`\mathbf{A}_{\mathbf{d}}\mathbf{V}`$ at the families' cost, the slope $`\mathbf{w}^{\dagger}\mathbf{A}_{\mathbf{d}}\mathbf{w}`$ of $`\lambda_{\min}(\mathbf{A}_{\boldsymbol{\lambda} + t\mathbf{d}})`$ at its eigenvector, for instance.
  The quadratic is the workspace's: the next call with that workspace overwrites it.
- `underlyingQuadratic!(L, v)`, `errorsAlong!(dE, L, k, f, Z)` and `gradientNorms!(N, L, k, f)`: the full dual's products, in the *underlying* multipliers, one per constraint $`q_{f,i}`$ of every family (developer notes §10, "Products for the full dual").
  There the penalized dual's gradient is the point errors $`\mathbf{e}_{f} = \mathbf{E}_{f}\mathbf{1}`$, and its Hessian is $`\tfrac{1}{2}\mathbf{J}\mathbf{A}_{\boldsymbol{\lambda}}^{-1}\mathbf{J}^{\dagger}`$ for the Jacobian $\mathbf{J}$ of the errors in the factor $[\mathbf{x}\ \mathbf{Y}]$; with $`\hat{\mathbf{g}}_{f,i,k}`$ the body of $`\hat{\mathbf{Q}}_{f,i}\hat{\mathbf{z}}_{k}`$ ($`\mathbf{b}_{f,i} - \mathbf{A}_{f,i}\mathbf{x}`$ for $k = 0$, $`-\mathbf{A}_{f,i}\mathbf{y}_{k}`$ for a field), the three give $\mathbf{J}$ without its matrix.
  The first assembles $`Q(\mathbf{v}) = \sum_{f}\sum_{i}v_{f,i}q_{f,i}`$ for a direction given as one real vector per family (`v[f]`, of length $n_{f}$), by each family's update function, into storage of its own kept per workspace, as `directionQuadratic!` does: the body of `hMul(Q, lift(x, Y))` holds the columns $`\sum v_{f,i}\hat{\mathbf{g}}_{f,i,k}`$, half of $`\mathbf{J}^{\dagger}\mathbf{v}`$.
  The second writes the derivative of family $f$'s point errors along a motion $`\mathbf{Z} = [\mathbf{z}_{0}\ \mathbf{z}_{1} \dots \mathbf{z}_{K}]`$ of the factor ($n\times(1 + K)$, on the Lagrangian's device), $`dE_{i,1+k} = 2\mathrm{Re}(\hat{\mathbf{g}}_{f,i,k}^{\dagger}\mathbf{z}_{k})`$, into `dE` ($n_{f}\times(1 + K)$, real): the errors of $[\mathbf{x}\ \mathbf{Y}] + t\mathbf{Z}$ are $`\mathbf{E} + t\,d\mathbf{E}`$ to first order, so with $`\mathbf{Z} = \mathbf{A}_{\boldsymbol{\lambda}}^{-1}\mathbf{C}`$ for the columns $\mathbf{C}$ of $Q(\mathbf{v})$ (`solve!(Z, L, k, C)`), the row sums $`d\mathbf{E}\mathbf{1}`$ of every family are the full dual's Hessian times $\mathbf{v}$.
  The third writes $`N_{i,1+k} = \lVert\hat{\mathbf{g}}_{f,i,k}\rVert^{2}`$: $`2\mathbf{N}\mathbf{1}`$ is the diagonal of $`\tfrac{1}{2}\mathbf{J}\mathbf{J}^{\dagger}`$, the scale of a damping or a preconditioner.
  Both take `fields` and `point` as `errors!` does, come in closed form for the built-in structures (each entry to rounding relative to the terms it sums), and otherwise from the family's own function or from its `errors!` (§6.1).

Every operation that needs scratch storage takes `workspace = k` (`setMultipliers!`, `assemble!` and `wallGrams` take none); operations on distinct slots in distinct workspaces may run concurrently (`Threads.@spawn`), with the results of the same calls in sequence.
A direct solve fills the caller's `SolveSetup`, so that the solves of a caller's columns (`solve!(Z, L, k, G; setup)`) and the direct definite checks build none of it again; the `SolveSetup` owns that storage, one setup's worth, and keeps the Gram matrix of a wide factor (64 columns or more) from one solve to the next while the factor's columns stay.
From 64 factored columns, where the slot's plan keeps the whole quadratic and there are no rule parts or couplings, the `SolveSetup` keeps the factor groups' Gram matrix across the solves it is given to, direct or by conjugate gradients, with copies of the columns and cores it was formed from, so that a setup whose columns have not changed forms none of it again: it then holds a second copy of those groups' columns and cores (developer notes §10, "The Gram matrix of a wide factor"). Without a `SolveSetup` nothing is kept.

```julia
try Quad.certificates(L, 1) catch err; err isa Quad.StaleEvalSlotError end   # true
Quad.assemble!(L, 1)
setup = Quad.SolveSetup()             # what the solve builds, for later calls
stationary, fieldResults = Quad.solve!(L, 1; setup)
Quad.certificates(L, 1).certified     # false: nothing verified yet
Quad.definiteCheck!(L, 1; setup).λ > 0   # true
Quad.definiteness(L, 1)               # :verified
c = Quad.certificates(L, 1)
c.rawDual, c.dual, c.certified        # (15.555339805825241, 15.555339805825872, true)
g = Quad.gradient!(zeros(6), L, 1)    # zero for the inactive ν
E = Quad.errors!(zeros(n, 1), L, 1, 1)        # xᵢ(1 − xᵢ) at x⊛
G = Quad.hessianColumns!(zeros(n, 3), L, 1)   # ĝ_{j,0}: three active λ, K = 0
Z = zeros(n, 3)
Quad.solve!(Z, L, 1, G; setup).status # :converged, through the solve's setup
H = 2 .* (G' * Z)                     # the Hessian in the three active λ
H ≈ H'                                # true
Zcg = zeros(n, 3)                     # the same by conjugate gradients
cg = Quad.ConjugateGradient()
Quad.solve!(Zcg, L, 1, G; method = cg).status   # :converged
2 .* (G' * Zcg) ≈ H                   # true
w₀ = copy(Quad.wallDirection(L, 1))   # slot 1's eigenvector, kept
Quad.setMultipliers!(L, 2, [21.0, 1.0, 1.0, 0.0, 0.0, 0.0])   # a nearby point
Quad.assemble!(L, 2)
near = Quad.definiteCheck!(L, 2; method = Quad.PreconditionedLanczos(),
                           warmStart = w₀)
near.λ ≈ Quad.definiteCheck(Quad.quadratic(L, 2)).λ   # true
setup₂ = Quad.SolveSetup()
Quad.solve!(L, 2; wall = near.w, setup = setup₂)   # w's span eliminated
Quad.wallSpan(setup₂) == reshape(near.w, :, 1)     # true: the setup's span
G₂ = Quad.hessianColumns!(zeros(n, 3), L, 2)
Zw, Z₂ = zeros(n, 3), zeros(n, 3)
Quad.solve!(Zw, L, 2, G₂; setup = setup₂).status   # :converged, by that setup
Quad.solve!(Z₂, L, 2, G₂).status      # :converged, by one without the span
G₂' * Zw ≈ G₂' * Z₂                   # true: far from a wall the two agree
Qd = Quad.directionQuadratic!(L, [1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
y = [0.3, -0.2, 0.9]                  # slot 2 is slot 1 moved by e₁:
Quad.evaluate(Quad.quadratic(L, 2), y) -
    Quad.evaluate(Quad.quadratic(L, 1), y) ≈ Quad.evaluate(Qd, y)   # true
```

- **!** The bound is `dual`, not `rawDual`. For any computed point $\tilde{\mathbf{x}}$, $`\mathtt{D}(\boldsymbol{\lambda}) = q_{\boldsymbol{\lambda}}(\tilde{\mathbf{x}}) + \mathbf{r}^{\dagger}\mathbf{A}_{\boldsymbol{\lambda}}^{-1}\mathbf{r}`$ with $`\mathbf{r} = \mathbf{b}_{\boldsymbol{\lambda}} - \mathbf{A}_{\boldsymbol{\lambda}}\tilde{\mathbf{x}}`$, so the raw dual lies *below* the dual function, by an amount second order in the solve's residual but divided by $\lambda_{\min}$: near the wall an iterative solve with a normwise residual near $\varepsilon$ can leave it far below (developer notes §1, "Rounding and residuals"). `dual` adds $\lVert\mathbf{r}\rVert^{2}/\lambda_{\text{lower}}$, with $\lambda_{\text{lower}}$ the lower end of the last definite check's bracket (after `SplitLanczos` or `CarriedSplit`, the smaller of that and the split's bound of $\mathbf{r}^{\dagger}\mathbf{A}^{-1}\mathbf{r}$), and an allowance for rounding (`dualRounding`), and is `Inf` until a check bounds $\lambda_{\min}$ below (unless the residual is exactly zero). A dual program minimizes `rawDual` (or `penalizedDual`, built from it) and reports `dual`.
- **!** $\mathtt{D}(\boldsymbol{\lambda})$ is a bound on the primal only where $`\mathbf{A}_{\boldsymbol{\lambda}}\succ 0`$ and the inequality multipliers are nonnegative; read `certified`, which also needs valid representatives and folds (nothing checks those).
- **!** `setMultipliers!` takes every multiplier of the layout ($M + M_{\nu}$ of them, $2F$ with one instance and one store per family), and an inactive one must be zero: a store's $\nu_{f,j}$ before its first fold, the $\lambda_{f,i}$ of an instance not yet written.
- **!** The gradient, and the Hessian that `hessianColumns!` and `solve!(Z, L, k, G)` give, are those of the *penalized* dual $\breve{\mathtt{D}} = \mathtt{D} + \mathbf{R}$; the gradient is zero for inactive multipliers, which have no columns among the Hessian's; at $K = 0$ wall sources they are $\mathtt{D}$'s.

```julia
try Quad.setMultipliers!(L, 1, ones(6)) catch err; err isa ArgumentError end   # true
```

### 6.4 Before reporting a dual value

`certificates(L, k).dual` is certified to the working precision: its correction $\lVert\mathbf{r}\rVert^{2}/\lambda_{\text{lower}}$ uses the residual $\mathbf{r}$ as computed, whose own rounding can make the bound, and the displacement and gradient bounds built on it, loose by up to $`\kappa(\mathbf{A}_{\boldsymbol{\lambda}})`$ (on subset sum's negative branch after conjugate gradients a correction of $4.9\times 10^{-7}$ of the dual where the refined one was $1.3\times 10^{-16}$; after the direct solve a displacement bound of $2.1\times 10^{-8}$ for an actual $2.5\times 10^{-16}$).
Before you report a dual value, take three steps:

1. Run a definite check that bounds $\lambda_{\min}$ below as tightly as you can afford: `DirectEigen` (its bracket), `SplitLanczos` from products (its lower end, tight relative to $\lambda_{\min}$, and its bound of $\mathbf{r}^{\dagger}\mathbf{A}^{-1}\mathbf{r}$), or `ShiftInvertDavidson` where its counts serve every rule (§7.3; its counted bracket); not `InertiaCount` (its window only), nor `TwoPathDavidson`, which bounds $\lambda_{\min}$ only above, so that `dual` stays `Inf`.
2. Call `certificates(L, k; refine = true)`. It computes the residual again in twice the working precision (`Twice64` for Float64, BigFloat at twice its precision for BigFloat; `extendedType`), solves once more for $\mathbf{A}^{-1}\mathbf{r}$ with `refineMethod` (by default the Lagrangian's solve method), and bounds $\mathbf{r}^{\dagger}\mathbf{A}^{-1}\mathbf{r}$ from that solve's own residual; `dualCorrection` and `displacement` become the smaller of that bound and the plain one, rounded up into the working type, and the energy takes, for each source, the first- or second-order form whose bound is the smaller (`refined` says so). It certifies to about $\varepsilon\sqrt{\kappa}$ of the correction where $\varepsilon\kappa \lt 1$, and costs one solve and, in the extended precision on the host, two products and one more per wall source. With conjugate gradients, where that solve's own residual sets the bound (a $\lambda_{\text{lower}}$ far below the rounding of the solve's products, as at a wall's corner), the residual left is solved again in the extended precision, at most `refineRounds` times (3 by default; 0 never) and while the bound falls: each round costs a solve's iterations in that precision, and `refinement` counts the iterations and products of all. At a wall, with a direct `refineMethod`, name the span here as well (`wall`, §6.3): the refinement's solve without it leaves a residual that sets the refined bound, far above the correction it bounds. Conjugate gradients take the span too, and solve with it eliminated as the slot's solves do: through the setup of the slot's solve (`setup`, the `SolveSetup` that solve filled, whose span is then the default) where the slot is on the host and that solve named the same span, and otherwise through one that each of the refinement's solves makes, the span's own solve of $K$ columns more. Where a direct solve's residual sets a bound all the same, $`\mathbf{A}_{\boldsymbol{\lambda}}`$ has a direction that is stiff against the rest (a heavy column over a pointwise part near the wall), and the residual's parts along it are solved by a polish instead: a few steps of conjugate residuals in the working precision before that solve and after it, the last repeated at most `refineRounds` times while the residual left sets a bound (developer notes §1, "A stiff residual, polished"). The refined bounds include an allowance for the rounding of their own residuals, `roundingUnits`$`\cdot\varepsilon_{E}(2\lVert\mathbf{A}_{\boldsymbol{\lambda}}\rVert\lVert\tilde{\mathbf{x}}\rVert + \lVert\mathbf{r}\rVert)`$ in the extended precision's $`\varepsilon_{E}`$ over $\lambda_{\text{lower}}$, which shows at a wall alone (developer notes §1, "The extended residual's own rounding").
3. Report `dual` with `certified`, and `dualScale/abs(rawDual)` beside it: the cancellation that limits any evaluation of the dual in this precision.

```julia
c = Quad.certificates(L, 1; refine = true)
c.refined, c.dual >= c.rawDual, c.certified    # (true, true, true)
```

**The program's own matrix.** All of this is about $`\mathbf{A}_{\boldsymbol{\lambda}}`$ as the slot assembled it, in the working precision. The matrix that the multipliers mean, $`\sum_{j}\lambda_{j}\mathbf{A}_{j}`$ of the constraints as the program gave them, differs from it by the assembly's rounding, a few times $`\varepsilon\lVert\sum_{j}\lvert\lambda_{j}\rvert\mathbf{A}_{j}\rVert`$. Where $\lambda_{\min}$ is no larger than that, the program's own matrix can be indefinite, and its dual infinite, although the slot is `:verified`; how much of that room the assembly in fact used, only a wider type tells. For that question keep a second Lagrangian of the same program in it: from the objective converted (`Quadratic{T}(q)`, §3.5), whose type the families that a Lagrangian adopts take, with one slot, and with the weights of every family given once more, so that the wider type forms their representatives. At the slot's multipliers one count then says whether $\lambda_{\min}$ of the program's own matrix reaches, say, half the bound that the slot's check gave:

```julia
o, d₀, r, λ = 1.581, 0.3, 1.7, 3.1             # A = λ·(r·d₀) − o
objective₁ = Quad.Quadratic(1; D = [-o])
family₁ = Quad.DiagonalFamily([1.0], [0.0], [d₀]; weights = [r],
                              label = :inequality)
L₁ = Quad.Lagrangian(objective₁, [family₁]; multipliers = [λ])
Quad.assemble!(L₁, 1)
ℓ = Quad.definiteCheck!(L₁, 1).bracket[1]
ℓ > 0, Quad.definiteness(L₁, 1)                # (true, :verified)
own = Quad.Lagrangian(Quad.Quadratic{Quad.Twice64}(objective₁), [family₁];
                      multipliers = [λ])
Quad.updateRepresentative!(own, 1, [r])       # r·d₀ in Twice64
Quad.assemble!(own, 1)
half = Quad.InertiaCount(Quad.Twice64; above = ℓ / 2)
Quad.definiteCheck!(own, 1; method = half).status    # :notConcave
```

(there $\lambda r d_{0} - o$ is $2.2\times 10^{-16}$ in Float64 and $-1.5\times 10^{-17}$ for the four numbers as they are stored). A scalar constraint has no weights to give again. The second Lagrangian serves every later question about the program: give it the weights and the multipliers of the point (`updateRepresentative!`, `setMultipliers!`), assemble it, count. It stays on the host where the first is on a device.

- **!** The refinement is off by default: it costs a solve per call, and a dual program needs it only for the values it reports, not at every trial point.
- **!** It needs products in the extended precision, so it refuses quadratics with rule parts (an `ArgumentError`): their correction stays the plain one. Where $`\varepsilon\kappa(\mathbf{A}_{\boldsymbol{\lambda}})\gtrsim 1`$ it cannot help a direct solve either, since the direct method's second solve is in working precision (conjugate gradients' extended-precision rounds, step 2, can); there no double-precision evaluation certifies the dual beyond what the structure gives (developer notes §1).

### 6.5 Operations on shared state

These run serially (no operation on a slot may run meanwhile).
`updateRepresentative!` and `compress!` change the Lagrangian's quadratics: they copy the current slot's multipliers into the others and send every slot back to `:multipliers` and `:unverified`.
The wall sources change only right-hand sides, never $`\mathbf{A}_{\boldsymbol{\lambda}}`$, so labels stand: `addWallSource!` sends solved slots back to `:assembled` (they need `solve!` again), and `removeWallSource!` and `setWallMagnitudes!` need no new solve.

- `updateRepresentative!(L, f, r; instance = 1)`: write a new vector into the representative of family $f$'s instance (by the family's update function); the instance's multiplier is active from its first write;
- `compress!(L; families)`: fold the representatives into the compressed constraints, $Q_{f,j}\leftarrow\nu_{f,j}Q_{f,j} + \sum_{i}\lambda_{f,i}R_{f,i}$ over the instances $i$ that store $j$ receives, $\nu_{f,j}\leftarrow 1$, $\lambda_{f,i}\leftarrow 0$, which leaves the dual value unchanged; instance $i$ goes into store $((i - 1)\bmod s_{f}) + 1$, so with one store every instance feeds it and with one store per instance each has its own. `compress!(L; instances = [f => i, …])` folds the listed instances only, each into its default store or, as `f => (i => j)`, into store $j$ (`f => […]` lists several of either); the others keep their multipliers, and so do the stores that receive nothing;
- `addWallSource!(L, w; μ)`, `removeWallSource!(L, k)` and `setWallMagnitudes!(L, μ)`: the wall sources, kept as unit directions with magnitudes, so that shrinking the magnitudes needs no new solve; `growWalls!(L, wallCapacity)` grows the room for them, the sources and the fields kept (with a barrier model, its memory too: `memoryCapacity`, in proportion by default);
- `recombineWallSources!(L, T)`: the sources $\mathbf{W} = \hat{\mathbf{W}}\mathrm{diag}(\boldsymbol{\mu})$ become $\mathbf{W}\mathbf{T}$ ($K\times K'$), and every solved slot's fields follow without a solve, since $`\mathbf{A}_{\boldsymbol{\lambda}}(\hat{\mathbf{Y}}\mathbf{T}) = \hat{\mathbf{W}}\mathbf{T}`$: the slots keep their stages and labels, a unitary $\mathbf{T}$ changes no certificate beyond rounding, and a general one gives what a solve with $\mathbf{W}\mathbf{T}$ gives (a field whose residual the recombination raised above `refineFactor` $= 16$ times the fields' before, where a column of $\mathbf{W}\mathbf{T}$ cancels, refined by one solve, through the setup of its slot's solve, and with that solve's span, where `setups` hands it on: the `SolveSetup`s of the solved slots, in any order);
- `setBarrier!(L, options)`: give the Lagrangian a barrier model, or remove it (`nothing`), §6.6;
- `accept!(L, k)`: make slot $k$ current (only an index changes);
- `embed(L, blockSizes, into; fields, objective, families, multipliers, …)`: the Lagrangian in a larger layout, as when new moments enter as auxiliary variables; with `fields` a mixed layout, each block of `L` onto a block of its field (a complex `L`'s onto complex blocks, its wall directions realified);
- `retract(L, blocks; objective, families, evalSlots, wallSources, …)`: its inverse, as when moments leave: the objective retracted (§4.4; `objective = retract(L.objective, blocks; at)` fixes the others at a point), the families whose blocks are all kept (or those named) with their multipliers, and the wall sources' rows on the blocks kept, a direction with weight elsewhere renormalized and its magnitude multiplied by the norm of what remains; the barrier model's options, if any, carried with the memory's capacity at most the rows kept (less the equalities kept, §6.7), and the room for wall sources (`wallCapacity`, by default $L$'s) then at most what that memory holds beside its reserve.

```julia
before = Quad.certificates(L, 1).rawDual
Quad.compress!(L)                              # fold every family
Quad.multipliers(L, 1)                         # [0.0, 0.0, 1.0, 1.0, 1.0, 0.0]
Quad.assemble!(L, 1); Quad.solve!(L, 1)
Quad.certificates(L, 1).rawDual ≈ before       # true: folding moves nothing
Quad.updateRepresentative!(L, 1, [1.0, 2.0, 3.0])   # a new vector r
Quad.addWallSource!(L, [1.0, -1.0, 0.0]; μ = 0.1)
Ŵ, μ = Quad.wallSources(L)
vec(Ŵ), μ                                      # ([0.7071067811865475, -0.7071067811865475, 0.0], [0.1])
Quad.setMultipliers!(L, 1, [10.0, 0.5, 1.0, 1.0, 1.0, 0.0])
Quad.assemble!(L, 1); Quad.solve!(L, 1)
Quad.certificates(L, 1).energy > 0             # true: R of the wall source
P = Quad.pairings!(zeros(n, 2, 2), L, 1, 1)    # [x y₁] with each xᵢ(1 − xᵢ)
P[:, 2, 2] == Quad.errors!(zeros(n, 2), L, 1, 1)[:, 2]   # true: the errors
P[:, 1, 2] == P[:, 2, 1]                       # true: symmetric
point, Ŷ = Quad.moments(L, 1)                  # x⊛ and the unit field
dE = Quad.errorsAlong!(zeros(n, 2), L, 1, 1, [point μ[1] .* Ŷ[:, 1]])
dE[:, 2] ≈ 2 .* P[:, 2, 2]                     # true: along the factor itself
N = Quad.gradientNorms!(zeros(n, 2), L, 1, 1)  # ‖ĝᵢ,ₖ‖² for each xᵢ(1 − xᵢ)
N[:, 1] ≈ (0.5 .- point) .^ 2                  # true: ĝᵢ,₀ = (½ − xᵢ)eᵢ
every = n + lower.count + between.count        # the underlying constraints
E = Quad.errors!(zeros(every, 2), L, 1)        # of every family at once
E[1:n, :] == Quad.errors!(zeros(n, 2), L, 1, 1)   # true: family 1's rows first
v = [zeros(family.count) for family in (binary, lower, between)]
v[1][2] = 1.0                                  # x₂(1 − x₂) alone
Qv = Quad.underlyingQuadratic!(L, v)
Quad.evaluate(Qv, y) ≈ y[2] * (1 - y[2])       # true
Quad.setWallMagnitudes!(L, [0.01])             # no new solve needed
Quad.accept!(L, 2); Quad.currentEvalSlot(L)    # 2
bigger = Quad.embed(L, [3, 2], [1])            # an auxiliary block of 2
Quad.multipliers(bigger, 1) == Quad.multipliers(L, 1)    # true
smaller = Quad.retract(bigger, [1])            # embed's inverse
Quad.multipliers(smaller, 1) == Quad.multipliers(L, 1)   # true
Quad.removeWallSource!(L, 1); size(first(Quad.wallSources(L)), 2)   # 0
Quad.wallCapacity(L)                           # 2: the room for sources
Quad.growWalls!(L, 4); Quad.wallCapacity(L)    # 4: grown, the fields kept
```

Several instances of a family feed its compressed constraint.
A dual program that keeps the newest representatives of a family alive beside its stored past gives the family that many instances, and at each update folds the instance it is about to overwrite, alone:

```julia
Li = Quad.Lagrangian(objective, (binary, lower, between);
                     multipliers = [20.0, 1.0, 1.0], instances = [1, 2, 1])
Quad.multiplierIndices(Li, 2)                  # (λ = 2:3, ν = 6:6)
Quad.activeMultipliers(Li)[3]                  # false: instance 2 is not written
Quad.updateRepresentative!(Li, 2, [0.5, 1.0, 2.0]; instance = 2)
Quad.setMultipliers!(Li, 1, [20.0, 1.0, 0.5, 1.0, 0.0, 0.0, 0.0])
Quad.assemble!(Li, 1); Quad.solve!(Li, 1)
value = Quad.certificates(Li, 1).rawDual
Quad.compress!(Li; instances = [2 => 1])       # instance 1 of family 2, alone
Quad.multipliers(Li, 1)                        # [20.0, 0.0, 0.5, 1.0, 0.0, 1.0, 0.0]
Quad.assemble!(Li, 1); Quad.solve!(Li, 1)
Quad.certificates(Li, 1).rawDual ≈ value       # true
Quad.updateRepresentative!(Li, 2, [2.0, 1.0, 0.5])   # instance 1, written again
```

With several stores, the past is kept in parts, each with its own $\nu_{f,j}$: one store per instance keeps each instance's own past (the instances then act as families of their own, at the storage of one), and fewer stores than instances share them out.
The default fold sends instance $i$ to store $((i - 1)\bmod s_{f}) + 1$, and a fold may name its store:

```julia
Ls = Quad.Lagrangian(objective, (binary, lower, between);
                     multipliers = [20.0, 1.0, 1.0], instances = [1, 2, 1],
                     stores = [1, 2, 1])
Quad.multiplierIndices(Ls, 2)                  # (λ = 2:3, ν = 6:7)
Quad.updateRepresentative!(Ls, 2, [0.5, 1.0, 2.0]; instance = 2)
Quad.setMultipliers!(Ls, 1, [20.0, 1.0, 0.5, 1.0, 0.0, 0.0, 0.0, 0.0])
Quad.assemble!(Ls, 1); Quad.solve!(Ls, 1)
value = Quad.certificates(Ls, 1).rawDual
Quad.compress!(Ls; families = [2])             # instance i into store i
Quad.multipliers(Ls, 1)                        # [20.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0]
Quad.assemble!(Ls, 1); Quad.solve!(Ls, 1)
Quad.certificates(Ls, 1).rawDual ≈ value       # true
Quad.updateRepresentative!(Ls, 2, [2.0, 1.0, 0.5])   # instance 1, written again
Quad.setMultipliers!(Ls, 1, [20.0, 0.3, 0.0, 1.0, 0.0, 1.0, 0.8, 0.0])
Quad.compress!(Ls; instances = [2 => (1 => 2)])     # into store 2 this time
Quad.multipliers(Ls, 1)                        # [20.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0]
```

- **!** A family's instances fold into its stores, each fold into one store; distinct families never share one. Fold an instance before you overwrite its representative, or its multiplier's share of the dual is lost with the old vector.
- **!** `addWallSource!` normalizes the direction: `w` and `μ` enter as $\mu\thinspace\mathbf{w}/\lVert\mathbf{w}\rVert$, and `moments` returns the fields of the unit directions; the pairings scale them by $\boldsymbol{\mu}$.
- **!** `wallCapacity` is the number of wall sources a Lagrangian has room for (the fields' storage is allocated for it): `addWallSource!` beyond it throws; remove one first, or grow the room with `growWalls!(L, wallCapacity)`, which allocates the larger storage and copies the sources and every slot's fields into it, so that no stage, label or certificate changes.
- **!** After `recombineWallSources!` the fields' `SolveResult` has the status `:recombined`, its residual computed afresh, so `certificates(L, k).status` reads `:recombined` until the next solve: the fields come from a recombination, and the certificates' bounds (`fieldDisplacement`, `energyError`) say how accurate they are. A column of $\mathbf{W}\mathbf{T}$ that cancels to rounding throws: drop it from $\mathbf{T}$.

### 6.6 The barrier model

A Lagrangian given the option `barrier = BarrierOptions(; budget, memoryCapacity = 16, …)` (or `setBarrier!(L, options)` later) holds a barrier model that manages its wall sources for a dual program (developer notes §10, "The barrier model"): a memory of wall directions kept on the host, the sources as combinations of it, and the operations that keep the barrier accurate and of low rank; `barrierModel(L)` returns it, a `BarrierModel`; `memoryCapacity` must lie between `wallCapacity + reserve` (the option `reserve`, 2 by default) and $n$, less the objective's equalities where it is held to some (§6.7; an `ArgumentError` otherwise).
It is optional, a Lagrangian works without one, and it decides nothing by itself.
The barrier's budget is an energy $`\mathbf{R}_{\star}`$ split in equal shares over the sources, $\mu_{k}^{2} = p_{k}r/\epsilon_{k}$ with $`r = \mathbf{R}_{\star}/\sum_{k}p_{k}`$ and $\epsilon_{k}$ the unit energy, which is the log barrier's weighting at eigenvector sources. $`\mathbf{R}_{\star}`$ is the energy where the shares are set; within an inner solve, the shares frozen, the energy $\mathbf{R}$ grows as $\boldsymbol{\lambda}$ approaches the walls, to up to $`\mathbf{R}_{\star}/\omega`$ at its end (developer notes §10). $\mathbf{R}$, read at the inner optimum, is the gap term and the stopping test; $`\mathbf{R}_{\star}`$ is the schedule's variable.

**The alert and the update.**
A solve alerts the program that its slot has stepped past the wall by its label (`definiteness(L, k) === :violated`, from the direct solve's count at zero or conjugate gradients' negative curvature), and a definite check by `:violated` past the wall or `:singular` at it.
Nothing happens by itself: on an alert, the program may call `updateBarrier!(L, k)`, the update mechanism, which

1. runs the minimal eigenpair routine at slot $k$ (unless its last check gave the eigenpair, or the program gives the wall's `direction`);
2. updates the model from the eigenvector, the wall direction: when the sources' span holds most of it (`coveredFraction`, 0.75) the barrier sees this wall already and the step overshot, so nothing changes; otherwise the direction enters the memory and becomes a source, every share returning to $`\mathbf{R}_{\star}/P`$ for the new $P = \sum_{k}p_{k}$ (a model that is full makes room first: "A full model", below);
3. updates, from the new model, the Lagrangian's wall sources and fields at the anchor, the current slot when it is solved and not past the wall (else the first such slot): the decisions that read fields are made there (a full model's compaction, and the weakest source where one is replaced), and it is solved again with the new source, whose share is set there. The other slots return to `:assembled`.

A dual program has more to say, and says it in the same call: `updateBarrier!(L, k; direction, anchor, method, deflation, wall, setup, setups)`.
`direction` is the wall's direction where the program has it (the eigenvector of the check that refused a trial point, of which the program keeps a copy); `anchor` its point inside the wall, a slot that is assembled there (a full model decides from its fields, so an anchor that is not solved is then solved first); and `method`, `deflation`, `wall` and `setup` make the anchor's solve the program's own, as `solve!(L, k; …)` takes them (§6.3), into the setup that its later operations at the anchor take.
The update returns that solve's results (`stationary`, `fields`; `solves` counts the anchor's solves) and what became of the new source's share: `shares` is `:set`, or `:refused` where the anchor's unit energies are not finite and positive (an anchor at the wall, or past it), the source then keeping magnitude zero until the program sets its share at a point inside (`recentreWalls!(L, k; only = :new)`).

The program's other operations:

- `recentreWalls!(L, k)` re-anchors the sources to the Ritz vectors of their fields and gives each its share of the budget; `shrinkWalls!(L, ω)` multiplies the budget by `ω` (the schedule's $\omega \lt 1$; above one it raises the budget in place, as a back-off does), and `barrierBudget(L)` returns it. None of them solves, except that a re-centring refines by one solve any field whose residual it raised past `refineFactor` times (`setups`, as for `recombineWallSources!`, and likewise for `consolidateWalls!` and `updateBarrier!`, whose compactions recombine).
- `consolidateWalls!(L, k)` removes fields whose removal moves no point error past `feasTolerance` and neither the gap term nor $\mathbf{R}$ past `gapTolerance`$\cdot\lvert\mathtt{D}\rvert$ (the truncation), and compresses a full memory to the span of the sources and of the packs' constituents; with `pack = true` it also superposes sources whose fields overlap little on the constraints (the packing: two sources whose fields' pairing with every constraint is at most `packOverlap`, 0.2, of the fields' own, and whose pack moves the gap term within `gapTolerance`$\cdot\lvert\mathtt{D}\rvert$), which is the compaction a full model tries by itself. It returns the three steps' reports (`truncation`, `packing`, `memory`): `truncation.tail`, for one, is the number of directions dropped.
- `wallCoverage(L, direction)` is the update's coverage test for a program that makes it itself, by a threshold of its own: the share of the direction (between 0 and 1) in the span of the sources and of the packs' constituents, less the packs' blind weights; `barrierReport(L)` gathers the diagnostics in a `BarrierReport`, among them the indicators of the optimal face from the last two re-centrings with their count (`faceCount`), Pataki's bound, and the times the model grew and the sources it replaced when it was full (`growths`, `replacements`).
- `wallRitz(L, k)` gives the Ritz pairs of $`\mathbf{A}_{\boldsymbol{\lambda}}`$ on the span of the fields from inner products alone: the values `θ` and the coefficients `C` of the Ritz vectors in the fields, $`\hat{\mathbf{Y}}\mathbf{C}`$, an orthonormal basis of that span from the bottom of the spectrum, which is the warm start of the next definite check.

**A full model.**
A wall direction that is to become a source when the model holds `wallCapacity` of them already finds the model full, and the model makes room by the first of three means that does (in the update's second step):

1. its compaction, at the anchor: `consolidateWalls!(L, k; pack = true)`, which drops what is negligible and packs the sources whose fields overlap little on the constraints;
2. growth, where the option `growthLimit` allows it: the sources' capacity doubles, up to `growthLimit` (and to $n$ less the memory's reserve and the objective's equalities), and the memory grows in proportion, with a warning (twice `wallCapacity` allows one doubling); this is `growWalls!(L, wallCapacity)`, which the program can call itself, and which keeps the sources, the fields, the memory and the packs;
3. otherwise what `onFull` says: `:replaceWeakest`, the default, removes the source whose removal moves the least at the anchor, with the alert, a warning given once until the model has room again, which says how to grow the model and how many of its sources the last face count (`faceCount`) found on the optimal face; `:error` throws. With no solved slot inside the wall, both throw.

`growthLimit = 0`, the default, never grows: the model's size is the program's decision, and the alert is how the program learns that the size it chose is too small.
A model that replaces sources is too small for its wall: each replacement drops a direction that neither truncation nor packing could spare, the multipliers run into that wall again, and a dual program stalls short of its tolerances or does not converge at all (developer notes §10, "A full model"). On the alert, grow the model.

```julia
sw, vw = collect(1.0:8.0), 19.0
Lw = Quad.Lagrangian(Quad.Quadratic(8; lowRank = Quad.LowRank(sw, -vw)),
                     Quad.DiagonalFamily(zeros(8), fill(0.5, 8), ones(8);
                                         label = :equality);
                     multipliers = [1.0], wallCapacity = 3,
                     barrier = Quad.BarrierOptions(budget = 1e-2,
                                                   memoryCapacity = 5))
Quad.assemble!(Lw, 1); Quad.solve!(Lw, 1)    # the current point, inside
Quad.setMultipliers!(Lw, 2, [-0.5, 0.0])     # a trial step past the wall
Quad.assemble!(Lw, 2); Quad.solve!(Lw, 2)
Quad.definiteness(Lw, 2)                     # :violated: the alert
update = Quad.updateBarrier!(Lw, 2)          # the program's call
update.wall, update.covered, update.anchor   # (true, false, 1)
Quad.certificates(Lw, 1).energy ≈ 1e-2       # true: R = R⋆, at the current point
Quad.updateBarrier!(Lw, 2).covered           # true: the barrier sees it now
Quad.definiteCheck!(Lw, 1)
Quad.consolidateWalls!(Lw, 1).truncation.tail   # 0: nothing to drop
Quad.recentreWalls!(Lw, 1)                   # Ritz re-anchoring, equal shares
Quad.shrinkWalls!(Lw, 0.5)                   # magnitudes only, no solve
Quad.barrierBudget(Lw)                       # 0.005
Quad.certificates(Lw, 1).energy ≈ 0.005      # true
Quad.barrierReport(Lw).sources               # 1
θ, C, residuals = Quad.wallRitz(Lw, 1)       # A_λ on the fields' span
θ                                            # [1.0]: the field is an eigenvector
Quad.recombineWallSources!(Lw, fill(-1.0, 1, 1))   # W ← −W: S unchanged
Quad.certificates(Lw, 1).energy ≈ 0.005      # true
Quad.shrinkWalls!(Lw, 2)                     # a back-off: R⋆ raised in place
Quad.certificates(Lw, 1).energy ≈ 1e-2       # true
Quad.growWalls!(Lw, 4)                       # room for a fourth source
report = Quad.barrierReport(Lw)
report.wallCapacity, report.memoryCapacity   # (4, 7): the memory in proportion
Quad.certificates(Lw, 1).energy ≈ 1e-2       # true: sources and fields kept
```

A dual program's loop, in outline (the inner minimization and the restart are the program's; developer notes §10):

```julia
# L = Quad.Lagrangian(…; wallCapacity,
#                     barrier = Quad.BarrierOptions(budget = R0))
# k = Quad.currentEvalSlot(L)
# while true
#     k = innerMinimize!(L, k)   # Newton at frozen sources and magnitudes;
#                                # a trial past the wall (:violated) is
#                                # refused and the step backtracks; after
#                                # the line search, Quad.updateBarrier! at
#                                # the last trial past the wall decides at
#                                # k and solves it again when it adds a
#                                # source
#     Ŷ = Quad.moments(L, k)[2]  # the fields' Ritz vectors, Ŷ C: the start
#     Quad.definiteCheck!(L, k; warmStart = Ŷ * Quad.wallRitz(L, k).C)
#     if Quad.definiteness(L, k) in (:violated, :singular)
#         Quad.updateBarrier!(L, k)  # from this check's eigenpair; k past
#         continue                   # the wall: restart from a verified
#     end                            # point and Quad.recentreWalls!(L, k;
#                                    # only = :new) there
#     c = Quad.certificates(L, k)    # R at the inner optimum, before
#     c.energy <= εgap * abs(c.rawDual) && break   # re-centring resets it
#     Quad.consolidateWalls!(L, k)   # truncate; the memory
#     Quad.recentreWalls!(L, k)      # equal shares, the indicators
#     Quad.shrinkWalls!(L, ω)
# end
```

A program that stalls may back off where it would have shrunk the barrier: one stage of the schedule undone by `shrinkWalls!(L, 1/ω)` and followed by `recentreWalls!`.

- **!** The alert is a label, and the update is the program's call: no solve or check updates the barrier by itself. `updateBarrier!` solves the anchor again when it adds a source (`update.anchor`): an optimizer reads that point's certificates and gradient and forms its Hessian again then, and restarts its step there.
- **!** Update at the last trial past the wall, once the line search has ended, not at the full step: a full Newton step far from the wall lands far past it, where the bottom eigenvector says little about the wall the step crossed, and updating there replaces sources without progress (developer notes §10, "The default loop").
- **!** Re-centre and shrink between inner solves only. Weights that follow the multipliers are no barrier (equal shares make it the constant $rK$) or no longer convex (shares proportional to energy).
- **!** `recentreWalls!` and `consolidateWalls!` change the barrier without a solve (but for the refinement of a field they spoiled): the slot stays solved, but its certificates change (and read `:recombined`, §6.5); compute them again. Read the bracket of an inner optimum before them, not after.
- **!** Do not merge sources by adding them. Two sources with parallel fields double the moment along their common direction when added; the truncation of `consolidateWalls!` merges those, and its packing adds only sources whose fields no constraint sees together.
- **!** A pack is exact to first order on coupled problems, and exactly on decoupled blocks, but it freezes its constituents' relative weights and gives the moment's factor one column for several, which costs a dual solve its last digits (developer notes §1, "Two merges"): pack when the model is full, as its compaction does, not at every consolidation. A pack is dissolved, room permitting, at its blind spot, a crash direction that its constituents apart would see and the pack does not (in their span and orthogonal to the pack), which brings the constituents back as sources whose fields the next solve takes.
- **!** The memory lives on the host and holds `memoryCapacity` columns of length $n$ (26 GB at $n = 10^{8}$ in ComplexF64 for 16 columns, half that with `memoryType = ComplexF32`). Only the update, the memory's consolidation (`consolidateWalls!`) and growth touch it, on the host; nothing per step does. When the sources and the packs' constituents alone fill it, the model grows where `growthLimit` allows, and otherwise packs forget their constituents, largest first, with the alert (`frozen` in the update's result): they keep their shares but can no longer be dissolved.
- **!** Changes made to the sources without the model (`addWallSource!`, `removeWallSource!`, `recombineWallSources!`) are adopted at its next operation, as single sources: the packs are forgotten, and the next re-centring forms no indicators.
- **!** The alert prints Pataki's bound for the current aggregated dual as context; the model never caps the sources by it.

### 6.7 A program held to equalities

An objective held to equalities (§2.8) makes the program one on $`\mathcal{S} = \{\mathbf{x} : \mathbf{F}^{\dagger}\mathbf{x} + \boldsymbol{\varphi} = \mathbf{0}\}`$: its dual is $`\mathtt{D}(\boldsymbol{\lambda}) = \max_{\mathbf{x}\in\mathcal{S}}\mathcal{L}(\mathbf{x}, \boldsymbol{\lambda})`$, the equalities held exactly, with no multipliers.
They are the identities of a lifted program (a moment written twice, a copy equal to its original): as constraints with multipliers they would give the dual directions along which it does not change, and held here they give it none (developer notes §10, "Equalities").
Every operation on an evaluation slot is then the program's on $\mathcal{S}$:

- `solve!` gives the maximizer over $\mathcal{S}$ and the fields on its directions, $`\{\mathbf{v} : \mathbf{F}^{\dagger}\mathbf{v} = \mathbf{0}\}`$, and `definiteCheck!` the least eigenvalue of $`\mathbf{A}_{\boldsymbol{\lambda}}`$ on those directions: a slot is `:verified` where $`\mathbf{A}_{\boldsymbol{\lambda}}`$ is positive definite *there*, whatever it is elsewhere;
- `certificates` bounds the dual on $\mathcal{S}$: the residuals are taken on its directions (their part along $\mathbf{F}$ is the equalities' multipliers, no error), and the correction and the displacements take what the computed point and fields being off $\mathcal{S}$ by rounding leaves uncertain. `dual` is above $\mathtt{D}$, as always; `rawDual` may lie above it too, by at most the correction;
- the gradient, `solve!(Z, L, k, G)` (its solutions on $\mathcal{S}$'s directions) and so the Hessian formed from the solves of its columns are those of the dual on $\mathcal{S}$, and the identity $`\breve{\mathtt{D}} - \breve{\mathtt{P}} = \boldsymbol{\lambda}^{\intercal}\mathbf{e} + 2\mathbf{R}`$ holds as it does without equalities;
- a wall source acts through its part on the directions of $\mathcal{S}$, $\mathbf{P}\mathbf{w}$ with $\mathbf{P}$ the projector onto them, and is kept there: `addWallSource!(L, w; μ)` stores the direction $`\mathbf{P}\mathbf{w}/\lVert\mathbf{P}\mathbf{w}\rVert`$ with the magnitude $`\mu\lVert\mathbf{P}\mathbf{w}\rVert/\lVert\mathbf{w}\rVert`$, the same term of the penalized dual, and the barrier model's directions and re-formed sources lie there too (a direction given to `updateBarrier!` or `wallCoverage` counts by its part there);
- `wall` (§6.3) names the wall of $`\mathbf{A}_{\boldsymbol{\lambda}}`$ on $\mathcal{S}$: the span's columns are taken on its directions, where the slot's fields and its wall direction lie already, so that the span of those at a nearby point serves as it does without equalities.

```julia
held = Quad.Quadratic(3; lowRank = [Quad.LowRank([1.0, 2.0, 3.0], -3.0),
                                    Quad.Equalities([1.0, -1.0, 0.0])])
bits = Quad.DiagonalFamily(zeros(3), fill(0.5, 3), ones(3);
                           label = :equality)    # xᵢ(1 − xᵢ) = 0
H = Quad.Lagrangian(held, bits; multipliers = [2.0], wallCapacity = 1)
Quad.assemble!(H, 1); Quad.solve!(H, 1); Quad.definiteCheck!(H, 1)
xS, _ = Quad.moments(H, 1)
xS[1] ≈ xS[2]                                    # true: x₁ = x₂ is held
Quad.equalityCount(Quad.quadratic(H, 1)).real    # 1: the slot's quadratic's
Quad.certificates(H, 1).certified                # true
Quad.addWallSource!(H, [1.0, 0.0, 0.0])          # acts through its part on S
Quad.wallSources(H)[1][:, 1] ≈ [1, 1, 0] / √2    # true
Quad.wallSources(H)[2] ≈ [1 / √2]                # true
```

A lift is `embed(L, blockSizes, into; objective, families)` with the lifted objective, held to the lift's identities, and the families of the new moments: the carried wall sources, padded with zeros, are taken to the directions of the new $\mathcal{S}$.
`retract(L, blocks)` is its inverse: by default the objective is `retract(L.objective, blocks; equalities = :within)`, which drops the equalities that reach the blocks left out, as the families that reach them are dropped (§4.4).

- **!** The methods must hold equalities (§2.8): the direct ones do (on the whole path by default; with `blockPath = :blocks` or `:grouped` on the block path, the equality groups in its border, §4.5), and so do conjugate gradients and the Lanczos checks, so that a held program is solved by products as any other is (the solves of the Hessian's columns and a refinement by conjugate gradients among its operations). Conjugate gradients hold their preconditioner to the directions (§3.1) in every one of them. The constructor refuses a `solveMethod` or `eigenMethod` that does not, and a slot's operations a method given to one call; it also refuses an objective whose equalities are dependent. Where the objective or a family has rule parts, the methods by products hold the equalities and the direct ones refuse (§2.8), so they are such a program's defaults: `solveMethod = ConjugateGradient(T)` and `eigenMethod = PreconditionedLanczos(T)` (a split can be named in its place); its slots take a wall's span by those methods (§6.3).
- **!** A source with no part on the directions of $\mathcal{S}$ is refused. `wallSources(L)` shows the sources as kept, not as given.
- A mixed program (§4.6) holds its equalities on its rows, where a complex equality is two real ones: `equalityProjector(L)` is the rows' projector, and `equalityErrors(quadratic(L, k), x)` gives a complex equality's error as a complex number.
- **!** `equalityErrors(quadratic(L, k), x)` is the equalities' error at a point, and the solves' `equalityError` (in `certificates(L, k).stationary` and `.fields`) the largest at the slot's point and fields.

### 6.8 A structure of your own

The built-in structures are the ones the package holds. A program with another writes it, from four things (`ConstraintFamily(representative, update!, combine!, errors!; count, label, …)`, §6.1):

- *the representative* $R$, one quadratic of the structure on the family's own blocks, $\sum_{i}r_{i}q_{i}$ for the first $\mathbf{r}$. The Lagrangian copies it, for the compressed constraint and for each slot, and the structure of the copies never changes (supports, ranks, coupling patterns): the functions write values into parts that are there.
- `update!(R, r)` writes $\sum_{i}r_{i}q_{i}$ into the parts of `R`.
- `combine!(T, λ, R, ν, Q)` writes $\lambda R + \nu Q$ into `T`, part by part. `T` may be `Q`, so each part is read before it is written, as a broadcast in place does.
- `errors!(E, x, Y)` writes the point errors, $E_{i,1} = q_{i}(\mathbf{x})$ and $`E_{i,1+k} = -\mathbf{y}_{k}^{\dagger}\mathbf{A}_{i}\mathbf{y}_{k}`$, given the rows of $\mathbf{x}$ and of the fields on the family's blocks.

`fixedColumns` names the columns of the representative's factor groups that neither function writes (`:all` for every column), which a slot's assembly merges with equal columns of other terms.
The arrays that the functions hold are theirs: nothing moves them to the Lagrangian's device or converts them to its precision, as it does a built-in structure's data, so they are made there; and on a device their arithmetic is the package's, broadcasts, reductions and products.

The example bounds the power through two given directions, $`q_{i}(\mathbf{x}) = c_{i} - (\mathbf{a}_{i}^{\intercal}\mathbf{x})^{2} \geq 0`$. Its representative, $`\sum_{i}r_{i}q_{i} = \mathbf{r}^{\intercal}\mathbf{c} - \mathbf{x}^{\intercal}\mathbf{A}\,\mathrm{diag}(\mathbf{r})\,\mathbf{A}^{\intercal}\mathbf{x}`$, is one factor group whose columns $\mathbf{A}$ are fixed and whose core is written.

```julia
directions = [1.0 0.0; 1.0 1.0; 0.0 1.0; 0.0 2.0]   # a₁ and a₂, as columns
caps = [1.0, 2.0]                             # qᵢ(x) = capsᵢ − (aᵢᵀx)² ≥ 0
bounded = Quad.Quadratic(4; c = sum(caps), lowRank = Quad.LowRank(
    directions, zeros(2), [1.0 0.0; 0.0 1.0]))    # Σᵢ qᵢ: r = (1, 1)
function boundedUpdate!(R, r)                 # the constant and the core
    R.c = sum(r .* caps)
    only(R.lowRank).C .= Diagonal(r)
    return R
end
function boundedCombine!(T, λ, R, ν, Q)       # the columns stay as they are
    T.c = λ * R.c + ν * Q.c
    only(T.lowRank).C .= λ .* only(R.lowRank).C .+ ν .* only(Q.lowRank).C
    return T
end
function boundedErrors!(E, x, Y)
    E[:, 1] .= caps .- abs2.(directions' * x)
    E[:, 2:end] .= .-abs2.(directions' * Y)
    return E
end
power = Quad.ConstraintFamily(bounded, boundedUpdate!, boundedCombine!,
                              boundedErrors!; count = 2, label = :inequality,
                              fixedColumns = :all)
power isa Quad.ConstraintFamily, power isa Quad.DiagonalFamily   # (true, false)
gain = Quad.Quadratic(4; b = [1.0, 0.5, -0.5, 0.25], D = fill(0.1, 4))
Lp = Quad.Lagrangian(gain, power; multipliers = [1.5], wallCapacity = 1)
Quad.updateRepresentative!(Lp, 1, [2.0, 0.5])       # r = (2, ½)
Quad.assemble!(Lp, 1); Quad.solve!(Lp, 1); Quad.definiteCheck!(Lp, 1)
Quad.definiteness(Lp, 1)                            # :verified
Quad.applyA(Quad.quadratic(Lp, 1), [1.0 0 0 0; 0 1 0 0; 0 0 1 0; 0 0 0 1]) ≈
    0.1I + 1.5 .* directions * Diagonal([2.0, 0.5]) * directions'   # true
xp = Quad.moments(Lp, 1)[1]                         # the slot's point
Quad.errors!(zeros(2, 1), Lp, 1, 1)[:, 1] ≈
    caps .- (directions' * xp) .^ 2                 # true
```

Everything else comes from `errors!`: the pairings and the derivative along a motion by its polarization, the gradient norms from probes (§6.3).
Where their rounding or their cost matters the structure gives its own (`pairings`, `crossPairings`, `errorsAlong`, `gradientNorms`); here the pairings, $`-\mathrm{Re}(\overline{\mathbf{a}_{i}^{\dagger}\mathbf{z}_{k}}\,\mathbf{a}_{i}^{\dagger}\mathbf{z}_{l})`$ over the factor's columns $`[\mathbf{x}\ \mathbf{Y}]`$, with $c_{i}$ at the point's own entry.

```julia
function boundedPairings!(P, x, Y)
    V = directions' * [x Y]                   # aᵢᵀ of each column of the factor
    for k in axes(V, 2), l in axes(V, 2)
        P[:, k, l] .= .-V[:, k] .* V[:, l]
    end
    P[:, 1, 1] .+= caps
    return P
end
closed = Quad.ConstraintFamily(bounded, boundedUpdate!, boundedCombine!,
                               boundedErrors!; count = 2, label = :inequality,
                               fixedColumns = :all,
                               pairings = boundedPairings!)
Lc = Quad.Lagrangian(gain, closed; multipliers = [1.5], wallCapacity = 1)
Quad.updateRepresentative!(Lc, 1, [2.0, 0.5])       # Lp's r
for M in (Lp, Lc)
    Quad.addWallSource!(M, [1.0, 0.0, 0.0, 0.5]; μ = 0.2)
    Quad.assemble!(M, 1); Quad.solve!(M, 1)
end
Pc = Quad.pairings!(zeros(2, 2, 2), Lc, 1, 1)       # the structure's own
Pc ≈ Quad.pairings!(zeros(2, 2, 2), Lp, 1, 1)       # true: the polarization's
Pc[:, 2, 2] ≈ Quad.errors!(zeros(2, 2), Lc, 1, 1)[:, 2]   # true: the errors
```

A family's functions are read off it as they were given, `power.update!`, `power.combine!`, `power.errors!`, and `closed.pairings!` (`nothing` where there is none).
A built-in family's first three read the same way (`defined.errors!` and `copies.errors!` in §6.1's example), and given back to `ConstraintFamily` together, with another representative of the structure, they make a family of that structure again.

- **!** `combine!` is called with `T === Q` at every fold: a rule that writes a part of `T` and then reads the same part of `Q` folds wrongly, without an error.
- **!** A structure's own functions on a device: their arrays are not moved with the Lagrangian (`adapt`), and are not converted by `Lagrangian`'s element type.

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

## 8. Errors

| exception | when | what to do |
|---|---|---|
| `DimensionMismatch` | an argument's size does not match the quadratic (`x` of length $n$, `Y` with $n$ rows), or a placed block's size its target's | check the layout (`blockRange`) |
| `ArgumentError` | an invalid option or argument: negative tolerances, outputs that alias inputs, a support beyond the blocks, an inactive multiplier that is not zero, too many wall sources, a non-finite quadratic in the direct methods | the message names it |
| `RuleUndefinedError` | an operation on a quadratic with a `:rule` label but no rule term for it (§4.3) | give the rule as `rules = RuleTerm(…)`, or couple other blocks to its ports |
| `RuleCouplingError` | the parts of a quadratic with rule parts do not compose for `DirectSolve`, `DirectEigen`, `InertiaCount` and the Davidson methods (`CertifiedDavidson` through its search; §7.2, §7.3) | change the couplings, or use `ConjugateGradient`, `PreconditionedLanczos` or `SplitLanczos` |
| `RuleUnsupportedError` | a method needs what a rule does not provide: counts without a factorization, `traceInner` with rules (§7.2, §7.3) | the message names the route that works |
| `StaleEvalSlotError` | an operation on an evaluation slot before the stage it needs (§6.3) | `assemble!` and `solve!` the slot |
| `SingularException`, `PosDefException` | `solveLU` on an exactly singular matrix, `solveTriangular` on a triangle with a zero on its diagonal, `choleskySolve` on a matrix that is not positive definite (§3.5) | |
| `ErrorException` | faer's bridge failed: its library is not built (with faer selected), a routine panicked, or the Hermitian eigensolver or the singular value decomposition did not converge | the message says which; `Pkg.build("Quadratics")` builds the library, and `setCPUBackend!(LapackBackend())` runs the same routines through LAPACK |

```julia
try Quad.evaluate(q, ones(4)) catch err; err isa DimensionMismatch end   # true
```

## 9. Index of public names

| names | section |
|---|---|
| `Quadratic`, `ComplexQuadratic`, `LowRank`, `OffsetDiagonal` | §2.1 |
| `constantTerm`, `linearTerm` | §2.2 |
| `evaluate`, `pair` | §2.3 |
| `Lifted`, `lift`, `hPair`, `hMul`, `hMul!`, `liftedFactor`, `traceInner`, `homogeneousMatrix` | §2.4 |
| `applyA`, `applyA!`, `normBound`, `spectrumBounds`, `hasNormBound` | §2.5 |
| `weightedSum`, `weightedSum!`, `scale`, `scale!` | §2.6 |
| `adapt` | §2.7 |
| `Equalities`, `isEquality`, `equalityCount`, `equalityErrors`, `equalityProjector`, `ontoEqualities!`, `EqualityProjector` | §2.8 |
| `solve`, `SolveResult`, `SolveMethod`, `DirectSolve`, `ConjugateGradient`, `withFields` | §3.1, §3.2, §3.4 |
| `definiteCheck`, `EigenResult`, `EigenMethod`, `DirectEigen`, `PreconditionedLanczos`, `SplitLanczos`, `CarriedSplit`, `WallComplement`, `InertiaCount` | §3.3 |
| `LinearAlgebraBackend`, `FaerBackend`, `LapackBackend`, `DeviceBackend`, `JuliaBackend`, `linearAlgebraBackend`, `setCPUBackend!`, `cpuBackend`, `multiply`, `multiply!`, `innerProduct`, `solveLU`, `factorLU`, `solveTriangular`, `LUFactorization`, `choleskySolve`, `isPositiveDefinite`, `hermitianEigen`, `hermitianEigenvalues`, `hermitianInertia`, `hermitianPart`, `gramRange`, `hermitianPencil`, `singularDecomposition`, `singularValues`, `factorCholesky`, `columnQR`, `Twice64`, `extendedType` | §3.5 |
| `BlockLayout`, `blockCount`, `blockRange`, `blockView` | §4.1 |
| `isMixed`, `blockField`, `blockSize`, `realified`, `coordinates` | §4.6 |
| `PointwiseCoupling`, `PointwiseStructure`, `PointwiseFactorization` | §4.2 |
| `RuleUndefinedError` | §4.3, §8 |
| `place`, `PlacedQuadratic`, `embed`, `retract` | §4.4, §6.5 |
| `blockPlan`, `BlockPlan` | §4.5, §6.2 |
| `Workspace`, `workspaceArray` | §5.1 |
| `solve!`, `definiteCheck!` | §5.2 |
| `sumPlan`, `SumPlan` | §5.3 |
| `ConstraintFamily`, `DiagonalFamily`, `ProductFamily`, `PointwiseFamily`, `RuleFamily`, `LiftedFamily`, `DefinitionFamily`, `ScalarConstraint` | §6.1 |
| `Lagrangian`, `currentEvalSlot`, `quadratic`, `moments`, `multipliers`, `multiplierIndices`, `activeMultipliers`, `labels`, `definiteness`, `wallDirection`, `wallSources`, `wallCapacity`, `wallGrams` | §6.2 |
| `setMultipliers!`, `assemble!`, `certificates`, `DualCertificates`, `gradient!`, `errors!`, `crossPairings!`, `pairings!`, `hessianColumns!`, `solve!` for a slot's right-hand sides, `SolveSetup`, `wallSpan`, `holdsBasis`, `directionQuadratic!`, `underlyingQuadratic!`, `errorsAlong!`, `gradientNorms!`, `StaleEvalSlotError` | §6.3 |
| `updateRepresentative!`, `compress!`, `addWallSource!`, `removeWallSource!`, `growWalls!`, `setWallMagnitudes!`, `recombineWallSources!`, `accept!` | §6.5 |
| `BarrierOptions`, `BarrierModel`, `BarrierReport`, `setBarrier!`, `barrierModel`, `updateBarrier!`, `recentreWalls!`, `shrinkWalls!`, `barrierBudget`, `wallCoverage`, `consolidateWalls!`, `barrierReport`, `wallRitz` | §6.6 |
| `RulePart`, `OperatorRule`, `PortRule`, `RuleParameter`, `DiagonalParameter`, `PortParameter`, `applyRule!`, `applyOperator!`, `portCount`, `applyPort!`, `applyPortAdjoint!`, `ruleNormBound`, `operatorNormBound`, `portNormBound`, `operatorDiagonal`, `portDiagonal`, `portColumnNorms`, `rulePreconditioner`, `hasRuleFactorization`, `ruleFactorization`, `ruleInertia`, `perturbedPivots`, `backwardError`, `ruleWitnesses`, `parameterSize`, `absorbsPorts`, `absorb!`, `combineParameters!`, `parameterArrays`, `DenseRule`, `DensePortRule` | §7.1 |
| `RuleTerm`, `RuleCouplingError` | §7.2 |
| `TwoPathDavidson`, `ShiftInvertDavidson`, `CertifiedDavidson`, `RuleUnsupportedError` | §7.3 |
| `checkRule`, `RuleReport` | §7.4 |
| `ImproperParameter`, `hasImproperFactorization`, `hasImproperPreconditioner` | §7.6 |
