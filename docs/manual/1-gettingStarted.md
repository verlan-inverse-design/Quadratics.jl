[Quadratics manual](../manual.md) · next: [2. Quadratics](2-quadratics.md)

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

[Quadratics manual](../manual.md) · next: [2. Quadratics](2-quadratics.md)
