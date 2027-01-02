[Quadratics manual](../manual.md) · previous: [4. Blocks, couplings and placement](4-blocks.md) · next: [6. The Lagrangian](6-lagrangian.md)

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

[Quadratics manual](../manual.md) · previous: [4. Blocks, couplings and placement](4-blocks.md) · next: [6. The Lagrangian](6-lagrangian.md)
