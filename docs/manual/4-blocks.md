[Quadratics manual](../manual.md) · previous: [3. Solves and definiteness checks](3-solves.md) · next: [5. What a dual step needs](5-dualStep.md)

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

[Quadratics manual](../manual.md) · previous: [3. Solves and definiteness checks](3-solves.md) · next: [5. What a dual step needs](5-dualStep.md)
