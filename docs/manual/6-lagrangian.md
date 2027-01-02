[Quadratics manual](../manual.md) · previous: [5. What a dual step needs](5-dualStep.md) · next: [7. Rule parts](7-ruleParts.md)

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

[Quadratics manual](../manual.md) · previous: [5. What a dual step needs](5-dualStep.md) · next: [7. Rule parts](7-ruleParts.md)
