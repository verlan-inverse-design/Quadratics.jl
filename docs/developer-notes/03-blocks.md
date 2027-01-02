[Developer notes](../developer-notes.md) · previous: [2. The quadratic type](02-quadraticType.md) · next: [4. Placement and weighted sums](04-placement.md)

## 3. Blocks

Decisions of the eighth design discussion (2026-11-19), revised in the ninth (2026-11-20) to factor the pointwise part instead of storing its eigenbasis (§5).
The code is `src/blocks.jl` (layouts, labels, couplings and the row helpers), with every operation in `src/quadratic/operations.jl` working by group and coupling.

The variable splits into blocks, one per optimization variable: the design variable and its auxiliaries, which is the lever for adding moment auxiliaries to a Lagrangian (§10, `embed`).

- **The layout.** $K$ blocks (default 1) with sizes $n_{k}$ and offsets $o_{k}$, $`\mathbf{x}_{k} = \mathbf{x}[o_{k}+1 : o_{k}+n_{k}]`$, held on the host; $\mathbf{x}$, $\mathbf{b}$ and $\mathbf{D}$ stay flat, so Lanczos, conjugate gradients and the GPU rules need no change.
  With $K = 1$, or with any layout that has no couplings and the factored part on every block, every result is bit for bit what it was before blocks: checked on 312 results (every operation, `solve`, `definiteCheck`, conjugate gradients and Lanczos, in four precisions), and kept since by the harness (§9).
- **One logical factored part, stored in factor groups with block support.** Group $g$ keeps $`\mathbf{U}_{g}`$ only on the rows of its support $\mathrm{supp}(g)$, a sorted list of blocks stacked in that order, with its own offsets $`\boldsymbol{\beta}_{g}`$ and core $`\mathbf{C}_{g}`$; the stacked core is $`\mathrm{blockdiag}(\mathbf{C}_{g})`$, and block $(k, l)$ of $\mathbf{A}$ receives $`\sum_{g}\mathbf{U}_{g,k}\mathbf{C}_{g}\mathbf{U}_{g,l}^{\dagger}`$ over the groups whose support holds both.
  Each group keeps the offset form, so every block is Hermitian by construction and no square is expanded.
  Groups with equal supports merge, equality groups apart (§2) and in a mixed quadratic the real apart from the complex, so there is at most one group per support and kind.
  Every product with a group runs over the rows it shares with the other operand, one product per run of consecutive shared blocks; a group on every block against the flat $\mathbf{x}$ is the single product of before.
  Low rank per block pair was rejected: it would need Hermiticity enforced across $(k, l)$ and $(l, k)$, and an off-diagonal block would lose the offset form.
- **Pointwise couplings** $\boldsymbol{\Xi}$ are the only other storage: between two blocks $k\neq l$, one-to-one (partial) index maps set $`\mathbf{A}_{kl}[r_{i}, c_{i}] = \xi_{i}`$ and the mirror $\overline{\xi_{i}}$.
  Examples are an $\mathbf{x}\leftrightarrow\mathbf{y}$ auxiliary pairing (the identity map), lifting's symmetric duplicates and idempotence.
  A coupling has rank up to its length, so it cannot go into the factored part; many-to-one (Kronecker) couplings are rules over variable fields (§11), and there are no couplings inside a block.
  Couplings are stored with $k \lt l$ and their pattern $(k, l, \text{rows}, \text{cols})$ is compared by value (`_pattern`); equal patterns merge.
  They are applied as gathers and collision-free scatters, one coupling after another, so a target shared by two couplings is safe.
  The components they form have no size limit: past pairs, the solvers factor them as one sparse matrix (§5), at the cost of its fill.
  Checking the maps once took most of the time to build a million-entry coupling (`allunique` hashes); `_noRepeats` checks with one pass over a mask instead.
- **Rule labels are additive.** A symmetric $K\times K$ matrix of `:matrix` or `:rule`, where `:rule` means a rule part *in addition to* the stored parts (photonics needs $`\mathbf{D}_{p}`$ plus a Green-function rule).
  A block with a rule term (§11) is labelled `:rule`; every operation on a quadratic with a `:rule` label that has no rule term, or one off the diagonal outside the blocks of one rule over variable fields (§11; otherwise a rule lives on one block, and other blocks couple to its ports), throws `RuleUndefinedError`, naming the block and the fix; constructors, accessors, `copy`, `adapt` and `show` do not.
- **Couplings on ports.** A coupling's sides may attach to ports (`ports = (p_k, p_l)`, §11): port 1 is a block's own coordinates, port $j\geq 2$ the output $`\mathbf{L}_{j}\mathbf{x}`$ of the port rule on that block. The ports are part of the pattern, mirrored with it when a coupling is stored with $k \lt l$.
  The internal constructor `_coupling` takes them without a default, so that no rebuild of a coupling can drop them: one that moved a coupling's values to the quadratic's device did, until 2026-11-28, and stored a port coupling as a plain one.

**The row helpers.**
A support's stacking places its blocks one after another: `_supportSize` is its number of rows and `_stackingStarts` where each block starts in it.
`_sharedRuns(layout, a, b)` lists the rows two supports share as pairs (rows in the stacking of $a$, rows in the stacking of $b$), one pair per maximal run of consecutive blocks present in both, and every product between a group and an operand (another group, the flat $\mathbf{x}$, a block of fields) is one product per run.
`_coversAll` recognizes the single run that covers both stackings entirely: the operation is then the plain one on the whole arrays, which is the code path, and the rounding, of a quadratic with one block, and this is how the bit-identity of §9 is kept.
`_supportRows` gives the rows of $\mathbf{X}$ that a support stacks: $\mathbf{X}$ itself for every block, a view for one run, a gather otherwise.
`_rowView` and `_gather` take rows of a vector or matrix alike, and `_denseRows` gathers scattered rows that will be read more than once, since every read through an index view is a scattered load (the pairs' eigendecompositions read $\mathbf{D}$'s rows twice: 3.3 ms through views, 1.9 ms gathered, on 43116 scattered pairs).

**Mixed real and complex blocks (2026-12-14).**
Stage 1 of the plan `docs/plans/mixedFields.md`, the families and Lagrangians of its stage 3 and the pointwise family of its stage 4, and its stage 3b, rule parts on mixed layouts (§11, "Rules on mixed layouts"), in `src/mixed.jl`, with the layout's helpers in `src/blocks.jl`, the Lagrangian's in `src/qcqp/` and the rules' in `src/rules/realified.jl`.

- **The variable and its vectors.** `BlockLayout(sizes; fields)` gives each block a field, and $`\mathbf{x}\in\mathcal{V} = \bigoplus_{k}\mathbb{F}_{k}^{n_{k}}`$.
  The vectors are real: a complex block of $n_{k}$ coordinates holds them interleaved in $2n_{k}$ rows, so $`\mathbf{A}_{\mathcal{V}}`$ is a real symmetric matrix of order $`n_{\mathbb{R}} = n_{r} + 2n_{z}`$, and every statement about definiteness, counts and the dual is about it ("The mathematics of mixed fields", below).
  The layout keeps the rows of each block as its `sizes`, so `blockRange`, the stackings of supports and every row helper are the realified layout's unchanged; `blockSize` gives coordinates.
  A mixed quadratic's element type is real and its `n` is $`n_{\mathbb{R}}`$.
- **The parts in their fields.** $\mathbf{b}$, $\mathbf{D}$ and the diagonal's parts are real, on the rows; a complex factor group stays complex on the coordinates of its support, and a real one is real on its rows; a coupling joins coordinates, complex where either block is, its global indices those of the coordinates.
  Parts are given per coordinate or, for a vector or a diagonal, on the rows, which their lengths tell apart (they coincide only without complex blocks, where the two readings agree).
  A group's field is its data's: real data on the coordinates of a support with a complex block become a proper complex group, and real data on the rows a real group there, improper on its complex blocks.
  Completed squares (§2) apply to the real groups only, whose rows are $\mathbf{b}$'s.
- **Products on the parts as stored, with $\boldsymbol{\Pi}$ on the way back.** The pairings and products (`evaluate`, `pair`, `hPair`, `hMul!`, `applyA!`) run as for one field on the rows.
  A complex group gathers the coordinates of its support from the interleaved rows, one broadcast per run of blocks of one field (`_fieldRuns`), multiplies, and adds back the real part to real blocks and to the homogeneous row, both parts to complex blocks ($\boldsymbol{\Pi}$; 1.1 of the mathematics below); the couplings gather the coordinates of every block once and apply as for one field.
  On 40 random instances of the reference with every kind of part (below), they agreed with it to $1.5\times 10^{-16}$ of their terms' magnitudes, on the CPU and on JLArrays.
- **Everything that reads the structure runs on the realification**, the plain real quadratic of the same form on the rows, made at each call (`_realification`): the direct and iterative solves and the definite checks of every method (after the groups are brought to a basis of their columns, each in its own field, but for those that the realification brings together with the other field's, which go to theirs there: §6, "The columns' basis"), block plans (a border names q's groups, mapped to the realification's one group per support; each chunk keeps its phase-normalized pairs, and a proper chunk runs as a complex quadratic, §6, "Mixed chunks"), `normBound`, `spectrumBounds`, `traceInner` (of two mixed quadratics of one layout: a pure complex one pairs with a mixed one as `realified(q)`, and quadratics whose rows agree but whose fields differ are refused) and `homogeneousMatrix`.
  A complex group becomes its $2r$ realified columns $`[\boldsymbol{\Pi}\mathbf{U}\ \boldsymbol{\Pi}(i\mathbf{U})]`$, the real and imaginary parts of $`\mathbf{U}^{\dagger}\mathbf{x}`$, with the offsets $`(\mathrm{Re}\,\boldsymbol{\beta}, \mathrm{Im}\,\boldsymbol{\beta})`$ and the core $`[\mathrm{Re}\,\mathbf{C}\ \ {-\mathrm{Im}\,\mathbf{C}};\ \mathrm{Im}\,\mathbf{C}\ \ \mathrm{Re}\,\mathbf{C}]`$, and the groups on one support merge.
  A coupling $\xi = a + ib$ becomes one-to-one real couplings between the rows it joins: between complex blocks $a$ on (Re, Re) and (Im, Im), and the twist, $-b$ on (Re, Im) and $b$ on (Im, Re); from a real block to a complex one $a$ and $-b$; from a complex block to a real one $a$ and $b$.
  Their patterns and the pointwise structure of the realification are built with the quadratic and kept as its `pointwise`, a `_MixedStructure`, so that a call makes only values.
  The realification is exact (copies and signs): it agreed with the reference entry for entry, but for the rounding of couplings that merge.
  The results are in the mixed quadratic's own vectors, with counts in real dimensions (R3). On the reference, solves at definite points agreed with its solution to $1.3\times 10^{-14}$ and minimum eigenvalues to $1.3\times 10^{-15}$ of $\lVert\mathbf{A}\rVert$; on the complex-path oracle, a pure complex quadratic against `realified(q)`, values, solves and eigenvalues agreed to $7\times 10^{-15}$ and every negative count doubled.
- **Why a real core.** Every coefficient of a projected method is then real by type (1.3 of the mathematics below), so Rayleigh–Ritz over vectors of $\mathcal{V}$ cannot return the complex embedding's eigenvalue. The battery's case, a complex group on a real block, has $\lambda_{\min} = 0.4$ on $`\mathbb{R}^{2}\oplus\mathbb{C}`$ where the embedding has $-0.2$, and every method finds 0.4.
- **The cost** is one realification per call: a complex group's $2r$ real columns hold twice its complex storage for the call, and a pair with a complex coordinate becomes real pairs under a phase, which factor in closed form (§5, "Phase-normalized pairs"), except at a call whose diagonal differs on such a coordinate's rows, where it is a component of four or three rows on the sparse path. Against the complex path on pure complex quadratics the realification costs 2.0 to 2.9 times as much on complex pairs with a group, twice the flops in its Gram matrices of $2r$ real columns, and at most 1.7 times on the photonic shape, whose rule factors as a complex one on both paths (§9, "Phase-normalized pairs", for the measurement; a block plan's proper chunks run complex since that evening, §6, "Mixed chunks").
- **Sums** keep the fields: a mixed term goes into a container with fields (`weightedSum(…; blockSizes, fields)`, `embed(…; fields)`), each block onto a block of its field, a real term onto real blocks, and a pure complex one onto complex blocks, its parts over $\mathbf{x}$ realified as they are added (`_addPlaced!`: each coordinate on its two rows, a complex value as its real and imaginary parts, a weight on both) and its groups and couplings as they are, which is what its `realified(q)` would add. Groups merge by support and field (a complex and a real group on one support stay apart, and merge in the realification), and the couplings of a sum are placed on coordinates.
- **The reference.** `test/mixedReference.jl` builds the realified homogeneous matrix of mixed data from the mathematics alone, with the magnitudes of each entry's terms, by two routes checked against each other at 256 bits: the parts' realified entries one by one, which it returns, and the polarization of the value (§9, "The test suites' references"); `test_mixed.jl` checks the storage, the kernels and the realification against it, and `test_stress.jl` runs a mixed campaign against it (`hardMixedData`: random parts of every kind with the hard features at once, the quadratic parts scaled by 1, $10^{100}$ and $10^{-100}$ beside a linear part of order one).
  The polarization was the matrix returned until that campaign: a polarized entry rounds on the scale of the value's largest terms, and at $10^{-100}$ lost the quadratic parts, so that all 98 of its findings there were the reference's; the direct route rounds each entry on the scale of its own terms.
- **Lagrangians.** A mixed objective takes families of every field, each onto blocks of its fields: a real family onto real blocks, a mixed one by its fields, and a pure complex one onto complex blocks (R4).
  A pure complex family keeps its type, its functions and its terms: wherever the Lagrangian hands it vectors it hands the complex coordinates of its blocks, gathered from the rows (`_familyRows`, by `_familyOnCoordinates`), and wherever its terms' products return to the Lagrangian they are realified (`_scatterRows!`, the Hessian's columns); the slot's sum takes its terms as above.
  So a complex family enters a mixed Lagrangian unchanged, and so does a complex Lagrangian, by `embed(L, sizes, into; fields)`, its wall directions realified.
  A slot keeps its quadratic's realification, made with its solved form at the first use after an assembly (`_solvedForm`), on which its solves, checks and setups run (`_structural`): the factorization, the plan and the Gram matrix kept across its operations (in a caller's `SolveSetup`, §10) are the realification's, and the products, the dual's value and the point errors stay on the stored parts.
  The internal bounds and scales that the certificates read of a mixed quadratic, a slot's or a family's (`_evaluationScale`, `_pointwiseNorm`, `_factoredNorm`, `_keptNormBound`), read its realification, whose magnitudes bound those of its stored parts ($`\lvert\mathrm{Re}\,z\rvert + \lvert\mathrm{Im}\,z\rvert\geq\lvert z\rvert`$).
  Checked two ways (`test_mixed.jl`). A complex Lagrangian of every built-in family, a second instance written and folded into a store, against the same Lagrangian with its objective realified: every certificate, the moments, the gradient, the Hessian, its columns and its products, the point errors and the cross pairings agreed to $3\times 10^{-16}$. A Lagrangian with a real density and a complex field, a real, a complex and a mixed family (the perspective envelope of the next item, as a family of one's own), a mixed scalar constraint and a `PointwiseFamily` with every datum, against the dense Lagrangian built piece by piece from the realified stored parts (`test_mixed.jl`, on the CPU in Float64): the slot's quadratic equals the pieces' sum entry by entry to $6.3\times 10^{-17}$ of the terms' magnitudes; the dual's bracket held, the raw dual within $1.7\times 10^{-15}$ of the Lagrangian's $D(\boldsymbol{\lambda})$ under a rounding allowance of $2.0\times 10^{-13}$; $\tilde{\mathbf{x}}$ lay $2.4\times 10^{-16}$ from the slot's $`\mathbf{x}_{\circledast}`$, within the displacement of $8.0\times 10^{-16}$ and the refined one, equal to it to 11 ulps (the pieces' $`\mathbf{x}_{\circledast}`$, $1.5\times 10^{-16}$ away through the assembly's rounding, is not what the displacements bound: §1, "Rounding"); the Hessian's columns agreed with the pieces', and the Hessian with $`2\sum_{k}\mathbf{G}_{k}^{\intercal}\mathbf{A}_{\boldsymbol{\lambda}}^{-1}\mathbf{G}_{k}`$ to $2.1\times 10^{-16}$ and with central differences of the gradient in Double64 to $2.8\times 10^{-16}$ (the Double64 Lagrangian's own Hessian to $5.4\times 10^{-21}$, the differences' error).
- **The pointwise family across fields** (R8, `PointwiseFamily`): $n$ constraints on blocks of $n$ coordinates each, constraint $i$ joining the $i$-th coordinates of every block, $q_{i} = c_{i} + 2\sum_{k}\mathrm{Re}(\overline{b_{ki}}x_{ki}) - \sum_{k}d_{ki}\lvert x_{ki}\rvert^{2} - 2\sum_{(k,l)}\mathrm{Re}(\overline{x_{ki}}\xi_{kl,i}x_{li})$, the blocks of one field or of both: the perspective envelope $M^{2}\rho_{i} - \lvert p_{i}\rvert^{2}\geq 0$ is $b_{1i} = M^{2}/2$ on a real block and $d_{2i} = 1$ on a complex one, and a field of several components, the plan's $`\lVert\mathbf{p}_{i}\rVert^{2}`$, takes a complex block for each.
  The data are kept as columns, one per block ($\mathbf{B}$ and $\mathbf{D}$, $n\times m$) and one per coupled pair ($\boldsymbol{\Xi}$, the pairs on the host in the order of the representative's couplings), so that every operation is a broadcast per block or pair.
  The representative $\sum_{i}r_{i}q_{i}$ adds no factor group: a diagonal on each block and a pointwise coupling for each pair, none for the envelope.
  The update writes a complex block's rows of a mixed representative from the real and imaginary parts of its data, and a weight on both rows of its coordinate (`_writeBlock!`); the point errors read the blocks' coordinates; the cross pairings have the closed form $`\max_{i}\lvert\mathrm{Re}(\sum_{k}d_{ki}\bar{y}_{ki}y'_{ki} + \sum_{(k,l)}[\bar{y}_{ki}\xi_{kl,i}y'_{li} + \bar{y}_{li}\bar{\xi}_{kl,i}y'_{ki}])\rvert`$ for the fields $\mathbf{y}$ and $\mathbf{y}'$.
  A datum that real blocks would not see (an imaginary part of $b_{k}$ on a real block, of $\xi_{kl}$ between two real blocks) is refused rather than dropped.
- **Rule parts** (2026-12-14): a complex rule on a complex block and a real rule on a block of either field, the parameter on a complex block stored in $`\mathbb{C}`$, and couplings to its ports from blocks of either field; in the realification a complex rule is a real rule on its block's rows, at a parameter that may be improper (§11, "Rules on mixed layouts"). Until then they were refused, by the constructor, by a sum or `embed` into a mixed container and by the realification itself, after the review of stage 1 found a real term's rule parts entering a mixed sum whose realification then dropped them: the solve, the checks and `normBound` were those of the quadratic without its rule, silently. The tests now check that every operation keeps them (`test_mixedRules.jl`).

**The mathematics of mixed fields** (moved here on 2026-12-16 from the plan of 2026-12-13, `docs/plans/mixedFields.md`, as it stood: its summary's first fact, its §1 and its table of decisions, which these notes cite as 1.1 to 1.6 and R1 to R8; the checks quoted are that session's scratch NumPy runs on dense instances, which the package's tests repeat against `test/mixedReference.jl`); the proofs the checks rest on, 1.1, 1.2, 1.4 and 1.5 with the doubled count of a proper piece, are `docs/supportingMaterial.tex`, §4, "Mixed fields", since 2026-12-17).

**One fact drives everything.** On the space of admissible points,

```math
  \mathcal V = \bigoplus_{k}\mathbb F_{k}^{n_{k}},\qquad \langle\mathbf x, \mathbf y\rangle = \mathrm{Re}(\mathbf x^{\dagger}\mathbf y),
```

the operator of a mixed quadratic is **$\mathbb R$-linear, not $\mathbb C$-linear**. With $\boldsymbol\Pi$ the projection that takes the real part on the real blocks, it is $\mathbf A_{\mathcal V} = \boldsymbol\Pi\mathbf A\boldsymbol\Pi$ restricted to $\mathcal V$. As soon as one real coordinate meets one complex coordinate, $`\mathbf A_{\mathcal V}(i\mathbf v)\neq i\,\mathbf A_{\mathcal V}\mathbf v`$. Three consequences follow.

1. **Definiteness, counts and the dual are those of $\mathbf A_{\mathcal V}$**, counted in real dimensions. The all-complex embedding used today is a relaxation of the real variable: its cone of multipliers is smaller and its dual larger (1.2).
2. **Every coefficient a method forms from inner products must be real** on the real blocks. Complex coefficients on vectors of $\mathcal V$ give false violations (1.3).
3. **Eliminating a real coordinate into a complex one produces a conjugate-linear (improper) term**, which no complex factorization can hold (1.4).

**The decisions**, as proposed that day and cited by these labels. All eight are built (R4's views as complex copies of a block's rows, gathered for the rule or the family: `_complexRows`, `_familyRows`); R2's `form` keyword was not needed, improper data being real parts on the realified rows and a rule parameter's improper part $\mathbf K$ data that `absorb!` writes.

| | decision |
|---|---|
| R1 | A mixed quadratic's vectors are real: `BlockLayout` carries the fields, and complex blocks are interleaved. Pure real and pure complex quadratics are unchanged, bit for bit. |
| R2 | Data keep their field: complex data are stored complex and act on complex views; the `form` keyword makes a complex part proper or improper. The split order is notation only. |
| R3 | Counts carry their field: complex and real dimensions are kept apart, with exact conversions only. |
| R4 | Rules and families get complex views of their blocks, and nothing else: no adapters, no shadows. |
| R5 | Results stay realified; `coordinates` and `realified` convert (and `complexView`, a view of a complex block that wrote through, until 2026-12-21: no code called it, and it was retired). |
| R6 | Properness is a structural flag; proper pieces are complex objects and run the complex machinery as is. |
| R7 | $\mathbf J$ without copies: Rayleigh–Ritz takes complex coefficients, assembled from forward port values. |
| R8 | A built-in family of pointwise constraints across fields, for the density's perspective envelope. |

**1.1 The form on $\mathcal V$.**

Write $\mathbf x = (\mathbf r, \mathbf z)$ for the real and complex blocks.

```math
  q(\mathbf x) = c + 2\,\mathrm{Re}(\mathbf b^{\dagger}\mathbf x) - \mathbf x^{\dagger}\mathbf A\mathbf x
  = c + 2\langle\mathbf b, \mathbf x\rangle - \mathbf r^{\intercal}\mathrm{Re}(\mathbf A_{rr})\mathbf r - 2\,\mathrm{Re}(\mathbf r^{\intercal}\mathbf A_{rz}\mathbf z) - \mathbf z^{\dagger}\mathbf A_{zz}\mathbf z,\qquad \mathbf x\in\mathcal V .
```

Three things are invisible on $\mathcal V$:

- $`\mathrm{Im}\,\mathbf b`$ on the real blocks;
- the imaginary (antisymmetric) part of $\mathbf A_{rr}$;
- the imaginary part of the diagonal's offsets on the real blocks. These move the constant only: $(x - o)^{2}$ with $o$ complex adds $`(\mathrm{Im}\,o)^{2}`$.

The products need one projection: for $\mathbf x\in\mathcal V$,

```math
  \mathbf A_{\mathcal V}\mathbf x = \boldsymbol\Pi\mathbf A\mathbf x:\qquad (\mathbf A_{\mathcal V}\mathbf x)_{r} = \mathrm{Re}(\mathbf A_{rr}\mathbf r + \mathbf A_{rz}\mathbf z),\qquad (\mathbf A_{\mathcal V}\mathbf x)_{z} = \mathbf A_{rz}^{\dagger}\mathbf r + \mathbf A_{zz}\mathbf z,
```

and $\mathbf A_{\mathcal V}$ is self-adjoint for $\langle\cdot,\cdot\rangle$. The adjoint of $\mathbf z\mapsto\mathrm{Re}(\mathbf A_{rz}\mathbf z)$ is $\mathbf r\mapsto\mathbf A_{rz}^{\dagger}\mathbf r$, complex-valued and $\mathbb R$-linear in $\mathbf r$. In the real core this projection is a property of the storage: a part that writes a real block must take the real part, or the write fails (R2).

The realification $\mathbf y\in\mathbb R^{n_{\mathbb R}}$, with $n_{\mathbb R} = n_{r} + 2n_{z}$, is an isometry of $\mathcal V$ onto $\mathbb R^{n_{\mathbb R}}$. The split order $`(\mathbf r, \mathrm{Re}\,\mathbf z, \mathrm{Im}\,\mathbf z)`$ is how to write it on paper; storage and every application use the interleaved order (R1, R2). $\mathbf A_{\mathcal V}$ becomes a real symmetric matrix of order $n_{\mathbb R}$, and every statement below is a statement about it. This is what makes the proofs of `supportingMaterial.tex` (Sylvester, Haynsworth) apply verbatim, and what the real core's algorithms see.

**1.2 Definiteness, counts and the dual.**

- **The cone is larger, the dual smaller.** $\mathcal V\subset\mathbb C^{n}$, so $\lambda_{\min}(\mathbf A_{\mathcal V})\geq\lambda_{\min}(\mathbf A)$, and the dual on $\mathcal V$, $\mathtt D_{\mathcal V} = c + \langle\mathbf b, \mathbf A_{\mathcal V}^{-1}\mathbf b\rangle$, is at most the complex one. The check shifted $\mathbf A$ to $\lambda_{\min}(\mathbf A) = -0.103$ with $\lambda_{\min}(\mathbf A_{\mathcal V}) = +0.103$: a multiplier point that the all-complex embedding calls `:violated` is certified on $\mathcal V$. At a common definite point the duals were $3.065$ on $\mathcal V$ against $3.109$ complex. The density treated as complex is therefore a relaxation of the real density: November's reality gap, measured from the dual side.
- **Counts are in real dimensions.** A complex block alone counts each eigenvalue twice (3 complex, 6 realified in the check). A mixed quadratic's `negativeCount`, `InertiaCount` windows, `coreRank` and Haynsworth terms are therefore counted on $\mathbb R^{n_{\mathbb R}}$, and a proper piece inside a mixed quadratic contributes twice its complex count (R3).
- **The stationary point is not the complex one projected.** $\boldsymbol\Pi(\mathbf A^{-1}\mathbf b)$ missed $\mathbf x_{\mathcal V}$ by 12% in the check. A complex solve followed by a projection is wrong, not merely inexact.

**1.3 Real coefficients, and why the core is real.**

- **Conjugate gradients and single-vector Lanczos already use real coefficients** ($\lVert\mathbf r\rVert^{2}$, $\mathbf p^{\dagger}\mathbf A\mathbf p$, real $\alpha_{j}$ and $\beta_{j}$). With projected products, conjugate gradients solve $\mathbf A_{\mathcal V}\mathbf x = \mathbf b$ (11 iterations to $2.6\times 10^{-16}$ in the check); without the projection they converge to $\mathbf A^{-1}\mathbf b$, 20% away, with imaginary parts of 0.12 on the real blocks.
- **Everything with a projected matrix needs coefficients that keep the real blocks real**: block Lanczos, SVQB, Rayleigh–Ritz, deflation's coarse matrix, the split certificate's Grams, Davidson's projected problems and the barrier model's pencils. Vectors that are independent over $\mathbb R$ can be dependent over $\mathbb C$: in the check, $[\mathbf e_{r}, \boldsymbol\Pi\mathbf v, \boldsymbol\Pi(i\mathbf v)]$ has a complex Gram matrix of condition $5\times 10^{16}$. On that subspace of $\mathcal V$, complex Rayleigh–Ritz returned $-0.103 = \lambda_{\min}(\mathbf A)$, a false violation, where real Rayleigh–Ritz returned $0.113\geq\lambda_{\min}(\mathbf A_{\mathcal V}) = 0.103$.
- **In a real core this is automatic.** The vectors are real, so every coefficient is real by type: none of these call sites changes, and none can be forgotten. Complex coefficients return only deliberately, through $\boldsymbol\Pi$, where they pay (R7).

**1.4 Which way an elimination goes.**

Eliminating the **complex** coordinates onto the real ones gives a real symmetric Schur complement:

```math
  \mathbf S_{r} = \mathbf A_{rr} - \mathrm{Re}\big(\mathbf A_{rz}\mathbf A_{zz}^{-1}\mathbf A_{zr}\big)
```

(to $1.1\times 10^{-16}$ against the realified Schur complement in the check).

Eliminating the **real** ones onto the complex ones does not stay proper. The realified Schur complement on $\mathbf z$ was 1.8 away from the realification of any Hermitian matrix. One coordinate shows why: $`d\,r^{2} + 2r\,\mathrm{Re}(\xi u) + a\lvert u\rvert^{2}`$, minimized over the real $r$, leaves

```math
  \Big(a - \frac{\lvert\xi\rvert^{2}}{2d}\Big)\lvert u\rvert^{2} - \frac{1}{2d}\,\mathrm{Re}\big(\xi^{2}u^{2}\big),
```

because $\mathrm{Re}(w)^{2} = \tfrac12\lvert w\rvert^{2} + \tfrac12\mathrm{Re}(w^{2})$ (checked to the last digit: 1.59595). A real coordinate removes only half the coupling from the proper part and leaves the other half conjugate-linear. At a pixel with port values $\mathbf u\in\mathbb C^{r}$ and a real coordinate coupled through the row $\mathbf h$:

```math
  \Delta\boldsymbol\Theta = -\frac{\mathbf h^{\dagger}\mathbf h}{2d},\qquad \Delta\mathbf K = -\frac{\mathbf h^{\intercal}\mathbf h}{2d},
```

for the widely-linear form $\mathbf u^{\dagger}\boldsymbol\Theta\mathbf u + \mathrm{Re}(\mathbf u^{\intercal}\mathbf K\mathbf u)$, whose operator is $\mathbf R\mathbf u = \boldsymbol\Theta\mathbf u + \bar{\mathbf K}\bar{\mathbf u}$, self-adjoint for $\langle\cdot,\cdot\rangle$ exactly when $\mathbf K^{\intercal} = \mathbf K$.

No coordinate change avoids this: a real variable eliminated into a complex one is conjugate-linear by nature. With complex data stored complex, the result is stored as $(\boldsymbol\Theta, \mathbf K)$, the improper part as data (§11, "Rules on mixed layouts"); no algorithm sees it, since the vectors are real. It matters only where a complex factorization would take it, at a rule. The eigenpair methods and the solves can avoid that elimination altogether, by Schur factors: each diagonal block factored at its own parameter, the coupling applied by products. Exact counts of the whole operator need one of the two Schur complements, and the complex-onto-real one is real (§11, "Counts at an improper reduced parameter").

**1.5 Pairs survive realification.**

A pair coupling with $\xi = \lvert\xi\rvert e^{i\phi}$ becomes real under the unitary change $z_{j}\leftarrow e^{-i\phi}z_{j}$. Each complex coordinate lies in at most one pair, so the phases are independent.

- **Real–complex pair:** $`-2r\lvert\xi\rvert\mathrm{Re}\,z'`$, one real pair plus a free coordinate $`\mathrm{Im}\,z'`$.
- **Complex–complex pair:** $`-2\lvert\xi\rvert(\mathrm{Re}\,z_{i}\mathrm{Re}\,z_{j}' + \mathrm{Im}\,z_{i}\mathrm{Im}\,z_{j}')`$, two real pairs.

Without the phases, realifying a mixed component turns every complex pair in it into a four-coordinate component and sends it to the multifrontal path.

**1.6 $\mathbf J$ and the realified lens.**

- **Where $\mathbf J$ breaks.** Complex parts and rules as users write them are proper: a Hermitian part and a $\mathbb C$-linear rule at a Hermitian parameter commute with $\mathbf J$. Only couplings to real blocks, the eliminations through them, and improper parts written on purpose (R2) break $\mathbf J$, and all of them are pointwise. Every expensive operation, a port or operator product, commutes with $\mathbf J$.
- **The lens.** A proper piece is stored complex, so the complex machinery runs on it as is, and its results are exact for the realified operator:
  - a complex $\mathbf L\mathbf D\mathbf L^{\dagger}$ realifies to $\mathbf L_{\mathbb R}\mathbf D_{\mathbb R}\mathbf L_{\mathbb R}^{\intercal}$, so counts double exactly (19 complex, 38 realified in a check) and solves go through the views, with no factor of two in flops or memory;
  - each complex eigenvector $\mathbf v$ gives the realified pair $(\mathbf v, i\mathbf v)$.
- **Near-pairs.** A mixed operator has no $\mathbf J$ and no exact doubling, but a weak density coupling $\varepsilon$ splits each pair of the proper part only at second order.
  - In a scratch check (40 pixels, a random complex symmetric $\mathbf G$), the bottom split was $`2.79\,\varepsilon^{2}`$ from $\varepsilon = 10^{-1}$ to $3\times 10^{-3}$, and the $\mathbf J$-copy of the bottom vector's complex part lay within $`1.2\,\varepsilon`$ of the bottom pair's span.
  - A Kato–Temple margin beats Weyl's only once $\lVert\mathbf r\rVert$ falls below a quarter of the split. This is a property of $\mathbf A_{\mathcal V}$, the same in any design.
- **$\mathbf J$ without copies.** Energies need only forward port values, and a forward port product commutes with $\mathbf J$: $\mathbf L(\mathbf J\mathbf x) = \mathbf J(\mathbf L\mathbf x)$.
  - Rayleigh–Ritz over $`\boldsymbol\Pi(\mathrm{span}_{\mathbb C}\mathbf V)`$, the basis taken with complex coefficients on its complex blocks and real ones on its real blocks, therefore needs only the port values of $\mathbf V$. The space has twice the real dimension of $`\mathrm{span}_{\mathbb R}\mathbf V`$ at no extra Green-function product (the projected matrices agreed with explicit products to $6\times 10^{-16}$).
  - A kept Ritz vector's residual costs one adjoint port product: its forward port values are combinations of those of $\mathbf V$ (checked to $5\times 10^{-14}$).
  - Only a method that needs the product of every basis vector, a Krylov recurrence, pays for a $\mathbf J$-copy. Split the pointwise parameter into its parts that commute and anticommute with $\mathbf J$, $\boldsymbol\Theta = \boldsymbol\Theta_{p} + \boldsymbol\Theta_{i}$ (in complex storage, $\boldsymbol\Theta$ and $\mathbf K$). With $\mathbf a = \mathbf L^{\intercal}\boldsymbol\Theta_{p}\mathbf L\mathbf x$ and $\mathbf b = \mathbf L^{\intercal}\boldsymbol\Theta_{i}\mathbf L\mathbf x$, $\mathbf R\mathbf x = \mathbf a + \mathbf b$ and $\mathbf R(\mathbf J\mathbf x) = \mathbf J(\mathbf a - \mathbf b)$ (checked to $5\times 10^{-13}$). The copy shares the forward product: three port products per pair instead of four, two at a proper parameter.
- **The real side zooms in on a near-pair.** Eliminating the proper block onto the real side (real symmetric, 1.4) touches the complex block only through complex solves, which commute with $\mathbf J$. A weakly split pair lives mostly on the complex block: its weight on the real side is $O(\varepsilon^{2})$, like its split, so in the Schur complement $\mathbf S(\sigma)$ the pair is well separated. In the toy, with $\sigma$ a tenth of the split below the bottom, the pair's relative gap (split over spectral width) was $2.0\times 10^{-6}$ in $\mathbf A_{\mathcal V}$ and $0.375$ in $\mathbf S(\sigma)$ at $\varepsilon = 10^{-2}$; it stayed $0.375$ at $\varepsilon = 10^{-1}$ and $10^{-3}$.

**The designs set aside** (from the same plan, its §10).

**Complex storage** (the first design of 2026-12-13) kept vectors and data flat and complex:

- `BlockLayout` with fields, and real blocks holding exactly real values;
- $\boldsymbol\Pi$ applied wherever a product could break that;
- every coefficient through one helper taking real parts (about 25 call sites);
- real Grams in the Lagrangian and the barrier model;
- port parameters with an improper part $\mathbf K$.

Its one advantage was that callbacks and results stayed complex with no conversion. It was replaced for three reasons:

- **Its failures are silent.** A forgotten $\boldsymbol\Pi$ or a complex coefficient gives a plausible wrong number (1.3); in the real core the same slip fails with an error.
- **It touches every inner product and recombination**, where the real core reuses the Float64 path that every battery already runs.
- **It needs code the real core does not:** the projections and the coefficient helper. Its improper part $\mathbf K$ survives, as data only (§11, "Rules on mixed layouts").

**Realification at construction** (the first draft of the real core) realified every part when built, so that data and vectors were alike real. It cost a complex shadow for every custom family that writes its parameters, realified copies of complex groups and parameters at twice their size, and the complex machinery bypassed where it would have served. Storing complex data as complex (R2) keeps that machinery as is. Its costs are the kernels for parts that span both fields ("Products on the parts as stored", above), $\mathbf K$ as data (§11, "Rules on mixed layouts"), and the lazy realification of mixed chunks for the real direct methods (§6, "Mixed chunks"), which the factorization's own storage would need in any case.

**The objections to realification, revisited:**

- *Every rule wrapped:* no rule is wrapped or rewritten by its author: the package realifies a complex rule itself (`_RealifiedRule`), which hands the rule complex copies of its block's rows (R4).
- *Complex couplings as $`2\times 2`$ blocks:* only inside a mixed component's factorization, phase-normalized so that pairs stay pairs (1.5).
- *Doubled ranks of complex factor groups:* complex groups stay rank $r$ in every product. Their $2r$ realified columns appear only in a mixed chunk's bordered system, their true real rank on $\mathcal V$, which the complex-storage design paid too. The native low-rank objects of a mixed problem (wall sources, fields) are real vectors, rank one each.
- *Users seeing interleaved reals:* reading them is no burden, and `coordinates` gives the complex ones (`complexView` gave a view of them that wrote through, until its retirement on 2026-12-21). What users must not have to do is rewrite complex code, and the views see to that.
- *The flat complex vector of the workspaces, `Lifted`, the slots and the GPU rules:* in a real core there is none to break; they run real, as in every Float64 battery.
- *The memory of real blocks stored complex* (about 14% for a 3D photonic problem) is saved outright.

**Postponed.**
Many-to-one (Kronecker) couplings, as rules: the rule over variable fields, built in its first part on 2026-12-17 (§11, "The rule over variable fields"; what is left of it, `docs/plans/plan.md`, §5.2); block names for placement by name; Schur-eliminating a block of auxiliaries (§4, "Retraction", which built the retraction onto some of a quadratic's blocks, the others fixed, on 2026-12-15).

[Developer notes](../developer-notes.md) · previous: [2. The quadratic type](02-quadraticType.md) · next: [4. Placement and weighted sums](04-placement.md)
