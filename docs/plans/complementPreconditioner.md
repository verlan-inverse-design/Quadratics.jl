# A preconditioner for the wall's complement: implementation plan

*In the repository since 2026-12-21, as the design of W20 (`plan.md`, §4.0 and §5.6, which holds §5's item, its hypotheses and its tests).
**Stage A is built**: `heldPreconditioner` of `ConjugateGradient`, with §2.1 to §2.3 in the developer notes as built (§7, "The preconditioner held to the directions").
The build departs from §3.1 in one respect, on Sean's direction of that day that a preconditioner is made for the quadratic without its equalities, by the package or by a caller, and that the package adapts it: what is applied is $`\mathbf{P}_{M}\mathbf{M}^{-1}\mathbf{P}_{M}^{\dagger} + \boldsymbol{\Pi}/\sigma`$ with $`\mathbf{P}_{M} = \mathbf{I} - \tilde{\mathbf{F}}\tilde{\mathbf{G}}^{-1}\mathbf{F}^{\dagger}`$, from applications of $`\mathbf{M}^{-1}`$ alone (§2.2's Gram form, corrected once and applied between two projections), and not the split form, which needs the root $`\boldsymbol{\Gamma}`$.
Three smaller differences: `SolveResult` gained the `details` that §3.1 and §3.2 report through; `_Restricted` keeps $`\mathbf{F}`$ and $`\mathbf{G}^{-1}`$ (a quadratic's constructor merges the groups of one support, so the correction group's first columns are not reliably $`\mathbf{F}`$); and an application takes six thin products where the split form takes four.
For the stages not built this leaves two things to settle as they are built. Stage B's thinned quadratic can be a preconditioner like any other, set up without the equalities and adapted by the same layer, its definiteness on the directions being §2.4's $`m\times m`$ inertia of $`\tilde{\mathbf{G}}`$ (which then need not be positive definite, as stage A's guard asks today). And stage C's congruence needs a root, so it serves the package's own preconditioners as designed, and one known only by its applications would need Lanczos in that preconditioner's inner product.
Since then: stages B and C are built (`preconditionerColumns` of `ConjugateGradient` and `heldPreconditioner` of `PreconditionedLanczos`; the notes' §7), T9 and T10 are run (`plan.md`, W20), the options `heldPreconditioner` are gone with every form but the held one (pruned on 2026-12-22, once `:restricted` was both methods' default), and the Hessian's quadrature was retired with `hessian!` on 2026-12-21 (the notes' §10, "The Hessian by conjugate gradients with quadrature bounds"). What §2, §3 and §5 say of the quadrature, its node, `_quadratureHessian` and the fifth test of the held Lagrangians, is a record of the design: the solves of the Hessian's columns take the method's preconditioner as any solve does.
The rest is as it was written on 2026-12-21, the commits and the checkout it names being that day's.*

*From the design discussion of 2026-12-21, after W14's T4 and the check on the wall's complement. Status: plan; nothing is built.
It is read against Quadratics.jl's branch `claude/festive-meitner-yrf9og` at `742570c` and subSetSum-playground's at `1006533`; pull request #29 itself could not be read from the session, so what it says beyond those commits is not in here.
§2 is written to move into the developer notes (§7) nearly as it stands and §3 into §7 and §10; §5 is the item for `docs/plans/plan.md`; §6 gathers the decisions, the record of the checks made during the discussion, the open questions and the edits to existing passages.
Names of new options and functions, and the numbers of the item, its hypotheses and its tests, are provisional.
Every figure called the prototype's is NumPy's, from `complementPreconditioner.py` on instances of its own (§6.2): none is Quadratics' and none is T4's.*

## 0. Summary

Sean's direction (2026-12-21): at scale, the span that the barrier model eliminates is solved directly and its complement iteratively, so the preconditioner has to be made for the complemented system.
The developer notes left exactly that open (§7, "The preconditioner": "a preconditioner made for the eliminated form, the complement of the wall's span"), and T4 named it (the plan's §6.5, "a preconditioner for the regular part").

Today a quadratic held to equalities is solved by products through its restricted quadratic, $`\mathbf{A}_{\mathcal{S}} = \mathbf{P}\mathbf{A}\mathbf{P} + \sigma\boldsymbol{\Pi}`$ (§7, "Equalities by products"), and `:auto` applies $\lvert\mathbf{D}\rvert^{-1}$ to it as it is.
The proposal is to hold the preconditioner as the operator is held:

```math
\mathbf{M}_{\mathcal{S}} = \mathbf{P}\mathbf{M}\mathbf{P} + \sigma\boldsymbol{\Pi},\qquad
\mathbf{M}_{\mathcal{S}}^{-1} = (\mathbf{P}\mathbf{M}\mathbf{P})^{+} + \boldsymbol{\Pi}/\sigma,\qquad
(\mathbf{P}\mathbf{M}\mathbf{P})^{+} = \mathbf{M}^{-1} - \tilde{\mathbf{F}}\tilde{\mathbf{G}}^{-1}\tilde{\mathbf{F}}^{\dagger},\quad
\tilde{\mathbf{F}} = \mathbf{M}^{-1}\mathbf{F},\ \ \tilde{\mathbf{G}} = \mathbf{F}^{\dagger}\tilde{\mathbf{F}} .
```

This is the constraint preconditioner of Keller, Gould and Wathen [KGW00]. It costs $m$ applications of $\mathbf{M}^{-1}$ to set up, $m$ being the span's rank, a few thin products per application, and no product with $\mathbf{A}$.
Nothing inside the iterations changes: the restricted quadratic stays the operator, and the equalities enter the preconditioner as they entered it.

Three parts of the space, three treatments:

| part | size | treatment | state at the commits read |
|---|---|---|---|
| the wall's span | $r$, small | directly: its $r\times r$ Schur complement (§6, "The wall's span eliminated") | built for the direct methods; by products the check is built (`WallComplement`), and the dual solve's own solves still deflate the span (W14) |
| the complement's lower edge | $k$ vectors, optional | deflation, or pairs kept in a limited memory inside the preconditioner (stage D) | the keyword `deflation` exists; nothing chooses the vectors |
| the rest of the complement | $n - r - k$ | conjugate gradients and Lanczos with $\mathbf{M}$ held to the complement (stages A to C) | `:auto` as it is, on the restricted quadratic |

Four stages, each a switch that is off by default:

| stage | what | prototype (iterations per column, medians) |
|---|---|---|
| A | $\mathbf{M}$ held to the complement, for conjugate gradients and the Hessian's quadrature | $\mathbf{D}$ + low rank: 31 as is, 15 held (59 and 15 at $\sigma = 10^{6}\lVert\mathbf{A}\rVert$); Max-Cut at $n = 128$: 80 and 63, 81 and 67; a wall on two isolated vertices: 58 and 26 |
| B | the factored part in $\mathbf{M}$: low-rank columns in the border, a part of full rank by its diagonal | columns: 15, then 11 with the objective's, 5 with every positive one; where $\mathbf{D}$ has negative entries: 406 with no preconditioner, 5; diagonal: 63 to 58, 67 to 64 |
| C | Lanczos's congruence held after the scaling | where the span sits on diagonal entries at the floor, the least Ritz value is off by $10^{-8}$ as is and by $6\times 10^{-15}$ held; elsewhere the same steps |
| D | the lower edge: deflation, or a limited memory | 16 vectors at $n = 128$: 58 to 28 and 64 to 29, and 28 to 30 with pairs of an earlier point at no product; but on these stress instances the growth with $n$ stays, $n^{0.49}$ to $n^{0.47}$ |

Principles:

- **Restrict the scaled operator; do not scale the restricted one.** The two orders differ (§2.1), and only the first keeps the span out of the iteration.
- **One mechanism.** The preconditioner of a held quadratic is the direct solve of a thinned copy of it: its pointwise part alone (stage A), with some columns (stage B), with all of them (the direct method itself). Its definiteness is that copy's certified count.
- **Speed, never validity.** No certificate rests on a preconditioner: residuals and brackets are computed from the quadratic's own parts afterwards, and the quadrature's node by a count. What a preconditioner must be, positive definite on the directions, holds by construction or is counted before it is used.
- **Iterations, not digits.** The products' rounding is untouched (§2.7); the span's part at its own precision and the refined corrections stay as they are.
- **Switches first.** Off, every result is today's bit for bit; a default changes on Sean's decision, on the playground's measurements, with its moves recorded (the notes' §9).
- **Mechanism in the package, policy in the program**, as for the Lagrangian and the barrier model: the package applies a preconditioner and a memory; the program chooses vectors, refreshes and switches.

Outside this plan: equalities beside rule parts by products, which the photonic programs need before any of this reaches them (refused today: §7, "Equalities by products", "Not built"); the dual solve's own solves on the complement by products (W14); and a model of the bulk of a part of full rank (§2.6).

## 1. Notation

As in the notes' §7, "Equalities by products", with the letters this plan adds. Where the notes use a letter twice, the plan says which it keeps.

- $\mathbf{A}$: the quadratic's operator, $n\times n$ and Hermitian: the pointwise part $\mathbf{D} + \boldsymbol{\Xi}$ and the factor groups, in the compression $\mathbf{U}\boldsymbol{\Lambda}\mathbf{U}^{\dagger}$ with $\boldsymbol{\Lambda}$ real and diagonal (`_compress`).
- $\mathbf{F}$ ($n\times m$): the equalities' columns; $\mathbf{G} = \mathbf{F}^{\dagger}\mathbf{F}$; $`\mathbf{P} = \mathbf{I} - \mathbf{F}\mathbf{G}^{-1}\mathbf{F}^{\dagger}`$, the projector onto the directions; $\boldsymbol{\Pi} = \mathbf{I} - \mathbf{P}$, onto the equalities' span. For the wall's complement $\mathbf{F} = \mathbf{Z}$, an orthonormal basis of the wall's span, with $m = r$ and $\mathbf{G} = \mathbf{I}$, and the directions are the complement.
  §6 and `WallComplement` write $\Pi$ for the complement's projector, which is $\mathbf{P}$ here, and $\mathbf{B}$ for $\mathbf{A}$ on the complement, a letter that "Equalities by products" gives to the pointwise part; the plan uses neither $\mathbf{B}$.
- $`\mathbf{A}_{\mathcal{S}} = \mathbf{P}\mathbf{A}\mathbf{P} + \sigma\boldsymbol{\Pi}`$: the restricted operator, with $\sigma$ = `normBound(q)`.
- $\mathbf{M}$: the preconditioner before it is held, Hermitian. Where it is positive definite, $\mathbf{M}^{-1} = \boldsymbol{\Gamma}\boldsymbol{\Gamma}^{\dagger}$: $`\boldsymbol{\Gamma} = \lvert\mathbf{D}\rvert^{-1/2}`$, or $`\mathbf{T}^{-\dagger}\lvert\mathbf{D}_{T}\rvert^{-1/2}`$ with couplings. $\boldsymbol{\Gamma}$ is the congruence of the Lanczos runs, which the notes and `_Congruence` call $\mathbf{F}$.
- $\tilde{\mathbf{F}} = \mathbf{M}^{-1}\mathbf{F}$ and $`\tilde{\mathbf{G}} = \mathbf{F}^{\dagger}\mathbf{M}^{-1}\mathbf{F}`$; $\hat{\mathbf{F}}$, an orthonormal basis of the span of $\boldsymbol{\Gamma}^{\dagger}\mathbf{F}$, and $`\tilde{\mathbf{P}} = \mathbf{I} - \hat{\mathbf{F}}\hat{\mathbf{F}}^{\dagger}`$. (The discussion wrote $\mathbf{K}$ for $\tilde{\mathbf{F}}$; $K$ counts wall sources in the notes.)
- $`\mathbf{M}_{\mathcal{S}} = \mathbf{P}\mathbf{M}\mathbf{P} + \sigma\boldsymbol{\Pi}`$: the preconditioner held to the directions.
- Kept columns $`\mathbf{U}_{1}`$ with their cores $`\boldsymbol{\Lambda}_{1}`$, $k_{1}$ of the compression's, and the border's matrix $\boldsymbol{\Omega}$ (§2.4; the notes' §6 writes $\mathbf{G}$ for it).
- Inertia $(i_{+}, i_{-}, i_{0})$, and $`i_{-}^{\mathcal{S}}`$ for the negative count on the directions.
- Lower-edge vectors $\mathbf{Q}$ ($n\times k$, on the directions), with $\mathbf{Y} = \mathbf{A}\mathbf{Q}$ and $\mathbf{E} = \mathbf{Q}^{\dagger}\mathbf{Y}$. (The notes' deflation writes $\mathbf{Z}$ for its basis, which is the wall's span here.)
- A Lanczos run's shift is $\varsigma$ (the notes' $\sigma$, kept here for the restricted operator's value on the span), and its operator is $`\mathbf{N} = \boldsymbol{\Gamma}^{\dagger}(\mathbf{A}_{\mathcal{S}} - \varsigma)\boldsymbol{\Gamma}`$.

## 2. Theory (for the developer notes, §7)

### 2.1 Two orders of two operations

Holding a quadratic to its equalities and scaling it by a preconditioner do not commute.
`:auto` scales the restricted operator, $`\mathbf{M}^{-1}\mathbf{A}_{\mathcal{S}}`$ with $\mathbf{M} = \lvert\mathbf{D}\rvert$, and three things follow, none of them a fault of $\mathbf{M}$:

- **The span comes back at the top.** $`\mathbf{M}^{-1/2}\mathbf{A}_{\mathcal{S}}\mathbf{M}^{-1/2} = \mathbf{M}^{-1/2}\mathbf{P}\mathbf{A}\mathbf{P}\mathbf{M}^{-1/2} + \sigma\mathbf{M}^{-1/2}\boldsymbol{\Pi}\mathbf{M}^{-1/2}`$, and the last term has the $m$ eigenvalues of $`\sigma\mathbf{G}^{-1}\tilde{\mathbf{G}}`$.
  They are largest for a wall: a null vector of $\mathbf{D} + \mathbf{U}\boldsymbol{\Lambda}\mathbf{U}^{\dagger}$ is $`\mathbf{z} = -\mathbf{D}^{-1}\mathbf{U}\boldsymbol{\Lambda}\mathbf{U}^{\dagger}\mathbf{z}`$, weighted towards the small diagonal entries, so that $`\mathbf{Z}^{\dagger}\mathbf{D}^{-1}\mathbf{Z}`$ is of the size of their reciprocals.
  Prototype: on $\mathbf{D}$ + low rank the top four eigenvalues as is are $9.57\times 10^{5}$ to $1.42\times 10^{6}$, and $\sigma$ times the eigenvalues of $`\mathbf{Z}^{\dagger}\mathbf{D}^{-1}\mathbf{Z}`$ are $9.54\times 10^{5}$ to $1.42\times 10^{6}$; the condition number is $2.0\times 10^{6}$ where the held pencil's is $1.6\times 10^{5}$. With the wall on two isolated vertices it is $8.7\times 10^{9}$ against 30.
- **The iteration sees $\sigma$.** $\mathbf{M}^{-1}$ does not commute with $\mathbf{P}$, so a preconditioned residual leaves the directions and the iterates carry a part on the span, where the operator is $\sigma$. Iterations and rounding then depend on a number that is no part of the problem.
  Prototype, at $\sigma$ = 1.5, $10^{3}$ and $10^{6}$ times $\lVert\mathbf{A}\rVert$: 31, 44 and 59 iterations on $\mathbf{D}$ + low rank, with error floors of $9\times 10^{-13}$, $7\times 10^{-12}$ and $2\times 10^{-10}$; 80, 134 and 194 iterations on Max-Cut.
- **The cluster is spoiled.** Where $\mathbf{A}$ is $\mathbf{D}$ plus a part of rank $k$, $\mathbf{D}^{-1}\mathbf{A}$ has $k$ eigenvalues off 1. $`\mathbf{D}^{-1}\mathbf{A}_{\mathcal{S}}`$ has those of the projected columns, the $m$ above, and up to $m$ more from $`\mathbf{P}\mathbf{D}\mathbf{P} - \mathbf{D}`$, the other half of the correction group.
  Prototype: 11 eigenvalues off 1 by more than 1% as is, 7 held.

What the prototype does not show is a loss of digits at a tight $\sigma$: at $\sigma = 1.5\lVert\mathbf{A}\rVert$ every converged variant reaches the same error floor on the Max-Cut instances, to a factor of two or so, and as is costs iterations.
The digits go where $\sigma$ is loose, and $\sigma$ is `normBound(q)`, a bound. Which of the two T4's solves met is T8's first question (§4.2).

### 2.2 The preconditioner held to the complement

Hold $\mathbf{M}$ as $\mathbf{A}$ is held:

```math
\mathbf{M}_{\mathcal{S}} = \mathbf{P}\mathbf{M}\mathbf{P} + \sigma\boldsymbol{\Pi},\qquad
\mathbf{M}_{\mathcal{S}}^{-1} = (\mathbf{P}\mathbf{M}\mathbf{P})^{+} + \boldsymbol{\Pi}/\sigma .
```

**The inverse on the directions.** For $\mathbf{M}$ Hermitian and invertible, with $\tilde{\mathbf{G}}$ invertible,

```math
(\mathbf{P}\mathbf{M}\mathbf{P})^{+} = \mathbf{M}^{-1} - \tilde{\mathbf{F}}\tilde{\mathbf{G}}^{-1}\tilde{\mathbf{F}}^{\dagger} .
```

Write $\mathbf{X}$ for the right-hand side.
$`\mathbf{F}^{\dagger}\mathbf{X} = \tilde{\mathbf{F}}^{\dagger} - \tilde{\mathbf{G}}\tilde{\mathbf{G}}^{-1}\tilde{\mathbf{F}}^{\dagger} = \mathbf{0}`$, so $\mathbf{X} = \mathbf{P}\mathbf{X}\mathbf{P}$; and $`\mathbf{X}\mathbf{M} = \mathbf{I} - \tilde{\mathbf{F}}\tilde{\mathbf{G}}^{-1}\mathbf{F}^{\dagger}`$, so $\mathbf{X}\mathbf{M}\mathbf{P} = \mathbf{P}$.
Hence $\mathbf{X}\mathbf{P}\mathbf{M}\mathbf{P} = \mathbf{P}$: $\mathbf{X}$ is the inverse of $\mathbf{M}$ on the directions, and zero on the span.

Three readings, each already in the package:

- *§6's identity, solved the other way.* "The wall's span eliminated" has $`\mathbf{A}^{-1} = \mathbf{B}^{+} + \tilde{\mathbf{V}}\mathbf{S}^{-1}\tilde{\mathbf{V}}^{\dagger}`$, whose last term is $`\mathbf{A}^{-1}\mathbf{Z}(\mathbf{Z}^{\dagger}\mathbf{A}^{-1}\mathbf{Z})^{-1}\mathbf{Z}^{\dagger}\mathbf{A}^{-1}`$. There $\mathbf{A}^{-1}$ is wanted and the complement's solves are what an iteration gives; here $\mathbf{M}^{-1}$ is at hand and its complement's inverse is wanted.
- *An equality as a factor group whose core is infinite.* $`(\mathbf{M} + \tau\mathbf{F}\mathbf{F}^{\dagger})^{-1} = \mathbf{M}^{-1} - \tilde{\mathbf{F}}(\tau^{-1}\mathbf{I} + \tilde{\mathbf{G}})^{-1}\tilde{\mathbf{F}}^{\dagger}`$ tends to it as $\tau\to\infty$: the compression's way of holding `Equalities`, a core whose reciprocal is zero.
- *The saddle-point system.* $`\mathbf{g} = (\mathbf{P}\mathbf{M}\mathbf{P})^{+}\mathbf{r}`$ solves

  $`\displaystyle \begin{bmatrix}\mathbf{M} & \mathbf{F}\\ \mathbf{F}^{\dagger} & \mathbf{0}\end{bmatrix}\begin{bmatrix}\mathbf{g}\\ \mathbf{v}\end{bmatrix} = \begin{bmatrix}\mathbf{r}\\ \mathbf{0}\end{bmatrix},`$

  the constraint preconditioner of [KGW00]; and conjugate gradients on $`\mathbf{A}_{\mathcal{S}}`$ with $`\mathbf{M}_{\mathcal{S}}`$ are, in exact arithmetic, the projected preconditioned conjugate gradients of Gould, Hribar and Nocedal ([GHN01], Algorithm 2.2 with the projection (3.10)).

**The split form.** With $\mathbf{M}^{-1} = \boldsymbol{\Gamma}\boldsymbol{\Gamma}^{\dagger}$,

```math
(\mathbf{P}\mathbf{M}\mathbf{P})^{+} = \boldsymbol{\Gamma}\,\tilde{\mathbf{P}}\,\boldsymbol{\Gamma}^{\dagger},\qquad
\tilde{\mathbf{P}} = \mathbf{I} - \hat{\mathbf{F}}\hat{\mathbf{F}}^{\dagger},\quad
\hat{\mathbf{F}} = \mathrm{orth}(\boldsymbol{\Gamma}^{\dagger}\mathbf{F}),
```

since $`\hat{\mathbf{F}}\hat{\mathbf{F}}^{\dagger} = \boldsymbol{\Gamma}^{\dagger}\mathbf{F}\tilde{\mathbf{G}}^{-1}\mathbf{F}^{\dagger}\boldsymbol{\Gamma}`$: an orthogonal projector between the two halves of the scaling, with no Gram matrix to invert.
It is the form to build (§3.1), and stage C is the same construction at each shift.
Prototype: the two forms agree to $2\times 10^{-15}$, and to $1.1\times 10^{-11}$ where the condition number of $\tilde{\mathbf{G}}$ is $1.3\times 10^{8}$ (the wall on isolated vertices); conjugate gradients take the same iterations with either (15, 63, 67, and 26 against 27).

**Why the restricted quadratic stays.** "Why not inside the iterations" (§7) set a projected conjugate gradient with a constraint preconditioner aside, because every place that touches $\mathbf{A}$ would have had to know of the equalities.
None does here. The operator is still the restricted quadratic's, and $`\mathbf{M}_{\mathcal{S}}`$ is to $\mathbf{M}$ what $`\mathbf{A}_{\mathcal{S}}`$ is to $\mathbf{A}$: one more object formed with the restricted quadratic, applied where $\mathbf{M}^{-1}$ is applied.
The pair is an ordinary positive definite pair on the whole space, the span's term included: what rounding leaves on the span is an error like any other, at the eigenvalue 1.
The growth of the constraints' part of the residual that [GHN01] repair, by refinement (their §5) or by a residual update (their §6), should have no room here, the restricted operator's products being projected already, which is that update made at every product; T8's error floors are the check.

**Cost.** To set up: $m$ applications of $\boldsymbol{\Gamma}^{\dagger}$ and an orthonormalization of $n\times m$; no product with $\mathbf{A}$. Per application: one $\mathbf{M}^{-1}$ and four products with $n\times m$ matrices, the span's term among them. Storage: $\hat{\mathbf{F}}$, and an orthonormal basis of the span where $\mathbf{F}$ is not one.

### 2.3 What it guarantees

- **The two subspaces stay apart.** $`\mathbf{M}_{\mathcal{S}}^{-1}\mathbf{A}_{\mathcal{S}} = (\mathbf{P}\mathbf{M}\mathbf{P})^{+}\mathbf{P}\mathbf{A}\mathbf{P} + \boldsymbol{\Pi}`$: the identity on the span, and $\sigma$ is gone from the iteration.
  Prototype: 15, 15 and 15 iterations on $\mathbf{D}$ + low rank at $\sigma$ = 1.5, $10^{3}$ and $10^{6}$ times $\lVert\mathbf{A}\rVert$, with floors of $2\times 10^{-13}$, $3\times 10^{-13}$ and $2\times 10^{-13}$; 63, 63 and 66 on Max-Cut.
- **The spectrum on the directions** is that of the pencil $(\mathbf{A}, \mathbf{M})$ compressed to them: the stationary values of $`\mathbf{x}^{\dagger}\mathbf{A}\mathbf{x}/\mathbf{x}^{\dagger}\mathbf{M}\mathbf{x}`$ over $`\mathbf{F}^{\dagger}\mathbf{x} = \mathbf{0}`$.
  For $\mathbf{M}\succ 0$ they interlace the pencil's own, $`\lambda_{i}(\mathbf{A}, \mathbf{M})\leq\lambda_{i}^{\mathcal{S}}\leq\lambda_{i+m}(\mathbf{A}, \mathbf{M})`$ (Courant and Fischer; [KGW00], Theorem 2.7).
  So the top is no higher than that of $\mathbf{M}^{-1}\mathbf{A}$; the bottom is at least $\lambda_{\min}$ of $\mathbf{A}$ on the directions over $\lVert\mathbf{M}\rVert$, the wall's eigenvalues leaving with the span and nothing taking their place; and where $\mathbf{A} - \mathbf{M}$ has rank $k$ on the directions, at most $k$ eigenvalues differ from 1, so that conjugate gradients end in $k + 1$ steps in exact arithmetic.
- **The quadrature's node stands.** A node $\mu$ certified today has $`\mathbf{A}_{\mathcal{S}} - \mu\mathbf{M}\succeq 0`$ with $\mu\leq 3/4$ (§10, "The node"). On the directions that is $`\mathbf{x}^{\dagger}\mathbf{A}\mathbf{x}\geq\mu\,\mathbf{x}^{\dagger}\mathbf{M}_{\mathcal{S}}\mathbf{x}`$, and on the span the eigenvalue is 1: the node is a lower bound of the held spectrum with no new count.
  The sharper node is the pencil's own on the directions: the count of the held quadratic with the diagonal $\mathbf{d} - \mu\lvert\mathbf{d}\rvert$ (`_generalizedCount`, on the compression that holds the equalities' columns), never lower than today's and counted on the quadratic's own columns, not on the projected ones.
  The prototype checks the count's identity: 0, 0, 1 and 3 negative eigenvalues of $\mathbf{A} - \mu\mathbf{D}$ on the complement, at $\mu$ = 0.5, 0.99 and 1.01 times the pencil's least eigenvalue and at 0.9, by the dense spectrum and by the saddle-point matrix's inertia less $r$.
- **Any span serves.** Nothing asks that $\mathbf{F}$ be the wall's exact span, or no larger than the wall needs.
  Prototype, with the span turned by $10^{-6}$ to $10^{-1}$ or with two columns more: 12 to 16 iterations held on $\mathbf{D}$ + low rank and 25 to 27 on the isolated vertices, where the projected form below takes 12 to 21 and 26 to 47.
- **The projected form**, $`\mathbf{P}\mathbf{M}^{-1}\mathbf{P} + \boldsymbol{\Pi}/\sigma`$, keeps the subspaces apart too and needs no set-up, but it inverts the compression of $\mathbf{M}^{-1}$, not of $\mathbf{M}$: no interlacing and no count. It is the fallback.

### 2.4 The factored part: columns in the border, a diagonal for a part of full rank

`:auto`'s $\mathbf{M}$ is the pointwise part alone; the objective's factored part is not in it.
It can enter in two ways that stay inside the structure the package already holds, and which of them is a matter of its rank.

**Low rank: by its columns.** With $`\mathbf{M} = \mathbf{D} + \mathbf{U}_{1}\boldsymbol{\Lambda}_{1}\mathbf{U}_{1}^{\dagger}`$ (in the factor basis with couplings), the saddle-point system of §2.2 is solved through one small matrix on the columns $`[\mathbf{U}_{1}\ \ \mathbf{F}]`$:

```math
(\mathbf{P}\mathbf{M}\mathbf{P})^{+}\mathbf{r} = \mathbf{D}^{-1}\mathbf{r} - \mathbf{D}^{-1}[\mathbf{U}_{1}\ \mathbf{F}]\,\boldsymbol{\Omega}^{-1}[\mathbf{U}_{1}\ \mathbf{F}]^{\dagger}\mathbf{D}^{-1}\mathbf{r},\qquad
\boldsymbol{\Omega} = \begin{bmatrix}\boldsymbol{\Lambda}_{1}^{-1} & \\ & \mathbf{0}\end{bmatrix} + [\mathbf{U}_{1}\ \mathbf{F}]^{\dagger}\mathbf{D}^{-1}[\mathbf{U}_{1}\ \mathbf{F}] .
```

This is the direct methods' bordered system (§6) of a *thinned* quadratic: the pointwise part, the kept columns and the equalities, which sit in the compression with a zero where a core has its reciprocal.
Nothing is derived anew, and nothing divides by a small diagonal entry: the small set joins the border, as in any direct solve.
With no column kept it is §2.2; with every column kept it is the direct method.

**Its definiteness is a count.** By Haynsworth's additivity, used twice,

```math
i_{-}^{\mathcal{S}}(\mathbf{M}) = i_{-}(\mathbf{D}) + i_{+}(\boldsymbol{\Omega}) - i_{+}(\boldsymbol{\Lambda}_{1}) - m ,
```

which is the count that the bordered system already certifies for a held quadratic (§6, "Equalities"): the thinned quadratic's `negativeCount`. $\mathbf{M}$ may be used where it is zero.
Two cases need less than the general count:

- *No column kept.* For $\mathbf{D}$ and $\tilde{\mathbf{G}}$ nonsingular, $\mathbf{D}$ is positive definite on the directions exactly when $`i_{-}(\tilde{\mathbf{G}}) = i_{-}(\mathbf{D})`$, an $m\times m$ inertia.
  This is the option the notes left unbuilt (§7: "Judging $\mathbf{D}$ on the coordinates the equalities leave free"), in general form. On the held harness's `threeBlocks`, whose $d_{2} = -30$ sits on a coordinate that an equality fixes, $\mathbf{D}$ held would serve where `:auto` takes nothing.
  Prototype: a negative entry that an equality fixes gives 0 by the dense spectrum and by the inertia; one that none fixes, 1 and 1.
- *Every positive column kept.* Then $\mathbf{A} - \mathbf{M}$ is the negative columns left out, so $\mathbf{M}\succeq\mathbf{A}$: $\mathbf{M}$ is positive definite on the directions wherever $\mathbf{A}$ is, whatever the signs of $\mathbf{D}$; the held spectrum lies in $(0, 1]$; and at most one eigenvalue falls below 1 for each negative column left out.
  Negative columns may join only with all the positive ones, or under the count.
  This is also a rule where §10 asks for one ("a rule between the two ... is not built"): on a diagonal with entries of both signs, the positive columns are what makes $\mathbf{A}$ definite, and $\mathbf{M}$ takes them.

Prototype. $\mathbf{D}$ + low rank (four positive columns and seven negative, four of those the wall's own): 15 iterations with $\mathbf{D}$ held, 11 with the objective's heavy column in the border, 5 with the four positive ones.
With three negative diagonal entries, each under a positive column: 406 with no preconditioner, 39 with $\lvert\mathbf{D}\rvert$ as is, 5 with the positive columns in the border. With the objective's column alone, $\mathbf{M}$ has three negative eigenvalues on the complement, by the formula and by the dense spectrum, and conjugate gradients break down in three or four steps: the count is not optional.

**Full rank: by its diagonal.** A part whose rank is comparable to $n$ (a dense objective held as a factor group, a rule with `operatorDiagonal`) cannot go in the border. Its diagonal can go in $\mathbf{M}$: Jacobi's.
Prototype, Max-Cut at $n = 128$, held: 63 to 58 and 67 to 64 iterations. The playground's T7 measured more for the checks: the rule's checks took 0.54 of the factored objective's products, the diagonal being the one thing the two were given differently.
Never the diagonal of a part of low rank: it spreads a column's weight over every coordinate and destroys the identity plus low rank that makes $\lvert\mathbf{D}\rvert$ work. With $\mathrm{diag}(\mathbf{A})$ for $\mathbf{M}$ the planted instance stops at 1000 iterations under every variant.

A part of full rank has no third cheap way. What is left of it is its bulk, which only its own structure or the spectrum's lower edge can reach (§2.6).

### 2.5 Lanczos's congruence, held after the scaling

A held check runs preconditioned Lanczos on the restricted quadratic (`_heldCheck`), with the congruence built from $\mathbf{D}$ as it is, floored at $\sqrt{\varepsilon}$ times $d_{\max}$.
The span's term of $\mathbf{N}$, $`\sigma\boldsymbol{\Gamma}^{\dagger}\boldsymbol{\Pi}\boldsymbol{\Gamma}`$, has the $m$ eigenvalues of §2.1 with the floored diagonal, of the order of $\sigma$ over the floor where a vector of the span has weight on entries at the floor, and $\lVert\mathbf{N}\rVert$ is of that size.
The confirming test's lower end is the shift less $`\max(\text{resolvable},\ 100\varepsilon\lVert\mathbf{N}\rVert\lVert\boldsymbol{\Gamma}^{-1}\rVert^{2})`$ (§7, "The confirming test's rounding"), and $`\lVert\boldsymbol{\Gamma}^{-1}\rVert^{2}`$ is about $d_{\max}$. The check's resolution then goes from $\varepsilon\lVert\mathbf{A}\rVert$ towards $100\sqrt{\varepsilon}\sigma$, on the complement, whose lower end $\ell_{B}$ is what `WallComplement` certifies with.

Hold the congruence instead. $\mathbf{x} = \boldsymbol{\Gamma}\tilde{\mathbf{x}}$ lies on the directions exactly when $\tilde{\mathbf{x}}$ is orthogonal to $\boldsymbol{\Gamma}^{\dagger}\mathbf{F}$, so with §2.2's $\hat{\mathbf{F}}$ and $\tilde{\mathbf{P}}$, at the shift's $\boldsymbol{\Gamma}$,

```math
\tilde{\mathbf{N}} = \tilde{\mathbf{P}}\,\boldsymbol{\Gamma}^{\dagger}(\mathbf{A} - \varsigma)\boldsymbol{\Gamma}\,\tilde{\mathbf{P}} + \tau\,\hat{\mathbf{F}}\hat{\mathbf{F}}^{\dagger} .
```

- It is still a congruence of $`\mathbf{A}_{\mathcal{S}} - \varsigma`$ (by $\boldsymbol{\Gamma}$ on the scaled directions, and by any invertible map of the scaled span onto the span), so Sylvester's law and the exit test read as they do: for $\mathbf{x}$ on the directions, $`\mathbf{x}^{\dagger}(\mathbf{A} - \varsigma)\mathbf{x} = \tilde{\mathbf{x}}^{\dagger}\tilde{\mathbf{N}}\tilde{\mathbf{x}}`$.
- $\sigma$ is gone: $\lVert\tilde{\mathbf{N}}\rVert$ is the larger of $\tau$ and the norm of $\mathbf{N}$'s part on the scaled directions, and $\tau = 1$ puts the scaled span in the cluster that $\mathbf{N}$ already has at 1.
- It is a wrap of what is built. $`\tilde{\mathbf{P}}\mathbf{N}\tilde{\mathbf{P}} = \tilde{\mathbf{P}}\boldsymbol{\Gamma}^{\dagger}(\mathbf{A} - \varsigma)\boldsymbol{\Gamma}\tilde{\mathbf{P}}`$, because $`\tilde{\mathbf{P}}\boldsymbol{\Gamma}^{\dagger}\boldsymbol{\Pi} = \mathbf{0}`$: the products stay the restricted quadratic's, with the scaled span taken off before and after.

Prototype, at the shift 0, one vector, full reorthogonalization. On the isolated vertices, whose diagonal entries ($9.4\times 10^{-9}$) lie below the floor, the as-is run's least Ritz value is off by $10^{-8}$ of itself, and its residual test relative to $\lVert\mathbf{N}\rVert$ is met at the second step; held, it is off by $6\times 10^{-15}$ ($4\times 10^{-15}$ with no congruence at all).
On the three other instances the held run takes the same steps or a few less (11 against 12 to invariance on $\mathbf{D}$ + low rank; 39 against 43 to a residual of $10^{-2}\lvert\theta\rvert$ on Max-Cut).
Applied as the wrap, with $\tau = 1$, it differs from the dense form by $8\times 10^{-16}$ at most, and takes the same steps on three instances and fewer on $\mathbf{D}$ + low rank (8 against 11 to invariance, the scaled span having joined the cluster).

### 2.6 The complement's lower edge

What $`\mathbf{M}_{\mathcal{S}}`$ leaves is the complement's own conditioning: on Max-Cut, where the objective's part has full rank, 63 and 67 iterations held, against 65 and 72 with no preconditioner.
For $k$ vectors $\mathbf{Q}$ that span the lower edge there are two tools, and they differ in what they ask:

- *Deflation* (§7, "Deflating a caller's space"; [SYEG00]) needs $\mathbf{Y}$ and $\mathbf{E}$ of the current operator, $k$ products at every operator: its coarse solve is part of the answer.
- *A limited-memory preconditioner* [GST11],

  $`\displaystyle \mathbf{H} = \big(\mathbf{I} - \mathbf{Q}\mathbf{E}^{-1}\mathbf{Y}^{\dagger}\big)\mathbf{M}_{\mathcal{S}}^{-1}\big(\mathbf{I} - \mathbf{Y}\mathbf{E}^{-1}\mathbf{Q}^{\dagger}\big) + \mathbf{Q}\mathbf{E}^{-1}\mathbf{Q}^{\dagger},`$

  is Hermitian positive definite for any pairs $(\mathbf{Q}, \mathbf{Y})$ with $\mathbf{E}\succ 0$. Pairs kept from an earlier operator are still a preconditioner, the earlier operator's, where a deflation by them would solve the wrong coarse system. A memory carried along a dual solve costs no product.

Prototype, at $n = 128$ over the held $\mathrm{diag}(\mathbf{A})$: 8 vectors take 58 to 36 and 64 to 38, and 16 take them to 28 and 29, deflated or in the memory alike. Ritz vectors harvested from another column's solve serve nearly as well as eigenvectors (30 and 30); those of 40 Lanczos steps, less (37 and 42).
And 16 eigenvectors of the operator at earlier points of the barrier's path, the multipliers having moved by $2\times 10^{-6}$ to $10^{-2}$ of $\lVert\mathbf{A}\rVert$, give 28 to 30 with that operator's products kept. On the 32-vertex instance a move of $3\times 10^{-2}$ costs more, 17 against 11.

**The caution: on these objectives the edge is a continuum.** Along Max-Cut duals from $n = 32$ to 1024 the held iterations grow like $n^{0.49}$ on $G(n, \tfrac12)$, from 30 to 168, and like $n^{0.51}$ on $G(n, 0.1)$, from 29 to 173.
A fixed number of vectors takes a factor off (at $n = 1024$, 8, 16 and 32 vectors leave 0.57, 0.44 and 0.33 of the count on the dense graphs, and 0.55, 0.42 and 0.31 on the sparse) and leaves the exponent, $n^{0.44}$ to $n^{0.47}$. The count holds, at 26 to 30, only along $k = n/8$.
The ratio that the Chebyshev bound gives, $`\sqrt{\kappa_{1}/\kappa_{k+1}}`$, overstates the saving by a factor of 1.5 to 4 (41 predicted and 96 measured for 8 vectors at $n = 1024$): conjugate gradients resolve the lowest eigenvalues by themselves as they run.

So the lower edge is a tool of constant factor on these instances, which are stress tests and no model of the photonic programs (§6.1); at scale its factor is also bounded by memory, $k$ columns of length $n$ on the device, twice for pairs.
A random graph's bulk is the unfavourable case. Where the edge is a few modes above a gap, a fixed number of vectors removes it at every $n$, and the count's growth goes with it. Which of the two a photonic complement shows is T11's first measurement, on the playground's photonic instance (§4.2); that measurement, not the exponents above, decides stage D's place for those programs.
What would change the exponent on the stress instances is an $\mathbf{M}$ that models the bulk of the part, which is the part's own structure (for a rule, its preconditioner) and outside this plan.

### 2.7 What no preconditioner does

- **It buys iterations, not digits.** Each product rounds at $\varepsilon\lVert\mathbf{A}\rVert\lVert\mathbf{x}\rVert$ whatever scales the residual, as the notes found of deflation. The span's part at its own precision (§6) and the refined corrections are what reach the digits, and they stay.
- **Stiff columns keep their deflation.** A core of $10^{8}$ and more is the deflation's to hold (§7, "Deflating the stiff columns"). Whether such a column in the border can stand in for it is T9's question, untested here: the prototype's heavy column is $10^{3}$.
- **Validity is not its business.** `_heldResult` computes every solve's residual and equality error from the quadratic's parts, a check's bracket comes from products and counts, and the node from a count. A preconditioner that is positive definite on the directions costs or saves iterations; one that is not is refused by its count before it is used.

## 3. Design (for the developer notes §7 and §10, and the manual)

### 3.1 Stage A: conjugate gradients on a held quadratic

- **The switch.** `ConjugateGradient(T; heldPreconditioner = :asIs)`. `:restricted` holds what `preconditioner` chose (`:auto` or `:diagonal`; there is nothing to hold for `:none`); `:projected` applies the projected form of §2.3. Off a held quadratic it does nothing.
- **What is formed** (`_cgSetup`, given the `_Restricted`). After `factor` and `Minv`: the columns $\boldsymbol{\Gamma}^{\dagger}\mathbf{F}$ (the root of `Minv` times $\mathbf{F}$, after `_transform!(…, :inverse)` with couplings), orthonormalized to $\hat{\mathbf{F}}$ on the device (Cholesky QR, twice; its $m\times m$ Gram matrices on the host, so two transfers each way at set-up), and an orthonormal basis of the span for $\boldsymbol{\Pi}$: $\mathbf{Z}$ itself for a wall, $\mathbf{F}\mathbf{G}^{-1/2}$ otherwise.
  $\mathbf{F}$ is at hand: `_restricted` forms it, and it is the first $m$ columns of the correction group.
  A new internal type holds them (`_HeldPreconditioner`, in `types.jl`), a field of `_CGSetup`. No product with $\mathbf{A}$: `setupProducts` does not move.
- **What is applied** (`_preconditionPackage!`): $`\boldsymbol{\Gamma}\tilde{\mathbf{P}}\boldsymbol{\Gamma}^{\dagger}\mathbf{E} + \boldsymbol{\Pi}\mathbf{E}/\sigma`$, which is today's two halves with one projection between them, and the span's term. Broadcasts and thin products on the device; nothing crosses to the host inside an iteration.
- **Who passes it.** `_heldSolve!` and `_heldSolveBoth!` hand their `_Restricted` to the method as a keyword where the method takes one, as `wall` is handed where `_takesWall` says so; `_solve!(::ConjugateGradient, …)` passes it to `_cgSetup`. The Hessian's quadrature passes the slot's (`_quadratureHessian`, which already recurses on the restricted quadratic). The deflated solve needs nothing: it calls `_precondition!`.
- **The node** is unchanged in the first build (§2.3). The count on the held quadratic's own compression is a second step, with its test.
- **Where the pointwise part is not positive definite**, `:auto` takes nothing, as today. Judging it on the directions (the $m\times m$ inertia of §2.4) comes with stage B's count, of which it is the case with no column.
- **A guard.** Where the orthonormalization meets columns that are dependent to rounding, `:projected` is taken, and the solve's details say so.
- **What it is not**: a change to the operator, to the stop, to the certificates or to the deflation.

### 3.2 Stage B: the factored part

- **The thinned quadratic** (`_thinned`, new, beside `_restricted`): the held quadratic's pointwise part, the kept columns of its compression as one group with their diagonal cores, and its equality groups; no linear part.
  Its direct set-up is the preconditioner: `_directSetup(DirectSolve(T; …), thinned, workspace)`, applied by `_setupSolve!(Z, setup, thinned, E, false, workspace)` and `_ontoEqualities!`, with the span's term. For this the method is handed the held quadratic beside its restricted one.
  It is used only where the set-up's `negativeCount` is certified zero; otherwise the method falls back to stage A's choice and says so in the solve's details.
- **Which columns** (provisional: `preconditionerColumns`): `:none`, stage A; `:positive`, every column of positive core, definite by construction and counted all the same; `:stiff`, the columns the deflation calls stiff (the test of `_stiffColumns`), under the count; or a number of columns, the positive ones first and the largest $`\lvert\Lambda_{i}\rvert\lVert\mathbf{u}_{i}\rVert^{2}`$ first among them.
- **The diagonal of a part of full rank** (provisional: `preconditionerDiagonal = :pointwise`, or `:fullRank`). A group whose rank is at least a set fraction of its support's size (`fullRankFraction`, provisionally a half) adds its diagonal to that of $\mathbf{M}$, in one pass over its columns; a rule adds its `operatorDiagonal`. `_positivePointwise` then judges the sum, and $\mathbf{D}$ alone where the sum fails.
  Lanczos's congruence takes the same diagonal: T7's 0.54 was the checks'. This half of stage B needs no held quadratic.
- **Cost.** Set-up: the border's Gram matrix, $(k_{1} + m)^{2}$ entries from $n\times(k_{1} + m)$ columns, and its factorization with its certified inertia. Application: a pointwise solve, two thin products and, in this first form, the small solve on the host: one transfer each way per application. If T9 shows the transfers, the border's inverse moves to the device, an explicit small matrix formed once.
- **The quadrature** keeps stage A's preconditioner until the bordered one has a node. The count of $\mathbf{A} - \mu\mathbf{M}$ on the directions is the held quadratic's with the diagonal and the kept cores scaled by $1 - \mu$, by the same `_generalizedCount`; the estimate it starts from is not designed here.
- **Block plans.** The plan's §6.4 keeps "each chunk's factorization as a block preconditioner" for later. It is this construction with the thinning made by the plan's chunks instead of by columns, and should be built as one.

### 3.3 Stage C: Lanczos on a held quadratic

- **The switch.** `PreconditionedLanczos(T; heldPreconditioner = :asIs)`; `:restricted` holds the congruence.
- **What is formed, at every shift** (`_definiteCheck`, given the `_Restricted` by `_heldCheck`): with the run's `scaling` (and `factor`), $\hat{\mathbf{F}}$ as in stage A, kept in the `_Congruence` with $\tau = 1$. No product with $\mathbf{A}$.
- **What is applied** (`_applyN`): the scaled span taken off the block, today's product, the scaled span taken off again, and $\tau$ times what was taken off the first time put back. Four thin products more per product.
  `_toTilde`, `_fromTilde`, `_residualMap` and `_congruenceNorm` stay as they are, and the run's estimate of the norm is $\tilde{\mathbf{N}}$'s.
- **The confirming test** reads as it does, with that norm.
- **Who inherits it.** `WallComplement`'s inner check, through the method it is given. The split's Lanczos runs on a held quadratic too, if they pass through `_lanczosRun` with the same congruence: to be read in the code before building.
- **The baseline** to measure against is `preconditioner = :none`: no congruence and no floor, the restricted operator as it is.

### 3.4 Stage D: the lower edge

- **D0, in the playground, with no change to the package.** The keyword `deflation` of `solve!` already reaches a held solve, on the directions (`_heldSolve!`, `_onDirections`). T11's first arm passes it the lowest eigenvectors of the dense operator on the complement: an oracle, the ceiling of what any source of vectors can give at $n = 16$ to 128, before anything is built.
- **A source of vectors**, in order of cost: the complement's check, whose last run holds the lowest Ritz vectors on the complement (`WallComplement` returns one, `complementVector`, and would return $k$); Ritz vectors harvested from a point's first solve, from a window of its directions and their products with a Rayleigh–Ritz at the end (eigCG [SO10]); the last accepted point's.
- **D1, in the package: a limited memory.** Pairs $(\mathbf{Q}, \mathbf{Y})$ on the device with $\mathbf{E}^{-1}$, applied around the held preconditioner in `_precondition!` by §2.6's formula: four thin products of $n\times k$ more per application, and no product with $\mathbf{A}$ at set-up. The method takes the pairs as it takes `deflation`, and gives back harvested ones in the solve's details. The pairs are only ever a preconditioner: a carried pair never deflates.
- **Policy, in the program**: how many vectors, from where, when to refresh (after the multipliers have moved by a share of $\lVert\mathbf{A}\rVert$; the prototype's pairs held to $10^{-2}$), and where the memory lives. A slot would keep it beside its restricted quadratic (`_slotRestricted`).

### 3.5 Host, device and cost

| | set-up | per application | on the device |
|---|---|---|---|
| A | $m$ half-scalings, one orthonormalization | $\mathbf{M}^{-1}$ and 4 thin products of $n\times m$ | $\hat{\mathbf{F}}$, a basis of the span |
| B, columns | the border's Gram matrix and its counted factorization | a pointwise solve, 2 thin products of $n\times(k_{1} + m)$, a small solve | the kept columns, scaled |
| B, diagonal | one pass over the part's columns | as $\lvert\mathbf{D}\rvert^{-1}$ | nothing more |
| C | as A, at every shift | 4 thin products per product | $\hat{\mathbf{F}}$ |
| D1 | none where the pairs are given; a window's Rayleigh–Ritz where they are harvested | 4 thin products of $n\times k$ | $\mathbf{Q}$ and $\mathbf{Y}$, $2k$ columns |

None of the set-ups takes a product with $\mathbf{A}$.
Against a product with $\mathbf{A}$, whose factored part is itself thin products over every column, A and C add the work of $4m$ columns and B that of $2(k_{1} + m)$; with a rule part the product dwarfs them.
The memory of D1 is what weighs: at $n = 10^{8}$ in ComplexF64 a column is 1.6 GB.

### 3.6 What `:auto` would choose

For Sean to decide after T8 and T9; until then every switch is off.

| pointwise part | held | today | with the switches on |
|---|---|---|---|
| positive definite | no | $\lvert\mathbf{D}\rvert^{-1}$ | the same, with the diagonal of a part of full rank (B) |
| positive definite | yes | $\lvert\mathbf{D}\rvert^{-1}$ as is | held (A), with the positive columns where they are few (B) |
| not definite, but definite on the directions | yes | none | $\mathbf{D}$ held, by the $m\times m$ inertia (B) |
| not definite | either | none | the positive columns in the border, under the count (B); none where it fails |

## 4. Validation

### 4.1 Tests (Quadratics)

Against dense references in BigFloat that share no code with the package, on the tiers' backends (JLArrays with scalar indexing disabled among them); in the debugging tier, but for one compact check up the chain.

1. The held preconditioner equals $`(\mathbf{P}\mathbf{M}\mathbf{P})^{+} + \boldsymbol{\Pi}/\sigma`$ formed densely, for diagonal and coupled $\mathbf{M}$, orthonormal and general $\mathbf{F}$, and $m$ from 1 to 6; and it equals the direct solve of the thinned quadratic with no column kept.
2. Range: a right-hand side on the directions gives iterates on the directions to rounding, and two values of $\sigma$ (a test-only keyword of `_restricted`) give the same iterates to rounding.
3. Counts of iterations on $\mathbf{D}$ plus a part of rank $k$, held to $m$ equalities: $k + 1$ for well-separated eigenvalues, as "rank 2 converges in 3 iterations" in §7.
4. The bordered form: equal to the dense one; its count against the dense inertia on the directions, on definite, indefinite and singular cases; the fallback where the count is not zero; `threeBlocks` with no column kept.
5. The quadrature's bounds hold on held Lagrangians with the held preconditioner (the existing held tests with the switch on), with today's node and with the held count.
6. Lanczos: on held quadratics whose span sits on entries at the floor, the bracket contains the dense $\lambda_{\min}$ on the directions, and its lower end lies within `resolvable` of the shift; elsewhere the as-is run's brackets, at products within a tenth of that run's.
7. The memory: $\mathbf{H}$ against its dense form; positive definite for pairs of an earlier operator; refused where $\mathbf{E}$ is not positive definite.
8. Bit identity with every switch off, on the four harnesses; with a switch on, the moves sized (`moves`) and recorded in §9.
9. The stress generators take the switches (`stressQuadratic` with equalities), so that the campaign runs them at the wall.

### 4.2 Experiments (subSetSum-playground)

T8 to T11 of §5. Measured throughout: products per solve column and per check, iterations, the certificates (residuals, equality errors, brackets), statuses and time, and every solve's error against the dense reference where $n$ allows.

- **T8 (A).** First, the observation that the default preconditioner costs accuracy on the complement, reproduced and attributed: on T4's slots near the wall, the held solves of `WallComplement` (and those of the dual solve itself once W14 has them) under `:none`, `:asIs`, `:projected` and `:restricted`, with $\sigma/\lVert\mathbf{A}\rVert$, the top eigenvalue of $`\mathbf{Z}^{\dagger}\lvert\mathbf{D}\rvert^{-1}\mathbf{Z}`$ and the error at the stop beside each. Then the held harness's quadratics, and the same against the wall's distance $\theta$.
- **T9 (B).** Columns: level zero, level one and the corner under `:positive` and `:stiff`, with and without the stiff columns' deflation; and the wall's scaled instances at $n = 10^{4}$ (§7, "The preconditioner": 1800 to 2940 iterations with none). Diagonal: C1 and C2 under `:fullRank`, for the solves and for the checks.
- **T10 (C).** The complement's check on T4's instances and on instances whose wall sits on small diagonal entries (a sparse graph's isolated vertices are the prototype's case): $\ell_{B}$ against the dense $\lambda_{\min}$ on the complement, products and `fallback`, under the as-is congruence, `:none` and `:restricted`.
- **T11 (D).** The oracle arm first (§3.4), on the stress instances and on the playground's photonic instance (`photonicInstance` of `experiments/wallControlInstances.jl`, on the toy's Green function). Its dense terms give the operator at a solve's last point as a quadratic without rule parts, so the complement's spectrum above the wall and the held solves' counts can be read now, before the package holds a rule's equalities.
  Then $k$ = 4, 8, 16 and 32 by source (the check's Ritz vectors, harvested, carried), deflated against in the memory, fresh against carried, at $n = 16$ to 128, with the exponent in $n$ at fixed $k$.

## 5. The item for `docs/plans/plan.md`

**W20. A preconditioner for the wall's complement** (**Q**, **P**; from T4's "a preconditioner for the regular part", §6.5; Sean's direction of 2026-12-21).
The preconditioner of a quadratic held to equalities is held as its operator is: stage A for conjugate gradients and the quadrature, B for the factored part, C for Lanczos's congruence, D for the lower edge (the design: the project's `claude/complementPreconditioner-plan.md`, until its parts are built).
Each stage is a switch, off by default and bit for bit when off; each ends with its tests, its text in the manual and the notes, and its moves in §9.

The hypotheses continue §6.5's table and the tests its T1 to T7. (The playground's records also hold a T9 and a T10, of the retired `dualSolvePolicy.md`, which these are not.)

| | hypothesis | tested by | if false |
|---|---|---|---|
| H11 | **Validity.** With any switch on, no certified dual lies below the reference's lower end, every bracket contains the dense $\lambda_{\min}$, and no status or count changes but within the method's resolution. | T8 to T11, and §4.1 | the switch does not ship |
| H12 | **Holding never costs.** On every held solve `:restricted` takes no more products per column than the better of `:none` and `:asIs` (within two), with the same certificates to rounding. | T8 | `:asIs` stays the default; find the instance (the orthonormalization, or the span's term) |
| H13 | **Neither $\sigma$ nor the wall is in it.** Its iterations per column do not change with $\sigma$ from 1 to $10^{6}$ times $\lVert\mathbf{A}\rVert$, nor as $\theta\to 0$ with the span held, and its error at the stop is no larger than with no preconditioner. | T8 | a rounding path through $\sigma$ is left: apply the operator as $\mathbf{P}\mathbf{A}\mathbf{P}$ with the residual projected (§6.3) |
| H14 | **Columns in the border pay.** `:positive` gives a preconditioner wherever $\mathbf{A}$ is definite on the directions, with at least a third fewer products than the better of none and $\lvert\mathbf{D}\rvert$ on the scaled wall instances and the corner; every refusal is a count that the dense spectrum confirms. | T9 | `:stiff` alone; or the border's transfers are the cost, and its inverse moves to the device |
| H15 | **The diagonal of a part of full rank helps the checks more than the solves.** At least a third fewer products for the checks on C1 under `:fullRank`, and no solve slower. | T9 | the diagonal stays with rules (`operatorDiagonal`) |
| H16 | **The complement's check keeps its resolution.** Held, the confirming test's rounding stays within ten times `resolvable` where the span sits on entries at the floor; no `:complement` fallback that the dense spectrum does not warrant; products within a tenth of the as-is run's elsewhere. | T10 | another $\tau$; or those checks run with `:none` |
| H17 | **The lower edge is worth a constant.** Sixteen vectors cut the products per solve column by a third at $n = 128$, set-up included, and pairs carried from the last accepted point keep that while the multipliers move by less than $10^{-2}\lVert\mathbf{A}\rVert$. | T11 | no memory in the package; `deflation` with the check's vectors where it pays |
| H18 | **And only a constant, on the stress instances.** With $k$ fixed the growth with $n$ keeps its exponent (the prototype: $n^{0.49}$ without, $n^{0.47}$ with 8 or 16 vectors). | T11 | the edge is a cluster on those instances: D1 moves up, and $k$ is chosen by the gap |

**The tests.** T8: stage A, and what the default preconditioner costs today (§4.2). T9: the columns and the diagonal. T10: the complement's check. T11: the lower edge, its oracle arm first.

**The order.** A with T8; T11's oracle arm, which needs no change to the package and says whether D is worth building; B with T9; C with T10; D1 last on the stress instances, if H17 holds. For photonic programs D's place is decided by the oracle arm on the photonic instance (§4.2, §6.1). A is the smallest and stands alone; C reuses its construction.

**What it waits on.** Nothing, for A to C on today's held quadratics and `WallComplement`. For the dual solve's own solves on the complement: W14's solves by products with the span eliminated. For photonic programs: equalities beside rule parts by products.

## 6. For the developer notes

### 6.1 Decisions

Of record (Sean, 2026-12-21):

- The eliminated span is solved directly and its complement iteratively, and the preconditioner is made for the complemented system.
- Max-Cut and subset sum are in the playground as stress tests: hard problems that try the repository at small sizes. The aim is photonic design, whose programs are expected to behave quite differently, on the group's body of empirical evidence. So what this plan derives (§2.2 to §2.5) holds for any quadratic, while what it measures about spectra on the stress instances (§2.6's exponents, and the wall's rank in §6.2) is theirs alone and ranks nothing for photonic programs.

Asked of Sean:

1. **The order**: A, T11's oracle arm, B, C, D1, as in §5; or B first, for the objective's factored part.
2. **The default after T8**: `:restricted` as what `:auto` means on a held quadratic, its moves recorded; or kept a switch, as the playground's five are.
3. **The rule for columns**: `:positive` as `:auto`'s rule where the pointwise part is not definite (it answers §10's question), `:stiff`, or nothing until T9.
4. **The diagonal of a part of full rank**: by a fraction of the support, or only where the caller says so.
5. **Lanczos on held quadratics meanwhile**: as it is; or `:none` for `WallComplement`'s inner check until C is built, should T10's baseline show the as-is congruence loosening $\ell_{B}$.
6. **The lower edge**: whether D1 is built at all waits on T11's oracle arm. Where the memory lives and what refreshes it are the program's.

### 6.2 Record: the checks made during the discussion

By `complementPreconditioner.py` (NumPy 2.5.3, SciPy 1.18.1; its output is `complementPreconditioner_results.txt`, both sent with the discussion and in neither repository).
Dense algebra stands in for the package's: conjugate gradients with the package's stop and curvature test at the default tolerance $\varepsilon^{2/3}$, eight right-hand sides (four coordinate columns, four random), errors against saddle-point solves refined with residuals in extended precision.
The instances: $\mathbf{D}$ + low rank at $n = 400$ ($d$ from $10^{-3}$ to 9.7; a heavy positive column of core $10^{3}$, six of alternating sign, and four that plant the wall at $10^{-12}$ to $4\times 10^{-12}$ of $\lVert\mathbf{A}\rVert$, the next eigenvalue at $1.1\times 10^{-6}$); and Max-Cut duals, $\mathrm{diag}(\boldsymbol{\lambda}) - \mathbf{L}/4$ at the end of a log-det barrier's path, on $G(128, \tfrac12)$, on $G(128, 0.1)$ and on $G(32, 0.1)$ with two vertices isolated (walls of rank 7, 6 and 5, at $10^{-11}$ to $5\times 10^{-9}$ of $\lVert\mathbf{A}\rVert$, the next eigenvalue at $2.4\times 10^{-3}$ to $2.2\times 10^{-2}$).
The span is the wall's eigenvectors turned by $10^{-3}$, and $\sigma = 1.5\lVert\mathbf{A}\rVert$, unless said.

- **As is, projected, held** (median iterations; the last column at $\sigma = 10^{6}\lVert\mathbf{A}\rVert$):

  | instance | none | as is | projected | held | as is and held, loose $\sigma$ |
  |---|---|---|---|---|---|
  | $\mathbf{D}$ + low rank | 1000 (the cap) | 31 | 16 | 15 | 59 and 15 |
  | $G(128, \tfrac12)$ | 65 | 80 | 62 | 63 | 194 and 66 |
  | $G(128, 0.1)$ | 72 | 81 | 66 | 67 | 207 and 67 |
  | $G(32, 0.1)$, two isolated | 29 | 58 | 33 | 26 | 127 and 28 |

  Error floors (after 40 iterations more) at $\sigma$ = 1.5, $10^{3}$ and $10^{6}$ times $\lVert\mathbf{A}\rVert$: as is, $9\times 10^{-13}$, $7\times 10^{-12}$ and $2\times 10^{-10}$ on $\mathbf{D}$ + low rank, and $4\times 10^{-15}$, $10^{-14}$ and $7\times 10^{-13}$ on $G(128, \tfrac12)$; held, $2\times 10^{-13}$, $3\times 10^{-13}$ and $2\times 10^{-13}$, and $4\times 10^{-15}$, $4\times 10^{-15}$ and $2\times 10^{-14}$.
- **Spectra.** As is, the condition number is $2.0\times 10^{6}$, 470, 760 and $8.7\times 10^{9}$ on the four instances; the held pencil's is $1.6\times 10^{5}$, 300, 370 and 30. The two ends of the top $r$ eigenvalues as is are $\sigma$ times the ends of those of $`\mathbf{Z}^{\dagger}\mathbf{D}^{-1}\mathbf{Z}`$ to within 5% on every instance (to 0.3% on $\mathbf{D}$ + low rank), the largest $1.4\times 10^{6}$ there and $2.9\times 10^{8}$ on the isolated vertices.
- **The span turned** by $10^{-6}$, $10^{-3}$ and $10^{-1}$, and by $10^{-3}$ with two random columns more: held 12, 15, 16 and 15 on $\mathbf{D}$ + low rank (projected 12, 16, 21 and 21; as is 28, 31, 35 and 44), and 26, 26, 27 and 25 on the isolated vertices (projected 26, 33, 47 and 31; as is 52, 58, 63 and 62).
- **The two forms.** By the Gram matrix and split, the held preconditioner differs by $2.5\times 10^{-16}$, $1.9\times 10^{-15}$, $6.2\times 10^{-16}$ and $1.1\times 10^{-11}$ on five vectors, the condition number of $\tilde{\mathbf{G}}$ being 1.5, 1.1, 1.2 and $1.3\times 10^{8}$; conjugate gradients take 15, 63 and 67 iterations with either, and 26 against 27, to the same floors.
- **Columns in the border** ($\mathbf{D}$ + low rank): 15 held, 11 with the objective's column, 5 with the four positive ones, to floors of $2\times 10^{-13}$, $8\times 10^{-15}$ and $6\times 10^{-15}$.
- **Negative diagonal entries** ($n = 400$, three of them, seven positive columns and seven negative, four of those the wall's): 406 iterations with none, 39 with $\lvert\mathbf{D}\rvert$ as is, 5 with the positive columns in the border; with the objective's column alone the iteration is spent after 3 or 4 steps at an error of 0.1. Negative eigenvalues of $\mathbf{M}$ on the complement, by the dense spectrum and by the inertia rule: 3 and 3, 0 and 0. With no column, for one negative entry among 30 and two equalities: 0 and 0 where an equality fixes its coordinate, 1 and 1 where none does.
- **The diagonal of the whole operator for $\mathbf{M}$**: held, 58 and 64 on Max-Cut at $n = 128$ (63 and 67 with $\mathbf{D}$) and 26 on the isolated vertices; on $\mathbf{D}$ + low rank the cap of 1000 under every variant.
- **The node's count** ($\mathbf{D}$ + low rank; the pencil's least eigenvalue on the complement is 0.6942): 0, 0, 1 and 3 negative eigenvalues of $\mathbf{A} - \mu\mathbf{D}$ on the complement at $\mu$ = 0.3471, 0.6873, 0.7012 and 0.9, by the dense spectrum and by the saddle-point matrix's inertia less $r$.
- **Lanczos** (one vector, full reorthogonalization, shift 0, the diagonal floored at $\sqrt{\varepsilon}$ times $d_{\max}$; steps to a residual of $10^{-2}\lvert\theta\rvert$, to $10^{-8}\lVert\mathbf{N}\rVert$ and to invariance, then the least Ritz value's relative error). On the isolated vertices: as is 25, 2, 32 and $10^{-8}$; held 20, 26, 28 and $6\times 10^{-15}$; with no congruence 26, 28, 29 and $4\times 10^{-15}$. On $\mathbf{D}$ + low rank: as is 8, 8, 12 and $5\times 10^{-11}$; held 4, 10, 11 and $2\times 10^{-11}$; with no congruence, no convergence in 200 steps. On Max-Cut at $n = 128$, to the first two residuals (invariance comes at 128 steps in every run): as is 43, 57 and 43, 58; held 39, 54 and 39, 55; errors of $4\times 10^{-13}$ or less.
  The held congruence as a wrap around the restricted quadratic's products, with $\tau = 1$ (the dense form above has $\tau = \lVert\mathbf{N}\rVert$): steps of 4, 8, 8 on $\mathbf{D}$ + low rank, 39, 54, 128 and 39, 55, 128 on Max-Cut, 20, 26, 28 on the isolated vertices; errors of $3\times 10^{-13}$ or less; and $8\times 10^{-16}$ at most from its own dense form on four random vectors.
- **The lower edge at $n = 128$** (deflated and in the memory, over the held diagonal of the operator; medians of seven columns; the dense graph's count first, then the sparse one's). Without: 58 and 64. With 8 vectors: Ritz vectors of another column's solve 36 and 38, of 40 Lanczos steps 38 and 43, eigenvectors 36 and 38. With 16: 30 and 30, 37 and 42, 28 and 29. At $n = 128$ deflation and the memory agree on every count.
  With 16 eigenvectors of the operator at earlier points of the path, on this complement: 28 at every move from $2\times 10^{-6}$ to $3\times 10^{-3}$ of $\lVert\mathbf{A}\rVert$ on the dense graph, fresh products or kept; 29, and 29 to 30 with kept products, at moves of $6\times 10^{-6}$ to $10^{-2}$ on the sparse one. On the 32-vertex instance (26 without, 10 or 11 with 16 current vectors): 17, 13, 12 and 12 with kept products at moves of $3\times 10^{-2}$, $2\times 10^{-3}$, $10^{-4}$ and $8\times 10^{-6}$.
- **The lower edge against $n$** (held diagonal of the operator; the $k$ lowest vectors of the pencil on the complement, deflated; medians of eight columns):

  | $n$ | 32 | 64 | 128 | 256 | 512 | 1024 | exponent |
  |---|---|---|---|---|---|---|---|
  | $G(n, \tfrac12)$, without | 30 | 46 | 58 | 79 | 126 | 168 | 0.49 |
  | 8 vectors | | 26 | 36 | 50 | 69 | 96 | 0.47 |
  | 16 vectors | | | 28 | 39 | 54 | 74 | 0.47 |
  | 32 vectors | | | | 30 | 41 | 55 | 0.44 |
  | $G(n, 0.1)$, without | 29 | 42 | 64 | 89 | 122 | 173 | 0.51 |
  | 8 vectors | | 26 | 38 | 51 | 70 | 96 | 0.47 |
  | 16 vectors | | | 29 | 39 | 52 | 72 | 0.44 |
  | 32 vectors | | | | 29 | 40 | 54 | 0.45 |

  The pencil's condition number grows like $n^{1.4}$ and $n^{1.6}$ (73 to $8.8\times 10^{3}$, and 23 to $3.8\times 10^{3}$), and the wall's rank from 3 to 15 and from 3 to 13.

Not checked: stiff columns (cores of $10^{8}$ and above); couplings; complex data; any instance of T4's; and anything in the package, Julia being absent from the session.

### 6.3 Open questions

- **The span's term.** $\boldsymbol{\Pi}/\sigma$ is kept so that the pair is positive definite on the whole space. Whether dropping it, two thin products, changes anything measurable.
- **Products as $\mathbf{P}\mathbf{A}\mathbf{P}$.** With a preconditioner that returns directions, the operator could be $\mathbf{A}$ with its product projected, in place of the restricted quadratic's projected columns, which are dense on every block (§7, "Equalities by products"). What that saves at scale, against what "Why not inside the iterations" keeps.
- **The border at scale**: the cost of kept columns against a product, the transfers, the border's inverse on the device.
- **The bordered preconditioner's node**: the estimate its count starts from.
- **Thinning by the block plan** (the plan's §6.4) and by columns, as one construction.
- **Vectors for the lower edge**: the check's, harvested, carried; the window of a harvest; and, as the alternative to any memory, a block method that shares one Krylov space across the $1 + K$ columns of a solve (the playground's §8).
- **Many equalities.** A lift's identities make $m$ large: the orthonormalization is then $O(nm^{2})$ and every application $O(nm)$. Where that stops paying.
- **Rule parts.** The construction takes any positive definite $\mathbf{M}^{-1}$, a rule's own preconditioner among them (the group's decoupling preconditioner for the scattering solves in Gila is the candidate), but only a fixed operator: a preconditioner that iterates inside is another matter. All of it waits on equalities beside rule parts by products.
- **T4's exponent.** Its products per solve column grew like $n^{0.7}$ with the span deflated; the prototype's held solves grow like $n^{0.5}$ on its own Max-Cut duals. Whether elimination and stage A account for the difference is T8's to say.

### 6.4 Edits to existing passages

- **Notes §7, "The preconditioner".** "Left for the future: a preconditioner made for the eliminated form" becomes a pointer to the new passage (§2.1 to §2.3 here), and "Judging $\mathbf{D}$ on the coordinates the equalities leave free ... an option, not built" becomes the $m\times m$ inertia of §2.4.
- **Notes §7, "Equalities by products".** After "Why not inside the iterations": the preconditioner needs no such change, and why (§2.2). "What it costs" gains the held preconditioner's set-up.
- **Notes §7, "The confirming test's rounding".** The held case: the as-is congruence's norm on the span, and the held congruence (§2.5).
- **Notes §7, "Deflating a caller's space".** The lower edge of a held quadratic, deflation against a memory, and the exponents (§2.6).
- **Notes §10, "The node".** The node on a held quadratic stands for the held preconditioner, and the held count (§2.3). At "a rule between the two ... is not built": the positive columns (§2.4).
- **Plan §6.5.** "a preconditioner for the regular part" points to W20; the table gains H11 to H18 and the tests T8 to T11. **Plan §6.4.** "each chunk's factorization as a block preconditioner" becomes one construction with stage B.
- **Playground notes §8, "The iterative methods".** "a preconditioner for the regular part" points to W20. **§6, "An objective known by its products".** T7's remark on Jacobi's diagonal points to stage B.
- **The manual.** §3.1: `ConjugateGradient` gains `heldPreconditioner` (and stage B's two options when they are built), with one sentence: on a quadratic held to equalities, `:restricted` holds the preconditioner to the equalities' directions, as the operator is held. §3.3: `PreconditionedLanczos`, the same. §2.8 and §6.7: a line each. §9: the index.

## 7. References

Verified on 2026-12-21 against publisher or arXiv records, except what is marked *(from memory)*.

- [GHN01] N. I. M. Gould, M. E. Hribar, J. Nocedal, On the solution of equality constrained quadratic programming problems arising in optimization, *SIAM J. Sci. Comput.* 23(4) (2001) 1376–1395, doi:10.1137/S1064827598345667. The projected preconditioned conjugate gradient (Algorithm 2.2), the projection for a general preconditioner ((3.10), with the augmented system (3.11)), and the rounding of the projected residual with its two remedies (§5, §6).
- [GST11] S. Gratton, A. Sartenaer, J. Tshimanga, On a class of limited memory preconditioners for large scale linear systems with multiple right-hand sides, *SIAM J. Optim.* 21(3) (2011) 912–935, doi:10.1137/08074008.
- [KGW00] C. Keller, N. I. M. Gould, A. J. Wathen, Constraint preconditioning for indefinite linear systems, *SIAM J. Matrix Anal. Appl.* 21(4) (2000) 1300–1317. The eigenvalues of the constraint-preconditioned system (Theorem 2.1) and their interlacing (Theorem 2.7).
- [SO10] A. Stathopoulos, K. Orginos, Computing and deflating eigenvalues while solving multiple right hand side linear systems with an application to quantum chromodynamics, arXiv:0707.0131; *SIAM J. Sci. Comput.* 32(1) (2010) 439–462 *(the journal's record from memory)*. eigCG.
- [SYEG00] Y. Saad, M. Yeung, J. Erhel, F. Guyomarc'h, A deflated version of the conjugate gradient algorithm, *SIAM J. Sci. Comput.* 21(5) (2000) 1909–1926 *(from memory)*.
