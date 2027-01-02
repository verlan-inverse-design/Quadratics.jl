# Quadratics: developer notes

The plumbing of Quadratics: how its parts work together, why they are built the way they are, and the measurements behind the choices.
The interface is documented in the manual (`docs/manual.md`), and the proofs that the definiteness checks rest on are in `docs/supportingMaterial.tex`.
These notes grew out of the design notes of the subSetSum-playground repository (first design discussion 2026-11-10), where subset sum was the model problem; dated entries keep their dates, and subset sum still supplies most of the examples and measurements.
The package was developed in that repository until its review of 2026-11-28, and its harnesses and experiments still live there: the scripts `experiments/…`, their outputs `experiments/results/…` and the commit hashes cited below are that repository's.
Read them before changing a solver, and keep them in step with the code.
Work not yet built is planned in `docs/plans/plan.md`, one plan for this repository and subSetSum-playground; the plans cited below under other names (`docs/plans/mixedFields.md`, `rules.md`, `experiments.md` and the others) were deleted as they were built, and read in git at the commits that plan's §8 lists.

The source is read in the order the module includes it, each layer on those before it (`src/Quadratics.jl`; since 2026-12-28, §9, "The source in layers"): the types (`src/types/`, a file a layer), the linear algebra pipelines (`src/linalg/`, §8), the quadratic (`blocks.jl`, `quadratic/`, `mixed.jl`, `placement.jl`, `retract.jl`, `pointwise.jl` and `blockPlan.jl`; §2 to §5), the direct methods (`solve/` with `solve/direct/`, §6), their compositions (a block plan's chunks and border and the wall's span, §6), the methods by products (`solve/iterative/` and the certificates beside them, §7), the rule parts (`rules/`, §11) and the Lagrangian (`qcqp/`, §10).

Maximization convention throughout: the primal is maximized and the dual minimized.
The formulas are written for real data; for complex data read $\mathbf{b}^{\intercal}\mathbf{x}$ in $q$ as $\mathrm{Re}(\mathbf{b}^{\dagger}\mathbf{x})$ and every transpose as a conjugate transpose (Quadratics supports both).

1. The dual and its wall sources
2. The quadratic type
3. Blocks
4. Placement and weighted sums
5. The pointwise part
6. Direct methods: solves, counts and the minimum eigenvalue
7. Iterative methods: conjugate gradients and preconditioned Lanczos
8. Linear algebra pipelines
9. Performance, devices and reproducibility
10. The Lagrangian
11. Rule parts
12. Planned: dense parts, lifting and the photonic Hessian

## Contents

Under each page, its sections and the bold lead-ins of its paragraphs.

- 1. The dual and its wall sources
  - [1a. The wall sources and the barrier model](developer-notes/01a-wallSources.md)
    - [Wall sources: the identity that separates their two roles](developer-notes/01a-wallSources.md#wall-sources-the-identity-that-separates-their-two-roles): In the code
    - [The barrier model: what the sources are (2026-11-30)](developer-notes/01a-wallSources.md#the-barrier-model-what-the-sources-are-2026-11-30): What the dual sees of the sources · A wall source is a cut of the max-eigenvalue barrier · The fidelity form · Equal shares: the central weights · Deflation by fields · Two merges · Rank: the cluster dimension · Burer–Monteiro
    - [The linear form, and the verlan question (open)](developer-notes/01a-wallSources.md#the-linear-form-and-the-verlan-question-open)
  - [1b. Tolerances and rounding](developer-notes/01b-rounding.md)
    - [Tolerances of a dual solver (proposed)](developer-notes/01b-rounding.md#tolerances-of-a-dual-solver-proposed)
    - [Rounding and residuals: how accurately a dual is evaluated (2026-11-29)](developer-notes/01b-rounding.md#rounding-and-residuals-how-accurately-a-dual-is-evaluated-2026-11-29): The identity · Derivatives are first order · Rounding · The rounding of the residual: the floor of the certificate · The photonic toy · What `certificates` reports · For dual programs, and for dolphindes
  - [1c. Before reporting a dual value](developer-notes/01c-reporting.md)
    - [Before reporting a dual value (2026-11-29)](developer-notes/01c-reporting.md#before-reporting-a-dual-value-2026-11-29): The decision · The second solve in the extended type · Into the working type · The extended residual's own rounding · A stiff column, apart · A stiff residual, polished
    - [Wall sources in dolphindes (commit `74b744f`)](developer-notes/01c-reporting.md#wall-sources-in-dolphindes-commit-74b744f)
- [2. The quadratic type](developer-notes/02-quadraticType.md)
  - How the parts fit · The norm bound · Balanced cores
- [3. Blocks](developer-notes/03-blocks.md)
  - The row helpers · Mixed real and complex blocks (2026-12-14) · The mathematics of mixed fields · One fact drives everything · The decisions · 1.1 The form on $\mathcal V$ · 1.2 Definiteness, counts and the dual · 1.3 Real coefficients, and why the core is real · 1.4 Which way an elimination goes · 1.5 Pairs survive realification · 1.6 $\mathbf J$ and the realified lens · The designs set aside · Complex storage · Realification at construction · The objections to realification, revisited · Postponed
- [4. Placement and weighted sums](developer-notes/04-placement.md)
  - How a sum is formed · Retraction
- [5. The pointwise part](developer-notes/05-pointwisePart.md)
  - How it works
- 6. Direct methods: solves, counts and the minimum eigenvalue
  - [6a. The bordered system and the columns' basis](developer-notes/06a-columnsBasis.md)
    - One Hermitian system solves and counts · The columns' basis
  - [6b. What rounding loses, the pivots and the scales](developer-notes/06b-pivots.md)
    - [What rounding loses, the pivots and the scales](developer-notes/06b-pivots.md#what-rounding-loses-the-pivots-and-the-scales): What a coefficient's rounding lost · Components rotate in a balanced basis · Components are factored to the accuracy of their entries · The small set's pivot test · The equilibration scales the core on its own · An equality's row takes its scale from the rows it touches · A bordered system that is not finite is refused
  - [6c. The certified counts](developer-notes/06c-counts.md)
    - [The certified counts](developer-notes/06c-counts.md#the-certified-counts): Certified counts · The elimination's constant · Measured · The bordered matrix's formation · Without the extended precision · Merged for now, its revision planned · B formed again · The count where the diagonal is flat · A count beside rule parts
  - [6d. The wall's span](developer-notes/06d-wallSpan.md)
    - [The wall's span](developer-notes/06d-wallSpan.md#the-walls-span): The wall's span eliminated · The span's counts by inertia · The readings from below · The span's part at its own precision · Double words on a device, a prototype · Refinement leaves the span alone · A stiff direction beside the span
  - [6e. The wall's span corrected, checked and held](developer-notes/06e-wallSpanCorrected.md)
    - [The wall's span corrected, checked and held](developer-notes/06e-wallSpanCorrected.md#the-walls-span-corrected-checked-and-held): The span's columns corrected · The walled check's search · A group beside couplings · The complement by equalities · The span on $\mathcal{S}$ · The span of the given quadratic · The span's part in the working precision, measured · The range by powers of two · One factorization for the count and the solves, measured and not taken · Rook pivoting for the counts, measured and not taken
  - [6f. The scale, the refinement and the terms that cancel](developer-notes/06f-refinement.md)
    - [The scale, the refinement and the terms that cancel](developer-notes/06f-refinement.md#the-scale-the-refinement-and-the-terms-that-cancel): The scale is the diagonal, not $\lVert\mathbf{A}\rVert$ · The scale without a diagonal · A measurement in pieces · The passes over the rows in runs · The basis's passes in runs · Refinement · Terms that cancel · At the wall the elimination loses the near-null part, and refinement does not restore it · A sparse Cholesky factor, costed · The mechanism: one pivot against what it couples · Work in the factor basis of the pointwise part · In-place and combined solves
  - [6g. The minimum eigenvalue](developer-notes/06g-eigenvalues.md)
    - [The minimum eigenvalue](developer-notes/06g-eigenvalues.md#the-minimum-eigenvalue): Bisection and inverse iteration (`DirectEigen`) · The ladder of shifts · Without a diagonal: balanced columns, an honest bracket · Without a diagonal: hyperbolic Jacobi · Accelerated bisection where every count refactors · `InertiaCount`
  - [6h. Equalities, block plans and the border](developer-notes/06h-blocksBorder.md)
    - [Equalities, block plans and the border](developer-notes/06h-blocksBorder.md#equalities-block-plans-and-the-border): Equalities · Equalities on the block path · Cost · Block plans · The border · Many small chunks: the grouped path · Who decides the path · Mixed chunks
  - [6i. The merged solve and the code's organization](developer-notes/06i-mergedSolve.md)
    - [The merged solve and the code's organization](developer-notes/06i-mergedSolve.md#the-merged-solve-and-the-codes-organization): The merged solve · The least eigenvalue by merged points · Beside the bordered systems: the merged solve's three steps, user by user · How the code is organized
- 7. Iterative methods: conjugate gradients and preconditioned Lanczos
  - [7a. Conjugate gradients](developer-notes/07a-conjugateGradients.md)
    - Conjugate gradients · The preconditioner · Deflating the stiff columns · $\mathbf{Z}$ is the stiff columns times one power of two · What is not finite is never a solution · Nothing left to iterate on · Deflating a caller's space · The recurrence's inner products from the projected residual
  - [7b. Preconditioned Lanczos](developer-notes/07b-lanczos.md)
    - [Preconditioned Lanczos](developer-notes/07b-lanczos.md#preconditioned-lanczos): Preconditioned Lanczos: the reliable iterative definiteness check · The confirming run's vector · The run's blocks, against the basis · The sign by structured counts · An upper end below $\lambda_{\min}$ that no count checked · Measured and dropped: LOBPCG and filtered subspace iteration
  - [7c. The split certificate](developer-notes/07c-splitCertificate.md)
    - [The split certificate](developer-notes/07c-splitCertificate.md#the-split-certificate): The split certificate · The bound's search · At a wall's face · Lanczos's vector first · Below the products' resolution, the counts' bracket stands · The lift's scale · The correction by the split · The carried split
  - [7d. Equalities and held directions by products](developer-notes/07d-heldDirections.md)
    - [Equalities and held directions by products](developer-notes/07d-heldDirections.md#equalities-and-held-directions-by-products): Equalities by products · The preconditioner held to the directions · Columns in the preconditioner · Lanczos's congruence held
  - [7e. The wall's complement and its span by products](developer-notes/07e-wallByProducts.md)
    - [The wall's complement and its span by products](developer-notes/07e-wallByProducts.md#the-walls-complement-and-its-span-by-products): The check on the wall's complement · The wall's span by products
  - [7f. Stiff columns held, and the code's organization](developer-notes/07f-stiffColumns.md)
    - [Stiff columns held, and the code's organization](developer-notes/07f-stiffColumns.md#stiff-columns-held-and-the-codes-organization): Stiff columns held · The stiff columns on a basis of their own · The set-up kept · The columns' complement · Held columns by the chunks · Cost · How the code is organized
- [8. Linear algebra pipelines](developer-notes/08-linearAlgebra.md)
  - The falls to the reference · The extended type's arithmetic · A factorization kept · Triangular solves · Singular values · The Cholesky factor and a QR factorization · An LBLᴴ factorization with its solve, built and reverted · The reference's Schur complements are kept Hermitian · The factors for the counts' certificate · The reference's elimination by the rows it reaches, with one division a column · Small factorizations in pure Julia, on every backend · Precision tiers · Two CPU routes, compared · What the nightly LAPACK job found · An install without Rust · How the code is organized
- 9. Performance, devices and reproducibility
  - [9a. Devices, workspaces, threads and the harnesses](developer-notes/09a-devices.md)
    - Ground rules
    - [Devices](developer-notes/09a-devices.md#devices): Arguments on another device · How it works
    - [Workspaces](developer-notes/09a-devices.md#workspaces)
    - [Threads](developer-notes/09a-devices.md#threads)
    - [The harnesses](developer-notes/09a-devices.md#the-harnesses)
  - [9b. The record](developer-notes/09b-record.md)
    - [The record](developer-notes/09b-record.md#the-record): Direct and iterative at scale · Block plans · A Lagrangian's slots on the block path · The border, the grouped path and `:auto` · The follow-ups of #20's review · #20's review, items 1, 4 and 5 · The plans' loose ends · The barrier model's loose ends · The review's loose ends in the core · `main`'s nightly run of 2026-12-12 · A session's first definite check, inferred in seconds again · The script that did not finish compiling · The bordered system and its counts · An install without Rust · The Davidson methods' defaults · The rules' norm estimate by Lanczos · Pairings per constraint · Mixed real and complex blocks · The refined bounds rounded up · Rules on mixed layouts · Phase-normalized pairs · The bordered system's row of a subnormal border · The refinement in BigFloat · Mixed chunks · Counts at an improper reduced parameter · Port values shared · J without copies · `ruleSchurLimit` on `ShiftInvertDavidson` · Retraction · The wall's span through a Lagrangian and the dual solve, its complement by equalities, the refined certificates · Balanced cores · The preconditioner held to the directions, and the wall's span by products · Retired: the package's own forms of the Hessian, the squared differences, and four functions that only tests called · The equality elimination throughout, the consolidation, and a solve's setup with its caller · The core's factorization
  - [9c. The record from the columns' basis on](developer-notes/09c-recordFromColumnsBasis.md)
    - [The record from the columns' basis on](developer-notes/09c-recordFromColumnsBasis.md#the-record-from-the-columns-basis-on): The columns' basis · What the extended tier found of it · What an independent review found of it · What a second review found of that · What a third review found · What a fourth review found · What a comparison of the codes found of those mends · What changes for existing code · Measured · A status for a solution left unsettled, and a count for the program's own matrix · What changes for existing code · Measured · Several columns refined together · What changes for existing code · Measured · Products in twice the precision that round once · What changes for existing code · Measured · The restructuring's removals · What changes for existing code · Measured · The core where its terms cancel · The measurement in pieces · The product in twice the precision in pieces · The product in twice the precision without its copies · The scale of a long chain · The three, checked together · The source in layers · Nothing computed twice · The interface completed, its first part · Columns alike in stiffness, taken by their distance · The structure at a shift: one value, one provider · What a setup answers, the split solve in its layer, one loop over the chunks, one assembly of the bordered matrix · The span's counts by inertia · Twice the working precision from MultiFloats, as a type of the package's own · The readings from below · The count where the diagonal is flat · The count's two matrices in order · The pack test by the fields' overlap · The direct methods' passes over the rows in runs · A family's structure as data · For a dual program: every family at once, and a method with an option replaced · The basis's remainders in runs · Triangular solves through the interface · Singular values through the interface · The Cholesky factor and a QR factorization through the interface · One way to build a quadratic · The split's bound by a search · One port product, and the kit's shared check · Equality groups skipped in the operations · The spectrum's bounds in one product and by chunks · The spectrum's bounds beside a border · A group's support in a retraction
  - [9d. Sums and devices, measured](developer-notes/09d-sumsAndDevices.md)
    - [From the ground up (2026-11-28)](developer-notes/09d-sumsAndDevices.md#from-the-ground-up-2026-11-28)
    - [Lazy sums in `evaluate`, `pair` and `hPair` (2026-11-23, built 2026-11-24)](developer-notes/09d-sumsAndDevices.md#lazy-sums-in-evaluate-pair-and-hpair-2026-11-23-built-2026-11-24): Built
    - [The lazy sums on CUDA (2026-11-25)](developer-notes/09d-sumsAndDevices.md#the-lazy-sums-on-cuda-2026-11-25): Built
    - [The GPU's cost model (2026-11-28)](developer-notes/09d-sumsAndDevices.md#the-gpus-cost-model-2026-11-28): What the review changed · What remains
    - [The test suites on a GPU (2026-12-11)](developer-notes/09d-sumsAndDevices.md#the-test-suites-on-a-gpu-2026-12-11)
    - [Timed on a GPU (2026-12-12)](developer-notes/09d-sumsAndDevices.md#timed-on-a-gpu-2026-12-12)
    - [The test suites' references, helpers and claims (2026-12-12)](developer-notes/09d-sumsAndDevices.md#the-test-suites-references-helpers-and-claims-2026-12-12)
    - [The round's code on a GPU (2026-12-16)](developer-notes/09d-sumsAndDevices.md#the-rounds-code-on-a-gpu-2026-12-16)
    - [Equalities on a device (2026-12-16)](developer-notes/09d-sumsAndDevices.md#equalities-on-a-device-2026-12-16)
    - [Host column sums (2026-12-16)](developer-notes/09d-sumsAndDevices.md#host-column-sums-2026-12-16): Built
    - [A derived quadratic keeps its couplings' plan (2026-12-22)](developer-notes/09d-sumsAndDevices.md#a-derived-quadratic-keeps-its-couplings-plan-2026-12-22)
    - [The session's tree on a device (2026-12-22)](developer-notes/09d-sumsAndDevices.md#the-sessions-tree-on-a-device-2026-12-22): The cost model · The times · The tests · The tests at the session's end
  - [9e. The merged solve and the counts, measured](developer-notes/09e-mergedSolve.md)
    - [The merged solve in the package (2026-12-30)](developer-notes/09e-mergedSolve.md#the-merged-solve-in-the-package-2026-12-30)
    - [The merged solve by its sizes (2026-12-31)](developer-notes/09e-mergedSolve.md#the-merged-solve-by-its-sizes-2026-12-31): Decided, and next
    - [The least eigenvalue by merged points (2026-12-31)](developer-notes/09e-mergedSolve.md#the-least-eigenvalue-by-merged-points-2026-12-31)
    - [The columns' complement in the package (2026-12-31)](developer-notes/09e-mergedSolve.md#the-columns-complement-in-the-package-2026-12-31)
    - [The held columns by the chunks (2027-01-01)](developer-notes/09e-mergedSolve.md#the-held-columns-by-the-chunks-2027-01-01)
    - [A count beside rule parts (2027-01-01)](developer-notes/09e-mergedSolve.md#a-count-beside-rule-parts-2027-01-01)
    - [What the accuracy mends of the bordered solve cost and hold (2027-01-02)](developer-notes/09e-mergedSolve.md#what-the-accuracy-mends-of-the-bordered-solve-cost-and-hold-2027-01-02)
  - [9f. Levers measured and not taken](developer-notes/09f-levers.md)
    - [Levers measured and not taken, and what is open](developer-notes/09f-levers.md#levers-measured-and-not-taken-and-what-is-open): Where to look hardest
- 10. The Lagrangian
  - [10a. Families, instances and stores](developer-notes/10a-families.md)
    - Instances and stores · How many instances and stores pay · The built-in structures · A family's structure as data · How the code is organized · Built · Decided while building and reviewing it · Postponed
  - [10b. The Hessian](developer-notes/10b-hessian.md)
    - [The Hessian (2026-11-24)](developer-notes/10b-hessian.md#the-hessian-2026-11-24): Retired · What it cost · The solve's setup is kept · The setup is the caller's · The check's start is the caller's too · By the Lagrangian's block plan · The Gram matrix of a wide factor · One Gram matrix a point · The solve's form cancels, and so does the plan's Schur form · The energy split · $\mathbf{g}'$ with fused multiply-adds · Neither a projection nor a fallback · `hessianTimes!` · The report · What the factor does not see · With the wall's span · The inputs limit any form · Measured
  - [10c. The Hessian by conjugate gradients](developer-notes/10c-hessianByProducts.md)
    - [The Hessian by conjugate gradients with quadrature bounds (2026-11-25)](developer-notes/10c-hessianByProducts.md#the-hessian-by-conjugate-gradients-with-quadrature-bounds-2026-11-25): Retired · The error is quadratic in the solves' errors · Gauss quadrature bounds the energies · The node: a lower bound on the preconditioned spectrum, certified by inertia · Without a preconditioner the node is a bound on $`\lambda_{\min}(\mathbf{A})`$ · The curvature test of `solve!` misfires on stiff problems · Two limits of finite precision, and what the report says about them · Measured at scale · Only the active columns are multiplied · Left open, and measured
  - [10d. The barrier model](developer-notes/10d-barrierModel.md)
    - [The barrier model (2026-11-30)](developer-notes/10d-barrierModel.md#the-barrier-model-2026-11-30): The decisions · What the Lagrangian gained · The model · The number of sources $K$ along a run, measured · The photonic toy with a barrier model · Maintenance at a stall: the refresh and the budget in place · A full model: its compaction, growth, and the alert · The pack test by the fields' overlap · Host and device · What it costs · Tests · The default loop, end to end · What the programs decided · The open questions, pinned · The truncation's allowance, measured and left as it is · Retired: the refresh, the cluster test and the budget's setter; the update's steps internal · Retired: the memory outside the sources' span · What changes for existing code
  - [10e. Products for a dual program, and equalities](developer-notes/10e-productsEqualities.md)
    - [Products for a dual program (2026-12-07)](developer-notes/10e-productsEqualities.md#products-for-a-dual-program-2026-12-07)
    - [Products for the full dual (2026-12-16)](developer-notes/10e-productsEqualities.md#products-for-the-full-dual-2026-12-16): Tests · Every family at once
    - Equalities: the program on $\mathcal{S}$ (2026-12-16): A slot · The moment, the identity and the derivatives stand · The certificates on $\mathcal{S}$ · The wall sources are kept on the directions · Retraction · Tests · Run-off: an identity left as a constraint · By products · On mixed layouts · What is not built
  - [10f. Lifted copies](developer-notes/10f-liftedCopies.md)
    - [Lifted copies (2026-12-16; complex data 2026-12-17)](developer-notes/10f-liftedCopies.md#lifted-copies-2026-12-16-complex-data-2026-12-17): The lift · The copies · The structure · The functions · The definitions · The identities · On complex vectors · The complex lift · Its identities · Tests · At the wall · A rule family's copies · What is left
- 11. Rule parts
  - [11a. What a rule provides, and the direct methods](developer-notes/11a-rules.md)
    - [What a rule provides](developer-notes/11a-rules.md#what-a-rule-provides)
    - [Rule terms in a quadratic](developer-notes/11a-rules.md#rule-terms-in-a-quadratic)
    - [A parameter of one's own (2026-11-29)](developer-notes/11a-rules.md#a-parameter-of-ones-own-2026-11-29)
    - [Closure: the structure the direct methods need](developer-notes/11a-rules.md#closure-the-structure-the-direct-methods-need)
    - [The direct methods: the elimination solve and the count](developer-notes/11a-rules.md#the-direct-methods-the-elimination-solve-and-the-count)
    - [Without a factorization: MINRES in the rule's place](developer-notes/11a-rules.md#without-a-factorization-minres-in-the-rules-place)
  - [11b. The minimum eigenvalue from products](developer-notes/11b-davidson.md)
    - [The minimum eigenvalue from products: the two-path Davidson method](developer-notes/11b-davidson.md#the-minimum-eigenvalue-from-products-the-two-path-davidson-method)
    - [The minimum eigenvalue by shift-and-invert Davidson (2026-11-28)](developer-notes/11b-davidson.md#the-minimum-eigenvalue-by-shift-and-invert-davidson-2026-11-28): The shift · The border · Started by the two-path method · Factored, and without rule parts · Measurements · The plan's decision · The group's call
    - [Certifying from products: the filtered certificate (retired 2026-12-27)](developer-notes/11b-davidson.md#certifying-from-products-the-filtered-certificate-retired-2026-12-27): Retired
    - [Defaults by structure (2026-12-13)](developer-notes/11b-davidson.md#defaults-by-structure-2026-12-13)
    - [The iterative methods and the Lagrangian](developer-notes/11b-davidson.md#the-iterative-methods-and-the-lagrangian)
  - [11c. The conformance kit and rules on mixed layouts](developer-notes/11c-mixedLayouts.md)
    - [Adding a rule: the conformance kit](developer-notes/11c-mixedLayouts.md#adding-a-rule-the-conformance-kit)
    - [Rules on mixed layouts (2026-12-14)](developer-notes/11c-mixedLayouts.md#rules-on-mixed-layouts-2026-12-14)
    - [Counts at an improper reduced parameter (2026-12-14)](developer-notes/11c-mixedLayouts.md#counts-at-an-improper-reduced-parameter-2026-12-14)
    - [Port values shared (2026-12-14)](developer-notes/11c-mixedLayouts.md#port-values-shared-2026-12-14)
  - [11d. Rules in a Lagrangian, and measurements](developer-notes/11d-lagrangian.md)
    - [J without copies (2026-12-15)](developer-notes/11d-lagrangian.md#j-without-copies-2026-12-15)
    - [The rule over variable fields (2026-12-17)](developer-notes/11d-lagrangian.md#the-rule-over-variable-fields-2026-12-17)
    - [A rule family and its lifted copies (2026-12-17)](developer-notes/11d-lagrangian.md#a-rule-family-and-its-lifted-copies-2026-12-17)
    - [Measurements](developer-notes/11d-lagrangian.md#measurements)
- [12. Planned: dense parts, lifting and the photonic Hessian](developer-notes/12-planned.md)
  - [Dense parts](developer-notes/12-planned.md#dense-parts)
  - [Lifting](developer-notes/12-planned.md#lifting)
  - [The photonic Hessian: what the experiments of 2026-11-18 found](developer-notes/12-planned.md#the-photonic-hessian-what-the-experiments-of-2026-11-18-found): Setting · Exact counts and solves: the augmented system · Sparsifying $`\mathbf{G}_{0}`$ and the boundary · Shift policies: do not over-tune the congruence · A congruence without factorization · Integral equations and three dimensions · Open
