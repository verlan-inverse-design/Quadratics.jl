# Quadratics

A Julia package: quadratics with diagonal, low-rank, pointwise and rule parts,
their solves and definiteness checks with certificates, and the Lagrangians of
quadratically constrained programs (QCQPs) and their duals. It grew out of the
subSetSum-playground repository
(verlan-inverse-design/subSetSum-playground), where subset sum is the model
problem and where its harnesses and experiments still live; it holds nothing
specific to subset sum. Ideas that work here are ported to
[dolphindes](https://github.com/physical-design-bounds/dolphindes) (Python) by
a grad student, so favour clear, documented code over clever code.

The interface is documented in the manual, whose front page is
`docs/manual.md` and whose chapters are a page each in `docs/manual/`; the
design, its reasons and its measurements in the developer notes, whose front
page is `docs/developer-notes.md` and whose chapters are one or several pages
each in `docs/developer-notes/`; the proofs that the definiteness
checks rest on in `docs/supportingMaterial.tex`. Read the developer notes
before changing any solver, and keep both documents in step with the code.

## Working agreements

- Never push to `main`. Work on a branch and open a pull request for Sean to
  review.
- Maximization convention throughout---maximize the primal and minimize the dual.
- Precision is the point. Every solver reports its certificates, not just a
  final value, and the Lagrangian reports the dual's: the dual value D(λ), the
  wall-source energy R, the point errors ‖e‖∞ and the gap term λᵀe. Tolerances
  are explicit parameters, never hard-coded.
- Julia comes from the cloud environment's setup script (juliaup, with
  `*.julialang.org` allowed). If `julia` is missing, say so instead of working
  around it. The package server redirects downloads to `storage.julialang.net`;
  while that host is blocked, `JULIA_PKG_SERVER=""` makes Pkg use the git
  registry.
- The faer bridge in `rust/` needs Rust's `cargo`; `Pkg.build()` compiles it
  (`deps/build.jl`), and it must be rebuilt after changes to `rust/`.
  Development work needs it: if `cargo` is missing, say so instead of working
  around it (`QUADRATICS_BUILD_FAER=true` makes the build fail without it).
  Users may install without Rust: the build then compiles nothing, as it does
  with `QUADRATICS_BUILD_FAER=false`, and the package runs on LAPACK
  (developer notes §8).
- Certificates to rounding (since 2026-11-23): a change may move results only
  within the precision of their element type. Every certificate (the dual
  value, R, ‖e‖∞, λᵀe, residuals, eigenvalue brackets, factorization errors)
  stays within a small multiple of its type's ε times its scale, and statuses
  and eigenvalue counts change only where the problem is within the method's
  resolution. Pure refactors stay bit for bit, which the bit-identity harness
  checks exactly; a change that moves results records the size of the moves in
  the developer notes (§9). The harness, the benchmarks and the experiments
  are in subSetSum-playground's `experiments/`, whose environment pins a
  version of this package: to measure a version under development, develop
  its checkout into that environment and compare with the pinned one (that
  directory's README says how).
- A new section of the manual or the notes goes in the page of its chapter,
  which is split at a heading when `docs/checkMath.jl` says that its math is
  over GitHub's budget (Style). A page is added, renamed or moved by its line
  in the front page's contents, and `julia docs/pages.jl` then writes the
  pages' navigation lines and, in the contents, each page's headings and
  lead-ins: run it after adding a page, a heading or a bold lead-in.
- Work not yet built is planned in one plan, `docs/plans/plan.md` and its
  pages (`docs/plans/plan/`), for this repository and subSetSum-playground
  (its items marked Q and P); once an item is built, its decisions move into
  the developer notes of its repository and the item leaves the plan.
- Generated code uses the repository's existing functions wherever possible
  (Sean, 2026-12-29). Before writing a function, look for the one that
  already does the job, in the module file's lists of the interface and of
  the lower-level names by file, and in `test/helpers.jl` for the tests, and
  call it or extend it rather than write a second.
- A serious effort goes into conforming to the repository's structural
  ideas, which the developer notes and the sections below set out
  (Structure, Conventions, Style): new code takes the place and the form
  that its kind already has here, and a change that needs another structure
  says so in its pull request.

## Structure

- Layout: `src/` (the module, `src/Quadratics.jl`), `test/`, `docs/`,
  `deps/build.jl` and `rust/` (the faer bridge), and the CI in
  `.github/workflows/ci.yml`.
- `experimental/` holds prototypes, each in a folder of its own with a README
  that says what it shows and what is open. The package does not load them and
  CI does not run their tests; one that goes into the package leaves the
  folder.
- The Lagrangian (`src/qcqp/`) builds on the quadratics, their solves and
  checks, and belongs with them.
- Nothing is exported. The module declares its interface with `@compat public`
  (Compat.jl; a no-op on Julia 1.10), and callers qualify names or import them:
  `import Quadratics as Quad`, `Quad.solve(q)`. Tests import what they use
  explicitly and reach internals as `Quadratics._name`.
- Every struct and abstract type is defined in `src/types/`, a file a layer,
  included in the order in which the types build on each other; every other
  file puts its core functions first and the helpers they share after them;
  every function definition declares its return type (abstract where an exact
  type would convert a value). The module file lists the public interface
  apart from the lower-level names, each group naming its file.
- Do not commit the package's `Manifest.toml`.

## Conventions

- "Moving up the hierarchy" means Lasserre-style lifting.
- Every type and operation supports GPU arrays: arrays are type parameters, and
  operations are broadcasts, reductions and matrix products, never scalar
  indexing. Tests run each operation on JLArrays with scalar indexing disabled.
  All arrays of a quadratic live on one device: an operation copies an
  argument on another device to the quadratic's, and parts on different
  devices meet on the GPU, with a warning either way (`src/linalg/device.jl`).
- Build on structure first (diagonal and low-rank parts), then run the remaining
  low-level CPU linear algebra through faer, called from Rust, wherever faer
  supports the element type. This includes pre-packaged routines
  (factorizations, solvers, eigendecompositions). faer is the default CPU
  backend where its library is built; `LapackBackend` (`setCPUBackend!`, or
  `QUADRATICS_CPU_BACKEND=lapack`) runs the same routines through Julia's
  LinearAlgebra, for comparing the full stack, and is the default of an
  install without Rust (developer notes §8). Keep the two in step: new
  routines go through the shared interface, for both.
- Keep a separate pure-Julia pipeline for the high-precision tiers, double-double
  (`Twice64`) and BigFloat, as an independent reference for testing. faer's own
  double-double (`fx128`) is broken in faer 0.24.4 (developer notes §8); do not
  route double-double through faer until that is fixed upstream.
- `Twice64` (`src/linalg/twice.jl`) is the package's own number:
  MultiFloats.jl's two-word arithmetic on finite numbers, word for word, with
  IEEE arithmetic's results where an infinity, a zero or a NaN is involved,
  as every element type has them. No other file names the supplier. The
  certified counts rest on its operations' rounding bounds (developer notes
  §8, "The extended type's arithmetic"): a change of supplier, or of its
  version, reads them again.
- Naming: camelCase for functions and variables; Greek letters where the notes
  use them (`β`, not `beta`); capitals for matrices and operators (`D`, not
  `d`); notation from the notes, e.g. `wₖ` for the wall sources and
  `yₖ = A_λ⁻¹wₖ` for their fields, the columns of `Y`. Residual vectors (point
  residuals, the errors of a solve) are errors, `e` and `E`; the scalar
  certificate of a solve or eigenpair keeps the name `residual`. Eigenvalue
  shifts are `σ` (`μ` is the wall-source magnitude), weights of sums are `α`,
  inertia is (i₊, i₋, i₀), and the direct methods' small set is S with its
  complement S̄.
- Blocks: K blocks with sizes nₖ and offsets oₖ, xₖ = x[oₖ+1 : oₖ+nₖ]; factor
  groups g with support supp(g) and parts U_g, β_g, C_g; pointwise couplings Ξ
  with values ξ (the letters e and E stay errors); the pointwise part
  P = D + Ξ and its factorization P − σ = T D_T Tᴴ (Bunch–Kaufman, with every
  2 × 2 pivot diagonalized, so D_T is real diagonal), whose coordinates
  z = Tᴴx are the factor basis.
- The Lagrangian (`src/qcqp/`): families f = 1, …, F, with representatives R_f
  (R_{f,i} for a family with m_f instances), compressed constraints Q_f
  (Q_{f,j} for a family with s_f stores), global multipliers λ_f and ν_f (laid
  out λ family by family and instance by instance, M = Σ_f m_f of them, then
  ν family by family and store by store, M_ν = Σ_f s_f of them: λ₁, …, λ_F,
  ν₁, …, ν_F with one of each), and n_f underlying constraints; N workspaces,
  the number of evaluation slots (`evalSlots`) set separately; wall sources
  as unit directions Ŵ with magnitudes μ, K active of at most K_max, and
  their fields Ŷ (K counts sources here, as in §1 of the developer notes;
  blocks are counted by `blockCount`). The vector an update writes is r, as
  for the free vectors r₁, …, r₄ of subSetSum-playground's
  `docs/subsetSum.tex`, and a compressed constraint's vector is r_Q. The
  point errors are E_f, n_f × (1 + K), with e_f = E_f·1: the discussion's
  point violations, named errors as residual vectors are here, by `errors!`.

## Style

- Lines are at most 80 characters, so that two files fit side by side.
- A statement that does not fit continues on the next lines in one of two ways.
  When its first line holds the first arguments after an opening bracket, the
  continuation lines align with them; when its first line ends with the opening
  bracket, the continuation lines are indented four spaces past the statement's
  start. A function signature that does not fit puts its return type on the
  last line, after the closing bracket.
- A comment that does not fit beside its code goes on its own line above it.
- Docstrings open with the signatures, then say what the function computes and
  returns in the notation of the developer notes, then its options and
  certificates; the reasons behind the design go in the developer notes, cited
  by section, rather than in the docstring.
- Inline math in the Markdown documents is `$…$`, written `` $`…`$ ``
  (GitHub's code form, which its Markdown leaves alone) where it holds an
  underscore after a brace or bracket (GitHub would pair it with another as
  emphasis), a `*` or a backslash before punctuation (`\,`, `\{`), and also
  inside single-star emphasis or where it ends in `)` right before a `)`; `<`
  and `>` are `\lt` and `\gt`, and an opening `$` follows a space or `(`, a
  closing one comes before no letter or digit, nor a backtick, nor the star or
  underscore that ends emphasis around the span, nor the end of a link's
  text; the code form stays on one line. A displayed formula is a fenced
  `math` block, except inside a list item, where GitHub shows the block as
  code as soon as the list holds inline math: there it is the code form in
  display style on a line of its own, `` $`\displaystyle …`$ ``.
  GitHub refuses a few macros (`\mathrm`, not `\operatorname`) and
  typesets 2000 units of math on a page, a formula costing 1 and 1 more for
  each `{` in it: a page over that budget is split at a heading.
  `docs/checkMath.jl` lists every formula GitHub would not typeset as written
  and every page over the budget.

## Tests

- `test/runtests.jl` runs the standard tier (`Pkg.test()`): the checks up
  the chain, which flag what goes wrong lower down it (the Lagrangian and
  its slots against dense references, the lifted and held programs, the
  barrier model's loop, the randomized campaigns and the manual), and one
  compact check of each contract that nothing above reaches (the interface
  and its refusals, the backends, a device, the high-precision types). The
  debugging tier, `QUADRATICS_DEBUGGING=true`, adds the fine-grained
  batteries below them, which pinpoint an error: the testsets marked
  `DEBUGGING &&` and the files of `DEBUGGING_FILES` (`test/runtests.jl`).
  A new battery goes in the debugging tier; a new check goes in the
  standard tier only where it checks a result up the chain that no standard
  testset reaches, or a contract that nothing above reaches, and then
  compactly. When a standard check fails, the debugging tier's files under
  it pinpoint the error.
- Both tiers run every battery twice, in Float64 on the CPU and in
  ComplexF64 on JLArrays with scalar indexing disabled, so that real and
  complex arithmetic, the host and a device each run once. Outside
  `src/linalg/` the package is one code path for both kinds of array; the
  backends' own routines are tested in every element type
  (`test/test_linalg.jl`, in the debugging tier), compact testsets run each
  operation once in Twice64 and BigFloat, and the batteries whose claims
  are about precision keep Twice64 on the CPU (`precisionTypes`).
- The tests run at a standard thread count, four: `test/runtests.jl` sets
  four BLAS threads (OpenBLAS's default count is the machine's, and the
  count can steer a solve's path, the plan's W8), and CI runs four Julia
  threads, which steer the scheduling of the threaded paths and not their
  values. Run them here with `--threads=4`, so that a figure that drifts
  means something.
- The extended tier, `QUADRATICS_EXTENDED=true`, runs the debugging tier's
  batteries in every element type on the CPU, and in Float64 and ComplexF64 on
  JLArrays, with the full precision grids and the conformance kit's checks of
  itself. CI runs it nightly, in the eight shards of `.github/shard.sh` (a
  job's limit is six hours), and the standard tier on a push or a pull
  request in the three of the same script, side by side: a new test file
  goes in a shard of each kind that runs it, or every job fails at the
  check of the shards. Before merging a change to how the code
  dispatches on element types or devices, run the files it touches in this
  tier.
- CI also runs the debugging tier nightly without Rust, so on LAPACK with no
  faer library: a testset that compares faer with LAPACK, or calls faer by
  name, loops over `CPU_BACKENDS` (`test/helpers.jl`), which holds faer only
  where its library is built; a claim that holds on faer alone asks
  `onFaer()`.
- `QUADRATICS_CUDA=true` adds CuArray to the backends, on a machine with an
  NVIDIA GPU, in whichever tier is run. CUDA.jl is not a test dependency, so
  those runs go through an environment that has it (the README says how), not
  `Pkg.test()`. Each backend names its array type, `B.array`: a check that a
  result stays on the device reads `B.name == "CPU" || x isa B.array`, never
  `x isa JLArray`, so that it holds on every device. `B.fuses` marks a backend
  whose kernels may fuse a multiply and an add (CuArray): an exact comparison
  with the host holds only where it is false, and allows that rounding where
  it is true (developer notes §9, the test suites on a GPU).
- Test time is compilation, one specialization per element type, device and
  structure: a battery costs by the combinations it runs on, hardly by its
  assertions. A new battery loops over `BACKENDS` and `B.eltypes` (or the
  other lists of `test/helpers.jl`), so that the tiers decide where it
  runs: a testset that names element types of its own compiles
  combinations nothing else shares.
- References are independent of the code under test: dense matrices, the
  pure-Julia pipeline in BigFloat or Twice64, and closed forms. The dense
  reference of a quadratic is `denseHomogeneous(q)` (`test/helpers.jl`):
  its homogeneous matrix built from the stored parts by loops, in BigFloat,
  every part included (offsets, couplings on rules' ports, rule terms), with
  the magnitudes of each entry's terms; `exactSystem`, `denseRuleA` and
  `denseLinear` are views of it. No battery's reference goes through
  `homogeneousMatrix`, `linearTerm` or another operation under test.
- A scalar that is or may be of a high-precision type (a battery's `T`) is
  compared with `within(x, y; rtol, atol)` (`test/helpers.jl`), never with
  `≈`, so that every type is asked what the test says (the `isapprox` of the
  double-double tier's first supplier passed two numbers whose high words
  agreed, whatever `rtol` asked; developer notes §9). Arrays compare norms
  and may use `≈`.
- `test/test_stress.jl` runs randomized campaigns (random quadratics with the
  hard features at once, the same on mixed real and complex quadratics with
  and without rules, subset-sum Lagrangians tuned to the wall, quadratics
  with rule parts)
  against the dense homogeneous matrix built from the stored parts by loops,
  in BigFloat (for a mixed quadratic the realified one built from its data,
  `denseMixed` in `test/mixedReference.jl`): a dozen instances of each in the
  standard and debugging tiers, hundreds in the extended one (on Julia 1.11
  and later: Julia 1.10 takes three times as long to compile them). A
  finding prints the seed
  that reproduces it (`stressProbe(seed, T; …)`); a new feature of a
  quadratic belongs in its generator (`stressQuadratic`, or
  `randomMixedData` with `hardMixedData` for mixed quadratics) and its
  reference (`denseHomogeneous`, or `denseMixed`).
- `test/test_manual.jl` runs every example of the manual, in order through its
  pages, so an example that stops running fails the tests; checks with
  `docs/checkMath.jl` that GitHub typesets the math of the manual, the
  developer notes and the plan as written and that each of their pages is
  within its budget; and checks with `docs/pages.jl` that their pages are in
  step with their front pages. The values the manual's comments quote are
  checked by hand when it changes, with
  `docs/checkManual.jl`, which prints each value beside its comment.
- The standard tier takes about 40 minutes on a desktop processor at four
  threads; in CI its four shards run side by side, 27 to 34 minutes of test
  files each (123 in all on Julia 1, January 2027); the debugging tier
  takes about 90 here, the old default tier, which had grown to nearly
  three hours in CI. All are mostly compilation (developer notes §9,
  "Compile time").
  On a pull request, a head that differs by documents alone (the Markdown
  and TeX files of `docs/` and of the root, and `experimental/`) from a
  head whose tests passed runs `test_manual.jl` alone in CI
  (`.github/documents.sh`; developer notes §9, "A push of documents
  alone").
  `test/helpers.jl` holds the helpers the test files share (the tiers and
  backends, random instances, tolerances, the dense references), and
  `test/runtests.jl` includes it before them. `runtests.jl` takes the files
  to run as arguments, each in a testset of its own:
  `Pkg.test(test_args = ["test_solve.jl"])`, or `julia --project=ENV
  test/runtests.jl test_solve.jl` from an environment with the test
  dependencies. A helper that one file uses stays in that file; one that
  another file needs moves to `helpers.jl`.
