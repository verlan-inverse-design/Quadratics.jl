# One solve fanned out, and the benchmarks on a machine with GPUs

Nothing is measured here yet. This is the brief of the study that is to fill this folder: W28 of the plan (`docs/plans/plan.md`, §5.11), handed on 2026-12-27 to a session of its own on a machine with one or more NVIDIA GPUs, by the session that is building the families' factored forms into the solve. The package does not load this folder, and CI does not run what is in it.

## The goal, in Sean's words

"We want to exploit any possible concurrency that we can. The medium term goal for photonics is a billion degrees of freedom, meaning variables in the lowish 10^10 frame, across a node of Blackwells -- we need to be able to saturate the available compute at scale. To a large extent this is already taken care of by the higher level multiplier hierarchy scheme, but having the ability to fan out a single solve is still highly desirable."

And on what counts: "the thing I really care about is relative scaling. A long fixed setup time doesn't really bother me if it means we can ultimately access larger system sizes."

This is an investigation. It measures, and it builds prototypes outside the package. It decides nothing in `src/`.

## Where to start

Two repositories: **Quadratics.jl** (the package) and **subSetSum-playground** (the model problem, the harnesses and every benchmark script, in its `experiments/`).

- Branch from Quadratics' `claude/epic-franklin-d2cv93` (head `208cce3` or later), not from `main`, until that branch is merged; then from `main`. It is `main` with #38 plus what this study needs and `main` does not have yet: this file, the fast form of the families' factored forms (`experimental/familyForms/fastForms.jl`, `measureFast.jl`, its README's *The fast form*) and the plan's §5.10 *At speed* and §5.11 (W28).
- The playground: `main` (its `claude/epic-franklin-d2cv93` has only harness tooling more).
- Read first, in this order: both `CLAUDE.md` files; Quadratics' `docs/plans/plan.md` §5.10 and §5.11; `experimental/familyForms/README.md` from *The fast form* on; the developer notes' §9 (performance, devices, reproducibility: the roofline, the GPU counts, what a GPU's fused multiply-adds do to bit-identity) and §3 with "The border" in §6 (blocks and the block plan); the playground's `experiments/README.md` (which script measures what, how results files are named, "A version of Quadratics under development").

## What must not be touched

Step 1 of "the form in the package" is landing on the branch above while you work, and steps 2 to 4 follow it. They change `src/solve/columnBasis.jl`, `src/solve/compression.jl`, the bordered system, `src/linalg/backends.jl`, `src/types.jl`, the developer notes' §6 and §9 and the plan's §5.10.

- No change under `src/`, `test/`, `docs/developer-notes.md`, `docs/manual.md` or `docs/plans/`. If something there looks wrong, write it down with a reproducer and tell Sean; do not fix it.
- Your work goes in new files only: this folder (whose README then says what it shows and what is open, as `experimental/` asks, with this brief kept below it or replaced by its answers), and new scripts in the playground's `experiments/` with their results in `experiments/results/`, named as the README there says (`<script>-<commit>.txt`).
- Never push to `main`. One branch a repository, a pull request for Sean when a part is ready. Do not commit a package `Manifest.toml`; CUDA.jl goes in an environment of its own on that machine, not in the committed ones (both READMEs say how).

## Part 1: what the code does today on that machine

Nothing here needs new code beyond drivers. It gives every later number its baseline, and it is useful by itself.

1. **The machine.** CPU model, cores, memory, each GPU's model and memory, driver and CUDA versions, Julia's version, BLAS and its thread count. Every result file starts with it.
2. **The device path runs.** Quadratics' tests with `QUADRATICS_CUDA=true` in the debugging tier, from an environment with CUDA.jl (README, "On a machine with an NVIDIA GPU"), at four Julia and four BLAS threads as the tests ask: at least `test_quadratic.jl`, `test_solve.jl`, `test_columnBasis.jl`, `test_blockedSolve.jl`, `test_lagrangian.jl` and `test_stress.jl`. Report what fails; a failure on a GPU that JLArrays does not show is a finding.
3. **The roofline.** The playground's `roofline.jl`, `gpuTimes.jl`, `gpuCounts.jl`, `benchmarks.jl` and `threads.jl` as they are, on the CPU (1, 4 and all threads) and on a CuArray, in Float64 and Float32: each operation against the memory traffic it cannot avoid, at $n = 10^{6}$, $10^{7}$ and as far as memory goes. The notes' §9 has the same tables from a desktop processor to hold them against.
4. **How a point grows.** `solve(q)` by the direct methods (`:auto` block path), by `ConjugateGradient`, and the experiment's `solveFast`, over three sweeps: rows $10^{3}$ to $10^{8}$ in one block, blocks 8 to 4096 in pairs and in a chain (the shapes of `measureFast.jl scaling`), and columns 24 to 4000 at fixed rows. For each: time, the share spent in products over the rows against the share in small dense algebra on the host (`blockScaling.jl`, `blockCrossovers.jl` and `profile.jl` show how the package is timed and profiled), and peak memory.

## Part 2: one solve fanned out

**What is known** (plan §5.11). In the fast form a point's work over the rows is products on columns that do not change from point to point: the weighted Gram matrix of the columns held, block by block, and a few products of those columns with vectors. Each block's part is independent of the others' and is all of the work that grows with the rows. The cores are small matrices, independent cluster by cluster, on the host. Blocks that no family joins have small systems of their own. What is serial today is the small system of one part, which is dense, and the setup. Twice the working precision is needed in two places only, and neither is a product over the rows at a point: what a column leaves outside the columns that cover it (formed once, in the setup), and small cores whose terms cancel.

**To find out**, each with numbers from that machine:

1. *The serial share.* Of a point in the package's direct solve and in the fast form, at sizes where the rows dominate: products over the rows, small dense algebra, everything else. What speedup does that allow on 8 devices, and what bounds it: the small system's order against the rows of a block.
2. *The unit that is fanned out.* A prototype in this folder that keeps each block's (or each part's) columns on a device, forms the point's weighted Gram matrix and products there, and brings only small matrices back. One GPU against the CPU's threads; several GPUs if the machine has them (one task a device), with strong scaling (one program over more devices) and weak scaling (rows a device fixed). Is the unit a block or a part? What crosses between host and device at each point, in bytes and in launches (the package counts both: `gpuCounts.jl`)?
3. *Precision on the device.* Float64 against Float32 throughput on that hardware. The Gram matrices a device returns against the host's, in $\varepsilon$ of their terms: the rule is certificates to rounding, a GPU may fuse a multiply and an add, and an exact comparison with the host holds only where it does not (notes §9, the test suites on a GPU). Whether anything a point needs has to be formed in twice the precision on a device, or whether the fast form's finding holds there too.
4. *The small system.* Its order $P$ (the columns of a part) against the rows: where dense $O(P^{3})$ on the host overtakes the products (today a chain of 64 blocks, one part of 237 columns, takes 4.9 ms a point, and 512 blocks in pairs, 256 parts of 15 columns each, 105 ms), what the block plan's order would save, whether its fronts and the parts' small systems fan out, and what a dense factorization on the device (CUSOLVER, Float64) does in its place.
5. *Memory at the target.* For $10^{9}$ to $10^{10}$ variables: what one device and one node can hold of dense columns in Float64 and Float32, and so which of the photonic program's families must never have their columns formed (diagonal, pointwise and rule families act without them: notes §10, §11 and §12). A table of budgets, not a design.
6. *The setup.* It is dense over the rows of a part and slow in the prototype (a chain of 64 blocks, 237 columns: 18 s). Its per-block Gram matrices are the same products as a point's; its products in twice the precision have a kernel for the host alone (`_addTwiceTimes!`, in three words since #38: do not reorder or simplify its operations). How does the setup grow, which of it can run on devices, and can it be made in parts (a dual solve rewrites about a quarter of its columns at every outer step)?
7. *Beside the hierarchy.* The multiplier hierarchy runs many programs side by side, which already fills devices. Measure both on the same hardware: $N$ programs with one device each against one program over $N$ devices. At what size does a single program need more than one device, and do the two ever ask for the same devices?

## What to hand back

- The scripts, their results files, and this README: what was measured, on what, what it shows, what is open. Tables with units; medians and worsts where a number varies; the machine sheet.
- A page for the plan's §5.11 in the README, under a heading of its own: for each of the seven questions the answer or "not settled, because". The session on the solve merges it into the plan.
- What the interfaces of steps 2 and 3 should look like from the device's side: what a point asks of a device and what comes back. Step 2 ("factors not formed": the bordered system takes the Gram matrix of columns that stay where they are) is the step that lets the package itself fan out, so say what would make that easy or hard.
- Report faithfully. A run that failed, a comparison that was skipped, a number from a busy machine: say so beside it.

## House rules that bite on this work

- Every type and operation supports GPU arrays: arrays are type parameters, operations are broadcasts, reductions and matrix products, never scalar indexing. Prototypes follow it too.
- Timings: four Julia and four BLAS threads unless the sweep is over threads; one process alone on the machine; say when it was not.
- Tolerances are explicit parameters. Exact references (dense, BigFloat) wherever a size allows.
- camelCase, Greek letters where the notes use them, 80 columns, nothing exported, a declared return type on every function.
