# One solve fanned out, and the code as it is on a machine with a GPU (W28)

**Status: measured, 2026-12-27 and 28.** A study, not a design: benchmarks of the code as it is at `774b9b5` (the refactoring branch then; `main` since its merge as #39 that night, with the same `src/` and `test/`) on one desktop with one GPU, a prototype of one point of the fast form fanned out over runs of rows (`fanOut.jl`, with its tests), and what both say for the plan's §5.10 and §5.11. Nothing under `src/`, `test/` or `docs/` was changed; what looked wrong there is under *Found on the way*, with a reproducer. The brief that this answers is kept at the end.

Read *In short*, then whichever of the sections it points to. Every number has its result file under `results/` (or the playground's `experiments/results/`), under the machine's sheet and the command that made it.

## In short

**The machine is one i9-12900K and one RTX 3090 Ti.** Nothing here is a measurement of several devices, or of a Blackwell; what is said of them is argued from these numbers and NVIDIA's published ones and marked as that.

1. **The package's device path runs.** All 27 test files pass with CuArrays in the debugging tier, 88 489 tests at `774b9b5`, and so do the files that the two branches built since have touched (to `22cf9d3` and `52754e0`): nothing fails on the GPU that JLArrays does not show. *Part 1*.

2. **How a point is asked of the rows is worth more than the hardware it is asked of.** The same solve, one block of $10^{7}$ rows and 24 columns, the machine alone:

   | | a point |
   |---|---|
   | the package's `solve`, host | 11.1 s (7.4 s by its neighbours' scaling: at this size the instance has it form its core twice) |
   | `solveFast`, one round, host | 2.3 s |
   | the package's `solve`, device | 442 ms |
   | the fast form in three stages, host's eight threads, rows in pieces that stay in the cache | 148 ms with one round, 93 ms with none |
   | the fast form in three stages, device | 54 ms with one round, 46 ms with none, 33 ms with its Gram matrix in Float32 |

   Fifty to a hundred times on the host and ten times on the device with the hardware unchanged. Three things give it: the basis across groups (the fast form itself, the plan's §5.10); a point asked as three sums over runs of rows with only small matrices between host and worker (22 launches and 7 transfers a point in place of 222 and 89, and nothing of the columns' size written); and, on the host, every stage taking its rows a piece at a time that stays in a core's cache, so that the columns are read from memory once a stage and not five times (2.2 times by itself). *The prototype*, *A point, by every way of solving it*, *Columns on the host*.

3. **Where the columns live decides the rest, and a toggle by size is built and measured.** Three rates: 890 GB/s within the device, 50 GB/s in the host's memory, 12.4 GB/s over the link. So the same point takes 46 ms with its columns on the device, 93 ms on the host's threads, and 333 ms with its columns streamed from page-locked host memory. `footprint(setup)` against `CUDA.free_memory()` decides before anything is moved; the vectors go first, then as many runs' columns as fit; a point's time with a share streamed is its time resident plus the bytes that cross over 12.4 GB/s, to 2% in every case measured; the point's bits do not depend on where its columns live. *Columns on the host*.

4. **In Float64 this card is no more than the host's eight cores** (500 Gflop/s each way on a Gram matrix; the card's Float32 is 17 000). So on a low-end card, in Float64: what does not fit belongs to the host's threads and not to the link (three to four times faster at few columns); the rows are best shared between the two even when everything fits (57 ms together at $10^{6}\times 96$ for 86 and 82 apart); and the device's own gains are the passes, which are memory, and Float32. On a Blackwell none of this holds as it stands: its Float64 is eighty times this card's.

5. **Float32 is for the Gram matrix, with the rounds in Float64; extended precision is for the cores, on the host.** Two rounds return all of 300 hard quadratics to Float64's rounding; that stage is 6 to 27 times faster on this card. With the Gram matrix in Float64 no round is needed at all (none of the 300 is off by more than $10^{-13}$ without one), which saves a pass over the columns. Nothing a point needs has to be formed in twice the precision on a device. *Question 3*, *Columns on the host*.

6. **What is serial is the cores, and they are slow because they are a prototype's.** The host's share of a fanned-out point is 1% at $10^{7}$ rows of 24 columns, and 92% at $10^{5}$ rows of 384 columns in one cluster, all of it the cluster's core formed and factored in twice the precision, at $16\ \text{ns}\cdot m_{c}^{3}$. The factorization alone is a third to a sixth of that, costs two to six times a plain LU in the same arithmetic, and its steps written as broadcasts of two words run 11 times faster on the host and 140 times on the device with the same bits; the dense small system is never the bound of a tall part. Until the cores are rewritten no fan-out pays for clusters of hundreds of columns on few rows. *Question 1*, *Question 4*.

7. **Passes that need not be made.** Several points' Gram matrices in one crossing of streamed columns (four points for the price of 1.6 in Float64, 1.2 in Float32, at 24 columns); and where the multipliers are constant on cells of rows, a point's Gram matrix from the cells' own, formed once, with no pass over the rows at all: 0.02 to 0.6 ms on the device for $10^{2}$ to $10^{5}$ cells where the pass takes 42 ms. This last is a lever for the coarse levels of the hierarchy and is measured as a kernel only. *Columns on the host*.

8. **The setup** costs 14 to 28 ns a row times the square of a part's columns, 70% to 93% of it what a covered column leaves in twice the precision, most of that one product. The prototype takes that product by Julia's generic method and not by the package's kernel, as this README said until 2026-12-28: by the kernel the setup is 1.3 to 2.7 times faster with two lines changed, and what is then left is its passes in two words. The kernel itself has a device form with the host's bits exactly, 6 to 17 times faster, and is threaded on the host with its bits unchanged, 1.9 to 4.3 times faster as the solve's session has since built it. *Question 6*.

9. **Memory at the target.** A node of eight B200 holds ten dense columns a row at $10^{10}$ variables in Float64 and one in ComplexF64, beside one solve's working vectors. Which families may have columns at all, and how the lifted copies' have to be held, is *Question 5*. There, by NVIDIA's figures, a point with its columns resident is twenty to two hundred times faster than with them on the host, where this machine has seven: what does not fit is the thing to design against.

10. **Many small parts are launches**, not rows: 256 parts of 400 rows take 165 ms a point on the device where the host takes 29 to 41. Their stages as one batched product are 57 to 80 times faster than a launch a part, which brings the device level with the host's eight threads in Float64 and 3.5 times ahead in Float32; the same holds for the hierarchy's many small programs on one device. *Question 4*, *Question 7*.

11. **How the code as it is grows** (Part 1). The direct solve is linear in the rows, 0.5 to 0.8 µs a row of 24 columns on the host and 40 to 45 ns on the device, with three to six times the quadratic held on the host and five to nine on the device, which is what ends the sweeps: $3\times 10^{7}$ rows on the host, $1.5\times 10^{7}$ on the card. It is quadratic in a group's columns, a third to a half of it the columns' basis, made again at every call, and linear in independent parts, 0.25 ms a part of 400 rows on the host and five to seven times that on the device, where a small part is launches. On a chain it grows with the cube of the length from 128 blocks, 9.9 s at 1 024 blocks of 200 rows on the host and 10.6 on the device. Conjugate gradients hold 21 to 48 times the quadratic on one block and hundreds to thousands of times on many stiff columns, and are not for those. On the host none of the package's passes over the rows is faster on four threads or twenty-four than on one. *Part 1*.

12. **Found on the way** (nothing fixed): on the host, from $2^{18}$ rows, the direct solve of the roofline's own instance loses digits (54 ε at $3\times 10^{5}$ rows, 350 ε at $10^{6}$) and its refinement then repairs them in BigFloat over all the rows, 17 s at $10^{6}$ rows and 282 s at $10^{7}$ where the device's solve of the same quadratic takes 1.3 and 8.3 ms and is right to 0.3 ε, on `main` too. The cause is one sum: the stiff column's measurement, which the offset cancels, taken by the host's inner product in sixteen partial sums over all the rows. The residual that calls for the refinement is fooled by the same sum, and so is `evaluate`, whose value on the host is off by a hundred times itself there. The same product 4 096 rows at a time is right to its last place, and with that one measurement in pieces (a method of the reproducer's own; nothing under `src/`) the package's solve is not refined and takes 31 ms at $10^{6}$ rows and 0.35 s at $10^{7}$. On a long chain two thirds to three quarters of the direct solve is one number, the factored part's scale, taken from all the eigenvalues of a matrix of the order of the chain's columns (49 s of a solve of 67 at 2 048 blocks, where forty steps of Lanczos give the same number in 0.36 s); the rest is dense where the chain's system is a band, and the fast form's setup grows with the cube of a chain too. In Float32 the direct methods' small set takes 42% of a graded diagonal's rows, cubic time and no bound; cuBLAS's Float64 product runs at half its rate for some shapes (384 by 384 columns, 96 by 97); its rank-k update is a hundred times slower than its product on tall thin columns; a solve that forms its core a second time does not say so in its result; and on a device a bordered system that is formed again is formed on the host from columns copied down, which makes the package's solve on the device four to five times slower in Float32 than in Float64 from $10^{6}$ rows. *Found on the way*.

13. **Three follow-ups**, asked by the session on the solve on 2026-12-28, are in folders of their own beside this one. `experimental/testTime/`: the largest test file's time is compilation (1 110 of 1 215 s here, inference 485 s and code generation 687 s), spread thin over the package's methods, and `-O0` takes two fifths off. `experimental/dualSolveClocks/`: at level zero a dual solve is its definite checks (74% to 84% of its seconds), and a check is some fifty of the wall's eigenvalue problems in Double64 (24% to 57% of a solve), of which a count solves its last one twice and which start three sweeps from done when Float64's eigenvectors turn the matrix first; at level two a solve is its solves of columns (35% to 60%); a held basis is 0.2% to 3%. `experimental/hostPasses/`: no line of the host's direct solve has more than a ninth of it, every pass on eight tasks would make it 1.6 to 2 times faster, and the arithmetic of L0's solve written as three passes takes a seventh of its time.

**Not settled**: several devices; the rates of a Blackwell node; the block plan's fronts; everything the prototype refuses (couplings, rules, equalities, the small set, the shift). *What is open* has what each would take.

## The machine

One desktop, `pugnax`, with **one** GPU. Every result file starts with this sheet as the run saw it (`machineSheet.jl` in the playground's `experiments/`):

```
CPU: 12th Gen Intel(R) Core(TM) i9-12900K; 24 logical processors: 2 cores at 5.2 GHz (logical 4-5,12-13),
     6 cores at 5.1 GHz (logical 0-3,6-11,14-15), 8 cores at 3.9 GHz (logical 16-23)
caches: L1d 640 KiB (16 instances), L2 14 MiB (10 instances), L3 30 MiB (1 instance); vector units: avx2, fma
memory: 61.3 GiB; governor powersave
GPU: NVIDIA GeForce RTX 3090 Ti, 24564 MiB (23.54 GiB to CUDA), driver 580.196.07, PCIe generation 4, 16 lanes, power limit 480 W
CUDA.jl 6.6.0: runtime 13.5.0, capability 8.6.0; cuBLAS 13.10.0, cuSOLVER 12.4.1, GPUArrays 12.4.0, JLArrays 0.5.0
Julia 1.13.5, -O2; BLAS libopenblas64_, 4 threads; Quadratics' CPU backend FaerBackend (faer, one thread)
```

What follows from it, for everything below:

- **One device.** Nothing here is a measurement of more than one GPU. Strong and weak scaling are measured on the host's threads, where the workers are real but share one memory, and as tasks on the one device, where the work is shared and only the orchestration is tested. What several devices would do is argued from those and from the stages' times on one device (question 2), and is marked as such.
- **A consumer card.** Its Float64 arithmetic is a small fraction of its Float32 (measured below: up to 34 times slower on a Gram matrix), where a data-centre card's is half. Every Float64 time of a product on this device is bound by that and would not be on a Blackwell; the passes, which are bound by memory traffic, are not affected. NVIDIA gives 2 880 TFLOPS in Float64 and 5 760 in Float32 for the 72 GPUs of a GB200 NVL72, 40 and 80 a GPU, and 576 TB/s of memory bandwidth, 8 a GPU ([nvidia.com/en-us/data-center/gb200-nvl72](https://www.nvidia.com/en-us/data-center/gb200-nvl72/)); this card does 0.2 to 0.56 Tflop/s in Float64 and 2 to 18.8 in Float32 on a Gram matrix, with 0.89 TB/s of memory traffic: an eightieth of that Float64, a quarter of that Float32 and a ninth of that memory. In Float64 it has the arithmetic of this host's eight performance cores, which reach 0.5 Tflop/s on the same product (*Columns on the host*).
- **A hybrid processor.** Eight performance cores with two threads each and eight efficiency cores. The timings ran pinned to the performance cores' sixteen logical processors (`taskset -c 0-15`). Part 1's ran at four Julia and four BLAS threads, as the house rules ask; the prototype's sets ran at eight Julia threads, since its workers on the host are threads (sixteen for the scaling sets, nine for `shared`), with four BLAS threads, and each file's sheet says what it had. "8 workers" are eight threads on those eight cores, placed by the scheduler, not pinned one to a core.
- **Alone on the machine.** The timing runs went one at a time through a queue, each under a cap on its memory (50 GB), and the sheet in each file says whether another Julia process was running when it started. Where a number is from a busy machine the text says so. The desktop's own programs (its shell, Dropbox, this session's client) ran throughout.

## Part 1: what the code does today on this machine

### The device path runs

Quadratics' tests with `QUADRATICS_CUDA=true` in the debugging tier, at four Julia and four BLAS threads, at `774b9b5` (`results/tests-cuda-774b9b5.txt`; three processes side by side, so their times are not timings):

| file | passed | of | time |
|---|---|---|---|
| `test_quadratic.jl` | 1 680 | 1 680 | 11 m 59 s |
| `test_solve.jl` | 7 282 | 7 282 | 35 m 45 s |
| `test_columnBasis.jl` | 23 470 | 23 470 | 56 m 27 s |
| `test_blockedSolve.jl` | 1 336 | 1 336 | 16 m 44 s |
| `test_lagrangian.jl` | 6 013 | 6 013 | 30 m 42 s |
| `test_stress.jl` | 62 | 62 | 19 m 41 s |

All 39 843 pass; nothing failed, errored or was broken. The other 21 files, run the same way that night (`results/tests-cuda-more-774b9b5.txt`):

| files | passed | of |
|---|---|---|
| `test_mixed.jl`, `test_mixedRules.jl`, `test_ruleFields.jl`, `test_ruleFamily.jl`, `test_equalities.jl`, `test_manual.jl` | 17 785 | 17 785 |
| `test_blocks.jl`, `test_barrierModel.jl`, `test_underlying.jl`, `test_rules.jl`, `test_conformance.jl`, `test_retract.jl`, `test_heldLagrangian.jl` | 10 325 | 10 325 |
| `test_pointwise.jl`, `test_linalg.jl`, `test_blockPlan.jl`, `test_lagrangianNeeds.jl`, `test_lifted.jl`, `test_ruleSolve.jl`, `test_ruleLagrangian.jl`, `test_ruleParameter.jl` | 20 536 | 20 536 |

So all 27 test files, 88 489 tests, pass in the debugging tier with CuArrays at `774b9b5`: there is no failure on the GPU that JLArrays does not show. The same holds on the two branches built since for the files they touch: `test_columnBasis.jl` on `claude/basis-by-distance`, 23 514 of 23 514 at `d60e6e5` and 23 550 of 23 550 at `22cf9d3` (`results/tests-cuda-d60e6e5.txt`, `tests-cuda-22cf9d3.txt`); and on `claude/epic-franklin-d2cv93` `test_solve.jl` and `test_quadratic.jl` at `e082eba` (the measurement in pieces), 7 292 of 7 292 and 1 680 of 1 680, and at `52754e0` (with the product in twice the precision in pieces and the proven bound) those two with `test_linalg.jl`, `test_blockedSolve.jl` and `test_mixed.jl`: 7 293, 1 680, 4 483, 1 342 and 1 556 tests, every one passing (`results/tests-cuda-e082eba.txt`, `tests-cuda-52754e0.txt`).

### How a point grows

`pointGrowth.jl` (new, in the playground's `experiments/`): `solve(q)` by the direct methods on the `:auto` block path with a reused workspace, with and without its status counts; `solve` by `ConjugateGradient`; and `solveFast` as it is and with one round and no estimate. For each, the least, the median and the worst of up to seven warm calls; the peak of the process's memory above what it held before the call (`VmHWM` after `clear_refs`), and of the device's pool; and where the time goes. The shares come from clocks on every entry point of the package's linear algebra (`callClocks.jl`: faer's kernels, BLAS's products, the factorizations), from `@timed` for the collector, and from a sampling profile for the rest, divided into passes over the rows (broadcasts and reductions), small dense algebra and everything else. Four Julia and four BLAS threads, the machine alone.

**Rows, one block of 24 columns, on the CPU** (`results/pointGrowth-7dfd53c-Q774b9b5-rows.txt` in the playground; ms, least / median / worst):

| rows | direct solve | conjugate gradients | `solveFast` | `solveFast`, one round, no estimate | the fast form's setup, s |
|---|---|---|---|---|---|
| $10^{3}$ | 0.82 / 0.84 / 1.40 | 3.23 / 3.42 / 25.4 | 0.67 / 0.68 / 0.99 | 0.59 / 0.62 / 0.69 | |
| $10^{4}$ | 3.97 / 4.09 / 18.5 | 21.9 / 22.1 / 22.5 | 2.76 / 2.87 / 6.42 | 1.93 / 2.00 / 2.09 | 0.09 |
| $10^{5}$ | 50.1 / 50.2 / 53.5 | 209 / 248 / 373 | 21.5 / 25.3 / 26.0 | 15.4 / 18.9 / 26.3 | 0.81 |
| $10^{6}$ | 568 / 717 / 754 | 3 535 / 3 617 / 3 629 | 320 / 339 / 469 | 163 / 166 / 202 | 12.2 |
| $3\times 10^{6}$ | 2 197 / 2 232 / 2 237 | 10 439 (one call) | 996 / 1 107 / 1 140 | 628 / 649 / 725 | 36.4 |
| $10^{7}$ | 11 083 (one call) | not run: 49 GiB | 3 877 / 3 893 / 3 937 | 2 297 / 2 362 / 2 434 | 104 |
| $3\times 10^{7}$ | 22 804 (one call) | not run: 159 GiB | 11 412 (one call) | 6 974 / 7 004 / 7 034 | 360 |
| $10^{8}$ | not run | not run | not run | not run | |

At $10^{8}$ rows the process was stopped by its memory cap (50 GB) while the instance itself was being made, 19.8 GB of quadratic: the largest size measured is $3\times 10^{7}$, where the direct solve's peak is 18 GB. Conjugate gradients were not run where their memory, by the growth of the two sizes before, would not fit.

| rows | direct solve: products | passes | small | collector | peak, × the quadratic | `solveFast`, one round: products | passes | small | collector | peak |
|---|---|---|---|---|---|---|---|---|---|---|
| $10^{4}$ | 36% | 42% | 8% | 9% | 6.0 | 29% | 42% | 14% | 12% | 1.7 |
| $10^{5}$ | 46% | 41% | 6% | 6% | 6.0 | 28% | 59% | 3% | 7% | 1.7 |
| $10^{6}$ | 43% | 39% | 6% | 12% | 5.0 | 36% | 58% | 0% | 4% | 1.7 |
| $3\times 10^{6}$ | 40% | 45% | 4% | 11% | 3.2 | 30% | 63% | 0% | 5% | 1.3 |
| $10^{7}$ | 38% | 50% | 3% | 8% | 3.0 | 26% | 64% | 0% | 9% | 1.5 |
| $3\times 10^{7}$ | 42% | 46% | 5% | 7% | 3.0 | 27% | 67% | 0% | 4% | 1.3 |

Conjugate gradients hold 21 to 34 times the quadratic at their peak (13.8 GB for a quadratic of 595 MB), `solveFast` with its rounds and estimate 1.6 to 3.4 times.

- **The direct solve is linear in the rows, at 0.5 to 0.8 µs a row of 24 columns, and from $10^{5}$ rows 82% to 88% of it is over the rows**: products through the backend and passes written as broadcasts, in nearly equal parts. Small dense algebra is 3% to 6%, the collector 6% to 12%.
- **Its memory is three to six times the quadratic.** That, and not time, is what ends the sweep on this machine.
- **$10^{7}$ rows stands out**: 11.1 s where the sizes on either side give 7.4 s, and 1 650 bytes allocated a row where $10^{6}$, $3\times 10^{6}$ and $3\times 10^{7}$ rows allocate 1 020. It is an event of this instance and not of the size: at $10^{7}$ rows its cluster's terms cancel past the fast form's threshold (`solveFast` forms that core in twice the precision there, and not at $3\times 10^{6}$), which is consistent with the package's compression forming its core in twice the precision there too (plan §5.10, the step that is built). Nothing in the result says so: `reformations`, which counts bordered systems formed again, is 0, and `details` is empty at every size (`deviceTests/logs/session-2026-12-27/logs/tenMillion.txt`).
- **The fast form is 2 to 5 times faster on the host** with one round, from $10^{4}$ rows, and its time is passes, not products: 58% to 67% from $10^{5}$ rows.

**Rows, one block of 24 columns, on the device** (`results/pointGrowth-39a37a6-Q774b9b5-rows-gpu.txt` in the playground: the package's `solve` on a `CuArray`; ms, least / median / worst):

| rows | direct solve | without its status counts | conjugate gradients | peak on the device, × the quadratic: direct | conjugate gradients |
|---|---|---|---|---|---|
| $10^{3}$ | 2.45 / 2.87 / 4.16 | 2.55 / 2.62 / 55.8 | 5.87 / 5.98 / 7.34 | 9.0 | 45 |
| $10^{4}$ | 2.78 / 3.00 / 3.90 | 2.48 / 2.63 / 3.04 | 8.22 / 8.37 / 9.43 | 7.9 | 43 |
| $10^{5}$ | 6.03 / 6.72 / 97.0 | 5.39 / 5.47 / 6.22 | 25.2 / 25.3 / 25.5 | 7.9 | 43 |
| $10^{6}$ | 43.4 / 43.8 / 44.0 | 38.1 / 38.2 / 53.8 | 208 / 209 / 209 | 7.9 | 43 |
| $3\times 10^{6}$ | 118 / 120 / 164 | 103 / 103 / 109 | not run: 25 GiB | 7.9 | |
| $10^{7}$ | 447 / 453 / 996 | 392 / 394 / 986 | not run: 83 GiB | 5.3 | |
| $3\times 10^{7}$ | not run: 31 GiB beyond the quadratic | | not run | | |

- **On the device the direct solve is 15 to 25 times its time on the host from $10^{6}$ rows**, linear at 40 to 45 ns a row of 24 columns; below $10^{5}$ rows it is 2.5 to 3 ms whatever the rows, which is its launches.
- **87% to 97% of it is in device calls**, which the profile does not divide; the host's small algebra is 3% from $10^{6}$ rows and the collector 2% to 13%. What the device calls are is counted in *The prototype*: 222 launches and 89 transfers a point.
- **It holds 5.3 to 9 times the quadratic on the device**, more than on the host, so the largest point of this shape that fits this card is about $1.5\times 10^{7}$ rows; conjugate gradients hold 43 times the quadratic and end at $10^{6}$ rows.

**Columns, one block of $10^{5}$ rows, on the CPU** (`results/pointGrowth-1d00c6c-Q774b9b5-columns.txt` in the playground; one group, families of three columns at a weight of $10^{8}$, a quarter of them in the span of earlier ones; ms, least / median / worst, or the one call that the ten seconds allowed):

| columns | direct solve | conjugate gradients | `solveFast` | `solveFast`, one round, no estimate | the fast form's setup, s |
|---|---|---|---|---|---|
| 24 | 57.5 / 64.0 / 99.0 | 225 / 365 / 388 | 21.7 / 24.9 / 46.1 | 15.2 / 15.4 / 28.6 | 1.61 |
| 48 | 189 / 207 / 224 | 795 / 889 / 910 | 56.9 / 64.3 / 68.3 | 30.3 / 34.0 / 41.6 | 4.75 |
| 96 | 499 / 505 / 550 | 2 380 / 2 471 / 2 472 | 136 / 139 / 238 | 99.0 / 99.4 / 100 | 16.9 |
| 192 | 1 834 / 1 912 / 2 026 | 7 037 / 7 053 / 7 068 | 374 / 378 / 385 | 296 / 299 / 303 | 65.6 |
| 384 | 6 944 / 6 961 / 6 977 | 23 869 | 1 501 / 1 519 / 1 528 | 1 422 / 1 423 / 1 438 | 285 |
| 768 | 25 779 | 89 516 | not made: its setup would take 19 minutes | | |
| 1 500 | 93 396 | not run: 341 s a call | not made | | |
| 3 000 | not run: 374 s a call | not run | not made | | |
| 4 000 | not run: 606 s a call | not run | not made | | |

(The script does not make a call that the size before foresees beyond 120 s, nor a setup beyond 600 s. The lines from 384 columns on ran beside checks of this session's own on the efficiency cores, one to four threads for some twenty minutes in all: their times are within what that costs, and are not the machine's alone.)

| columns | direct solve: products | passes | small | collector | peak, × the quadratic | `solveFast`, one round: products | passes | small | collector | peak |
|---|---|---|---|---|---|---|---|---|---|---|
| 24 | 40% | 46% | 5% | 9% | 6.3 | 29% | 59% | 3% | 8% | 1.7 |
| 96 | 42% | 51% | 3% | 4% | 6.5 | 21% | 47% | 20% | 10% | 2.2 |
| 192 | 40% | 50% | 2% | 9% | 4.3 | 20% | 28% | 39% | 12% | 4.8 |
| 384 | 42% | 53% | 1% | 4% | 3.6 | 11% | 12% | 65% | 13% | 4.3 |
| 768 | 44% | 52% | 2% | 2% | 5.0 | | | | | |
| 1 500 | 42% | 55% | 2% | 1% | 5.0 | | | | | |

- **The direct solve is quadratic in a group's columns, at 0.4 to 1.0 ns a row and squared column** (1.0 at 24 columns, 0.5 from 96 on), with products and passes in the same shares at every width. By the flops of a Gram matrix that is 2 to 5 Gflop/s, a tenth of what one thread's product does on these shapes (53 to 72: question 3): the solve does not form one product of the group's columns but goes through them many times. A profile by function says where (`deviceTests/logs/session-2026-12-27/logs/try-solve-checks.txt`; the shares are of one thread's samples, the other three being idle throughout): at 192 and 384 columns 51% and 54% of the solve is the columns' basis (`_foldedOnce` under `_madeBasis`), made at every call, and 42% and 45% of the solve is the remainders of the columns that it folds, formed in more than the working precision (`_remainders` under `_extended`); faer's product kernels are 26% and 32%, and the bordered solve itself (`_directSolves!`) 9% and 6%. At 24 columns the basis is a third of the solve and the bordered solve another.
- **Conjugate gradients take 3.4 to 4.8 times the direct solve and hold 23 to 27 times the quadratic**; their products double with the columns (40, 76, 148, 292, 580).
- **The fast form is 3.8 to 6.2 times faster at a point**, 0.08 to 0.26 ns a row and squared column, until its cores take over: small dense algebra is 3% of its point at 24 columns, 39% at 192 and 65% at 384 (question 1). Its setup is 18 to 28 ns a row and squared column here (question 6), so that at 768 columns it was not made.

**Columns, one block of $10^{5}$ rows, on the device** (`results/pointGrowth-1d00c6c-Q774b9b5-columns-gpu.txt`: the package's solves on a `CuArray`; ms, least / median / worst):

| columns | direct solve | without its status counts | conjugate gradients | the host's time over the device's | peak on the device, × the quadratic | the host's small algebra |
|---|---|---|---|---|---|---|
| 24 | 6.69 / 6.80 / 7.61 | 5.75 / 5.82 / 6.47 | 25.4 / 25.5 / 28.4 | 8.6 | 8.1 | 7% |
| 48 | 16.7 / 16.9 / 47.7 | 14.6 / 14.9 / 46.0 | 73.5 / 75.5 / 88.3 | 11 | 11.4 | 5% |
| 96 | 41.6 / 42.2 / 73.2 | 36.5 / 36.6 / 36.9 | 205 / 207 / 221 | 12 | 8.6 | 8% |
| 192 | 131 / 132 / 132 | 110 / 110 / 132 | 711 / 725 / 754 | 14 | 9.8 | 9% |
| 384 | 473 / 482 / 629 | 415 / 415 / 439 | 3 175 / 3 181 / 3 183 | 15 | 12.3 | 10% |
| 768 | 1 997 / 2 014 / 2 189 | 1 735 / 1 758 / 1 793 | not run: 25 GiB | 13 | 12.5 | 17% |
| 1 500 | 8 689 / 8 808 / 8 927 | 7 900 / 7 933 / 7 965 | not run: 50 GiB | 11 | 6.7 | 27% |
| 3 000 | 50 887 | 47 942 | not run | | 3.9 | 32% |
| 4 000 | 124 129 | 118 269 | not run | | 3.9 | 28% |

(The sheet of this file has another Julia process of this session's running, for the sweep's first minute. Its first three sizes, run again with the machine alone, are 6.46, 16.8 and 41.7 ms: `results/pointGrowth-33e5a88-Q774b9b5-columns-gpu-first3.txt`.)

- **On the device the direct solve is 9 to 15 times the host's speed at every width**, and quadratic in the columns up to 1 500 as on the host; beyond, the host's own share of it, small dense algebra of the columns' order, is a third.
- **It holds 8 to 12 times the quadratic on the device up to 768 columns**, 7.4 GB for a quadratic of 0.6 GB: wide groups end on this card at about 2 GB of columns as the package holds them.
- **Conjugate gradients hold 43 to 48 times the quadratic** there, 13 GB at 384 columns, and take 3.8 to 6.7 times the direct solve.

**Blocks in pairs, on the CPU** (`results/pointGrowth-1d00c6c-Q774b9b5-pairs.txt`: blocks of 200 rows, two to a part of 15 columns; the machine alone; ms, least / median / worst):

| blocks | rows | columns | direct solve | conjugate gradients | `solveFast` | `solveFast`, one round, no estimate | the fast form's setup, s |
|---|---|---|---|---|---|---|---|
| 8 | 1 600 | 60 | 1.29 / 1.31 / 1.96 | 14.2 / 16.4 / 39.0 | 1.17 / 1.21 / 1.29 | 1.05 / 1.06 / 1.10 | |
| 32 | 6 400 | 240 | 3.77 / 3.86 / 4.36 | 604 / 615 / 774 | 5.14 / 5.80 / 6.02 | 4.52 / 4.62 / 16.1 | 0.03 |
| 128 | 25 600 | 960 | 13.5 / 14.0 / 28.0 | 36 549 | 21.2 / 21.9 / 34.3 | 19.5 / 19.8 / 30.8 | 0.12 |
| 512 | 102 400 | 3 840 | 63.0 / 73.6 / 75.2 | not run: 37 minutes a call | 101 / 102 / 113 | 90.7 / 91.0 / 103 | 0.52 |
| 2 048 | 409 600 | 15 360 | 242 / 260 / 411 | not run | 404 / 417 / 418 | 356 / 369 / 386 | 2.03 |
| 4 096 | 819 200 | 30 720 | 512 / 601 / 643 | not run | 826 / 831 / 840 | 727 / 729 / 739 | 4.19 |

- **The direct solve is linear in the parts, 0.25 ms a part**, and holds 3.6 to 8.8 times the quadratic. A third of it is neither products, passes nor small algebra: 23% to 39% is the package's own lines between them, with products at 11% to 18%, passes at 15% to 22%, small dense algebra at 17% to 20% and the collector at 12% to 21%.
- **Conjugate gradients are not for many stiff columns**: their products are as many as 1.6 times the columns (100, 388 and 1 540), so their time grows with the square of the parts, 36.5 s at 128 blocks where the direct solve takes 13.5 ms, and they hold 136 to 1 376 times the quadratic (4.9 GB for one of 3.6 MB).
- **The fast form is 1.4 times slower than the direct solve from 128 blocks** (1.2 at 32), 0.18 ms a block, 67% to 72% of it the parts' small dense algebra: the cores, of which one part in five is formed in twice the precision (441 of 2 048). Its setup is 2 ms a part.

**Blocks in pairs, on the device** (`results/pointGrowth-33e5a88-Q774b9b5-pairs-gpu.txt`: the package's solves on a `CuArray`, the machine alone; ms, least / median / worst. This sweep and the chain's on the device ran without the shares, `--noprofile`: the first run of this one under the sampling profile stopped in its first solve, *Found on the way*, 11):

| blocks | direct solve | without its status counts | conjugate gradients | the device's time over the host's | ms a part | peak on the device, × the quadratic |
|---|---|---|---|---|---|---|
| 8 | 8.46 / 8.53 / 10.5 | 7.53 / 7.64 / 8.21 | 20.0 / 20.6 / 21.4 | 6.6 | 2.1 | 9.6 |
| 32 | 23.2 / 23.7 / 25.7 | 20.7 / 20.9 / 21.5 | 344 / 366 / 434 | 6.1 | 1.4 | 9.7 |
| 128 | 83.6 / 86.0 / 87.2 | 75.0 / 80.4 / 83.2 | 18 694 (one call) | 6.2 | 1.3 | 9.5 |
| 512 | 308 / 326 / 529 | 312 / 337 / 747 | not run: 17 minutes a call | 4.9 | 1.2 | 8.6 |
| 2 048 | 1 774 / 1 882 / 1 903 | 1 312 / 1 928 / 2 219 | not run | 7.3 | 1.7 | 6.3 |
| 4 096 | 3 568 / 4 068 / 4 178 | 3 411 / 3 552 / 3 781 | not run | 7.0 | 1.7 | 4.6 |

- **On the device many small parts are five to seven times slower than on the host**: 1.2 to 2.1 ms a part of two blocks of 200 rows, where the host takes 0.25. It is launches, a part at a time (*A point, by every way of solving it*: 8 704 requests for 256 parts), and what it needs is one batch a stage (question 4).
- **Conjugate gradients fare no better there**: 18.7 s at 128 blocks with 4.9 GB of the device held, 1 362 times the quadratic.

**Blocks in a chain, on the CPU** (`results/pointGrowth-33e5a88-Q774b9b5-chain.txt`: blocks of 200 rows, a family of three columns on each two neighbours and one more on every fourth link; the machine alone; ms, least / median / worst):

| blocks | rows | columns | direct solve | conjugate gradients | `solveFast` | `solveFast`, one round, no estimate | the fast form's setup, s |
|---|---|---|---|---|---|---|---|
| 8 | 1 600 | 27 | 0.61 / 0.63 / 1.20 | 3.48 / 3.56 / 23.6 | 0.68 / 0.70 / 1.07 | 0.59 / 0.61 / 0.67 | 0.46 |
| 16 | 3 200 | 57 | 1.27 / 1.65 / 1.77 | 16.6 / 20.5 / 26.8 | 1.34 / 1.36 / 1.54 | 1.12 / 1.15 / 1.25 | 0.17 |
| 32 | 6 400 | 117 | 2.80 / 2.83 / 15.3 | 110 / 112 / 124 | 2.69 / 2.75 / 2.91 | 2.20 / 2.24 / 2.34 | 1.19 |
| 64 | 12 800 | 237 | 7.45 / 7.57 / 23.6 | 722 / 842 / 943 | 5.66 / 5.89 / 16.1 | 4.60 / 4.66 / 4.76 | 9.62 |
| 128 | 25 600 | 477 | 26.4 / 35.3 / 36.7 | 6 144 / 6 155 / 6 166 | 12.4 / 12.5 / 26.0 | 10.0 / 10.2 / 21.5 | 88.9 |
| 256 | 51 200 | 957 | 186 / 194 / 208 | 75 016 (one call) | not made: its setup would take 12 minutes | | |
| 512 | 102 400 | 1 917 | 1 470 / 1 481 / 1 483 | not run: 15 minutes a call | not made | | |
| 1 024 | 204 800 | 3 837 | 9 857 / 9 904 / 9 950 | not run | not made | | |
| 2 048 | 409 600 | 7 677 | 67 378 (one call) | not run | not made | | |
| 4 096 | 819 200 | 15 357 | not run: 9 minutes a call | not run | not made | | |

(The first setup, 0.46 s at 8 blocks, compiles what a chain needs beyond the single block that the script warms up with; `measureFanOut.jl setup` has it at 0.026 s.)

| blocks | direct solve: products | passes | small | collector | elsewhere | peak, × the quadratic | `solveFast`, one round: small | peak |
|---|---|---|---|---|---|---|---|---|
| 8 | 11% | 23% | 23% | 10% | 33% | 11.3 | 70% | 5.9 |
| 32 | 11% | 23% | 35% | 7% | 23% | 6.0 | 67% | 3.2 |
| 64 | 9% | 21% | 45% | 9% | 16% | 9.1 | 65% | 4.1 |
| 128 | 6% | 18% | 58% | 7% | 11% | 15.6 | 64% | 5.5 |
| 256 | 2% | 10% | 80% | 3% | 5% | 27.8 | | |
| 512 | 1% | 5% | 87% | 6% | 2% | 33.6 | | |
| 1 024 | 0% | 4% | 91% | 4% | 1% | 43.4 | | |
| 2 048 | 0% | 3% | 96% | 1% | 0% | 46.3 | | |

- **The direct solve of a chain grows with the cube of its length from 128 blocks**: a doubling multiplies it by 2.1 to 2.7 up to 64 blocks (0.08 ms a block) and by 6.7 to 7.9 from 128 on, 0.15 to 0.24 ns for every cubed column of the whole chain, to 9.9 s at 1 024 blocks and 67 s at 2 048. `:auto` takes the chain as one chunk with no group in its border at every length, the core's rank is all of the chain's columns, and small dense algebra of that order is 80% of the solve at 256 blocks and 96% at 2 048, with a peak of 28 to 46 times the quadratic. Most of that algebra is one call: at 512, 1 024 and 2 048 blocks 67%, 68% and 74% of the solve is `_factoredScale`, which takes the largest eigenvalue of a matrix of the order of all the chain's columns from all of its eigenvalues (37% at 128 blocks; *Found on the way*, 12, with its reproducer). By a profile (`deviceTests/logs/session-2026-12-27/logs/try-chain-checks.txt`) the inertia's count is 6% to 8% of the solve and faer's product kernels 10% to 12%.
- **A chain's small system is a band, and the package does not use it.** A family joins two neighbours, so a column meets only the columns of its own link and of the links beside it (the Gram matrix of all the chain's columns has a half-band of 8 at every length): the pattern of question 4's table, where a banded factorization of order 4 000 takes half a millisecond and the dense one 183 ms. What that table foresaw from the fast form's point, that the dense system overtakes everything else in a chain from some 250 blocks, is here in the package's own solve, sooner and larger: at 1 024 blocks the rest of the solve, if it stayed at the 0.08 ms a block of the short chains, would be 0.08 s of the 9.9.
- **Conjugate gradients are no better on a chain than in pairs**: 1.6 products a column again and each dearer with the length, 75 s at 256 blocks, with 86 to 1 807 times the quadratic held.
- **The fast form's point is linear in the chain, 0.07 to 0.08 ms a block** up to 128 blocks, two thirds of it small dense algebra (its cores, 2 to 11 of them in twice the precision); it is 2.6 times faster than the direct solve at 128 blocks, to $2\times 10^{-16}$ of its solution.
- **But its setup grows with the cube of the chain too**: 0.17, 1.19, 9.62 and 88.9 s at 16 to 128 blocks, 13 to 16 ns for every row of the chain times the square of all its columns, the rate of one block of as many rows and columns (question 6). At 128 blocks a setup is 8 900 points, and at 256 it was not made (12 minutes foreseen; 2 048 blocks would be four days). The chain is one part with all its columns on one basis (480 at 128 blocks), and the setup's time is that of taking every column against all the others over all the rows, whether they share a block or not. For the fast form to reach long chains its setup has to take a column against its neighbours' columns only: by the same rate that is 400 rows and some 15 columns a link, about a millisecond a link.

**Blocks in a chain, on the device** (`results/pointGrowth-33e5a88-Q774b9b5-chain-gpu.txt`; ms, least / median / worst):

| blocks | direct solve | without its status counts | conjugate gradients | the device's time over the host's | peak on the device, × the quadratic |
|---|---|---|---|---|---|
| 8 | 4.62 / 4.77 / 6.08 | 4.07 / 4.13 / 4.28 | 8.85 / 9.10 / 11.0 | 7.6 | 4.8 |
| 16 | 9.12 / 9.26 / 10.2 | 7.91 / 7.97 / 8.00 | 19.5 / 19.9 / 21.3 | 7.2 | 4.7 |
| 32 | 18.4 / 18.7 / 18.8 | 16.0 / 16.1 / 16.2 | 59.2 / 59.3 / 59.7 | 6.6 | 4.8 |
| 64 | 39.6 / 40.0 / 40.3 | 34.0 / 34.2 / 34.6 | 282 / 283 / 389 | 5.3 | 5.1 |
| 128 | 91.6 / 92.8 / 94.3 | 78.9 / 80.4 / 82.2 | 2 054 / 2 071 / 2 112 | 3.5 | 5.3 |
| 256 | 305 / 385 / 434 | 281 / 283 / 520 | 15 157 (one call) | 1.6 | 5.9 |
| 512 | 1 786 / 1 838 / 1 987 | 1 614 / 1 653 / 1 671 | not run: 2 minutes a call | 1.2 | 6.7 |
| 1 024 | 10 646 (one call) | 9 655 / 9 667 / 9 679 | not run | 1.08 | 6.3 |
| 2 048 | 68 327 (one call) | 63 147 (one call) | not run | 1.01 | 8.3 |
| 4 096 | not run: 9 minutes a call | | not run | | |

- **Short chains are launches on the device, 0.57 to 0.62 ms a block** up to 64 blocks, five to eight times the host's time; **long chains are the host's dense algebra on either side**, 10.6 and 68.3 s at 1 024 and 2 048 blocks for the host's 9.9 and 67.4, with 0.9 and 3.2 GB of the host's memory held. Nothing of a long chain's solve is the device's to speed up as the package solves it.
- **Conjugate gradients are 2 to 5 times faster on the device from 32 blocks** (15 s for the host's 75 at 256 blocks) and hold 8.4 GB of it there, 1 953 times the quadratic.
- **The package's device solve of many small blocks has two levels of time, by the state of the device's pool**: it allocates its device arrays at every call, and where the pool has been given back to the driver a call of the chain of 64 blocks takes 55 ms at the median on four threads and 73 on eight, where it takes 40 in this sweep and 43 to 44 in that check with the pool as the calls before left it (*A point, by every way of solving it*, below, where two sets disagreed by that factor). A point that is launches should allocate nothing on the device.

### The roofline

`deviceRoofline.jl` (new, in the playground's `experiments/`) runs the rows of the playground's `roofline.jl`, its primitives and its operations on L0, on L0 with a graded diagonal and on L1pairs, on the CPU or on a `CuArray`, in Float64 or Float32, at several sizes in one process. Each row is set against the time that its compulsory memory traffic takes at the bandwidth measured where it runs: the larger of a copy's and a triad's, on the CPU one thread's, as `roofline.jl` has it, with all the threads' beside it. A time is the best of up to nine warm calls within ten seconds. The files are `results/deviceRoofline-<commit>-Q774b9b5-<where>.txt` in the playground, one a backend, type, κ and thread count.

**The bandwidths** (GB/s; the host's on its performance cores):

| | copy | triad | a sum's read |
|---|---|---|---|
| the host, one thread | 46.0 to 46.5 | 27.6 to 27.8 | 22.8 to 23.3 |
| the host, four threads at once | 52.2 to 52.6 | 50.9 to 51.1 | 49.4 to 49.8 |
| the host, 24 threads at once | 48.1 to 48.2 | 50.2 to 50.5 | 58.1 to 59.7 |
| the device | 873 to 900 | 896 to 917 | 903 to 928 |

The device's memory carries eighteen times what the host's does, and the host's is full at four threads (the sixteen threads more add nothing to a copy or a triad): a pass over the rows has at most a factor of 1.1 (a copy) to 2.6 (a read) to gain from threads here, and a factor of 18 from the device.

**The primitives at $10^{7}$ rows** (ms, and the share of the roofline that the time is; `results/deviceRoofline-*-cpu-Float64-kappa1-t{1,4,24}.txt`, `-gpu-Float64-kappa1.txt`, and the two of Float32 at κ = 0.25; the host's Float64 columns with the machine alone):

| | host, 1 thread | 4 threads | 24 threads | device | host, Float32, 4 threads | device, Float32 |
|---|---|---|---|---|---|---|
| `innerProduct(x, y)` | 5.11 (67%) | 5.15 (67%) | 5.11 (68%) | 0.191 (92%) | 2.52 (68%) | 0.104 (85%) |
| `dot(x, y)`, BLAS | 5.02 (69%) | 2.94 (118%) | 2.61 (132%) | 0.189 (93%) | 2.44 (71%) | 0.100 (88%) |
| `multiply(U3', V4)`, $3\times n$ by $n\times 4$ | 22.0 (55%) | 22.0 (55%) | 21.7 (56%) | 1.85 (33%) | 16.6 (36%) | 0.753 (41%) |
| `multiply!(out, U3, W, 1, 1)`, $n\times 3$ by $3\times 4$ | 23.5 (81%) | 23.5 (81%) | 23.5 (81%) | 1.56 (62%) | 12.1 (78%) | 0.682 (71%) |
| `_sumOf(d\|x\|²)` | 5.55 (62%) | 5.51 (63%) | 5.53 (62%) | 0.193 (91%) | 2.77 (62%) | 0.105 (84%) |
| `_sumOf(d\|Y\|²)`, 4 columns | 21.5 (40%) | 21.4 (40%) | 21.4 (40%) | 0.694 (63%) | 10.6 (41%) | 0.361 (61%) |
| `out .= d .* V`, 4 columns | 33.7 (46%) | 33.9 (46%) | 33.6 (46%) | 1.06 (75%) | 16.4 (47%) | 0.531 (74%) |
| `multiply(U3', V16)`, $3\times n$ by $n\times 16$ | 56.3 (58%) | 56.3 (59%) | 56.2 (58%) | 37.3 (4%) | 41.7 (39%) | 1.43 (58%) |

- **On the host every primitive but BLAS's `dot` takes the same time on one thread, four and twenty-four** (5.02, 2.94 and 2.61 ms for `dot`; the one-row product `multiply(U1', x)`, 5.15 ms at four threads, is 6.97 at twenty-four). The package's passes are broadcasts and faer's products run on one thread by design, at 40% to 81% of what one thread's stream carries; and all the threads' stream is no more than 1.1 to 2.6 times one thread's. So on this host threads have little to give a pass over the rows as the passes are written. What gives is reading the rows fewer times (*Columns on the host*: pieces that stay in a core's cache).
- **On the device a single pass runs at the roofline from $10^{7}$ rows** (91% to 96%, and 99% to 104% at $10^{8}$; half of it at $10^{6}$ rows, which is the launch), passes over four columns at 63% to 76%, and thin products at 33% to 63%: twenty-seven times the host on a single pass and twelve to thirty-two on the others, but for the one below.
- **cuBLAS's Float64 product of a $3\times n$ by an $n\times 16$ runs at 4% of its roofline**: 37 ms at $10^{7}$ rows where Float32 takes 1.4 ms, 26 Gflop/s. It is the worst of the thin shapes (*Found on the way*, 3).

**The operations on L0** at κ = 1, Float64 (ms; the host at four threads):

| | host, $10^{6}$ rows | host, $10^{7}$ | device, $10^{6}$ | device, $10^{7}$ | device, $10^{8}$ |
|---|---|---|---|---|---|
| `applyA!`, a vector | 1.09 | 19.7 | 0.099 | 0.732 | 10.5 |
| `evaluate` | 0.849 | 15.7 | 0.121 | 0.585 | 5.10 |
| `applyA!`, four columns | 6.58 | 82.9 | 0.321 | 2.71 | 26.3 |
| `pair`, four fields | 4.67 | 61.0 | 0.386 | 2.01 | 19.0 |
| `solve(q)`, direct, a reused workspace | 16 994 | 281 539 | 1.34 | 8.33 | 101 |
| the same without its status counts | 16 980 | 285 753 | 1.05 | 6.40 | 77.3 |
| `solve(q, W)`, four sources | 35.2 | 485 | 2.02 | 14.4 | 455 |
| `solve(q)`, conjugate gradients | 83.6 | 1 677 | 4.98 | 30.0 | out of memory |
| `definiteCheck`, `InertiaCount` | 6.05 | 86.0 | 0.616 | 3.38 | 37.5 |
| `definiteCheck`, `DirectEigen` | 182 | 2 374 | 16.1 | 133 | 1 314 |

(The host's column at $10^{6}$ rows is from a run with the machine alone, `…-33e5a88-…-t4.txt`. Its column at $10^{7}$ rows ran beside another process of this session's, a check on the efficiency cores and a run that had been stopped and had not gone, with 15 GiB of memory free: its sheet says so, and its times are not the machine's alone. It was not run again, at 43 minutes; the same run's $10^{6}$ rows are within 4% of the quiet ones in every line (17 018 ms for 16 994, 86.8 for 83.6, 187 for 182), and its primitives at $10^{7}$ rows within 1% of the quiet ones above. At twenty-four threads, $10^{6}$ rows, every line is the four threads' but the direct solve, 13 585 ms. At $10^{8}$ rows the host ran the primitives only, which keep their shares, 39% to 83%: its solve would be most of an hour a call. The device's `solve(q, W)` at $10^{8}$ rows is 32 times its time at $10^{7}$ and not ten; I did not look into it.)

- **On the device every operation at $10^{7}$ rows is 18 to 56 times faster than on the host**: 27 for a product with $\mathbf{A}$, 34 for a solve for four sources, 25 for the inertia's count, 18 for `DirectEigen`, 56 for conjugate gradients.
- **The host's direct solve of this instance is not a solve's time but its refinement's**: 17 s at $10^{6}$ rows and 282 s at $10^{7}$, where the device takes 1.3 and 8.3 ms (and 10.5 s and 134 s with a graded diagonal, below, which I did not take apart). One sum is the cause (*Found on the way*, 10). With weights of ten bits (κ = 0.25), where that sum is exact, the host's solve takes 26.1 ms at $10^{6}$ rows, 19 times the device's 1.35.
- **On the device the direct solve is 20 to 30 passes' worth of traffic** (3% to 5% of its roofline), 0.83 to 1.0 ns a row; a quarter less without the status counts; the inertia's count is 8 passes' worth.
- **`DirectEigen` is the host's on either side**: on L0 with a graded diagonal it takes 320 ms at $10^{6}$ rows and 144 s at $10^{7}$ on the device, and 445 ms and 148 s on the host.

**The other instances and Float32** (the same files, and `-kappa0.25`):

| `solve(q)`, direct, ms | host, $10^{6}$ | host, $10^{7}$ | device, $10^{6}$ | device, $10^{7}$ | device, $10^{8}$ |
|---|---|---|---|---|---|
| L0, graded diagonal, κ = 1 | 10 463 | 133 620 | 1.34 | 8.34 | |
| L1pairs, κ = 1 | 44.8 | 67 947 | 2.13 | 14.9 | |
| L0, κ = 0.25 | 26.1 | | 1.35 | 8.34 | 101 |
| L1pairs, κ = 0.25 | 46.1 | | 2.13 | 14.9 | |
| L0, κ = 0.25, Float32 | 9.60 | | 1.05 | 325 | 54.9 |
| L1pairs, κ = 0.25, Float32 | 77.9 | | 1.38 | 323 | |

- **The host's direct solve of the paired instance at $10^{7}$ coordinates is its refinement too** (68 s where $10^{6}$ take 45 ms): checked by itself it is 71 s and 75 GB of allocations, refined, where its plain solve takes 0.74 s with a residual of 62 ε, and at $4\times 10^{6}$ coordinates it is 0.29 s and not refined (*Found on the way*, 10).
- **In Float32 on the device the direct solve is 1.0 ms at $10^{6}$ rows and 55 ms at $10^{8}$, and 325 ms at $10^{7}$**, on both instances: there a count's certificate is left open and the bordered system is formed again on the host from columns copied down, twice a solve (*Found on the way*, 6). On the host the Float32 solve of the paired instance is slower than the Float64 one (78 ms for 46). With a graded diagonal the direct methods were not run in Float32: their small set would have 42% of the rows (*Found on the way*, 1).
- **`DirectEigen` in Float32 at $10^{7}$ rows takes 100 s on the device** (9.8 s on the paired instance), and at $10^{8}$ rows it was stopped by hand after 23 minutes; the rows after it in that file were not run.
- **Conjugate gradients on the paired instance** take 39.9 and 704 ms on the device and 138 and 2 978 ms on the host (the second from the run beside another process): hundreds of products, at 0% of a roofline that counts one.

### The playground's scripts as they are

`roofline.jl`, `gpuTimes.jl`, `gpuCounts.jl`, `benchmarks.jl` and `threads.jl` of the playground's `main` (`d3fcab8`), unchanged, on Quadratics `774b9b5`, each alone on the machine but `gpuCounts.jl`, whose numbers are counts. Their files are `<script>[-<phase>]-d3fcab8-Q774b9b5.txt` in the playground's results. (The sheet at the head of each is printed by a process of its own before the script and says OpenBLAS's default of twelve threads; the scripts ran with `OPENBLAS_NUM_THREADS=4`, as the command under the sheet says.)

- **`roofline.jl`** at $10^{6}$ rows, on one thread as it runs: its rows are `deviceRoofline.jl`'s host rows (the L0 solve 14.9 s, the solve for four sources 35.1 ms, the inertia's count 6.02 ms, `DirectEigen` 182 ms). It was run at $10^{6}$ rows only: at $10^{7}$ its L0 solve is 282 s a call and at $10^{8}$ most of an hour (*Found on the way*, 10), which `deviceRoofline.jl`'s `--rows` lets a run leave out.
- **`gpuTimes.jl`**, its six phases (`plain`, `checks`, `held`, `slot`, `rules`, `new`), the CPU beside the device at the sizes it has. On L0 at $10^{6}$ rows: `solve(q)` 17 091 ms on the CPU and 1.40 ms on the device; for four sources 35.5 and 2.13; the inertia's count 6.14 and 0.69; `DirectEigen` 184 and 15.0; conjugate gradients 93.1 and 5.27; `PreconditionedLanczos` 222 and 21.6. On its small shapes ($n = 1\,000$) the device is ten times slower than the CPU, which is launches.
- **`gpuCounts.jl`** (launches and transfers by operation, on JLArrays): `solve(q)` on L0 67 launches and 18 transfers to the host, 53 and 15 without its status counts; the inertia's count 29 and 11.
- **`benchmarks.jl`**: 483 lines over L0, L1pairs, L1chains, L1random, L2mock and the dual at $n = 20$ to $10^{6}$, with its `.csv` beside.
- **`threads.jl`** at 1, 4, 8, 16 and 24 Julia threads (ms):

    | | 1 | 4 | 8 | 16 | 24 |
    |---|---|---|---|---|---|
    | chains, $m = 10^{5}$: `solve(q)` | 74.0 | 61.4 | 54.1 | 56.9 | 55.7 |
    | `definiteCheck`, direct | 572 | 449 | 429 | 409 | 423 |
    | its sparse factorization | 10.9 | 3.89 | 2.74 | 2.51 | 2.30 |
    | random, $m = 10^{5}$: `solve(q)` | 46.5 | 38.4 | 38.2 | 38.0 | 37.5 |
    | `definiteCheck`, direct | 313 | 246 | 238 | 241 | 235 |
    | four duals, one after another | 551 | 441 | 423 | 410 | 428 |
    | four duals at once, a task each | 551 | 225 | 201 | 210 | 220 |

    The package's solves gain 1.2 to 1.4 times from threads and are level from four on; four duals at once gain two times over one after another, on four threads as on twenty-four.

## Part 2: one solve fanned out

### The prototype

`fanOut.jl` is one point of the fast form (`../familyForms/fastForms.jl`) with its work over the rows on workers. It uses the fast form's setup and its small algebra as they are (`formsSetup`, `FastForms._factors`), and replaces the passes over the rows.

**The unit is a run of rows of one block of one part**, with the columns of the part's basis that meet the block. Everything that a point does over the rows is a sum over rows: the weighted Gram matrix $`\mathbf{G} = \mathbf{R}^{\dagger}\mathbf{D}^{-1}\mathbf{R}`$ of the columns held, and products of those columns with a few vectors. A sum over rows splits anywhere. So the unit need be neither a block nor a part: a part is what the *host* solves (one small system), a block is what the *layout* names, and a device is given whatever rows fit on it. A block larger than a device is cut, and blocks smaller than a device share one. `fanOut(setup; workers, chunk)` cuts each block of each part into runs of at most `chunk` rows and gives each run to the worker with the least on it so far. With `panel`, every stage takes a unit's rows a piece of `panel` rows at a time, so that the weighted columns are never formed whole.

**Where a unit's columns live** is a setting of its own (*Columns on the host*, below): on its worker; on the host in page-locked panels that pass through the worker one at a time (`streamed`), with the unit's vectors on the worker; or wherever a budget of the worker's memory puts them (`budget`, from `footprint(setup)`), with the units that do not fit streamed or left to workers of the host (`overflow`). The Gram matrix may be formed in a narrower type than the rest (`gram = Float32`).

**A worker** is a device, or a thread of the host; it holds units. Its arrays are whatever `to` makes them (`Array`, `JLArray`, `CuArray`): every operation over the rows is a broadcast, a reduction or a product through the package's `multiply!`, with no scalar indexing, as the house rules ask.

**A point is three stages**, each asked of every unit, and between them the host has small matrices only:

| stage | the unit is sent | it computes over its rows | it returns |
|---|---|---|---|
| A, `gramStage!` | nothing (the diagonal and the right-hand sides live there) | $`\mathbf{w} = 1/\mathbf{d}`$; $`\mathbf{S} = \mathbf{W}[\mathbf{R}\ \mathbf{b}]`$; $`\mathbf{R}^{\dagger}\mathbf{S}`$ | $`\mathbf{R}^{\dagger}\mathbf{D}^{-1}[\mathbf{R}\ \mathbf{b}]`$, $m\times(m+k)$; the count of negative $d_{i}$ |
| B, `rowsStage!` | $\boldsymbol{\gamma}$, $m\times k$ | $`\mathbf{t} = \mathbf{R}\boldsymbol{\gamma}`$, $`\mathbf{y} = \mathbf{W}(\mathbf{b} - \mathbf{t})`$, and for a refinement $`\mathbf{r} = \mathbf{b} - \mathbf{D}\mathbf{y} - \mathbf{t}`$ | $`\mathbf{R}^{\dagger}\mathbf{y}`$ and $`\mathbf{R}^{\dagger}\mathbf{W}\mathbf{r}`$, $m\times 2k$ |
| C, `correctStage!`, a round | $\delta\boldsymbol{\gamma}$, $m\times k$ | $`\Delta\mathbf{y} = \mathbf{W}(\mathbf{r} - \mathbf{R}\,\delta\boldsymbol{\gamma})`$, $`\mathbf{y} \mathrel{+}= \Delta\mathbf{y}`$ | $`\lVert\Delta\mathbf{y}\rVert^{2}`$, $`\lVert\mathbf{y}\rVert^{2}`$ a column, and B's products again if another round follows |

Here $m$ is the number of the part's columns that meet the unit's block and $k$ the number of right-hand sides (one for the stationary point). The host adds the units' blocks of $\mathbf{G}$ and $`\mathbf{h} = \mathbf{R}^{\dagger}\mathbf{D}^{-1}\mathbf{b}`$ in the units' order, forms each cluster's factors (`_factors`, in twice the precision where their terms say so), the part's small system $`\mathbf{K} = -(\mathbf{L}^{\dagger}\mathbf{G}\mathbf{L} + \boldsymbol{\Delta}^{-1})`$ and its Bunch–Kaufman factorization, and solves. The first right-hand side of the small system, $`\mathbf{R}^{\dagger}\mathbf{D}^{-1}(\mathbf{b} - \mathbf{R}\mathbf{g}_{0})`$, is $`\mathbf{h} - \mathbf{G}\mathbf{g}_{0}`$ and needs no pass over the rows. The solution stays on the workers (`gather` brings it to the host).

**What crosses** is counted (`Tally`), and it does not grow with the rows. A unit sends up $m(m+k)$ numbers in stage A and $2mk + 2k$ a round; it is sent $mk$ numbers in stage B and $mk$ a round. On one block of 24 columns that is four small arrays read and two sent a point with one round, 5.2 kB up and 0.4 kB down, whatever the rows (and one count, a scalar). In kernel launches and transfers as `gpuCounts.jl` counts them on JLArrays (`results/counts-774b9b5.txt`; they do not depend on the machine):

| | launches | to the host | to the device |
|---|---|---|---|
| one block of $10^{4}$ rows: the package's `solve` | 222 | 43 | 46 |
| the same, `statusCounts = false` | 209 | 40 | 45 |
| fanned out, no round | 8 | 2 | 1 |
| fanned out, one round | 22 | 5 | 2 |
| fanned out, two rounds | 28 | 6 | 2 |
| fanned out, one round, the rows in 4 runs | 80 | 20 | 8 |
| pairs, 8 blocks, 4 parts: the package's `solve` | 654 | 140 | 144 |
| fanned out, one round | 136 | 40 | 16 |
| a chain of 8 blocks, 1 part: the package's `solve` | 765 | 47 | 49 |
| fanned out, one round | 163 | 40 | 16 |

**What it is not.** A prototype of the rows' work, not of the solver. `loadPoint` refuses what the fast form would put into a part's small system as rows: couplings, rows whose diagonal is a hundredth of the part's largest or less, and parts with at most eight rows a column. It has no shift, no small set, no equalities, no rules, and its uncertainty is what the cores' terms may have lost and the last round's step (the fast form's estimate from random errors is not made). It reads nothing of the groups at a point but their cores and offsets; what `solveFast` does at every point over all of the columns' entries on the host (bringing them to even lengths, `_evenColumns`, and holding them against the setup's with `==`: 288 ms at $10^{7}$ rows of 24 columns, *Found on the way*, 7) it does once, in `loadPoint`.

**Its tests** (`testsFanOut.jl`, run by hand; 621 pass with the device's set, `testsFanOut.jl cuda`, and 557 without it):

- a fanned-out point is `solveFast`'s on the same setup, to $64\varepsilon$ of the solution, with the same status, count and number of clusters formed in twice the precision: on one block, four blocks, pairs and a chain; whole, in runs of 137 rows, on three workers, with the weighted columns formed 64 rows at a time, with the parts' small systems in tasks, and for the fields of three right-hand sides;
- **the same bits on any number of workers**: with the runs of rows fixed, the point on two, three and five workers is the point on one, to the last bit, on `Array` and on `JLArray` (which worker has a unit changes nothing of what it computes, and the host adds the units' parts in the units' order). The run length is therefore a setting of the problem, not of the machine: fix it, and the answer does not depend on how many devices there are;
- **the same bits wherever the columns live**: taken by the same panels, columns streamed from the host give the point of columns that live on the worker, to the last bit, and each stage takes each panel exactly once (with one round the columns cross three times, and what crosses beside them is as it was);
- **the same bits whatever the budget**: with all, half and none of the columns' bytes allowed, with and without the next panel copied ahead, and what crosses is three times the streamed units' columns; a budget below the vectors and buffers throws; the units that do not fit left to the host's own workers give the same point to $64\varepsilon$;
- the Gram matrix in Float32 with the rounds in Float64: the same status and count, $\mathbf{x}$ within $64\varepsilon$ of `solveFast`'s in at most four rounds, and in two with the last one predicted;
- what crosses is exactly the count above;
- against the exact solution in BigFloat, on quadratics whose terms cancel at a weight of $10^{8}$: within $64\varepsilon$;
- it throws where it refuses;
- the same on `JLArray` without scalar indexing and, with `cuda`, on `CuArray`: there also streamed from page-locked panels, by a budget, copied ahead, and with the Gram matrix in Float32.

### A point, by every way of solving it

`results/point-774b9b5.txt` (the machine alone; 8 Julia and 4 BLAS threads; Float64; the least of up to seven warm calls, in ms; the fanned-out points with one round of refinement, their $\mathbf{x}$ within $`5\times 10^{-16}`$ of the package's in every line). The package's `solve` with a reused workspace; `solveFast` with one round and no estimate; the prototype on one worker of the host, on eight, and on the device.

| the quadratic | the package, host | `solveFast`, host | the package, device | fanned out, host, 1 worker | 8 workers | fanned out, device |
|---|---|---|---|---|---|---|
| one block, 24 columns, $10^{4}$ rows | 4.06 | 1.72 | 2.64 | 0.64 | 0.39 | 0.63 |
| $10^{5}$ rows | 51.7 | 15.3 | 6.04 | 6.93 | 1.66 | 1.01 |
| $10^{6}$ rows | 640 | 200 | 43.6 | 91.9 | 29.8 | **5.87** |
| $10^{7}$ rows | 11 080 | 2 328 | 442 | 1 067 | 338 | **54.1** |
| one block of $10^{5}$ rows, 96 columns | 481 | 66.3 | 41.5 | 68.4 | 29.1 | 20.6 |
| 384 columns | 6 814 | 1 282 | **472** | 1 438 | 1 044 | 986 |
| 768 columns | 24 541 | 9 297 | **1 941** | 10 370 | 8 897 | 8 704 |
| pairs of blocks of 200 rows: 8 blocks, 4 parts | 1.11 | 0.50 | 8.65 | **0.37** | 0.38 | 1.97 |
| 128 blocks, 64 parts | 9.61 | 11.8 | 76.4 | **7.18** | 8.89 | 37.3 |
| 512 blocks, 256 parts | 39.7 | 53.4 | 305 | 41.1 | **28.7** | 165 |
| a chain of blocks of 200 rows: 8 blocks | 0.46 | 0.24 | 8.95 | **0.21** | 0.23 | 2.58 |
| 32 blocks | 2.28 | 0.95 | 35.3 | 0.73 | **0.68** | 9.96 |
| 64 blocks, one part of 238 columns | 6.56 | 2.21 | 39.8 | 1.69 | **1.50** | 19.9 |
| pairs of blocks of $10^{5}$ rows: 8 blocks, 4 parts | 211 | 91.7 | 30.0 | 45.8 | 15.4 | **5.93** |
| 32 blocks, 16 parts, $3.2\times 10^{6}$ rows | 917 | 409 | 104 | 178 | 72.6 | **23.2** |

(The host's columns of this table took their units whole, which reads the columns from memory about five times a stage. In pieces of 1 024 rows the eight workers' 338 ms at $10^{7}$ rows is 148 ms, and their 29.8 ms at $10^{6}$ rows 14.4 ms: *Columns on the host*, below. The device's columns do not change.)

Three regimes, and a different thing binds in each:

- **Rows dominate** ($10^{6}$ rows and more: the lines in bold on the right). The fanned-out point on the device is 4.5 to 8 times faster than the package's solve on the same device and 36 to 205 times faster than its solve on the host. Most of that is not arithmetic. The package's device solve at $10^{6}$ rows takes 43.6 ms for a quadratic of 208 MB, 5 GB/s on a device that streams 900: it is not the rows' traffic that binds it but its 222 launches and 89 transfers and what it writes again at every point (87% to 97% of its time is in device calls: Part 1). The three stages do the same solve with 22 launches and 7 transfers, and write nothing of the columns' size but the weighted columns.
- **Columns dominate** (384 and 768 columns in one cluster whose terms cancel). The device's part is 79 and 261 ms; the host's cores take 904 and 8 355 ms. The package's device solve, which does not carry the terms through its factorization, is the fastest there. Question 1.
- **Launches dominate** (blocks of 200 rows). A device point is 4 to 14 times slower than the host's, and the package's device solve slower again: 8 704 requests of a few hundred rows each. Question 4 has the batch that this needs.

**How much these times vary from call to call** (`results/spread-774b9b5.txt`: the least, the median and the worst of up to thirty warm calls, ms):

| | the package, host | `solveFast`, host | the package, device | fanned out, host, 1 worker | 8 workers | fanned out, device |
|---|---|---|---|---|---|---|
| one block, 24 columns, $10^{4}$ rows | 3.89, 4.52, 26.9 | 1.68, 2.09, 26.8 | 2.53, 2.60, 3.54 | 0.61, 0.62, 1.17 | 0.34, 0.38, 0.77 | 0.51, 0.55, 0.98 |
| $10^{5}$ rows | 55.2, 56.3, 58.0 | 14.9, 18.5, 35.8 | 5.96, 6.02, 6.69 | 6.96, 7.02, 7.30 | 1.52, 1.62, 1.82 | 0.89, 0.91, 1.09 |
| $10^{6}$ rows | 640, 675, 821 | 197, 212, 246 | 42.6, 44.0, 60.8 | 92.6, 93.3, 94.3 | 29.6, 29.9, 34.2 | 5.86, 6.08, 6.18 |
| $10^{7}$ rows | 10 833, 10 880, 10 928 | 2 343, 2 350, 2 520 | 444, 448, 957 | 1 067, 1 069, 1 085 | 340, 344, 355 | 54.3, 54.5, 54.7 |
| 512 blocks of 200 rows in pairs | 38.7, 55.3, 209 | 38.9, 52.5, 75.9 | 290, 326, 1 040 | 30.3, 41.6, 104 | 26.5, 36.8, 108 | 158, 169, 296 |
| a chain of 64 blocks of 200 rows | 6.63, 6.78, 38.1 | 2.07, 2.12, 2.38 | 72.5, 72.8, 76.3 | 1.55, 1.60, 1.88 | 1.37, 1.42, 1.59 | 20.2, 20.3, 22.0 |

Where the rows dominate, the fanned-out point's worst call is within 2% to 20% of its least, on the host and on the device; the package's and `solveFast`'s worst calls are up to seven and sixteen times their least at $10^{4}$ rows, which is the collector. The many small parts are noisy by every way, two to five times between the least and the worst. (The package's solve on the device for the chain of 64 blocks is 72.5 ms here and 39.8 ms in the table above, both runs with the machine alone. It has two levels, and the device's pool decides between them: the solve allocates its device arrays at every call, and after a full collection with the pool given back to the driver, which these sets do between two ways, thirty calls in a row take 72.8 ms at the median on eight threads and 55.2 on four, where they take 43 to 44 with the pool as the calls before left it, and 37 to 40 at the least either way (`deviceTests/logs/session-2026-12-27/logs/try-chain-checks.txt`). Part 1's sweep, which gives nothing back, has the lower level at every length: 4.62, 18.4 and 39.6 ms at 8, 32 and 64 blocks for the 8.95, 35.3 and 39.8 of the table above. The fanned-out point allocates nothing on the device at a point, and has one level: 19.9 and 20.2 ms.)

## The seven questions

### 1. The serial share

**In the package's direct solve**, on the host (Part 1): from $10^{5}$ rows on, 82% to 88% of a point is over the rows, in products and in passes, 3% to 6% is small dense algebra, and 6% to 12% is the collector. If the rows' share were fanned out without loss and the rest stood, eight workers would give 3.5 to 4.5 times with the collector counted as serial, and 5.4 to 6.6 times without it.

**In the fast form fanned out**, on the device (`results/point-774b9b5.txt`; ms; the rows' stages as the host waits for them, the host's share everything else; the bound is $1/(s + (1-s)/8)$ for a serial share $s$):

| the quadratic | over the rows | of which the Gram matrix | cores | small system and solves | the host's share | bound on 8 devices |
|---|---|---|---|---|---|---|
| one block of 24 columns, $10^{4}$ rows | 0.39 | 0.23 | 0.17 | 0.04 | 38% | 2.2 |
| $10^{5}$ rows | 0.76 | 0.53 | 0.18 | 0.04 | 25% | 2.9 |
| $10^{6}$ rows | 5.59 | 4.33 | 0.20 | 0.04 | 4.7% | 6.0 |
| $10^{7}$ rows | 53.5 | 42.4 | 0.46 | 0.04 | 1.0% | 7.5 |
| one block of $10^{5}$ rows, 96 columns | 7.66 | 7.02 | 12.7 | 0.17 | 63% | 1.5 |
| 384 columns | 79.4 | 77.4 | 904 | 1.85 | 92% | 1.1 |
| 768 columns | 261 | 258 | 8 355 | 86 | 97% | 1.0 |
| 32 blocks of $10^{5}$ rows in pairs, 16 parts of 15 columns | 20.8 | 14.2 | 1.93 | 0.27 | 10% | 4.7 |

**What bounds it is the cores, and through them the columns of a cluster against the rows.** With the rows on a device the stages cost, on this card in Float64,

```math
T_{\text{rows}} \approx \left(7.5\ \text{ps}\cdot m^{2} + 50\ \text{ps}\cdot m\right) n ,
```

(a Gram matrix at 270 Gflop/s, 5 ps and 400 Gflop/s from 384 columns, and the passes at the device's memory; from the lines above), and the host costs a fixed 0.1 to 0.25 ms a part and, for every cluster whose core is formed in twice the precision,

```math
T_{\text{core}} \approx 16\ \text{ns}\cdot m_{c}^{3}
```

for its $m_{c}$ columns (12.7 ms at 96, 904 ms at 389, 8.4 s at 778: the cube, at 14 to 18 ns). The small system itself is nothing beside that (LAPACK's Bunch–Kaufman of order 778 is milliseconds). So for eight devices to give six, the rows must be twenty times the host: about $10^{6}$ rows for narrow clusters at 24 columns, and for one wide cluster

```math
n \gtrsim 43\,000 \cdot m_{c} ,
```

$4\times 10^{6}$ rows at 96 columns, $6\times 10^{6}$ at the 150 or so that 50 families make (the bound that the refactoring's plan set on the evening of the measurements: *The steps in the package*, at its end), $3\times 10^{7}$ at 768. On a device whose Float64 is not held back as this card's is, the same bound is that many times higher: the faster the device, the sooner the host's cores are the point.

**The cores are slow because they are a prototype's, not because they must be.** `results/cores-774b9b5.txt` has the fast form's factorization alone (`_factored!`: the largest pivot first, the sizes of every entry's terms carried through) on a random Hermitian matrix, and `results/widened-774b9b5.txt` one of its steps written as a broadcast of two words (ms):

| order | `_factored!`, working precision | twice the precision | a plain LU in twice the precision | LAPACK's Bunch–Kaufman, working precision | its steps as broadcasts of two words, on the device |
|---|---|---|---|---|---|
| 24 | 0.088 | 0.204 | 0.026 | 0.002 | |
| 96 | 1.96 | 10.3 | 1.65 | 0.032 | 3.7 |
| 192 | 11.8 | 62.6 | 13.1 | 0.158 | 7.5 |
| 384 | 53.4 | 298 | 106 | 0.958 | 20.3 |
| 768 | 234 | 1 420 | 851 | 4.98 | 81.1 |

(The last column is the order times one step and one search for the pivot at the full order, so it is above what a factorization would take; the step's bits on the device are the host's.)

- **The factorization is a third to a sixth of what the point's cores take** (298 ms of 904 at 384 columns, 1.42 s of 8.36 at 768). The rest, by difference and not profiled, is the core's formation in twice the precision, $`\sum \mathbf{N}\mathbf{C}\mathbf{N}^{\dagger}`$ over the cluster's families by generic products of Double64: $m_{c}^{2}$ entries for each of its columns.
- **In twice the precision the factorization costs 3 to 12 $\text{ns}\cdot m^{3}$ where a plain LU in the same arithmetic costs 1.9**, and written as broadcasts of two words its steps are eleven times faster on the host (0.26 ms for 2.8 at order 384) and a hundred and forty times on the device (0.020 ms), with the same bits: 20 ms for a whole factorization of order 384 where `_factored!` takes 298, and 81 ms for 1 420 at 768.
- **In the working precision LAPACK is fifty times faster than `_factored!`** (5 ms against 234 at 768): what carrying the terms costs as it is written.

So the serial share that is of the method is small: the fixed quarter of a millisecond a part and a factorization of the cluster's order. The share that was measured is the fast form's cores as they stand, their formation in Double64 and `_factored!`, and they are the first thing to rewrite once the rows are fanned out. It is also where a low-end card and a Blackwell agree: the cores belong on the host, in extended precision, and what matters is that the host's code for them is good.

### 2. The unit that is fanned out

**A run of rows**, neither a block nor a part (*The prototype*, above): a part is what the host solves, a block is what the layout names, and a device is given what fits on it. What crosses at a point is $m(m+k)$ numbers a unit up and $mk$ down a stage, in 22 launches and 7 transfers for a point with one round on one block, and none of it grows with the rows.

**One GPU against the CPU's threads** is the table of *A point, by every way of solving it*: at $10^{7}$ rows of 24 columns, with one round, the device takes 54.1 ms where eight threads of the host take 338 ms and one takes 1 067 ms with their runs whole, and 148 ms and 596 ms with their rows in pieces that stay in the cache.

**Several GPUs: not measured. This machine has one.** What was measured instead is each thing that several devices would add or share, separately (`results/scaling-774b9b5.txt`, 16 Julia threads on the eight performance cores; one block of 24 columns, one round; ms).

*Strong scaling on the host's threads*, the rows in as many runs as workers. First with each run taken whole, as `scaling` has it; then with each run in pieces of 1 024 rows, which stay in a core's cache (`results/scaled-774b9b5.txt`; *Columns on the host* has why):

| workers | $10^{6}$ rows, runs whole | speed-up | in pieces | speed-up | $10^{7}$ rows, runs whole | speed-up | in pieces | speed-up |
|---|---|---|---|---|---|---|---|---|
| 1 | 93.2 | 1.00 | 59.4 | 1.00 | 1 070 | 1.00 | 596 | 1.00 |
| 2 | 54.1 | 1.72 | 32.2 | 1.84 | 720 | 1.49 | 322 | 1.85 |
| 4 | 38.6 | 2.42 | 20.0 | 2.97 | 606 | 1.77 | 199 | 3.00 |
| 8 | 32.8 | 2.85 | 17.6 | 3.37 | 517 | 2.07 | 153 | 3.89 |
| 16 | 32.6 | 2.86 | 15.0 | 3.95 | 520 | 2.06 | 149 | 4.01 |

*Weak scaling on the host's threads*, $10^{6}$ rows a worker:

| workers | runs whole, ms | one worker's time over this one | in pieces, ms | one worker's time over this one |
|---|---|---|---|---|
| 1 | 92.0 | 1.00 | 58.4 | 1.00 |
| 2 | 111 | 0.83 | 64.6 | 0.90 |
| 4 | 208 | 0.44 | 79.0 | 0.74 |
| 8 | 423 | 0.22 | 131 | 0.45 |
| 16 | 851 | 0.11 | 238 | 0.24 |

(With no round, in pieces: 423, 226, 136, 96 and 94 ms at $10^{7}$ rows on 1 to 16 workers, and 41, 45, 54, 85 and 148 ms for $10^{6}$ rows a worker.)

*Tasks on the one device*, its rows in as many runs as tasks, a task a run (as many streams on one device, not as many devices):

| rows | 1 task | 2 | 4 |
|---|---|---|---|
| $10^{5}$ | 0.90 | 1.32 | 1.41 |
| $10^{6}$ | 5.92 | 6.20 | 6.18 |
| $10^{7}$ | 54.4 | 54.5 | 54.3 |

What they say:

- **The host's threads share one memory, and how often a stage reads it decides how far they scale.** Taken whole, a run's columns are read about five times a stage, and the machine does no more work a second with sixteen workers than with two. In pieces that stay in the cache they are read once: four workers keep three quarters of their rate, and the memory binds at eight (8 × $10^{6}$ rows of 24 columns a stage, at 30 to 50 GB/s). The host's share of the point is 0.1% to 3% throughout, so it is not the fan-out's serial part that stops them. Stage A by itself on $W$ threads at once, each on rows of its own and taken whole (`results/stages-774b9b5.txt`, 16 threads): one worker's time over $W$'s is 0.53 at four workers and 0.27 at eight for 24 columns, 0.84 and 0.45 for 512 columns, where the arithmetic binds, and 0.88 and 0.51 for units of 0.4 MiB, which never leave the cache. So beyond four workers something besides memory halves the rate in that set: its threads are not pinned, and with sixteen of them on eight cores two workers can share one. I did not separate the two.
- **Taken whole, a run's length matters on the host**: the same $10^{7}$ rows on eight workers take 535 ms in runs of $2^{20}$ rows, 332 in runs of $2^{18}$, 264 in runs of $2^{14}$ and 206 in runs of $2^{12}$ (`results/runs-774b9b5.txt`), each shorter run keeping more of its vectors in the cache. In pieces of 1 024 rows they take 148 to 153 ms whatever the runs: the pieces do what short runs did, and the units need not be small for it.
- **Orchestrating several units costs a few tenths of a millisecond a point and does not grow with the rows**: four tasks on the one device add nothing at $10^{7}$ rows, 0.3 ms at $10^{6}$ and 0.5 ms at $10^{5}$.
- **The same bits on any number of workers** (the prototype's test), given the run length.

**What several devices would do, from these** (an argument, not a measurement). Devices share nothing that a point uses: each has its memory and its arithmetic, the units never talk to each other, and the host waits for all of them at once, a task a device. So for $W$ devices of this kind

```math
T(W) \approx \frac{T_{\text{rows}}}{W} + T_{\text{host}} + T_{\text{fixed}},
```

with $`T_{\text{rows}}`$ the stages' time on one device, $`T_{\text{host}}`$ the host's small algebra and $`T_{\text{fixed}}`$ the launches, reads and tasks of a point, 0.3 to 0.5 ms. With the measured values for one block of 24 columns:

| rows | $`T_{\text{rows}}`$ | $`T_{\text{host}}`$ | one device | eight, by the formula | speed-up |
|---|---|---|---|---|---|
| $10^{5}$ | 0.76 | 0.22 | 1.01 | 0.72 | 1.4 |
| $10^{6}$ | 5.59 | 0.24 | 5.87 | 1.3 | 4.4 |
| $10^{7}$ | 53.5 | 0.50 | 54.1 | 7.6 | 7.1 |

and at fixed rows a device (weak scaling) the time does not grow with the devices but for the host's share. What would falsify this on real hardware: host tasks that do not drive their devices at once (one host thread a device is needed), a link shared between devices where columns are streamed, and a host whose small algebra grows with the units (it adds $W$ blocks of $m\times(m+k)$, which is nothing). What the prototype would need for several devices is small: `to` and `synchronize` by worker and each worker's task bound to its device (with CUDA.jl a task carries its device and its stream, so `onWorkers`' one task a worker is already the shape).

**A block or a part?** Neither is the unit, and both matter: the *part* is the unit of the host's work (one small system each, independent, fanned out over host tasks or batched: question 4), and the *block* matters only through its columns, since a run holds the columns that meet its block. Blocks of a few hundred rows should not be units of their own on a device at all: question 4.

### 3. Precision on the device

**Throughput, Float64 against Float32** (`results/kernels-774b9b5.txt`; the weighted Gram matrix $`\mathbf{R}^{\dagger}(\mathbf{W}\mathbf{R})`$ of $24\times 10^{7}$ entries in $m$ columns, in Gflop/s, $2nm^{2}$ flops a product):

| columns | device, Float64 | device, Float32 | ratio | faer, one thread, Float64 | Float32 | OpenBLAS, four threads, Float64 | Float32 |
|---|---|---|---|---|---|---|---|
| 8 | 207 | 341 | 1.6 | 28 | 47 | 21 | 35 |
| 24 | 325 | 4 904 | 15 | 53 | 112 | 59 | 104 |
| 64 | 578 | 12 437 | 22 | 61 | 131 | 146 | 265 |
| 200 | 349 | 11 761 | 34 | 67 | 134 | 226 | 386 |
| 600 | 494 | 16 307 | 33 | 72 | 147 | 262 | 493 |
| 2 000 | 545 | 17 558 | 32 | 69 | 143 | 282 | 581 |

(The host's columns here are whole-array products, on one thread of faer or four of OpenBLAS. Eight threads on pieces of rows that stay in the cache reach 250 to 500 Gflop/s in Float64 and 510 to 1 040 in Float32: *Columns on the host*. The device's 349 at 200 columns is one of cuBLAS's slow shapes: *Found on the way*, 3.)

The passes are bound by memory traffic and go at the same bytes a second in both types, 600 to 950 GB/s on the device and 12 to 50 GB/s on the host, so Float32 doubles their rows a second and no more. The products are bound by arithmetic from 24 columns on, and there this card's Float64 is its own limit: about 0.5 Tflop/s where its Float32 reaches 17. **The ratio is this card's, not a device's in general.** A consumer card runs Float64 at a small fraction of Float32; NVIDIA's figures for Blackwell are 40 and 80 Tflop/s a GPU, a ratio of two. What carries over is the other half: in Float32 the same device holds twice the rows.

**Half of the Gram matrix, from two hundred columns** (`results/triangle-774b9b5.txt`: the weighted Gram matrix on the device whole, and its upper triangle by blocks of columns, which is 0.75, 0.62 and 0.56 of the flops in 2, 4 and 8 blocks; ms):

| $24\times 10^{7}$ entries in | whole, Float64 | upper triangle, best | whole, Float32 | upper triangle, best |
|---|---|---|---|---|
| 24 columns | 35.9 | 112 (2 blocks) | 2.36 | 4.32 |
| 64 | 53.2 | 82.7 (2) | 2.54 | 3.54 |
| 200 | 272 | 154 (8 blocks): 1.8 times | 8.22 | 7.00 (4): 1.2 times |
| 600 | 576 | 445 (2): 1.3 times | 17.5 | 14.1 (2): 1.2 times |
| 2 000 | 1 740 | 1 028 (8): 1.7 times | 54.8 | 36.8 (4): 1.5 times |

Below a hundred columns the blocks' launches and their small shapes cost more than the flops they save; above, the triangle is worth 1.3 to 1.8 times in Float64 on this card, where the arithmetic binds.

**A point in Float32, data and all** (`results/spread-774b9b5.txt`: the least of up to thirty warm calls, ms; one block of 24 columns, then the 256 parts in pairs and the chain of 64 blocks; the fanned-out points with one round):

| | the package, host: Float64 | Float32 | the package, device: Float64 | Float32 | fanned out, host, one worker: Float64 | Float32 | fanned out, device: Float64 | Float32 |
|---|---|---|---|---|---|---|---|---|
| $10^{4}$ rows | 3.89 | 2.21 | 2.53 | 2.20 | 0.61 | 0.49 | 0.51 | 0.47 |
| $10^{5}$ | 55.2 | 24.4 | 5.96 | 3.40 | 6.96 | 2.64 | 0.89 | 0.54 |
| $10^{6}$ | 640 | 572 | 42.6 | 189 | 92.6 | 44.9 | 5.86 | 1.60 |
| $10^{7}$ | 10 833 | 7 221 | 444 | 2 147 | 1 067 | 518 | 54.3 | 11.8 |
| 256 parts | 38.7 | 27.9 | 290 | 294 | 30.3 | 33.0 | 158 | 131 |
| a chain of 64 blocks | 6.63 | 13.7 | 72.5 | 81.5 | 1.55 | 1.62 | 20.2 | 17.9 |

- **The fanned-out point on the device is 3.7 to 4.6 times faster in Float32 where the rows dominate**: 11.8 ms at $10^{7}$ rows, which is its memory's rate and no longer its arithmetic.
- **The package's solve on the device is four to five times *slower* in Float32 from $10^{6}$ rows.** Its certificate fails there in single precision, and the bordered system is formed again on the host from columns copied down (*Found on the way*, 6). On the host its Float32 gains little for the same reason.
- **Where launches or the host's cores dominate, the type changes nothing.**

**The Gram matrices a device returns, in $\varepsilon$ of their terms** (`results/precision-774b9b5.txt`). Each entry against the same sum with every product and every addition in twice the precision; the error in units of $\varepsilon\sum\lvert r\rvert\lvert w\rvert\lvert r\rvert$, the entry's terms. The largest over the entries (the medians are all 0.06 or less):

| | faer | OpenBLAS | faer, 8 runs summed | device | device, 8 runs summed | device, panels of $2^{14}$ rows |
|---|---|---|---|---|---|---|
| Float64, $10^{4}\times 24$ | 2.4 | 2.8 | 1.2 | 2.8 | 0.9 | 2.8 |
| Float32, $10^{4}\times 24$ | 2.7 | 1.8 | 1.8 | 2.3 | 1.1 | 2.3 |
| Float64, $10^{5}\times 24$ | 3.8 | 5.6 | 1.2 | 3.2 | 1.2 | 0.8 |
| Float32, $10^{5}\times 24$ | 2.7 | 4.8 | 1.5 | 3.0 | 1.0 | 1.2 |
| Float64, $10^{6}\times 24$ | 13.8 | 13.7 | 1.9 | 2.2 | 1.1 | 2.0 |
| Float32, $10^{6}\times 24$ | 9.7 | 10.5 | 1.7 | 5.1 | 1.5 | 1.2 |
| Float64, $10^{4}\times 200$ | 2.7 | 2.5 | 1.9 | 3.7 | 4.4 | 3.7 |
| Float32, $10^{4}\times 200$ | 2.6 | 2.2 | 1.8 | 2.3 | 1.4 | 2.3 |

Every way is at the rounding of its terms. The device's sums are no worse than the host's (at $10^{6}$ rows better: 2 and 5 where the host's products have 14 and 10), and a sum made in runs, which is what a fan-out does, is the most accurate of them, since each run's sum is shorter. So the rule holds on a device as it stands: certificates to rounding, with the terms as the measure. A device's Gram matrix is not the host's to the bit, nor is one made in other runs; only the same runs on the same kind of worker give the same bits (the prototype's test). Where an offset cancels a sum to its last places, the host's 14 are the whole solve: on the roofline's own instance the package's host solve is lost from $2^{18}$ rows for this reason, and the device's is not (*Found on the way*, 10).

**The solutions where terms cancel.** 300 quadratics with the fast form's hard features at once (families in the span of earlier ones, or $10^{-4}$ to $10^{-12}$ off it; cores that cancel, of low rank or indefinite; weights over 18 orders in Float64 and 9 in Float32), on 200 to 1 200 rows, each against its exact solution in BigFloat. The errors of $\mathbf{x}$ relative to its size:

| Float64 | without a mark and off by more than $10^{-13}$ | marked | median, in $\varepsilon$ | worst without a mark |
|---|---|---|---|---|
| the package's `solve` | 0 | 167 | 0.38 | $`2.6\times 10^{-15}`$ |
| `solveFast` | 0 | 0 | 0.34 | $`9.7\times 10^{-15}`$ |
| fanned out, host | 0 | 0 | 0.31 | $`1.2\times 10^{-14}`$ |
| fanned out, device | 0 | 0 | 0.23 | $`3.2\times 10^{-14}`$ |
| fanned out, device, runs of 100 rows | 0 | 0 | 0.25 | $`2.3\times 10^{-14}`$ |

| Float32 | without a mark and off by more than $10^{-6}$ | marked | median, in $\varepsilon$ | worst without a mark |
|---|---|---|---|---|
| the package's `solve` | 0 | 179 | 0.36 | $`3.6\times 10^{-7}`$ |
| `solveFast` | 0 | 0 | 0.35 | $`3.8\times 10^{-7}`$ |
| fanned out, host | 0 | 0 | 0.31 | $`1.4\times 10^{-7}`$ |
| fanned out, device | 0 | 0 | 0.23 | $`1.0\times 10^{-7}`$ |
| fanned out, device, runs of 100 rows | 0 | 0 | 0.23 | $`1.4\times 10^{-7}`$ |

(A mark is a status other than converged or not concave, or for the package a refinement in its details. Twice the precision was used for 236 of the 632 clusters in Float64 and for 214 in Float32. This set ran beside the last of the test processes and a check of the session's own scripts; it measures errors, not times.)

**Whether anything a point needs has to be formed in twice the precision on a device.** No. The fast form's finding holds there: with every product over the rows in the working precision *on the device*, in Float64 and in Float32, the solutions are `solveFast`'s. What needs twice the precision at a point is the cores, small matrices on the host (question 1 has what they cost there). What needs it over the rows is one product of the setup, formed once: what a column leaves outside the columns that cover it. That one has a kernel for the device now, with the host's bits (question 6).

### 4. The small system

**Where the dense factorization overtakes the products: nowhere that a part is tall.** For a part of $P$ columns on $n$ rows the Gram matrix is $2nP^{2}$ flops and a dense factorization $P^{3}/3$. At the rates measured on this host (LAPACK's Bunch–Kaufman at 85 to 150 Gflop/s from order 2 000, 7 to 23 below order 256; the Gram matrix at 250 to 500 on eight threads) the factorization is $0.7\,P/n$ of the Gram matrix's time for large orders and $3\,P/n$ for small ones: it would need a part with as many columns as rows. What takes over from the products is not the small system:

| fanned out on the host, one worker, ms (`results/point-774b9b5.txt`) | a point | over the rows | cores | small systems | solves |
|---|---|---|---|---|---|
| a chain of 64 blocks of 200 rows: one part, 238 columns, 63 clusters | 1.69 | 0.35 | 0.67 | 0.35 | 0.14 |
| 128 blocks in pairs: 64 parts of at most 16 columns | 7.18 | 1.15 | 4.70 | 0.51 | 0.31 |
| 512 blocks in pairs: 256 parts | 41.1 | 6.0 | 28.4 | 2.3 | 1.5 |
| one block of $10^{5}$ rows, 384 columns in one cluster (on the device) | 986 | 79 | 904 | 1.85 | |
| 768 columns | 8 704 | 261 | 8 355 | 86 | |

(The brief's two cases, 4.9 ms and 105 ms when it was written, are today 6.56 and 39.7 ms by the package's solve on this machine, 2.21 and 53.4 by `solveFast` with one round, and 1.69 and 41.1 fanned out on one worker of the host, 1.50 and 28.7 on eight.)

- **The cores are what a wide cluster costs**, $16\ \text{ns}\cdot m_{c}^{3}$ in twice the precision, where the dense factorization of the same order costs 2 to 50 $\text{ps}\cdot m^{3}$: question 1.
- **The parts' fixed costs are what many small parts cost**: 0.11 ms of cores a part and 0.015 ms of system and solves, against 0.023 ms over the rows.

**What the block plan's order would save** (`results/small-774b9b5.txt`; the chain's small system as the fast form makes it, and its pattern at larger orders; ms):

| | order | half-band | dense Bunch–Kaufman | banded LU | sparse LU |
|---|---|---|---|---|---|
| a chain of 8 blocks | 21 | 5 | 0.001 | 0.001 | 0.016 |
| 16 blocks | 45 | 5 | 0.003 | 0.002 | 0.026 |
| 32 blocks | 93 | 5 | 0.018 | 0.004 | 0.049 |
| 64 blocks | 189 | 5 | 0.105 | 0.008 | 0.094 |
| the pattern at order 1 000 | 1 000 | 12 | 5.96 | 0.110 | 1.08 |
| at order 4 000 | 4 000 | 12 | 183 | 0.485 | 4.40 |

At 64 blocks the system by its band would save 0.1 ms of a point of 1.7 ms. But the dense system grows with the cube of the chain and everything else in the point with its length, 26 µs a block: from a few hundred blocks (about 250 by these numbers) the dense system is the larger part of a chain's point, and at order 4 000 it is 183 ms where the band takes half a millisecond. So the order is worth having for long chains and nothing before; with it the small system of a chain never matters. (Part 1's sweep has the package's own solve of the chain, and it is there already: cubic from 128 blocks, 9.9 s at 1 024 blocks and 67 s at 2 048, 80% to 96% of it dense algebra of the order of all the chain's columns, and two thirds to three quarters of it one norm: *Blocks in a chain*, and *Found on the way*, 12.) **Whether its fronts fan out: not settled**, because a band of 5 to 12 leaves nothing to fan out (the banded factorization is 0.5 ms at order 4 000), and the patterns that would have wide fronts, the photonic program's joins, are not in any instance here.

**The parts' small systems do fan out**: they are independent, and the host's tasks take them (`results/tasks-774b9b5.txt`, `solvePoint!` with `hostTasks`: the small algebra of 64 parts in 1.25 ms on eight tasks for 5.35 ms in turn, of 1 024 parts in 47 ms for 121; 2.2 to 4.3 times on eight tasks over four sizes, and what keeps them from eight was not looked into). On a device many small parts are bound by launches, 8 704 for the 256 parts above and 165 ms a point where the host takes 29 to 41: their stages have to be one batch (`results/batched-774b9b5.txt`: $P$ units of one shape stacked along a third dimension, one `gemm_strided_batched!` a stage; ms for all $P$):

| the Gram matrices of | host, in turn | host, eight threads | device, a launch a unit | device, one batch | times |
|---|---|---|---|---|---|
| 256 units of $400\times 15$, Float64 | 1.71 | 0.24 | 36.8 | 0.65 | 57 |
| 4 096 units of $400\times 15$, Float64 | 36.5 | 8.18 | 595 | 7.46 | 80 |
| Float32 | 17.4 | 3.88 | 87.4 | 1.10 | 79 |
| 256 units of $4\,000\times 15$, Float64 | 23.9 | 5.81 | 69.4 | 5.25 | 13 |
| 2 048 units of $400\times 60$, Float64 | 123 | 23.7 | 124 | 19.1 | 6.5 |
| 64 units of $10^{5}\times 24$, Float64 | 272 | 92.5 | 28.1 | 32.9 | 0.9 |
| 8 units of $10^{6}\times 24$, Float64 | 344 | 139 | 34.4 | 302 | 0.1 |

A launch a unit, its result read each time as the stages do, costs 145 µs a unit in Float64 for a Gram matrix of $400\times 15$ (21 µs in Float32); in one batch about 2 µs, and the rows' products 0.1 µs (115 to 360 times less). Batched, the device is level with the host's eight threads in Float64 and 3.5 times ahead in Float32 at 4 096 units; unbatched it is 70 times behind. The batch is for small units only: from $10^{5}$ rows a unit it gains nothing, and at $10^{6}$ it is nine times slower than a launch each. (The host's loops here take a unit whole; a unit of $400\times 15$ is 48 kB and in the cache already.)

**A dense factorization on the device** (cuSOLVER in Float64, the matrix already on the device, the crossing beside; ms):

| order | host: Bunch–Kaufman (LAPACK, 4 threads) | LU | the package's inertia (faer, one thread) | device: Bunch–Kaufman (`sytrf!`) | LU (`getrf!`) | to the device, and back |
|---|---|---|---|---|---|---|
| 64 | 0.013 | 0.012 | 0.015 | 1.50 | 0.118 | 0.009, 0.009 |
| 256 | 0.24 | 0.23 | 0.41 | 5.64 | 0.66 | 0.04, 0.18 |
| 1 024 | 6.67 | 4.57 | 14.3 | 25.1 | 6.37 | 0.80, 2.60 |
| 2 048 | 33.6 | 27.0 | 96.7 | 55.4 | 23.4 | 3.2, 9.8 |
| 4 096 | 183 | 185 | 676 | 144 | 109 | 13.6, 39.4 |
| 8 192 | 1 255 | 1 365 | 4 905 | 566 | 713 | 54, 175 |
| 8 192, Float32 | 725 | 671 | 2 809 | 163 | 45 | 27, 89 |

- **Up to order 3 000 the host is faster**, with the crossing or without: cuSOLVER's symmetric indefinite factorization has 1.5 ms of fixed cost and is 100 times the host's at order 64, 4 times at 1 024.
- **At order 8 192 the device is 2.2 times faster in Float64** (Bunch–Kaufman) and 15 times in Float32 by LU, which gives no inertia. A small system of that order is $8\times 10^{3}$ columns in one part: beyond anything a point's Gram matrix should have (question 5).
- **The package's own inertia on the host is 2 to 4 times LAPACK's Bunch–Kaufman** from order 128 (one thread against four; 4.9 s against 1.26 s at 8 192). It is not the bound anywhere here, and it would be the first thing to look at if a part's system ever reached such orders.

So the small system stays on the host: dense while it is small, by the block plan's band or fronts when a part joins many blocks, and never on the device at the orders that a tall part has.

### 5. Memory at the target

A table of budgets, not a design. The devices' figures are NVIDIA's own for a DGX B200, not measurements: eight Blackwell GPUs, 1 440 GB of GPU memory in all (180 GB each) at 64 TB/s, and 2 TB of host memory, configurable to 4 TB ([nvidia.com/en-us/data-center/dgx-b200](https://www.nvidia.com/en-us/data-center/dgx-b200/)). This machine's card has 23.5 GiB.

**One vector.** The size of one vector of $n$ entries, and how many of them fit:

| $n$ | Float32 | Float64, ComplexF32 | ComplexF64 |
|---|---|---|---|
| $10^{8}$ | 0.4 GB | 0.8 GB | 1.6 GB |
| $10^{9}$ | 4 GB | 8 GB | 16 GB |
| $3\times 10^{9}$ | 12 GB | 24 GB | 48 GB |
| $10^{10}$ | 40 GB | 80 GB | 160 GB |
| $3\times 10^{10}$ | 120 GB | 240 GB | 480 GB |

| vectors that fit | $n = 10^{8}$ | $10^{9}$ | $3\times 10^{9}$ | $10^{10}$ | $3\times 10^{10}$ |
|---|---|---|---|---|---|
| this card (23.5 GiB): Float32 | 63 | 6.3 | 2.1 | 0.6 | 0.2 |
| Float64, ComplexF32 | 31 | 3.2 | 1.1 | 0.3 | 0.1 |
| ComplexF64 | 15 | 1.6 | 0.5 | 0.2 | 0.1 |
| one B200 (180 GB): Float32 | 450 | 45 | 15 | 4.5 | 1.5 |
| Float64, ComplexF32 | 225 | 22 | 7.5 | 2.2 | 0.8 |
| ComplexF64 | 112 | 11 | 3.8 | 1.1 | 0.4 |
| eight B200 (1 440 GB): Float32 | 3 600 | 360 | 120 | 36 | 12 |
| Float64, ComplexF32 | 1 800 | 180 | 60 | 18 | 6 |
| ComplexF64 | 900 | 90 | 30 | 9 | 3 |
| their host (2 TB): Float64, ComplexF32 | 2 500 | 250 | 83 | 25 | 8 |
| ComplexF64 | 1 250 | 125 | 41 | 12 | 4 |

**What a point holds beside the columns.** A dense column over all the rows is one such vector, and so is every working array. What the ways of solving hold at their peak *above the quadratic*, measured on this machine from $10^{4}$ to $3\times 10^{7}$ rows of 24 columns (`pointGrowth.jl`, Part 1; the quadratic itself, columns, diagonal and linear part, is $m + 2$ vectors; the larger factors are the smaller sizes'):

| | peak, in vectors of $n$ | at $m = 24$ |
|---|---|---|
| the package's direct solve, host | 3.0 to 6.0 times the quadratic: $3(m+2)$ to $6(m+2)$ | 78 to 156 |
| the package's direct solve, device | 5.3 to 9 times the quadratic, on the device | 138 to 234 |
| the package's conjugate gradients, device | 43 to 45 times the quadratic, on the device | 1 120 to 1 170 |
| the package's conjugate gradients, host | 21 to 34 times the quadratic | 560 to 890 |
| `solveFast`, one round, no estimate | 1.3 to 1.7 times the quadratic, beside a setup of 1.9 times | 34 to 44, and 49 |
| the prototype's unit, weighted columns whole | $2m + 2 + 7k$ | 57 |
| the prototype's unit, weighted columns in panels | $m + 2 + 6k$ | 32 |

The prototype's unit holds the columns $\mathbf{R}$, the diagonal and its inverse, and six arrays of $k$ right-hand sides ($\mathbf{b}$, $\mathbf{y}$, $\mathbf{t}$, $\mathbf{r}$ and two buffers); a leaner one could do with four. Formed a panel at a time, the weighted columns cost a panel.

**How many columns a row may have.** With the prototype's eight working vectors in panels ($k = 1$), the dense columns that fit *beside them*, a row, whatever blocks and families they belong to:

| columns a row | $n = 10^{8}$ | $10^{9}$ | $3\times 10^{9}$ | $10^{10}$ | $3\times 10^{10}$ |
|---|---|---|---|---|---|
| this card: Float32 | 55 | none | | | |
| Float64, ComplexF32 | 23 | none | | | |
| ComplexF64 | 7 | none | | | |
| one B200: Float32 | 442 | 37 | 7 | none | |
| Float64, ComplexF32 | 217 | 14 | none | | |
| ComplexF64 | 104 | 3 | none | | |
| eight B200: Float32 | 3 592 | 352 | 112 | 28 | 4 |
| Float64, ComplexF32 | 1 792 | 172 | 52 | 10 | none |
| ComplexF64 | 892 | 82 | 22 | 1 | none |

("None": the eight working vectors alone do not fit.) So:

- **At $10^{9}$ variables** one node holds about 170 dense columns a row in Float64, 80 in ComplexF64, 350 in Float32. One device holds 14, 3 and 37: a program of that size with more than a few columns is on several devices for its memory alone, and its rows are cut into runs for that reason before any other.
- **At $10^{10}$** the node holds ten columns a row in Float64 or ComplexF32 and **one in ComplexF64**. In the low $10^{10}$ the working vectors of one solve are themselves most of the node: at $3\times 10^{10}$ complex doubles one vector is 480 GB and the node holds three.
- **Single precision doubles every line**, and at the target that is the difference between a few columns and none. Question 3 has what it costs.
- **The host holds more than the devices** (2 to 4 TB against 1.44 TB), at the speed of the link. Columns that live on the host and pass through a device a panel at a time give their Gram matrix at the link's rate and no faster: 12.4 GB/s on this machine, 1.86 s for 23 GB of columns, and one such crossing for every stage of a point (*Columns on the host*).

**Which families must never have their columns formed.** The count that matters is entries, columns times the rows of their support, summed over the families: at $10^{10}$ complex variables the node's budget is about one entry a row in double precision and ten in single.

- *Never*: the Green function blocks (a rule: $n_{\Omega}\times n_{\Omega}$, dense and of full rank; it acts by products, notes §11 and §12), and the multiplier diagonals and the pointwise couplings of polarization, field and density (diagonal and pointwise parts, which have no columns; §5, §10).
- *Not as columns: the lifted copies' families.* For $m$ directions the lifted variable is $m + 1$ copies of the field. The directions themselves are $m$ columns on $\mathbf{x}$ alone, about one entry a row of the lifted variable. But each copy between two columns has a written column on a field's blocks, and each identity between two fields has a column on both ($`-\mathbf{w}_{b}`$ on $`\mathbf{y}^{a}`$, $`\mathbf{w}_{a}`$ on $`\mathbf{y}^{b}`$; notes §10, *Lifted copies*): about $m/2$ and $m$ entries a row. Held as columns they are past the budget at $10^{10}$ for any $m$ worth lifting along. They are built from the $m$ directions and one written vector a family, placed on different blocks: held as what they are built from they are about two entries a row, and the identities' Gram matrices are those of the $m$ directions under each field's weights, $m + 1$ products of $m$ columns. Columns that repeat across blocks should be held once.
- *Columns on a few rows are not dense columns.* A family of one column a region (pixelwise sums a region, §4.3 of the plan) has one entry a row in all, however many regions: held on its support, block by block and run by run, it costs one vector. Held as a rows × regions matrix it would not fit. This is the same change as the one that step 2 needs (columns held by block, not by group).
- *May*: the few columns that are global and few: an objective's, the sources', the wall's span. In double precision at $10^{10}$ there is room for about one of them a row in all.
- *Otherwise by products.* A family that has more columns than that has to give its part of the Gram matrix without the columns being resident: generated a panel at a time (from a rule's products, or from the host's memory), or from structure. The Gram matrix of $m$ columns that are never held together needs each pair of them side by side once, so what fits side by side sets the passes.

### 6. The setup

**How it grows** (`results/setup-774b9b5.txt`: `formsSetup` on the host, the machine alone; the shares are of a profile's samples, by the functions on them):

| | rows | columns | the setup, s | ns a row and squared column | in twice the precision | a column joining | the rest |
|---|---|---|---|---|---|---|---|
| one block | $10^{4}$ | 24 | 0.081 | 14 | 71% | 15% | 15% |
| | $10^{5}$ | 24 | 0.836 | 15 | 80% | 12% | 8% |
| | $10^{6}$ | 24 | 12.1 | 21 | 76% | 15% | 8% |
| one block of $2\times 10^{4}$ rows | $2\times 10^{4}$ | 48 | 0.741 | 16 | 88% | 9% | 4% |
| | | 96 | 3.28 | 18 | 88% | 9% | 3% |
| | | 192 | 13.3 | 18 | 93% | 6% | 2% |
| | | 384 | 51.0 | 17 | 85% | 13% | 1% |
| a chain of blocks of 200 rows, 8 blocks | 1 600 | 27 | 0.026 | 22 | 88% | 0% | 12% |
| 16 blocks | 3 200 | 57 | 0.296 | 28 | 89% | 4% | 7% |
| 32 blocks | 6 400 | 117 | 1.59 | 18 | 91% | 8% | 1% |
| 64 blocks, one part of 238 columns | 12 800 | 237 | 11.6 | 16 | 89% | 9% | 2% |
| blocks of 200 rows in pairs, 64 parts of 15 columns | 25 600 | 960 | 0.124 | 22, part by part | 78% | 17% | 5% |
| 256 parts | 102 400 | 3 840 | 0.490 | 21, part by part | 69% | 16% | 15% |

(The rows of Part 1 go on: 36 s at $3\times 10^{6}$ rows of 24 columns, 104 s at $10^{7}$, 360 s at $3\times 10^{7}$. The brief's case, the chain of 64 blocks at 18 s, is 11.6 s on this machine, and 9.6 s in Part 1's sweep, which goes on to 128 blocks: 88.9 s, 15 ns a row and squared column still, and a setup of 256 blocks foreseen at twelve minutes and not made.)

- **The setup costs 14 to 28 ns for every row of a part times the square of its columns** on these instances, a quarter of whose columns lie in the span of the others (a tenth of that where none does: *In parts*, below), on one thread: linear in the rows, quadratic in the columns of a part, and a sum over the parts, so that many small parts cost almost nothing and one wide part costs everything. A chain is one part: its setup grows with the cube of its length, every column taken against all the others over all the rows though it shares rows with its neighbours' only, and that, not its point (0.07 ms a block), is what keeps the fast form from long chains as it stands (*Blocks in a chain*, in Part 1). At the point's own rate on this host the same rows and columns are a Gram matrix in 4 to 8 ps: such a setup is two to seven thousand of a point's Gram matrices.
- **70% to 93% of it is what a covered column leaves outside the columns before it, taken in twice the precision** (`_covered`, `_few!`), and most of that is one product, $\mathbf{R}\mathbf{a}$ for coefficients $\mathbf{a}$ in two words: 54% to 90% of the setup by a profile that names it, where the setup takes a tenth of a second or more (the table below). The prototype takes that product by LinearAlgebra's generic method, Double64 term by term, at 6 ns an entry. It does **not** take it by the package's kernel `_addTwiceTimes!`, as this section said until 2026-12-28 (*Found on the way*, 13). A column joining the basis, the products in the working precision, is 6% to 17%.

**By the package's kernel, with nothing else changed.** `setupThroughKernel.jl` times the setup as it is, then defines `_covered` and `_few!` again in its own process, the same but for that product, which is the package's (`Quadratics._addTimes!`: the kernel for Float64 and Double64), and times it again. On the study's base the kernel is one thread; on the solve session's `52754e0` it takes its rows in pieces on the threads there are, four here (`results/setupThroughKernel-774b9b5.txt`, `-52754e0.txt`; each run alone on the machine; the shares are of a profile's samples):

| | rows | columns | as it is, s | its product, of the setup | by the kernel on one thread (`774b9b5`), s | times faster | by the kernel in pieces on four threads (`52754e0`), s | times faster |
|---|---|---|---|---|---|---|---|---|
| one block, 24 columns | 10 000 | 24 | 0.072 | 63% | 0.044 | 1.6 | 0.042 | 1.7 |
|  | 100 000 | 24 | 0.991 | 69% | 0.690 | 1.4 | 0.573 | 1.7 |
|  | 1 000 000 | 24 | 12.7 | 68% | 9.94 | 1.3 | 8.70 | 1.4 |
| one block of 2·10⁴ rows | 20 000 | 48 | 0.883 | 82% | 0.331 | 2.7 | 0.333 | 2.6 |
|  | 20 000 | 96 | 3.29 | 86% | 1.43 | 2.3 | 1.32 | 2.5 |
|  | 20 000 | 192 | 13.5 | 90% | 5.37 | 2.5 | 5.03 | 2.6 |
|  | 20 000 | 384 | 52.1 | 84% | 34.4 | 1.5 | 21.0 | 2.4 |
| a chain of blocks of 200 | 1 600 | 27 | 0.020 | 88% | 0.008 | 2.5 | 0.009 | 2.1 |
|  | 3 200 | 57 | 0.159 | 86% | 0.069 | 2.3 | 0.063 | 2.5 |
|  | 6 400 | 117 | 1.16 | 87% | 0.449 | 2.6 | 0.464 | 2.5 |
|  | 12 800 | 237 | 9.77 | 88% | 4.24 | 2.3 | 3.97 | 2.5 |
|  | 25 600 | 477 | 88.8 | 78% | 61.8 | 1.4 | 54.4 | 1.6 |
| pairs of blocks of 200 | 1 600 | 60 | 0.006 | 100% | 0.003 | 2.0 | 0.003 | 2.0 |
|  | 25 600 | 960 | 0.119 | 55% | 0.065 | 1.8 | 0.081 | 1.4 |
|  | 102 400 | 3 840 | 0.475 | 54% | 0.287 | 1.7 | 0.306 | 1.5 |

- **The setup is 1.3 to 2.7 times faster by the kernel**, with two lines changed in the prototype and none in the package. `solveFast`'s solution on either setup is the same to $`1.5\times 10^{-16}`$ of its size and within $`2.6\times 10^{-16}`$ of the package's `solve`, every one converged, with the same number of columns on the basis; the bases themselves are the same to Double64's rounding but where a covered column's remainder, which is rounding, joins as a column of its own (192 columns: coefficients apart by $`4\times 10^{-6}`$). The prototype's tests pass with it: `testsFast.jl` 228 of 228, and `tests.jl` the 167 of 168 that pass without it (`results/setupThroughKernel-tests-774b9b5.txt`; *Found on the way*, 14).
- **The kernel's threads then add less than the kernel did**: in pieces on four threads the setup is 6% to 17% shorter than with the one-thread kernel where its products have $2^{20}$ terms or more, the only ones taken in pieces, and 39% shorter at the widest block (21.0 s for 34.4 at 384 columns). The product is 16% to 39% of the setup once it is the kernel. What is left is the rest of a covered column, 30% to 56%: the subtraction $`\mathbf{u} - \mathbf{R}\mathbf{a}`$ and the norms, generic passes in two words over all the rows, and the products with $\mathbf{Q}$ in the working precision, each made again in every one of up to eight rounds; and a column joining, 10% to 28%. That loop is the prototype's to write: a kernel that returns what is left, with its norm, in the pass that forms it would take most of it.


**Which of it can run on devices: all of what costs.** The product in twice the precision as one kernel on the device (`timesInThreeWords` in `measureFanOut.jl`: each row's three words in one broadcast, every product a fused multiply-add with nothing added, so that the device's compiler has nothing to fuse) gives the package's bits exactly, on `JLArray` and on `CuArray`: none of $10^{7}$ rows differs. Its time against the package's kernel on the host, which is one thread at the base and takes a column at a time over all the rows (ms; the prototype's own product, the generic one, is 14.7 ms on the first shape, five times the package's kernel, and was not timed on the others):

| $\mathbf{M}$ | the package's kernel | ns an entry | the device's kernel | times faster | a plain product on the device |
|---|---|---|---|---|---|
| $10^{5}\times 24$ | 2.79 | 1.16 | 0.367 | 7.6 | 0.036 |
| $10^{6}\times 24$ | 37.9 | 1.58 | 2.87 | 13 | 0.231 |
| $10^{7}\times 24$ | 470 | 1.96 | 27.5 | 17 | 2.21 |
| $10^{6}\times 96$ | 109 | 1.13 | 11.3 | 9.7 | 0.833 |
| $10^{5}\times 960$ | 83.0 | 0.86 | 14.0 | 5.9 | 0.952 |

The device's kernel runs at 52 to 70 GB/s of $\mathbf{M}$, a twelfth of a plain product's rate there: on this card it is Float64 arithmetic, and bound by it.

**And on the host's threads, with the package's bits** (`results/twice-774b9b5.txt`). The kernel's sums are independent row by row, so the rows may be taken in any order: a copy of `_addTwiceTimes!`, its operations in its order for every sum, with the rows in pieces of 1 024 or 4 096 and all of a piece's columns before the next piece, on eight tasks (ms):

| $\mathbf{M}$ | the package's kernel | in pieces, one task | in pieces, eight tasks | times faster | the device's kernel |
|---|---|---|---|---|---|
| $10^{5}\times 24$ | 3.34 | 3.13 | 1.31 | 2.5 | 0.37 |
| $10^{6}\times 24$ | 36.3 | 29.6 | 13.6 | 2.7 | 2.92 |
| $10^{7}\times 24$ | 465 | 346 | 192 | 2.4 | 27.1 |
| $10^{6}\times 96$ | 104 | 90.8 | 27.2 | 3.8 | 11.1 |
| $10^{5}\times 960$ | 81.8 | 83.6 | 18.2 | 4.5 | 14.2 |

The bits are the package's in every line. (What this copy leaves on one thread is the package's splitting of $\mathbf{Y}$ into its words and their sum at the end, passes of their own over the rows; at 24 columns they are most of what is left.) So the kernel can be had 2.4 to 4.5 times faster on this host with no device and no change in any rounding, and 6 to 17 times on the device.

*Built since, and checked here.* The session on the solve has put the pieces into the kernel (`claude/epic-franklin-d2cv93`, `7e57caf`: a product of $2^{20}$ terms or more takes its rows 1 024 at a time on Julia's threads). On eight threads it takes 1.64, 19.0, 186, 31.7 and 19.1 ms on the five shapes above, 1.9 to 4.3 times faster than at the base, and within a quarter of this study's copy on eight tasks but at $10^{6}\times 24$ (19.0 ms for the copy's 13.9); that copy's bits are still the package's in every line (`results/twice-52754e0.txt`). It serves the package's own calls of the kernel, the errors of a refinement and the projections beside a wall's span. It does not reach the prototype's setup, whose product is not the kernel: the set `setup` on that commit has the base's seconds (12.3 s for 12.1 at $10^{6}\times 24$, 49.8 for 51.0 at 384 columns; a chain of 64 blocks at 9.7 s for 11.6, which is within what the same setup spreads over at the base, 9.6 s in Part 1's sweep; `results/setup-52754e0.txt`).

The other requests of the setup are a point's own: Gram matrices of resident columns, unweighted (*The steps in the package*, below).

**In parts** (`results/partial-774b9b5.txt`: one block of 20 000 rows, families of three columns of weight $10^{8}$ and a last quarter of weight $10^{6}$, random or in the span of the first; the setup of all of them against that of the first three quarters; s):

| columns | the last quarter | all | the first three quarters | so the last quarter costs | of all |
|---|---|---|---|---|---|
| 48 | random | 0.100 | 0.056 | 0.044 | 44% |
| 48 | in the first's span | 0.979 | 0.060 | 0.919 | 94% |
| 96 | random | 0.373 | 0.154 | 0.219 | 59% |
| 96 | in the first's span | 3.78 | 0.157 | 3.62 | 96% |
| 192 | random | 1.01 | 0.631 | 0.380 | 38% |
| 192 | in the first's span | 15.0 | 0.517 | 14.5 | 97% |

- **It can be made in parts**: the heavier families are taken first, and their part of the basis is the same to the last bit whether the lighter quarter follows or not (every line). A setup that keeps it and remakes only what was rewritten is the same setup.
- **What that saves is what the kept columns cost, and the cost is in the covered ones.** Independent columns cost 1.4 to 2.2 ns a row and squared column; with a quarter of the columns in the span of the others the setup costs ten times that, and all of the difference is that quarter. (The instances of the first table have covered columns too, a quarter of them in the single blocks, which is why they cost 14 to 28 ns.) So for a dual solve, which rewrites about a quarter of its columns at every outer step: if the rewritten columns are independent of the kept ones, keeping the basis saves half of a cheap setup; if they are covered by them, as stiff columns that depend on each other are, it saves 3% to 6%, and what has to be fast is the product in twice the precision itself.

**At the target.** By the rate above a setup of $10^{9}$ rows with ten columns in one part is 1 700 s on one thread of this host as the code stands, and it is the fixed cost that Sean said he can live with. It need not be that long: the product is a sum over rows like a point's, so it fans out by the same runs of rows over the same workers, on the host's threads or on devices, and what then remains is what the table above has beside the kernel, a third to a half of the setup in passes of two words and a point's own products, which fan out the same way once they are written as requests on runs of rows.

### 7. Beside the hierarchy

**$N$ programs with a device each against one program over $N$ devices: not measured, because this machine has one device.** What was measured is the half of it that one device can show: $N$ programs on the *same* device, their points one after another and at once, a task each (`results/beside-774b9b5.txt`; one block of 24 columns, one round, the machine alone; points a second).

| rows a program | one program, ms a point | 8 programs one after another | 8 at once | gain |
|---|---|---|---|---|
| the device, $10^{4}$ | 0.51 | 2 070 | 7 230 | 3.5 |
| $10^{5}$ | 1.02 | 1 110 | 1 870 | 1.7 |
| $10^{6}$ | 6.12 | 167 | 188 | 1.13 |
| $3\times 10^{6}$ | 17.1 | 59.5 | 62.6 | 1.05 |
| the host, a thread a program, $10^{4}$ | 0.64 | 1 230 | 4 900 | 4.0 |
| $10^{5}$ | 7.69 | 119 | 261 | 2.2 |
| $10^{6}$ | 95.1 | 10.8 | 20.0 | 1.9 |

(With 2 and 4 programs the gains at $10^{4}$ rows are 1.3 and 2.3 on the device. The host's lines took their units whole; in pieces that stay in the cache they would be bound by its memory later. *Columns on the host*.)

- **One program of $10^{6}$ rows of 24 columns fills this device in time.** Its columns are 0.2 GB, a hundredth of the card's memory; from there to about 20 GB, where it stops fitting, a program has the device to itself and gains nothing from company (1.05 to 1.13 times with eight at once).
- **Small programs fill a device by their number, and not as tasks.** Eight programs of $10^{4}$ rows at once give 3.5 times the points of eight in turn, because a point of that size is launches and reads, 0.5 ms of latency with the device idle in between. Tasks overlap that latency; one batch removes it (question 4): the hierarchy's many small programs on a device should be stacked along a third dimension and solved in the same launches, which is the same change as for the many small parts of one program.

**At what size a single program needs more than one device, and whether the two ask for the same devices.**

- *By memory.* A program needs a second device when its vectors and columns do not fit on one: about 20 GB here, $10^{8}$ rows of 24 columns in Float64; 180 GB on a B200, $10^{9}$ rows with 14 columns (question 5). At the target, $10^{10}$ variables, one vector is 80 to 160 GB: a single program is over all the node's devices before it has a column.
- *By time.* A program gains from a second device when it fills one, from $10^{6}$ rows of 24 columns on this card. A Blackwell's arithmetic in Float64 is eighty times this card's and its memory nine times as fast (NVIDIA's figures; not measured), against the same launch latency: the size that fills one is ten to eighty times larger there, $10^{7}$ to $10^{8}$ rows of 24 columns, 2 to 20 GB of its 180.
- *So there is a window in which neither asks for the other's devices*: programs that fill a device in time and fit in its memory, a factor of a hundred in size on this card and about ten on a B200. In it the hierarchy's $N$ programs take a device each, and fanning one of them out would only take devices from the others: the work is the same, and the fanned-out program pays its host's share on top (question 1).
- *Below the window* both want the same thing, many programs or parts on one device, in batches.
- *Above it* a program does not fit a device, and the fan-out is not a choice. This is where the two compete: a program that needs all eight devices leaves none for the hierarchy's others, and the hierarchy's schedule has to know a program's footprint before it places it. `footprint(setup)` is that number, and it is known when the setup ends.

What would change this on real hardware and was not measured: several devices at once (the host's task a device and its share of the host's memory traffic), and links shared between devices where columns are streamed.

## Columns on the host: the toggle, and what it can keep

Sean's direction during the session (2026-12-27): the columns will have to live on the host at larger sizes; the placement should be a size-dependent toggle (as much as possible on the device while the problem fits, page-locked memory transferred in pieces when it does not), decided from what the setup knows of the problem's size and what Julia can read of the device; Float32 where possible, with extended precision kept to small computations that may as well run on the host; and an RTX 3090 Ti stands for the low end of a serious user's hardware. The prototype has all of it now, and this is what the measurements say of it.

### Three rates decide

On this machine (`results/crossing-774b9b5.txt`; the last line from `deviceTests/logs/session-2026-12-27/scripts/linkTest.jl`, run alone):

| | GB/s |
|---|---|
| a copy within the device (2 GiB) | 445, which is 890 of memory traffic |
| host to device, page-locked memory | 12.3 to 12.5 |
| device to host, page-locked | 11.6 to 11.8 |
| host to device and back, pageable memory | 10.0 to 10.2 and 9.5 to 9.8 |
| the host's own copy, one thread and eight | 22.8 and 28.5, which is 46 and 57 of traffic |

A kernel on one entry, waited for, costs 4.4 µs at least and 5 µs in the median; a small array read back or sent, 4 to 5 µs; the package's product of 24 × 24, 24 µs in Float64 and 15 µs in Float32; a wait with nothing pending, 0.2 µs.

- **The link carries 12.4 GB/s**, 1/70 of the device's own memory and a quarter of the host's. It is the same from a Julia array registered with the driver (`CUDA.pin`) and from memory that the driver allocated page-locked itself, and the same in panels of 64 MiB as in one piece; page-locking is worth 23% over pageable memory. The driver reports the link at generation 4 with 16 lanes while it carries this, which is 40% of such a link's nominal 31.5 GB/s. I did not find what holds it there.
- **So where the columns live decides a point's time before anything else does.** Columns on the device are read at 890 GB/s; columns on the host reach it at 12.
- **A byte of columns is worth $m/4$ flops to the Gram matrix** in Float64 ($2m^{2}$ flops for a row of $8m$ bytes; $m/2$ in Float32) and a quarter of a flop to a pass over the rows. That turns each rate into arithmetic: the link feeds a device's Gram matrix $3.1\,m$ Gflop/s in Float64, 74 at 24 columns and 1 190 at 384. This card's Float64 (about 500 Gflop/s) is passed from 160 columns on, its Float32 (17 000) only from 2 700: below those a streamed Gram matrix waits for the link, above them for the arithmetic.

**The host's own rate is the fourth number, and it depends on the panel** (`results/hostPanels-774b9b5.txt`: stage A and the rows of stage B on the host's eight threads, a task a thread on rows of its own, for 9.2 GB of columns in Float64 and 4.6 GB in Float32; the weighted columns formed a panel at a time):

| | stage A at its best panel | in panels of 34 MB | the two in Gflop/s | the rows of stage B |
|---|---|---|---|---|
| $4.8\times 10^{7}\times 24$, Float64 | 0.23 s: 40 GB/s of columns (33 kB) | 0.70 s: 13 GB/s | 250 and 83 | 0.19 s: 49 GB/s |
| Float32 | 0.11 s: 41 GB/s (33 kB) | 0.34 s: 13 GB/s | 510 and 170 | 0.093 s: 50 GB/s |
| $1.2\times 10^{7}\times 96$, Float64 | 0.50 s: 19 GB/s (130 kB) | 0.88 s: 10 GB/s | 450 and 250 | 0.17 s: 55 GB/s |
| Float32 | 0.24 s: 19 GB/s (130 kB) | 0.42 s: 11 GB/s | 930 and 530 | 0.084 s: 55 GB/s |
| $3\times 10^{6}\times 384$, Float64 | 1.77 s: 5.2 GB/s (520 kB) | 2.28 s: 4.0 GB/s | 500 and 390 | 0.17 s: 54 GB/s |
| Float32 | 0.85 s: 5.4 GB/s (520 kB) | 1.11 s: 4.1 GB/s | 1 040 and 800 | 0.086 s: 54 GB/s |

(Panels from 32 kB to 134 MB were run. The best is within a fifth of its rate from 33 kB to 520 kB, but for panels of ten rows of 384 columns, which lose a third; from 2 MB up the rate falls to the second column's.)

- **A panel that stays in a core's cache is read from memory once; a larger one about five times** (the columns for the broadcast, the weighted panel written and read back, both again for the product). At 24 columns that is 40 GB/s against 13: three times. The host's lines of the earlier sections, and those of the next two tables that do not say otherwise, took their units whole or in panels of megabytes, and are that much too slow: with pieces of 256 to 1 024 rows the prototype's point on the host's eight workers at $10^{7}\times 24$ takes **93 ms with no round and 148 ms with one, where taken whole it takes 203 and 341** (9.0 and 14.4 ms at $10^{6}$ rows for 19.3 and 29.8).
- **In Float64 this card has no more arithmetic than the host's eight cores**: 500 Gflop/s on the host at 384 columns against 245 to 560 on the device by the product's shape (*Found on the way*, 3), and 250 against 270 to 330 at 24 columns, where the host is bound by its memory. What the device has over the host is its memory's rate, 890 GB/s against 50, and its Float32, 17 000 Gflop/s against 1 040.
- **So the link is slower than the host's own threads for every stage in Float64**: 12.4 GB/s of columns against 40 (24 columns), 19 (96) and 5.2 (384, where the device's own arithmetic holds a streamed stage A to 4.2) for the Gram matrix, and against 50 for the rows. Only a Gram matrix in Float32 of more than about 150 columns crosses faster than the host forms it: 12.4 GB/s of Float32 columns against 5.4 at 384.

### What was built

In `fanOut.jl`:

- **Columns streamed** (`streamed = true`, `lock = CUDA.pin`): a unit's columns stay on the host in page-locked panels of `panel` rows and pass through the device one panel at a time; its vectors stay on the device. Every stage takes each panel once and does all of its work on it while it is there, so a point is two crossings of the columns (the Gram matrix, the rows) and one more a round, and nothing of the rows' size comes back.
- **The same bits wherever the columns live.** Taken by the same panels, columns on the host and columns on the device give the same point to the last bit, on `Array`, `JLArray` and `CuArray` (tests). On the device this needed one thing: a panel of resident columns is copied to the place where a streamed one lands before the product, because cuBLAS's product of a run of rows inside a larger array does not round as that of the same rows in an array of their own (one of four test quadratics differed in the last bit until then).
- **A budget decides** (`budget`, with `footprint(setup; ...)`): what a fan needs is known from the setup before anything is moved, as bytes of vectors, of panel buffers and of columns; the caller reads what the device has free (`CUDA.free_memory()`) and passes a share of it. The vectors and buffers are counted first, then as many runs' columns as fit stay on the device, the largest first, and the others are streamed. A run is a run of rows, so a block that does not fit is part resident. The point's bits do not depend on the budget (test).
- **The next panel copied ahead** (`ahead = true`): a task of its own copies panel $p + 1$ while the stage works on panel $p$, with two places to land in.
- **The Gram matrix in Float32** (`gram = Float32`): stage A reads a Float32 copy of the columns and returns $\mathbf{G}$ and $\mathbf{h}$ to that rounding; the rounds, whose residuals are of the columns as given, in Float64, bring the point back. `predict = true` spares the round that only confirms.
- **The host's own units** (`overflow = :host`): the runs that the budget does not hold stay on the host with their vectors, as units of host workers, beside the device's, and are taken `hostPanel` rows at a time, a size of their own.

### What a point costs by where its columns live

`results/hosted-774b9b5.txt`: the machine alone, 8 Julia threads, Float64 unless said, the least of up to seven warm calls, in ms. "No round" and "one round" are refinement rounds; the Gram matrix in Float32 takes two rounds, the second predicted to be the last.

| | $10^{6}\times 24$ | $10^{7}\times 24$ | 32 blocks of $10^{5}$ rows in pairs | $10^{5}\times 96$ | $10^{5}\times 384$ |
|---|---|---|---|---|---|
| columns on the device, no round | 4.94 | 45.9 | 17.9 | 20.8 | 1 036 |
| one round | 6.05 | 54.6 | 21.6 | 20.9 | 1 036 |
| Gram matrix in Float32 | 3.74 | 32.6 | 15.8 | 14.2 | 970 |
| columns from the host, no round | 36.9 | 367 | 81.7 | 31.6 | 1 061 |
| one round | 53.9 | 534 | 118 | 40.6 | 1 068 |
| Gram matrix in Float32 | 60.3 | 596 | 128 | 38.0 | 1 031 |
| the host's eight workers, units whole, no round | 19.3 | 203 | 42.3 | 25.8 | 1 018 |
| one round | 29.8 | 341 | 70.1 | 28.3 | 1 032 |
| the host's eight workers, in pieces of 1 024 rows, no round | 9.4 | 95 | 21.9 | | |
| one round | 14.5 | 148 | | | |

(The last two columns carry 13 ms and 920 to 960 ms of the host's cores in every line: question 1. The lines in pieces are from `results/hostPanels-774b9b5.txt` and `results/shared-774b9b5.txt`; the empty places were not run.) The stages at $10^{7}\times 24$, in ms:

| | Gram matrix | rows | rows with the round's products | a round |
|---|---|---|---|---|
| columns on the device | 42.7 | 2.6 | 7.9 | 3.3 |
| the same, Gram matrix in Float32 | 7.1 | | | |
| columns from the host | 203 | 163 | 168 | 164 |
| the same, Gram matrix in Float32 | 87 | | | |
| the host's eight workers | 160 | 42 | 128 | 52 |

and the Gram matrix alone at $10^{5}\times 384$: 77.5 on the device in Float64 and 2.9 in Float32; 90.4 and 15.9 from the host; 85 on the host's eight workers.

### The toggle, measured

`results/toggle-774b9b5.txt`: a fan placed by a budget, the machine alone, 8 Julia threads, the least of up to seven warm calls, in ms. First one block of $10^{7}$ rows and 24 columns in runs of $2^{20}$ rows and panels of $2^{18}$ (50 MB), Float64, no round. `footprint` gives 0.64 GB of vectors, 1.63 GB of panel buffers and 1.92 GB of columns against 22.3 GB free on the device, so the toggle's own answer is the first line; the others are budgets set by hand to a share of that need.

| columns on the device | the others streamed | streamed, the next panel copied ahead | columns that crossed, GB | | columns on the device | the others on the host's eight workers |
|---|---|---|---|---|---|---|
| all | 57.5 | 57.3 | 0 | | | |
| 73.4% | 140 | 131 | 1.02 | | 83.9% | 67.5 |
| 47.6% | 218 | 202 | 2.01 | | 52.4% | 105 |
| 21.0% | 303 | 275 | 3.04 | | 26.6% | 146 |
| none | 365 | 333 | 3.84 | | none | 228 |

(The two halves have different shares because a unit left to the host is counted whole, its vectors with it.) The other quadratics, at the two ends:

| | all on the device | none: streamed | streamed, copied ahead | none: the host's eight workers |
|---|---|---|---|---|
| $10^{7}\times 24$, Gram matrix in Float32, two rounds | 51.7 | 597 | 568 | 528 |
| 32 blocks of $10^{5}$ rows in pairs, 16 parts | 17.7 | 81.7 | 81.7 | 42.4 |
| $10^{5}\times 384$ | 1 034 | 1 052 | 1 056 | 1 044 |
| $10^{5}\times 384$, Gram matrix in Float32, two rounds | 979 | 1 026 | 1 034 | 1 054 |

- **A point's time is its time with the columns resident, plus the bytes that cross at the link's rate.** Every streamed line of every case is the first line plus 80 to 82 ms a GB of columns crossed (12.2 to 12.5 GB/s): 81.0, 79.9, 80.9 and 80.0 at the four shares above, 81.1 with the Gram matrix in Float32, 82.3 for the pairs. So the toggle's cost is known before anything is moved: `footprint` gives the bytes that will not fit, the stages give the crossings (two a point, one more a round), and the link's rate is one number of the machine.
- **Copying the next panel ahead takes a tenth off the crossing** (72 ms a GB in place of 80), 7% to 9% of a point: the device's work on a panel hides behind the copy of the next. It needs more than one panel a unit: the pairs' units are one panel each, and gain nothing (the prototype copies ahead within a unit only).
- **When everything fits, the fan placed by a budget is a quarter slower than whole units**: 57.5 ms against 45.9 (and 51.7 against 32.6 with the Gram matrix in Float32). Resident columns are taken by the same panels as streamed ones, each copied to the landing place first, so that the point's bits do not depend on the budget; about two thirds of the difference is those copies. That is a choice for the package to make knowingly: the same bits on any device, or whole units where all fits.
- **For what does not fit, the host's workers beat the link at 24 columns** (228 ms against 333 with nothing on the device, 105 against 202 with half), and at 384 columns the two are level and both are hidden behind the host's cores. These host lines took their units whole, and had a host worker on every thread, which leaves none to drive the device; in pieces that stay in the cache the host alone takes 93 ms, a quarter of the streamed 333, and the next table has the mix measured properly.

**The rows shared between the device and the host's cores** (`results/shared-774b9b5.txt`: the device's units whole, the host's on eight workers in pieces of 1 024 rows (256 at 96 columns), nine threads so that one is left to drive the device; by the share of the columns given to the device; the least and the median of up to fifteen warm calls, ms):

| columns on the device | $10^{7}\times 24$ | the same, Gram matrix in Float32, two rounds | 32 blocks of $10^{5}$ rows in pairs | $10^{6}\times 96$ |
|---|---|---|---|---|
| all | 49.4, 49.5 | 47.9, 48.1 | 17.7, 17.9 | 86.4, 92.0 |
| 90% | 46.5, 47.3 | **44.6**, 45.4 | 16.1, 16.4 | 79.5, 81.5 |
| 80% | 45.5, 46.6 | 45.9, 47.0 | 15.7, 16.2 | 74.1, 76.2 |
| 70% | **45.2**, 46.6 | 63.3, 65.6 | 15.3, 15.9 | 68.6, 70.6 |
| 60% | 47.7, 49.5 | 83.4, 86.6 | 14.9, 15.4 | 63.7, 64.9 |
| 50% | 52.1, 57.1 | 102, 104 | **14.7**, 15.5 | 59.3, 62.8 |
| 40% | 60.6, 66.1 | 121, 125 | 15.9, 18.0 | **57.5**, 68.4 |
| 20% | 80.5, 89.2 | 153, 162 | 19.7, 21.6 | 78.5, 84.4 |
| none | 98.0, 110 | 192, 199 | 21.9, 24.2 | 82.0, 97.4 |

(Runs of $2^{17}$ rows, $2^{14}$ at 96 columns: 77 units for the first two columns, which costs the device 3.5 ms against one unit of $10^{7}$ rows, and 15 ms where two rounds follow.)

- **In Float64 the host's eight cores and this card are peers.** At 96 columns the host alone is as fast as the device alone (82 ms against 86: the device's product of 96 by 97 columns is on cuBLAS's slow side), and the two together are half again as fast as either, 57.5 ms. For the pairs the mix gains 17%.
- **At 24 columns one split for every stage gains 8%, because the stages want different splits.** The Gram matrix, which is arithmetic, falls from 45 ms to 29 with 40% of the rows on the host; the rows of the solution, which are memory, rise from 3.8 ms to 18, since the host reads its memory at a twentieth of the device's rate. With the columns in both places, the Gram matrix shared and every pass on the device, the same numbers give about 33 ms for 49: not built.
- **With the Gram matrix in Float32 the device wants all of the rows**: its arithmetic there is ten to sixteen times the host's, and every row given to the host costs.

### Columns that the device cannot hold

`results/beyond-774b9b5.txt`: one unit of 23.0 GB of columns, page-locked on the host in panels of 201 MB, with its vectors on the device (7.6 GiB at 24 columns), in seconds:

| | stage A | stage B | a round | a point, no round |
|---|---|---|---|---|
| $1.2\times 10^{8}\times 24$, Float64 | 2.38 | 1.96 | 1.91 | 4.34 |
| the next panel copied ahead | 1.86 | 1.86 | 1.86 | 3.73 |
| Gram matrix in Float32 | 1.02 | 1.96 | 1.91 | |
| Float32, copied ahead | 0.93 | 1.86 | 1.86 | |
| the host alone, eight threads, panels of 201 MB | 2.13 | 1.04 | | |
| $7.5\times 10^{6}\times 384$, Float64 | 6.45 | 1.94 | 1.89 | 8.39 |
| the next panel copied ahead | 5.46 | 1.86 | 1.86 | 7.32 |
| Gram matrix in Float32 | 1.10 | 1.94 | 1.89 | |
| Float32, copied ahead | 0.94 | 1.86 | 1.86 | |
| the host alone, eight threads, panels of 100 MB | 6.9 to 7.6 | 0.40 | | |

Copied ahead, every stage that is not bound by arithmetic takes 1.86 s: 23.0 GB at 12.37 GB/s, the link and nothing else. (The host's lines here took panels as large as the device's. At the rates of the table of panels above, in panels that stay in the cache, the host alone would take 0.6 s and 0.5 s for the two stages at 24 columns and 4.4 s and 0.4 s at 384: not run at this size.) Several points' Gram matrices in one crossing (the trial points of a line search, the shifts of a count), each panel sent once and weighted for each point, in seconds a point:

| | 1 point | 2 | 4 |
|---|---|---|---|
| $1.2\times 10^{8}\times 24$, Float64 | 2.37 | 1.44 | 0.97 |
| Float32 | 1.00 | 0.53 | 0.30 |
| $7.5\times 10^{6}\times 384$, Float32 | 1.08 | 0.61 | 0.38 |
| Float64 | 10.9 | 10.0 | 9.5 |

(The last line is bound by arithmetic, and by a slow path of cuBLAS on top: its product has a result of 384 columns, which this card forms at half the rate of stage A's 385. *Found on the way*, 3.)

And where the diagonal is constant on cells of rows (`results/cells-774b9b5.txt`): the cells' own Gram matrices $`\mathbf{G}_{c} = \mathbf{R}_{c}^{\dagger}[\mathbf{R}_{c}\ \mathbf{b}_{c}]`$ are formed once, in one batched product (37 to 60 ms here), and a point's $\mathbf{G}$ and $\mathbf{h}$ are $`\sum_{c}\mathbf{G}_{c}/\delta_{c}`$ with no pass over the rows, to $`8\times 10^{-15}`$ of stage A's:

| | the cells' matrices | a point's $\mathbf{G}$ and $\mathbf{h}$ from them, host | device | stage A over the rows, device |
|---|---|---|---|---|
| $10^{7}\times 24$ in 100 cells of $10^{5}$ rows | 0.5 MiB | 0.004 ms | 0.018 ms | 42.5 ms |
| $10^{4}$ cells of 1 000 rows | 46 MiB | 0.83 ms | 0.081 ms | 42.5 ms |
| $10^{5}$ cells of 100 rows | 458 MiB | 11.2 ms | 0.57 ms | 42.4 ms |
| $10^{6}\times 96$ in 100 cells of $10^{4}$ rows | 7.1 MiB | 0.054 ms | 0.033 ms | 69.4 ms |
| 1 000 cells of 1 000 rows | 71 MiB | 1.12 ms | 0.111 ms | 69.3 ms |

### What these say

1. **Resident columns are the gain.** With the columns on the device a point at $10^{7}\times 24$ takes 45.9 ms in Float64 and 32.6 ms with its Gram matrix in Float32; the host's eight threads at their best take 93 ms; and with the same columns streamed it takes 333 to 367 ms. The toggle's first rule is the one Sean gave: keep on the device all that fits.
2. **A crossing costs its bytes over 12.4 GB/s, whatever is done with the panel**, and with the next panel copied ahead it costs nothing more than that. Stage B from the host takes 163 ms where the device takes 2.6 ms and the host's threads 42 ms: for a pass that is bound by memory, the host is nearer to its own memory than the device is.
3. **So the crossings are what to save**, in this order:
   - *No round.* With the Gram matrix in Float64 a point needs none: on 300 quadratics whose terms cancel, no solution is off by more than $10^{-13}$ without one (`results/rounds-774b9b5.txt`, below). A point is then two crossings, not three.
   - *Several points a crossing.* Four points' Gram matrices in one crossing cost 0.97 s each where one costs 2.37 s, and 0.30 s each in Float32: the crossing is shared, and at 24 columns the arithmetic is nearly free.
   - *Half the bytes.* The Gram matrix in Float32 crosses in 0.93 to 1.02 s where Float64 takes 1.86 to 2.38 s; but it costs two rounds in Float64, each a crossing, so with one point a crossing it loses (596 ms against 367 ms at $10^{7}\times 24$). It wins where the device's arithmetic binds and not the link: from about a hundred columns on this card (stage A at 384 columns: 0.94 s against 5.46 s, and against 6.9 s on the host alone), and with several points a crossing.
   - *None at all*, where the diagonal is constant on cells of rows: the Gram matrix of a point is then a sum of small matrices, 0.02 to 0.6 ms on the device for $10^{2}$ to $10^{5}$ cells where a pass takes 42 ms resident and 1.9 s streamed at twelve times the rows. The cells' matrices cost $m(m+1)$ numbers a cell, so the lever is for cells of many more rows than columns: multipliers by region, at the coarse levels of the hierarchy. Stage B still reads the columns once; where only the dual value and its gradient by cells are wanted, they too follow from the cells' matrices ($`\lVert\mathbf{y}_{c}\rVert^{2}`$ is a quadratic form of $`\mathbf{G}_{c}`$ in $\boldsymbol{\gamma}$), which the prototype does not do.
4. **Panels of 16 MB and more reach the link's rate**; smaller ones lose a fifth of it (`results/hosted-774b9b5.txt`, panels of $2^{16}$ to $2^{20}$ rows).

### Float32, and where extended precision is needed

| the errors of $\mathbf{x}$ on 300 hard quadratics, Float64 data | off by more than $10^{-13}$ without a mark | median, in $\varepsilon$ | worst | rounds made, median and most |
|---|---|---|---|---|
| Gram matrix in Float64, no round | 0 | 0.49 | $`4.4\times 10^{-14}`$ | 0, 0 |
| one round | 0 | 0.31 | $`3.0\times 10^{-14}`$ | 1, 1 |
| six at most | 0 | 0.31 | $`1.2\times 10^{-14}`$ | 1, 4 |
| Gram matrix in Float32, no round | 300 | $`1.5\times 10^{8}`$ | $`4.4\times 10^{-5}`$ | 0, 0 |
| one round | 30 | 35 | $`1.9\times 10^{-9}`$ | 1, 1 |
| two rounds | 0 | 0.32 | $`6.0\times 10^{-14}`$ | 2, 2 |
| six at most | 0 | 0.32 | $`5.0\times 10^{-15}`$ | 3, 6 |
| six at most, the last predicted | 0 | 0.32 | $`1.4\times 10^{-14}`$ | 2, 3 |

(`results/rounds-774b9b5.txt`: `measureFanOut.jl`'s hard quadratics, weights over 18 orders, 200 to 1 200 rows, against exact solutions in BigFloat; host arrays. None is marked in any line.)

- **Float32 is for the Gram matrix, and it works on the hard cases.** A Gram matrix to $10^{-7}$ gives a point to $10^{-7}$; each round in Float64 shrinks the error by four to seven orders, and two bring every one of the 300 back to the rounding of Float64. This is iterative refinement with the factorization in the lower precision, and it holds here because the fast form has already taken the cancellation out of the small system: what is left is well conditioned.
- **What it buys is this card's arithmetic.** On the device the Gram matrix is 6 times faster in Float32 at 24 columns and 27 times at 384 (the tables above), and a whole point with resident columns 1.3 to 1.7 times faster at 24 columns. On a card whose Float64 is half its Float32 the same switch buys at most a factor of two on one stage and still costs the rounds: there it is not worth having.
- **Extended precision is needed for the cores and nothing else**, as the fast form found on the host: twice the precision for 236 of 632 clusters on the hard set, small matrices, on the host. That is the right place for them on a low-end card, whose Float64 is already the slow path, and it is where the time goes once the rows are fast (question 1): the lever there is the host's code, not the device.
- **Storage in Float32** is a different switch from arithmetic in Float32, and the larger one at the target: it doubles what a device holds and halves every crossing. It is open only to columns whose data are single precision to begin with; rounding a Float64 column changes the program by $`6\times 10^{-8}`$ of the column. The prototype does not have it. Its stages would not change: a panel is widened on the device, where memory traffic is cheap, and the Gram matrix is taken from the narrow one.

### What the toggle should be

1. **Before anything is moved**, `footprint` of the setup against what the device has free (`CUDA.free_memory()`, less a margin; the measurements took 90% of it). Both are known when the setup ends: the bytes of the vectors, of a panel's buffers and of each run's columns.
2. **All fits: whole units on the device**, no panels (45.9 ms where the panelled fan takes 57.5). This is the case for every size up to about 20 GB of columns and vectors on this card.
3. **It does not all fit: the vectors first**, then as many runs' columns as fit. The vectors are $2 + 6k$ against the columns' $m$, and with them resident nothing of the rows' size ever comes back. A point then costs what it costs resident plus the missing bytes over the link's rate for each crossing, which the toggle can state before it starts.
4. **Where the device's arithmetic is no better than the host's** (Float64 on a card like this one), the host's workers take a share of the rows even when everything fits: the share that makes both finish together, a third at 24 columns and more than half at 96 here. Better, by stage: the Gram matrix shared, the passes on the device.
5. **For the runs that do not fit, the choice is between the link and the host's own threads, and it is a comparison of two numbers a stage**: the link's bytes a second (with the device's arithmetic, where that is less) against the host's, each known for the machine and the unit's columns. On this machine the host's threads win in Float64 at every number of columns, three to four times at few, and the units that do not fit should be the host's own, in pieces that stay in a core's cache. Streaming, in page-locked panels of 16 MB or more with the next copied ahead, is for the Gram matrix in Float32 of more than about 150 columns, and for hosts whose threads cannot keep up with their links.
6. **No round unless the status asks for one**; the Gram matrix in Float32 only where the device's Float64 is the bound; and where the diagonal is constant on cells, no pass at all.

**On a node of Blackwells every one of these rates changes, and the rule does not.** None of it was measured; this is arithmetic on published figures, to show what the toggle is worth there. A DGX B200 has eight devices of 180 GB whose memory runs at 8 TB/s each and whose Float64 is 40 Tflop/s, a host of two 56-core processors with 2 TB and sixteen memory channels (nominally 700 GB/s; a few hundred in use), and a link to each device that is nominally 63 GB/s if it is PCIe generation 5 with 16 lanes (this machine's link carries 40% of its nominal rate). Take a program at the target that just fits: $10^{10}$ variables in ComplexF32, 80 GB a vector, eight working vectors and eight dense columns, 1.28 TB of the node's 1.44.

| its eight columns, 640 GB | a stage of a point | bound by |
|---|---|---|
| on the devices | 15 to 70 ms | the devices' memory at 64 TB/s: the columns read little more than once for the rows and, as on this card, up to seven times for the Gram matrix; its arithmetic, $`6\times 10^{12}`$ flops at 640 Tflop/s in Float32, is 9 ms |
| streamed over the eight links | 1.3 s at the nominal rate, 3.2 s at 40% of it | the links |
| on the host's threads | 1.5 to 3 s | the host's memory |

So there a point is tens of milliseconds with its columns resident and seconds without, twenty to two hundred times where this machine has seven, and the two ways of not being resident are level, both bound by what the host's memory can deliver. What follows for the design is the reverse of this card's lesson: at the target nothing that a point reads at every stage can be allowed to live on the host. What does not fit has to be made to fit (single precision, columns held as what they are built from, families that act by rules) or kept out of the point's stages (cells; a Gram matrix kept from one point to the next where the diagonal moves on few rows), and the stream is for the setup and for what is touched once.

## A page for the plan's §5.11

Written to stand in §5.11 in place of its *To find out*, with this README behind every number. The plan's five questions are the brief's 1, 2 with 3, 4, 6 and 7; 5 is the brief's own.

**Measured** on 2026-12-27 at `774b9b5`, on one desktop: an i9-12900K (eight performance cores) and **one** RTX 3090 Ti, a consumer card whose Float64 is a thirtieth of its Float32. Nothing here was measured on several devices or on a Blackwell; where a statement is about them it is an argument from these numbers and from NVIDIA's published ones, and says so.

**1. The serial share: settled for the form, not for its code.** With the rows on a device the host's part of a point is 1% at $10^{7}$ rows of 24 columns and 5% at $10^{6}$, which bounds eight devices at 7.5 and 6.0 times. It is 63% to 97% where one cluster has 96 to 768 columns on $10^{5}$ rows, and there it is all the cores in twice the precision, $16\ \text{ns}\cdot m_{c}^{3}$ as the fast form stands: its factorization is a third to a sixth of that (3 to 12 $\text{ns}\cdot m^{3}$ where a plain LU in twice the precision takes 1.9, and 20 ms for 298 at order 384 with its steps as broadcasts of two words on the device), and the rest is the core's formation in Double64. The dense factorization of a part's small system is $0.7\,P/n$ of its Gram matrix's time and bounds nothing while a part is tall. What bounds a fanned-out solve is the columns of one cluster against its rows: $n \gtrsim 43\,000\,m_{c}$ for eight devices to give six, until the cores are rewritten.

**2. The unit: settled.** A run of rows of one block of one part. A part is what the host solves and a block is what the layout names; a device is given the rows that fit on it. A point is three requests of each run (the weighted Gram matrix with the right-hand side beside the columns; the rows of the solution; a correction), with $m(m+k)$ numbers up and $mk$ down a run and nothing that grows with the rows: 22 launches and 7 transfers on one block where the package's solve has 222 and 89. The same bits on any number of workers once the run length is fixed. At $10^{7}$ rows of 24 columns: 46 ms a point on the device with no round and 54 with one, 93 and 148 ms on the host's eight threads, against 442 ms for the package's solve on the same device and 11.1 s on the host. **Several devices: not settled, because the machine has one.** Their scaling is argued as $T(W)\approx T_{\text{rows}}/W + T_{\text{host}} + T_{\text{fixed}}$ from what one device and the host's threads show: 7.1 times on eight at $10^{7}$ rows, 4.4 at $10^{6}$.

**3. Precision on the device: settled.** A device's Gram matrices are at the rounding of their terms (5 $\varepsilon$ of them at most, the host's 14), and a sum made in runs is the most accurate of all. Nothing that a point needs has to be formed in twice the precision on a device: on 300 quadratics with every hard feature of the fast form, in Float64 and in Float32, the fanned-out points on the device are `solveFast`'s, none off by more than $`3.2\times 10^{-14}`$ in Float64 or $`1.4\times 10^{-7}`$ in Float32, and none marked. The cores need twice the precision (236 of 632 clusters there), on the host. The Gram matrix alone may be formed in Float32 with the rounds in Float64: two rounds return all 300 to Float64's rounding, and on this card that stage is 6 to 27 times faster. On a card whose Float64 is half its Float32 it buys at most two on one stage and costs the rounds.

**4. The small system: settled for the dense one; its fronts not.** It stays on the host. Dense, it is never the bound of a tall part (above). By the block plan's band a chain's system is 0.5 ms at order 4 000 where dense is 183 ms, and from a few hundred blocks the dense one would be the larger part of a chain's point. The package's own solve has it already: `:auto` takes a chain as one chunk, and its direct solve grows with the cube of the chain from 128 blocks of 200 rows, 9.9 s at 1 024 and 67 s at 2 048, on the host and on the device alike, two thirds to three quarters of it the factored part's scale, taken from all the eigenvalues of a banded matrix of the order of the chain's columns (*Found on the way*, 12); **whether its fronts fan out is not settled, because** a chain's band of 5 to 12 leaves nothing to fan out and no instance here has wide fronts. The parts' small systems are independent and fan out over the host's tasks (2.2 to 4.3 times on eight). cuSOLVER's symmetric indefinite factorization is slower than the host's up to order 3 000 and 2.2 times faster at 8 192. Many small parts on a device have to be one batch: 57 to 80 times faster than a launch a part for parts of 400 rows, which brings the device level with the host's threads in Float64 and 3.5 times ahead in Float32.

**5. Memory at the target: a table of budgets** (question 5). One node of eight B200 holds, beside the working vectors of one solve, 170 dense columns a row at $10^{9}$ variables in Float64 and 80 in ComplexF64; at $10^{10}$, ten and **one**. So at the target the Green function blocks (rules), the multiplier diagonals and the pointwise couplings never have columns; the lifted copies' families have to be held as the $m$ directions and one written vector a family that they are built from, about two entries a row, and not as their $m/2$ to $m$ columns a row; columns on a few rows are held on their support; and what room there is, about one entry a row in double precision, is for the few global columns. Single precision doubles every line.

**6. The setup: settled.** It costs 14 to 28 ns a row times the square of a part's columns on one thread, 70% to 93% of it what a covered column leaves in twice the precision. Most of that is one product, which the prototype takes by LinearAlgebra's generic method; taken by the package's kernel instead, two lines of the prototype, the setup is 1.3 to 2.7 times faster, and what is left is the covered columns' passes in two words and their products with the orthonormal columns, made again at every round. The kernel has a form for a device with the host's bits exactly, 6 to 17 times faster than the package's on this card, and the package's own is taken in pieces of rows on the host's threads with its bits unchanged since `7e57caf`, 1.9 to 4.3 times faster on eight. The rest of the setup is a point's own products. It can be made in parts: the heavier families' part of the basis is the same to the bit whether the lighter ones follow or not, so a dual solve that rewrites a quarter of its columns can keep the rest; but the cost is in the covered columns, ten times the independent ones', so that keeping saves half of a setup whose rewritten quarter is independent and 3% to 6% of one whose quarter is covered. **Not settled for a chain**: it is one part, its setup grows with the cube of its length (89 s at 128 blocks of 200 rows, and not made beyond), and a setup that takes a column against its neighbours' columns only was not built.

**7. Beside the hierarchy: half measured.** $N$ programs with a device each against one program over $N$ devices needs $N$ devices. On the one device: a program of $10^{6}$ rows of 24 columns fills it in time (eight at once give 1.05 to 1.13 times the points), and it stops fitting at about $10^{8}$ rows, so there is a factor of a hundred in size in which a program wants exactly one device and the two schemes do not compete. Smaller programs fill a device by their number and should be batched, not run as tasks (3.5 times at $10^{4}$ rows from tasks alone); larger ones need several devices for their memory, and there the hierarchy's schedule has to know a program's footprint, which the setup gives before anything is moved.

**What the study adds to the plan's questions.**

- *Where the columns live decides a point's time before anything else does.* Three rates on this machine: 890 GB/s within the device, 50 GB/s in the host's memory, 12.4 GB/s between them. A point with its columns on the device takes 46 ms, on the host's threads 93 ms, and streamed from the host 333 ms. The placement is decided from the setup's `footprint` against the device's free memory, and a point's time with a share streamed is its time resident plus the bytes that cross over the link's rate, to 2%. At the target the gap between resident and not is not seven but twenty to two hundred, by NVIDIA's figures (a device's memory at 8 TB/s against its link or the host's memory), so columns that do not fit are the thing to design against: Float32 storage, columns held as what they are built from, and structure that needs no pass.
- *On the host, pieces that stay in a core's cache.* A stage that takes its rows a few hundred at a time and does all of its work on them reads its columns from memory once and not five times: 2.2 times on a point on eight threads, with nothing else changed. This is for the package's CPU path whatever happens with devices.
- *And sums made of pieces' sums, for their last places.* On the host the package measures a group of one column by one inner product over all the rows, sixteen partial sums. Where an offset cancels that measurement, as on the roofline's own instance, the solve is lost from $2^{18}$ rows, its residual is misread by the same sum, and the refinement that answers takes BigFloat over all the rows: 17 s at $10^{6}$ rows and 282 s at $10^{7}$, where the device, whose reduction is made of short sums, takes 1.3 and 8.3 ms and is right to 0.3 ε. The same product 4 096 rows at a time is right to its last place, and with that one measurement in pieces the package's own solve of the instance is not refined and takes 31 ms and 0.35 s (*Found on the way*, 10: a method of the reproducer's, nothing under `src/`).
- *A long chain is cubic twice as the code stands.* The direct solve from 128 blocks, most of it one norm (above), and the fast form's setup at every length. Both are of the chain as one dense part where its columns meet their neighbours' only; by the short chains' 0.08 ms a block, a chain of 1 024 blocks would be a tenth of a second a point and not ten.
- *In Float64 a low-end card is the host's eight cores* (500 Gflop/s each way on a Gram matrix): what it adds is its memory's rate and its Float32. There the rows are best shared between the two (1.5 times either alone at 96 columns), and what does not fit belongs to the host's threads, not to the link.
- *Passes that need not be made.* No refinement round with the Gram matrix in Float64 (none of 300 hard quadratics needs one); several points' Gram matrices in one crossing of streamed columns; and where the multipliers are constant on cells of rows, a point's Gram matrix from the cells' own with no pass at all (0.02 to 0.6 ms for 42 ms).

**Not settled, in one place.** Several devices and their links; the rates of a Blackwell node (its links against its host's memory decide between streaming and the host's threads there); the block plan's fronts on photonic joins; and everything that the prototype refuses: couplings, rules, equalities, the small set and the shift.

## The steps in the package, from the device's side

The plan's §5.10 builds the form into the package in steps: the core where its terms cancel (built), then *factors not formed* (the bordered system takes the Gram matrix of the columns as they are held, and the congruence by $\mathbf{L}$), then *the basis across groups* in the setup, then the block plan, devices and the certified count. This is what the two middle steps ask of a device, read from the prototype's stages and from the package's code as of `774b9b5` (`src/solve/bordered.jl`: `_partition`, `_borderedSystem`, `_weightedGram`, `_factorRows`, `_factorDiagonal`, `_formation`).

### Factors not formed: what a point asks of a device

A device holds runs of rows. For each run it holds, from one point to the next, the columns that meet those rows side by side in one array, and at a point it is given the point's diagonal and right-hand sides on the same rows. It is then asked for sums over its rows and for nothing else:

1. **The partition.** From $\mathbf{d}$, the shift $\sigma$ and a threshold: the mask of the rows of the small set $S$, their number and the count of $d_{i} \lt \sigma$ outside it (two reductions, two scalars back); and, where $S$ is not empty, the rows of $S$ gathered: their indices, $`\mathbf{d}_{S}`$ and $`\mathbf{R}_{S}`$, $\lvert S\rvert\times m$. This is today's `_partition` and `_factorRows` run by run. It is the one answer whose size is not fixed by the columns, and it has to be bounded (below).
2. **The weighted Gram matrix.** With $`w_{i} = 1/(d_{i} - \sigma)`$ off $S$ and 0 on it: $`\mathbf{R}^{\dagger}\mathbf{W}[\mathbf{R}\ \mathbf{b}]`$, $m\times(m+k)$ back. One broadcast and one product a run (stage A). The congruence by $\mathbf{L}$, $`\boldsymbol{\Delta}^{-1}`$, the equilibration and the factorization are the host's.
3. **The rows of the solution.** Sent $\boldsymbol{\gamma}$, $m\times k$: $`\mathbf{y} = \mathbf{W}(\mathbf{b} - \mathbf{R}\boldsymbol{\gamma})`$ off $S$, the values of $S$ scattered in (sent, $\lvert S\rvert\times k$); $\mathbf{y}$ stays on the device (stage B).
4. **The residual against the quadratic as it was given**, for the refinement: $`\mathbf{r} = \mathbf{b} - (\mathbf{D} - \sigma)\mathbf{y} - \mathbf{R}\boldsymbol{\gamma}`$ on the rows, and $`\mathbf{R}^{\dagger}\mathbf{y}`$, $`\mathbf{R}^{\dagger}\mathbf{W}\mathbf{r}`$ back, $m\times 2k$; then corrections as stage C.
5. **For the certified count** (`_formation`, `_absWeightedGramTimes`): the same Gram matrix of the columns' magnitudes, $`\lvert\mathbf{R}\rvert^{\dagger}\lvert\mathbf{W}\rvert\lvert\mathbf{R}\rvert`$, or its product with a few vectors: one more product of the same shape, on $\lvert\mathbf{R}\rvert$ formed a panel at a time.
6. **For the pivot test** (`smallPivot`, off by default): $`a_{i} = \sum_{j}\lvert\Delta_{j}\rvert\,\lvert(\mathbf{R}\mathbf{L})_{ij}\rvert^{2}`$ a row. This is the one request that forms a factor over the rows, $\mathbf{R}\mathbf{L}$ a panel at a time, and it should stay off the default path.

7. **A bordered system formed again** in the extended type, where a count's certificate is left open (`_formedAgain`): the Gram matrix of the same resident columns with its sums in twice the precision, a request of the kind of the setup's kernel in three words (below). Today it is formed on the host from columns copied down, which on a device is most of a solve where it happens (*Found on the way*, 6).

What comes back is $m(m+k)$ numbers a run at a point and $2mk$ a round; what is sent is $mk$ a stage. In the prototype that is 22 launches, 5 reads and 2 sends for a point with one round on one block, against the package's 222, 43 and 46 (`results/counts-774b9b5.txt`).

**What makes it easy.**

- *The columns do not move.* Once $\mathbf{L}$ and $\boldsymbol{\Delta}$ come from the compression and the columns stay as they are held, nothing of size rows × columns is written at a point but the weighted columns, and those need not be kept: formed $2^{18}$ rows at a time they cost nothing measurable (55.2 ms against 54.1 ms at $10^{7}$ rows, `results/point-774b9b5.txt`). Today the compression writes $`\mathbf{U}_{+}`$ again at every point, and the workspace keeps a weighted copy of every group's columns (`:weightedGroup`).
- *Devices never talk to each other.* A part couples its blocks only in the host's small system. There is no halo, no exchange, and no order among the runs.
- *The same bits on any number of devices*, once the run length is fixed (the prototype's test). The house rule, certificates to rounding, costs nothing extra here.
- *The stages are the ones the package has.* `_weightedGram` is stage A's product; the small system's right-hand side (`_smallRightHandSide`: a pass $`\mathbf{X} = \mathbf{W}\mathbf{b}`$ and the groups' measurements of it) comes with that product when the right-hand side's column stands beside the columns in it; `_fromSmallSolution!` is stage B. The requests above are these functions with "over the pairs of groups" replaced by "over the runs of rows".

**Where a run's columns live is not the requests' business, and they have to allow for it.** The same three requests serve columns that are resident, columns that pass through the device from page-locked panels on the host, and runs that the host keeps as its own (*Columns on the host*). What that asks of the interface: a request takes each piece of a run's rows once and does all of its work on it; nothing of the rows' size comes back; and what a run needs of the device's memory is known from the setup alone (`footprint`), so that the placement is decided before anything is moved.

**On the host the same requests want pieces.** A request is a sum over a run of rows, and on a device a run is taken whole. On the host a stage should take a run a piece at a time, a few hundred to a few thousand rows whose columns and weighted columns stay in a core's cache, and do all of its work on a piece before the next: the columns are then read from memory once a stage, where a whole-array broadcast followed by a product reads them five times (the Gram matrix of 9.2 GB of columns at 24 columns in 0.23 s against 0.70 s; a point of $10^{7}$ rows on eight workers in 93 ms against 206 ms; *Columns on the host*). The package's passes over the rows are whole-array broadcasts today (`_weightedGram`'s weighted copy, then its product). This asks nothing of the interface but that a unit's work be written piece by piece; it is the largest gain measured for the host's path, and it holds without any device. A sum made of pieces' sums is also right to its last places where one inner product over all the rows is not, and on the roofline's own instance that is what calls the refinement in: 17 s at $10^{6}$ rows, where the same solve takes 26 ms with weights whose sums are exact (*Found on the way*, 10).

**What makes it hard.**

- *Columns are held by group, and a run needs them by block.* `_weightedGram` makes a product for every pair of groups on every run of rows they share: the launches grow with the pairs of groups (654 for 8 blocks in pairs, 765 for a chain of 8). A group that spans blocks is one array over all of them, which ties those blocks to one device. Held by block, all the columns that meet a block side by side (the fast form's `Part.R[i]` with `touching[i]`), the Gram matrix is one product a run whatever the groups, and a run goes to any device. This is the change that the fan-out needs of step 2, and the basis across groups (step 3) brings it anyway.
- *The small set.* It depends on the point and on the shift, and its rows come to the host. A device can serve it (a mask, a count, a gather), but only while it is small: $\lvert S\rvert\times m$ numbers cross, and $\lvert S\rvert$ is the order of a dense system. In Float32 the default threshold, $\sqrt{\varepsilon}$, takes 42% of the rows of a diagonal graded over six orders (*Found on the way*). A fanned-out solve needs a bound on $\lvert S\rvert$ that it checks before it gathers, and a way out when the bound is passed (the iterative methods, or a threshold in the working type's own terms).
- *Many small runs.* A kernel waited for costs 5 µs and a small array read back as much (`results/crossing-774b9b5.txt`), and as the stages make them a call costs 16 µs (8 704 calls in 136 ms for 256 parts), so 256 parts of 400 rows are bound by launches, not by rows. The stages have to be batched there: the runs of one shape as slices of one array, one batched product a stage: 57 to 80 times faster than a launch a unit for units of 400 rows (question 4), and no gain from $10^{5}$ rows a unit.
- *A device's product has shapes it does badly.* On this card cuBLAS's Float64 product runs at half its rate for some numbers of columns (*Found on the way*, 3), and whether the right-hand side's column stands beside the columns decides which side of that a Gram matrix falls on. The request should not fix the shape of the product behind it.
- *Rows that are not a diagonal.* Couplings make the rows' elimination pointwise instead of diagonal (the factor basis of §5), and a rule block's "weight" is a solve with the rule: $`\mathbf{R}^{\dagger}(\mathbf{R}(\boldsymbol{\vartheta}_{\text{eff}}) - \sigma)^{-1}\mathbf{R}`$ is $m$ solves with the rule, not a product. Both keep the shape of the requests (sums over rows, small matrices back) but not their cost; the prototype has neither.
- *The host's small algebra is the serial share*, and for wide clusters it is the whole point (question 1). What the device is asked for is settled; what the host does between the stages is where the time is once the rows are fanned out.

### The basis across groups: what the setup asks of a device

The setup is of the columns alone. From the device's side it is three requests on the same resident columns, and one write:

1. **Gram matrices of columns, unweighted**: $`\mathbf{U}_{I}^{\dagger}\mathbf{U}_{J}`$ for sets of columns, a run at a time (the groups' stacked Gram matrix, "kept already"). The host decides from it which columns are covered by which: a pivoted elimination of a small matrix.
2. **What a covered column leaves**, to twice the precision: $`\mathbf{u} - \mathbf{R}\mathbf{a}`$ for coefficients $\mathbf{a}$ in two words. On the host the package's kernel for it is `_addTwiceTimes!` (the prototype's setup does not call it: question 6). As one kernel on the device (`measureFanOut.jl`'s `timesInThreeWords`: each row's three words, every product an `fma` with nothing added) it gives the host's bits exactly, on `JLArray` and on `CuArray` (none of $10^{7}$ rows differs), 6 to 17 times faster than the package's kernel on one thread of the host (question 6). The leftover's norm comes back; the leftover, rounded once, is written as one more resident column.
3. **Products with the orthonormal columns**, $`\mathbf{Q}^{\dagger}\mathbf{v}`$ and $\mathbf{Q}\mathbf{s}$, in the working precision, if the basis is kept orthonormal over the rows as the prototype's is; with the Gram matrix of item 1 kept on the host they are not needed.
4. **In parts.** A dual solve writes about a quarter of its columns at every outer step. Written columns are sent (rows × columns numbers: the one large transfer, and the reason to keep them few), their Gram blocks against the columns held are item 1 again, and item 2 runs for those of them that are covered. The columns that were not written keep their part of the basis, to the last bit, if they come first in its order (measured: question 6), and the cost of the step is then the written columns' own, most of it item 2 where they are covered.

Nothing in the setup needs more of a device than a point does, but for the kernel in three words.

### Beside the solve's next steps

The refactoring's plan moved while this was measured (`cafe2a7` to `af2db3e`: the plan's §3, *The shape of the solve*, and §5.10, *The shape*; the notes' §6; three scripts in `experimental/familyForms/`), and was merged into `main` as #39 on 2026-12-27 at 23:28 UTC with nothing changed under `src/` or `test/`: every number of this README is of `main` as it is since. Its next item is the solve (Sean, that night), on `claude/basis-by-distance`. What this study has for it, most pressing first.

**1. A group's measurement in pieces, before the refinement is rebuilt** (*Found on the way*, 10). On the host a group of one column is measured by one inner product over all the rows. Where an offset cancels the measurement that is the solve's error, the residual's and the value's, and what calls the refinement in: with that one sum in pieces the package's own solve of the roofline's instance takes 31 ms where it takes 17 s, and 0.35 s where it takes 282 s, and is not refined. A second level built over the measurement as it is would be called for nothing on every long stiff column.

**2. What a refinement on the errors of the quadratic as given asks over the rows, by kernels** (`results/wide-774b9b5.txt`; the plan's second level: rounds on $`\mathbf{b} - \mathbf{D}\mathbf{z} - \sum\mathbf{U}\mathbf{C}(\mathbf{U}^{\dagger}\mathbf{z} + \boldsymbol{\beta})`$ in a wide type, which `refinementLevels.jl` takes in BigFloat so that the iteration is what it measures). Two things are asked, and both have kernels now, on any array, with no scalar indexing.

*The measurement in two words*, $`\mathbf{U}^{\dagger}\mathbf{z}`$: every product exactly (a fused multiply-add for what a product rounds off), every sum's rounding kept in a second word; a reduction a column over the rows on a device (`measuredInTwoWords`), and on the host a piece of rows at a time on tasks (`measuredInPieces`). Against BigFloat it is right to 0.2 $\varepsilon^{2}$ of its terms' sizes or better on the host, on `JLArray` and on the device, where the package's product is right to 0.1 ε of them. The order of the sums is each array's own, so the second word is not the same to the bit on a device as on the host. Times, in ms:

| $\mathbf{U}$ | the package's product, host | in two words, one task | eight tasks | the device's product | in two words on the device |
|---|---|---|---|---|---|
| $10^{6}\times 1$ | 0.17 | 0.92 | 0.22 | 0.033 | 0.251 |
| $10^{7}\times 1$ | 5.14 | 10.6 | 3.08 | 0.191 | 2.18 |
| $10^{6}\times 24$ | 9.85 | 23.3 | 4.16 | 0.282 | 6.01 |
| $10^{7}\times 24$ | 118 | 239 | 38.8 | 2.35 | 52.3 |
| $10^{6}\times 96$ | 41.6 | 96.4 | 16.2 | 0.958 | 23.5 |

On the host it costs twice the package's product on one task, 1.0 ns an entry, and a third of it on eight, since the package's product is one thread's. On this card it costs 0.22 to 0.25 ns an entry, twenty-two times the device's own product, a column's reduction at a time: Float64 arithmetic again, at which this card and the host's eight cores are level (52.3 ms and 38.8 ms at $10^{7}\times 24$, beside a point of 54 ms).

*The errors by rows in three words*, $`b_{i} - d_{i}z_{i} - \sum_{j}R_{ij}f_{j}`$ with $\mathbf{z}$ and the coefficients in two words, summed as the setup's kernel sums and rounded once (`errorsByRows!`, one broadcast):

| rows × columns | the kernel on the host, one thread | on the device | the same rows in BigFloat on the host |
|---|---|---|---|
| $10^{6}\times 1$ | 6.64 ms | 0.260 ms | 1.0 µs a row: 1.0 s |
| $10^{6}\times 24$ | 78.9 ms | 2.98 ms | 8.2 µs a row: 8.2 s |
| $10^{7}\times 24$ | 791 ms | 28.5 ms | 8.8 µs a row: 88 s |
| $10^{6}\times 96$ | 312 ms | 11.5 ms | 33.5 µs a row: 34 s |

On rows whose terms cancel to their rounding, every one of the 100 000 rows held against it is BigFloat's value rounded, on the host, on `JLArray` and on the device. It is 3.3 ns an entry on one thread of the host and 0.12 ns on this card, a hundred and nearly three thousand times BigFloat's 0.35 µs. (BigFloat was timed on $10^{5}$ rows, and the last column is that rate times the rows.)

So the errors of the quadratic as given cost, at $10^{7}$ rows of 24 columns, 81 ms on this card (the measurement and the rows) and 0.83 s on the host as these kernels stand, the rows' on one thread, where BigFloat takes a minute and a half; a point there is 54 ms on the device.

**3. Where an offset cancels, the errors have to stay in their factored form.** The same set, on the roofline's L0, from the package's plain solve on the host, whose measurement is lost there. The errors of $\mathbf{x}$ are $`(\mathbf{b} - \mathbf{D}\mathbf{x}) - \mathbf{u}(\mathbf{u}^{\dagger}\mathbf{x} - v)`$. *Factored*, they are the rows $`\mathbf{b} - \mathbf{D}\mathbf{x}`$, a fused multiply-add each, and the one number $`\mathbf{u}^{\dagger}\mathbf{x} - v`$, which needs the two words; the correction is then a plain solve of the same quadratic with those rows for its $\mathbf{b}$ and that number for its offset. *Multiplied out*, as `refinementLevels.jl` has its rounds, they are rows in BigFloat, rounded, and the correction is the form's solve of them as a right-hand side in two passes (its `formSolve`), the solution kept in BigFloat.

| rows | the plain solve's error | $`\mathbf{u}^{\dagger}\mathbf{x} - v`$ | by the package's product | in two words: host, device | their time, ms | after one round, factored | its plain solve | the same with the package's product for the measurement |
|---|---|---|---|---|---|---|---|---|
| $3\times 10^{5}$ | 53.8 ε | 1 082.8 | 9 520 | 1 082.8, 1 082.8 | 0.09, 0.11 | 0.14 ε | 8.5 ms | 419 ε |
| $10^{6}$ | 347 ε | 23 276.2 | 185 344 | 23 276.2, 23 276.2 | 0.26, 0.26 | 0.23 ε | 31.3 ms | 2 417 ε |
| $10^{7}$ | 451 ε | 302 258.1 | 2 433 536 | 302 258.1, 302 258.1 | 2.61, 2.22 | 0.15 ε | 407 ms | 3 178 ε |

| the rounds on the errors multiplied out, after one, two and three | from the plain solve | from the exact solution rounded |
|---|---|---|
| $3\times 10^{5}$ rows | $`4.9\times 10^{14}`$, $`1.3\times 10^{13}`$, $`3.1\times 10^{12}`$ ε (from 53.8) | $`4.7\times 10^{10}`$, $`1.1\times 10^{10}`$, $`2.9\times 10^{9}`$ ε (from 0.14) |
| $10^{6}$ rows | $`1.3\times 10^{16}`$, $`2.2\times 10^{14}`$, $`1.4\times 10^{14}`$ ε (from 347) | $`5.6\times 10^{12}`$, $`1.4\times 10^{12}`$, $`4.5\times 10^{10}`$ ε (from 0.23) |

- **One round in factored form settles it**: 0.14 to 0.23 ε, the exact solution's own rounding, for one plain solve and a measurement of 0.1 to 3 ms. At $10^{7}$ rows that is 0.4 s where the package's refinement in BigFloat takes 282 s.
- **The rounds on the errors multiplied out destroy the solution here, from the right one as from the plain solve's**: the exact solution rounded, 0.14 ε off, is $`5\times 10^{10}\varepsilon`$ off after one round, and three rounds do not bring either back. It is not the form's solve that is at fault for its 54 ε; it is its use for these errors as a right-hand side. They lie along a column whose stiffness, $`\mathbf{u}^{\dagger}\mathbf{D}^{-1}\mathbf{u}`$, is $10^{29}$. No vector of the working precision makes them small (the right solution's own are $16\,\mathbf{u}$ at $10^{6}$ rows, some $10^{13}$ a row: what would cancel them is a move of a twentieth of the solution's last place), and the correction that they stand for comes back from the solve with $\varepsilon$ of them, not of itself. In the factored form nothing is multiplied by the stiffness, and the measurement that is left, 20 here, is an offset like any other. The stiffness is not a weight's: the core is one, and it is the column's own squared length, which grows with the rows. A family of weight one with entries of order one over $10^{9}$ rows is as stiff as a weight of $10^{9}$ on a block of the tests' size. The branch's own sets, of some hundreds of rows, are settled by its rounds up to weights of $10^{15}$ within a group, and diverge across blocks at $10^{14}$ to $10^{16}$, which its notes put down to the form's solve being off by the solution's size there. Whether those lines settle with their errors factored was not tried here; it is the first thing that I would try.
- **A correction built on the measurement as the package has it makes the solution worse** (419 to 3 178 ε from 54 to 451): the refinement needs the two words before anything else.

**4. The Gram matrix in Float32 with the rounds in Float64 is that refinement one precision down** (the factorization in the lower precision, the residuals in the working one), and it returned every one of 300 hard quadratics to Float64's rounding in two rounds (question 3): evidence, from the device's side, that rounds against the quadratic as given can lean on a cheap first solve, as the branch's own table has it for the form's solve.

**5. Some 50 families at most, however large the program.** Then a part has of the order of 150 columns, not the 384 and 768 of question 1's worst lines. At 150 columns the cores cost about 54 ms as they stand ($16\ \text{ns}\cdot m_{c}^{3}$) and the device's stages 0.17 µs a row, so the host's share is a half at $3\times 10^{5}$ rows and 5% at $6\times 10^{6}$: the cores still decide every solve below ten million rows, and their rewrite stays first. And 50 families of dense columns over all the rows fit a node at $10^{9}$ variables and not at $10^{10}$ (question 5).

**6. A basis of a group's columns that is conditioned.** The order by distance among columns alike in stiffness is the next item's first change (`claude/basis-by-distance`, `8e9efbd` of 2026-12-28: `_takeFarthest` in `src/solve/columnBasis.jl`, the Cholesky factorization of the unit columns' Gram matrix with its pivots chosen within a run of columns alike), and behind it the plan has an orthonormal basis of the columns that stand apart, made when the classes of stiffness change and held between. Neither asks a device for anything new. The order works on the group's Gram matrix, on the host; the distances of columns to a span are of that matrix (the setup's item 1), what a column leaves is item 2, and a basis written over the rows is the setup's one write. Three checks of that branch on this machine, each alone, at `d27c8b9`, again at `d60e6e5`, where the next taken is the stiffest of the columns within 5/4 of the farthest's distance (`_FARTHER`), and the last two once more at `22cf9d3` (the farthest first, the columns as given before the remainders):

- *The host solve's loss is the same on it*, as its diff says it must be, since it does not touch the measurement: the reproducer on three sizes has 53.8 and 347 ε before the refinement at $3\times 10^{5}$ and $10^{6}$ rows, 5.4 and 16.7 s with it, and 5 and 30 ms unrefined with the measurement in pieces.
- *Its direct solve is no slower where every column is alike and a quarter of the families are folded*, which is where a pass with pivots chosen by loops would show (Part 1's sweep by columns on it, `results/pointGrowth-33e5a88-Qd27c8b9-columns.txt`, `pointGrowth-5ebff4b-Qd60e6e5-columns.txt` and `pointGrowth-3facd96-Q22cf9d3-columns.txt` in the playground; ms, the least of the warm calls):

    | columns, on $10^{5}$ rows | 24 | 48 | 96 | 192 | 384 |
    |---|---|---|---|---|---|
    | `main` (`774b9b5`) | 57.5 | 189 | 499 | 1 834 | 6 944 |
    | `claude/basis-by-distance` (`d27c8b9`) | 57.9 | 155 | 491 | 1 676 | 6 137 |
    | at `d60e6e5` | 57.8 | 153 | 487 | 1 719 | 6 047 |
    | at `22cf9d3` | 58.5 | 155 | 497 | 1 725 | 6 131 |
    | allocated, MiB: `main`, the branch | 102, 102 | 315, 204 | 411, 411 | 1 011, 835 | 2 793, 2 019 |

    It is up to 19% faster from 48 columns at each of the three commits (the least at 96 columns, 0% to 2%), with less allocated at three of the four widths, the same megabytes at all three. (`main`'s 384 ran beside a check of this session's: Part 1.)
- *On the 300 hard quadratics of question 3 it changes nothing* (`results/precision-d27c8b9.txt`, `precision-d60e6e5.txt`, `precision-22cf9d3.txt`, the same at all three): 167 are still handed to the refinement in Float64 and 179 in Float32, with the same median, 0.38 and 0.36 ε, and no solution off without a mark. Their weights are spread over 18 orders, so few of their columns are alike in stiffness.

What changes with the orthonormal basis is when the setup's requests come: at points, and what was measured of them is a setup's cost. Where a quarter of the columns are covered it is 14 to 28 ns a row and squared column on one thread as the prototype has it, 12 s at $10^{6}\times 24$ beside a point of 0.16 s there, 70% to 93% of it what the covered columns leave in twice the precision; with that product by the package's kernel it is 1.3 to 2.7 times less, and the kernel itself is 1.9 to 4.3 times faster on eight threads and 6 to 17 times on this card with the same bits; where no column is covered it is a tenth of that (question 6). How often the classes of stiffness change along a dual solve was not measured here, and it decides whether this is a setup's cost or a point's. The basis is also one more thing of the rows' size on a device, where the columns as given stay for the errors of item 2: by question 5's budget, half as many columns resident, or the columns as given crossing from the host at every round, 80 ms a GB on this link.

**7. A part that joins many blocks: its scale, its band, and its setup** (*Blocks in a chain* in Part 1; *Found on the way*, 12). The plan's solve is of a part, and a chain is one part however long. Three things of the code as it is grow with the cube of a chain's length, and the first is a few lines:

- *the scale*: 67% to 74% of the direct solve from 512 blocks is the largest eigenvalue of the balanced Gram matrix of all the chain's columns, taken from all its eigenvalues on one thread: 49 s of a solve of 67 at 2 048 blocks, where forty steps of Lanczos on the same dense matrix take 0.36 s and a row-sum bound 0.02;
- *the small system*: the rest, 17.7 s there, is dense algebra of the order of all the columns, on a matrix of half-band 8;
- *the fast form's setup*: every column against all the others over all the rows, 89 s at 128 blocks and not made beyond, where a column shares rows with its neighbours' only.

A device has nothing to give any of the three: a long chain's solve takes the same time on the card as on the host. What a device does ask of a part of many small blocks is that a point allocate nothing on it: the package's device solve of the chain of 64 blocks takes 55 to 73 ms a call from a pool that was given back and 40 to 44 from one that the calls before left, and the fanned-out point, which allocates nothing at a point, has one level (*A point, by every way of solving it*).

## Found on the way

Nothing under `src/` was changed. These are for Sean and for the session on the solve. Two of them matter most for the host's path, and both are on `main` too: 10, where one sum loses the direct solve of a long stiff column and the remedy is measured in the package's own solve, and 12, where one number is two thirds to three quarters of the direct solve of a long chain. Both have been built on since, and the checks are with them. 13 is a correction of this README, which bears on what was built from it.

1. **In Float32 the direct methods' small set takes two rows in five of a graded diagonal, and nothing bounds it.** `smallDiagonal` is $\sqrt{\varepsilon}$: $`1.5\times 10^{-8}`$ in Float64, $`3.5\times 10^{-4}`$ in Float32. A diagonal spread evenly in its logarithm over $10^{-3}$ to $10^{3}$ (the playground's graded instances) has no row under the first and 42% of its rows under the second, and the solve then forms and factors a dense system of that order. The reproducer is `float32SmallSet.jl` (`results/float32SmallSet-774b9b5.txt`): at 16 000 rows the Float32 solve takes 7.4 s and 1.0 GiB where the Float64 solve of the same quadratic takes under a millisecond, and its time grows with the cube of the rows (0.04, 0.20, 1.2 and 7.4 s from 2 000 rows, doubling). At $10^{5}$ rows the system is of order 42 237, 7 GB a copy; the roofline's first run on a CuArray in Float32 held 31 GB of host memory when it was stopped. The answer is no better for it: $`3\times 10^{-5}`$ from the Float64 solution, against $`2\times 10^{-7}`$ with the small set emptied (`smallDiagonal = ε`), which takes no time at all. The docstring says what the small set is; nothing says what it costs in single precision, and no error is raised before the allocation. (Both solves report `singular`, as the documented rule has it: in Float32 the diagonal's smallest entries lie within $`100\varepsilon\,d_{\max}`$ of zero. Conjugate gradients report `converged` on the same quadratics, with $\mathbf{x}$ 2% to 14% from the Float64 solution.) The roofline's driver skips the direct methods where the small set would exceed 4 000 rows and says so in its output. On a device Float32 is the type one wants (question 3), so this is in the way of the direct methods there.
2. **cuBLAS's rank-k update is not for tall, thin columns.** $`\mathbf{S}^{\dagger}\mathbf{S}`$ by `syrk` takes 8.9 s where the product $`\mathbf{R}^{\dagger}\mathbf{S}`$ takes 18.5 ms ($3\times 10^{7}$ rows of 8 columns, Float64), 3.0 s against 35 ms at 24 columns, and passes the product only from about 600 columns (`results/kernels-774b9b5.txt`). The package forms its Gram matrices by products, which is right; a later "simplification" to a rank-k update would lose two orders of magnitude on a device.
3. **cuBLAS's Float64 product goes at half its rate for some shapes.** The product $`\mathbf{A}^{\dagger}\mathbf{B}`$ of $2^{16}$ rows on this card, by the columns $a$ and $b$ of the two (`results/shapes-774b9b5.txt`): 244 Gflop/s for $384\times 384$ (and for $383\times 383$ and $385\times 384$) against 490 for $384\times 385$ and 559 for $384\times 768$; 398 for $96\times 96$ against 197 for $96\times 97$ and 338 for $96\times 104$; about 345 at 200 columns whatever the other operand; 490 to 560 elsewhere from 64 columns on. Neither heat nor clocks are in it (the card stays at 50 °C and 2 GHz, and draws 160 to 180 W of its 480 in Float64), and each time repeats to four digits; in Float32 no shape loses more than a third. It decides real numbers here: the prototype's stage A at 384 columns has the right-hand side's column beside the columns, a result of $384\times 385$, and runs at 490; the same product without that column (several points' Gram matrices a crossing, in the table of *Columns that the device cannot hold*) runs at 245 and takes 10.9 s where stage A takes 6.45 s. At 96 columns the extra column is on the wrong side. A Gram matrix on a device should have its shape chosen with a table like this one for the card at hand: one column more or fewer, or the right-hand side's products apart.
4. **cuSOLVER's symmetric indefinite factorization has a millisecond and a half of fixed cost.** `sytrf!` of order 64 takes 1.50 ms on the device where LAPACK's takes 0.013 ms on the host, and it stays behind the host up to about order 3 000 (55 ms against 34 at 2 048, 144 against 183 at 4 096; question 4). A part's small system does not belong on a device because it is dense.
5. **A solve that forms its core a second time does not say so.** At $10^{7}$ rows of the timing instance the package's host solve takes 11.1 s where its neighbours' scaling gives 7.4 s, and allocates 1 650 bytes a row for their 1 020 (Part 1). `solveFast` forms that cluster's core in twice the precision at that size and at no other of the sweep, so this is most likely the package's compression doing the same where the terms cancel, working as built (I did not trace it). But the result has `reformations = 0` and no details, so a caller who times solves, or a harness that compares sizes, cannot tell the two kinds of solve apart.
6. **On a device, a bordered system that is formed again is formed on the host, from columns copied down.** Where the working precision leaves a count's certificate open the package forms the bordered matrix again in the extended type (`_formedAgain`, for orders up to 200; "costs little", 2026-12-17). The order is small, but its Gram matrix is over all the rows: `_weightedGramAgain` brings every group's columns to the host and takes their products there. In Float32 on the device the timing instance's certificate fails from $10^{6}$ rows, and the package's solve takes 189 ms there for 43 ms in Float64, and 2.15 s at $10^{7}$ rows for 0.44 s (`results/spread-774b9b5.txt`): `reformations` is 2 a solve, with 990 MiB allocated on the host where the Float64 solve allocates 0.7 (`deviceTests/logs/session-2026-12-27/scripts/float32Device.jl`; one of the two is the status counts'). On the roofline's own L0 in Float32 it is an event of one size: 1.0 and 2.4 ms at $10^{6}$ and $3\times 10^{6}$ rows, 17 and 56 ms at $3\times 10^{7}$ and $10^{8}$, none of them formed again, and 292 ms at $10^{7}$ rows with `reformations` 2 and 1.1 GB allocated on the host (163 ms, 1 and 0.56 GB without the status counts; `logs/try-solve-checks.txt` there), which is the roofline's 325 ms. In Float64 the same would happen wherever a certificate fails, a wall's points among them, with the products in Double64. On a device the second formation should be a request like the first: the Gram matrix of resident columns in the extended type, for which the kernel in three words of question 6 is the piece that exists.
7. **What `solveFast` checks at every point**: that the quadratic's columns are the setup's, entry by entry on the host: the columns brought to even lengths (`_evenColumns`) and compared with `==`. That is 288 ms at $10^{7}$ rows of 24 columns and 29 ms at $10^{6}$ (`results/spread-774b9b5.txt`), five times a fanned-out point on the device and an eighth of `solveFast`'s own point. A solve that keeps its setup needs to know that its columns have not changed without reading them: an identity or a version, not a comparison.
8. **A timing script must set its BLAS threads.** Pinned to four logical processors of two cores, OpenBLAS starts two threads, not four; and this session's shell exports `OMP_NUM_THREADS=1`, with which it starts one. The tests and every script here set their BLAS threads explicitly, and the sheets print what a run had.
9. **A sampling profile does not see faer.** Its kernels' samples carry no Julia frame, so a profile puts the products among the idle threads' samples. `callClocks.jl` puts a clock on each entry point instead (224 methods), and the profile divides only what is left.
10. **On the host one sum loses the direct solve of the roofline's own instance from $2^{18}$ rows, misleads its residual and its value, and calls in a refinement that costs 30 µs a row. Taken in pieces of rows the same sum is right, and the same solve is 500 to 1 000 times faster.** The playground's L0 (a diagonal of multipliers and one stiff column, the weights, with its offset; $`\mathbf{u}^{\dagger}\mathbf{D}^{-1}\mathbf{u}\approx 10^{29}`$), `solve(q)` by its rows, against Sherman–Morrison's solution in BigFloat. The reproducer is `hostSolveLoss.jl` (`results/hostSolveLoss-774b9b5.txt`: alone on the machine, on the performance cores; the last column with `cuda`):

    | rows | `solve(q)`, host | allocated | its error | the same with `refinementSteps = 0`: residual, error | `solve(q)`, device: time, error |
    |---|---|---|---|---|---|
    | $10^{5}$ | 3 ms | 6 MiB | 0.36 ε | 0, 0.4 ε | 1.2 ms, 0.35 ε |
    | $2\times 10^{5}$ | 5 ms | 12 MiB | 0.18 ε | 0, 0.2 ε | 0.9 ms, 0.18 ε |
    | 262 144 | 9 ms | 22 MiB | 0.85 ε | 2.3 ε, 0.8 ε | 0.9 ms, 0.85 ε |
    | 262 145 | 9 ms | 22 MiB | 1.88 ε | 3.7 ε, 1.9 ε | 0.8 ms, 0.17 ε |
    | 270 000 | 2.0 s, refined | 2.9 GB | 0.14 ε | 56 ε, 15 ε | 0.8 ms, 0.44 ε |
    | $3\times 10^{5}$ | 5.5 s, refined | 7.3 GB | 0.14 ε | 241 ε, 54 ε | 0.9 ms, 0.33 ε |
    | $10^{6}$ | 17.0 s, refined | 21.9 GB | 0.23 ε | 1 409 ε, 347 ε | 1.7 ms, 0.33 ε |
    | $10^{7}$ | 282 s (the roofline) | | | | 8.3 ms (the roofline) |

    *The cause is one sum.* The solve measures $`\mathbf{X} = (\mathbf{D} - \sigma)^{-1}\mathbf{b}`$ by the stiff column and adds the offset to it, $h - v$ with $`h = \mathbf{u}^{\dagger}\mathbf{X}`$ (`_smallRightHandSide`). Here the offset cancels $h$ to its last digits ($h$ and $v$ are $`2.7\times 10^{17}`$ at $10^{6}$ rows and differ by less than twenty), so the solution's error is the absolute error of that sum over all the rows. On the host the sum is faer's inner product: sixteen partial sums, four vector accumulators of four lanes, by fused multiply-adds over the whole length (faer 0.24.4, `linalg/matmul/mod.rs`, `inner_prod_no_conj_simd`). On this instance $\mathbf{X}$ is one half on seven rows in eight and one unit in the last place under it on the eighth (12.4%: a multiplier's reciprocal, rounded, times half the multiplier), and the weights are whole numbers of 40 bits, so every term is a whole number or a half, or just under one of them. A partial sum is exact up to $2^{52}$, which the sixteen reach together at $2^{18}$ rows of this instance. From there a term just under a half goes down every time, where a tie goes either way: a quarter of a unit for every row whose $\mathbf{X}$ is under one half, 0.031 a row.

    | rows | $h$ by the package's product over all the rows, less the exact sum | 0.031 a row beyond $2^{18}$ | by the same product 4 096 rows at a time, the pieces' sums added in pairs | by BLAS on four threads | $h$'s last place | the solution made by hand from the first, error | from the second | the package's solve with `refinementSteps = 0` |
    |---|---|---|---|---|---|---|---|---|
    | $2\times 10^{5}$ | −0.7 | | −0.7 | −0.7 | 8 | 0.2 ε | 0.2 ε | 0.2 ε |
    | 262 144 | −13.5 | | 2.5 | 2.5 | 16 | 0.8 ε | 0.2 ε | 0.8 ε |
    | 262 145 | −32.5 | | −0.5 | −0.5 | 16 | 1.9 ε | 0.2 ε | 1.9 ε |
    | 270 000 | −265 | −244 | 7.0 | 7.0 | 16 | 14.6 ε | 0.4 ε | 14.6 ε |
    | $3\times 10^{5}$ | −1 083 | −1 174 | 5.1 | 21.1 | 16 | 53.8 ε | 0.3 ε | 53.8 ε |
    | $10^{6}$ | −23 276 | −22 874 | 19.8 | 19.8 | 32 | 347.1 ε | 0.3 ε | 347.1 ε |

    The solution made by hand, Sherman–Morrison in the working precision with that $h$, has the package's error to the digit at every size: the sum is all of the loss. With the sum taken 4 096 rows at a time, by BLAS's `dot` (whose four threads make four pieces of it) or by Julia's pairwise `sum`, the same solution is right to 0.2 to 1.1 ε.

    *The alarm is the same sum.* What decides on the refinement is the residual, and the residual measures the solution by the same product, $`\mathbf{u}^{\dagger}\mathbf{x} - v`$. The solution is one half moved by a unit in the last place, to the side that its correction went, on about nine rows in ten, and the product is then off to that side by a quarter of a unit on each of those, 0.22 to 0.24 a row beyond $2^{18}$: at $10^{6}$ rows it gives 185 344 where the sum is 23 276. With the multipliers of the rows under one half drawn again, so that $\mathbf{X}$ is one half on every row, $h$ is off by 22, 52 and −368 at the last three sizes and the plain solve is right to 1.2, 2.6 and 5.5 ε; the product gives $`\mathbf{u}^{\dagger}\mathbf{x} - v`$ as −1 840, −9 024 and 173 632 where it is −22, −52 and 368; the residual reads 52, 229 and 1 320 ε; and the solve is refined like the first, 2.1, 3.9 and 13 s, for solutions that needed nothing.

    *The value goes with it.* `evaluate` measures by the same product and squares what it finds. At `solve(q)`'s own solution, which is right to 0.2 ε, the host's `evaluate` is off by 28, 610 and 130 times the value itself at the last three sizes, where the device's is off by $10^{-8}$ to $`6\times 10^{-4}`$ of it. (No sum in one word has that value to its digits: $h$ is known to its last place, 32 at $10^{6}$ rows, where $h - v$ is 20. With the sum in pieces `evaluate` is right to $10^{-3}$ of the value at $10^{6}$ rows and to $10^{-2}$ at $10^{7}$; the measurement in two words is what it needs, and *The steps in the package* has what that costs.)

    *What it costs.* The refinement (`_refineCancelled!`) comes to `_addHeavyTerms!`, which takes the heavy block's columns and their measurement in BigFloat (`big.(U)`) at every round, 24 kB allocated a row. So the roofline's solve of L0 on the host takes 17 s at $10^{6}$ rows and 282 s at $10^{7}$, and 10 and 134 s with the graded diagonal, where the same solve takes 9 ms at $2^{18}$ rows, 26 ms at $10^{6}$ rows with weights of ten bits (κ = 0.25: those partial sums stay exact to $2^{48}$ rows), 35 ms at $10^{6}$ for four sources, which have no offset, and 38 ms in the playground's record from before the refinement (`roofline-9d4acd4.txt`). The roofline's L1pairs is refined too once it is long enough: at $10^{7}$ coordinates, $5\times 10^{6}$ rows under the stiff column, `solve(q)` takes 71 s and allocates 75 GB where its plain solve takes 0.74 s and reads a residual of 62 ε; at $10^{6}$ and $4\times 10^{6}$ coordinates it is not refined, at residuals of 11 and 3 ε (`deviceTests/logs/session-2026-12-27/logs/try-solve-checks.txt`).

    *The device has neither.* Its reduction makes many short partial sums. The same quadratic on a `CuArray` is right to 0.1 to 0.9 ε at every size, in both instances, and never refines: 0.8 to 1.7 ms up to $10^{6}$ rows, 8.3 ms at $10^{7}$, 101 ms at $10^{8}$.

    *What is the instance's and what is not.* The one-sidedness is the instance's, and the instance is not a rare one: $\mathbf{X}$ is one half to its last place wherever a Boolean constraint's multiplier $\lambda(x - x^{2})$ is all that a row has, as in every subset-sum program of the playground. The order is the product's. Sixteen partial sums over the whole length are not accurate to the last places whatever the terms: 22, 52 and 368 above where the terms are exact halves and the roundings go either way, in last places of 16 and 32, against 4 to 26 in pieces. Counted, sixteen sums of $n/16$ terms that each round at random leave about $0.011\sqrt{n}$ last places, which is 11 at $10^{6}$ rows (368 is 11.5), 35 at $10^{7}$ and 350 at $10^{9}$; a measurement that an offset cancels needs every digit, and at a converged point a stiff family's always is cancelled, so beyond some ten million rows the host's plain solve is lost by this alone, whatever the instance. L1pairs above, whose rows are not halves, is what that count gives at $5\times 10^{6}$ rows, 25 last places; its measurement was not taken in pieces here, so this is the count's word and not a measurement. An earlier check here cleared this product on another pair of vectors, $\mathbf{u}$ and $`\mathbf{D}^{-1}\mathbf{u}`$, at 1 to 4 ε: those terms are not halves, and that sum is not cancelled. The same numbers on `main` (`1067e92`) as at `774b9b5`.

    *The remedy, measured* (nothing under `src/` is changed). For its last lines the reproducer defines a method of `_measure` of its own, for host arrays: the same product 4 096 rows at a time, the pieces' sums added in pairs. `_measure` is the one function through which the solve, its errors and `evaluate` take a group's measurement. With that method and nothing else, the package's own `solve(q)`:

    | rows | as it is | with the measurement in pieces | its error | refined |
    |---|---|---|---|---|
    | 262 145 | 9 ms | 4 ms | 0.17 ε | no |
    | 270 000 | 2.0 s | 4 ms | 0.44 ε | no |
    | $3\times 10^{5}$ | 5.5 s | 5 ms | 0.33 ε | no |
    | $10^{6}$ | 17.0 s | 31 ms | 0.33 ε | no |
    | $10^{7}$ | 282 s (the roofline) | 0.35 s | 0.32 ε | no |

    Its errors are then the device's to the digit, on both instances (with the multipliers drawn again 0.36, 0.25 and 0.24 ε for 2.1, 3.9 and 13 s as it is). It is also how the host's passes are fastest (*Columns on the host*: the columns read once a stage), what a device's reduction does, and how the fan-out's runs add up (question 3: a sum made in runs was the most accurate of all). Where the pieces should go, in `_measure`, in the backend's product of one column or in the stages of the plan's step 2, is the session on the solve's to say. And the second level of refinement that the plan now has, rounds on the errors of the quadratic as given in a wide type, should be held against this instance: with the kernel in three words such a product is 1 to 2 ns an entry on the host and a tenth of that on the device, where BigFloat takes 30 µs a row of this one column (*The steps in the package*, at its end).
    *Built since, and checked here.* The session on the solve has put the pieces in `_measure` itself (`claude/epic-franklin-d2cv93` at `e082eba`, 2026-12-28: on the host a group of more than 4 096 rows is measured 4 096 rows at a time, the pieces' sums added in pairs; a shorter group, and any on a device, by one product as before). On this machine, each run alone, four threads:

    | on the host, ms | `main` | `e082eba` |
    |---|---|---|
    | the reproducer's `solve(q)`, $10^{6}$ rows; $10^{7}$ | 17 000; 282 000 | 19 to 30; 365 to 399 |
    | the roofline: L0, `solve(q)`, $10^{6}$; $10^{7}$ | 16 994; 281 539 | 18.7; 237 |
    | L0 with a graded diagonal, $10^{6}$; $10^{7}$ | 10 463; 133 620 | 18.6; 236 |
    | L1pairs, $10^{6}$; $10^{7}$ | 44.8; 67 947 | 45.0; 597 |
    | `solve(q, W)`, four sources, L0, $10^{6}$ | 35.2 | 40.5 |
    | `applyA!` on a vector; `evaluate`, L0, $10^{6}$ | 1.09; 0.85 | 1.15; 0.93 |

    With no method of this study's in the way (`hostSolveLoss.jl package`, `results/hostSolveLoss-e082eba.txt`) the solve is not refined at any size to $10^{7}$ rows, with the multipliers drawn again too, and is within 0.11 to 0.55 ε of the exact solution. What is slower is what a piece costs where its product is small: on one column of $10^{6}$ rows a solve for four sources is 15% slower and a product with $\mathbf{A}$ or a value 6% to 9%; at $10^{7}$ rows none is, and the sweeps of Part 1 by rows and by columns on that branch are within their own spread of `main`'s (0.93 to 1.08 and 0.95 to 1.03 for the direct solve; `pointGrowth-0a695fa-Qe082eba-{rows,columns}.txt` in the playground). `evaluate` is off by $`4\times 10^{-6}`$ to $`3\times 10^{-3}`$ of the value up to $`3\times 10^{6}`$ rows and by $`2\times 10^{-2}`$ at $10^{7}$, on the device as on the host: its other sums over the rows are whole still, and the value needs more than a last place of each (*The steps in the package*, at its end). Not in pieces at that commit: a complex group of a mixed quadratic, which `_measureCoordinates` measures by one product (`src/mixed.jl:833`). On the device its tests pass: `test_solve.jl` 7 292 of 7 292 and `test_quadratic.jl` 1 680 of 1 680 with CuArrays in the debugging tier (`results/tests-cuda-e082eba.txt`).

    *And at `52754e0`*, the same branch later that day, where a complex group on a mixed quadratic's coordinates is measured in pieces too (`306a5f8`, which closes the gap just named) and two more commits stand on findings of this study (12 and 13, below): the reproducer's lines are `e082eba`'s to the digit, errors and values, with solves of 4 ms to 0.36 s (`results/hostSolveLoss-52754e0.txt`); Part 1's sweeps on the CPU by rows, by columns and in pairs are within 0.92 to 1.04, 0.96 to 1.01 and 0.90 to 1.10 of `main`'s for the direct solve (the last at one size, a solve of 14 ms whose seven calls spread to 55 ms, and 13.6 ms for 13.4 without the status counts; `pointGrowth-3facd96-Q52754e0-{rows,columns,pairs}.txt` in the playground); and on the device five test files pass every test, 16 354 of them (`results/tests-cuda-52754e0.txt`).

11. **A device solve under the sampling profile stopped once and never came back.** The first run of `pointGrowth.jl pairs gpu`, whose block plan's chunks are tasks of their own, stopped in its first solve, at 8 blocks, and stood for 43 minutes with every thread in a wait; `SIGUSR1` and `SIGQUIT` printed nothing, and it was killed (`deviceTests/logs/session-2026-12-27/logs/pairs-gpu-hang.txt`). The same command for the same 8 blocks, under the same profile, then ran in two minutes (`results/pointGrowth-33e5a88-Q774b9b5-pairs-gpu-profiled.txt` in the playground). I did not find the cause, and the profile is a suspect only: the device's sweeps by blocks were then run without it (`--noprofile`), under a time limit, and have no shares.
12. **On a long chain two thirds to three quarters of the direct solve is one number, the factored part's scale.** The compression takes $\lVert\mathbf{A}\rVert$, whose factored term is $`\lVert\mathbf{U}\lvert\mathbf{C}\rvert\mathbf{U}^{\dagger}\rVert`$ (`_factoredScale`, `src/quadratic.jl:2432`): the largest eigenvalue of the stacked groups' Gram matrix balanced by their cores, which `_gramNorm²` (`src/quadratic.jl:2186`) takes from all of that matrix's eigenvalues (`hermitianEigenvalues`). A block plan takes it chunk by chunk, and `:auto` takes a chain as one chunk: the matrix is of the order of all the chain's columns, and its eigenvalues are a tridiagonalization of that order, on one thread with faer, at every solve.

    `experimental/fanOut/chainScale.jl` (`results/chainScale-774b9b5.txt`: chains of blocks of 200 rows, a family of three columns a link; the machine alone, four threads; ms):

    | blocks | columns | `solve(q)`, direct | `_factoredScale` | of the solve | LAPACK, all the eigenvalues | the largest alone | Lanczos, 40 steps | 20 steps | the largest row sum of moduli |
    |---|---|---|---|---|---|---|---|---|---|
    | 128 | 477 | 25.8 | 9.6 | 37% | 4.01 | 2.70 | 0.82 | 0.42 | 0.03 |
    | 512 | 1 917 | 1 471 | 988 | 67% | 185 | 160 | 8.63 | 4.31 | 0.86 |
    | 1 024 | 3 837 | 9 903 | 6 737 | 68% | 1 417 | 1 344 | 76.2 | 38.2 | 5.50 |
    | 2 048 | 7 677 | 66 933 | 49 257 | 74% | 13 588 | 13 301 | 362 | 181 | 21.9 |

    - *The matrix is a band at every length*: half-band 8, with 2.4% of its entries not zero at 128 blocks and 0.15% at 2 048. A family joins two neighbouring blocks, so its columns meet those of its own link and of the links beside it only.
    - *The same number by other ways.* LAPACK's eigenvalues on four threads take a fifth to a quarter of faer's time on one from 512 blocks, and asking it for the largest alone saves little, since both tridiagonalize. Forty steps of Lanczos on the dense matrix give the number to its last places ($10^{-15}$ of it) in 0.36 s where the package takes 49; twenty steps are within $`2\times 10^{-9}`$ of it, from below. How many steps a matrix needs is its gap's to say, and this chain's largest eigenvalue stands apart. The largest row sum of moduli, one pass, is a bound from above, 50% over at every length. On the band each of these is linear in the chain.
    - *As a bound that is proven* (asked by the session on the solve, which means to keep $\lVert\mathbf{A}\rVert$ the largest eigenvalue to rounding): Lanczos until two steps in a row move its Ritz value $\theta$ by no more than 4ε of itself, then the Cholesky factorization of $\mu - \mathbf{G}$ with $\mu = \theta(1 + c\,p\,\varepsilon)$, $p$ the order, whose success says that no eigenvalue lies above $\mu$ (the same file; ms):

        | blocks | order | all the eigenvalues, as now | dense: Lanczos (steps) | the factorization, LAPACK; the package's `isPositiveDefinite` | together | on the band: Lanczos (steps) | the factorization (`dpbtrf`) | together |
        |---|---|---|---|---|---|---|---|---|
        | 32 | 117 | 0.37 | 0.04 (15) | 0.03; 0.04 | 0.07; 0.08 | 0.043 (16) | 0.006 | 0.049 |
        | 64 | 237 | 1.61 | 0.09 (15) | 0.16; 0.19 | 0.25; 0.28 | 0.069 (17) | 0.012 | 0.081 |
        | 128 | 477 | 8.93 | 0.52 (22) | 0.54; 1.29 | 1.06; 1.81 | 0.130 (19) | 0.024 | 0.154 |
        | 512 | 1 917 | 957 | 4.99 (23) | 14.8; 44.4 | 19.8; 49.4 | 0.499 (23) | 0.091 | 0.590 |
        | 1 024 | 3 837 | 6 579 | 52.3 (27) | 123; 401 | 175; 454 | 1.46 (27) | 0.190 | 1.65 |
        | 2 048 | 7 677 | 48 492 | 318 (35) | 723; 3 319 | 1 041; 3 637 | 2.88 (35) | 0.390 | 3.27 |

        $\theta$ is within $`3\times 10^{-15}`$ of the package's number at every length, from below. The factorization succeeds at $c = 1$, 4 and 16 at every length, by all three, and at $c = 0$ at some lengths and not at others, as it must where $\mu$ is the eigenvalue to its rounding. Dense, it is cheaper than the eigenvalues from the smallest order here (117), 46 times at 2 048 blocks by LAPACK on four threads and 13 times by the package's own factorization on one; on the band it is linear in the chain, 3.3 ms where the package takes 48 s.
    - *What the solve needs of the number I did not establish.* `normBound(q)` shares it bit for bit by design (the comment at `_gramNorm²`), and a bound or an estimate in its place would move every tolerance that hangs on $\lVert\mathbf{A}\rVert$. That is the package's to say; the script changes nothing.
    - *Without it the solve is still cubic*: what remains, 26% to 33%, is dense algebra of the same order (faer's products 10% to 12% of the solve and the inertia's count 6% to 8% by a profile, `deviceTests/logs/session-2026-12-27/logs/try-chain-checks.txt`), 0.5, 3.2 and 17.7 s at 512, 1 024 and 2 048 blocks, where the band would make all of it linear (question 4).
    - *Built since, and checked here.* The session on the solve has made the number a bound proven by a factorization, past order 512 and on the band where the matrix has one (`claude/epic-franklin-d2cv93` at `52754e0`: `src/linalg/largestEigenvalue.jl`, `_PROVEN_ORDER`). On this machine, alone, four threads (`results/chainScale-52754e0.txt`, a call each; the sweep `pointGrowth-3facd96-Q52754e0-chain.txt` in the playground, the least of up to seven calls, has 410, 2 717 and 16 653 ms for the three longest, and 256 blocks; ms):

        | blocks | `solve(q)`, direct: `main` | `52754e0` | `_factoredScale`: `main` | `52754e0` | of the solve | the number itself |
        |---|---|---|---|---|---|---|
        | 128 | 25.8 | 26.5 | 10.1 | 9.8 | 37% | 8.9, all the eigenvalues as before |
        | 256 (the sweep) | 186 | 83.8 | | | | |
        | 512 | 1 497 | 462 | 988 | 30.3 | 7% | 0.50 |
        | 1 024 | 9 884 | 2 710 | 6 755 | 160 | 6% | 1.34 |
        | 2 048 | 66 971 | 16 505 | 49 270 | 848 | 5% | 6.39 |

        A long chain's solve is 2.2 to 4.1 times faster from 256 blocks, and below the order nothing moves. The number is the bound $\mu$, above this script's $\theta$ by $p\,\varepsilon$ of it ($`4\times 10^{-13}`$ to $`2\times 10^{-12}`$), in the band's time. What is left of `_factoredScale` is the dense matrix that the number is taken from, formed and balanced at every solve (59 million entries at 2 048 blocks). And what is left of the solve is what the bullet above foresaw, 0.46, 2.7 and 16.5 s for 0.5, 3.2 and 17.7: dense algebra of the order of all the chain's columns. By a profile on that commit at 512 and 1 024 blocks (`deviceTests/logs/session-2026-12-27/logs/chainByFunction-52754e0.txt`), of the package's samples: faer's product kernels 34% and 44% (they carry no caller); the count of negative eigenvalues, a factorization of the bordered matrix, 27% and 24%; the balanced Gram matrix 11% and 9%. The status's own count at a second shift, for which the system is formed again, is three tenths of the solve by the sweep's own lines: 284, 1 926 and 11 295 ms without the status counts. The band is what takes these (question 4).
    - *It is the chain's*, as far as this study saw. A wide group of one block has a few hundred columns, and there the eigenvalues are not among the first 28 functions of the solve's profile (under 3% at 384 columns, beside a basis that is half of it); independent parts are chunks of their own. On the device a long chain's solve is the host's: 10.6 and 68.3 s at 1 024 and 2 048 blocks (Part 1).
13. **The fast form's setup does not take its product in twice the precision by the package's kernel, and this README said that it did.** Question 6 put 70% to 93% of the prototype's setup in the products in twice the precision "through `_addTwiceTimes!`". They do not go through it. `_covered` and `_few!` (`experimental/familyForms/`) write $`\mathbf{u} - \mathbf{R}\mathbf{a}`$ as `u .- R * a`, which for a matrix in Float64 and a vector in Double64 is LinearAlgebra's generic product (`generic_matvecmul!`), Double64 term by term: 14.7 ms for $10^{5}\times 24$ where the package's kernel takes 2.8. I had measured the kernel, and the share of the setup under those two functions by a profile, and joined the two by reading and not by a profile that names the product. The session on the solve built the kernel's pieces on that word (`7e57caf`): the kernel is 1.9 to 4.3 times faster for it, which serves the package's own calls of it, and the setup's seconds did not move. `setupThroughKernel.jl` is the reproducer and the measure (question 6): with the two functions defined again to take the product by the package's, nothing else changed, the setup is 1.3 to 2.7 times faster, on one thread or four, with `solveFast`'s solutions the same to $`1.5\times 10^{-16}`$ and the prototype's tests passing as before. What is left then is not the kernel: the covered columns' passes in two words and their products with $\mathbf{Q}$.
14. **One assertion of the family forms' tests fails on `main`, because the package got better.** `experimental/familyForms/tests.jl:115` asserts that the package's `solve` is off by more than $10^{4}\,\varepsilon$ on a light family in the span of heavy ones, at $2^{30}$ ("what it is for"). On `main` the package's solve is within 0.93 ε of the exact solution there, so the testset fails, 3 of 4, and the file run as its header says stops at it. At $2^{40}$ the same assertion still holds. `julia --project=. experimental/familyForms/tests.jl` shows it; `setupThroughKernel.jl testsForms asIs` runs the testsets behind it too, and 167 of 168 tests pass (`results/setupThroughKernel-tests-774b9b5.txt`).

## What is open

In the order in which I would take them.

1. **The cores' code.** A cluster's core formed and factored in twice the precision (the fast form's `_core` and `_factored!`) is the serial share of every wide cluster (question 1). Until it is rewritten no fan-out pays where a cluster has more than a hundred columns on few rows.
2. **The package's passes in pieces, on the host.** Not a prototype's finding only: the package's own passes over the rows are whole-array broadcasts followed by products, as the prototype's first stages were. Measured here: 2.2 times on a point of the fast form. Not measured: what it gives the package's solve as it is. Its sums' last places come with it (the next item).
3. **A group's measurement on the host, where an offset cancels it** (*Found on the way*, 10): taken by one inner product over all the rows it loses the roofline's instance from $2^{18}$ rows, in the solve and in the residual that judges the solve, and the refinement's BigFloat over the rows then makes a host solve at $10^{7}$ rows 282 s. Taken in pieces of rows it is right to its last place, and the package's own solve with that one measurement in pieces takes 31 ms and 0.35 s there, unrefined. Built since by the session on the solve, in `_measure` itself and for a mixed quadratic's complex groups too, and checked here to `52754e0` (*Found on the way*, 10). Not measured: which other instances of the tests and the playground were refined for this reason alone. For the value and for a residual that is to be trusted beyond a last place, the measurement needs two words (*The steps in the package*, at its end).
4. **Long chains** (*Blocks in a chain* in Part 1; *Found on the way*, 12). Three things, in the order of their cost: the factored part's scale, which is two thirds to three quarters of a long chain's direct solve and asks for one eigenvalue, or a bound, where all of them are computed; the chain's small system by its band, which is everything else that grows with the cube of the length (question 4); and for the fast form a setup that takes a column against its neighbours' columns only, without which it is not made beyond a hundred blocks. The first is built since by the session on the solve, a bound proven by a factorization past order 512, and a long chain's solve is 3.2 to 4.1 times faster for it (*Found on the way*, 12); the other two are open. The photonic program's joins are not chains, and what their pattern is decides how much of this carries over.
5. **The direct solve in Float32 on a device.** Two things stand in its way as the package is (*Found on the way*, 1 and 6): the small set's threshold, which takes two rows in five of a graded diagonal, and the bordered system formed again on the host from columns copied down. Neither is in the fast form's stages; both are in what the package would keep around them.
6. **A Blackwell node's four rates**, which decide the toggle there and take minutes each with the sets here: the link's rate a device, alone and all at once, from page-locked memory (`crossing`); the host's Gram matrix and passes by the piece (`hostPanels`); cuBLAS's Float64 product by shape (`shapes`); the kernel in three words (`setup`). And the toggle's own table (`toggle`, `shared`, `beyond`).
7. **Several devices.** The prototype needs `to` and `synchronize` by worker and each worker's task bound to its device, a few lines; then `scaling`'s strong and weak tables on real devices, and `beside` with a device a program. What to look for is in question 2.
8. **A split by stage on a low-end card**: the Gram matrix shared between the device and the host's cores from columns that both hold, the passes on the device. 33 ms for 49 by the stages measured apart (*Columns on the host*); not built.
9. **Storage in Float32**, for columns whose data are single precision: twice the rows a device, half of every crossing. Not built; the stages would not change.
10. **Batched stages** for many small parts, and for the hierarchy's many small programs on one device (question 4, question 7). Measured as kernels; the prototype's stages are still a launch a unit.
11. **Cells.** Where multipliers are constant on regions, a point's Gram matrix without a pass, and the dual's value and gradient with none either. Measured for the Gram matrix as a kernel; it needs the hierarchy's regions to say how many rows a cell has.
12. **The setup on workers**: the kernel in three words is measured on the device and built on the host's threads. The prototype's setup does not call it (two lines would: *Found on the way*, 13), and once it does the cost is its loop over a covered column, passes in two words and products with $\mathbf{Q}$ at every round, on one thread (question 6).
13. **What the prototype refuses**: couplings, rules, equalities, the small set, the shift, and the fast form's estimate of its error. Each keeps the shape of the requests (sums over rows, small matrices back) by the argument of *The steps in the package*, and none was run.
14. **The block plan's fronts**, on a pattern that has them (question 4).
15. **The link at 40% of its nominal rate.** Generation 4 with 16 lanes carries 12.4 GB/s here from page-locked memory, registered or the driver's own. I did not find why, and it is the number on which every streamed line of this README rests.
16. **Whether a point's bits should depend on the device's memory.** They need not (the prototype's resident columns are taken by the panels that streamed ones come in), at a quarter of a resident point's time. Sean's to decide.
17. **Part 1's gaps**, each said where its numbers are:
    - *$10^{8}$ rows.* The growth sweep's instance (24 columns a row) is 19.8 GB there and the process was stopped by its cap while making it: the host's largest size is $3\times 10^{7}$ rows and the device's $10^{7}$. The roofline's instance (one column) reaches $10^{8}$ rows on the device in both types; on the host only its primitives were run there, a solve being most of an hour a call as the code stands (*Found on the way*, 10).
    - *The host's roofline at $10^{7}$ rows* has its operations from a run beside another process, at four threads only; at one thread and at twenty-four the operations were run at $10^{6}$ rows and the primitives at $10^{6}$ and $10^{7}$. The host's Float32 and κ = 0.25 files have their operations at $10^{6}$ rows only.
    - *The device's Float32 roofline at $10^{8}$ rows* was stopped by hand in `DirectEigen` after 23 minutes; the rows after it were not run.
    - *Columns* on the host to 1 500 for the direct solve (3 000 and 4 000 foreseen at six and ten minutes a call), to 768 for conjugate gradients and to 384 for the fast form, whose setup would have taken 19 minutes at 768. The lines from 384 columns ran beside checks of this session's own.
    - *A chain* to 2 048 blocks for the direct solve (4 096 foreseen at nine minutes a call) and to 128 for the fast form (its setup at 256 foreseen at twelve minutes).
    - *Conjugate gradients* were not run where the two sizes before foresaw more memory than there is or more than two minutes a call; each table says where.
    - *The device's sweeps by blocks have no shares*: they ran without the profile after the first of them stopped under it (*Found on the way*, 11).
    - *The playground's `roofline.jl` as it is* ran at $10^{6}$ rows only, for its L0 solve's time beyond; `gpuCounts.jl` ran beside another process, its numbers being counts.
    - *Peak memory* is the process's high-water mark above what it held before the call, and the device pool's: what the collector had not yet returned is in it.

## Files, and how each was run

In this folder:

| file | what it holds |
|---|---|
| `fanOut.jl` | the module `FanOut`: `fanOut` (with `streamed`, `budget`, `ahead`, `gram`, `overflow`, `hostPanel`), `footprint`, `loadPoint`, `solvePoint!`, `gather`; the stages `gramStage!`, `rowsStage!`, `correctStage!` |
| `testsFanOut.jl` | its tests, run by hand; with `cuda`, on the device too (621 pass) |
| `measureFanOut.jl` | the sets `kernels`, `point`, `scaling`, `precision`, `small`, `setup`, `beside`, `counts` |
| `measureLevers.jl` | the sets `crossing`, `hosted`, `toggle`, `beyond`, `shared`, `hostPanels`, `scaled`, `rounds`, `cells`, `shapes`, `twice`, `runs`, `batched`, `triangle`, `streamed`, `partial`, `tasks`, `spread`, `cores`, `stages`, `widened`, `wide` |
| `float32SmallSet.jl`, `hostSolveLoss.jl`, `chainScale.jl`, `setupThroughKernel.jl` | the reproducers of *Found on the way*, 1, 10, 12 and 13; the second with the sum that is its cause, the third with the number's cost by other ways, the fourth with the setup's seconds once its product is the package's kernel, and the prototype's tests with it |
| `results/` | every set's output, `<set>-774b9b5.txt`, each under its machine sheet and its command; `tests-cuda-774b9b5.txt`, `tests-cuda-more-774b9b5.txt` and those of the two branches built since, `tests-cuda-d60e6e5.txt` and `tests-cuda-22cf9d3.txt`, `tests-cuda-e082eba.txt` and `tests-cuda-52754e0.txt`; the reproducers' outputs; `precision-d27c8b9.txt`, `precision-d60e6e5.txt` and `precision-22cf9d3.txt`, that set on the refactoring's `claude/basis-by-distance`; and on its `claude/epic-franklin-d2cv93` `hostSolveLoss-e082eba.txt` and `hostSolveLoss-52754e0.txt`, the reproducer on the measurement in pieces, with `chainScale-52754e0.txt`, `twice-52754e0.txt`, `setup-52754e0.txt` and `setupThroughKernel-52754e0.txt` |

In the playground's `experiments/` (branch `claude/fan-out-study`), with their results in `experiments/results/`:

| file | what it holds |
|---|---|
| `machineSheet.jl` | the sheet that every result file starts with |
| `deviceRoofline.jl` | `roofline.jl`'s primitives and operations on the CPU or a CuArray, in Float64 or Float32, at several sizes and thread counts |
| `pointGrowth.jl` | the sweeps of Part 1.4: time, shares and peak memory of a point by rows, blocks and columns (`--noprofile` leaves the shares out) |
| `callClocks.jl` | clocks on every entry point of the package's linear algebra (faer's kernels show no Julia frame to a sampling profile) |

`774b9b5` is the commit of `src/` that everything here was measured at (Quadratics' `claude/epic-franklin-d2cv93`, which `main` has had since #39, 2026-12-27 23:28 UTC, with nothing changed under `src/` or `test/`); each result file's sheet has the commit of this branch that its script ran from. The playground's own scripts ran from its `main` (`d3fcab8`).

Everything was run from an environment outside both repositories, a copy of the machine's `deviceTests` (CUDA.jl 6.6.0, JLArrays 0.5.0, Adapt, both packages by path), so that no committed environment has CUDA.jl in it. From the repository's root, one process alone on the machine, pinned to the performance cores (`taskset -c 0-15`) and under a cap on its memory (50 GB):

```
julia --project=ENV --threads=4 experimental/fanOut/testsFanOut.jl cuda
julia --project=ENV --threads=4 experimental/fanOut/measureFanOut.jl kernels
julia --project=ENV --threads=8 experimental/fanOut/measureFanOut.jl point small setup beside counts precision
julia --project=ENV --threads=16 experimental/fanOut/measureFanOut.jl scaling
julia --project=ENV --threads=8 experimental/fanOut/measureLevers.jl crossing hosted toggle beyond hostPanels rounds cells shapes twice wide
julia --project=ENV --threads=8 experimental/fanOut/measureLevers.jl runs batched triangle streamed partial tasks spread cores widened
julia --project=ENV --threads=9 experimental/fanOut/measureLevers.jl shared
julia --project=ENV --threads=16 experimental/fanOut/measureLevers.jl scaled stages
julia --project=ENV --threads=4 experimental/fanOut/float32SmallSet.jl
julia --project=ENV --threads=4 experimental/fanOut/hostSolveLoss.jl [cuda]
julia --project=ENV --threads=4 experimental/fanOut/chainScale.jl [--long]
julia --project=ENV --threads=4 experimental/fanOut/setupThroughKernel.jl [--long] | tests | testsForms [asIs]
```

and from the playground's root

```
julia --project=ENV --threads=T experiments/deviceRoofline.jl cpu|gpu Float64|Float32 1e6 1e7 [--blas=B] [--kappa=K] [--rows=primitives,L0]
julia --project=ENV --threads=4 experiments/pointGrowth.jl rows|pairs|chain|columns [gpu] [--to=N] [--noprofile]
```

Each result file has its own command in its first line. `--quick` runs any set at small sizes, to check the script. The times are the least of a few warm calls unless a line says least, median and worst; a device's are taken with the device synchronized. The scripts that queued the runs, and the logs of the few checks that have no set of their own, are on the machine in `deviceTests/logs/session-2026-12-27/`: the link's rate by the kind of host memory, the product's shape under a sustained load and the package's result at $10^{7}$ rows; the checks of the host solve's loss and of the refactoring's `claude/basis-by-distance` (`logs/try-solve-checks.txt`); the chain's profile by function and its device solve's two levels (`logs/try-chain-checks.txt`); and what there is of the run that stopped (`logs/pairs-gpu-hang.txt`).

What ran beside something else: the test files (three or four processes at once: not timings); the `precision` set (beside the last test process); the host's roofline at $10^{7}$ rows, operations only (its primitives and its $10^{6}$ rows were run again alone); the host's sweep by columns from 384 columns, beside checks of this session's own on the efficiency cores; and the first minute of the device's sweep by columns, whose first three sizes were run again alone. Each says so where its numbers are. The first `toggle` lines with units left to the host, and the first run of `shared`, had a host worker on every thread and none left to drive the device; `shared` was run again with nine threads, and the README says where a `toggle` line is affected. And of the checks of 2026-12-28: the device's tests on `52754e0` and `22cf9d3` (four processes at once), and the prototype's tests through `setupThroughKernel.jl` (on the efficiency cores beside them): tests, not timings. The first record of `setupThroughKernel.jl` on the base began beside a check on the efficiency cores and was run again alone; the one here is the second.

**The follow-ups** that the session on the solve asked of this study on 2026-12-28 have folders of their own beside this one, each with its README: `experimental/testTime/` (where a test file's compilation goes, and what each remedy saves), `experimental/dualSolveClocks/` (a dual solve's seconds by entry point, its allocations, and what a held basis does) and `experimental/hostPasses/` (the host's passes over the rows by line, and what pieces and tasks give each). Their scripts for the last two are the playground's `experiments/entryClocks.jl`, `dualSolveClocks.jl` and `hostPasses.jl`.

## The brief

As it was handed over on 2026-12-27 (commit `fa67e30`), unchanged but for its title.

Nothing is measured here yet. This is the brief of the study that is to fill this folder: W28 of the plan (`docs/plans/plan.md`, §5.11), handed on 2026-12-27 to a session of its own on a machine with one or more NVIDIA GPUs, by the session that is building the families' factored forms into the solve. The package does not load this folder, and CI does not run what is in it.

### The goal, in Sean's words

"We want to exploit any possible concurrency that we can. The medium term goal for photonics is a billion degrees of freedom, meaning variables in the lowish 10^10 frame, across a node of Blackwells -- we need to be able to saturate the available compute at scale. To a large extent this is already taken care of by the higher level multiplier hierarchy scheme, but having the ability to fan out a single solve is still highly desirable."

And on what counts: "the thing I really care about is relative scaling. A long fixed setup time doesn't really bother me if it means we can ultimately access larger system sizes."

This is an investigation. It measures, and it builds prototypes outside the package. It decides nothing in `src/`.

### Where to start

Two repositories: **Quadratics.jl** (the package) and **subSetSum-playground** (the model problem, the harnesses and every benchmark script, in its `experiments/`).

- Branch from Quadratics' `claude/epic-franklin-d2cv93` (head `208cce3` or later), not from `main`, until that branch is merged; then from `main`. It is `main` with #38 plus what this study needs and `main` does not have yet: this file, the fast form of the families' factored forms (`experimental/familyForms/fastForms.jl`, `measureFast.jl`, its README's *The fast form*) and the plan's §5.10 *At speed* and §5.11 (W28).
- The playground: `main` (its `claude/epic-franklin-d2cv93` has only harness tooling more).
- Read first, in this order: both `CLAUDE.md` files; Quadratics' `docs/plans/plan.md` §5.10 and §5.11; `experimental/familyForms/README.md` from *The fast form* on; the developer notes' §9 (performance, devices, reproducibility: the roofline, the GPU counts, what a GPU's fused multiply-adds do to bit-identity) and §3 with "The border" in §6 (blocks and the block plan); the playground's `experiments/README.md` (which script measures what, how results files are named, "A version of Quadratics under development").

### What must not be touched

Step 1 of "the form in the package" is landing on the branch above while you work, and steps 2 to 4 follow it. They change `src/solve/columnBasis.jl`, `src/solve/compression.jl`, the bordered system, `src/linalg/backends.jl`, `src/types.jl`, the developer notes' §6 and §9 and the plan's §5.10.

- No change under `src/`, `test/`, `docs/developer-notes.md`, `docs/manual.md` or `docs/plans/`. If something there looks wrong, write it down with a reproducer and tell Sean; do not fix it.
- Your work goes in new files only: this folder (whose README then says what it shows and what is open, as `experimental/` asks, with this brief kept below it or replaced by its answers), and new scripts in the playground's `experiments/` with their results in `experiments/results/`, named as the README there says (`<script>-<commit>.txt`).
- Never push to `main`. One branch a repository, a pull request for Sean when a part is ready. Do not commit a package `Manifest.toml`; CUDA.jl goes in an environment of its own on that machine, not in the committed ones (both READMEs say how).

### Part 1: what the code does today on that machine

Nothing here needs new code beyond drivers. It gives every later number its baseline, and it is useful by itself.

1. **The machine.** CPU model, cores, memory, each GPU's model and memory, driver and CUDA versions, Julia's version, BLAS and its thread count. Every result file starts with it.
2. **The device path runs.** Quadratics' tests with `QUADRATICS_CUDA=true` in the debugging tier, from an environment with CUDA.jl (README, "On a machine with an NVIDIA GPU"), at four Julia and four BLAS threads as the tests ask: at least `test_quadratic.jl`, `test_solve.jl`, `test_columnBasis.jl`, `test_blockedSolve.jl`, `test_lagrangian.jl` and `test_stress.jl`. Report what fails; a failure on a GPU that JLArrays does not show is a finding.
3. **The roofline.** The playground's `roofline.jl`, `gpuTimes.jl`, `gpuCounts.jl`, `benchmarks.jl` and `threads.jl` as they are, on the CPU (1, 4 and all threads) and on a CuArray, in Float64 and Float32: each operation against the memory traffic it cannot avoid, at $n = 10^{6}$, $10^{7}$ and as far as memory goes. The notes' §9 has the same tables from a desktop processor to hold them against.
4. **How a point grows.** `solve(q)` by the direct methods (`:auto` block path), by `ConjugateGradient`, and the experiment's `solveFast`, over three sweeps: rows $10^{3}$ to $10^{8}$ in one block, blocks 8 to 4096 in pairs and in a chain (the shapes of `measureFast.jl scaling`), and columns 24 to 4000 at fixed rows. For each: time, the share spent in products over the rows against the share in small dense algebra on the host (`blockScaling.jl`, `blockCrossovers.jl` and `profile.jl` show how the package is timed and profiled), and peak memory.

### Part 2: one solve fanned out

**What is known** (plan §5.11). In the fast form a point's work over the rows is products on columns that do not change from point to point: the weighted Gram matrix of the columns held, block by block, and a few products of those columns with vectors. Each block's part is independent of the others' and is all of the work that grows with the rows. The cores are small matrices, independent cluster by cluster, on the host. Blocks that no family joins have small systems of their own. What is serial today is the small system of one part, which is dense, and the setup. Twice the working precision is needed in two places only, and neither is a product over the rows at a point: what a column leaves outside the columns that cover it (formed once, in the setup), and small cores whose terms cancel.

**To find out**, each with numbers from that machine:

1. *The serial share.* Of a point in the package's direct solve and in the fast form, at sizes where the rows dominate: products over the rows, small dense algebra, everything else. What speedup does that allow on 8 devices, and what bounds it: the small system's order against the rows of a block.
2. *The unit that is fanned out.* A prototype in this folder that keeps each block's (or each part's) columns on a device, forms the point's weighted Gram matrix and products there, and brings only small matrices back. One GPU against the CPU's threads; several GPUs if the machine has them (one task a device), with strong scaling (one program over more devices) and weak scaling (rows a device fixed). Is the unit a block or a part? What crosses between host and device at each point, in bytes and in launches (the package counts both: `gpuCounts.jl`)?
3. *Precision on the device.* Float64 against Float32 throughput on that hardware. The Gram matrices a device returns against the host's, in $\varepsilon$ of their terms: the rule is certificates to rounding, a GPU may fuse a multiply and an add, and an exact comparison with the host holds only where it does not (notes §9, the test suites on a GPU). Whether anything a point needs has to be formed in twice the precision on a device, or whether the fast form's finding holds there too.
4. *The small system.* Its order $P$ (the columns of a part) against the rows: where dense $O(P^{3})$ on the host overtakes the products (today a chain of 64 blocks, one part of 237 columns, takes 4.9 ms a point, and 512 blocks in pairs, 256 parts of 15 columns each, 105 ms), what the block plan's order would save, whether its fronts and the parts' small systems fan out, and what a dense factorization on the device (CUSOLVER, Float64) does in its place.
5. *Memory at the target.* For $10^{9}$ to $10^{10}$ variables: what one device and one node can hold of dense columns in Float64 and Float32, and so which of the photonic program's families must never have their columns formed (diagonal, pointwise and rule families act without them: notes §10, §11 and §12). A table of budgets, not a design.
6. *The setup.* It is dense over the rows of a part and slow in the prototype (a chain of 64 blocks, 237 columns: 18 s). Its per-block Gram matrices are the same products as a point's; its products in twice the precision have a kernel for the host alone (`_addTwiceTimes!`, in three words since #38: do not reorder or simplify its operations). How does the setup grow, which of it can run on devices, and can it be made in parts (a dual solve rewrites about a quarter of its columns at every outer step)?
7. *Beside the hierarchy.* The multiplier hierarchy runs many programs side by side, which already fills devices. Measure both on the same hardware: $N$ programs with one device each against one program over $N$ devices. At what size does a single program need more than one device, and do the two ever ask for the same devices?

### What to hand back

- The scripts, their results files, and this README: what was measured, on what, what it shows, what is open. Tables with units; medians and worsts where a number varies; the machine sheet.
- A page for the plan's §5.11 in the README, under a heading of its own: for each of the seven questions the answer or "not settled, because". The session on the solve merges it into the plan.
- What the interfaces of steps 2 and 3 should look like from the device's side: what a point asks of a device and what comes back. Step 2 ("factors not formed": the bordered system takes the Gram matrix of columns that stay where they are) is the step that lets the package itself fan out, so say what would make that easy or hard.
- Report faithfully. A run that failed, a comparison that was skipped, a number from a busy machine: say so beside it.

### House rules that bite on this work

- Every type and operation supports GPU arrays: arrays are type parameters, operations are broadcasts, reductions and matrix products, never scalar indexing. Prototypes follow it too.
- Timings: four Julia and four BLAS threads unless the sweep is over threads; one process alone on the machine; say when it was not.
- Tolerances are explicit parameters. Exact references (dense, BigFloat) wherever a size allows.
- camelCase, Greek letters where the notes use them, 80 columns, nothing exported, a declared return type on every function.
