# The host's passes over the rows, ranked

**Status: measured, 2026-12-28.** Asked by the session on the solve: none of the package's passes over the rows uses the host's threads; for the direct solve of a long quadratic, which pass is how much of it, and what does each gain taken in pieces of rows on tasks, so that they are threaded in that order? Nothing under `src/` is changed: the script is in the playground (`experiments/hostPasses.jl` on its branch `claude/fan-out-study`, with `entryClocks.jl`), its records in `experiments/results/`, and this folder has what they say.

Everything is of Quadratics' `claude/epic-franklin-d2cv93` at `52754e0`, where a group's measurement is taken in pieces already, on an i9-12900K (eight fast cores, two memory channels), one process alone on the machine, eight Julia threads for the tasks, faer for the products. Two quadratics: the roofline's L0, one stiff column with its offset over a diagonal of multipliers, at $10^{6}$, $10^{7}$ and $10^{8}$ rows; and one block of 24 columns in eight families, a quarter of them in the span of the others (`pointGrowth.jl`'s rows), at $10^{6}$ and $10^{7}$.

## How it was measured

- **The products**, measured and not sampled: every call of the backend's `multiply!` and `innerProduct` is timed and put down to the line of the package that asked for it, by the call's own backtrace (a sampling profile cannot: faer's kernels show it no caller). A group's measurement, `_measure`, is timed whole, its thousands of short products not one by one.
- **The other passes**, sampled: of a profile's samples that hold a frame of the package and none of the clocked functions, the innermost line of the package and what stands on it: a broadcast, a reduction, a copy or a new array, or a loop of the package's own. The seconds that the clocks leave of the solve are divided as those samples fall.
- **In pieces on tasks**: each product over the rows is made again with random operands of its shape, whole as the package makes it, then 4 096 rows at a time on one task, on four and on eight; the measurement the same, its pieces' sums added in the package's order, with the package's bits; and four passes of the kinds that the samples show.

The clocks cost nothing that shows: the solve takes the same milliseconds before they are there (20.5, 239 and 2 395 ms for 20.4, 242 and 2 412).

## What a solve is made of

| quadratic | rows | `solve(q)`, ms | ns a row | products and measurements, clocked | broadcasts | reductions | copies and new arrays | loops of the package's own and other calls | if every product and measurement were in pieces on eight tasks, ms saved | on four |
|---|---|---|---|---|---|---|---|---|---|---|
| L0 | 1 000 000 | 20.4 | 20 | 25% | 45% | 10% | 14% | 5% | 2.77 (14%) | 1.65 (8%) |
| L0 | 10 000 000 | 242 | 24 | 28% | 43% | 11% | 13% | 5% | 35.4 (15%) | 29.8 (12%) |
| L0 | 100 000 000 | 2 412 | 24 | 28% | 47% | 11% | 9% | 5% | 358 (15%) | 301 (12%) |
| one block, 24 columns | 1 000 000 | 545 | 545 | 43% | 26% | 3% | 12% | 16% | 148 (27%) | 135 (25%) |
| one block, 24 columns | 10 000 000 | 10 350 | 1035 | 38% | 25% | 1% | 19% | 17% | 2 584 (25%) | 2 378 (23%) |

(The last column of shares has the lines beyond the first 24 in it too, 0.4% to 6% of a solve.)

- **L0's solve is 24 ns a row at every size, and a pass of the simplest kind is 0.85**: the solve is the time of 28 scaled copies of a vector. Its products and measurements are 25% to 28% of it, in eight lines; its broadcasts 43% to 47%, in a dozen lines; its reductions a tenth; new arrays and copies a tenth.
- **The block of 24 columns is 0.5 to 1.0 µs a row**: 38% to 43% in products and measurements, 18 lines of them at $10^{7}$ rows, and the rest in the lines of the columns' basis and of the compression: copies of columns, broadcasts over them, and loops.
- **No line is a tenth of a solve.** The dearest is 7% to 11% of L0 and 8% of the block; the order below is flat, and it is the same order at every size.

## The passes in their order

L0 at $10^{7}$ rows, 242 ms a solve (the lines at $10^{6}$ and $10^{8}$ rows are the same ones in nearly the same order: the record):

| ms a solve | of it | the line | what it is | whole, ms | in pieces on one task | on four | on eight | saved on eight, ms |
|---|---|---|---|---|---|---|---|---|
| 17.4 | 7.2% | `_smallSolution! (solve/bordered.jl:933)` | a broadcast |  |  |  |  |  |
| 15.4 | 6.4% | `_absWeightedGramTimes (solve/bordered.jl:805)` | a copy or a new array |  |  |  |  |  |
| 15.0 | 6.2% | `_absWeightedGramTimes (solve/bordered.jl:829)` | a broadcast |  |  |  |  |  |
| 12.6 | 5.2% | `_absWeightedGramTimes (solve/bordered.jl:823)` | a broadcast |  |  |  |  |  |
| 12.5 | 5.2% | `_absWeightedGramTimes (solve/bordered.jl:826)` | a product over the rows, 10000000×1 10000000×1 1×1, 2 calls | 7.58 | 8.80 | 3.64 | 3.00 | 7.55 |
| 12.4 | 5.1% | `_addFactorProduct! (quadratic.jl:2179)` | a product over the rows, 10000000×1 10000000×1 1×1, 2 calls | 7.66 | 8.49 | 3.27 | 2.85 | 7.81 |
| 10.3 | 4.3% | `_absWeightedGramTimes (solve/bordered.jl:834)` | a product over the rows, 1×1 ᴴ1×10000000 10000000×1, 2 calls | 5.05 | 5.44 | 2.96 | 2.47 | 5.29 |
| 10.1 | 4.2% | `_weightedGram (solve/bordered.jl:93)` | a product over the rows, 1×1 ᴴ1×10000000 10000000×1, 2 calls | 5.07 | 5.53 | 3.04 | 2.71 | 4.72 |
| 9.29 | 3.8% | `_borderedSystem (solve/bordered.jl:225)` | a broadcast |  |  |  |  |  |
| 9.29 | 3.8% | `_fromSmallSolution! (solve/bordered.jl:977)` | a broadcast |  |  |  |  |  |
| 8.60 | 3.5% | `_borderedSystem (solve/bordered.jl:203)` | a broadcast |  |  |  |  |  |
| 8.06 | 3.3% | `_pointwiseErrors! (solve/helpers.jl:357)` | a broadcast |  |  |  |  |  |
| 8.06 | 3.3% | `_borderedSystem (solve/bordered.jl:222)` | a broadcast |  |  |  |  |  |
| 7.61 | 3.1% | `_factorTimes! (solve/bordered.jl:15)` | a product over the rows, 10000000×1 10000000×1 1×1 | 7.79 | 8.38 | 3.16 | 2.55 | 5.12 |
| 7.24 | 3.0% | `_solveEntry (solve/interface.jl:366)` | a copy or a new array |  |  |  |  |  |
| 7.10 | 2.9% | `_absWeightedGramTimes (solve/bordered.jl:805)` | a broadcast |  |  |  |  |  |
| 6.42 | 2.6% | `_columnNorms (solve/helpers.jl:250)` | a reduction |  |  |  |  |  |
| 6.42 | 2.6% | `_borderedSystem (solve/bordered.jl:206)` | a reduction |  |  |  |  |  |
| 6.01 | 2.5% | `_solveErrors! (solve/helpers.jl:345)` | a broadcast |  |  |  |  |  |
| 5.60 | 2.3% | `_columnMaxima (linalg/arrays.jl:191)` | a reduction |  |  |  |  |  |

One block of 24 columns at $10^{7}$ rows, 10.35 s a solve:

| ms a solve | of it | the line | what it is | whole, ms | in pieces on one task | on four | on eight | saved on eight, ms |
|---|---|---|---|---|---|---|---|---|
| 849 | 8.2% | `_basisColumns (solve/columnBasis.jl:837)` | a copy or a new array |  |  |  |  |  |
| 526 | 5.1% | `_componentColumns (solve/compression.jl:463)` | a product over the rows, 10000000×9 10000000×9 9×9, 6 calls | 56.8 | 56.9 | 40.1 | 37.9 | 175 |
| 493 | 4.8% | `_componentColumns (solve/compression.jl:463)` | its own loop or other calls |  |  |  |  |  |
| 446 | 4.3% | `_productsWith (solve/columnBasis.jl:866)` | a product over the rows, 24×1 ᴴ24×10000000 10000000×1, 4 calls | 119 | 90.2 | 41.6 | 35.6 | 313 |
| 433 | 4.2% | `_weightedGram (solve/bordered.jl:93)` | a product over the rows, 24×24 ᴴ24×10000000 10000000×24, 2 calls | 216 | 219 | 86.9 | 68.5 | 296 |
| 398 | 3.8% | `_leftOver (solve/columnBasis.jl:930)` | a broadcast |  |  |  |  |  |
| 366 | 3.5% | `_lostColumns (solve/columnBasis.jl:897)` | a copy or a new array |  |  |  |  |  |
| 339 | 3.3% | `_absWeightedGramTimes (solve/bordered.jl:823)` | a broadcast |  |  |  |  |  |
| 327 | 3.2% | `_basisColumns (solve/columnBasis.jl:834)` | its own loop or other calls |  |  |  |  |  |
| 318 | 3.1% | `_remainders (solve/columnBasis.jl:992)` | a broadcast |  |  |  |  |  |
| 300 | 2.9% | `_addFactorProduct! (quadratic.jl:2179)` | a product over the rows, 10000000×1 10000000×24 24×1, 2 calls | 150 | 95.9 | 40.9 | 34.4 | 231 |
| 299 | 2.9% | `_foldedOnce (solve/columnBasis.jl:681)` | a copy or a new array |  |  |  |  |  |
| 299 | 2.9% | `_absWeightedGramTimes (solve/bordered.jl:826)` | a product over the rows, 10000000×1 10000000×24 24×1, 2 calls | 150 | 95.6 | 40.8 | 34.5 | 230 |
| 241 | 2.3% | `_absWeightedGramTimes (solve/bordered.jl:834)` | a product over the rows, 24×1 ᴴ24×10000000 10000000×1, 2 calls | 120 | 90.9 | 41.5 | 34.9 | 171 |
| 237 | 2.3% | `_lessMultiples! (solve/columnBasis.jl:882)` | a product over the rows, 10000000×1 10000000×24 24×1, 2 calls | 150 | 96.7 | 40.8 | 34.4 | 183 |
| 237 | 2.3% | `_borderedSystem (solve/bordered.jl:225)` | a broadcast |  |  |  |  |  |
| 212 | 2.0% | `_borderedSystem (solve/bordered.jl:222)` | a broadcast |  |  |  |  |  |
| 199 | 1.9% | `_crossGram (quadratic.jl:2194)` | a product over the rows, 24×24 ᴴ24×10000000 10000000×24 | 218 | 220 | 87.1 | 68.7 | 136 |
| 198 | 1.9% | `_basisParts (solve/columnBasis.jl:214)` | a product over the rows, 24×24 ᴴ24×10000000 10000000×24 | 218 | 220 | 87.4 | 77.7 | 128 |
| 195 | 1.9% | `_leftOver (solve/columnBasis.jl:924)` | a broadcast |  |  |  |  |  |
| 189 | 1.8% | `_remainders (solve/columnBasis.jl:993)` | a broadcast |  |  |  |  |  |
| 175 | 1.7% | `_basisColumns (solve/columnBasis.jl:839)` | a copy or a new array |  |  |  |  |  |
| 174 | 1.7% | `_leftOver (solve/columnBasis.jl:934)` | a broadcast |  |  |  |  |  |
| 169 | 1.6% | `_remainders (solve/columnBasis.jl:1000)` | a broadcast |  |  |  |  |  |

## What pieces and tasks give

The passes that are neither products nor measurements, by their kind (ms):

| a pass of | rows | whole, ms | in pieces on one task | on four | on eight | times faster on eight |
|---|---|---|---|---|---|---|
| a scaled copy  y .= w .* x | 1 000 000 | 0.42 | 0.35 | 0.34 | 0.10 | 4.1 |
| a weighted difference  y .= w .* (b .- x) | 1 000 000 | 0.68 | 0.64 | 0.41 | 0.21 | 3.2 |
| an update in place  y .+= 0.5 .* x | 1 000 000 | 0.29 | 0.28 | 0.09 | 0.07 | 3.9 |
| a sum of squares | 1 000 000 | 0.11 | 0.20 | 0.12 | 0.09 | 1.3 |
| a scaled copy  y .= w .* x | 10 000 000 | 8.50 | 8.53 | 4.48 | 3.96 | 2.1 |
| a weighted difference  y .= w .* (b .- x) | 10 000 000 | 9.97 | 9.85 | 5.67 | 5.25 | 1.9 |
| an update in place  y .+= 0.5 .* x | 10 000 000 | 6.08 | 6.26 | 4.00 | 3.79 | 1.6 |
| a sum of squares | 10 000 000 | 3.07 | 3.22 | 1.33 | 0.93 | 3.3 |
| a scaled copy  y .= w .* x | 100 000 000 | 85.6 | 86.0 | 46.9 | 42.2 | 2.0 |
| a weighted difference  y .= w .* (b .- x) | 100 000 000 | 101 | 99.9 | 60.4 | 55.6 | 1.8 |
| an update in place  y .+= 0.5 .* x | 100 000 000 | 62.7 | 64.2 | 44.8 | 41.3 | 1.5 |
| a sum of squares | 100 000 000 | 34.0 | 34.7 | 15.8 | 13.2 | 2.6 |

- **A product over the rows is 1.9 to 3.1 times faster on eight tasks where it has one column, and 2.4 to 4.4 times where it has 24** (1.5 for the one that writes nine columns), at $10^{7}$ rows and beyond. At $10^{6}$ rows, where a vector is 8 MB and the caches hold much of it, 2.3 to 4.7.
- **Pieces without tasks do nothing for one column and 1.5 times for 24**: a product of one column taken 4 096 rows at a time on one task is a tenth slower than whole, and a product $\mathbf{U}\mathbf{y}$ of 24 columns is 96 ms for 150, since whole it passes over the rows once for every column.
- **A measurement gains 1.4 times at one column** from $10^{7}$ rows, and nothing at $10^{6}$ (it is in pieces already, and its pieces' sums are added in the package's order: the bits are the package's on eight tasks) **and 2.5 to 2.7 at 24 columns.**
- **A broadcast gains 1.5 to 2.1 times on eight tasks from $10^{7}$ rows, and four tasks have nine tenths of that**: this machine's memory is two channels, one core copies at 46 GB/s of the 52 that all of them reach (the fan-out README's roofline), and a pass that only moves numbers is bound by that. A reduction, which reads and writes nothing back, gains 2.6 to 3.3.
- **Every product and measurement in pieces on eight tasks takes 15% off L0's solve and 25% off the block's** (12% and 23% on four tasks). With the broadcasts and reductions at the factors above, were each written so, a solve would be 1.6 times faster, and twice if new arrays and copies gained as a scaled copy does: this is arithmetic on the shares and factors of these tables, for this machine, and not a solve that was run.

## The order to thread them in, and what it is worth

By the milliseconds saved on eight tasks, where a product was made again; the other lines by their milliseconds and their kind's factor:

- *L0*: `_addFactorProduct!` (`quadratic.jl:2179`), `_absWeightedGramTimes` (`bordered.jl:826`, then `:834`), `_factorTimes!` (`bordered.jl:15`), `_weightedGram` (`bordered.jl:93`), `_measure`, `_crossGram` (`quadratic.jl:2194`): 35 ms of 242 together. Of the broadcasts: `_smallSolution!` (`bordered.jl:933`), `_absWeightedGramTimes` (`:829`, `:823`, `:805`), `_borderedSystem` (`:225`, `:203`, `:222`), `_fromSmallSolution!` (`:977`), `_pointwiseErrors!` (`helpers.jl:357`), `_solveErrors!` (`helpers.jl:345`): 100 ms together, about half of which eight tasks would take.
- *24 columns*: `_productsWith` (`columnBasis.jl:866`), `_weightedGram` (`bordered.jl:93`), `_addFactorProduct!`, `_absWeightedGramTimes` (`:826`), `_lessMultiples!` (`columnBasis.jl:882`), `_componentColumns` (`compression.jl:463`), `_absWeightedGramTimes` (`:834`), `_crossGram`, `_basisParts` (`columnBasis.jl:214`), `_factorTimes!`, `_leftOver` (`columnBasis.jl:932` to `:938`), `_measure`: 2.6 s of 10.35 together.

**But threads on the passes as they are is the smaller of two gains.** By the count of these lines a solve of L0 passes over the rows some forty times (twelve products and measurements, and two to three dozen lines of broadcasts, reductions and copies), where its arithmetic needs three: the diagonal's quotients with their two sums, the solution, the residual. Those three passes are written as three loops in `hostPasses.jl` (a host kernel, as the package's own are; on a device they are three broadcasts with their sums) and run beside the package's solve of the same L0, whole on one task and 4 096 rows at a time on tasks:

| rows | `solve(q)`, ms | the three passes, whole on one task | in pieces on one | on four | on eight | the solve over the three passes: on one task, on eight |
|---|---|---|---|---|---|---|
| $10^{6}$ | 18.9 | 2.71 | 2.73 | 1.34 | 1.03 | 7.0, 18 |
| $10^{7}$ | 238 | 34.0 | 34.1 | 22.0 | 19.7 | 7.0, 12 |
| $10^{8}$ | 2 399 | 344 | 345 | 227 | 206 | 7.0, 12 |

**The solve is seven times its arithmetic on one task, and twelve times on eight.** The three passes cross an array thirteen times, 10 GB at $10^{8}$ rows, in 0.21 s on eight tasks: 50 GB/s, the rate of this machine's memory. So tasks give them 1.7 times at $10^{7}$ and $10^{8}$ rows (2.6 at $10^{6}$) and no more, and past that only fewer crossings help.

*What this comparison is, and what it is not.* The package's solve certifies what these passes only compute: its errors by column, a measurement in pieces and in pairs, the refinement where a column asks for it; and it takes any structure, where the three loops know one column over a diagonal. The seven is the room, not a solve to be had for the asking. And on L0 itself the two solutions' agreement (4e-17 of x's size at each length) proves little: L0's target is half of the weights' sum, so that x is 1/2 in every row to a rounding whatever is done with the column (the passes' own residual comes out exactly zero there, the column's term vanishing in it). The check where the column matters is `hostPasses.jl --three`: $10^{6}$ random rows, an offset of order one, and a column that moves x by $10^{-4}$ of its size, its weight c set so that $c\,\mathbf{u}^{\mathsf T}\mathbf{D}^{-1}\mathbf{u}$ is 1, $10^{6}$ and $10^{12}$. Each solution is put beside the formula in BigFloat:

| $c\,\mathbf{u}^{\mathsf T}\mathbf{D}^{-1}\mathbf{u}$ | the three passes' x, of its size from the formula's | the package's | residual in BigFloat, of b's largest entry: the three passes' x | the package's | the formula's, rounded to Float64 | `solve(q)`, ms | the three passes, one task | eight |
|---|---|---|---|---|---|---|---|---|
| 1 | 6.7e-17 | 8.0e-17 | 1.4e-16 | 2.3e-16 | 7.5e-17 | 18.8 | 2.74 | 1.26 |
| $10^{6}$ | 6.7e-17 | 8.0e-17 | 8.4e-15 | 1.1e-12 | 7.6e-14 | 18.9 | 2.75 | 1.03 |
| $10^{12}$ | 6.7e-17 | 8.0e-17 | 7.8e-08 | 1.0e-06 | 1.7e-08 | 18.8 | 2.73 | 1.26 |
| L0 itself, 4.4e+29 | 5.3e-17 | 7.4e-17 | 2.3e+13 | 2.9e+13 | 1.8e+13 | 20.3 | 2.69 | 1.03 |

Both solutions are the formula's to a rounding at every weight, and the package's solve converges at each; the residuals grow with the weight as the formula's own rounding does, which is the system's conditioning and no fault of either. On L0 the column moves x by 5e-17 of its size, and all three residuals are $10^{13}$: that line says nothing of either solver, which is why the others were run. The seven times stand where the column matters: 18.8 ms for 2.7.

For the block of 24 columns the fan-out README has the same comparison built: the fast form's point fanned out in pieces on eight threads of this host takes 338 ms at $10^{7}$ rows of 24 columns (its question 2) where this solve takes 10.35 s. That point holds a setup and certifies less than `solve` does, so the two are not the same work; what they share is the rows, and how often each crosses them.

## What is open

- The lines that are not products were not made again one by one: their gains are their kind's, from four passes written here.
- A new array's cost (a tenth of L0's solve, a fifth of the block's) is its first touch as much as its bytes; whether tasks or a workspace take it was not measured.
- Other machines: with more memory channels a pass gains more from tasks than the 1.5 to 2.1 here; the order would be the same.
- The solve of a chain, and of many small parts, whose passes are short: not here (the fan-out README, Part 1).

## Files

| file | what it holds |
|---|---|
| the playground's `experiments/hostPasses.jl` | the clocks on the products, the profile of the other passes, the products and passes made again in pieces, L0 in three passes |
| the playground's `experiments/entryClocks.jl` | the wrapping in layers that the clocks use |
| the playground's `experiments/results/hostPasses-4364df7-Q52754e0.txt` | the record of the five quadratics |
| the playground's `experiments/results/hostPasses-228e16b-Q52754e0-L0.txt` | L0 again, with its three passes |
| the playground's `experiments/results/hostPasses-616e67c-Q52754e0-three.txt` | the three passes beside the package's solve and the formula in BigFloat, where the column matters |
