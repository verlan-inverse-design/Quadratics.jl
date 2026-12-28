# Where a test file's compilation goes

**Status: being measured, 2026-12-28.** Asked by the session on the solve, for Sean's goal of test time: the largest file of the standard tier, `test/test_columnBasis.jl`, takes 2 406 s on that session's machine, 2 205 s of it compilation. Where does the compilation go, and what would each remedy save? Nothing under `src/` or `test/` is changed here: the trials in code were made on scratch copies of the package that are not in the repository, and this folder holds the tool that reads a trace, the summaries of the runs, and this ranked list.

Everything below is one file, `test_columnBasis.jl`, in the standard tier, at `d60e6e5` (`claude/basis-by-distance`), as that session times it: Julia 1.13.5, `--startup-file=no --threads=4`, no `--check-bounds`, `@timed include("test/runtests.jl")` with the file named in `ARGS`, the packages loaded once before so that no package's precompilation is in the times. The machine is an i9-12900K. The first runs were on its efficiency cores (3.9 GHz), four or fewer to a run, beside device tests on the performance cores and beside each other; the later ones on its performance cores (5.1 GHz), four runs side by side on two cores each with nothing else running. A run compiles on one thread, so the seconds are a core's and good to a few per cent. The file takes **1 339 s on a fast core, 1 234 s of it compilation** (4 821 tests), and 2 131 s and 1 962 s on a slow one, which is that session's Xeon within a tenth. Type inference is 525 s of the compilation and code generation 765 s, by the seconds that each compiled code instance carries (SnoopCompile 3.1's `@snoop_inference`; their sum is 5% over the compiler's own count).

## What the trace says

`--trace-compile=FILE --trace-compile-timing` (Julia 1.12 on) writes every method instance that a call was dispatched to when it had to be compiled, with its milliseconds: 14 343 instances, 1 964 s. A line's time is that of all that was compiled with it, so a line is an entry point of compilation and what it calls by static dispatch has no line of its own. `traceSummary.jl` reads it (`results/trace-d60e6e5-standard.txt`):

| | seconds | of 1 964 | instances |
|---|---|---|---|
| Quadratics' own functions | 1 583 | 81% | 4 607 |
| Base's, nearly all broadcasts, collections and generators over the package's types | 255 | 13% | 7 170 |
| the tests' own functions and closures | 55 | 3% | 437 |
| KernelAbstractions, AcceleratedKernels and the device's compiler | 61 | 3% | 1 665 |

**It is the number of types.** By the device and the element type among an instance's argument types:

| | host | JLArray |
|---|---|---|
| Float64 | 337 s | 117 s |
| ComplexF64 | 104 s | 340 s |
| Float32 (real and complex) | 241 s | 255 s |
| Double64 | 345 s | 28 s |
| BigFloat | 168 s | 2 s |

And within one device and element type the same function is compiled again for every structure of its arguments: the file has 81 distinct `Quadratic{…}` types, up to 14 for one device and element type (with or without a linear term, couplings, rules, equalities), and the setups carry all of it in their parameters (`_DirectSetup{_ShiftedSystems{Quadratic{…}, …}, …}`: signatures of 1 600 to 3 200 characters). `_directSolve!` on host arrays in Float64 has ten instances of 0.2 to 4.1 s.

By entry point, the dearest (seconds, instances): `_directSolve!` through its keywords 153 (96); `_onColumnBasis` 182 (58, one of them 27.5 s); `_directSetup` 74 (66); `solve` 65 (99); `_certifiedNegativeInertia` 57 (10); `_refineColumns!` 48 (80); `_foldedOnce` 47 (14); `_solve!` 39 (77); `_extended` 35 (93); `_cgSolve!` 32 (22); `_definiteCheck` 31 (14); `_solvedInExtended` 31 (32). Half of the time is in the 231 dearest instances (each over 1.7 s) and 80% in 1 170.

## What each remedy would save

Bounds read from the trace, and trials in code where one was made (scratch copies of `d60e6e5`; every trial passes its 4 821 tests). Seconds of compilation on the efficiency cores, of 1 962.

| remedy | bound from the trace | tried | compilation, s | the whole run, s |
|---|---|---|---|---|
| on a fast core: nothing | | | 1 234 | 1 339 |
| `-O1` on the test's command line | | the flag | 860 (−30%) | 969 |
| `-O0` | | the flag | 644 (−48%) | 765 |
| `--check-bounds=yes`, as `Pkg.test` runs the tests | | the flag | 1 405 (+14%) | 1 514 |
| `--check-bounds=yes -O1` | | the flags | 918 (−35% of 1 405) | 1 032 |
| `--check-bounds=yes -O0` | | the flags | 681 (−52% of 1 405) | 811 |
| on a slow core: nothing | | | 1 962 | 2 131 |
| `-O1` | | the flag | 1 360 (−31%) | 1 524 |
| a precompile workload | 1 129 s: every instance on host arrays of types that the package knows | those 8 693 instances as `precompile` statements at the end of the module | 1 252 (−36%), 451 s of it recompilation | 1 496 |
| function barriers, `@nospecialize` on the setup paths | 828 s: what is compiled again for the same function, device and element type | `@nospecialize` for the whole module | 1 260 (−36%) | 1 703 |
| | | `@nospecialize` for the files of `src/solve/` | 1 587 (−19%) | 1 845 |
| one shared helper in place of the tests' closures | 76 s: everything with a closure of the tests among its argument types | not tried | | |
| Float32 out of this file's standard tier | 506 s: every instance that names it | not tried | | |

1. **The optimization level is the remedy that costs nothing**: one flag on the command that runs the tests. At `-O0` half of the compilation is gone and the file takes 765 s for 1 339; at `-O1` a third, 969 s. With `--check-bounds=yes`, which `Pkg.test` adds and which costs 14% by itself, the same flags take the file from 1 514 s to 811 and 1 032. No test fails at either level, and no package is precompiled again (a package image made at `-O2` serves). What is left of the run that is not compilation hardly grows: 121 s for 105 at `-O0`. It is LLVM's optimization that the tests do not need. Not tried: the tests with CuArrays at these levels, and what the lower level does to the files whose tests are long solves and not compilation. `results/trace-d60e6e5-O0.txt`, `-O1-fastCore.txt`, `-checkbounds.txt`, `-O0-checkbounds.txt`, `-O1-checkbounds.txt`.
2. **A precompile workload moves the cost, and loses a third of what it moves.** The statements add about 1 450 s to the package's precompilation, which a session that changes `src/` pays at every change; for a user, or a run of the tests alone, it is paid once. And of the 8 693 precompiled instances 1 781 (451 s) are invalidated when the test session loads its other packages and defines its helpers, and are compiled again: Double64 139 s, Float64 122 s, Float32 105 s. What invalidates them was not looked at. `results/trace-d60e6e5-precompiled.txt`.
3. **`@nospecialize` by the module is not the barrier remedy.** It keeps code from being generated for each type, but inference still runs for each (that takes `Base.@nospecializeinfer`, method by method), and the calls that become dynamic compile Base's broadcasts and collections in their place: 520 s in 18 083 instances, where they were 255 s in 7 170. `_onColumnBasis` still has 40 instances, one of 21 s. And the run pays for it outside compilation, 443 s for 169. The bound, 828 s, is for the remedy done by hand: setups that do not carry the quadratic's structure in their types, and entry points that hand concrete pieces (arrays of one element type) to kernels compiled once. `results/trace-d60e6e5-nospecialize-all.txt`, `-nospecialize-solve.txt`.
4. **The tests' closures are not where the time is**: 4% at most.
5. **A device and an element type cost 100 to 350 s each**, and the file's standard tier has nine. Which of them the standard tier needs is the tests' author's to say; Float32 is in 506 s of the 1 964.

## What is open

- Julia 1.10, on which the continuous integration runs too; the other tiers; the tests with CuArrays at a lower optimization level.
- Inference and code generation by method. PENDING-SNOOP
- What invalidates a third of the precompiled instances (`@snoop_invalidations`).
- The barrier remedy by hand on one entry point, to see how much of its bound it reaches.
- The other test files: one file was measured.

## Files

| file | what it holds |
|---|---|
| `traceSummary.jl` | reads a trace: seconds by owner, device, element type and function; the bounds |
| `results/trace-d60e6e5-<trial>.txt` | its output for each run, under the run's own lines (the tests' count, the seconds, the process) |

The traces themselves (10 MB each) and the scripts that ran them are on the machine in `deviceTests/logs/session-2026-12-27/testTime/` and `scripts/` (`compileTrace.sh`, `compileSnoop.sh`).
