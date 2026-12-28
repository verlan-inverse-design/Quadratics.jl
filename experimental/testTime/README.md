# Where a test file's compilation goes

**Status: measured, 2026-12-28.** Asked by the session on the solve, for Sean's goal of test time: the largest file of the standard tier, `test/test_columnBasis.jl`, takes 2 406 s on that session's machine, 2 205 s of it compilation. Where does the compilation go, and what would each remedy save? Nothing under `src/` or `test/` is changed here: the trials in code were made on scratch copies of the package that are not in the repository, and this folder holds the tool that reads a trace, the summaries of the runs, and this ranked list.

Everything below is one file, `test_columnBasis.jl`, in the standard tier, at `d60e6e5` (`claude/basis-by-distance`), as that session times it: Julia 1.13.5, `--startup-file=no --threads=4`, no `--check-bounds`, `@timed include("test/runtests.jl")` with the file named in `ARGS`, the packages loaded once before so that no package's precompilation is in the times. The machine is an i9-12900K. The first runs were on its efficiency cores (3.9 GHz), four or fewer to a run, beside device tests on the performance cores and beside each other; the later ones on its performance cores (5.1 GHz), four runs side by side on two cores each with nothing else running. A run compiles on one thread, so the seconds are a core's and good to a few per cent. The file takes **1 339 s on a fast core, 1 234 s of it compilation** (4 821 tests), and 2 131 s and 1 962 s on a slow one, which is that session's Xeon within a tenth. By the seconds that each compiled code instance carries (SnoopCompile 3.1's `@snoop_inference`), type inference is 485 s of the compilation and code generation 687 s in a run alone on the machine (1 215 s, 1 110 s of it compilation), and 525 s and 765 s of 1 233 s in a run beside three others; the two sum to 5% over the compiler's own count in both. The section *On Julia 1.10* has the same file one commit on, at `22cf9d3`, on both versions.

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

## Inference and code generation, by method

`snoopInference.jl` (`results/snoop-d60e6e5-standard.txt`: a run alone on two fast cores, 4 821 tests, 1 215 s, 1 110 s of it compilation). A line of the trace has all that was compiled from one entry; here a method's seconds are those of its own compiled instances and not of what they call. There are 845 820 instances, with 485 s of inference and 687 s of code generation:

| the module that owns the method | inference, s | code generation, s | instances |
|---|---|---|---|
| Quadratics | 187 | 465 | 100 247 |
| Base | 189 | 112 | 549 434 |
| the device's packages (KernelAbstractions, KernelInterface, GPUArrays, JLArrays, AcceleratedKernels, Adapt, GPUCompiler) | 80 | 75 | 146 166 |
| LinearAlgebra | 13 | 15 | 15 237 |
| the tests' own | 3 | 14 | 1 159 |
| Core and the compiler | 9 | 3 | 26 889 |

- **Code generation is 59% of the compilation, and two thirds of it is for the package's own methods**: 465 s over 100 247 instances, 4.6 ms each, with 1.9 ms of inference. That is what `-O1` and `-O0` take away.
- **Base's quarter is in the many, not the dear**: 549 434 instances at half a millisecond, of small methods compiled again for every new combination of the package's types: a broadcast's `copyto!`, `materialize` and `materialize!` (45 s), `collect` and its loops (37 s), `map` over tuples (13 s in 15 461 instances), `throw_boundserror` (8 s in 4 889, nearly all of it code generation), a generator's `iterate` (6 s).
- **The device's packages are 155 s, 13%**: a kernel is compiled and launched for each of its argument types (KernelAbstractions' `launch_kernel` 15 s in 3 345 instances, its POCL backend's `launch_and_wait` 17 s in 6 270, JLArrays' `launch` 11 s in 7 298).

The dearest methods of the package, by their own instances (inference and code generation together):

| method | seconds | instances | ms an instance |
|---|---|---|---|
| `_directSolve!`, its keywords' body | 36.3 | 520 | 70 |
| `_refineColumns!` | 14.3 | 80 | 179 |
| `Lagrangian`, its keywords' body | 13.2 | 99 | 134 |
| a closure of `_decomposedForm` (`columnBasis.jl:1441`) | 9.8 | 41 | 239 |
| `_stiffColumns` | 9.8 | 92 | 106 |
| `_formationTimes` | 8.2 | 66 | 124 |
| `_pivotedElimination`, its keywords' body | 7.0 | 132 | 53 |
| `multiply!` on the Julia backend | 6.8 | 754 | 9 |
| `_addRealified!` | 6.4 | 459 | 14 |
| `_absWeightedGramTimes` | 6.3 | 62 | 101 |
| `_foldedOnce` | 6.2 | 74 | 83 |
| `_projectedOff` | 5.6 | 74 | 75 |
| `_arrowCount` | 5.6 | 64 | 87 |
| `_groupClosure`, its keywords' body | 5.4 | 42 | 128 |
| `_refinedColumn` | 5.3 | 120 | 44 |

- **No one method is the place for a barrier.** The dearest, `_directSolve!`, is 3% of the compilation; the fifteen above are 146 s, an eighth; and all that the two lists of seventy name of the package, 42 methods, are 241 s of its 652. The trace's dear entries are dear by what they call: `_onColumnBasis` is the entry of 182 s there, and its own body is 4 s in 169 instances.
- **What a remedy in the code has to cut is the number of instances**: 100 247 of the package's, and Base's 549 434 with them. The bound of 828 s below is for that, setups and entry points that do not carry a quadratic's structure in their types, and it is not to be had from `@nospecialize` on a few methods.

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

1. **The optimization level is the remedy that costs nothing**: one flag on the command that runs the tests. At `-O0` half of the compilation is gone and the file takes 765 s for 1 339; at `-O1` a third, 969 s. With `--check-bounds=yes`, which `Pkg.test` adds and which costs 14% by itself, the same flags take the file from 1 514 s to 811 and 1 032. No test fails at either level, and no package is precompiled again (a package image made at `-O2` serves). What is left of the run that is not compilation hardly grows: 121 s for 105 at `-O0`. It is LLVM's optimization that the tests do not need. On Julia 1.10 either flag takes a third off the run (*On Julia 1.10*, below). Not tried: the tests with CuArrays at these levels, and what the lower level does to the files whose tests are long solves and not compilation. `results/trace-d60e6e5-O0.txt`, `-O1-fastCore.txt`, `-checkbounds.txt`, `-O0-checkbounds.txt`, `-O1-checkbounds.txt`.
2. **A precompile workload moves the cost, and loses a third of what it moves.** The statements add about 1 450 s to the package's precompilation, which a session that changes `src/` pays at every change; for a user, or a run of the tests alone, it is paid once. And of the 8 693 precompiled instances 1 781 (451 s) are invalidated when the test session loads its other packages and defines its helpers, and are compiled again: Double64 139 s, Float64 122 s, Float32 105 s. What invalidates them was not looked at. `results/trace-d60e6e5-precompiled.txt`.
3. **`@nospecialize` by the module is not the barrier remedy.** It keeps code from being generated for each type, but inference still runs for each (that takes `Base.@nospecializeinfer`, method by method), and the calls that become dynamic compile Base's broadcasts and collections in their place: 520 s in 18 083 instances, where they were 255 s in 7 170. `_onColumnBasis` still has 40 instances, one of 21 s. And the run pays for it outside compilation, 443 s for 169. The bound, 828 s, is for the remedy done by hand: setups that do not carry the quadratic's structure in their types, and entry points that hand concrete pieces (arrays of one element type) to kernels compiled once. `results/trace-d60e6e5-nospecialize-all.txt`, `-nospecialize-solve.txt`.
4. **The tests' closures are not where the time is**: 4% at most.
5. **A device and an element type cost 100 to 350 s each**, and the file's standard tier has nine. Which of them the standard tier needs is the tests' author's to say; Float32 is in 506 s of the 1 964.

## On Julia 1.10

The continuous integration runs on Julia 1.10 as well. The same file one commit on, at `22cf9d3` (`claude/basis-by-distance`, 4 839 tests), four runs side by side on the fast cores, two cores each, with nothing beside them but this session's text work on the efficiency cores:

| Julia | flags | the whole run, s | compilation, s |
|---|---|---|---|
| 1.13.5 | | 1 314 | 1 210 |
| 1.10.14 | | 1 151 | 1 056 |
| 1.10.14 | `-O1` | 745 (−35%) | 614 (−42%) |
| 1.10.14 | `-O0` | 745 (−35%) | 597 (−44%) |

- **On 1.10 the file is compilation too**, 92% of its seconds, and it is an eighth shorter than on 1.13.
- **A lower optimization level takes a third off there, and `-O1` gives all of it**: 745 s at either level, where 1.13 takes 969 s at `-O1` and 765 at `-O0` (at `d60e6e5`, above). All 4 839 tests pass at each.
- 1.10 has no `--trace-compile-timing`, so there is nothing by method from it: the compilation's seconds are those of `Base.cumulative_compile_time_ns`, the counter that `@timed` reports on 1.13. Its environment is one of its own with the checkout developed into it, since 1.10 does not read a project's `[sources]`.
- **A round's seconds compare within the round.** Run again alone on the machine, `-O0` on 1.10 takes 622 s, 511 of them compilation: a run beside three others is a sixth slower than alone, by the cores' frequency. So the rounds of four above compare with each other, and none of them with a run alone. (The two runs at `-O1` and `-O0` ended within two milliseconds of each other after 744.82 s, with 614 and 597 s of compilation; that is not explained here and is taken as chance.) `results/julia110-22cf9d3.txt`.

## What is open

- The other tiers; the tests with CuArrays at a lower optimization level.
- What invalidates a third of the precompiled instances (`@snoop_invalidations`).
- The barrier remedy by hand on one entry point, to see how much of its bound it reaches.
- The other test files: one file was measured. (The check of `snoopInference.jl` on `test_ruleFields.jl`, 54 tests, on a slow core beside five other processes: 229 s, 224 s of it compilation, 158 s of inference and 129 s of code generation, Base's methods 108 s and the package's 87 s. A file of 54 tests is compilation nearly all through.)

## Files

| file | what it holds |
|---|---|
| `traceSummary.jl` | reads a trace: seconds by owner, device, element type and function; the bounds |
| `snoopInference.jl` | runs a test file under `@snoop_inference`: inference and code generation by module and by method |
| `results/snoop-d60e6e5-standard.txt` | its output for `test_columnBasis.jl` (from the script before it was tidied to this form; this form was checked on `test_ruleFields.jl`) |
| `results/trace-d60e6e5-<trial>.txt` | its output for each run, under the run's own lines (the tests' count, the seconds, the process) |
| `results/julia110-22cf9d3.txt` | the runs on Julia 1.10 beside 1.13 at `22cf9d3`: their own lines |

The traces themselves (10 MB each) and the scripts that ran them are on the machine in `deviceTests/logs/session-2026-12-27/testTime/` and `scripts/` (`compileTrace.sh`, `compileSnoop.sh`).
