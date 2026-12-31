# One solve fanned out, and the benchmarks on a machine with GPUs

The study is concluded (Sean, 2026-12-31). It was W28 of the plan (`docs/plans/plan.md`, §5.11), handed on 2026-12-27 to a session of its own on a machine with a GPU; this file was its brief.

Nothing of it is in this folder. Its write-up (this file as it grew, the brief at its end), its prototypes and its follow-ups are on the branch `claude/fan-out-study` of this repository (`65a4c49`): `experimental/fanOut`, `columnFactor`, `coreTail`, `testTime`, `turnedRotations`, `eigenCore`, `faceSources`, `hostPasses` and `dualSolveClocks`. Its measurement scripts and their results are on the branch of the same name of subSetSum-playground (`13fac86`). The developer notes cite them there. Nothing on those branches is kept running.

What the package took from it is in the developer notes' §9, each under its name (the measurement in pieces, the passes over the rows in runs, the product in twice the precision in pieces, the proven bound for a long chain's scale, the span's counts by inertia, the count where the diagonal is flat, the pack test by the fields' overlap, the readings from below, the tests' optimization level). What it still says for work ahead, and which of its instruments come back for it, is `docs/plans/restructure.md`, §5, 24.
