"""The third round's tables from dualSolves.jl's records.

    python3 experimental/columnFactor/dualSummary.py [FOLDER]

(FOLDER: the records, by default results/dual beside this file.)

For each set: how the solves ended in each mode (shipped, factor, guarded,
jitter),
their work (outer passes, steps, checks, the ledger's margin rows, counts
and refinements), the gap and residual, and seconds without each process's
first solve (it compiles); then, solve by solve against the shipped run,
how many end differently and how far steps, checks, gap and the best
certified dual move, for the factor and for the control; the factor's
coverage and its declines; and the guard's regimes over the quadratics the
slot solves were handed (`<set>-shipped-*.guard.tsv`, or gzipped). Last,
from sampleErrors.tsv (dualSolveErrors.jl), the exact errors on the sampled
quadratics.
"""
import collections
import csv
import glob
import gzip
import math
import os
import statistics as st
import sys


def load(path):
    with open(path) as f:
        return list(csv.DictReader(f, delimiter="\t"))


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


def median(v):
    v = [x for x in v if x == x]
    return st.median(v) if v else math.nan


def main(folder):
    runs = collections.defaultdict(list)       # (set, mode) -> rows
    for path in sorted(glob.glob(os.path.join(folder, "*-*-*.tsv"))):
        if path.endswith(".guard.tsv"):
            continue
        base = os.path.basename(path)[:-4]
        set_, mode, tag = base.split("-", 2)
        rows = load(path)
        for k, r in enumerate(rows):
            r["first"] = k == 0                 # compiles
            r["tag"] = tag
        runs[(set_, mode)].extend(rows)
    sets = sorted({s for s, _ in runs})
    for set_ in sets:
        print(f"== {set_}")
        print("mode     solves  ends                                   "
              "outer  steps  checks margin counts refines  gap(med) "
              "resid(med)  warm s")
        for mode in ("shipped", "factor", "guarded", "jitter"):
            rows = runs.get((set_, mode), [])
            if not rows:
                continue
            ends = collections.Counter(r["stop"] for r in rows)
            warm = [num(r["seconds"]) for r in rows if not r["first"]]
            print(f"{mode:8s} {len(rows):6d}  "
                  f"{', '.join(f'{k} {v}' for k, v in ends.most_common()):38s} "
                  f"{sum(num(r['outer']) for r in rows):6.0f} "
                  f"{sum(num(r['steps']) for r in rows):6.0f} "
                  f"{sum(num(r['checks']) for r in rows):7.0f} "
                  f"{sum(num(r['margin']) for r in rows):6.0f} "
                  f"{sum(num(r['counts']) for r in rows):6.0f} "
                  f"{sum(num(r['refines']) for r in rows):7.0f}  "
                  f"{median(num(r['gap']) for r in rows):8.3g} "
                  f"{median(num(r['residual']) for r in rows):10.3g} "
                  f"{sum(warm):7.1f}")
        shipped = {(r["program"], r["start"]): r
                   for r in runs.get((set_, "shipped"), [])}
        for mode in ("factor", "guarded", "jitter"):
            rows = runs.get((set_, mode), [])
            pairs = [(shipped[(r["program"], r["start"])], r) for r in rows
                     if (r["program"], r["start"]) in shipped]
            if not pairs:
                continue
            ended = sum(a["stop"] != b["stop"] for a, b in pairs)
            moment = sum(a["moment"] != b["moment"] for a, b in pairs)
            dsteps = [num(b["steps"]) - num(a["steps"]) for a, b in pairs]
            dchecks = [num(b["checks"]) - num(a["checks"]) for a, b in pairs]
            gaps = [num(b["gap"]) - num(a["gap"]) for a, b in pairs]
            # (the `zero` programs' bound is about 1e-10, beside a value of
            # zero: a relative change says nothing there)
            best = [(num(b["best"]) - num(a["best"])) / abs(num(a["best"]))
                    for a, b in pairs if abs(num(a["best"])) > 1e-6]
            fewer = sum(x < 0 for x in dsteps)
            more = sum(x > 0 for x in dsteps)
            spread = st.pstdev(dsteps) if len(dsteps) > 1 else math.nan
            ratios = [num(b["seconds"]) / num(a["seconds"]) for a, b in pairs
                      if not a["first"] and not b["first"]
                      and num(a["seconds"]) < 30 and num(b["seconds"]) < 30]
            better = sum(num(b["gap"]) < num(a["gap"]) for a, b in pairs)
            worse = sum(num(b["gap"]) > num(a["gap"]) for a, b in pairs)
            same = sum(a["best"] == b["best"] and a["steps"] == b["steps"]
                       for a, b in pairs)
            warmA = sum(num(a["seconds"]) for a, b in pairs
                        if not a["first"] and not b["first"])
            warmB = sum(num(b["seconds"]) for a, b in pairs
                        if not a["first"] and not b["first"])
            print(f"  {mode} against shipped, {len(pairs)} solves: "
                  f"identical {same}; end differs {ended}, moment differs "
                  f"{moment}; steps {sum(dsteps):+.0f} "
                  f"(median {median(dsteps):+.0f}, sd {spread:.0f}, "
                  f"{min(dsteps):+.0f} to {max(dsteps):+.0f}; fewer in "
                  f"{fewer}, more in {more}); checks "
                  f"{sum(dchecks):+.0f}; gap smaller in {better}, larger in "
                  f"{worse} (median change {median(gaps):+.3g}); best "
                  f"relative change median {median(best):+.2e}, "
                  f"|max| {max((abs(x) for x in best), default=math.nan):.2e}; "
                  f"warm seconds {warmB / warmA if warmA else math.nan:.2f}x, "
                  f"median per solve {median(ratios):.2f}x "
                  f"({len(ratios)} solves under 30 s)")
        factor = {(r["program"], r["start"]): r
                  for r in runs.get((set_, "factor"), [])}
        guarded = runs.get((set_, "guarded"), [])
        if factor and guarded:
            # (the guarded run is the factor run wherever it declined
            # nothing: the rest is deterministic)
            keys = ("stop", "steps", "checks", "best", "gap", "residual")
            pairs = [(factor[(r["program"], r["start"])], r)
                     for r in guarded if (r["program"], r["start"]) in factor]
            same = [a for a, b in pairs if all(a[k] == b[k] for k in keys)]
            calm = [b for a, b in pairs
                    if num(b["declined_unsettled"]) == 0
                    and num(b["columns_unsettled"]) == 0]
            differ = [(a, b) for a, b in pairs
                      if not all(a[k] == b[k] for k in keys)]
            print(f"  guarded against factor, {len(pairs)} solves: identical "
                  f"{len(same)}; declined nothing in {len(calm)}; ends "
                  f"changed: " + (", ".join(
                      f"{b['program']}/{b['start']} {a['stop']} -> "
                      f"{b['stop']}" for a, b in differ
                      if a["stop"] != b["stop"]) or "none"))
        for mode in ("factor", "guarded"):
            coverage(mode, runs.get((set_, mode), []))
        guard(folder, set_)
        print()
    errors(os.path.join(folder, "sampleErrors.tsv"))


def coverage(mode, rows):
    """What the factor took and declined, and the seconds in it."""
    if rows:
        if True:
            tot = collections.Counter()
            for r in rows:
                for k, v in r.items():
                    if k in ("set", "program", "start", "stop", "moment",
                             "best", "first", "tag"):
                        continue
                    tot[k] += num(v) if num(v) == num(v) else 0
            declined = {k[len("declined_"):]: int(v) for k, v in tot.items()
                        if k.startswith("declined_") and v}
            print(f"  {mode} coverage: slot solves {tot['slot_solves']:.0f}, "
                  f"taken {tot['taken']:.0f}, declined {declined or 'none'}, "
                  f"with a span {tot['with_span']:.0f}; column solves "
                  f"{tot['column_solves']:.0f}, taken "
                  f"{tot['columns_taken']:.0f}; rounds {tot['rounds']:.0f}; "
                  f"paths refined {tot['path_refined']:.0f} gmres "
                  f"{tot['path_gmres']:.0f} wide {tot['path_wide']:.0f}; "
                  f"errors {tot['errors']:.0f}; largest change "
                  f"{max(num(r['change']) for r in rows):.2e}"
                  + (f"; columns declined {tot['columns_unsettled']:.0f}, "
                     f"with their slot "
                     f"{tot['columns_declined_unsettled']:.0f}; the rounds' "
                     f"estimate (at most u/2, 4 eps, 1e-12, above): slot "
                     + " ".join(f"{tot['slot_remaining_' + b]:.0f}"
                                for b in ("half", "vouch", "e12", "above"))
                     + ", columns "
                     + " ".join(f"{tot['column_remaining_' + b]:.0f}"
                                for b in ("half", "vouch", "e12", "above"))
                     if mode == "guarded" else ""))
            warm = [r for r in rows if not r["first"]]
            pk = sum(num(r["package_s"]) for r in warm)
            fs = sum(num(r["factor_s"]) for r in warm)
            print(f"  {mode} seconds (warm): in the package's slot and column "
                  f"solves {pk:.1f}, in the factor {fs:.1f} "
                  f"({fs / pk if pk else math.nan:.2f}x)")


def guard(folder, set_):
    """The guard's regimes over the shipped runs' quadratics."""
    if True:
        guards = collections.Counter()
        spreads, pivots, losts = [], [], []
        for path in glob.glob(os.path.join(folder,
                                           f"{set_}-shipped-*.guard.tsv*")):
            with (gzip.open(path, "rt") if path.endswith(".gz")
                  else open(path)) as f:
                for line in f:
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) < 5:
                        continue
                    guards[parts[4]] += 1
                    spreads.append(num(parts[1]))
                    pivots.append(num(parts[2]))
                    losts.append(num(parts[3]))
        if guards:
            clean = lambda v: [x for x in v if x == x]
            spreads, pivots, losts = map(clean, (spreads, pivots, losts))
            print(f"  guard (shipped run's quadratics, {sum(guards.values())}):"
                  f" {dict(guards)}; spread d_min/d_max min "
                  f"{min(spreads):.3g}, median {st.median(spreads):.3g}; "
                  f"pivot |d|/a min {min(pivots):.3g}, median "
                  f"{st.median(pivots):.3g}; cancellation max|b/d|/|x| "
                  f"median {st.median(losts):.3g}, max {max(losts):.3g}")


def errors(path):
    """The exact errors (in ε) on the sampled quadratics: those in the
    guard's open range, by family of programs, and each of the factor's
    large changes (labels "... change c")."""
    if not os.path.exists(path):
        return
    groups = collections.defaultdict(list)
    changes, columns, rows_all = [], [], []
    skipped, seen = collections.Counter(), set()
    with open(path) as f:
        next(f)
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 11:
                skipped[parts[-1]] += 1
                continue
            # (the same sample, taken by two runs of one program)
            key = (parts[1], parts[3], parts[8], parts[9])
            if key in seen:
                continue
            seen.add(key)
            rows_all.append(parts)
            if parts[7] == "column":
                columns.append(parts)
            elif " change " in parts[1]:
                changes.append(parts)
            else:
                groups["clocks' cases" if parts[0].startswith("clocks")
                       else "dependent sets"].append(parts)
    print("== exact errors on the sampled quadratics (in eps)")
    for kind, rows in sorted(groups.items()):
        col = lambda k: [num(r[k]) for r in rows]
        show = lambda name, k: (f"{name} median {median(col(k)):.3g} max "
                                f"{max(col(k)):.3g}")
        print(f"  open range, {kind}: {len(rows)} samples, spread "
              f"{min(col(3)):.2g} to {max(col(3)):.2g}; "
              f"{show('factor', 4)}; {show('dual x', 9)}; "
              f"{show('solve(q)', 8)}; {show('rounded exact', 10)}"
              + (f"; {show('the rounds estimate', 11)}"
                 if all(len(r) > 11 for r in rows) else ""))
    for r in changes:
        print(f"  {r[1]}: spread {r[3]}, factor {r[4]} ({r[5]}, {r[6]} "
              f"rounds), dual x {r[9]}, solve(q) {r[8]}, rounded exact "
              f"{r[10]}" + (f", the rounds' estimate {r[11]}"
                            if len(r) > 11 else ""))
    if columns:
        f = [num(r[4]) for r in columns]
        p = [num(r[9]) for r in columns]
        ratio = [num(r[11]) / x for r, x in zip(columns, f)]
        bad = [a / b for a, b in zip(f, p) if b > 1e5]
        print(f"  column solves with the rounds' estimate above 1e-12: "
              f"{len(columns)} samples; factor median {median(f):.3g}, "
              f"{min(f):.3g} to {max(f):.3g}; the package's z median "
              f"{median(p):.3g}, {min(p):.3g} to {max(p):.3g} (within 1 "
              f"eps in {sum(x < 1 for x in p)}, above 1e5 in "
              f"{sum(x > 1e5 for x in p)}); the factor worse in "
              f"{sum(a > b for a, b in zip(f, p))}; where the package's is "
              f"above 1e5, factor/package median {median(bad):.2g}; the "
              f"estimate over the factor's error {min(ratio):.2g} to "
              f"{max(ratio):.2g}")
    vouched = [r for r in rows_all if len(r) > 11 and r[7] != "column"
               and num(r[11]) == num(r[11])]
    if vouched:
        low = [num(r[4]) for r in vouched if num(r[11]) <= 4]
        high = [(num(r[4]), num(r[11])) for r in vouched if num(r[11]) > 4]
        print(f"  slot samples by the rounds' estimate: {len(low)} at most "
              f"4 eps (factor at most {max(low):.3g}); above 4 eps "
              f"{len(high)} (factor, estimate: "
              + ", ".join(f"{a:.3g}, {b:.3g}" for a, b in high) + ")")
    for why, n in skipped.items():
        print(f"  skipped {n}: {why}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else
         os.path.join(os.path.dirname(os.path.abspath(__file__)),
                      "results", "dual"))
