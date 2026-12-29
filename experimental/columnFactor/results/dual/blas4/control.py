"""The shipped dual solves at four BLAS threads (this folder) against the
same solves at one (the third round's records, one folder up), paired by
program and start: steps, ends, counts under the margin and refinements, by
set and by width.

    python3 experimental/columnFactor/results/dual/blas4/control.py

The records here were made by dualSolves.jl in its mode `shipped` with
BLAS_THREADS=4, one Julia thread, at Quadratics' 6279936 and the
playground's e9b3623. Two of their processes were stopped by hand: the one
of parts at the widths 1e-4 and 1e-6 during parts12s3 at 1e-6, second
start (its three missing pairs are in the playground's record
pathByBlasThreads-6279936-blas4-parts3.txt: 457, 126 and 109 steps for 167,
129 and 110), and the one of own at 1e-4 and 1e-6 once the four runs of
1e-6 beside it had every solve it had left.
"""
import collections
import csv
import glob
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ONE = os.path.join(HERE, "..")
LONG = ("joint12s12w1.0e-6", "1")       # 5279 steps at one BLAS thread
FAILED = ("own12s9w0.0001", "2")        # 15000 steps at four


def load(folder, name):
    out = {}
    for path in sorted(glob.glob(os.path.join(folder, name + "-shipped-*.tsv"))):
        with open(path, newline="") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                key = (row["program"], row["start"])
                same = ("stop", "steps", "checks", "counts", "refines", "best")
                if key in out and any(out[key][x] != row[x] for x in same):
                    print("a solve run twice differs:", key)
                out[key] = row
    return out


def total(rows, keys, field):
    return sum(int(rows[k][field]) for k in keys)


def line(label, one, four, keys):
    a, b = total(one, keys, "steps"), total(four, keys, "steps")
    fewer = sum(int(four[k]["steps"]) < int(one[k]["steps"]) for k in keys)
    more = sum(int(four[k]["steps"]) > int(one[k]["steps"]) for k in keys)
    same = sum(all(four[k][x] == one[k][x] for x in ("steps", "checks", "best"))
               for k in keys)
    print(f"  {label:26} {len(keys):3} pairs: steps {a:6} at one, {b:6} at four "
          f"({100 * (b / a - 1):+.1f}%); fewer in {fewer}, more in {more}, the "
          f"same path in {same}; counts {total(one, keys, 'counts')} and "
          f"{total(four, keys, 'counts')}; refinements "
          f"{total(one, keys, 'refines')} and {total(four, keys, 'refines')}")


for name, solves in (("own", 108), ("joint", 108), ("parts", 72), ("clocks", 6)):
    one, four = load(ONE, name), load(HERE, name)
    keys = [k for k in one if k in four]
    ends = collections.Counter(four[k]["stop"] for k in keys)
    print(f"{name}: {len(keys)} of {solves} pairs; ends at four BLAS threads: "
          + ", ".join(f"{n} {stop}" for stop, n in ends.items()))
    line("all pairs", one, four, keys)
    rest = [k for k in keys if k not in (LONG, FAILED)]
    if len(rest) < len(keys):
        line("without the long solve", one, four, rest)
    for width in ("0.0001", "1.0e-5", "1.0e-6"):
        of = [k for k in rest if k[0].endswith("w" + width)]
        if of:
            line("width " + width, one, four, of)
    moved = sorted(keys, key=lambda k: -abs(int(four[k]["steps"])
                                            - int(one[k]["steps"])))[:3]
    print("  the largest moves:", ", ".join(
        f"{k[0]}/{k[1]} {one[k]['steps']} to {four[k]['steps']}" for k in moved))
