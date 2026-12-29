"""Tables of the records that the scripts beside this file write (TSV), for
the records under results/: the median, the 90th and 99th of 100 and the
worst of each column (errors of x in units of eps(real(T)) * ||x||).

    python3 tables.py cases FILE...    # cases.jl
    python3 tables.py tail FILE...     # signedTail.jl
    python3 tables.py counts FILE...   # counts.jl
    python3 tables.py points FILE...   # points.jl (lines.jl's columns)
    python3 tables.py across FILE...   # acrossGroups.jl
    python3 tables.py held FILE...     # heldFactor.jl
    python3 tables.py spread FILE...   # spreadCheck.jl

summary.jl does the same for lines.jl, factorVariants.jl and
formVariants.jl. A value that is not finite (a method that failed) counts
as the largest; NaN (not measured) is left out.
"""
import csv
import math
import sys
from collections import Counter, defaultdict


def num(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return float('nan')


def at(v, p):
    w = sorted(x for x in v if not math.isnan(x))
    if not w:
        return float('nan')
    return w[max(0, min(len(w) - 1, math.ceil(p * len(w)) - 1))]


def shown(x):
    if math.isnan(x):
        return '-'
    if math.isinf(x):
        return 'Inf'
    return f"{x:.2g}" if x < 100 else (f"{x:.0f}" if x < 1e4 else f"{x:.1e}")


def quartet(v):
    return ' '.join(shown(at(v, p)) for p in (.5, .9, .99, 1.0))


def records(files, key):
    rows = []
    for f in files:
        rows += [r for r in csv.DictReader(open(f), delimiter='\t')
                 if r.get(key) != key]
    return rows


def cases(files):
    cols = ['solve', 'raw', 'second', 'exactForm', 'house', 'chol2',
            'chol2Rounded', 'chol2Refined', 'chol2RefinedIt', 'houseRefined',
            'κ', 'm', 'remainders']
    for f in files:
        rows = records([f], 'case')
        if not rows:
            continue
        neg = [num(r['negatives']) for r in rows]
        print(f"== {f.split('/')[-1]}: {len(rows)} programs, A indefinite "
              f"in {sum(x > 0 for x in neg)}")
        for c in cols:
            if c in rows[0]:
                print(f"  {c:14s} {quartet([num(r[c]) for r in rows])}")
        ok = [r for r in rows if num(r['negatives']) >= 0]
        if ok:
            pk = sum(num(r['packageCount']) == num(r['negatives']) for r in ok)
            nc = sum(num(r['packageCount']) == -1 for r in ok)
            sm = sum(num(r['smallCount']) == num(r['negatives']) for r in ok)
            print(f"  counts: exact {len(ok)}; the package right {pk}, not "
                  f"certified {nc}; I + S right {sm}")
        for c in ('chol2Refined', 'houseRefined'):
            bad = [r for r in rows if num(r[c]) > 100]
            print(f"  {c} beyond 100 ε: {len(bad)} (A indefinite in "
                  f"{sum(num(r['negatives']) > 0 for r in bad)})")
        print('  beyond 100 ε: ' + ', '.join(
            f"{c} {sum(num(r[c]) > 100 for r in rows)}"
            for c in ('solve', 'second', 'house', 'chol2')))


def tail(files):
    for f in files:
        rows = records([f], 'case')
        print(f"== {f.split('/')[-1]}: {len(rows)} programs")
        for name, sel in (('A indefinite', lambda r: num(r['negatives']) > 0),
                          ('A definite', lambda r: num(r['negatives']) == 0)):
            part = [r for r in rows if sel(r)]
            print(f" {name}: {len(part)}")
            if not part:
                continue
            for c in ('σAll', 'solve', 'second', 'chol2', 'chol2Refined',
                      'refinedIt', 'gmres', 'gmresIt', 'houseGmres',
                      'houseGmresIt'):
                print(f"   {c:13s} {quartet([num(r[c]) for r in part])}")
            σ = [num(r['σAll']) for r in part]
            for c in ('solve', 'second', 'chol2', 'chol2Refined', 'gmres',
                      'houseGmres'):
                v = [num(r[c]) for r in part]
                ratio = [a / b for a, b in zip(v, σ)]
                print(f"   {c + ' / σ':18s} {quartet(ratio)}; beyond 10σ "
                      f"{sum(x > 10 for x in ratio)}, beyond 100 ε "
                      f"{sum(x > 100 for x in v)}")


def counts(files):
    rows = records(files, 'n')
    print(f"{len(rows)} shifted programs from "
          f"{len(set((r['F'], r['seed']) for r in rows))} programs")
    # The gap: the eigenvalue's distance from zero, |δ| times the original
    # diagonal's largest entry (2), against the shifted diagonal's largest
    # entry, |λ| + 2.
    by = defaultdict(list)
    for r in rows:
        gap = abs(num(r['delta'])) * 2.0 / (abs(num(r['lambda'])) + 2.0)
        by[math.floor(math.log10(gap))].append(r)
    print("log10 gap  shifts  package right  wrong  none  I+S right  wrong  "
          "certified  certified and wrong")
    for k in sorted(by):
        part = by[k]
        ex = [int(r['exact']) for r in part]
        pk = [r['package'] for r in part]
        sm = [int(r['small']) for r in part]
        ce = [r['certified'] == 'true' for r in part]
        pr = sum(p != 'none' and int(p) == e for p, e in zip(pk, ex))
        pw = sum(p != 'none' and int(p) != e for p, e in zip(pk, ex))
        pn = sum(p == 'none' for p in pk)
        sr = sum(s == e for s, e in zip(sm, ex))
        cw = sum(c and s != e for c, s, e in zip(ce, sm, ex))
        print(f"  {k:5d}  {len(part):6d}  {pr:13d}  {pw:5d}  {pn:4d}  "
              f"{sr:9d}  {len(part) - sr:5d}  {sum(ce):9d}  {cw:5d}")
    print('package − exact:', dict(Counter(
        int(r['package']) - int(r['exact']) for r in rows
        if r['package'] != 'none')))
    print('I + S − exact:', dict(Counter(
        int(r['small']) - int(r['exact']) for r in rows)))
    ψ = sorted(num(r['psi']) for r in rows)
    print(f"ψ's bound: median {ψ[len(ψ) // 2]:.2e}, worst {ψ[-1]:.2e}")


def points(files):
    cols = ['m', 'κ', 'solve', 'raw', 'second', 'forms', 'fast', 'exactForm',
            'noLow', 'solvedForm', 'roundedW', 'form64', 'σAll', 'house',
            'chol2', 'chol1', 'rounded', 'chol2Rounded', 'chol2Refined',
            'chol2RefinedIt', 'stored']
    rows = records(files, 'file')
    keys = sorted(set((r['grouping'], r['n']) for r in rows))
    for k in keys:
        part = [r for r in rows if (r['grouping'], r['n']) == k]
        second = sum(not math.isnan(num(r['second'])) for r in part)
        print(f"== {k[0]}, n = {k[1]}: {len(part)} points; refined by solve "
              f"{sum(r['refined'] == 'true' for r in part)}; D of both signs "
              f"in {sum(num(r['negativeD']) > 0 for r in part)}; A "
              f"indefinite in {sum(num(r['negatives']) > 0 for r in part)}; "
              f"the second pass ran on {second}")
        for c in cols:
            if c in part[0]:
                print(f"   {c:14s} {quartet([num(r[c]) for r in part])}")
        σ = [num(r['σAll']) for r in part]
        for c in ('solve', 'second', 'house', 'chol2', 'chol2Refined'):
            v = [num(r[c]) for r in part]
            beyond = sum(a / b > 10 for a, b in zip(v, σ)
                         if not math.isnan(a))
            print(f"   {c}: beyond 100 ε {sum(x > 100 for x in v)}, beyond "
                  f"10σ {beyond}")
        ok = [r for r in part if num(r['negatives']) >= 0]
        right = sum(num(r['packageCount']) == num(r['negatives'])
                    for r in ok)
        small = sum(num(r['smallCount']) == num(r['negatives']) for r in ok)
        left = sum(num(r['smallUnresolved']) > 0 for r in ok)
        print(f"   counts: exact {len(ok)}; the package right {right}; "
              f"I + S right {small}, values left unresolved in {left}")


def across(files):
    rows = records(files, 'file')
    for n in sorted(set(r['n'] for r in rows)):
        part = [r for r in rows if r['n'] == n]
        print(f"== n = {n}: {len(part)} points; refined by solve "
              f"{sum(r['refined'] == 'true' for r in part)}")
        for c in ('solve', 'house', 'round1', 'round2', 'round3', 'round4'):
            v = [num(r[c]) for r in part]
            print(f"   {c:7s} {quartet(v)}; beyond 100 ε "
                  f"{sum(x > 100 for x in v)}")


def spread(files):
    for f in files:
        rows = records([f], 'n')
        if not rows:
            continue
        print(f"== {f.split('/')[-1]}: {len(rows)} programs (median, 90th, "
              f"99th, worst; then over σ)")
        σ = [num(r['σAll']) for r in rows]
        for c in ('σAll', 'solve', 'second', 'cholQR2', 'cholQR2xWide',
                  'exactQR'):
            v = [num(r[c]) for r in rows]
            print(f"   {c:13s} {quartet(v)};  over σ "
                  f"{quartet([a / b for a, b in zip(v, σ)])}")


def held(files):
    for f in files:
        rows = records([f], 'n')
        if not rows:
            continue
        print(f"== {f.split('/')[-1]}: {len(rows)} programs")
        for c in ('solve', 'cholQR2', 'held1', 'held2', 'house', 'κG'):
            print(f"   {c:8s} {quartet([num(r[c]) for r in rows])}")


if __name__ == '__main__':
    {'cases': cases, 'tail': tail, 'counts': counts, 'points': points,
     'across': across, 'held': held, 'spread': spread}[sys.argv[1]](
        sys.argv[2:])
