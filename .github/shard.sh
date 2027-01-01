#!/usr/bin/env bash
# shard.sh SHARD: the test files of a shard of CI's runs, on one line.
#
# A to H are the shards of the long runs (the extended tier, and the
# debugging tier without Rust): together every test file of runtests.jl,
# once. At the extended tier each takes about two hours on a fast runner
# (December 2026), and twice that on a slow one, of the six hours that a
# job has.
#
# 1 to 3 are the shards of the standard tier, on a push or a pull request:
# together the files that the tier runs (those outside runtests.jl's
# DEBUGGING_FILES), once, about 22 minutes of tests each on Julia 1
# (December 2026), where the tier took 67 in one job.
#
# A new file goes in a shard of each kind that runs it, or every job fails
# here. Nothing for "all", which runs the tier whole.
set -euo pipefail
# The lists below are compared in sorted order, and the order of `sort` and
# of `comm` is the locale's: the C locale's on every machine.
export LC_ALL=C

A="test_lagrangian.jl test_blockedSolve.jl test_ruleFields.jl test_linalg.jl"
B="test_stress.jl test_mixedRules.jl test_ruleFamily.jl test_underlying.jl"
C="test_ruleSolve.jl test_lagrangianNeeds.jl test_runs.jl"
C="$C test_mergedEigen.jl"
C="$C test_complement.jl"
D="test_equalities.jl test_lifted.jl test_mergedSolve.jl"
E="test_conformance.jl test_barrierModel.jl test_quadratic.jl test_rules.jl"
F="test_columnBasis.jl test_mixed.jl"
G="test_solve.jl test_ruleParameter.jl test_blocks.jl test_pointwise.jl"
G="$G test_blockPlan.jl test_manual.jl"
H="test_retract.jl test_ruleLagrangian.jl test_heldLagrangian.jl"
H="$H test_setups.jl"

S1="test_columnBasis.jl test_lifted.jl test_linalg.jl test_blocks.jl"
S2="test_stress.jl test_solve.jl test_blockedSolve.jl test_barrierModel.jl"
S3="test_quadratic.jl test_lagrangian.jl test_mixed.jl test_manual.jl"
S3="$S3 test_ruleLagrangian.jl test_heldLagrangian.jl test_conformance.jl"
S3="$S3 test_retract.jl test_mixedRules.jl test_ruleFamily.jl"
S3="$S3 test_underlying.jl test_ruleFields.jl test_mergedSolve.jl"

runtests="$(dirname "$0")/../test/runtests.jl"
listed=$(grep -o '"test_[A-Za-z]*\.jl"' "$runtests" | tr -d '"' | sort -u)
sharded=$(printf '%s\n' $A $B $C $D $E $F $G $H | sort)
if [ "$listed" != "$sharded" ]; then
  echo "The shards A to H are not the test files of runtests.jl, once each" >&2
  exit 1
fi
debugging=$(sed -n '/^const DEBUGGING_FILES/,/\]/p' "$runtests" |
            grep -o '"test_[A-Za-z]*\.jl"' | tr -d '"' | sort -u)
standard=$(comm -23 <(printf '%s\n' $listed) <(printf '%s\n' $debugging))
sharded=$(printf '%s\n' $S1 $S2 $S3 | sort)
if [ "$standard" != "$sharded" ]; then
  echo "The shards 1 to 3 are not the standard tier's files, once each" >&2
  exit 1
fi

case "$1" in
  A|B|C|D|E|F|G|H) echo "${!1}" ;;
  1|2|3) name="S$1"; echo "${!name}" ;;
  all) ;;
  *) echo "No shard $1: A to H, 1 to 3, or all" >&2; exit 1 ;;
esac
