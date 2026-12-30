#!/usr/bin/env bash
# shard.sh SHARD: the test files of a shard of CI's long runs, A to H, on one
# line; nothing for "all". Eight shards, together every test file of
# runtests.jl, once: a new file goes in one, or every job fails here. At the
# extended tier each takes about two hours on a fast runner (December 2026),
# and twice that on a slow one, of the six hours that a job has.
set -euo pipefail

A="test_lagrangian.jl test_blockedSolve.jl test_ruleFields.jl test_linalg.jl"
B="test_stress.jl test_mixedRules.jl test_ruleFamily.jl test_underlying.jl"
C="test_ruleSolve.jl test_lagrangianNeeds.jl test_runs.jl"
D="test_equalities.jl test_lifted.jl test_mergedSolve.jl"
E="test_conformance.jl test_barrierModel.jl test_quadratic.jl test_rules.jl"
F="test_columnBasis.jl test_mixed.jl"
G="test_solve.jl test_ruleParameter.jl test_blocks.jl test_pointwise.jl"
G="$G test_blockPlan.jl test_manual.jl"
H="test_retract.jl test_ruleLagrangian.jl test_heldLagrangian.jl"

listed=$(grep -o '"test_[A-Za-z]*\.jl"' "$(dirname "$0")/../test/runtests.jl" |
         tr -d '"' | sort -u)
sharded=$(printf '%s\n' $A $B $C $D $E $F $G $H | sort)
if [ "$listed" != "$sharded" ]; then
  echo "The shards are not the test files of runtests.jl, once each" >&2
  exit 1
fi

case "$1" in
  A|B|C|D|E|F|G|H) echo "${!1}" ;;
  all) ;;
  *) echo "No shard $1: A to H, or all" >&2; exit 1 ;;
esac
