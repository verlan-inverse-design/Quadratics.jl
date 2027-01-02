# What a solve's setup answers. A setup is what every right-hand side of a
# solve at one quadratic shares, made once: `solve` makes one and uses it,
# and a caller that solves again keeps it (`SolveSetup`, and a Lagrangian's
# evaluation slots, src/qcqp/setups.jl). There are six, each with its
# methods in its own file:
#
#     _DirectSetup    the whole quadratic     src/solve/direct/solve.jl
#     _MergedSetup    the same, by the        src/solve/merged/setup.jl
#                     merged solve
#     _ChunkedSetup   a block plan's chunks   src/solve/chunked.jl
#     _WallSetup      either, or the solves   src/solve/wall.jl,
#                     by products, with the   src/solve/wallProducts.jl
#                     wall's span eliminated
#     _CGKept         conjugate gradients'    src/solve/iterative/kept.jl
#                     set-up, kept
#     _ComplementSetup  theirs on the       src/solve/iterative/
#                     columns' complement   complement.jl
#
# The first four also hold `status` and `negativeCount`: what the counts
# taken when the setup was made say of A (`_solveStatus`; the merged
# solve's, `_mergedStatus`).
#
# A merged setup has solves of its own, `_directSolve!` for a solve's
# right-hand sides and `_mergedColumns!` for a caller's columns
# (src/solve/merged/setup.jl), and so answers none of the verbs that the
# bordered systems' driver asks for its own: `_setupEltype`,
# `_setupSolve!`, `_setupCorrection!` and `_splitSolve!`. The others it
# answers.
#
# A setup serves one call at a time, as a workspace does: its solves
# write what it keeps of them (the largest backward error and the counts
# formed again; a small system's factorization made when first asked for,
# `_BorderedSystem.factorization`, and of a merged setup the small
# system's in the wide type, its steps, and the workspace of a rule
# point's solves).

# -----------------------------------------------------------------------------
# For the solve (`_directSolve!`, src/solve/direct/solve.jl)
# -----------------------------------------------------------------------------

# The bound of ‖A‖, the scale of a solution's residual.
function _setupNormA end

# The element type of a solve whose right-hand sides are E.
function _setupEltype end

# AX = rhs into X, with the groups' offsets β for solve(q) (`offsets`); with
# `again`, without them, a second time with the columns' forces taken off
# rhs (`_borderedSolve!`). A SingularException where the setup has no
# system to solve with.
function _setupSolve! end

# A refinement's correction Δ for the errors E of the solutions, AΔ = E.
function _setupCorrection! end

# Whether a rule block is solved by iterations, so that the residual of the
# solve decides its status.
function _setupInexact end

# Whether the working precision resolves the setup's system, so that its
# solutions have digits in every direction (as `_isResolved` of a bordered
# system says of one, src/solve/bordered.jl).
function _isResolved end

# AZ = G for a caller's columns by the energy split, which keeps the
# accuracy of the columns' products with Z (src/solve/splitSolve.jl, where
# `_splitSolveCertified!` is the solve with its certificates). The three
# direct setups' of the bordered systems.
function _splitSolve! end

# -----------------------------------------------------------------------------
# For the result
# -----------------------------------------------------------------------------

# The largest backward error of the pointwise factorizations.
function _setupFactorizationError end

# The rank of the compressed core.
function _setupCoreRank end

# How many of the counts' bordered matrices were formed again in the
# extended precision.
function _setupReformations end

# -----------------------------------------------------------------------------
# For a caller that keeps the setup (a Lagrangian's evaluation slot,
# src/qcqp/slots.jl)
# -----------------------------------------------------------------------------

# The method that the setup was made with.
function _setupMethod end

# The backward error of the factorization of the pointwise part at σ = 0,
# which the setup's solves use; zero where there is none.
function _setupZeroShiftError end

# What a direct definite check of the same quadratic starts from, or nothing
# where the check shares nothing with the setup.
function _setupCheckStart end

# The columns that the setup's span was named with, or nothing; and whether
# a later call names the same span.
function _setupSpan end
function _sameSpan end
