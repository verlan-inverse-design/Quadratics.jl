# The methods of solve and definiteCheck: their options, defaults and
# checks (developer notes §6 and §7). The types are in src/types/.

# =============================================================================
# Methods: options and defaults
# =============================================================================

"""
    DirectSolve(T = Float64; smallDiagonal, smallPivot, coreTolerance,
                singularTolerance, refinementSteps, pointwise, statusCounts,
                ruleTolerance, ruleIterations, ruleRefinementSteps,
                ruleSchurLimit, merged, amplification, raisedRows,
                denseFirst, denseRows, heldTerms, heldEntries, extendedWork)

The direct solve (developer notes §6). The core C is compressed to an
invertible diagonal Λ₊; the coordinates whose diagonal entry is not small are
eliminated through D (Woodbury), and the rest stay, with the core, in one
small Hermitian system, the bordered system, which also gives the inertia of
A (Haynsworth), so the result reports how many eigenvalues of A are negative.

The defaults scale with the precision of the element type `T` (`solve(q)`
uses `DirectSolve(eltype(q))`); ε is `eps(real(T))`. The tolerances are
relative to the diagonal scale d_max = max|dᵢ| = ‖D‖ (‖A‖ when D is zero or
absent), not to ‖A‖: the factored part can dominate ‖A‖ by many orders of
magnitude without making the structured solve any less accurate, and a
threshold relative to ‖A‖ would then move every coordinate into the small
system.

- `smallDiagonal = √ε`: coordinates with |dᵢ| ≤ smallDiagonal·d_max form the
  small set S and join the bordered system instead of being divided by.
  Eliminating through a small dᵢ amplifies rounding by up to d_max/|dᵢ|, which
  the threshold caps at 1/smallDiagonal and one refinement step removes where
  the residual shows it. (Beside stiff columns it need not, since the residual
  is measured against ‖A‖: up to ε·d_max/|dᵢ| of the solution may be left.) The
  cost is O(n r²) and a dense solve of order |S| + r; `smallDiagonal = Inf`
  keeps every coordinate in the system, the dense bordered solve, as a
  reference.
- `smallPivot = 0`: a pivot test beside it: coordinate i also joins S when
  |dᵢ| < smallPivot·aᵢ, where aᵢ = Σⱼ |Λⱼ| |U₊ᵢⱼ|² (over the compressed
  columns) is the magnitude of what eliminating it couples. A dᵢ above the
  threshold can still be small against its own coupling, and eliminating
  through it amplifies rounding by up to aᵢ/|dᵢ|, which the refinement,
  through the same elimination, does not remove; the test caps that at
  1/smallPivot. `0` turns it off.
- `coreTolerance = 100ε`: the compression's resolution. In each connected
  component of a group's core a value, or an entry formed while factoring
  it, at or below coreTolerance times the magnitude of the terms it was
  formed from is zero to its rounding and dropped. Every decision is
  relative to the component it is about, never to ‖C‖, since a component's
  small values decide λ_min when D is as small. `weightedSum` keeps the
  columns of zero-weight terms, so C can be singular; dropping its null
  space is exact.
- `singularTolerance = 100ε`: A counts as singular when it has an eigenvalue
  in [−singularTolerance·d_max, singularTolerance·d_max), decided by inertia
  counts.
- `refinementSteps = 1`: at most this many steps of iterative refinement,
  taken only while the residual is above ε. Each computes the errors
  e = rhs − Ax from the parts of q (the factored form, so that β is never
  expanded), solves for a correction with the same system, and keeps it in
  the columns whose residual it reduces. Where stiff columns of different
  groups depend on each other, as those of a constraint across blocks on
  single blocks' do, x is formed from terms that cancel, and is off by their
  rounding, which no residual in the working precision shows. Such a
  solution, every one beside a stiff core of negative sign or of a weight of
  1/ε against the rest, whose terms need not show what they lost, and one
  whose residual these steps leave above 16ε, as where it lies along the
  stiff columns alone, is refined further with its errors in twice that
  precision until it is right to the working precision. Where these
  rounds do not settle it the quadratic is solved whole in that precision,
  if that costs little (always in single precision), and its count of
  negative eigenvalues and status are taken from there where the counts
  leave them open; otherwise the status is `:unsettled` where it would be
  `:converged`. `details.refinement` says what was done
  ([`SolveResult`](@ref); developer notes §6, "Terms that cancel"). `0`
  turns off both.
- `pointwise = PointwiseFactorization()`: with couplings, the solve runs in
  the factor basis of P − σ = T D_T Tᴴ, with D_T in place of D − σ and d_max
  bounded by ‖D + Ξ‖ (row sums). It factors at σ = 0 for the solve and the
  count of negative eigenvalues, and once more at ∓singularTolerance·d_max
  for the status; the errors, the residual and the refinement use the raw q
  in x, so they cover any error in T.
- `statusCounts = true`: decide the status by one more count, at
  −singularTolerance·d_max when the count at zero finds a negative
  eigenvalue and at +singularTolerance·d_max otherwise. Counts are certified
  against the rounding of their factorization (as for
  [`DirectEigen`](@ref)); where the count at zero is not, both counts are
  taken, the status is `:notConcave` or `:converged` only as they certify
  it and `:singular` otherwise, and `negativeCount` is `nothing` unless none
  lies below +singularTolerance·d_max. With `false` the
  solve keeps only its count at zero, `negativeCount` (`nothing` where it is
  not certified), which comes from the systems it solves, and skips the
  count that classifies the status (one
  more bordered system, or one more factorization of the pointwise part where
  it has components larger than pairs). The status is then `:converged`,
  `:unsettled` (above) or, for a breakdown, `:singular`, and, as for
  conjugate gradients, certifies nothing about definiteness. x is bit for
  bit the same either way. This is the solve of a dual loop that
  checks definiteness only when it asks for it ([`InertiaCount`](@ref) gives
  the classification on its own).
- `ruleTolerance = √ε`, `ruleIterations = 1000`, `ruleRefinementSteps = 10`:
  with rule parts (developer notes §11) the package side is eliminated
  exactly and each rule block solved with its own factorization; a rule
  without one ([`hasRuleFactorization`](@ref)) is solved instead by MINRES
  preconditioned with its [`rulePreconditioner`](@ref), to `ruleTolerance`
  relative in the preconditioner's norm in at most `ruleIterations`
  iterations, inside up to `ruleRefinementSteps` steps of refinement on the
  true residual. Such a solve has no counts: `negativeCount` is `nothing` and
  the status is `:converged` once the residual is at most `ruleTolerance`,
  `:maxIterations` otherwise.
- `ruleSchurLimit = 2048`: on a mixed quadratic, a complex rule that factors
  proper parameters only ([`hasImproperFactorization`](@ref) false) keeps
  its reduced parameter proper where real coordinates (or complex ones whose
  pivots are not paired) touch it: their rows join the small set instead of
  being eliminated into it, so that the rule factors and the solve counts,
  up to this many rows, each adding one to the order of the dense bordered
  system. Beyond it they are eliminated, and the rule block is solved by
  MINRES as above (developer notes §11, "Counts at an improper reduced
  parameter").
- `merged = false`: with `true`, the merged solve (developer notes §6, "The
  merged solve"). The columns of the factored part, the equalities' first,
  are taken as an orthonormal factor read off their basis, [F′ U′] = Q T,
  and the solve goes through Q and one small system of the columns' order
  in twice the working precision, with no small set: a row whose division
  by its diagonal entry would amplify a rounding by more than
  `amplification` has that entry raised, and what the raise changes is
  taken back by a small system of those rows, on the multipliers in that
  precision before they are rounded. The bound is on what the
  factor groups hold of a row. What equalities hold of it is read apart:
  the rows that they tie to fewer directions are amplified by as much as
  they are tied, whatever their entries, and a row that they pin has no
  entry that counts, so that a row is raised against them only to bring
  it level with the others (`details.merged` has the largest of each part
  at the last factorization, `left` and `tied`). `refinementSteps` is
  then the most rounds of each of two kinds, on the solution's errors in
  factored form and then on those of the quadratic as stored, each kept
  where the correction after it is at most half of its own or leaves the
  solution within a rounding. Without rounds the solve alone is within a
  few tens of roundings as a rule; where equalities hold a row under an
  entry many decades from the others', or beside ties on a diagonal
  spread over eight decades or more, it can be off by far more, at a
  residual of a rounding as often as not, which one round takes back:
  keep it there.
  `statusCounts` is whether the count is certified and the status taken
  from it. It holds equalities beside rule parts and
  eliminates the wall's span beside them, which the unmerged method
  refuses. With rule parts the pointwise part and the rule blocks are
  solved inside it as above, with `pointwise` and the rule options; the
  count is then read from small matrices and the rule's own count, not
  certified: the status's window takes one more such point, and
  `negativeCount` is given where that point's count bears it out (`nothing`
  with an eigenvalue in the window). A rule
  block solved by MINRES leaves no count, and the status is then
  `:converged` once the residual is at most `ruleTolerance`,
  `:maxIterations` otherwise.
  Where it declines, the bordered systems take the solve, and the result
  is theirs: `details` then has no `merged`, which is how a decline shows.
  It declines an element type beyond the machine's floats (its small
  systems are solved in twice the working precision), columns of a wider
  type than the quadratic's or complex ones of a real quadratic, a block
  plan's chunks (the caller's, and without a plan the package's own where
  it sets groups aside as a border: all the columns of such a quadratic
  would be one factor over all its rows, where the block path's work is
  the sum of its chunks'), a diagonal without a positive entry beyond what
  its dense solve takes, more than `raisedRows` rows to raise (256) on
  more than twice as many (the small system of the raised rows is of their
  order, and its work their number's cube), equalities over parts that
  would be apart without them beyond `heldTerms` and `heldEntries` (all
  the columns of what they join would be one factor over all its rows),
  equalities beside columns whose basis gives no factor, a
  small system that is singular, a point at whose diagonal the columns'
  factor loses a column (scales beyond the working precision), what the
  direct method refuses of rule
  parts, and with `statusCounts` a quadratic whose status its counts
  leave open: `:singular` is its own answer only where they certify an
  eigenvalue within the window, and otherwise the bordered systems decide
  (so with couplings, where its certified counts are its dense solve's in
  twice the working precision: on more than the `denseRows` directions
  that this takes (256), beside a wall's span on more than `denseFirst`
  (48), and where the diagonal lies further below the norm than that
  precision resolves). A quadratic of at most `denseFirst` directions
  whose solve names a wall's span is solved densely in
  that precision, the span unread, where its matrix's condition number
  allows (at most ε over 64 roundings of that precision: 2⁴⁸ in double
  precision). A wall's span beside rule parts is its alone:
  where it declines that, the solve is refused by name, with the reason.
  Of the other options, `smallDiagonal`, `smallPivot` and `coreTolerance`
  have no part in it (there is no small set and no compression), but
  beside rule parts, where they are those of the solve of the pointwise
  part and the rule blocks. A solve's `accuracy` is not read. A residual
  above 16ε shows a solution lost, as it does to the unmerged method. Of
  a solution that is small against its right-hand side the residual says
  nothing: where rounds were asked for, such a solution is left open
  where the rounds leave more than 16ε of it, or where twice the working
  precision cannot show less (`details.merged.cancellation` is how far
  the sum that forms x cancels, and `open` what is left of the columns
  that cancel). The rounds then go on while they contract. A solution
  that they still leave open is the whole quadratic's in the extended
  type where that costs little, as the unmerged method's refinement
  hands on what it does not settle: `details` then has `refinement`
  beside `merged`, with the outcome `:extended`. The status is
  `:unsettled` in place of `:converged` where neither settles it. A
  solution that is zero (a right-hand side that the equalities take, a
  linear part that the offsets cancel) is returned as zero, without a
  round. `details.merged.estimate` is the last correction's size
  relative to x (`Inf` without rounds).
  A result then reads so: `coreRank` is the rank of the factor groups'
  columns, the equalities' and a span's among them, as the columns' factor
  holds them (a column without a core among them, which the bordered
  systems' compression leaves out); `products` counts the certificate's
  errors and those that the rounds formed; `reformations` counts the
  status's counts that the dense solve in the wide type took over;
  `details` holds `merged`, what the point took, where the bordered
  systems' holds `refinement`; and without `statusCounts` a
  `negativeCount` of `nothing` says that none was taken (it is taken where
  it costs little or where the small systems find a negative eigenvalue).
  On a device the factored form's solve stays where the quadratic's arrays
  are; a wall's span, rule parts and the dense solve are the host's, and
  the quadratic is brought there whole at each of their setups.
- `amplification = 16`: for the merged solve, the bound on what dividing a
  row by its diagonal entry may amplify of a rounding, of what the
  equalities leave of the row, before the entry is raised; with rule
  parts, on what the step through the rule block's solves may amplify
  before a round is taken unasked. At least 2.
- `raisedRows = 256`, `denseFirst = 48`, `denseRows = 256`,
  `heldTerms = 2²⁴`, `heldEntries = 2`: the merged solve's limits, each a
  cost and none a tolerance (developer notes §9, "The merged solve by its
  sizes", has their measurements). `raisedRows`: the most rows that a
  point raises, and half of the rows where that is fewer; beyond it the
  dense solve takes the quadratic where it can, a quadratic of at most
  twice as many rows is solved with as many raised as it takes, and any
  other is declined. `denseFirst`: the most directions of a quadratic
  that is solved densely in twice the working precision before anything
  else, where it has as many columns as directions or its solve names a
  wall's span. `denseRows`: the most directions that the dense solve
  takes at all, as a solve and as a count taken again. `heldTerms` and
  `heldEntries`: a quadratic held to equalities over parts that would be
  apart without them is declined where the one factor of all its columns
  would take more than `heldTerms` terms, its rows by the square of its
  columns, and would hold more than `heldEntries` times the entries of
  the parts' own factors. A setup is kept for another solve only by a
  method of the same limits.
- `extendedWork = 2²³`: the most multiplications of the solve of the
  whole quadratic in an extended type that the hardware does not have,
  which takes what the refinement, or the merged solve's rounds, leave
  unsettled; beyond it the solution stays as they left it, with the
  status `:unsettled`. (Float32's extended type is Float64, and its solve
  is always taken.)

The elimination is accurate unless the right-hand side forces cancellation
between D⁻¹rhs and the factored correction: a right-hand side along a
dominant factored direction of a graded problem can lose digits, which the
reported `residual` shows and `smallDiagonal = Inf` avoids.
"""
DirectSolve(T::Type{<:Number} = Float64; smallDiagonal = sqrt(eps(real(T))),
            coreTolerance = 100 * eps(real(T)),
            singularTolerance = 100 * eps(real(T)), refinementSteps = 1,
            pointwise = PointwiseFactorization(),
            statusCounts = true, ruleTolerance = sqrt(eps(real(T))),
            ruleIterations = 1000, ruleRefinementSteps = 10,
            ruleSchurLimit = _RULE_SCHUR_LIMIT,
            smallPivot = 0.0, merged = false,
            amplification = 16, raisedRows = _GUARD_LIMITS.raised,
            denseFirst = _DENSE_FIRST, denseRows = _DENSE_ROWS,
            heldTerms = _HELD_LIMITS.terms,
            heldEntries = _HELD_LIMITS.entries,
            extendedWork = _EXTENDED_WORK)::DirectSolve =
    DirectSolve(smallDiagonal, coreTolerance, singularTolerance,
                refinementSteps, pointwise, statusCounts, ruleTolerance,
                ruleIterations, ruleRefinementSteps, ruleSchurLimit,
                smallPivot, merged, amplification, raisedRows, denseFirst,
                denseRows, heldTerms, heldEntries, extendedWork)

"""
    ConjugateGradient(T = Float64; tolerance, maxIterations,
                      curvatureTolerance, preconditioner, pointwise,
                      stiffness, coreTolerance, preconditionerColumns,
                      complement, complementRounds, complementContraction,
                      complementColumns)

Preconditioned conjugate gradients on A x = rhs, each column of the
right-hand side run independently, with one product with A for all columns
per iteration (developer notes §7). Four outcomes, not two (and
`:singular` where a right-hand side or the solution is not finite):

- `:converged`: ‖Ax − rhs‖ ≤ tolerance·‖rhs‖ in every column. Conjugate
  gradients can converge on an indefinite A, so this is **not** a certificate
  of definiteness; use [`definiteCheck`](@ref) for that.
- `:negativeCurvature`: a search direction p with
  pᴴAp < −curvatureTolerance·‖A‖·‖p‖², which proves that A is not positive
  definite; p, normalized, is returned as `direction`: a candidate wall
  source, found for free. The solve stops there.
- `:unresolvedCurvature`: a direction with |pᴴAp| ≤ curvatureTolerance·‖A‖·
  ‖p‖², zero to the products' rounding: it proves nothing either way, and no
  direction is returned. The solve stops there; with stiff factored columns
  that are not held (`stiffness = Inf`), this is where products with A run
  out of resolution. Also the status of a solve with a column that the
  preconditioner does not resolve (its rᴴM⁻¹r not positive).
- `:maxIterations`: ambiguous. A is near the wall or badly conditioned, not
  proven indefinite; the caller decides.

(With `complement`, below, also `:unsettled`.)

Defaults for the precision of `T` (ε = `eps(real(T))`):

- `tolerance = ε^(2/3)`: the relative residual to reach, as tracked by the
  recurrence; the reported `residual` is recomputed from the parts of q.
- `maxIterations = 1000`.
- `curvatureTolerance = 100ε`: curvature within this of zero, relative to
  ‖A‖ (of the rest of A where stiff columns are held), is unresolved, and
  below it negative.
- `preconditioner = :auto`: `:none`, `:diagonal` for |D| (‖A‖ where
  dᵢ = 0), or `:auto`, |D| where D ≻ 0 and none otherwise. With |D|,
  A = D + (rank r) converges in at most r + 1 iterations in exact
  arithmetic when D ≻ 0; where D has entries of both signs, small ones
  among them (a Lagrangian's), |D| can slow the iteration by orders, and
  none does better there (developer notes §7). With couplings the
  preconditioner is T⁻ᴴ|D_T|⁻¹T⁻¹ from the factorization P = T D_T Tᴴ at
  σ = 0, the absolute-value preconditioner of Gill, Murray, Ponceleón and
  Saunders, and `:auto` takes it where P ≻ 0. Rule rows take their rules'
  preconditioners but with `:none`.
- `pointwise = PointwiseFactorization()`: how that factorization is computed.

- `stiffness = 1/√ε`: the factored columns of the direct methods'
  compression (developer notes §6) whose share of A, |Λᵢ|‖uᵢ‖², is at least
  stiffness·d_max are held as the equalities they are in the limit, with
  their finite cores (developer notes §7, "Stiff columns held"): their
  products with a direction round beyond what the rest of A resolves, so
  the part of the solution along them comes from an exact system of their
  number, the iteration runs on their complement, with the preconditioner
  held to it and no product through them, and `solve(q)` starts from the
  point where their factored arguments vanish, keeping their offsets
  factored as the direct method does. The result's `details.stiffColumns`
  counts them. A negative eigenvalue of that system is a negative
  curvature of A: `:negativeCurvature`, with its direction, before any
  iteration. On a quadratic held to equalities the columns are tested and
  held on the equalities' directions. The columns of all groups are held
  together, on a basis of theirs, so that they may depend on each other;
  where the groups' terms cancel at that point, `solve(q)` takes its errors
  there in twice the working precision, as the direct method's refinement
  does, and in single precision a solve whose terms cancel, there or in its
  solution, or whose stiff columns cannot be held because their cores cancel,
  is made in double (`details.refinement`). `Inf` holds none, and rule parts
  have none held.
- `coreTolerance = 100ε`: the compression's resolution, as for
  `DirectSolve`.
- `preconditionerColumns = :none`: the columns of the factored part that
  the preconditioner keeps beside the pointwise part P (developer notes §7,
  "Columns in the preconditioner"): M = P + U₁Λ₁U₁ᴴ, with U₁ and Λ₁ columns
  of the direct methods' compression (§6), applied by the direct solve of
  that thinned quadratic. `:positive` keeps every column of positive core
  value, with which M ⪰ A; `:stiff` those the stiffness test calls stiff
  (`stiffness`); a number keeps that many, the positive ones first and the
  larger shares |Λᵢ|‖uᵢ‖² first among them (0: P alone). P enters signed,
  not as |P|, and M is taken only where counts certify it invertible (no
  eigenvalue within the direct solve's window of zero) and positive
  definite: of the thinned quadratic's negative eigenvalues, none; and on
  a quadratic held to equalities, on their directions, where a pointwise
  part of both signs serves once the equalities and the kept columns take
  its negative directions. Where the count refuses it, the preconditioner
  is the one `preconditioner` names, as without the option; the result's
  `details.preconditionerColumns` holds the number kept and M's count of
  negative eigenvalues where it is taken, and `:refused` where it is not.
  It is made for the quadratic without its equalities, at every solve (a
  Lagrangian's slot keeps it with its solve's `SolveSetup`); `:none` for
  `preconditioner`, and rule parts, take none.
- `complement = false`: whether the solve goes by the complement of all of
  A's columns (developer notes §7, "The columns' complement"). Every column
  is held, the equalities', the factor groups' and, as columns of a zero
  core, the wall's span (`wall`) and the directions to deflate
  (`deflation`): with V an orthonormal basis of them on the equalities'
  directions, H = VᴴAV is formed and factored in twice the working
  precision, the iteration runs on its Schur complement
  K = Π(𝒫 − BH⁻¹Bᴴ)Π, B = ΠAV, 𝒫 the quadratic without its factor groups
  and Π the projector off the columns, in which there is no core, and
  rounds on the errors of the quadratic as stored, formed in twice the
  working precision, refine the solution. Its accuracy then does not
  depend on the cores (rule parts' products enter in the working
  precision). `tolerance` is here the estimate of the solution's relative
  error, the last correction's length over the solution's (or what its run
  may have left, where that is more), up to which it is `:converged`, and
  `:unsettled` beyond; each run of the iteration stops at a residual of √ε
  (or of `tolerance` where that is looser, and of less where K is nearly
  singular) or after `maxIterations`, and the right-hand sides are solved
  one by one. A negative eigenvalue of H is a negative curvature of A.
  `stiffness`, `coreTolerance` and `preconditionerColumns` are not read. For n
  rows and k columns in all, the set-up takes about 2k products with the
  quadratic's parts, of the order of nk² operations and k³ in the wide type; a
  product of K and the way back take of the order of nk beside the pointwise
  part's; and the memory is some ten arrays of n × k and a few of k × k.
  On blocks that fall into chunks these are each chunk's own (below). The
  result's
  `details.complement` says what it took ([`SolveResult`](@ref)). The solves
  above take, as without the option, what this form declines: a quadratic
  without a column to hold, or with more than `complementColumns`, an
  element type beyond the machine's floats,
  right-hand sides or named columns of a wider type than the quadratic's, on a
  device couplings or rule parts, equalities that depend on each other, and a
  block H that is not finite or singular.
  The columns are taken out before the complement, so that what a wall's
  span misses of the wall's direction is left in K: a poor span costs
  iterations. A wall that K has within the working precision of its norm,
  as one at 1e-14·‖A‖ without a span, is not resolved: the solve is then
  `:unsettled` or `:unresolvedCurvature`, or `:converged` at the accuracy
  that `details.complement.estimate` says, which may be far above ε under
  the default tolerance.
- `complementRounds = 3`: with `complement`, the most rounds on the errors
  of the quadratic as stored, at least 1, since the first round's correction
  is the estimate that the status goes by. 952 solves with a wall's span
  settled within three (developer notes §9).
- `complementContraction = 1/64`: with `complement`, the part of its own
  solution that a run of the iteration may leave after the first, between 0
  (every such run to ε) and 1, by the least curvature of K that the runs
  before it met; where √ε leaves less, a run stops there. Set on walls at
  1e-14·‖A‖ with a span turned by 0.1, where runs stopped at √ε lost up to
  four digits (developer notes §7, "The columns' complement").
- `complementColumns = 128`: with `complement`, the most columns that it
  holds, the equalities' and the named ones with them, each counted as often
  as it is given; a quadratic with more is solved as without the option. Up
  to 128 a solve takes at most about ten times as long as without it where a
  third of the cores or more are stiff, and 16 to 330 times where none is
  (developer notes §9, "The columns' complement in the package"). Where the
  solve goes by chunks the limit is each chunk's.

Where columns are held, the stiff ones or with `complement` every one, and
the blocks fall into chunks that nothing joins, the solve goes chunk by
chunk, each a quadratic of its own, so that its cost grows with the number
of blocks and not with its square (developer notes §7, "Held columns by the
chunks"). The chunks are those of the `plan` given to the solve, where it has
several and no border, and without one the structure's own, the small ones
merged (`:grouped` of [`blockPlan`](@ref), no group set aside). Each chunk
stops by its own right-hand sides, and the certificates are the whole
quadratic's; `iterations` and `products` are the most that any chunk took,
with the certificate's products, and `details.chunks` counts the chunks. A
solve with a wall's span or directions to deflate, through a kept setup, on a
quadratic held to equalities, with rule parts or mixed, stays whole.

On a quadratic held to equalities ([`Equalities`](@ref), or the complement
of a wall's span) the iteration runs on the restricted quadratic, whose
operator is A on the equalities' directions and σ ≥ ‖A‖ on their span, and
the preconditioner M is held as the operator is, (PMP)⁺ + Π/σ with P the
projector onto the directions and Π = I − P: the inverse of M on the
directions, from one application of M⁻¹ per equality at the set-up and
thin products after it, so that neither the span nor σ enters the
iteration (developer notes §7, "The preconditioner held to the
directions"). Where the equalities' columns, scaled by M⁻¹, are dependent
to rounding there is no such inverse, and the iteration runs without a
preconditioner: `details.preconditioner` is then `:refused`. The
equalities must be independent, as for the direct methods.

Without stiff columns held, `solve(q)` forms the right-hand side b − UCβ
explicitly, which loses the precision that the factored offset keeps when β
is large; the direct method avoids this.
"""
ConjugateGradient(T::Type{<:Number} = Float64;
                  tolerance = eps(real(T))^(2 / 3), maxIterations = 1000,
                  curvatureTolerance = 100 * eps(real(T)),
                  preconditioner = :auto,
                  pointwise = PointwiseFactorization(),
                  stiffness = inv(sqrt(eps(real(T)))),
                  coreTolerance = 100 * eps(real(T)),
                  preconditionerColumns = :none,
                  complement = false,
                  complementRounds = _COMPLEMENT_LIMITS.rounds,
                  complementContraction = _COMPLEMENT_LIMITS.contraction,
                  complementColumns = _COMPLEMENT_LIMITS.columns
                  )::ConjugateGradient =
    ConjugateGradient(tolerance, maxIterations, curvatureTolerance,
                      preconditioner, pointwise, stiffness, coreTolerance,
                      preconditionerColumns, complement, complementRounds,
                      complementContraction, complementColumns)

"""
    DirectEigen(T = Float64; tolerance, maxBisections, inverseIterations,
                smallDiagonal, smallPivot, coreTolerance, pointwise,
                ruleSchurLimit, merged, raisedRows, openReach,
                clusterColumns, denseFirst, denseRows, heldTerms,
                heldEntries)

The direct eigenvalue method (developer notes §6): Haynsworth inertia counts,
`count(σ)` the number of eigenvalues of A below the shift σ, from the same
bordered system as [`DirectSolve`](@ref); bisection on `count` for the
minimum eigenvalue, from Weyl and Rayleigh-quotient bounds; inverse iteration
for its eigenvector. `negativeCount = count(0)` decides definiteness up to
rounding in the formation of the small system, which the sign of a computed
λ_min cannot: each count is certified against the rounding of its
factorization, and where the working precision's is not, the same system is
factored again in the extended one (`Twice64` for Float64; developer notes
§6, "Certified counts"). A count that neither certifies moves neither end of
the bracket: bisection closes the bracket on the shifts it could not decide,
which can leave it wider than the tolerance, and `negativeCount` is then
`nothing` unless the bracket lies at or above 0. Bisection tests σ = 0
first when the bracket contains it, takes geometric midpoints while the
bracket spans more than a factor of two, and arithmetic ones after.

Defaults for the precision of `T` (ε = `eps(real(T))`, d_max as in
`DirectSolve`):

- `tolerance = 4ε`: bisection stops when the bracket is below
  tolerance·max(|λ|, d_max): relative accuracy, with the diagonal scale as the
  floor near zero.
- `maxBisections = 2⌈log₂(2/tolerance)⌉ + 100`: a safeguard.
- `inverseIterations = 3`: at most this many steps of inverse iteration, with
  the shift just below the bracket, stopping once
  ‖Aw − λw‖ ≤ tolerance·max(|λ|, d_max).
- `smallDiagonal = √ε`, `smallPivot = 0`, `coreTolerance = 100ε`: as in
  `DirectSolve`, for the shifted diagonal dᵢ − σ.
- `pointwise = PointwiseFactorization()`: with couplings, every count factors
  P − σ = T D_T Tᴴ and runs in its factor basis; the bracket starts from
  Gershgorin's bound for D + Ξ, and inverse iteration maps its iterates back,
  w = T⁻ᴴw_T, with the residual on the raw q.
- `ruleSchurLimit = 2048`: as in `DirectSolve`; at a complex rule that
  factors proper parameters only, the counts need the rows it keeps proper
  in the small set, and refuse beyond it.

Where the couplings form components larger than pairs, so that every count
is a new factorization, bisection is accelerated by Rayleigh quotient
iteration: each factorization also solves (A − σ)y = w for the next vector,
whose Rayleigh quotient σ + Re(yᴴw)/‖y‖², from the structured solve rather
than a product with A, is the next shift when it lies inside the bracket.
Once the quotient settles, two counts within the resolution around it close
the bracket: the certificate of bisection, with about a quarter of the
counts.

With `merged = true` that search runs on the merged solve's points
([`DirectSolve`](@ref)'s `merged`; developer notes §6, "The least eigenvalue
by merged points"): at each shift σ the point of A − σ, on one factor of the
columns, gives the certified count and the next vector, and a count that it
leaves open is taken in the extended precision with every row eliminated
through its own dᵢ − σ. The bracket is of the quadratic as given.
`iterations` counts the search's counts, `reformations` those taken in the
extended precision, and `details.merged` says what the points took:
`points`, the `grams` over the rows and the most rows `raised`; the
`eliminations` and `denseCounts` in the extended precision; the counts left
`open`, the interval `reach` within which the last certificate leaves them
so, and whether the bracket is `resolved` to `tolerance`; the shifts
`declined`; and `one`, the largest shift found to have one eigenvalue below
it. A point raises only the rows whose dᵢ − σ is not positive, or not told
from zero: a search wants a count and a direction, and takes no bound on a
row's amplification as the solve does (`DirectSolve`'s `amplification`).
The search's limits are options:
`raisedRows = 1024`, the most rows that a shift's point raises (their system
is dense in the extended precision, 0.6 s at 600 rows and 2.3 s at 900), a
shift beyond it having no point; `openReach = 2.5`, how far beside an
eigenvalue the search counts once a count has stayed open, in the
certificate's interval there (the two counts beside a settled quotient then
fall just outside it); and `clusterColumns = 8`, the most columns of the
block that encloses a cluster. The merged solve's `denseFirst`, `denseRows`,
`heldTerms` and `heldEntries` are options here as they are `DirectSolve`'s,
for the counts taken densely, the points made one at a time (beside a
wall's span or couplings, or for blocks that nothing joins, whose points
raise as a merged solve's do) and what is declined. What these points do
not serve goes to the bordered systems, with their result: rule parts, a
block plan's chunks, an element type beyond Float32, Float64 and their
complex types, a quadratic without factor columns, one with couplings
whose counts are not certified (as beyond `denseRows` free rows), and
columns that the merged solve declines.
"""
function DirectEigen(T::Type{<:Number} = Float64; tolerance = 4 * eps(real(T)),
                     maxBisections = 2 * ceil(Int, log2(2 / tolerance)) + 100,
                     inverseIterations = 3,
                     smallDiagonal = sqrt(eps(real(T))),
                     coreTolerance = 100 * eps(real(T)),
                     pointwise = PointwiseFactorization(),
                     ruleSchurLimit = _RULE_SCHUR_LIMIT,
                     smallPivot = 0.0, merged = false,
                     raisedRows = _EIGEN_LIMITS.raisedRows,
                     openReach = _EIGEN_LIMITS.openReach,
                     clusterColumns = _EIGEN_LIMITS.clusterColumns,
                     denseFirst = _DENSE_FIRST, denseRows = _DENSE_ROWS,
                     heldTerms = _HELD_LIMITS.terms,
                     heldEntries = _HELD_LIMITS.entries)::DirectEigen
    return DirectEigen(tolerance, maxBisections, inverseIterations,
                       smallDiagonal, coreTolerance, pointwise,
                       ruleSchurLimit, smallPivot, merged, raisedRows,
                       openReach, clusterColumns, denseFirst, denseRows,
                       heldTerms, heldEntries)
end

"""
    PreconditionedLanczos(T = Float64; blockSize, tolerance, krylovDimension,
                          maxIterations, innerTolerance, preconditioner,
                          smallDiagonal, pointwise, signCounts,
                          singularTolerance, smallPivot)

Preconditioned block Lanczos with shift updates (after Morgan and Scott
1993), through `applyA!` only (developer notes §7). For a shift σ and a
positive definite preconditioner M_σ, block Lanczos with full
reorthogonalization runs on the Hermitian operator

    N_σ = M_σ^(−1/2) (A − σ) M_σ^(−1/2);

its lowest Ritz vector x̃ gives x = M_σ^(−1/2) x̃, the shift moves to the
Rayleigh quotient of A at x, and Lanczos restarts from the lowest Ritz
vectors. Why this is reliable:

- By Sylvester's law of inertia N_σ has exactly as many negative eigenvalues
  as A − σ, and the same null vectors (mapped by M_σ^(1/2)), for any M_σ ≻ 0:
  the preconditioner changes the speed, never the answer.
- The restart block contains the previous x, whose Rayleigh quotient is σ, so
  the shifts decrease monotonically from above λ_min, and a shift stops
  decreasing only where N_σ has no negative eigenvalue: at λ_min. Near it the
  update is like Rayleigh quotient iteration, quadratic.
- Convergence is confirmed by an inertia test: a run at σ − resolvable
  (resolvable the tolerance, or 100ε‖A‖ if that is larger, the rounding of a
  Rayleigh quotient from products) from the current vector and fresh random
  directions, carried to invariance, that finds no negative eigenvalue of N.
  By Sylvester's law no eigenvalue of A then lies below σ − resolvable. A run
  that finds no decrease at all (possible only through rounding) is confirmed
  the same way rather than restarted; if the confirmed fixed point still
  misses the residual tolerance, the status is `:stagnated`: λ_min as far as
  products with A resolve it, the tolerance out of reach.
- The test rounds as the run's Ritz values do, at 100ε‖N‖, which is
  100ε‖N‖‖M_σ‖ for A − σ: the lower end of the bracket is σ less the
  larger of that and resolvable. For M_σ of unit range it is the products'
  rounding and resolvable holds it; an entry of M_σ at its floor under a
  factored part that is not small there makes ‖N‖ ≈ 1/smallDiagonal, and
  the lower end then lies far below what the eigenpair resolves
  (`SplitLanczos`, whose bound comes from products with A alone, is tight
  there). A lower end that the returned λ refutes is not reported: −Inf.
- The returned λ is the Rayleigh quotient of the returned vector, from a
  product with A, and the residual is measured against it; the shifts steer
  the iteration but are not reported, as they round at ε‖A‖. The returned
  vector is the one confirmed, or the confirming run's lowest Ritz vector
  where its quotient is as low, to resolvable: at that shift the run's
  vector minimizes the quotient of the pencil (A − σ, M_σ), not of A.
- The sign of λ_min where products cannot resolve it: the bracket (the
  confirming shift, λ) is resolved to about 100ε‖A‖, which says nothing about
  the sign when d_max ≪ ‖A‖ and λ_min is of the order of d_max. Where the
  bracket meets the window ±singularTolerance·d_max, its upper end λ to
  within that rounding, the direct method's structured counts decide
  (`InertiaCount`'s, developer notes §6): no eigenvalue below +window
  raises the bracket's lower end to it, one below −window lowers its upper
  end there, and otherwise the bracket closes on the window;
  `negativeCount` and `coreRank` then come from those counts.
  An end the products gave that contradicts a count (λ below a certified
  lower end, or with no eigenvalue below it: it is right to its product's
  rounding only) gives way to a bound the counts certify: −window where
  they found an eigenvalue below it, and otherwise the direct methods'
  bound from the structure. Both ends then hold λ_min to the window, and λ
  can lie outside the bracket by that rounding.

The structure enters through the preconditioner. With `:diagonal`,
M_σ = |D − σ|, so N_σ = sign(D − σ) + (rank r) has at most 2r + 2 distinct
eigenvalues and each run terminates in at most 2r + 2 steps for any shift;
entries with |dᵢ − σ| below smallDiagonal·d_max are raised to that floor,
each adding at most one eigenvalue. With couplings, M_σ^(−1/2) becomes
F_σ = T⁻ᴴ max(|D_T|, floor)^(−1/2) from the factorization of P − σ at each
shift, N_σ = F_σᴴ(A − σ)F_σ is still sign(D_T) + (rank r), and x = F_σx̃.
With `:none`, M = I: restarted block Lanczos on A itself.

Defaults (ε = `eps(real(T))`):

- `blockSize = 2`: columns per block; restarts keep this many Ritz vectors.
- `tolerance = ε^(2/3)`: the target for ‖Aw − λw‖/‖A‖, checked against a
  fresh product before convergence is declared.
- `krylovDimension = 40`: the largest basis before a restart; the basis and
  its image under N are stored, 2·n·krylovDimension numbers.
- `maxIterations = 200`: shift updates (outer iterations).
- `innerTolerance = 1e-2`: a run ends, and the shift moves, once the lowest
  Ritz pair of N_σ has ‖N x̃ − θ x̃‖ ≤ innerTolerance·|θ|.
- `preconditioner = :diagonal`, or `:none`.
- `smallDiagonal = √ε`: the floor of |dᵢ − σ|, relative to d_max (to ‖A‖ for
  a zero diagonal).
- `pointwise = PointwiseFactorization()`: with couplings, how P − σ is
  factored.
- `signCounts = true`: decide the sign by structured counts where the bracket
  meets the window, its upper end to within 100ε‖A‖, the rounding of a
  quotient from products, and certify both of its ends to the window there
  (not with rule parts, nor without a diagonal, where the counts would be
  dense).
- `singularTolerance = 100ε`: the window ±singularTolerance·d_max, as for
  `InertiaCount`.
- `smallPivot = 0`: the small set's pivot test of those counts, as in
  `DirectSolve`.

On a quadratic held to equalities ([`Equalities`](@ref), or the complement
of a wall's span) the check runs on the restricted quadratic, with the
congruence held to the equalities' directions: the scaled span is taken
off before and after each product and given the value 1, a congruence of
the same operator on the directions, in which neither the span nor its
value σ enters (developer notes §7, "Lanczos's congruence held"). Where
the scaled columns are dependent to rounding the run goes without a
congruence, and `details.preconditioner` is `:refused`. The equalities
must be independent, as for the direct methods.
"""
PreconditionedLanczos(T::Type{<:Number} = Float64; blockSize = 2,
                      tolerance = eps(real(T))^(2 / 3), krylovDimension = 40,
                      maxIterations = 200, innerTolerance = 1e-2,
                      preconditioner = :diagonal,
                      smallDiagonal = sqrt(eps(real(T))),
                      pointwise = PointwiseFactorization(),
                      signCounts = true,
                      singularTolerance = 100 * eps(real(T)),
                      smallPivot = 0.0)::PreconditionedLanczos =
    PreconditionedLanczos(blockSize, tolerance, krylovDimension,
                          maxIterations, innerTolerance, preconditioner,
                          smallDiagonal, pointwise, signCounts,
                          singularTolerance, smallPivot)

"""
    InertiaCount(T = Float64; above, singularTolerance, smallDiagonal,
                 smallPivot, coreTolerance, pointwise, ruleSchurLimit,
                 merged, amplification, raisedRows, denseFirst, denseRows,
                 heldTerms, heldEntries)

The definite check by inertia counts alone: the classification that
[`DirectSolve`](@ref) makes for its status, without the solve, and the
cheaper check when no wall direction is needed (developer notes §6). It
counts the eigenvalues of A below +singularTolerance·d_max and, when there
are some, below −singularTolerance·d_max (d_max as for `DirectSolve`), each
count from the bordered system at its shift, plus a factorization of the
pointwise part where it has components larger than pairs. The
[`EigenResult`](@ref) has no eigenpair (λ and w are `nothing`, the residual
`NaN`, and [`definiteCheck!`](@ref) leaves its vector untouched); its status
is

- `:definite`: no eigenvalue below +singularTolerance·d_max (one count), so
  A ≻ 0, certified;
- `:notConcave`: some below −singularTolerance·d_max, `negativeCount` of them,
  so A has a negative eigenvalue, certified;
- `:singular`: some below +singularTolerance·d_max, none below
  −singularTolerance·d_max: the sign of λ_min is not resolved at the
  tolerance (A = 0 counts here too); or a count that would decide is not
  certified (developer notes §6, "Certified counts"), and the bracket's end
  it would have set is ±Inf, `negativeCount` `nothing`;

and its bracket says the same in numbers. With `above`, a number (0 by
default), `:definite` says more, that λ_min ≥ `above`: the first count is
below `above` where that exceeds +singularTolerance·d_max, and an eigenvalue
between the two makes the status `:singular`. One count then certifies a
bound on λ_min that another check gave, in another precision for instance
(the manual's "The program's own matrix", §6.4).

Defaults, with ε = `eps(real(T))`: `singularTolerance = 100ε`,
`smallDiagonal = √ε`, `smallPivot = 0`, `coreTolerance = 100ε` and
`ruleSchurLimit = 2048`, as in `DirectSolve` and [`DirectEigen`](@ref), and
`pointwise = PointwiseFactorization()`.

With `merged = true` the counts are the merged solve's
([`DirectSolve`](@ref)'s `merged`; developer notes §6, "The merged solve",
*The counts*): of the quadratic as given, from the factor of its columns
and the small systems of a point, with the same two shifts, statuses and
bracket. A Lagrangian's slot that a merged method solved is checked from
the `setup` of that solve where it serves, with no pass over the rows
within the window, so that the check costs nothing beside the solve
([`definiteCheck!`](@ref)); without one the point is made for the check,
with `amplification` (16) and the merged solve's limits (`raisedRows`,
`denseFirst`, `denseRows`, `heldTerms`, `heldEntries`) as `DirectSolve`'s,
and a setup serves only a check of the same. What these counts do not
decide goes to the bordered systems, with their result: rule parts, a
block plan's chunks (the caller's, or the package's own with a border,
as for the solve), an element type beyond Float32, Float64 and their
complex types, what the merged solve declines, and a verdict that a count
which is not certified would leave open.
"""
InertiaCount(T::Type{<:Number} = Float64; above = 0.0,
             singularTolerance = 100 * eps(real(T)),
             smallDiagonal = sqrt(eps(real(T))),
             coreTolerance = 100 * eps(real(T)),
             pointwise = PointwiseFactorization(),
             ruleSchurLimit = _RULE_SCHUR_LIMIT,
             smallPivot = 0.0, merged = false,
             amplification = 16, raisedRows = _GUARD_LIMITS.raised,
             denseFirst = _DENSE_FIRST, denseRows = _DENSE_ROWS,
             heldTerms = _HELD_LIMITS.terms,
             heldEntries = _HELD_LIMITS.entries)::InertiaCount =
    InertiaCount(singularTolerance, smallDiagonal, coreTolerance, pointwise,
                 ruleSchurLimit, smallPivot, above, merged, amplification,
                 raisedRows, denseFirst, denseRows, heldTerms, heldEntries)

"""
    withFields(method; changes...)

The method of a solve or of a definite check with the named options
replaced and every other one as it is:
`withFields(ConjugateGradient(); tolerance = 1e-6)`. The options are the
method's fields, and the new values are checked as its constructor checks
them; a name that is none of them is an `ArgumentError`. For a caller that
changes one option of a method it was given, whatever options the method
has.
"""
function withFields(method::Union{SolveMethod, EigenMethod};
                    changes...)::Union{SolveMethod, EigenMethod}
    M = typeof(method)
    unknown = setdiff(keys(changes), fieldnames(M))
    isempty(unknown) || throw(ArgumentError(
        "$(nameof(M)) has no option $(join(unknown, ", ")); its options " *
        "are $(join(fieldnames(M), ", "))"))
    # By the type's own constructor, without its parameters: they follow
    # the new fields (a method that holds another method, or an array).
    build = Base.typename(M).wrapper
    return build((get(changes, name, getfield(method, name))
                  for name in fieldnames(M))...)
end

# The result of a method without counts of its own beyond its fields: the
# details empty.
EigenResult(λ, w, residual::Real, status::Symbol, iterations::Integer,
            products::Integer, negativeCount, factorizationError::Real,
            coreRank, bracket::Tuple)::EigenResult =
    EigenResult(λ, w, residual, status, iterations, products, negativeCount,
                factorizationError, coreRank, bracket, NamedTuple())

# The results of methods that formed no bordered system again (`reformations`
# 0): the iterative methods', and the direct ones' copied without it.
EigenResult(λ, w, residual::Real, status::Symbol, iterations::Integer,
            products::Integer, negativeCount, factorizationError::Real,
            coreRank, bracket::Tuple, details::NamedTuple)::EigenResult =
    EigenResult(λ, w, residual, status, iterations, products, negativeCount,
                factorizationError, coreRank, bracket, details, 0)
SolveResult(x, status::Symbol, residual::Real, iterations::Integer,
            products::Integer, direction, negativeCount,
            factorizationError::Real, coreRank,
            equalityError::Real)::SolveResult =
    SolveResult(x, status, residual, iterations, products, direction,
                negativeCount, factorizationError, coreRank, equalityError, 0)

# The result of a solve that reports nothing beside its fields: the details
# empty.
SolveResult(x, status::Symbol, residual::Real, iterations::Integer,
            products::Integer, direction, negativeCount,
            factorizationError::Real, coreRank, equalityError::Real,
            reformations::Integer)::SolveResult =
    SolveResult(x, status, residual, iterations, products, direction,
                negativeCount, factorizationError, coreRank, equalityError,
                reformations, NamedTuple())

function Base.show(io::IO, result::SolveResult)::Nothing
    print(io, "SolveResult(status = :", result.status, ", residual = ",
          result.residual, ", iterations = ", result.iterations,
          ", products = ", result.products)
    result.negativeCount === nothing ||
        print(io, ", negativeCount = ", result.negativeCount)
    result.direction === nothing || print(io, ", direction found")
    iszero(result.factorizationError) ||
        print(io, ", factorizationError = ", result.factorizationError)
    result.coreRank === nothing || print(io, ", coreRank = ", result.coreRank)
    iszero(result.equalityError) ||
        print(io, ", equalityError = ", result.equalityError)
    print(io, ")")
end

function Base.show(io::IO, result::EigenResult)::Nothing
    if result.λ === nothing                # InertiaCount: counts, no eigenpair
        print(io, "EigenResult(status = :", result.status,
              ", negativeCount = ", result.negativeCount, ", bracket = ",
              result.bracket, ", counts = ", result.iterations)
        iszero(result.factorizationError) ||
            print(io, ", factorizationError = ", result.factorizationError)
        print(io, ")")
        return nothing
    end
    print(io, "EigenResult(λ = ", result.λ, ", status = :", result.status,
          ", residual = ", result.residual, ", iterations = ",
          result.iterations, ", products = ", result.products)
    result.negativeCount === nothing ||
        print(io, ", negativeCount = ", result.negativeCount)
    iszero(result.factorizationError) ||
        print(io, ", factorizationError = ", result.factorizationError)
    isempty(result.details) || print(io, ", details = ", result.details)
    print(io, ")")
end

# The method with `statusCounts = false` and every other option as it is
# (field by field, so that an option added to DirectSolve is kept too).
_withoutStatusCounts(method::DirectSolve)::DirectSolve =
    _withFields(method; statusCounts = false)

# The method by the bordered systems alone, for what the merged solve has
# declined: with `merged = false` and every other option as it is.
_withoutMerged(method::DirectSolve)::DirectSolve =
    method.merged ? _withFields(method; merged = false) : method
_withoutMerged(method::InertiaCount)::InertiaCount =
    method.merged ? _withFields(method; merged = false) : method
_withoutMerged(method::DirectEigen)::DirectEigen =
    method.merged ? _withFields(method; merged = false) : method
_withoutMerged(method::EigenMethod)::EigenMethod = method

# Conjugate gradients without the columns' complement, for what that form
# has declined: with `complement = false` and every other option as it is.
_withoutComplement(method::ConjugateGradient)::ConjugateGradient =
    method.complement ? _withFields(method; complement = false) : method
