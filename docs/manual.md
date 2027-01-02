# Quadratics manual

Quadratics builds the quadratics of quadratically constrained programs (QCQPs) with their structure kept apart, solves with them and checks their definiteness with certificates, and assembles their Lagrangians, whose duals it evaluates with the certificates of the dual.
This manual is the user's guide: how to install and call the package, then every public name, most with an example, and the points where users tend to trip (marked **!**).
The design, its reasons and its measurements are in the developer notes (`docs/developer-notes.md`), cited as "developer notes §n"; every public name also has a docstring (`?Quad.solve` at the REPL), which lists all its options.

Every example runs as written, in order through the whole manual, after

```julia
import Quadratics as Quad
using LinearAlgebra
```

and the value in a comment is what the line returns (`test/test_manual.jl` runs every example; the values are checked when the manual changes).

## Contents

- [1. Getting started](manual/1-gettingStarted.md)
  - [1.1 Installing](manual/1-gettingStarted.md#11-installing)
  - [1.2 Conventions](manual/1-gettingStarted.md#12-conventions)
  - [1.3 The big picture](manual/1-gettingStarted.md#13-the-big-picture)
  - [1.4 Pitfalls at a glance](manual/1-gettingStarted.md#14-pitfalls-at-a-glance)
- [2. Quadratics](manual/2-quadratics.md)
  - [2.1 Building a quadratic: `Quadratic`, `LowRank`, `OffsetDiagonal`, `ComplexQuadratic`](manual/2-quadratics.md#21-building-a-quadratic-quadratic-lowrank-offsetdiagonal-complexquadratic)
  - [2.2 Completed squares: `constantTerm`, `linearTerm`](manual/2-quadratics.md#22-completed-squares-constantterm-linearterm)
  - [2.3 Evaluation: `evaluate`, `pair`](manual/2-quadratics.md#23-evaluation-evaluate-pair)
  - [2.4 The homogeneous form: `lift`, `hPair`, `hMul`, `traceInner`](manual/2-quadratics.md#24-the-homogeneous-form-lift-hpair-hmul-traceinner)
  - [2.5 The operator: `applyA`, `normBound`, `spectrumBounds`, `hasNormBound`](manual/2-quadratics.md#25-the-operator-applya-normbound-spectrumbounds-hasnormbound)
  - [2.6 Combining: `weightedSum`, `scale`](manual/2-quadratics.md#26-combining-weightedsum-scale)
  - [2.7 Devices: `adapt`](manual/2-quadratics.md#27-devices-adapt)
  - [2.8 Equalities: `Equalities`, `equalityErrors`, `ontoEqualities!`](manual/2-quadratics.md#28-equalities-equalities-equalityerrors-ontoequalities)
- [3. Solves and definiteness checks](manual/3-solves.md)
  - [3.1 `solve`: the stationary point and the fields](manual/3-solves.md#31-solve-the-stationary-point-and-the-fields)
  - [3.2 Reading a `SolveResult`: the statuses](manual/3-solves.md#32-reading-a-solveresult-the-statuses)
  - [3.3 `definiteCheck`: the minimum eigenvalue](manual/3-solves.md#33-definitecheck-the-minimum-eigenvalue)
  - [3.4 Choosing a method](manual/3-solves.md#34-choosing-a-method)
  - [3.5 The linear algebra underneath](manual/3-solves.md#35-the-linear-algebra-underneath)
- [4. Blocks, couplings and placement](manual/4-blocks.md)
  - [4.1 Blocks and factor groups on blocks](manual/4-blocks.md#41-blocks-and-factor-groups-on-blocks)
  - [4.2 Pointwise couplings](manual/4-blocks.md#42-pointwise-couplings)
  - [4.3 Rule labels](manual/4-blocks.md#43-rule-labels)
  - [4.4 Placement: `place`, `weightedSum` into a container, `embed`, `retract`](manual/4-blocks.md#44-placement-place-weightedsum-into-a-container-embed-retract)
  - [4.5 Block plans: `blockPlan`, `BlockPlan`](manual/4-blocks.md#45-block-plans-blockplan-blockplan)
  - [4.6 Mixed real and complex quadratics: `fields`, `realified`, `coordinates`](manual/4-blocks.md#46-mixed-real-and-complex-quadratics-fields-realified-coordinates)
- [5. What a dual step needs](manual/5-dualStep.md)
  - [5.1 Workspaces](manual/5-dualStep.md#51-workspaces)
  - [5.2 In-place and combined solves: `solve!`, `definiteCheck!`](manual/5-dualStep.md#52-in-place-and-combined-solves-solve-definitecheck)
  - [5.3 Sum plans: `sumPlan`, `SumPlan`](manual/5-dualStep.md#53-sum-plans-sumplan-sumplan)
  - [5.4 Cheap checks: `statusCounts`, `InertiaCount`, `coreRank`, `bracket`](manual/5-dualStep.md#54-cheap-checks-statuscounts-inertiacount-corerank-bracket)
- [6. The Lagrangian](manual/6-lagrangian.md)
  - [6.1 Constraint families](manual/6-lagrangian.md#61-constraint-families)
  - [6.2 `Lagrangian` and its accessors](manual/6-lagrangian.md#62-lagrangian-and-its-accessors)
  - [6.3 Operations on an evaluation slot](manual/6-lagrangian.md#63-operations-on-an-evaluation-slot)
  - [6.4 Before reporting a dual value](manual/6-lagrangian.md#64-before-reporting-a-dual-value)
  - [6.5 Operations on shared state](manual/6-lagrangian.md#65-operations-on-shared-state)
  - [6.6 The barrier model](manual/6-lagrangian.md#66-the-barrier-model)
  - [6.7 A program held to equalities](manual/6-lagrangian.md#67-a-program-held-to-equalities)
  - [6.8 A structure of your own](manual/6-lagrangian.md#68-a-structure-of-your-own)
- [7. Rule parts](manual/7-ruleParts.md)
  - [7.1 Rules and their parameters](manual/7-ruleParts.md#71-rules-and-their-parameters)
  - [7.2 Rule terms in a quadratic](manual/7-ruleParts.md#72-rule-terms-in-a-quadratic)
  - [7.3 Solves and checks with rule parts](manual/7-ruleParts.md#73-solves-and-checks-with-rule-parts)
  - [7.4 Writing a rule: `checkRule`](manual/7-ruleParts.md#74-writing-a-rule-checkrule)
  - [7.5 Rules in a Lagrangian](manual/7-ruleParts.md#75-rules-in-a-lagrangian)
  - [7.6 Rules on mixed layouts: `ImproperParameter`, `hasImproperFactorization`](manual/7-ruleParts.md#76-rules-on-mixed-layouts-improperparameter-hasimproperfactorization)
- [8. Errors](manual/8-errors.md)
- [9. Index of public names](manual/9-publicNames.md)
