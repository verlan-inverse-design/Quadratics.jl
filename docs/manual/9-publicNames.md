[Quadratics manual](../manual.md) · previous: [8. Errors](8-errors.md)

## 9. Index of public names

| names | section |
|---|---|
| `Quadratic`, `ComplexQuadratic`, `LowRank`, `OffsetDiagonal` | §2.1 |
| `constantTerm`, `linearTerm` | §2.2 |
| `evaluate`, `pair` | §2.3 |
| `Lifted`, `lift`, `hPair`, `hMul`, `hMul!`, `liftedFactor`, `traceInner`, `homogeneousMatrix` | §2.4 |
| `applyA`, `applyA!`, `normBound`, `spectrumBounds`, `hasNormBound` | §2.5 |
| `weightedSum`, `weightedSum!`, `scale`, `scale!` | §2.6 |
| `adapt` | §2.7 |
| `Equalities`, `isEquality`, `equalityCount`, `equalityErrors`, `equalityProjector`, `ontoEqualities!`, `EqualityProjector` | §2.8 |
| `solve`, `SolveResult`, `SolveMethod`, `DirectSolve`, `ConjugateGradient`, `withFields` | §3.1, §3.2, §3.4 |
| `definiteCheck`, `EigenResult`, `EigenMethod`, `DirectEigen`, `PreconditionedLanczos`, `SplitLanczos`, `CarriedSplit`, `WallComplement`, `InertiaCount` | §3.3 |
| `LinearAlgebraBackend`, `FaerBackend`, `LapackBackend`, `DeviceBackend`, `JuliaBackend`, `linearAlgebraBackend`, `setCPUBackend!`, `cpuBackend`, `multiply`, `multiply!`, `innerProduct`, `solveLU`, `factorLU`, `solveTriangular`, `LUFactorization`, `choleskySolve`, `isPositiveDefinite`, `hermitianEigen`, `hermitianEigenvalues`, `hermitianInertia`, `hermitianPart`, `gramRange`, `hermitianPencil`, `singularDecomposition`, `singularValues`, `factorCholesky`, `columnQR`, `Twice64`, `extendedType` | §3.5 |
| `BlockLayout`, `blockCount`, `blockRange`, `blockView` | §4.1 |
| `isMixed`, `blockField`, `blockSize`, `realified`, `coordinates` | §4.6 |
| `PointwiseCoupling`, `PointwiseStructure`, `PointwiseFactorization` | §4.2 |
| `RuleUndefinedError` | §4.3, §8 |
| `place`, `PlacedQuadratic`, `embed`, `retract` | §4.4, §6.5 |
| `blockPlan`, `BlockPlan` | §4.5, §6.2 |
| `Workspace`, `workspaceArray` | §5.1 |
| `solve!`, `definiteCheck!` | §5.2 |
| `sumPlan`, `SumPlan` | §5.3 |
| `ConstraintFamily`, `DiagonalFamily`, `ProductFamily`, `PointwiseFamily`, `RuleFamily`, `LiftedFamily`, `DefinitionFamily`, `ScalarConstraint` | §6.1 |
| `Lagrangian`, `currentEvalSlot`, `quadratic`, `moments`, `multipliers`, `multiplierIndices`, `activeMultipliers`, `labels`, `definiteness`, `wallDirection`, `wallSources`, `wallCapacity`, `wallGrams` | §6.2 |
| `setMultipliers!`, `assemble!`, `certificates`, `DualCertificates`, `gradient!`, `errors!`, `crossPairings!`, `pairings!`, `hessianColumns!`, `solve!` for a slot's right-hand sides, `SolveSetup`, `wallSpan`, `holdsBasis`, `directionQuadratic!`, `underlyingQuadratic!`, `errorsAlong!`, `gradientNorms!`, `StaleEvalSlotError` | §6.3 |
| `updateRepresentative!`, `compress!`, `addWallSource!`, `removeWallSource!`, `growWalls!`, `setWallMagnitudes!`, `recombineWallSources!`, `accept!` | §6.5 |
| `BarrierOptions`, `BarrierModel`, `BarrierReport`, `setBarrier!`, `barrierModel`, `updateBarrier!`, `recentreWalls!`, `shrinkWalls!`, `barrierBudget`, `wallCoverage`, `consolidateWalls!`, `barrierReport`, `wallRitz` | §6.6 |
| `RulePart`, `OperatorRule`, `PortRule`, `RuleParameter`, `DiagonalParameter`, `PortParameter`, `applyRule!`, `applyOperator!`, `portCount`, `applyPort!`, `applyPortAdjoint!`, `ruleNormBound`, `operatorNormBound`, `portNormBound`, `operatorDiagonal`, `portDiagonal`, `portColumnNorms`, `rulePreconditioner`, `hasRuleFactorization`, `ruleFactorization`, `ruleInertia`, `perturbedPivots`, `backwardError`, `ruleWitnesses`, `parameterSize`, `absorbsPorts`, `absorb!`, `combineParameters!`, `parameterArrays`, `DenseRule`, `DensePortRule` | §7.1 |
| `RuleTerm`, `RuleCouplingError` | §7.2 |
| `TwoPathDavidson`, `ShiftInvertDavidson`, `CertifiedDavidson`, `RuleUnsupportedError` | §7.3 |
| `checkRule`, `RuleReport` | §7.4 |
| `ImproperParameter`, `hasImproperFactorization`, `hasImproperPreconditioner` | §7.6 |

[Quadratics manual](../manual.md) · previous: [8. Errors](8-errors.md)
