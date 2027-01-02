[Quadratics manual](../manual.md) · previous: [7. Rule parts](7-ruleParts.md) · next: [9. Index of public names](9-publicNames.md)

## 8. Errors

| exception | when | what to do |
|---|---|---|
| `DimensionMismatch` | an argument's size does not match the quadratic (`x` of length $n$, `Y` with $n$ rows), or a placed block's size its target's | check the layout (`blockRange`) |
| `ArgumentError` | an invalid option or argument: negative tolerances, outputs that alias inputs, a support beyond the blocks, an inactive multiplier that is not zero, too many wall sources, a non-finite quadratic in the direct methods | the message names it |
| `RuleUndefinedError` | an operation on a quadratic with a `:rule` label but no rule term for it (§4.3) | give the rule as `rules = RuleTerm(…)`, or couple other blocks to its ports |
| `RuleCouplingError` | the parts of a quadratic with rule parts do not compose for `DirectSolve`, `DirectEigen`, `InertiaCount` and the Davidson methods (`CertifiedDavidson` through its search; §7.2, §7.3) | change the couplings, or use `ConjugateGradient`, `PreconditionedLanczos` or `SplitLanczos` |
| `RuleUnsupportedError` | a method needs what a rule does not provide: counts without a factorization, `traceInner` with rules (§7.2, §7.3) | the message names the route that works |
| `StaleEvalSlotError` | an operation on an evaluation slot before the stage it needs (§6.3) | `assemble!` and `solve!` the slot |
| `SingularException`, `PosDefException` | `solveLU` on an exactly singular matrix, `solveTriangular` on a triangle with a zero on its diagonal, `choleskySolve` on a matrix that is not positive definite (§3.5) | |
| `ErrorException` | faer's bridge failed: its library is not built (with faer selected), a routine panicked, or the Hermitian eigensolver or the singular value decomposition did not converge | the message says which; `Pkg.build("Quadratics")` builds the library, and `setCPUBackend!(LapackBackend())` runs the same routines through LAPACK |

```julia
try Quad.evaluate(q, ones(4)) catch err; err isa DimensionMismatch end   # true
```

[Quadratics manual](../manual.md) · previous: [7. Rule parts](7-ruleParts.md) · next: [9. Index of public names](9-publicNames.md)
