# A face of many walls: the sums' wall, the sources that hold it, the merge, and a count at a flat diagonal

**Status: measured, 2026-12-28.** Three questions of Sean's that day, after `experimental/eigenCore` had the sum of 257 ones solved in 9 s with a wide bracket of its checks and a larger wall model, against 147 s with the default bracket: "Why did the 257 result come in so fast? Something about the problem makes it easy?", "Dig in here, there is something important to understand", and "you've double-checked that the solutions really are converged?". And his reading of the first answer: "this is likely a result of my earlier thoughts on how the wall should work. For large photonics problems keeping the wall count small, e.g. via source merging, is critical for performance. It seems likely that subset sum problems are just inherently different in this regard: they need a large wall model."

What sections 2 to 5 found changed that reading, and the study went on at his direction through the same day (his words are in sections 6 to 8): the merge of wall sources, which as shipped never acts ("ah that isn't what I intended! it's a likely cause for major slow downs"); a source for a rank-up that is not the bare eigenvector ("the exact eigenvector + some noise followed by another inverse solve"); the rule that he has for now ("Something like the noise add this with eager packing (maybe relative 0.2) is probably about right", and then "I think each choice is (coarsely) settled"); and a count that was cubic in the rows ("Cubic scaling is a total no go"; of its remedy, "Elimination on the bordered system is a neat idea. It also fits with one of our general repository themes; feels like the right shape").

**What the same evening's runs took back** (after "coarsely settled"; findings 9 and 10, and the last part of section 6): the source stands and so does the relative measure, but the merge *before every source*, which halves the sums' model, breaks the programs of dependent families: one takes 24 times its steps, and three of its family's eighteen do not converge at a bound of 0.05. With the relative measure at the package's own trigger, a full model, they are as they ship, and the sums still converge, by the source.

Nothing under `src/`, `test/` or `docs/` is changed. The scripts are in the playground's `experiments/` on `claude/fan-out-study`, their records in `experiments/results/`; where a function of the playground's solve or of Quadratics is defined again, it is in the session, from the package's own text with a line or two replaced:

- `checkConverged.jl`: a solve's end recomputed in BigFloat from the instance's dense terms (section 1);
- `faceStationary.jl`: the closed form of section 2 checked densely, with no package at all;
- `checkFace.jl`: the wall at every check, every source and every row of the trace, beside the dense spectrum of A (section 3);
- `faceSources.jl`: the same solve from other starts (section 4); with the source that a refused check gives replaced by one spread over the face (section 5); with the merge's measure, bound and trigger, the noisy source, a solve's trace with its packs, and the programs of dependent families at other seeds and sizes (section 6); and with the count and the solve of a bordered system by its structure (section 7);
- `checkGrowth.jl` and `dearCheck.jl`: a check's cost at the start point by the size; one check of a solve under the profile; the bordered systems that a solve's checks build, and three counts of each beside an exact one (sections 5 and 7);
- `arrowCounts.jl`: the count and the solve by structure on matrices made for them, with no solve run (section 7).

**The larger model** is `--capacity=48` throughout (`WallPolicy(capacity = 48)`, Sean's advice for the larger sums). It is not a model of 48 sources: the policy's memory of 16 directions, less its reserve of two, caps the model at 14 sources at the start, and the capacity asked for raises the limit that a full model may grow to, by doubling, from 24 to 96 (14, 28, 56, 96). The model that the playground ships starts at 12 and may grow once, to 24.

Everything was run on `claude/restructure-stage3` at `7125d3e` with the playground's `claude/restructure-stage2` at `ecae646`, Julia 1.13.5, four Julia and four BLAS threads, the faer backend. The seconds are timings (one process on the machine) only where a table says so; from section 6 on most records were taken on the performance cores while another session's Julia processes ran on the efficiency cores, each record's sheet says whether, and where it does the seconds are upper estimates.

## The findings

1. **Every end that was audited is what its solve says.** Forty-five solves, among them the fast ones of 256, 257 and 513 variables and five under the noisy source of finding 9, recomputed in BigFloat from the instances' dense terms: A is positive definite at the multipliers (a Cholesky factor), λ_min is the one the solve's check brackets, the certified dual is above the exact one by 10⁻²² (the sums) or 10⁻¹² (cut32), the kept moment's exact residual is at most 7.8 × 10⁻¹¹, and the exact gap is within the 10⁻⁷ s asked. The sums' optimum is 0 and each of their certified duals is within 10⁻⁷ s of it. The lifted programs have no dense instance and are not audited. No end of a solve with the merge before every source was audited. *Section 1.*
2. **The sum's wall is n walls, one a multiplier, and its optimum is where they all meet.** A = 11ᵀ + Diag(λ̄); the dual is Σλ̄ᵢ/4; a wall's direction sits on one coordinate; at λ̄ = 0, the optimum, n − 1 eigenvalues of A are zero together. *Section 2.*
3. **Sources on single coordinates cannot hold that face short of n − √n of them; two spread ones can.** With K sources on single coordinates the penalized dual has no stationary point inside the wall unless n − K < √K: 242 of 257. With two sources that have an entry on every coordinate it has one. A closed form, checked densely at 20, 21, 81 and 257 variables, where the threshold is the predicted K at each. *Section 2.*
4. **A refused check gives the solve a single-coordinate source every time**: the lowest eigenvector of the trial, exactly, under either bracket. In the solve of sum257 with the default bracket 40 of the first stage's 46 sources are of that kind, the count of multipliers that the barrier holds by less than a fifth stays near 200 of 257 through 34 of them, and the stage takes 61 passes. *Section 3.*
5. **The 9 s against 147 s was the path and not the bracket.** In the solve with the wide bracket the second and third sources are the cap's Ritz vectors, spread over nine and ten coordinates; each alone holds some hundred multipliers, and the first stage ends after 16 passes with 14 sources. Which kind of source a blocked step gives depends on whether the cap fell short of the wall there; the same sum from other starts takes 3.7 s to more than eight minutes under either bracket. *Sections 3 and 4.*
6. **With a spread source in the refused check's place the sums converge at the shipped capacity, and four sources are enough**: 256 to 2049 variables in 13 to 17 outer passes and 70 to 86 steps; with the model limited to four, sum257 in 1.57 to 1.70 s from six starts. As they ship, sum256 and sum257 do not converge. The limit is a probe and not a rule: lifted5 fails with it. *Section 5.*
7. **As shipped nothing is ever packed, and that was not the intent.** The merge's test is an absolute bound, 10⁻⁶ on what superposing two sources moves the point errors by, where the pairings on offer are 2.3 × 10⁻⁴ to 91; and it is tried only where a source finds the model full. Sean: "ah that isn't what I intended! it's a likely cause for major slow downs". *Section 6.*
8. **With the measure relative to the fields' own pairings and the merge tried before every source, every one of the eight cases converges at every bound from 0.03 to 0.3**, and ends with 3 to 15 walls. That alone is slow on the larger sums (349 to 527 steps at 257 variables), since a merged model still meets a wall for every second or third coordinate. At 0.5 lifted5 stalls. *Section 6.*
9. **What makes the sums converge is the source: at a refused check, the check's vector with noise, after one more inverse solve** (Sean's proposal). With noise of the vector's own norm and nothing else changed, the eight cases converge at the shipped capacity, the six sums in 87 to 104 steps with 12 to 16 walls, where sum256 and sum257 as shipped do not. With the merge's measure made relative as well (0.2, tried where the package tries it, at a full model) they end with 8 to 14 walls; the sums of 513 to 2 049 variables take 78 to 118 steps and 5.2 to 20 s; and the eighteen programs of the dependent family are as they ship (1 894 steps for 1 900). Of seven further programs five are as shipped or within two steps; knap12 takes 82 steps for 77, the rule replacing one of its three sources, and lifted8, whose model stays full, 192 for 175, by two packs made at a full model (at a bound of 0.15 neither is made and it is as shipped). From six starts each sum256 and sum257 converge twelve times of twelve, in 83 to 107 steps and 2.5 to 4.2 s, and five ends of solves under that rule, recomputed in BigFloat, are what the solves say. More noise is better on the sums: with the merge before every source at 0.2 they take 1 049 steps together with 0.3 of the vector's norm, 660 with 1, 555 with 3 and 583 with the noise alone. *Section 6.*
10. **The merge before every source, at a relative bound near 0.2, halves the sums' model, and it is not safe on programs that need their sources apart.** On the sums it ends with 5 to 8 walls for 8 to 14 (4 to 7 for 12 to 14 at 513 to 2 049 variables, 125 ms a step for 237 at 2 049), and converges from six starts twenty-four times of twenty-four. At 513 to 2049 variables it converges from the one start tried in 82 to 208 steps, the sum of 2049 in 13 s with the counts of finding 11 and noise 1. But `joint`, a program of dependent families that ends with 11 walls in twelve variables, takes **3 291 steps for 136**; of the eighteen programs of its family, which all converge as shipped, three do not converge at a bound of 0.05, five at 0.1 and three at 0.2; with a pack's move of the gap term bounded, two do not at 0.2, and at 24 variables one of eight does not. The compaction is not the cause (with nothing allowed to pack the family is as shipped); the packs are: a late pack moves the gap term, and the dual's value with it, by 74 to 5 300 times the barrier's energy, a pack is one rigid column where such a program needs two, and the feasibility phase fails on a packed model. A bound on the first of these, which the package has in another scale, and the package's own sign of a wrong pack were tried as guards: neither is enough. Level two of 6 to 8 pays 3 to 19% more steps, lifted5 18 of 128, `own` 29 of 115. *Section 6.*
11. **One check of such a solve was cubic in the rows, and its counts were not certain.** At the first trial after the first source every multiplier of the family has one value, all n rows are in the bordered system's small set, and the system is an arrow that is allocated and factored dense: 37 s of a solve's 47 at 2049 variables, its dense counts certified in 6 of 407. **Eliminating the small set through its diagonal, with the rounding carried into the certificate, gives the exact count in all 407, certain in all, in time linear in the rows**; in the solve's place the sum of 2049 takes 10 to 13 s for 40 to 42. Sean: "Elimination on the bordered system is a neat idea. It also fits with one of our general repository themes; feels like the right shape". *Section 7.*
12. **So the sums do not need a large wall model. They need sources that are not single walls; a merge that acts then keeps their model at half the size.** Of the three choices that Sean called coarsely settled, the measurements bear out the source and the relative measure; the merge before every source they bear out on the sums only, and as the package's pack is built it breaks the dependent programs. What a merge would need to be tried that early is in "What is open"; nothing of it was built. What was not looked at: any photonic program; and what in the rule is this study's choice and not Sean's (the measure's normalization, the noise's size). *Section 8.*

## 1. Whether the ends are converged

`solveDual!` ends `:converged` on three numbers of its own: the best certified dual D, which bounds the optimum from above only where A is positive definite at its multipliers; the primal value P of the moment it keeps, xxᵀ + YYᵀ, which bounds it from below only where that moment meets the constraints; and the largest error of the constraints at that moment. It asks D − P ≤ ε_gap s (10⁻⁷ of the scale s, which is |D| floored at 10⁻³ of the start's dual: for a sum, whose optimum is 0, an absolute 7 × 10⁻⁹ at 257 variables, where the terms that D sums are of the order 10⁴) and the error at most ε_feas = 10⁻¹⁰.

`checkConverged.jl` computes each of them again in BigFloat of 256 bits from the instance's dense terms (`FullDual`: A₀, b₀, c₀ and each constraint's U, S, b, c as the instance was written, not as Quadratics holds them) at the multipliers that the solve's generators imply, their sums exact, and at the factor [x Y] that the solve returns:

- A positive definite, by a Cholesky factor in BigFloat; λ_min between the largest shift σ tried at which A − σI still has a factor and a Rayleigh quotient (inverse iteration at those shifts);
- the dual c + bᵀA⁻¹b by that factor, at the best certified dual's point and at the end point;
- the moment's errors (`exactErrors`) and its value from the objective's dense terms;
- the optimum where it is known apart from any solve: 0 for a sum, and for the class instance the BigFloat path's (`bigReference`);
- and, so that the instance audited is the program solved, the difference between A of the dense terms and the matrix of the solve's own quadratic at the end point.

| solve | wall model | bracket |  | walls at the end | λ_min of A, exactly (over the largest eigenvalue) | the certified dual less the exact one | the exact dual above the optimum, over s | the exact gap D − P, over s (10⁻⁷ asked) | the moment's exact value below the optimum, over s | the moment's exact residual (10⁻¹⁰ asked) | as the solve says |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sum21 | as shipped | 4 ε | as it is | 12 | 2.67 × 10⁻¹¹ (1.3 × 10⁻¹²) | 2.9 × 10⁻²³ | 8.8 × 10⁻⁸ | 8.8 × 10⁻⁸ | 1.1 × 10⁻²⁰ | 1.1 × 10⁻¹⁶ | yes |
| sum81 | as shipped | 4 ε | as it is | 24 | 1.14 × 10⁻¹¹ (1.4 × 10⁻¹³) | 3.9 × 10⁻²³ | 8.1 × 10⁻⁸ | 8.1 × 10⁻⁸ | 2.3 × 10⁻²¹ | 1.6 × 10⁻¹⁶ | yes |
| sum128 | as shipped | 4 ε | as it is | 13 | 1.46 × 10⁻¹¹ (1.1 × 10⁻¹³) | 5.1 × 10⁻²³ | 6.8 × 10⁻⁸ | 6.8 × 10⁻⁸ | 3.8 × 10⁻¹¹ | 1.8 × 10⁻¹¹ | yes |
| sum129 | as shipped | 4 ε | as it is | 20 | 7.87 × 10⁻¹² (6.1 × 10⁻¹⁴) | 5.2 × 10⁻²³ | 6.8 × 10⁻⁸ | 6.8 × 10⁻⁸ | 5.8 × 10⁻²² | 2.7 × 10⁻¹⁶ | yes |
| cut32 | as shipped | 4 ε | as it is | 6 | 2.64 × 10⁻⁸ (5.4 × 10⁻⁹) | 1.1 × 10⁻¹² | 1.8 × 10⁻⁸ | 2.0 × 10⁻⁸ | 2.0 × 10⁻⁹ | 8.8 × 10⁻¹⁴ | yes |
| lifted5 | as shipped | 4 ε | as it is | 7 | not audited (no dense instance) | – | – | 2.6 × 10⁻⁸ | – | 9.3 × 10⁻¹¹ (the solve's) | – |
| sum21 | as shipped | scheduled | as it is | 12 | 3.79 × 10⁻¹¹ (1.8 × 10⁻¹²) | 2.8 × 10⁻²³ | 8.1 × 10⁻⁸ | 8.1 × 10⁻⁸ | 4.7 × 10⁻²¹ | 1.6 × 10⁻¹⁶ | yes |
| sum81 | as shipped | scheduled | as it is | 24 | 1.39 × 10⁻¹¹ (1.7 × 10⁻¹³) | 4.4 × 10⁻²³ | 9.0 × 10⁻⁸ | 9.0 × 10⁻⁸ | 1.7 × 10⁻²¹ | 2.4 × 10⁻¹⁶ | yes |
| sum128 | as shipped | scheduled | as it is | 21 | 7.31 × 10⁻¹² (5.7 × 10⁻¹⁴) | 5.1 × 10⁻²³ | 6.9 × 10⁻⁸ | 6.9 × 10⁻⁸ | 4.9 × 10⁻²² | 2.3 × 10⁻¹⁶ | yes |
| sum129 | as shipped | scheduled | as it is | 13 | 1.83 × 10⁻¹¹ (1.4 × 10⁻¹³) | 6.5 × 10⁻²³ | 8.7 × 10⁻⁸ | 8.7 × 10⁻⁸ | 7.0 × 10⁻¹⁵ | 8.2 × 10⁻¹⁵ | yes |
| cut32 | as shipped | scheduled | as it is | 6 | 2.64 × 10⁻⁸ (5.4 × 10⁻⁹) | 1.0 × 10⁻¹² | 1.8 × 10⁻⁸ | 2.0 × 10⁻⁸ | 2.0 × 10⁻⁹ | 8.8 × 10⁻¹⁴ | yes |
| lifted5 | as shipped | scheduled | as it is | 6 | not audited (no dense instance) | – | – | 2.7 × 10⁻⁸ | – | 4.5 × 10⁻¹⁶ (the solve's) | – |
| sum21 | as shipped | scheduled | no decomposition in a count | 12 | 3.79 × 10⁻¹¹ (1.8 × 10⁻¹²) | 2.8 × 10⁻²³ | 8.1 × 10⁻⁸ | 8.1 × 10⁻⁸ | 4.7 × 10⁻²¹ | 1.6 × 10⁻¹⁶ | yes |
| sum81 | as shipped | scheduled | no decomposition in a count | 24 | 1.39 × 10⁻¹¹ (1.7 × 10⁻¹³) | 4.2 × 10⁻²³ | 9.0 × 10⁻⁸ | 9.0 × 10⁻⁸ | 1.7 × 10⁻²¹ | 2.1 × 10⁻¹⁶ | yes |
| sum128 | as shipped | scheduled | no decomposition in a count | 21 | 7.31 × 10⁻¹² (5.7 × 10⁻¹⁴) | 5.1 × 10⁻²³ | 6.9 × 10⁻⁸ | 6.9 × 10⁻⁸ | 4.9 × 10⁻²² | 2.3 × 10⁻¹⁶ | yes |
| sum129 | as shipped | scheduled | no decomposition in a count | 13 | 1.83 × 10⁻¹¹ (1.4 × 10⁻¹³) | 6.5 × 10⁻²³ | 8.7 × 10⁻⁸ | 8.7 × 10⁻⁸ | 7.0 × 10⁻¹⁵ | 8.2 × 10⁻¹⁵ | yes |
| cut32 | as shipped | scheduled | no decomposition in a count | 6 | 2.64 × 10⁻⁸ (5.4 × 10⁻⁹) | 1.0 × 10⁻¹² | 1.8 × 10⁻⁸ | 2.0 × 10⁻⁸ | 2.0 × 10⁻⁹ | 8.8 × 10⁻¹⁴ | yes |
| lifted5 | as shipped | scheduled | no decomposition in a count | 6 | not audited (no dense instance) | – | – | 2.7 × 10⁻⁸ | – | 4.5 × 10⁻¹⁶ (the solve's) | – |
| sum256 | the larger | 4 ε | as it is | 32 | 6.34 × 10⁻¹² (2.5 × 10⁻¹⁴) | 1.3 × 10⁻²² | 8.7 × 10⁻⁸ | 8.7 × 10⁻⁸ | 2.5 × 10⁻²² | 2.5 × 10⁻¹⁶ | yes |
| sum257 | the larger | 4 ε | as it is | 56 | 1.01 × 10⁻¹¹ (3.9 × 10⁻¹⁴) | 1.4 × 10⁻²² | 9.1 × 10⁻⁸ | 9.1 × 10⁻⁸ | 4.1 × 10⁻²² | 2.7 × 10⁻¹⁶ | yes |
| sum256 | the larger | scheduled | as it is | 15 | 6.22 × 10⁻¹² (2.4 × 10⁻¹⁴) | 1.0 × 10⁻²² | 6.6 × 10⁻⁸ | 9.2 × 10⁻⁸ | 2.7 × 10⁻⁸ | 2.2 × 10⁻¹⁵ | yes |
| sum257 | the larger | scheduled | as it is | 27 | 5.72 × 10⁻¹² (2.2 × 10⁻¹⁴) | 1.1 × 10⁻²² | 7.3 × 10⁻⁸ | 7.3 × 10⁻⁸ | 3.3 × 10⁻¹⁰ | 5.7 × 10⁻¹⁵ | yes |
| sum513 | the larger | scheduled | as it is | 29 | 8.27 × 10⁻¹² (1.6 × 10⁻¹⁴) | 2.4 × 10⁻²² | 7.9 × 10⁻⁸ | 7.9 × 10⁻⁸ | 9.2 × 10⁻¹⁵ | 5.1 × 10⁻¹⁴ | yes |
| sum256 | the larger | scheduled | no decomposition in a count | 15 | 6.22 × 10⁻¹² (2.4 × 10⁻¹⁴) | 9.9 × 10⁻²³ | 6.6 × 10⁻⁸ | 9.2 × 10⁻⁸ | 2.7 × 10⁻⁸ | 2.3 × 10⁻¹⁵ | yes |
| sum257 | the larger | scheduled | no decomposition in a count | 24 | 6.70 × 10⁻¹² (2.6 × 10⁻¹⁴) | 1.1 × 10⁻²² | 7.7 × 10⁻⁸ | 7.7 × 10⁻⁸ | 1.7 × 10⁻¹⁸ | 8.1 × 10⁻¹⁴ | yes |
| sum513 | the larger | scheduled | no decomposition in a count | 29 | 8.27 × 10⁻¹² (1.6 × 10⁻¹⁴) | 2.4 × 10⁻²² | 7.9 × 10⁻⁸ | 7.9 × 10⁻⁸ | 9.2 × 10⁻¹⁵ | 5.1 × 10⁻¹⁴ | yes |
| sum256, start 0 | as shipped | 4 ε | a spread source (`probe`) | 14 | 2.61 × 10⁻¹¹ (1.0 × 10⁻¹³) | 1.1 × 10⁻²² | 7.6 × 10⁻⁸ | 7.6 × 10⁻⁸ | 7.4 × 10⁻¹² | 4.7 × 10⁻¹² | yes |
| sum256, start 1 | as shipped | 4 ε | a spread source (`probe`) | 12 | 2.53 × 10⁻¹¹ (9.9 × 10⁻¹⁴) | 9.9 × 10⁻²³ | 6.5 × 10⁻⁸ | 6.8 × 10⁻⁸ | 2.9 × 10⁻⁹ | 2.8 × 10⁻¹⁶ | yes |
| sum257, start 0 | as shipped | 4 ε | a spread source (`probe`) | 12 | 2.27 × 10⁻¹¹ (8.8 × 10⁻¹⁴) | 9.1 × 10⁻²³ | 6.1 × 10⁻⁸ | 6.1 × 10⁻⁸ | 2.5 × 10⁻¹⁰ | 6.5 × 10⁻¹⁷ | yes |
| sum257, start 1 | as shipped | 4 ε | a spread source (`probe`) | 12 | 5.18 × 10⁻¹¹ (2.0 × 10⁻¹³) | 1.3 × 10⁻²² | 8.9 × 10⁻⁸ | 8.9 × 10⁻⁸ | 3.0 × 10⁻¹⁶ | 3.4 × 10⁻¹⁶ | yes |
| sum512, start 0 | as shipped | 4 ε | a spread source (`probe`) | 13 | 1.29 × 10⁻¹¹ (2.5 × 10⁻¹⁴) | 1.7 × 10⁻²² | 5.6 × 10⁻⁸ | 5.7 × 10⁻⁸ | 2.4 × 10⁻¹⁰ | 7.8 × 10⁻¹¹ | yes |
| sum512, start 1 | as shipped | 4 ε | a spread source (`probe`) | 12 | 5.10 × 10⁻¹¹ (1.0 × 10⁻¹³) | 2.5 × 10⁻²² | 8.4 × 10⁻⁸ | 9.1 × 10⁻⁸ | 7.7 × 10⁻⁹ | 7.6 × 10⁻¹⁷ | yes |
| sum513, start 0 | as shipped | 4 ε | a spread source (`probe`) | 12 | 2.08 × 10⁻¹¹ (4.1 × 10⁻¹⁴) | 2.1 × 10⁻²² | 6.8 × 10⁻⁸ | 6.8 × 10⁻⁸ | 2.2 × 10⁻¹³ | 2.4 × 10⁻¹² | yes |
| sum513, start 1 | as shipped | 4 ε | a spread source (`probe`) | 12 | 1.55 × 10⁻¹¹ (3.0 × 10⁻¹⁴) | 1.9 × 10⁻²² | 6.4 × 10⁻⁸ | 6.4 × 10⁻⁸ | 8.8 × 10⁻¹³ | 2.1 × 10⁻¹³ | yes |
| sum256, start 0 | four sources at most | 4 ε | a spread source (`probe`) | 4 | 7.01 × 10⁻¹¹ (2.7 × 10⁻¹³) | 1.4 × 10⁻²² | 9.4 × 10⁻⁸ | 9.4 × 10⁻⁸ | 3.3 × 10⁻¹⁶ | 1.1 × 10⁻¹⁶ | yes |
| sum256, start 1 | four sources at most | 4 ε | a spread source (`probe`) | 4 | 4.81 × 10⁻¹¹ (1.9 × 10⁻¹³) | 1.4 × 10⁻²² | 9.5 × 10⁻⁸ | 9.5 × 10⁻⁸ | 2.3 × 10⁻¹⁶ | 2.2 × 10⁻¹⁶ | yes |
| sum256, start 2 | four sources at most | 4 ε | a spread source (`probe`) | 4 | 2.90 × 10⁻¹² (1.1 × 10⁻¹⁴) | 1.0 × 10⁻²³ | 6.8 × 10⁻⁹ | 6.8 × 10⁻⁹ | 4.7 × 10⁻¹³ | 8.2 × 10⁻¹⁴ | yes |
| sum257, start 0 | four sources at most | 4 ε | a spread source (`probe`) | 4 | 5.98 × 10⁻¹¹ (2.3 × 10⁻¹³) | 1.4 × 10⁻²² | 9.3 × 10⁻⁸ | 9.3 × 10⁻⁸ | 1.3 × 10⁻¹⁵ | 2.6 × 10⁻¹⁶ | yes |
| sum257, start 1 | four sources at most | 4 ε | a spread source (`probe`) | 4 | 5.07 × 10⁻¹¹ (2.0 × 10⁻¹³) | 1.4 × 10⁻²² | 9.1 × 10⁻⁸ | 9.1 × 10⁻⁸ | 1.3 × 10⁻¹⁴ | 5.9 × 10⁻¹⁵ | yes |
| sum257, start 2 | four sources at most | 4 ε | a spread source (`probe`) | 4 | 2.73 × 10⁻¹² (1.1 × 10⁻¹⁴) | 1.0 × 10⁻²³ | 6.9 × 10⁻⁹ | 6.9 × 10⁻⁹ | 5.6 × 10⁻¹⁴ | 1.1 × 10⁻¹⁴ | yes |
| sum513, start 0 | four sources at most | 4 ε | a spread source (`probe`) | 4 | 3.63 × 10⁻¹² (7.1 × 10⁻¹⁵) | 2.5 × 10⁻²³ | 8.4 × 10⁻⁹ | 8.4 × 10⁻⁹ | 4.7 × 10⁻¹² | 2.3 × 10⁻¹² | yes |
| sum513, start 1 | four sources at most | 4 ε | a spread source (`probe`) | 4 | 4.36 × 10⁻¹¹ (8.5 × 10⁻¹⁴) | 2.8 × 10⁻²² | 9.4 × 10⁻⁸ | 9.4 × 10⁻⁸ | 2.3 × 10⁻¹⁷ | 5.3 × 10⁻¹⁷ | yes |
| sum513, start 2 | four sources at most | 4 ε | a spread source (`probe`) | 4 | 5.05 × 10⁻¹² (9.8 × 10⁻¹⁵) | 2.2 × 10⁻²³ | 7.1 × 10⁻⁹ | 7.1 × 10⁻⁹ | 1.2 × 10⁻¹² | 1.9 × 10⁻¹³ | yes |
| sum81, start 0 | as shipped, the merge's measure relative at 0.2 | 4 ε | `noisy` at noise 1 (section 6) | 12 | 2.63 × 10⁻¹¹ (3.2 × 10⁻¹³) | 3.9 × 10⁻²³ | 8.4 × 10⁻⁸ | 8.4 × 10⁻⁸ | 5.9 × 10⁻¹⁷ | 5.9 × 10⁻¹⁷ | yes |
| sum129, start 0 | as shipped, the merge's measure relative at 0.2 | 4 ε | `noisy` at noise 1 (section 6) | 13 | 3.38 × 10⁻¹¹ (2.6 × 10⁻¹³) | 6.4 × 10⁻²³ | 8.5 × 10⁻⁸ | 8.5 × 10⁻⁸ | 7.3 × 10⁻¹³ | 6.9 × 10⁻¹⁴ | yes |
| sum256, start 0 | as shipped, the merge's measure relative at 0.2 | 4 ε | `noisy` at noise 1 (section 6) | 10 | 2.84 × 10⁻¹¹ (1.1 × 10⁻¹³) | 1.4 × 10⁻²² | 9.0 × 10⁻⁸ | 9.0 × 10⁻⁸ | 1.3 × 10⁻¹⁴ | 1.3 × 10⁻¹⁵ | yes |
| sum257, start 0 | as shipped, the merge's measure relative at 0.2 | 4 ε | `noisy` at noise 1 (section 6) | 8 | 1.85 × 10⁻¹¹ (7.2 × 10⁻¹⁴) | 7.8 × 10⁻²³ | 5.3 × 10⁻⁸ | 5.3 × 10⁻⁸ | 3.9 × 10⁻¹⁰ | 5.7 × 10⁻¹⁷ | yes |
| cut32, start 0 | as shipped, the merge's measure relative at 0.2 | 4 ε | `noisy` at noise 1 (section 6) | 7 | 3.02 × 10⁻⁸ (6.1 × 10⁻⁹) | 1.1 × 10⁻¹² | 1.1 × 10⁻⁸ | 1.2 × 10⁻⁸ | 1.3 × 10⁻⁹ | 1.4 × 10⁻¹⁴ | yes |

- **All 40 audited ends are as their solves say**: 37 of sums from 21 to 513 variables, under the default bracket and the scheduled one, with the counts as they are and without a decomposition in them, with the shipped wall model, with the larger one and with four spread sources, and 3 of cut32. lifted5's three are not audited: its program is held to identities and has no instance of dense terms in the playground's `experiments/`; its lines are the solve's own (a certified dual 4.5 and 6.5 × 10⁻⁹ above −1/4, the moment's value 1.9 × 10⁻⁹ and 2.3 × 10⁻¹⁰ below it).
- **A is positive definite at every point, and near the wall as the sums' optimum is**: λ_min is 7 × 10⁻¹⁵ to 2 × 10⁻¹² of the largest eigenvalue at the sums' ends (32 to 8 000 ε), 5 × 10⁻⁹ at cut32's. The solve's own check at 4 ε has it: its bracket's lower end is the Rayleigh quotient in BigFloat to the nine digits printed for every sum, and within 4 × 10⁻⁷ of it for cut32, whose matrix as the solve assembles it differs from the exact combination of the constraints by 10 ε of its largest eigenvalue (the sums': 0.02 ε).
- **The certified dual is a bound, and a tight one**: above the exact dual at its point by 10⁻²³ to 3 × 10⁻²² for the sums and by 10⁻¹² for cut32, in no solve below it. In one solve (sum513 with four sources, start 1) the best certified dual's point is not the end point; both are audited and inside.
- **The gap and the residual are the solve's to the digits printed**: the exact gaps are 6.8 × 10⁻⁹ to 9.5 × 10⁻⁸ s where 10⁻⁷ s is asked, the exact residuals 5 × 10⁻¹⁷ to 7.8 × 10⁻¹¹ where 10⁻¹⁰ is.
- **Against the optimum itself**: every sum's exact dual is within 9.5 × 10⁻⁸ s of 0 (at most 1.3 × 10⁻⁸ in absolute terms, on programs whose dual starts at 6 to 141), and its moment's exact value is at most 2.7 × 10⁻⁸ s below 0; cut32's are 1.8 × 10⁻⁸ s above and 2.0 × 10⁻⁹ s below the BigFloat path's 152.99108573266966.
- **What "converged" means here**: `solveDual!` also ends `:converged` where the gap's part ended on the barrier's energy and the kept moment's value is a little more than ε_gap s from the best certified dual (one of section 5's solves does: sum81 from start 1 with four `probe` sources at most, 1.03 × 10⁻⁷ s); none of the audited ones is such a solve.

## 2. The sums' wall, in closed form

The program is: maximize −(1ᵀx − n/2)² over binary x, with one family of n equalities, xᵢ − xᵢ² = 0, and a multiplier λ̄ᵢ each. So

    A(λ̄) = 11ᵀ + Diag(λ̄),    b = (n/2)·1 + λ̄/2,    c = −n²/4.

**The dual is linear.** A·(1/2)·1 = b at every λ̄, so x = (1/2)·1 wherever A is positive definite, and D(λ̄) = Σλ̄ᵢ/4 (the audit prints both: they agree to 10⁻⁷²).

**The wall is n surfaces, one a multiplier, and they meet at the optimum.** A is positive definite where every λ̄ᵢ is positive, and a little beyond: one multiplier may be negative, down to λ̄ⱼ > −aⱼ with aⱼ = 1/(1 + Σ_{i≠j} 1/λ̄ᵢ), which is less than the harmonic mean of the others over n − 1. On the j-th surface the null vector is v ∝ (1/λ̄ᵢ)ᵢ, its j-th entry 1/aⱼ, of the other sign. That entry holds more than half of v's weight whatever the others are ((1 + Σ_{i≠j} 1/λ̄ᵢ)² ≥ Σ_{i≠j} 1/λ̄ᵢ²), and all but 1/n of it where they are alike: **a wall's direction sits on one coordinate.** Two of the surfaces join where their two multipliers are zero together, and the null vector there is the difference of the two coordinates. The optimum is λ̄ = 0, where the n surfaces meet and A = 11ᵀ has n − 1 eigenvalues at zero.

**What a source holds.** A source ŵ with magnitude μ adds μ²ŵᵀA⁻¹ŵ to the dual, and the derivative of that by λ̄ᵢ is −μ²(A⁻¹ŵ)ᵢ²: the i-th row of the moment's column. At a stationary point of the penalized dual Σₖ Yᵢₖ² = 1/4 for every i. With A⁻¹ = Λ⁻¹ − Λ⁻¹11ᵀΛ⁻¹/S, Λ = Diag(λ̄), S = 1 + Σ 1/λ̄ₘ, and pᵢ = 1/(λ̄ᵢS), which sum to 1 − 1/S:

- **Sources on single coordinates, ŵₖ = e_jₖ:** (A⁻¹eⱼ)ᵢ = (δᵢⱼ − pᵢ)/λ̄ⱼ. A source pulls on its own multiplier by (1 − pⱼ)²/λ̄ⱼ² and on another by pᵢ²/λ̄ⱼ², which is 1/n² of that where the multipliers are alike. The row of a multiplier without a source is pᵢ²T, T = Σₖ μₖ²/λ̄_jₖ²; a multiplier with one is stationary at μ/λ̄ near 1/2, so T is near K/4, and every multiplier without a source would need pᵢ = 1/√K. The pᵢ sum to less than one. **So unless n − K < √K the penalized dual has no stationary point inside the wall, whatever the magnitudes:** its infimum is on the wall where two multipliers without a source reach zero together, whose null vector, the difference of their two coordinates, no source on another coordinate sees.
- **Sources with an entry on every coordinate:** (A⁻¹ŵ)ᵢ = (ŵᵢ − c)/λ̄ᵢ with c = Σ pₘŵₘ, so a source pulls on every multiplier, and a stationary point has λ̄ᵢ = 2√(Σₖ μₖ²(ŵᵢₖ − cₖ)²). That is positive unless a coordinate's entries equal c in every source at once. One source can be caught there: c settles on an entry, and for entries ±1/√n on all the entries of one sign unless the signs balance, which an odd n does not allow. Two sources of independent entries are not. With one source of balanced signs the stationary point is λ̄ᵢ = 2μ/√n for every i; the source's energy there is R = μ√n/2, which is D too (so λ̄ᵢ = 4R/n), and the column is Yᵢ = ±1/2.

`experiments/faceStationary.jl` checks both densely: Newton's method on the penalized dual from λ̄ = 1 with a line search that stays inside the wall (every trial factored), equal shares of a budget R = 1 at the start, for sources on the first K coordinates and for sources of random signs or normal entries. A run ends *inside* where the gradient is at rounding with λ_min well above it (the number in brackets is λ_min over the largest eigenvalue there), *at the wall* where λ_min falls to rounding with the gradient of order one:

| n | single coordinates: K that end at the wall | K that end stationary inside | the least K with n − K < √K | one of random signs | one of balanced signs | two of random signs | four | one of normal entries | two |
|---|---|---|---|---|---|---|---|---|---|
| 20 | 1, 2, 4, 5, 10, 15, 16 | 17, 18, 19 | 17 | at the wall | inside (0.0219) | inside (0.0148) | inside (0.0178) | at the wall | inside (0.00446) |
| 21 | 1, 2, 4, 5, 10, 15, 16 | 17, 18, 20 | 17 | at the wall | – | inside (0.0132) | inside (0.0176) | at the wall | inside (0.0047) |
| 81 | 1, 2, 4, 20, 40, 71, 72 | 73, 74, 80 | 73 | at the wall | – | inside (0.00261) | inside (0.00246) | at the wall | inside (9.3 × 10⁻⁵) |
| 257 | 1, 2, 4, 64, 128, 240, 241 | 242, 243, 256 | 242 | at the wall | – | inside (4.7 × 10⁻⁴) | inside (4.4 × 10⁻⁴) | at the wall | inside (3.9 × 10⁻⁵) |

- **The threshold is the closed form's at every size**: sources on single coordinates leave the penalized dual without a stationary point inside up to K = 16 of 20 and of 21, 72 of 81 and 241 of 257, and give it one from the next K on, which is the least with n − K < √K.
- **One spread source is not enough, two are**: with one source of random signs or of normal entries the run ends at the wall at every size (with normal entries one multiplier ends below zero, in the thin layer that its own wall leaves it), with one of balanced signs at n = 20 it ends inside with every multiplier at 0.447, and with two or four it ends inside at every size.

**So nothing in the program asks for many sources.** The moment of one balanced source, xxᵀ + yyᵀ with x = 1/2 and y = ±1/2, is a binary point of the sum for an even n: one column beside x. For an odd n two columns do (rows of norm 1/2 in the plane that sum to zero). What asks for many is a model whose sources each sit on one coordinate: n − √n of them.

## 3. Two solves of the sum of 257, source by source

`checkFace.jl` on sum257 with the larger model, once with the default bracket of the checks (4 ε) and once with the scheduled one (clamp(10⁻⁵ R/s, 4 ε, 10⁻⁸)): at every check the dense spectrum of A at its slot, at every source where its direction came from and how it lies on the coordinates, at every row of the trace the stage's test and, from the fields of the sources, how many multipliers the barrier holds by less than a fifth of what a stationary point asks (their error 1/4 − Σₖ Yᵢₖ² above 0.2).

| bracket | passes of the first stage | sources in it | along a refused check's vector | along the cap's Ritz vector | of the stage's sources: on one coordinate | spread over three or more | sources after the first stage | sources of the whole solve | distinct largest coordinates |
|---|---|---|---|---|---|---|---|---|---|
| 4 ε | 61 | 46 | 31 | 15 | 40 | 5 (the 4th, 31st, 36th, 37th, 38th) | 10, 8 of them named on the face | 56 | 56 |
| scheduled | 16 | 14 | 10 | 4 | 11 | 2 (the 2nd, 3rd) | 13, 6 of them named on the face | 27 | 27 |

The first stage by the sources in the model (a row of the trace at each count; where several rows have one count, the last):

| sources in the model | multipliers held by less than a fifth: 4 ε | the most that one source holds alone (the three first) | scheduled | the most that one source holds alone |
|---|---|---|---|---|
| 1 | 250 | 7 | 250 | 7 |
| 2 | 240 | 9 7 | 154 | 97 6 |
| 3 | 241 | 7 7 2 | 113 | 98 75 2 |
| 4 | 221 | 28 12 5 | 112 | 89 69 2 |
| 6 | 209 | 20 10 6 | 112 | 51 44 10 |
| 8 | 197 | 17 8 6 | 126 | 33 23 22 |
| 10 | 185 | 16 8 6 | 156 | 22 21 12 |
| 11 | 199 | 15 6 5 | 146 | 21 19 12 |
| 12 | 207 | 15 5 4 | 3 | 46 23 17 |
| 13 | 213 | 14 5 3 | 0 | 126 92 27 |
| 14 | 202 | 14 6 4 | 0 | 161 122 29 |
| 20 | 200 | 11 7 5 | – | – |
| 30 | 174 | 13 11 11 | – | – |
| 34 | 134 | 35 22 12 | – | – |
| 35 | 88 | 30 27 12 | – | – |
| 36 | 53 | 43 28 21 | – | – |
| 37 | 8 | 41 40 25 | – | – |
| 40 | 20 | 72 35 35 | – | – |
| 42 | 1 | 85 36 33 | – | – |
| 44 | 1 | 89 34 29 | – | – |
| 46 | 0 | 73 71 22 | – | – |

- **A refused check returns the trial's lowest eigenvector, exactly, under either bracket, and it sits on one coordinate.** Of the first 120 checks of each solve 17 and 16 refuse a trial. Each one's vector has all of its weight on the lowest eigenvector of the trial's matrix (1.000 to three digits) and a spread over the coordinates of 0.004 to 0.008, where one coordinate of 257 is 0.004. Those trials' matrices have 1 to 22 and 1 to 24 negative eigenvalues: a step crosses many walls at once, and the check names the lowest. All 31 and 10 sources that the first stages take from refused checks are on one coordinate.
- **The cap's Ritz vector is spread at some points and on one coordinate at others.** No source of either first stage is one named on the face (the trace's own count is 0 there), so the 15 and 4 that no check returned are the cap's Ritz vectors. In the scheduled solve the cap binds early, at steps 7 and 11, where the multipliers are still alike and A's lower eigenvalues lie together: its vectors there are spread over nine and ten coordinates. In the default solve the sources of those steps come from refused checks; of the cap's 15, nine are on one coordinate and one on two, and the five that are spread come as the 4th (three coordinates) and the 31st, 36th, 37th and 38th (three, eight, three and thirteen).
- **With the default bracket the first stage is 61 passes and 46 sources**, 40 of them on one coordinate, each on another. The count of multipliers that the barrier holds by less than a fifth is 250 of 257 after the first source and still 170 after 33. It falls to 134 and 88 with the 34th and 35th, each on one coordinate (the source that then holds most alone, 25 to 35 multipliers, is on one coordinate too); from the 36th on, the sources that hold most are the spread ones: the 36th holds 36 to 43 alone and the count is 53, then 8 at 37 sources; the 38th, on thirteen coordinates, holds 72 to 89 alone to the stage's end, where the count is 1 from 42 sources and 0 at 46, and the stage's test passes.
- **With the scheduled bracket the second and third sources are the cap's spread ones**, and each of them alone holds some hundred multipliers (97; 98 and 75): the count falls from 250 to 154 and 113. The eight sources that follow are on one or two coordinates; the count rises again, to 156, as the budget is shared among more sources (the two that hold, hold 21 and 19 at eleven sources), and at the twelfth, one more on a single coordinate, it falls to 3, several sources holding together (none more than 46 alone). The stage ends at 14 sources and 16 passes.
- **The bracket's part in this is the first digits of the path.** The two solves' first trials have λ_min = 0.3537 and 0.3573; their second sources go in at different points and are of different kinds, and from there the paths are two paths. What a check returns does not depend on the bracket.
- **After the first stage the barrier holds every multiplier, and both solves go on adding about a source a stage**: the count of multipliers held by less than a fifth is 0 at every row of the ten stages that follow, and ten and thirteen sources go in over them, 8 and 6 of them named on the face (another direction of a wall that the sources span already), each on one coordinate but for two of the second solve's: 56 and 27 at the end, with 56 and 27 distinct largest coordinates.

## 4. Chance: the same solves from other starts

`faceSources.jl --seeds=A-B` solves a sum from the binary multipliers 1 + 0.2u, u uniform by Xoshiro(seed) (seed 0 is the campaign's first start), as the solve is, with the larger model.

| sum | bracket | start | the end | outer passes | steps | walls at the end | the first stage: passes, sources | seconds (a timing) |
|---|---|---|---|---|---|---|---|---|
| sum256 | 4 ε | 0 | converged | 41 | 158 | 32 | 30, 26 | 38.6 |
| sum256 | 4 ε | 1 | converged | 64 | 262 | 49 | 53, 40 | 117.8 |
| sum256 | 4 ε | 2 | converged | 43 | 192 | 39 | 33, 28 | 41.1 |
| sum256 | 4 ε | 3 | converged | 78 | 287 | 58 | 68, 51 | 211.3 |
| sum256 | scheduled | 0 | converged | 22 | 98 | 15 | 7, 4 | 3.66 |
| sum256 | scheduled | 1 | converged | 27 | 155 | 15 | 17, 12 | 5.13 |
| sum256 | scheduled | 2 | converged | 58 | 224 | 51 | 48, 39 | 67.5 |
| sum256 | scheduled | 3 | stopped by hand | – | – | – | – | more than 360 |
| sum257 | 4 ε | 0 | converged | 71 | 281 | 56 | 61, 46 | 146.6 |
| sum257 | 4 ε | 1 | stopped by hand | – | – | – | – | more than 470 |
| sum257 | scheduled | 0 | converged | 28 | 124 | 27 | 16, 14 | 10.1 |
| sum257 | scheduled | 1 | converged | 54 | 233 | 45 | 44, 35 | 43.8 |
| sum257 | scheduled | 2 | converged | 51 | 199 | 42 | 40, 32 | 40.0 |
| sum257 | scheduled | 3 | converged | 74 | 336 | 67 | 64, 58 | 200.3 |
| sum257 | scheduled | 4 | converged | 27 | 127 | 16 | 3, 2 | 5.55 |
| sum257 | scheduled | 5 | converged | 70 | 265 | 56 | 60, 44 | 74.6 |

- **The same sum from another start takes seconds or minutes, under either bracket.** With the scheduled bracket sum257 takes 5.6 to 200 s from six starts and ends with 16 to 67 walls; sum256 takes 3.7, 5.1 and 67 s from three, and its fourth was stopped by hand after six minutes. With the default bracket sum256 takes 39 to 211 s from four starts (32 to 58 walls), sum257 takes 147 s from the campaign's start, and its second start was stopped by hand after eight minutes. Each of the two records keeps the solves before its stop; the starts after a stopped one were not run.
- **The seconds follow the sources of the first stage**: 2 to 14 of them where a solve ends within 11 s, 26 to 58 where it takes 39 to 211 s. The first stage takes about a pass a source, a pass's checks cost by the walls that the model then holds, and after it every solve adds about a source a stage.
- **All four fast solves are under the scheduled bracket**, four of its nine that finished against none of the default's five. Whether a wide bracket raises the odds of an early spread source or four of nine against none of five is itself chance (by Fisher's exact test, one in eight), these counts do not say. What a check returns is the same under both (section 3).
- **So the 9 s of `experimental/eigenCore` was one draw**, the scheduled bracket's from the campaign's start (10.1 s here), as the 147 s beside it was another.

## 5. A source spread over the face

`faceSources.jl --source=…` changes one thing: where the solve would add a source along the vector of a check that refused a trial, another direction goes in (a source along the cap's Ritz vector, or one named on the face, is left as it is):

- `blend`: the sum of the eigenvectors of the refused trial's negative eigenvalues, every wall that the trial crossed (dense, at the check);
- `probe`: A⁻¹z at the current point for z of random signs, normalized: one step of inverse iteration from a spread vector, which lies along every wall of the face by how near it is (A factored densely for it);
- `field`: the same A⁻¹z as one more column of the solve that the point has;
- `even`: z itself.

**At the capacity the playground ships** (12 sources, grown once to 24), where sum256 and sum257 do not converge as they are (sum257: its 300 outer passes, 1 191 steps, 169 s, with sources replaced; `experimental/eigenCore`, section 4), with the default bracket:

| rule | sum | start | the end | outer passes | steps | checks | walls at the end | sources that the rule replaced | the first stage: passes, sources | seconds |
|---|---|---|---|---|---|---|---|---|---|---|
| `field` | sum256 | 0 | converged | 14 | 76 | 100 | 12 | 4 | 2, 2 | 2.96 |
| `field` | sum256 | 1 | converged | 14 | 78 | 106 | 13 | 5 | 2, 2 | 4.73 |
| `field` | sum257 | 0 | converged | 14 | 79 | 104 | 12 | 5 | 2, 2 | 4.45 |
| `field` | sum257 | 1 | converged | 14 | 73 | 100 | 12 | 5 | 2, 2 | 2.71 |
| `probe` | sum256 | 0 | converged | 15 | 80 | 113 | 14 | 5 | 2, 2 | 4.55 (no timing) |
| `probe` | sum256 | 1 | converged | 14 | 80 | 107 | 12 | 3 | 2, 2 | 2.63 (no timing) |
| `probe` | sum257 | 0 | converged | 14 | 78 | 104 | 12 | 3 | 2, 2 | 3.83 (no timing) |
| `probe` | sum257 | 1 | converged | 13 | 72 | 98 | 12 | 5 | 2, 2 | 2.81 (no timing) |
| `probe` | sum512 | 0 | converged | 14 | 80 | 113 | 13 | 4 | 4, 3 | 7.07 (no timing) |
| `probe` | sum512 | 1 | converged | 13 | 70 | 96 | 12 | 6 | 2, 2 | 4.84 (no timing) |
| `probe` | sum513 | 0 | converged | 16 | 82 | 110 | 12 | 2 | 2, 2 | 8.29 (no timing) |
| `probe` | sum513 | 1 | converged | 17 | 86 | 118 | 12 | 2 | 6, 4 | 4.83 (no timing) |
| `probe` | sum1025 | 0 | converged | 14 | 75 | 104 | 12 | 6 | 2, 2 | 15.1 (no timing) |
| `probe` | sum1025 | 1 | converged | 14 | 73 | 102 | 12 | 6 | 2, 2 | 15.1 (no timing) |
| `probe` | sum2049 | 0 | converged | 14 | 74 | 106 | 12 | 7 | 2, 2 | 51.6 (no timing) |
| `probe` | sum2049 | 1 | converged | 13 | 72 | 105 | 13 | 6 | 2, 2 | 64.6 (no timing) |
| `even` | sum256 | 0 | converged | 17 | 83 | 113 | 12 | 2 | 3, 2 | 2.98 |
| `even` | sum256 | 1 | converged | 13 | 70 | 98 | 12 | 3 | 2, 2 | 5.54 |
| `even` | sum257 | 0 | converged | 15 | 82 | 104 | 12 | 2 | 2, 2 | 8.37 |
| `even` | sum257 | 1 | converged | 14 | 75 | 99 | 13 | 2 | 2, 2 | 5.26 |
| `blend` | sum256 | 0 | converged | 23 | 103 | 147 | 13 | 8 | 12, 9 | 4.48 (no timing) |
| `blend` | sum256 | 1 | converged | 28 | 119 | 194 | 24 | 21 | 17, 15 | 20.7 (no timing) |
| `blend` | sum257 | 0 | converged | 22 | 98 | 138 | 14 | 8 | 11, 9 | 8.01 (no timing) |
| `blend` | sum257 | 1 | converged | 25 | 104 | 152 | 22 | 13 | 14, 12 | 9.67 (no timing) |

- **With a spread source in the refused check's place the sums converge at the shipped capacity**, every one of the twelve `probe` solves from 256 to 2049 variables in 13 to 17 outer passes and 70 to 86 steps, with 12 to 14 walls at the end. The 12 sources that the model starts with are enough for nine of them; the other three grow it once.
- **The first stage takes two passes and two sources** in thirteen of the sixteen `probe` and `even` solves (the other three: three to six passes and two to four sources), where the solve as it is takes 61 passes and 46 sources at 257 variables with the larger model (section 3). The rule replaced two to seven sources a solve; the others, about one a stage of the barrier, are the cap's Ritz vectors and directions named on the face, as before.
- **z itself does as well as A⁻¹z**: `even` takes 13 to 17 passes, 70 to 83 steps and 12 or 13 walls. Its seconds are timings: 3.0 to 8.4 s at 256 and 257 variables, where the solve as it is takes 38 and 147 s with the larger model, and does not converge with the shipped one.
- **The sum of the walls that a refused trial crossed does less**: `blend` converges at the shipped capacity too, in 22 to 28 passes with 13 to 24 walls, its first stage 11 to 17 passes with 9 to 15 sources. It holds the multipliers whose walls the step crossed (section 3 has how many a refused trial crosses), and not the others.
- **The number of steps does not grow with the size**: 72 to 78 at 257 variables, 73 to 75 at 1025, 72 to 74 at 2049 (`probe`). The seconds of those do, 3 to 4, 15 and 52 to 65: `probe` factors A densely here, and a check's cost a row is `experimental/eigenCore`'s subject.

**How few sources.** With `--limit=N` no source goes in once the model holds N: a wall met after that is taken for one that the barrier sees (the solve's `:overshot`: the shortened step stands).

| sources at most | sum | the three starts end | outer passes | steps | walls met with the model at its limit | seconds (no timing) |
|---|---|---|---|---|---|---|
| 2 | sum81 | 2 converged, 1 polish | 14 to 23 | 68 to 108 | 12 to 32 | 0.30 to 1.39 |
| 2 | sum129 | 2 converged, 1 polish | 22 to 41 | 105 to 219 | 25 to 39 | 0.70 to 6.24 |
| 2 | sum256 | 3 converged | 13 to 14 | 68 to 71 | 12 to 20 | 0.75 to 0.84 |
| 2 | sum257 | 3 converged | 14 to 15 | 71 to 87 | 12 to 19 | 0.76 to 1.12 |
| 4 | sum81 | 3 converged | 14 to 17 | 65 to 81 | 5 to 9 | 0.38 to 0.51 |
| 4 | sum129 | 3 converged | 17 to 19 | 81 to 90 | 9 to 16 | 0.70 to 0.87 |
| 4 | sum256 | 3 converged | 13 to 14 | 73 to 85 | 10 to 11 | 1.09 to 1.67 |
| 4 | sum257 | 3 converged | 13 to 18 | 75 to 91 | 8 to 14 | 1.33 to 1.61 |
| 8 | sum81 | 3 converged | 14 to 17 | 72 to 82 | 2 to 5 | 0.83 to 5.11 |
| 8 | sum129 | 3 converged | 16 to 22 | 75 to 106 | 5 to 9 | 1.15 to 1.57 |
| 8 | sum256 | 3 converged | 13 to 14 | 72 to 73 | 4 to 5 | 1.86 to 2.21 |
| 8 | sum257 | 3 converged | 13 to 17 | 68 to 85 | 4 to 6 | 1.87 to 2.08 |

- **Four sources are enough for every solve tried**: twelve of twelve converge, in 13 to 19 outer passes and 65 to 91 steps, as many as without a limit, and in less time, since a check's small problems are of the order of the wall count: 1.1 to 1.7 s at 256 and 257 variables for the 2.6 to 4.6 s of the same rule without a limit (neither a timing).
- **Two are the edge.** Ten of twelve converge, sum256 and sum257 in 0.75 to 1.12 s; sum81 from start 0 and sum129 from start 1 end `polish`: the gap's part is done (the certified dual is within 1.1 and 1.8 × 10⁻⁷ s of the moment's value) and the feasibility phase fails twice, leaving residuals of 0.29 and 0.45. Two columns are what an odd sum's moment needs at the least (section 2), which leaves the feasibility phase no room.
- **The walls met with the model at its limit needed no source**: 5 to 16 of them a solve with four sources, 2 to 9 with eight, each taken for a wall that the barrier sees, the shortened step standing. As the solve is, each of them adds a source, about one a stage of the barrier, which is where its 12 to 14 walls at the end come from.

**Timed.** `field` is `probe`'s A⁻¹z by the package's own solve of one more column at the current slot (Quadratics' `solve!(Z, L, k, G)` over the setup that the slot's solve kept), and `even` needs no solve: neither factors anything densely, so their seconds are timings (one process on the machine). Four sources at most, the default bracket, three starts a size; beside them the same `field` solves without a decomposition in a count (`experimental/eigenCore`'s `none`). Under each line the script prints the solve's own ledger, from which the line search's checks are taken.

| sum | `field`: the three starts | outer passes | steps | seconds | of them in the line search's checks | ms a check there | `field`, no decomposition in a count: the starts | seconds | `even`: the starts | seconds of those that converge |
|---|---|---|---|---|---|---|---|---|---|---|
| sum256 | 3 converged | 13 to 14 | 76 to 79 | 1.32 to 1.58 | 0.83 to 0.98 | 11 to 13 | 3 converged | 1.17 to 1.36 | 3 converged | 1.07 to 3.77 |
| sum257 | 3 converged | 14 to 18 | 82 to 97 | 1.60 to 1.72 | 0.99 to 1.23 | 11 to 15 | 3 converged | 1.45 to 1.51 | 3 converged | 1.61 to 4.70 |
| sum512 | 3 converged | 13 to 15 | 75 to 80 | 2.82 to 3.54 | 1.43 to 2.58 | 20 to 33 | 3 converged | 2.35 to 3.14 | 3 converged | 2.71 to 10.6 |
| sum513 | 3 converged | 14 to 17 | 70 to 79 | 2.37 to 3.47 | 1.41 to 2.36 | 21 to 36 | 3 converged | 2.04 to 3.07 | 2 converged, 1 resolution | 1.89 to 8.65 |
| sum1025 | 3 converged | 13 to 14 | 76 to 81 | 8.19 to 9.16 | 6.58 to 7.39 | 81 to 109 | 3 converged | 7.58 to 8.60 | 3 converged | 7.77 to 9.90 |
| sum2049 | 3 converged | 13 to 16 | 74 to 83 | 39.8 to 42.4 | 36.9 to 38.6 | 490 to 513 | 3 converged | 38.5 to 41.5 | 3 converged | 104.6 to 108.6 |

sum256 and sum257 from six starts each, after a second solve to compile (the table above has up to 1.5 s of compilation in the first solve of each record):

| sum | the counts | the six starts | outer passes | steps | checks | seconds | the two middle ones |
|---|---|---|---|---|---|---|---|
| sum256 | as the counts are | 6 converged | 13 to 14 | 70 to 87 | 92 to 116 | 1.28 to 1.58 | 1.40 and 1.51 |
| sum256 | no decomposition in a count | 6 converged | 13 to 14 | 70 to 87 | 92 to 116 | 1.11 to 1.36 | 1.24 and 1.32 |
| sum257 | as the counts are | 6 converged | 14 to 18 | 75 to 97 | 104 to 134 | 1.57 to 1.70 | 1.59 and 1.67 |
| sum257 | no decomposition in a count | 6 converged | 14 to 18 | 75 to 97 | 106 to 134 | 1.22 to 1.53 | 1.39 and 1.46 |

- **With four spread sources every `field` solve converges, and its seconds follow the size, not the start**: eighteen of eighteen in the first table and twelve of twelve in the second, in 13 to 18 outer passes and 70 to 97 steps at every size. sum257 takes 1.57 to 1.70 s from six starts and sum256 1.28 to 1.58 s. As it is, sum257 takes 147 s with the larger model from the campaign's start, 5.6 to 200 s from six starts with the scheduled bracket and more than eight minutes from the one other start tried with the default (section 4), and it does not converge with the shipped model.
- **The counts' changes of `experimental/eigenCore` add little here**: without a decomposition in a count the same solves take 8 to 17% less at 256 to 513 variables and 2 to 7% less at 1025 and 2049, by the same passes, steps and checks in 28 of the 30 pairs of the two tables (sum2049 from start 1, and sum257 from start 3 in the second table, take another path). Those gains are of the rotations, which go as the cube of the wall count, and at four walls there is little left of them: the wall count is the larger lever by far.
- **`even` is less sure, and slower**: seventeen of eighteen converge; sum513 from start 2 ends at the method's resolution with a certified dual of 2.3 × 10⁻⁴ after 266 checks in 65 steps. Those that converge take 1.1 to 10.6 s at 256 to 513 variables where `field` takes 1.3 to 3.5, and 105 to 109 s at 2049 for 40 to 42.
- **At 2049 variables one check is most of the solve.** The line search's checks take 11 to 15 ms each at 257 variables, 21 to 36 at 513, 81 to 109 at 1025 and 490 to 513 at 2049, where the other checks (6 to 10 ms each at 257 variables, 33 to 75 at 2049) and the trials' solves (1.3 to 1.7 ms, and 7.2 to 7.4) grow about as the size does. `--dear` lists a solve's dearest checks: at each size it is the sixth, the first check after the first source goes in (one wall, the point certified inside, 77 to 81 counts): 1.06 s of the solve's 3.5 at 513 variables, 5.5 of 9.5 at 1025 and 37.2 of 47.3 at 2049, where the solve's other 110 checks take 8.9 s together. Under the sampling profile (`dearCheck.jl`) that check is its counts' factorizations: at 2049 variables 78% of its samples are under `_certifiedNegativeInertia` (`src/solve/bordered.jl`), in faer's dense LBLᵀ of the bordered system (`_faerLbltFactors!`, 35% as the innermost function of the packages), in the inertia certificate's products (`_unitLowerInverse`, `_absPermutedTimes` and `_absLowerAdjointTimes`, 22%) and in the forming of that system (`_borderedSystem`, 10%), 81 counts at half a second each. `_borderedSystem` makes a dense matrix of the order of the diagonal entries that the shift sets aside as small, plus the border, and at this point of a sum all of them are set aside: section 7 reads the orders, says why, and counts those matrices by their structure. At the start point, before any source, a check takes 0.1 to 0.4 ms at every size from 65 to 2049 variables (`checkGrowth.jl`), so it is not the lack of a wall that makes that check dear.

**The other cases** (the six of `experimental/eigenCore`, at the policy's capacity, default bracket; `check` is the solve as it is, through the same script; the seconds of cut32 and lifted5 are left out, since the script compiles on sums only and their one solve carries their compilation):

| case | `check` (as it is): outer passes, steps, walls, seconds | `field`: outer passes, steps, walls, seconds | `field`, four sources at most: outer passes, steps, walls, seconds |
|---|---|---|---|
| sum21 | 17, 93, 12, 0.68 | 18, 92, 12, 0.58 | 17, 78, 4, 0.20 |
| sum81 | 32, 140, 24, 7.26 | 17, 88, 12, 1.32 | 17, 84, 4, 0.57 |
| sum129 | 25, 129, 20, 3.58 | 20, 110, 19, 4.17 | 20, 100, 4, 1.10 |
| sum128 | 20, 106, 13, 1.71 | 18, 96, 12, 1.71 | 18, 95, 4, 0.83 |
| cut32 | 24, 90, 6, – | 24, 93, 5, – | 24, 89, 4, – |
| lifted5 | 20, 128, 7, – | 20, 128, 7, – | 12, 49, 4, – (**resolution**) |

- **The spread source alone leaves the other programs as they are and helps the sums unevenly.** lifted5 has no source from a refused check, so the rule never acts and its path is the same to the digit; cut32 has three, and ends by as many passes with five walls for six. sum81 takes 1.3 s for 7.3 (12 walls for 24) and sum21 0.58 for 0.68; sum128 takes what it took; and sum129 takes 4.2 s for 3.6, with 19 walls for 20 and a first stage of ten passes: there A⁻¹z was not spread enough. It lies along each wall by how near that wall is, so where one multiplier is far ahead of the others at the refused trial it is nearly that wall's own direction again.
- **With four sources at most the sums gain at every size**: 0.20 s for 0.68 at sum21, 0.57 for 7.3 at sum81, 1.1 for 3.6 at sum129 and 0.83 for 1.7 at sum128, by about as many steps; cut32 converges with four walls as with six.
- **And lifted5 fails with four**: it ends at the method's resolution after 12 outer passes, at a certified dual of 0.17 where the optimum is −1/4. None of its sources is a spread one, and the walls that it meets with the model at its limit (22 of them) are not ones that four eigenvector sources hold. So the limit is a probe that suits the sums, not a rule: taking a wall for one that the barrier sees needs a test of what the barrier holds there, which is what is missing (section 6).

## 6. The merge: the package's rule, and its magnitude

Sean, on sections 2 to 5 (2026-12-28): "to me all this points the need for a more aggressive wall source merge rule. the finding makes sense: every source we add to the model increases the cost, and we should be loath to over-build. the pure eigen vectors are probably on good wall directions near the end of the solve"; "the need to rank up is real, but we want it to somewhat of a last resort"; "I think our current rule looks at relative field overlaps before deciding to merge or not. That still feels like the right rule. Maybe we just need to change the magnitude where that happens"; and, told what the rule's threshold is: "ah that isn't what I intended! it's a likely cause for major slow downs".

**What the package does** (`src/qcqp/barrierModel.jl` at `7125d3e`: `_packingReport`, `_packWalls!`, `_observeWall!`; developer notes §1, "Two merges", and §10, "A full model"):

- The measure of two sources k and l is 2 maxᵢ|Re yₖᴴAᵢyₗ| over every underlying constraint i of every family, with yₖ = μₖA⁻¹ŵₖ the scaled fields (`crossPairings!`): what superposing the two moves the point errors by, in the constraints' own units. It is divided by nothing.
- A pair may be packed where that is at most `packTolerance`, by default `feasTolerance`, for which the playground gives its policy's `deflation`: **10⁻⁶**; and where the gap term's move is at most `gapTolerance`·|D|: 10⁻⁷|D|. The packs are the colour classes of the graph of the refused pairs, each class within the same two bounds as a whole.
- It is tried where a new source finds the model full, and only there (since 2026-12-10; before that at every consolidation, where it "was paid for where nothing was short": sources that a program then needed apart were merged late in a solve, with most of the capacity empty). Then the model grows where it may, and then its weakest source is replaced.
- A pack is one source, a column of every solve; its constituents' directions stay in the model's memory of directions on the host (16 columns in the playground's policy), so that a wall met in the pack's blind spot can dissolve it. Where the constituents fill that memory the model grows, its sources' capacity with its memory, or the packs are frozen.
- The notes record that on every coupled instance of their measurements the budgets refused every pair.

**What was run.** `faceSources.jl` defines `_packingReport` again in the session with the two bounds of its test replaced, and nothing else:

- `--pack=θ`: the package's measure at another magnitude (`--packGap=γ` for the gap term's bound; unbounded unless given). With the package's own two numbers the six cases are solved as they are shipped, to the count of every column of the table below: the hook changes nothing else.
- `--packRelative=ρ`: the pairing over the two fields' own, maxᵢ|Re yₖᴴAᵢyₗ| / √(maxᵢ|yₖᴴAᵢyₖ| · maxᵢ|yₗᴴAᵢyₗ|), at most ρ: the overlap of two fields as the constraints see them, whatever the fields' sizes. This normalization is this study's choice, not the package's and not one that Sean specified; for constraints whose quadratic parts are indefinite it can exceed one (the lifted programs: up to 1.07). A class has no bound of its own here, and the gap term's move none.
- `--packFrom=2`: the merge first. Before a source goes in, where the model holds two or more, its compaction with packing is tried (`consolidateWalls!` with `pack = true`, as a full model's), so that a column is added to what the merge has left.
- `--packValue=κ`: the package's second bound in another scale. A pack, and a class as a whole, may move the gap term by at most κ times the barrier's energy at the point (the sum of the sources' own energies, half the trace of the report's `energyOffsets`); 0.1 is the fraction of a stage's own test.
- `--packOnly`: the merge first as the package's packing alone (`_packWalls!`), without the truncation and the memory's consolidation that its compaction makes with it. `--packUntilBlind`: the merge first only until a wall direction falls in a pack's blind spot (the package's `_dissolveBlindSpots!`, wrapped to say what it saw), then at a full model only.
- `--blockSteps=M` and `--sameWall`: no merge, a later rank-up. The solve adds a source after two blocked steps in a row (`InnerPolicy.blockSteps`); with `--blockSteps=M` after M; with `--sameWall` after the policy's two, and only where the wall along which it would add is the one along which it would have added the time before.
- `--trace`: a solve's passes (stage, steps, walls, sources, the barrier's energy, the decrement, the best certified dual) with the packs made between them, each with its pairs' largest measure and its move of the gap term over the barrier's energy. Cases `jointS..T` and `ownS..T` are `dependentConstraints.jl`'s programs of those seeds at the width 10⁻⁵ from their first start, with `nN` after the name at N variables for 12; they start with the script's callback on the checks, so the source's rule can act on them.

The solves are from the campaign's start, with the default bracket, one process on the performance cores (logical 0 to 15) while a research agent's Julia processes ran on the efficiency cores (16 to 23): each record's sheet says "other Julia process(es) running", and the seconds are timings in that sense only.

**The magnitude.** The merge tried before every source (`--packFrom=2`), the sums; a cell is outer passes, steps, walls at the end, seconds:

| the merge, tried before every source | sum21: outer passes, steps, walls at the end, seconds | sum81 | sum129 | sum128 | sum256 | sum257 |
|---|---|---|---|---|---|---|
| as shipped: pairings at most 10⁻⁶, where a source finds the model full | 17, 93, 12, 0.68 | 32, 140, 24, 7.26 | 25, 129, 20, 3.58 | 20, 106, 13, 1.71 | not converged, 222 s | not converged, 169 s |
| the same two bounds through the hook | 17, 93, 12, 0.75 | 32, 140, 24, 7.79 | 25, 129, 20, 3.89 | 20, 106, 13, 1.86 | not converged, 222 s | not converged, 169 s |
| relative 0.03 | 17, 97, 12, 0.69 | 36, 148, 12, 2.00 | 34, 145, 10, 2.11 | 20, 104, 8, 0.99 | 42, 173, 9, 4.86 | 94, 349, 15, 23.3 |
| relative 0.05 | 17, 98, 10, 0.42 | 46, 171, 8, 1.24 | 34, 154, 6, 1.25 | 20, 106, 6, 0.96 | 39, 165, 7, 2.96 | 146, 527, 12, 47.0 |
| relative 0.1 | 17, 90, 6, 0.32 | 48, 183, 6, 1.37 | 33, 149, 6, 1.27 | 19, 99, 7, 1.30 | 56, 219, 4, 5.79 | 106, 379, 7, 29.1 |
| relative 0.2 | 19, 99, 5, 0.25 | 47, 180, 4, 1.02 | 33, 150, 5, 1.31 | 32, 154, 3, 0.93 | 89, 323, 6, 5.94 | 109, 384, 3, 22.3 |
| relative 0.3 | 23, 104, 5, 0.91 | 47, 183, 5, 2.34 | 34, 153, 4, 1.54 | 38, 172, 7, 2.48 | 97, 354, 8, 14.2 | 121, 418, 6, 27.6 |

**When it is tried:**

| when the merge is tried | sum21: outer passes, steps, walls at the end, seconds | sum81 | sum129 | sum128 | sum256 | sum257 |
|---|---|---|---|---|---|---|
| relative 0.3, where a source finds the model full (12, grown to 24) | 17, 93, 12, 0.74 | 35, 151, 19, 3.45 | 26, 139, 12, 2.59 | 20, 106, 7, 1.92 | 50, 211, 24, 22.2 | 103, 393, 24, 59.5 |
| relative 0.3, before every source (from 2) | 23, 104, 5, 0.91 | 47, 183, 5, 2.34 | 34, 153, 4, 1.54 | 38, 172, 7, 2.48 | 97, 354, 8, 14.2 | 121, 418, 6, 27.6 |
| relative 0.1, before every source (from 2) | 17, 90, 6, 0.32 | 48, 183, 6, 1.37 | 33, 149, 6, 1.27 | 19, 99, 7, 1.30 | 56, 219, 4, 5.79 | 106, 379, 7, 29.1 |

**With another source at the rank-up** (`noisy`: the refused check's own vector w with noise of η times its norm, then one inverse solve, A⁻¹(w + ηz/√n) for z of random signs; Sean's proposal of that day: "I would guess that the exact eigenvector + some noise followed by another inverse solve would also be a good wall source; the idea is much the same as the sign flip". Section 5's `field` is the noise alone, A⁻¹z). The merge is before every source:

| the source where a check refused a trial, and the merge before every source | sum21: outer passes, steps, walls at the end, seconds | sum81 | sum129 | sum128 | sum256 | sum257 |
|---|---|---|---|---|---|---|
| noise 0.1, relative 0.3 | 19, 91, 5, 0.33 | 56, 219, 5, 2.13 | 38, 174, 4, 1.65 | 66, 298, 4, 2.34 | 44, 195, 6, 4.62 | 35, 151, 6, 3.68 |
| noise 1, relative 0.3 | 18, 98, 4, 0.33 | 27, 124, 6, 2.51 | 25, 119, 6, 1.56 | 25, 123, 5, 1.43 | 26, 131, 5, 2.87 | 29, 118, 3, 2.93 |
| the noise alone (`field`), relative 0.3 | 22, 102, 4, 0.35 | 21, 102, 5, 0.74 | 21, 97, 8, 2.76 | 24, 111, 5, 1.35 | 22, 101, 6, 2.64 | 22, 117, 6, 2.63 |
| noise 0.3, relative 0.2 | 19, 96, 4, 0.37 | 48, 188, 5, 2.02 | 50, 203, 4, 3.21 | 49, 222, 5, 1.97 | 42, 177, 4, 4.18 | 38, 163, 6, 3.89 |
| noise 1, relative 0.2 | 18, 99, 6, 0.26 | 18, 88, 5, 0.63 | 23, 110, 6, 1.34 | 20, 114, 5, 1.14 | 30, 138, 8, 3.76 | 26, 111, 5, 2.92 |
| noise 3, relative 0.2 | 17, 93, 5, 0.31 | 19, 92, 7, 0.87 | 20, 100, 5, 1.38 | 21, 102, 11, 2.34 | 18, 82, 5, 1.33 | 17, 86, 6, 1.61 |
| the noise alone (`field`), relative 0.2 | 22, 107, 10, 0.53 | 17, 83, 6, 0.74 | 23, 114, 6, 2.28 | 19, 99, 6, 0.96 | 18, 88, 7, 2.04 | 17, 92, 6, 1.94 |
| noise 1, no merge but the package's | 17, 94, 12, 0.84 | 18, 94, 12, 1.51 | 23, 104, 16, 2.99 | 20, 104, 16, 2.40 | 21, 99, 14, 3.30 | 17, 87, 13, 3.14 |
| `field`, four sources at most and no merge (section 5) | 17, 78, 4, 0.20 | 17, 84, 4, 0.57 | 20, 100, 4, 1.10 | 18, 95, 4, 0.83 | 13, 77, 4, 1.32 | 14, 86, 4, 1.70 |

**The rule that Sean had after those tables** ("Something like the noise add this with eager packing (maybe relative 0.2) is probably about right"; what the runs on other programs make of its trigger is further down): `noisy` at noise 1 with the merge before every source, by the relative bound, the eight cases:

| `noisy` with noise 1, the merge before every source at | sum21: outer passes, steps, walls at the end, seconds | sum81 | sum129 | sum128 | sum256 | sum257 | cut32: outer passes, steps, walls at the end | lifted5 |
|---|---|---|---|---|---|---|---|---|
| relative 0.05 | 17, 95, 8, 0.56 | 19, 96, 9, 0.89 | 23, 108, 11, 2.30 | 20, 101, 10, 1.53 | 21, 105, 7, 2.11 | 17, 83, 8, 1.88 | 27, 106, 5 | 20, 146, 7 |
| relative 0.1 | 17, 88, 6, 0.31 | 23, 110, 6, 0.87 | 23, 109, 9, 2.39 | 20, 97, 14, 1.86 | 27, 122, 8, 3.16 | 18, 88, 7, 2.71 | 27, 106, 5 | 20, 146, 7 |
| relative 0.2 | 18, 99, 6, 0.26 | 18, 88, 5, 0.63 | 23, 110, 6, 1.34 | 20, 114, 5, 1.14 | 30, 138, 8, 3.76 | 26, 111, 5, 2.92 | 26, 102, 5 | 20, 146, 7 |
| relative 0.3 | 18, 98, 4, 0.33 | 27, 124, 6, 2.51 | 25, 119, 6, 1.56 | 25, 123, 5, 1.43 | 26, 131, 5, 2.87 | 29, 118, 3, 2.93 | 27, 104, 6 | 22, 176, 6 |
| relative 0.5 | 28, 125, 7, 0.86 | 38, 159, 5, 2.08 | 31, 126, 4, 1.31 | 33, 144, 8, 0.98 | 34, 150, 4, 2.71 | 32, 141, 3, 5.93 | 27, 107, 4 | 15, 110, 7 (**stalled**) |
| as shipped (the package's two bounds through the hook) | 17, 93, 12, 0.75 | 32, 140, 24, 7.79 | 25, 129, 20, 3.89 | 20, 106, 13, 1.86 | not converged, 222 s | not converged, 169 s | 24, 90, 6 | 20, 128, 7 |

At 0.2, from six starts (and the same source with the measure at the package's trigger, which the last part of this section comes to):

| sum | the rule | the six starts | outer passes | steps | walls at the end | seconds | of them to the end of the gap's part |
|---|---|---|---|---|---|---|---|
| sum256 | `noisy` at noise 1, the merge before every source at 0.2 | 6 converged | 19 to 35 | 85 to 180 | 4 to 12 | 1.70 to 7.08 | 1.28 to 6.64 |
| sum256 | `noisy` at noise 3, the same merge | 6 converged | 15 to 32 | 82 to 135 | 5 to 16 | 1.46 to 7.63 | 1.22 to 3.54 |
| sum256 | `noisy` at noise 1, the relative measure at 0.2 at a full model (the package's trigger) | 6 converged | 17 to 21 | 87 to 100 | 8 to 12 | 2.54 to 4.16 | 2.13 to 3.61 |
| sum256 | `field`, four sources at most and no merge (section 5) | 6 converged | 13 to 14 | 70 to 87 | 4 | 1.28 to 1.58 | 1.22 to 1.40 |
| sum257 | `noisy` at noise 1, the merge before every source at 0.2 | 6 converged | 22 to 56 | 105 to 229 | 4 to 8 | 1.55 to 5.49 | 1.37 to 3.37 |
| sum257 | `noisy` at noise 3, the same merge | 6 converged | 15 to 27 | 86 to 116 | 5 to 8 | 1.72 to 2.60 | 1.57 to 2.28 |
| sum257 | `noisy` at noise 1, the relative measure at 0.2 at a full model (the package's trigger) | 6 converged | 16 to 21 | 83 to 107 | 7 to 15 | 2.80 to 3.89 | 2.05 to 3.50 |
| sum257 | `field`, four sources at most and no merge (section 5) | 6 converged | 14 to 18 | 75 to 97 | 4 | 1.57 to 1.70 | 1.45 to 1.59 |

At 0.2, the larger sums, and the same with the counts of section 7:

| sum | noise 1, the counts as they are: outer passes, steps, walls at the end, seconds | of them the line search's checks | noise 1, the counts by the structure: the same | the line search's checks | counts by the structure, of them left open | noise 3, the counts by the structure | the line search's checks | counts by the structure, of them left open |
|---|---|---|---|---|---|---|---|---|
| sum513 | 35, 153, 4, 5.59 | 3.05 (23 ms each) | 16, 82, 4, 3.45 | 1.85 (26 ms each) | 7, 0 | 25, 116, 7, 5.02 | 2.67 (26 ms each) | 9, 0 |
| sum1025 | 29, 133, 6, 15.1 | 10.6 (93 ms each) | 46, 201, 7, 17.9 | 8.96 (49 ms each) | 8, 0 | 28, 115, 7, 14.7 | 6.73 (64 ms each) | 8, 0 |
| sum2049 | 46, 208, 10, 60.5 | 51.2 (238 ms each) | 25, 107, 5, 13.3 | 7.05 (74 ms each) | 8, 0 | 40, 147, 9, 43.2 | 20.9 (161 ms each) | 8, 0 |

**Seven more programs** (the clocks' other cases: a knapsack of 12, level two of 1, …, k for k of 3 and 6 to 8, and the two programs of dependent families; `own` and `joint` start without the script's hook on the checks, so the source's rule cannot act on them and only the merge does):

| program | as shipped: outer passes, steps, walls at the end (seconds for lifted6 to lifted8) | the merge before every source at 0.2: outer passes, steps, walls at the end (seconds for lifted6 to lifted8) | `noisy` at noise 1, the merge before every source at 0.2: outer passes, steps, walls at the end (seconds for lifted6 to lifted8) | `noisy` at noise 3, the same merge: outer passes, steps, walls at the end (seconds for lifted6 to lifted8) |
|---|---|---|---|---|
| knap12 | 19, 77, 2 | 19, 82, 3 | 18, 82, 3; 1 sources of 5 by the rule | 18, 79, 3; 1 sources of 5 by the rule |
| lifted3 | 11, 65, 2 | 11, 65, 2 | 11, 65, 2; 0 sources of 5 by the rule | 11, 65, 2; 0 sources of 5 by the rule |
| own | 13, 115, 11 | 14, 144, 11 | 14, 144, 11; 0 sources of 18 by the rule | 14, 144, 11; 0 sources of 18 by the rule |
| joint | 13, 136, 11 | 55, 3291, 11 | 55, 3291, 11; 0 sources of 37 by the rule | 55, 3291, 11; 0 sources of 37 by the rule |
| lifted6 | 45, 302, 14, 57.6 | 51, 311, 14, 58.8 | 51, 311, 14, 61.0; 6 sources of 30 by the rule | 51, 311, 14, 59.2; 6 sources of 30 by the rule |
| lifted7 | 21, 162, 24, 41.4 | 23, 192, 24, 48.9 | 23, 192, 24, 50.6; 0 sources of 28 by the rule | 23, 192, 24, 50.3; 0 sources of 28 by the rule |
| lifted8 | 20, 175, 24, 143.2 | 22, 194, 24, 111.0 | 22, 194, 24, 115.6; 0 sources of 37 by the rule | 22, 194, 24, 124.0; 0 sources of 37 by the rule |

The four of them that the merge moves, by its magnitude and by when it is tried (the merge alone; with the packing's own line: how many of the compactions tried packed anything):

| the merge | own: outer passes, steps, walls at the end | joint: outer passes, steps, walls at the end | lifted6: outer passes, steps, walls at the end | lifted7: outer passes, steps, walls at the end |
|---|---|---|---|---|
| as shipped | 13, 115, 11 | 13, 136, 11 | 45, 302, 14 | 21, 162, 24 |
| the relative measure at 0.2, at a full model (the package's trigger) | 13, 115, 11; no compaction tried | 18, 138, 11; packs made in 2 of 2 compactions | 45, 302, 14; nothing packed in the one compaction | 21, 162, 24; nothing packed in the one compaction |
| before every source, at 0.05 | 14, 127, 11; packs made in 4 of 16 compactions | 14, 125, 11; packs made in 5 of 16 compactions | 51, 311, 14; nothing packed in 40 compactions | 24, 176, 24; packs made in 2 of 29 compactions |
| before every source, at 0.1 | 15, 115, 9; packs made in 7 of 13 compactions | 16, 133, 11; packs made in 7 of 27 compactions | 51, 311, 14; nothing packed in 40 compactions | 24, 176, 24; packs made in 2 of 29 compactions |
| before every source, at 0.2 | 14, 144, 11; packs made in 10 of 17 compactions | 55, 3291, 11; packs made in 15 of 44 compactions | 51, 311, 14; nothing packed in 40 compactions | 23, 192, 24; packs made in 4 of 30 compactions |
| once the model holds eight, at 0.2 | 13, 150, 10; packs made in 6 of 8 compactions | 40, 824, 11; packs made in 13 of 40 compactions | 51, 311, 14; nothing packed in 34 compactions | 22, 169, 24; packs made in 3 of 21 compactions |
| before every source, at 0.2, a pack's move of the gap term at most 0.1 of the barrier's energy | 14, 144, 11; packs made in 10 of 17 compactions | 22, 738, 10; packs made in 10 of 22 compactions | 51, 311, 14; nothing packed in 40 compactions | 23, 192, 24; packs made in 4 of 30 compactions |

`joint`'s family: the eighteen programs of `dependentConstraints.jl`'s set at the width 10⁻⁵, seeds 3 to 20, from their first start (`joint` above is the seed 7; the seconds are left out: the first solve of a record carries its compilation, and the first count under the margin compiles for some twenty seconds in whichever solve meets it):

| the merge | converged | steps: median | least to most | all together | walls at the end | compactions that pack | sources replaced in a full model |
|---|---|---|---|---|---|---|---|
| as shipped | 18 of 18 | 103 | 81 to 148 | 1900 | 9 to 11 | – | – |
| the relative measure at 0.2, at a full model (the package's trigger) | 18 of 18 | 103 | 81 to 148 | 1902 | 9 to 11 | 2 of 2 | 0 |
| `noisy` at noise 1, no merge but the package's | 18 of 18 | 102.5 | 81 to 148 | 1892 | 9 to 11 | – | – |
| `noisy` at noise 1, the relative measure at 0.2 at a full model | 18 of 18 | 102.5 | 81 to 148 | 1894 | 9 to 11 | 2 of 2 | 0 |
| the same, a source only where the solve asks along the same wall twice in a row | 17 of 18; 1 at the step budget | 139.5 | 75 to 15000 | 19157 | 2 to 11 | 0 of 0 | 0 |
| before every source: nothing may pack (the compaction alone) | 18 of 18 | 102 | 82 to 148 | 1908 | 9 to 11 | 0 of 237 | 2 |
| before every source, at 0.05 | 15 of 18; 2 ended in the polish; 1 at the method's resolution | 116.5 | 83 to 387 | 2481 | 4 to 11 | 102 of 330 | 1 |
| before every source, at 0.1 | 13 of 18; 1 ended `failure` (a guarded step failed); 1 ended in the polish; 2 at the method's resolution; 1 at the step budget | 135 | 85 to 15000 | 19108 | 4 to 11 | 125 of 431 | 27 |
| before every source, at 0.2 | 15 of 18; 1 ended `failure` (a guarded step failed); 2 ended in the polish | 151 | 85 to 3291 | 6202 | 5 to 11 | 195 of 402 | 26 |
| before every source, at 0.2, a pack's move of the gap term at most 0.1 of the barrier's energy | 16 of 18; 1 ended `failure` (a guarded step failed); 1 ended in the polish | 146.5 | 85 to 738 | 3262 | 5 to 11 | 183 of 350 | 14 |
| the same, by the packing alone (no truncation with it) | 16 of 18; 1 ended `failure` (a guarded step failed); 1 ended in the polish | 144 | 85 to 1647 | 4717 | 5 to 11 | 182 of 417 | 38 |
| the same (with the truncation), until a wall direction falls in a pack's blind spot | 15 of 18; 3 at the method's resolution | 115 | 85 to 1324 | 3409 | 8 to 11 | 72 of 147 | 5 |

The eight cases with the noisy source, by where the merge is tried:

| the rule | sum21: outer passes, steps, walls at the end, seconds | sum81 | sum129 | sum128 | sum256 | sum257 | cut32: outer passes, steps, walls at the end | lifted5 | the six sums together: steps; walls at the end; seconds |
|---|---|---|---|---|---|---|---|---|---|
| `noisy` at noise 1, no merge but the package's (which packs nothing) | 17, 94, 12, 0.84 | 18, 94, 12, 1.51 | 23, 104, 16, 2.99 | 20, 104, 16, 2.40 | 21, 99, 14, 3.30 | 17, 87, 13, 3.14 | 27, 105, 7 | 20, 128, 7 | 582; 83; 14.2 |
| `noisy` at noise 1, the relative measure at 0.2 where a source finds the model full (the package's trigger) | 17, 94, 12, 0.88 | 18, 94, 12, 1.63 | 23, 105, 13, 2.81 | 20, 101, 14, 2.37 | 21, 98, 10, 3.23 | 17, 87, 8, 3.67 | 27, 105, 7 | 20, 128, 7 | 579; 69; 14.6 |
| `noisy` at noise 1, the merge before every source at 0.2 | 18, 99, 6, 0.26 | 18, 88, 5, 0.63 | 23, 110, 6, 1.34 | 20, 114, 5, 1.14 | 30, 138, 8, 3.76 | 26, 111, 5, 2.92 | 26, 102, 5 | 20, 146, 7 | 660; 35; 10.0 |
| the same with a pack's move of the gap term bounded by 0.1 of the barrier's energy | 18, 99, 6, 0.23 | 18, 88, 5, 0.56 | 23, 110, 6, 1.24 | 20, 114, 5, 1.10 | 30, 138, 8, 3.56 | 26, 111, 5, 2.65 | 27, 106, 5 | 20, 146, 7 | 660; 35; 9.3 |
| `noisy` at noise 1, the relative measure at 0.2 at a full model, a source after 4 blocked steps in a row (the policy's: 2) | 19, 87, 4, 0.24 | 18, 97, 4, 0.64 | 27, 135, 9, 2.56 | 23, 124, 7, 1.65 | 25, 134, 12, 5.31 | 20, 100, 6, 2.50 | 26, 137, 4 | 38, 905, 10 | 677; 42; 12.9 |
| the same, after 8 | 21, 115, 3, 0.21 | 27, 166, 7, 0.89 | 39, 191, 8, 2.45 | 38, 204, 3, 1.40 | 25, 152, 8, 3.29 | 28, 159, 9, 3.20 | 37, 371, 3 | 63, 4922, 9 | 987; 38; 11.4 |
| the same, after the policy's 2 and only where the solve asks for a source along the same wall twice in a row (`--sameWall`) | 30, 126, 6, 0.27 | 16, 75, 4, 0.32 | 23, 124, 9, 2.17 | 23, 131, 11, 2.43 | 23, 124, 10, 3.07 | 29, 132, 10, 3.92 | 26, 123, 4 | 30, 235, 5 | 712; 50; 12.2 |

The larger sums, the same two triggers:

| the rule (counts with the small set emptied, section 7) | sum513: outer passes, steps, walls at the end, seconds; the model | sum1025 | sum2049 |
|---|---|---|---|
| `noisy` at noise 1, the relative measure at 0.2 at a full model | 15, 78, 12, 5.19; grew 0 times, replaced 0 | 23, 118, 14, 15.4; grew 1 times, replaced 0 | 16, 85, 12, 20.1; grew 0 times, replaced 0 |
| `noisy` at noise 1, the merge before every source at 0.2 | 16, 82, 4, 3.49; grew 1 times, replaced 0 | 46, 201, 7, 18.0; grew 1 times, replaced 0 | 25, 107, 5, 13.4; grew 1 times, replaced 0 |

- **On five of the seven further programs the source's rule has nothing to act on, and what moves them is the merge.** `own` and `joint` start without the script's callback on the checks, and lifted3, lifted7 and lifted8 have no refused check for the rule: for those five the merge alone and the merge with either noise are one solve. Where the rule replaces six sources of lifted6 the steps are the same, and it replaces one of knap12's five. lifted3 is as shipped. knap12 takes 79 to 82 steps for 77. Level two of 6, 7 and 8 takes 311, 192 and 194 steps for 302, 162 and 175, 3 to 19% more. `own` takes 144 steps for 115. And **`joint` takes 3 291 steps for 136**: 15 of its 44 compactions pack, the model fills all the same, and 8 sources are replaced.
- **The seconds of `own` in those records are no measure of the merge.** It is the first two-block program of its process and carries its compilation: some twenty seconds in the first count under the margin alone (22.9 s in one call in one record; in another, the 250 such counts of a later solve take 1.1 s together). Solved twice in one process, the second solve takes 1.28 s as shipped and 3.11 s under the merge at 0.2: 144 steps for 115, 196 checks for 121, twelve counts under the margin, and 17 compactions, which the ledger does not hold.
- **By the magnitude and the trigger, `joint` alone.** Before every source it takes 125 and 133 steps at 0.05 and 0.1 and 3 291 at 0.2; at 0.2, 824 where the merge waits until the model holds eight, and 138 where it is tried at a full model, the package's trigger, where the other three are as shipped. Level two of 6 packs nothing at any of these bounds (its pairs' measure is 0.27 at least) and still takes 311 steps for 302 with the compaction before every source.
- **But no bound is safe for its family.** The eighteen programs of `dependentConstraints.jl`'s set at this width all converge as shipped, in 81 to 148 steps, with 9 to 11 walls at the end of a capacity of 11, in twelve variables. With the merge before every source at 0.05 three of them do not converge: two end in the feasibility phase and one at the method's resolution. At 0.1 five do not (one runs to its budget of 15 000 steps, two end at the resolution, one in the polish and one `failure`), and at 0.2 three (two in the polish and one `failure`; `joint` converges in its 3 291 steps): a smaller bound is not a safer one. With the gap term's move bounded (below) at 0.2, two do not: one ends `failure` and one in its polish, and the eighteen take 3 262 steps for 1 900.
- **The compaction is not what hurts them; the packs are.** With the merge before every source and a bound of zero, under which nothing packs, the eighteen converge in 1 908 steps for the 1 900 as shipped. And with the packing alone before every source (`--packOnly`: the package's `_packWalls!`, without the truncation and the memory's consolidation of its compaction), under the bounded merge at 0.2, the same two programs fail and one solve takes 1 647 steps.
- **What a pack does to such a solve, from the solves' traces** (`--trace`):
  1. *A late pack moves the dual's value by far more than its stage resolves.* In `joint` at 0.2 the three packs made at stage 8, where the barrier's energy is 4 × 10⁻⁸, move the gap term by 74 to 127 times that energy; one at stage 9 by 5 300 times its stage's, one at stage 10 by 1 500. A stage's test is of a tenth of the energy. The solve is thrown back by two stages while the barrier stays where it is, and crawls: 3 182 of its 3 291 steps come after the first such pack. The package bounds this move, by 10⁻⁷|D|, and the relative runs had left that bound out. Set against the barrier's energy (`--packValue=0.1`: a pack, and a class as a whole, may move the gap term by a tenth of it), it takes `joint` from 3 291 steps to 738, and it changes no step of the six sums, whose packs move the gap term by 0.03 to 0.09 of the energy.
  2. *A pack is one column where the program needs two.* With that bound `joint` still takes 738 steps. Its packed model holds 10 columns through stages 7 to 9 with the best certified dual 2.2 to 2.6 × 10⁻⁶ above the optimum (the shipped solve, which holds 10 or 11 unpacked sources from the third stage on, is within 6 × 10⁻⁸ of it at stage 8); the stages' tests pass, since the solve has converged for the model it has; inner solves then run to their budget of 200 steps, and the value falls to the optimum's when an eleventh source goes in at pass 17. A pack takes a column that such a program needs, and its members' weights are fixed against each other. In the solve without the bound, 8 of the 37 wall directions that the model took in fell in a pack's blind spot, and 3 packs were dissolved; the model had no room for the others' members.
  3. *The feasibility phase fails on a packed model.* joint9 under the bounded merge reaches the optimum's dual with five columns of eleven sources and ends `failure` (a guarded step failed, with two checks of the polish in its ledger and the kept moment's residual at 2); joint14 ends in the polish, as joint4 and joint18 do at 0.05.
- **The package's own sign of a wrong pack is no sufficient guard.** It dissolves a pack when a wall direction has half its weight or more in the pack's blind spot, room permitting. With the merge before every source only until the first such direction (`--packUntilBlind`), `joint` meets one at stage 4 (a blind weight of 0.77; one pack dissolved), and the solve ends at the method's resolution with a certified dual of −0.0099657 for −0.0099993. Of the family's eighteen under that guard fifteen converge, in 3 409 steps together for 1 900, and three end at the method's resolution (`joint` among them); a wall direction falls in a pack's blind spot in every one of the eighteen solves, one to six times.
- **What is safe is the package's own trigger.** With the relative measure at 0.2 and the merge tried where a source finds the model full, the four programs are as shipped or within two steps of it and the eighteen of the family take 1 902 steps for 1 900. With the noisy source too they take 1 894 (the source's rule acts four times in the eighteen solves), with the noisy source and the merge as shipped 1 892, and all converge. The seven further programs under the noisy source with that trigger: lifted3, `own`, lifted6 and lifted7 take their shipped steps and `joint` 138 for 136 (two compactions at its full model, both of which pack); knap12 takes 82 for 77, the rule replacing one of its three sources; and lifted8, the one program here whose model stays full (24 sources after its one growth, and sources replaced), takes 192 steps for 175. There the test packs two pairs, at measures of 0.196 and 0.198, and ten sources are replaced for eight; with the bound at 0.15, under which neither pair packs, the solve is as shipped to the count (175 steps, 210 checks). So safe here means that every program converges, not that a pack is free: at the package's own trigger a pack is made where the alternative is a source replaced, and on lifted8 it costs a tenth more steps.
- **And the noisy source alone carries the sums' convergence.** With it and that trigger the eight cases converge: the six sums in 87 to 105 steps, 579 together for the 660 of the merge before every source, with 8 to 14 walls at the end for 5 to 8, in 14.6 s for 10.0. With no merge but the package's own, which packs nothing, the eight converge as well: the six sums in 87 to 104 steps, 582 together, with 12 to 16 walls, in 14.2 s. The relative measure at the package's trigger acts on the four larger of them only, where the model fills, and takes their walls from 13 to 16 to 8 to 14. The sums of 513, 1 025 and 2 049 variables take 78, 118 and 85 steps with 12 to 14 walls, in 5.2, 15.4 and 20.1 s; with the merge before every source 82, 201 and 107 steps with 4 to 7 walls, in 3.5, 18.0 and 13.4 s. In two of those three solves the model of twelve never fills, so no merge is tried at all. From six starts each (a quiet machine), sum257 takes 83 to 107 steps with 7 to 15 walls, in 2.8 to 3.9 s, and sum256 87 to 100 steps with 8 to 12 walls, in 2.5 to 4.2 s: twelve of twelve, and a narrower spread than the merge before every source has from the same starts (85 to 229 steps, 1.6 to 7.1 s).
- **A later rank-up is the same trade without a pack.** The solve adds a source after two blocked steps in a row (`InnerPolicy.blockSteps`; a step is blocked when its cap or its check shortened it), or at once where no trial of a step was taken. With four (`--blockSteps=4`), the noisy source and the measure at the package's trigger, the six sums end with 4 to 12 walls for 8 to 14 (four sources in all at 21 and at 81 variables), in 677 steps together for 579 and 12.9 s for 14.6; cut32 takes 137 steps for 105; and lifted5 takes 905 for 128. With eight the six sums take 987 steps with 3 to 9 walls, cut32 371 steps for 105, and lifted5 4 922, in 220 s. With the policy's two and a source only where the solve asks for one along the same wall twice in a row (`--sameWall`) the six sums take 712 steps with 4 to 11 walls, in 12.2 s, cut32 123 steps and lifted5 235. And of the family's eighteen that rule leaves one at its budget of 15 000 steps, and the other seventeen take 4 157 steps for their 1 813 as shipped, with 2 to 11 walls. A rule that keeps the model small without asking whether the program needs the source costs the programs that do, whichever rule it is: the early pack, the limit of section 5, the later rank-up.
- **So the merge before every source buys the smaller model, not the convergence**: at 2 049 variables 5 walls for 12, and 125 ms a step for 237. That is what a merge is for in a program whose solves are large; and as the package's pack is built (one rigid column, undone only where the model has room) it cannot be tried before every source on a program that needs its sources apart.

The two other programs of the eight, under every rule above (outer passes, steps, walls at the end; their seconds carry their compilation and are left out):

| the merge | cut32: outer passes, steps, walls at the end | lifted5 |
|---|---|---|
| as shipped: pairings at most 10⁻⁶, where a source finds the model full | 24, 90, 6 | 20, 128, 7 |
| the same two bounds through the hook | 24, 90, 6 | 20, 128, 7 |
| relative 0.03 | 24, 91, 5 | 20, 146, 7 |
| relative 0.05 | 24, 91, 5 | 20, 146, 7 |
| relative 0.1 | 25, 95, 5 | 20, 146, 7 |
| relative 0.2 | 26, 99, 6 | 20, 146, 7 |
| relative 0.3 | 29, 126, 5 | 22, 176, 6 |
| relative 0.3, where a source finds the model full (12, grown to 24) | 24, 90, 6 | 20, 128, 7 |
| relative 0.3, before every source (from 2) | 29, 126, 5 | 22, 176, 6 |
| relative 0.1, before every source (from 2) | 25, 95, 5 | 20, 146, 7 |
| noise 0.1, relative 0.3 | 30, 114, 6 | 22, 176, 6 |
| noise 1, relative 0.3 | 27, 104, 6 | 22, 176, 6 |
| the noise alone (`field`), relative 0.3 | 25, 97, 5 | 22, 176, 6 |
| noise 0.3, relative 0.2 | 25, 93, 5 | 20, 146, 7 |
| noise 1, relative 0.2 | 26, 102, 5 | 20, 146, 7 |
| noise 3, relative 0.2 | 25, 99, 5 | 20, 146, 7 |
| the noise alone (`field`), relative 0.2 | 25, 97, 5 | 20, 146, 7 |
| noise 1, no merge but the package's | 27, 105, 7 | 20, 128, 7 |
| `field`, four sources at most and no merge (section 5) | 24, 89, 4 | 12, 49, 4 (**resolution**) |

How the model was packed, for the sum of 257 and for lifted5:

| the merge | case | sources added | compactions tried | of them packed | the largest class | the measure among the pairs offered | sources at the end: their pack sizes | the model grew | sources replaced |
|---|---|---|---|---|---|---|---|---|---|
| the same two bounds through the hook | lifted5 | 14 | 0 | 0 | 0 | – | 7: 1, 1, 1, 1, 1, 1, … | 0 | 0 |
| relative 0.03 | sum257 | 83 | 81 | 56 | 3 | 5.7 × 10⁻⁴ to 1 | 15: 39, 14, 4, 3, 3, 3, … | 1 | 0 |
| relative 0.03 | lifted5 | 14 | 17 | 1 | 2 | 4.9 × 10⁻¹³ to 1 | 7: 2, 1, 1, 1, 1, 1, … | 0 | 0 |
| relative 0.05 | sum257 | 121 | 132 | 78 | 3 | 9.5 × 10⁻⁴ to 1 | 12: 19, 8, 6, 4, 3, 3, … | 1 | 13 |
| relative 0.05 | lifted5 | 14 | 17 | 1 | 2 | 4.9 × 10⁻¹³ to 1 | 7: 2, 1, 1, 1, 1, 1, … | 0 | 0 |
| relative 0.1 | sum257 | 101 | 100 | 73 | 3 | 0.00151 to 1 | 7: 54, 26, 7, 6, 4, 2, … | 1 | 1 |
| relative 0.1 | lifted5 | 14 | 17 | 1 | 2 | 4.9 × 10⁻¹³ to 1 | 7: 2, 1, 1, 1, 1, 1, … | 0 | 0 |
| relative 0.2 | sum257 | 102 | 100 | 79 | 6 | 0.002 to 1 | 3: 18, 7, 1 | 1 | 0 |
| relative 0.2 | lifted5 | 14 | 17 | 1 | 2 | 4.9 × 10⁻¹³ to 1 | 7: 2, 1, 1, 1, 1, 1, … | 0 | 0 |
| relative 0.3 | sum257 | 110 | 114 | 77 | 3 | 0.00578 to 1 | 6: 70, 13, 9, 9, 1, 1 | 1 | 5 |
| relative 0.3 | lifted5 | 16 | 19 | 2 | 2 | 4.9 × 10⁻¹³ to 1.03 | 6: 1, 1, 1, 1, 1, 1 | 1 | 0 |
| relative 0.3, where a source finds the model full (12, grown to 24) | sum257 | 83 | 24 | 11 | 12 | 1.1 × 10⁻⁴ to 1 | 24: 33, 5, 3, 3, 1, 1, … | 1 | 13 |
| relative 0.3, where a source finds the model full (12, grown to 24) | lifted5 | 14 | 0 | 0 | 0 | – | 7: 1, 1, 1, 1, 1, 1, … | 0 | 0 |
| relative 0.3, before every source (from 2) | sum257 | 110 | 114 | 77 | 3 | 0.00578 to 1 | 6: 70, 13, 9, 9, 1, 1 | 1 | 5 |
| relative 0.3, before every source (from 2) | lifted5 | 16 | 19 | 2 | 2 | 4.9 × 10⁻¹³ to 1.03 | 6: 1, 1, 1, 1, 1, 1 | 1 | 0 |
| relative 0.1, before every source (from 2) | sum257 | 101 | 100 | 73 | 3 | 0.00151 to 1 | 7: 54, 26, 7, 6, 4, 2, … | 1 | 1 |
| relative 0.1, before every source (from 2) | lifted5 | 14 | 17 | 1 | 2 | 4.9 × 10⁻¹³ to 1 | 7: 2, 1, 1, 1, 1, 1, … | 0 | 0 |
| noise 0.1, relative 0.3 | sum257 | 35 | 34 | 30 | 10 | 0.00525 to 1 | 6: 22, 5, 5, 1, 1, 1 | 1 | 0 |
| noise 0.1, relative 0.3 | lifted5 | 16 | 19 | 2 | 2 | 4.9 × 10⁻¹³ to 1.03 | 6: 1, 1, 1, 1, 1, 1 | 1 | 0 |
| noise 1, relative 0.3 | sum257 | 31 | 29 | 23 | 4 | 0.00861 to 1 | 3: 21, 9, 1 | 1 | 0 |
| noise 1, relative 0.3 | lifted5 | 16 | 19 | 2 | 2 | 4.9 × 10⁻¹³ to 1.03 | 6: 1, 1, 1, 1, 1, 1 | 1 | 0 |
| the noise alone (`field`), relative 0.3 | sum257 | 24 | 22 | 13 | 3 | 0.00945 to 1 | 6: 14, 4, 3, 1, 1, 1 | 1 | 0 |
| the noise alone (`field`), relative 0.3 | lifted5 | 16 | 19 | 2 | 2 | 4.9 × 10⁻¹³ to 1.03 | 6: 1, 1, 1, 1, 1, 1 | 1 | 0 |
| noise 0.3, relative 0.2 | sum257 | 47 | 45 | 39 | 3 | 0.00434 to 1 | 6: 14, 2, 1, 1, 1, 1 | 1 | 0 |
| noise 0.3, relative 0.2 | lifted5 | 14 | 17 | 1 | 2 | 4.9 × 10⁻¹³ to 1 | 7: 2, 1, 1, 1, 1, 1, … | 0 | 0 |
| noise 1, relative 0.2 | sum257 | 30 | 28 | 19 | 3 | 0.00734 to 1 | 5: 26, 1, 1, 1, 1 | 1 | 0 |
| noise 1, relative 0.2 | lifted5 | 14 | 17 | 1 | 2 | 4.9 × 10⁻¹³ to 1 | 7: 2, 1, 1, 1, 1, 1, … | 0 | 0 |
| noise 3, relative 0.2 | sum257 | 20 | 18 | 12 | 2 | 0.0207 to 1 | 6: 8, 5, 3, 2, 1, 1 | 1 | 0 |
| noise 3, relative 0.2 | lifted5 | 14 | 17 | 1 | 2 | 4.9 × 10⁻¹³ to 1 | 7: 2, 1, 1, 1, 1, 1, … | 0 | 0 |
| the noise alone (`field`), relative 0.2 | sum257 | 18 | 16 | 10 | 2 | 0.00945 to 1 | 6: 6, 6, 3, 1, 1, 1 | 1 | 0 |
| the noise alone (`field`), relative 0.2 | lifted5 | 14 | 17 | 1 | 2 | 4.9 × 10⁻¹³ to 1 | 7: 2, 1, 1, 1, 1, 1, … | 0 | 0 |
| `noisy`, noise 1, relative 0.05 | sum257 | 14 | 12 | 6 | 2 | 0.00418 to 1 | 8: 2, 2, 2, 2, 2, 2, … | 0 | 0 |
| `noisy`, noise 1, relative 0.05 | lifted5 | 14 | 17 | 1 | 2 | 4.9 × 10⁻¹³ to 1 | 7: 2, 1, 1, 1, 1, 1, … | 0 | 0 |
| `noisy`, noise 1, relative 0.1 | sum257 | 22 | 20 | 11 | 3 | 0.0264 to 1 | 7: 10, 6, 2, 1, 1, 1, … | 1 | 0 |
| `noisy`, noise 1, relative 0.1 | lifted5 | 14 | 17 | 1 | 2 | 4.9 × 10⁻¹³ to 1 | 7: 2, 1, 1, 1, 1, 1, … | 0 | 0 |
| `noisy`, noise 1, relative 0.2 | sum257 | 30 | 28 | 19 | 3 | 0.00734 to 1 | 5: 26, 1, 1, 1, 1 | 1 | 0 |
| `noisy`, noise 1, relative 0.2 | lifted5 | 14 | 17 | 1 | 2 | 4.9 × 10⁻¹³ to 1 | 7: 2, 1, 1, 1, 1, 1, … | 0 | 0 |
| `noisy`, noise 1, relative 0.3 | sum257 | 31 | 29 | 23 | 4 | 0.00861 to 1 | 3: 21, 9, 1 | 1 | 0 |
| `noisy`, noise 1, relative 0.3 | lifted5 | 16 | 19 | 2 | 2 | 4.9 × 10⁻¹³ to 1.03 | 6: 1, 1, 1, 1, 1, 1 | 1 | 0 |
| `noisy`, noise 1, relative 0.5 | sum257 | 38 | 36 | 27 | 5 | 0.00537 to 1 | 3: 21, 16, 1 | 1 | 0 |
| `noisy`, noise 1, relative 0.5 | lifted5 | 16 | 29 | 13 | 3 | 4.9 × 10⁻¹³ to 1.03 | 7: 5, 2, 2, 2, 2, 1, … | 0 | 0 |

- **As shipped nothing is packed.** With the package's own two bounds passed through the hook the six shipped cases are solved as they ship, count for count, so the hook changes nothing else. sum21, cut32 and lifted5 never fill their model, so no merge is tried at all; sum81, sum129 and sum128 reach one compaction each, where the pairings on offer are 0.0069 to 91, 2.3 × 10⁻⁴ to 0.29 and 0.012 to 1.9 against the bound of 10⁻⁶.
- **What the relative measure is.** The pairing of two fields with a constraint is the cross term that superposing them adds to that constraint's error; the measure sets the largest such term against the fields' own largest terms. For a sum, whose constraints are one coordinate each, it is maxᵢ|yₖᵢyₗᵢ| over maxᵢ|yₖᵢ|·maxᵢ|yₗᵢ|: small for two fields that load different coordinates, which is what two single-coordinate sources are, and near one for two fields that are spread, whatever their inner product. So it packs the sources that cannot hold the face and keeps the spread ones apart.
- **With the bound relative and the merge before every source every case converges, at every bound from 0.03 to 0.3**, the sums of 256 and 257 among them, and ends with 3 to 15 walls. It does not make the larger sums quick: the merged sum of 257 still adds a source for about every second or third coordinate (83 to 121 of them, for 3 to 15 walls at the end) and takes 349 to 527 steps, where with a noisy source at the same bound of 0.2 it takes 86 to 111. **Merging bounds the count, not the number of walls that are met.**
- **The magnitude matters little between 0.03 and 0.3 on the sums, and lifted5 sets its upper edge.** lifted5 takes 146 steps for the 128 of the shipped solve at every bound up to 0.2, by one pack of two fields whose measure is 4.9 × 10⁻¹³: a pack fixes its constituents' weights against each other, and the program wants them apart. At 0.3 it takes 176 steps: two of its compactions pack, and no pack is left at the end. At 0.5, with the noisy source, it stalls at a certified dual of 0.118 where the optimum is −1/4, 13 of its 29 compactions having packed, and every sum takes more steps than at 0.3 (125 to 159 for 98 to 131). 
- **When the merge is tried matters as much.** At the package's trigger, a full model, the same relative 0.3 leaves sum257 with 24 walls after 13 replaced sources and 59 s, and sum256 with 24 after 22 s, where the merge before every source takes 28 and 14 s and ends with 6 and 8. The capacity is the count at which packing starts, so the solve pays for a full model before it packs; and the packs' constituents stay in the model's memory of 16 directions, which fills, whereupon the model grows, its capacity with its memory: "it grew 1 times" in most sums' lines, with 3 to 8 sources at the end. With the noisy source the same trigger is another matter (below).
- **The source is the larger lever on the sums, and it composes with the merge.** With noise of the refused vector's own norm and the merge at 0.2 the six sums take 88 to 138 steps where the merge alone takes 99 to 384, sum256 and sum257 3.8 and 2.9 s where it takes 5.9 and 22 s, and as shipped they do not converge.
- **More noise is better, on the sums.** At 0.2 the six sums take 1 049 steps together with noise of 0.3 of the vector's norm, 660 with 1, 555 with 3 and 583 with the noise alone (section 5's `field`); at 0.3 the order is the same (0.1, 1, alone). With noise of 0.3 or less a sum of 81 to 129 takes more steps than with the merge alone. The refused check's vector sits on one coordinate (section 3), and what the solve needs there is the part of the source that is not along it.
- **cut32 is the one other program of the eight on which the source's rule acts, and there it costs a little**: 93 to 114 steps under every noise and bound, where the shipped solve takes 90, at bounds under which nothing is packed too (the merge alone: 91 to 99 up to 0.2, 126 at 0.3). lifted5 has no source from a refused check, so its lines are the merge's alone.
- **From six starts the noisy source with the merge before every source converges twenty-four times of twenty-four.** With noise 1, sum257 takes 105 to 229 steps and sum256 85 to 180, with 4 to 12 walls at the end, in 1.6 to 7.1 s; with noise 3, 86 to 116 and 82 to 135 steps, 5 to 16 walls, 1.5 to 7.6 s. (These two records' sheets have no other Julia process on the machine. The slowest solve of the first spends 3.2 s in the first face check of its process, which compiles there: the same solve takes 3.8 s in the table above. The slowest of the second spends 4.1 s in its feasibility phase, with 16 walls.) As shipped these two sums do not converge, and with the larger model they took 3.7 s to more than eight minutes by the start (section 4).
- **The larger sums** One start each (one more Julia process of this study ran on the efficiency cores). With noise 1 and the counts of section 7 the sums of 513, 1025 and 2049 converge in 82, 201 and 107 steps with 4, 7 and 5 walls at the end, in 3.5, 17.9 and 13.3 s; with noise 3 in 116, 115 and 147 steps with 7, 7 and 9 walls, in 5.0, 14.7 and 43.2 s; with noise 1 and the counts as they are in 153, 133 and 208 steps with 4, 6 and 10 walls, in 5.6, 15.1 and 60.5 s. These are three paths and not one path counted three ways: a certain count ends that one check's bisection at another bracket, and the solves differ from there on. What they share: each converges; the steps stay within what the starts spread at 256 and 257 variables (82 to 229); and the seconds follow the steps and the walls kept (at 2049 variables a check of the line search takes 74 ms where the solve ends with 5 walls and 161 ms where it ends with 9). The flat-diagonal check of section 7 is in all six solves that count by the structure: 7 to 9 counts each, none left open.
- **What was left out of these runs**: a class's own budget, which the package has beside its pairing bound (`--packClass` puts it back; it was not run with the relative measure), and in every table above the gap term's bound, which the runs below put back in another scale (`--packValue`). The solves' ends are the solve's own test here; five ends under the noisy source with the measure at the package's trigger were recomputed in BigFloat and are what their solves say (section 1); none with the merge before every source was.

## 7. The count at a flat diagonal: why the seconds grow as the cube at four sources

Sean, on the four-source timings of section 5 (2026-12-28): "Did you come to an understanding of the observed scaling in the sum cases with fixed source count?"; then "But is the bordered system dense? And where is this being used, in an inertia check?"; and "Hmm this an interesting failure mode that we hadn't previously considered. Is there a way to rescue the border system and inertia count in such cases? Cubic scaling is a total no go."

With four sources the steps, the passes and the checks do not grow with the size, and all but one check grow about as the size does (section 5). `dearCheck.jl` runs the same solves with one line more in Quadratics' `_borderedSystem`, which notes every bordered system that a check's counts build: the size of the small set S that stays in the system, the order, the shift and the diagonal.

| variables | the solve's checks, of them with a system of half the rows or more | that check's counts | the bordered systems it built, of them with half the rows or more | their order | the diagonal's spread there, of its value | that check's seconds, of all the checks' (the check under the profile) | the package's count certain in | by rotation: the order; certain in | by elimination: the order; certain in | the seconds of those counts: the package's; the rotation's; the elimination's |
|---|---|---|---|---|---|---|---|---|---|---|
| 257 | 118, 1 | 51 | 101, 98 | 259 | 2.8 × 10⁻¹⁶ | 0.29 of 1.72 | 3 of 98 | 8; 98 | 2 to 4; 98 | 0.218; 0.0089; 0.0038 |
| 513 | 109, 1 | 77 | 153, 152 | 515 | 1.5 × 10⁻¹⁶ | 1.67 of 3.89 | 3 of 152 | 5; 102 | 2 to 3; 152 | 1.21; 0.0175; 0.0109 |
| 1025 | 104, 1 | 81 | 161, 157 | 1027 | 0 | 7.96 of 11.9 | 0 of 157 | 4; 157 | 2; 157 | 5.81; 0.0173; 0.0068 |
| 2049 | 111, 1 | 81 | 161, 157 | 2051 | 0 | 50.4 of 60.1 | 0 of 157 | 4; 157 | 2; 157 | 35.7; 0.041; 0.0129 |

The same from two starts (`--seeds=0-1`; no count beside the package's in these):

| variables | start | outer passes, steps | checks | of them with a system of half the rows or more | that check | the diagonal's spread there | its seconds, of all the checks' |
|---|---|---|---|---|---|---|---|
| 257 | 0 | 14, 86 | 118 | 1 | 51 counts, 98 systems of the order 259 | 2.8 × 10⁻¹⁶ | 0.24 of 1.60 |
| 257 | 1 | 14, 82 | 108 | 1 | 51 counts, 98 systems of the order 259 | 0 | 0.23 of 1.71 |
| 513 | 0 | 15, 75 | 109 | 1 | 77 counts, 152 systems of the order 515 | 1.5 × 10⁻¹⁶ | 1.45 of 3.68 |
| 513 | 1 | 17, 79 | 109 | 0 | none | – | 0.00 of 2.25 |
| 1025 | 0 | 14, 78 | 104 | 1 | 81 counts, 157 systems of the order 1027 | 0 | 7.65 of 11.3 |
| 1025 | 1 | 13, 76 | 110 | 1 | 80 counts, 155 systems of the order 1027 | 0 | 7.32 of 10.6 |

- **One check of a solve builds large systems, and it is the first after the first source.** Of a solve's 104 to 118 checks one builds bordered systems that keep half of the rows or more, and that one keeps all of them: 98 of its 101 systems at 257 variables, 152 of 153 at 513, 157 of 161 at 1025 and at 2049 are of the order n + 2. In five of the six solves from two starts it is there; the sixth (513 variables from start 1) meets its first wall later, builds no large system, and its checks take 2.25 s where the other start's take 3.68.
- **The diagonal is flat there.** The start's multipliers are 1 + 0.2u and the points of the first five checks keep a spread (the records list the first ten checks' diagonals). At the first trial after the first source every multiplier has one value, to two units in the last place or to the bit (a spread of 0 to 2.8 × 10⁻¹⁶ of it): the family's uniform point. How the step gets there was not traced; by the diagonals before it the multipliers lie in the span of the start's direction and the uniform one, and at that trial the start's part is gone.
- **At a flat diagonal the lowest eigenvalue is the diagonal's value, n − 2 fold, and the bisection ends on it.** A is d·I plus a part of low rank there. The check's shifts close in on d, and within √ε·d_max of it (`smallDiagonal`) every row is in the small set: the coordinates whose shifted entry dᵢ − σ is too small to eliminate through.
- **The bordered matrix is an arrow, and it is allocated and factored dense.** `_borderedSystem` makes `B = zeros(T, m + p, m + p)`: the diagonal block of S (m rows), the p columns of the factors on S, and the core; p = 2 here. Its count is `_negativeInertia`, which factors B by faer's LBLᵀ and certifies the inertia (`_certifiedNegativeInertia`); Haynsworth's additivity gives the count of A below the shift. So a count costs O((m + p)³), and n² in memory, where m is n: 35.7 s of the 2049 solve's checks.
- **And the dense count is not certain there**: certified in 3 of 98, 3 of 152, 0 of 157 and 0 of 157 of those systems. The m − p eigenvalues of B that equal d − σ, 10⁻⁹ of the matrix's norm and less, lie under the backward error of a dense factorization of that order, and the count comes back with bounds as wide as [2, 513]. That check takes 51 to 81 counts where the four checks after it take 4 to 42; whether the open counts are why was not traced.

**Two counts by the arrow's structure**, run beside the package's on every system whose small set holds 16 rows or more (`--reduce`; the package's count is the one that the solve uses, so the solves are the package's):

- *By rotation.* Among the rows of S that have one value of dᵢ − σ a rotation leaves the diagonal block as it is. The QR factorization of those rows of the border puts the border on p of them, and the others leave the system as eigenvalues dᵢ − σ, whose sign is that of a subtraction that rounds nothing. What stays, p rows a group of equal entries and the core, is counted as the package counts a bordered matrix (`_equilibration`, `_countWithin`).
- *By elimination.* The rows of S whose shifted entry is not zero leave through the diagonal, which makes no fill (Sylvester's law on the arrow: i₋ = #{dᵢ < σ} + i₋ of the p × p Schur complement), and the Schur complement is counted within a bound of its formation's rounding, (m + 4)ε times the sum of its terms' magnitudes entrywise. Rows whose entry is exactly zero stay in the system, rotated onto p rows where they are more.

Both work on a matrix of the order 2 to 8 and cost O(m p²). Against the exact inertia of each matrix as its entries are stored (`--exact`: Sylvester's law in rational arithmetic, itself checked first against the eigenvalues' count on 1923 small arrows with zero rows, equal entries, borders of rank one and zero cores):

| variables | counts compared | of the matrices exactly singular | the package's: its value the exact count; its bounds hold it; certain and wrong | the rotation's | the elimination's |
|---|---|---|---|---|---|
| 257 | 98 | 2 | 93; 98; 0 | 98; 98; 0 | 98; 98; 0 |
| 513 | 152 | 0 | 150; 152; 0 | 149; 152; 0 | 152; 152; 0 |
| 1025 | 157 | 0 | 155; 157; 0 | 157; 157; 0 | 157; 157; 0 |

- **The elimination's count is the exact one in all 407 and certain in all**; the rotation's in 404, certain in 357, and its bounds hold the exact count in the other three; the package's value is the exact one in 398, it is certain in 6, and its bounds hold the exact count in all. No count of the three is certain and wrong.
- **The seconds of those counts** are 0.22, 1.2, 5.8 and 35.7 for the package's at 257 to 2049 variables, 0.009 to 0.041 for the rotation's and 0.004 to 0.013 for the elimination's: 25 to 870 and 58 to 2 800 times less, and linear in the rows.
- **In none of these counts do the shifted entries of the small set have both signs** (the diagonal is flat: they are all above the shift or all below), and no shift is nearer an eigenvalue than the bisection takes it. The next two tests make those cases.

**The cases that the solves do not show** (`arrowCounts.jl`, which runs no solve: bordered matrices made for it, a cluster of m unequal diagonal entries about 0.2 of a relative width w, a border of two columns, a negative definite core; the reference is the exact inertia of each matrix as stored):

- *Shifted entries of both signs.* The shift below the cluster, at 0.1, 0.5 and 0.9 of its width, and above it; m of 60 and 600, w of 10⁻¹⁵ to 10⁻³, 40 matrices a cell. Of 2 000 counts by elimination, 1 199 of them with entries of both signs, 2 000 are certain and 2 000 are the exact count.
- *The shift on an eigenvalue.* The two neighbouring numbers of the type between which the exact count jumps are found by bisection on the exact count; the counts are taken at them and 1 to 2³⁰ units in the last place beyond, with Quadratics' count of the dense matrix beside (m of 40 and 200, w of 10⁻¹², 10⁻⁶ and 10⁻², 12 counts a cell). The elimination's count is certain in 643 of 648: in every one from one unit on, and at the two numbers themselves in all but 5 of the 24 of the widest cluster. The dense count is certain in none of the 504 within 4 096 units, in 38 of 72 at 2²⁰ and in 66 of 72 at 2³⁰. Neither is certain and wrong anywhere, and the bounds of both hold the exact count throughout.

So the structure gives more than the cost. A dense factorization's backward error is of the matrix's norm on every entry, the small set's own tiny ones among them; the elimination's rounding is relative to each term, and a subtraction dᵢ − σ of two near numbers rounds nothing.

**In the solve's place** (`faceSources.jl --arrow=64`). Two functions of Quadratics are defined again in the session, each calling the package's own under another name wherever the structure is not used:

- `_negativeInertia`: where a bordered matrix's small set holds 64 rows or more (real, no product terms, no loose rows of the border) the count is the elimination's, with the package's own bound of the core's formation (`_formationBound`) added to the elimination's, and a count that it leaves open is counted as the package counts it.
- `_smallSolve`, the solve at the same shift (the Rayleigh quotient's, for which the package factors the bordered matrix a second time, by an LU factorization): among the rows of the small set with one value of the shifted entry a rotation leaves the diagonal block as it is, so the QR factorization of a group's rows of the border puts the border on p of them; those rows and the core are solved densely (an order of p a group, and p), and every other row is a division by its entry. A group whose entry is zero makes the system singular, which is reported as the package's solve reports it. It is used where the groups leave an order of at most a quarter of the matrix's, and is not a solve for an arrow of unequal small entries. Against the solve in BigFloat on 576 such systems of 3 to 300 rows (`arrowCounts.jl`, its third test) its worst relative error is 8.3 × 10⁻¹⁴, where the dense factorization's on the same systems is 1.5 × 10⁻¹².

The solves of section 5's timed table again, three starts a size. The record without the structure is from the machine alone; the one with it had other Julia processes on the efficiency cores (a load of 7 to 9), so its seconds are upper estimates:

| sum | the counts as they are: the three starts | steps | checks | seconds | of them in the line search's checks | by the structure: the three starts | steps | checks | seconds | of them in the line search's checks | counts by the structure a solve | of them left open | solves by the structure | the largest reduced order |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sum256 | 3 converged | 76 to 79 | 106 to 110 | 1.32 to 1.58 | 0.83 to 0.98 | 3 converged | 75 to 76 | 104 to 110 | 1.26 to 1.91 | 0.74 to 0.99 | 0 to 7 | 0 | 0 to 11 | 0 to 8 |
| sum257 | 3 converged | 82 to 97 | 108 to 134 | 1.60 to 1.72 | 0.99 to 1.23 | 3 converged | 77 to 95 | 109 to 149 | 1.46 to 2.60 | 0.85 to 1.77 | 6 to 7 | 0 | 6 to 9 | 4 to 12 |
| sum512 | 3 converged | 75 to 80 | 112 to 118 | 2.82 to 3.54 | 1.43 to 2.58 | 3 converged | 66 to 79 | 96 to 118 | 2.02 to 3.17 | 1.25 to 1.55 | 0 to 6 | 0 | 0 to 9 | 0 to 4 |
| sum513 | 3 converged | 70 to 79 | 105 to 109 | 2.37 to 3.47 | 1.41 to 2.36 | 3 converged | 77 to 88 | 100 to 134 | 2.74 to 4.13 | 1.60 to 2.12 | 0 to 8 | 0 | 0 to 11 | 0 to 5 |
| sum1025 | 3 converged | 76 to 81 | 104 to 115 | 8.19 to 9.16 | 6.58 to 7.39 | 3 converged | 72 to 78 | 106 to 114 | 3.86 to 6.11 | 2.20 to 3.64 | 6 to 8 | 0 | 9 to 11 | 4 |
| sum2049 | 3 converged | 74 to 83 | 106 to 114 | 39.8 to 42.4 | 36.9 to 38.6 | 3 converged | 82 to 90 | 117 to 121 | 10.4 to 13.1 | 5.83 to 8.06 | 8 to 9 | 0 | 9 to 13 | 4 to 8 |

- **Every count by the structure is certain; none went back to the dense count, and no solve to the dense one.** 15 of the 18 solves have such a check. The three that have none are solved as before, to every count and every digit of the dual: the hook changes nothing where it is not used.
- **The check takes 6 to 9 counts where it took 101 to 161.** That answers what the bullet above left open: the counts that came back open are why the bisection went on.
- **The seconds at 2049 variables are 10.4 to 13.1 where they were 39.8 to 42.4**, the line search's checks 5.8 to 8.1 s for 36.9 to 38.6; at 1025, 3.9 to 6.1 s for 8.2 to 9.2. At 513 and below the two records differ by less than the starts do. The counts and the solves by the structure take 0.2 to 3 ms of a solve together (the process's first carries their compilation, 0.66 s).
- **The path moves a little**: a certain count ends the bisection at another bracket. The steps are 66 to 95 for 70 to 97 (their mean 78.9 for 79.1), and all 18 converge.
- **What is left of that check.** With `--dear` (one start a size) it is no longer among a solve's eight dearest checks at 1025 and 2049 variables, which take 0.07 to 0.13 s and 0.20 to 0.29 s each, where it took 5.5 and 37.2 s. At 513 variables it is listed at 0.52 s with 5 counts where it had 77, and 0.47 s of that is the compilation of the solves by the structure, which that record's process meets there first. The checks of the solve of 2049 then take 10.7 s together, 0.09 s each with 38 to 77 counts in the dearest: that is the cost that is left, it is linear in the rows, and it is `experimental/eigenCore`'s subject.
- **Where such a check occurs.** With the shipped rule the solves of 81, 129 and 128 variables from the campaign's start have none: of their 132 to 183 checks none builds a system that keeps half of the rows (`dearCheck.jl` with no option), and with `--arrow=64` the six shipped cases are solved as they ship, count for count. With the noisy source at noise 1 and the package's own packing (`dearCheck.jl` did not install the merge's hook until its commit `7145105`, so its record of that day with `--packRelative` is of such solves) the sum of 129 has none and the sums of 257 and 513 have one each, the sixth check again, with 98 of 101 and 106 of 109 of its systems at the full order and the diagonal flat to 0 and 1.8 × 10⁻¹⁶ of itself. And every solve with the noisy source and the merge before every source (section 6) at 513 to 2049 variables that counts by the structure has it (7 to 9 counts). So at these starts it comes with a first source that is spread and not with the shipped one. What the first trial after a spread source has to do with the family's uniform point was not traced.

**By the package's own functions** (`faceSources.jl --zeroSet=64`; Sean, on hearing of it: "wherever possible we want to reuse existing code"). The elimination needs no arithmetic that the package lacks. Its bound of a core's formation is already entrywise in the magnitudes of the eliminated terms, γ_K|U_rest|ᴴ|D_rest − σ|⁻¹|U_rest| (`_formationTimes`), so it holds for small pivots as it stands, and the small set is the partition's threshold and nothing else. With `--zeroSet` a count is `_partition` with a threshold of zero (the small set is the rows whose shifted entry is exactly zero), `_borderedSystem` of that partition, not for solving, and `_negativeInertia` of it, each as it is. One case is added. Where the shift is the flat diagonal's own value every row is an exact zero, and the bordered matrix [0 U; Uᴴ C] is not formed: it has as many negative eigenvalues as U has columns wherever U has full column rank, whatever C is (it is congruent to [0 R; Rᴴ 0] and zeros, R the invertible factor of U), and the rank is certified by the package's own count of UᴴU within its product's rounding (`_countWithin`). A count that either leaves open is the package's as it is.

| sum | seconds with the counts as they are | by the arrow's structure (`--arrow`) | by the package's functions (`--zeroSet`): the three starts | steps | seconds | of them in the line search's checks | solves that are `--arrow`'s to every count and digit printed | such counts a solve | of them by the border's rank | exact zeros kept in a bordered matrix, at most | left open |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sum256 | 1.32 to 1.58 | 1.26 to 1.91 | 3 converged | 75 to 76 | 1.15 to 1.79 | 0.71 to 0.93 | 3 of 3 | 0 to 7 | 0 to 3 | 0 | 0 |
| sum257 | 1.60 to 1.72 | 1.46 to 2.60 | 3 converged | 77 to 95 | 1.37 to 2.37 | 0.86 to 1.63 | 3 of 3 | 6 to 7 | 0 to 3 | 0 | 0 |
| sum512 | 2.82 to 3.54 | 2.02 to 3.17 | 3 converged | 66 to 79 | 1.87 to 2.91 | 1.19 to 1.47 | 3 of 3 | 0 to 6 | 0 | 0 | 0 |
| sum513 | 2.37 to 3.47 | 2.74 to 4.13 | 3 converged | 77 to 88 | 2.49 to 3.77 | 1.47 to 2.00 | 3 of 3 | 0 to 8 | 0 | 0 to 1 | 0 |
| sum1025 | 8.19 to 9.16 | 3.86 to 6.11 | 3 converged | 72 to 78 | 3.48 to 5.65 | 2.05 to 3.39 | 3 of 3 | 6 to 8 | 0 | 0 | 0 |
| sum2049 | 39.8 to 42.4 | 10.4 to 13.1 | 3 converged | 82 to 90 | 9.57 to 12.3 | 5.51 to 7.59 | 3 of 3 | 8 to 9 | 0 to 3 | 0 | 0 |

- **All eighteen solves are `--arrow`'s to every count and digit printed**, and so are the three with the noisy source and the merge before every source (section 6) at 513 to 2049 variables: the two counts agreed at every shift, and every one is certain, none left open. The seconds are `--arrow`'s too, 9.6 to 12.3 s at 2049 variables for 10.4 to 13.1 (both with the solves by rotations, both with other Julia processes on the efficiency cores).
- **The shift lands on the flat diagonal's own value in four of the fifteen solves that have such a check**, at three counts each: there the border's rank decides, and no matrix is formed. Elsewhere at most one row is an exact zero.
- **Those counts take 0.1 to 0.5 ms of a solve together**, where the dense ones took 0.2 to 36 s.

*The package's count itself, on quadratics made for it* (`arrowCounts.jl`, its fourth test, in which no function is defined again): `_countBelowAt` of a quadratic D + UCUᵀ whose diagonal is such a cluster, with the method's `smallDiagonal` at its √ε and at zero.

- **In and about the cluster** (60 and 300 rows, five widths from 10⁻¹⁵ to 10⁻³, five places of the shift, 20 quadratics a cell): the count is certain in 661 of 1 000 as it is and in 928 with the small set emptied. The 72 that stay open are at a width of 10⁻¹⁵ with the shift inside the cluster, where it lies within rounding of the eigenvalues themselves. At 300 rows, as it is, no count of a cluster that lies within the small set's threshold is certain (0 of 300, the shift below, inside or above it); at 60 rows they are, since a bordered matrix of an order up to 200 is formed again in the extended precision.
- **With the shift walked onto an eigenvalue** (40 and 200 rows, as in the second test): 552 of 648 as it is, none of the 96 at 200 rows and a width of 10⁻¹² within 2²⁰ units of the jump; 648 of 648 emptied, at the two neighbouring numbers themselves too.
- **In neither setting is any certain count other than the exact count of the quadratic as stored**, and no bounds miss it: 3 296 counts.

**What it says for the package** (nothing is built: no change under `src/`):

- **A count needs the inertia, not a solution, and for the inertia the small set need not be kept**: it can be the rows whose shifted entry is exactly zero. That is a threshold of zero where a count is taken alone (`_countBelowAt`, which passes the solves' threshold to `_inertiaCount` today), the present threshold where that count is left open, and the full-rank case above for a shift on a flat diagonal's value. Where a count is read off a system that was built for solving (`_inertiaCount` of the check's structure at a shift), its small set is eliminated through its diagonal on the host with the same entrywise bound, which is what `--arrow` does. It is the package's own elimination through the diagonal, continued through the pivots that a solve must refuse.
- **The solve at the shift does need the small set.** By rotations it is O(m p²) where the small entries are equal in groups, which is the flat diagonal; for unequal small entries nothing was built, and the dense factorization of the order m + p stays.
- **The dense bordered matrix is n² in memory** wherever the small set is all rows: a program of 10⁵ rows at a flat diagonal would not get as far as the cubic cost. The prototypes take the arrow's three parts from the dense matrix that the package has built; built as parts, the elimination is two thin products of the border with itself (the Schur complement and its bound), on whatever device holds the border, and a count of the order p to 2p on the host.
- **A flat diagonal is not a special state.** Where the members of a family share a multiplier, as they do at the lower levels of the hierarchy, the diagonal that the family gives is constant on its support, the lowest plateau of such a diagonal with a part of low rank above it is an eigenvalue of high multiplicity, and a bisection for λ_min ends on it.
- **Not looked at:** the bordered systems of the solves themselves (`forSolving`), whose small set is taken at the shift zero; complex and mixed quadratics; product terms and the border's loose rows (the hook leaves those to the package); pointwise couplings and rule parts in the diagonal's place; a count's cost and certainty where the small set is neither a few rows nor nearly all.

## 8. What it says of the wall model

Sean's first reading was that the sums are inherently different and need a large wall model, where photonics needs a small one kept small by merging sources. After sections 2 to 5 it was that the merge must be more aggressive, a rank-up a last resort, the rule the relative overlap of the fields, and packing done before the model runs out of space; after section 6's first tables, that a refused check's vector with noise, after one more inverse solve, with eager packing at a relative bound near 0.2 "is probably about right", and then that "each choice is (coarsely) settled" (sections 6 and 7 have his words). What the measurements say of each. They are of sums of ones, one cut, one knapsack, level two for five sizes and two programs of dependent families:

1. **The count that a solve needs is set by where its sources point, not by the face.** A refused check returns the trial's lowest eigenvector, which for the sum sits on one coordinate, and a model of such sources has a stationary point inside the wall only from n − √n of them (section 2): 242 of 257. The solves with the larger model end with 15 to 67 because some of their sources are the cap's spread ones, and when those come is the path's chance (sections 3 and 4). The face has n − 1 dimensions here and the moment needs one or two columns; with sources that have an entry on every coordinate, four are enough at every size tried (section 5).
2. **Nothing merges today on a coupled program, and that was not the intent.** The pack test is an absolute bound, 10⁻⁶ on what a pair moves the point errors by, and at the one compaction that each of the shipped sums reaches the pairings on offer are 2.3 × 10⁻⁴ to 91: the least of them two hundred times the bound. Packing is also tried only where a source finds the model full (section 6).
3. **With the bound made relative and the merge tried before every source, every case converges**, the sums of 256 and 257 among them, which as shipped do not, at every bound from 0.03 to 0.3, and ends with 3 to 15 walls.
4. **When the merge is tried matters as much as its magnitude, and it cuts both ways.** With the refused check's own vector as the source and the package's trigger, a full model, a relative 0.3 leaves sum257 with 24 walls after 13 replaced sources and 59 s, where the merge before every source takes 28 s and ends with 6. Two things work against the trigger there: the capacity is the count at which packing starts, so the solve pays for a full model before it packs; and the packs' constituents stay in the model's memory of 16 directions, which fills, whereupon the model grows, its capacity with its memory, and the next packing waits for twice the count. With the noisy source the same trigger is enough for every sum to converge, with 8 to 14 walls at the end. And before every source the merge breaks the programs of point 5. 
5. **A merge costs where a program wants its sources apart, and there the package's pack is the wrong instrument for an early merge.** lifted5 takes 146 steps for 128 at every bound up to 0.2, by one pack of two fields with no overlap at all (4.9 × 10⁻¹³), and 176 at 0.3; at 0.5 it stalls at a certified dual of 0.118 where the optimum is −1/4.  The programs of dependent families, which end with 9 to 11 walls in twelve variables, take up to 24 times their steps or do not converge, at every bound tried from 0.05 up, and by the packs, not by the compaction that tries them (section 6). A pack is one column of the moment where its constituents were several, its constituents' weights fixed against each other, and a program that needs them apart cannot weigh them: it converges for the model it has, short of the optimum, until a wall that the pack hides is met again. That is the reason why packing was moved to the full model on 2026-12-10 (developer notes §1, "Two merges"), and these measurements are its case. The package's blind spot, its one test of when a pack should be dissolved, fires on such a solve and does not save it.
6. **Merging bounds the count, not the number of walls that are met.** The merged sum of 257 still adds a source for about every second or third coordinate and takes 349 to 527 steps.
7. **What a rank-up adds is the larger lever on the sums, and it composes with the merge.** With the refused check's vector under noise of its own norm, after one more inverse solve, and the merge at 0.2, the six sums take 88 to 138 steps; with three times that noise 82 to 102; with the noise alone 83 to 114; with 0.3 of it 96 to 222. The vector itself is the part that the sums do not need. The value of the spread is not particular to the subset sum as such: it is there because n − 1 eigenvalues of A reach zero at the optimum where the moment has one or two columns, and each of those walls is on a coordinate of its own (section 2). On the dependent family the rule acts four times in eighteen solves and costs nothing (1 894 steps for the 1 902 of the same merge without it).
8. **Coverage by the span is not what the barrier holds.** After the first stage of the solves of section 3 the barrier holds every multiplier, and both go on adding a source a stage, 8 of 10 and 6 of 13 of them named on the face as another direction of a wall that the sources span already. With four spread sources at most, the 8 to 18 walls that a sum meets with the model at its limit need no source (section 5). A count's limit is no test either: lifted5 with four sources at most ends at the method's resolution. A measure of what the barrier holds at the wall that a step met was not built; with a merge before every source such sources are packed again, which is the cheaper answer if the merge is there.
9. **With few walls the solve is its checks, and one of them was cubic in the rows.** The count of a bordered system by its arrow's structure is exact and certain on every system met, linear in the rows, and takes the sum of 2049 from 40 s to 10 to 13 (section 7).
10. **What in these rules is this study's and not Sean's**: the overlap's normalization (the pairing over the two fields' own largest pairings), the noise's size, that a class's budget was left out of the relative runs, and the scale of the gap term's bound where it was put back (a tenth of the barrier's energy, the fraction of a stage's own test).
11. **Whether photonic programs have such faces was not looked at**, nor whether they are nearer to the sums, whose sources a merge may superpose, or to the dependent programs, the nearest in kind here to a design constrained region by region and in all, which it breaks. What carries over without that: the relative bound and the earlier trigger, which are about the model's cost whatever the face; the count at a flat diagonal, which is about a family whose members share a multiplier; and a measure that would say beforehand whether spreading pays, the number of eigenvalues of A that follow λ_min down a solve against the moment's rank.

## What is open

- **The programs.** Sums of ones to 2049 variables are where the effect is, and they are the extreme case: n walls of one coordinate each, all met at the optimum. Beside them: one cut, one knapsack, level two of 1, …, k for k of 3 and 5 to 8, and two programs of dependent families (on which only the merge could act). No weighted subset sum and no photonic operator was run, nothing complex, and one start a program outside the six starts of two sums.
- **The measure's normalization is this study's.** Each of its three pairings is taken at the constraint where it is largest, so it sets the largest cross term against the largest own terms; it passes one for indefinite constraints. A ratio taken constraint by constraint, or by the fields' Gram, was not tried.
- **A merge that could be tried before every source.** As the package's pack is built it cannot (section 6). Three things that it would need, none of them built or tried: (a) a pack whose members' weights follow their shares, set again at each re-centring from the members' own fields (a solve a member a stage, where a pack now saves a column a solve), so that a pack saves a column without fixing a ratio; (b) the feasibility phase on the members' directions, which the model's memory holds: joint9 reaches the optimum's dual with five packed columns and ends `failure` in its polish; (c) a pack undone where the model has no room for its members: the package dissolves one "room permitting", and a full model replaces its weakest source instead. And a test of "apart" that the overlap is not: the pairs whose packs broke three of the family's programs had measures of 0.05 at most.
- **The two guards of the package beside its pairing bound.** The gap term's bound, set against the barrier's energy (`--packValue=0.1`), costs the sums nothing and takes the worst of a late pack away; whether a tenth is the fraction was not swept. A class's accumulated budget was not run with the relative measure.
- **Whether the family's case is one of twelve variables.** It is not. At 24 variables the family's programs of seeds 3 to 10 converge as shipped in 110 to 145 steps with 17 to 22 walls at the end (the model grows to 24): they need about as many sources as they have variables at either size. Under the bounded merge before every source at 0.2 seven of the eight converge, in 130 to 458 steps (1 621 together for 1 004) with 11 to 17 walls, and one ends in its polish with a residual of 2 × 10⁻⁹. Larger programs of this kind, and other kinds of dependence, were not run.
- **The noise.** Its size was tried at 0.1, 0.3, 1 and 3 times the refused vector's norm and alone, one start each but for two sums; z is drawn anew at each source (Xoshiro(1000 + the sources so far)), and the six starts vary the multipliers, not the draws. A⁻¹z is not always spread (section 5: sum129 from the campaign's start), and z itself, without the inverse solve, failed once in eighteen there.
- **The merge's cost** is in the seconds of section 6 and was not separated: a compaction with the fields' pairings at every rank-up that has a direction, also where no source is added in the end.
- **The memory of directions.** The packs' constituents fill the policy's 16 columns, and the model then grows though it holds 3 to 8 sources. How large that memory should be under an eager merge, and what is dropped from it, was not studied.
- **Coverage by the span** (section 8, 8): a measure of what the barrier holds at the wall that a step met was not built. The later rank-ups of section 6 (`--blockSteps`, `--sameWall`) are no such measure: they wait without asking whether the barrier holds the wall, and lifted5 and the dependent family pay for it.
- **The rule replaces one of the solve's three kinds of source** (the refused check's); the cap's Ritz vectors and the directions named on the face go in as before. The cap's Ritz vector, which did the spreading by chance in section 3, was not tried as a rule.
- **The limit of four is a probe**: it fails lifted5, and two sources fail the feasibility phase twice in twelve sums.
- **The first stage's count of multipliers not held falls from 146 to 3 at one single-coordinate source** in the scheduled solve of section 3, with no one source holding more than 46 alone: several hold them together there. The closed form says when a stationary point exists, not how a path with sources of both kinds gets to it.
- **The count by the arrow's structure** (section 7) is a prototype on the host that reads the dense matrix which the package has built: product terms and the border's loose rows are left to the package, complex and mixed quadratics were not run, the solve by rotations is for equal small entries only, and the bordered systems of the solves themselves (`forSolving`) were not looked at. Such a check was met only in solves whose first source is spread, from 256 variables on.
- **`probe`'s and `blend`'s seconds are no timings** (they factor A densely); `field`'s, `noisy`'s, `even`'s and `check`'s are, with up to 1.5 s of compilation in the first solve of the records made before 14:40, a process's first face check compiled where it falls (3.2 s in one record of section 6), and another session's processes on the efficiency cores where a record's sheet says so.
- **The lifted programs have no dense instance in the playground's `experiments/`** and are not audited: their lines are the solve's own.
- **The audit recomputes the solve's claims; it does not look for a better point.** That the optimum is 0 for a sum and the BigFloat path's for cut32 is what ties its ends to the truth.

## To run again

From the playground's root on `claude/fan-out-study`, in an environment that has Quadratics at `7125d3e` and the playground's package at `ecae646` (the records' first lines have the full commands; `--turned` and `--lean` are needed only with `--variant`):

    julia --threads=4 experiments/checkConverged.jl [--capacity=48] [--loose=1e-8 --ratio=1e-5] [CASE...]
    julia --threads=1 experiments/faceStationary.jl 20 21 81 257
    julia --threads=4 experiments/checkFace.jl --capacity=48 --first=120 [--loose=1e-8 --ratio=1e-5] sum257
    julia --threads=4 experiments/faceSources.jl [--seeds=0-5] [--source=field|probe|even|blend] [--limit=4] [--audit] [--dear] [--capacity=48] [CASE...]
    julia --threads=4 experiments/faceSources.jl --source=noisy --noise=1 --packRelative=0.2 --packFrom=2 [--arrow=64] [--seeds=0-5] [--audit] [CASE...]
    julia --threads=4 experiments/faceSources.jl --packRelative=0.2 [--packFrom=2] [--packGap=1e-7] [--packClass=0.2] [CASE...]
    julia --threads=4 experiments/faceSources.jl --pack=1e-6 --packGap=1e-7          # the package's two bounds through the hook
    julia --threads=4 experiments/faceSources.jl [--source=noisy --noise=1] --packRelative=0.2 [--packFrom=2 [--packValue=0.1] [--packOnly] [--packUntilBlind]] [--trace] joint3..20 [joint3..10n24]
    julia --threads=4 experiments/checkGrowth.jl
    julia --threads=4 experiments/dearCheck.jl --source=field --limit=4 [--reduce] [--exact] [--seeds=0-1] sum513 sum1025 sum2049
    julia --threads=1 experiments/arrowCounts.jl
