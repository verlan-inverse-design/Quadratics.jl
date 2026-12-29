From the fan-out session, for the session on the solve. Two parts. Part I is
new: the wall model's source at a rank-up, its merge, and a count that was
cubic in the rows. Sean called its choices coarsely settled in the
afternoon; the same evening's runs on the programs of dependent families
took one of them back, the merge before every source, and A.5 says what
stands. Part II is the addendum to this morning's message (the numbers it
owed and three corrections to it).
Nothing under src/, test/ or docs/ is touched: every change below was made
in the session, by defining a function again from the package's own text
with a line or two replaced, so each is a reproducer and none is a patch.

WHERE
  Quadratics, claude/fan-out-study at 72cc812 or later:
    experimental/faceSources/README.md    Part I, with every table
    experimental/eigenCore/README.md      Part II, sections 1 to 9
    experimental/eigenCore/leanRotations.jl, tests.jl, measure.jl
    experimental/turnedRotations/         C.7c, its README now final
    experimental/coreTail/costColumns.jl  item 1's one open sentence, seen
    experimental/dualSolveClocks/README.md  three lines: the solves its
                                          estimate foresaw
  Playground, claude/fan-out-study at 13fac86 or later, experiments/:
    faceSources.jl   a solve with, by option: the merge's measure, bound and
                     trigger; the source at a rank-up; the count and the
                     solve of a bordered system by its structure
    dearCheck.jl     the bordered systems that a solve's checks build, and
                     three counts of each beside an exact one
    arrowCounts.jl   the count and the solve by structure on matrices made
                     for them (no solve is run)
    checkFace.jl, faceStationary.jl   the sums' wall, source by source, and
                     its closed form
    checkConverged.jl  a solve's end recomputed in BigFloat
    checkInertia.jl, checkLeft.jl, checkTolerance.jl, checkSchedule.jl,
    checkGrowth.jl   Part II
    results/         every record named below
  All of it on stage 3 at 7125d3e with the playground's stage 2 at ecae646.

=====================================================================
PART I. THE WALL MODEL
=====================================================================

A. WHAT SEAN HAS SETTLED, COARSELY (2026-12-28; his words)

  1. The merge is by the fields' relative overlap. "I think our current
     rule looks at relative field overlaps before deciding to merge or
     not. That still feels like the right rule. Maybe we just need to
     change the magnitude where that happens." Told that the pack test is
     an absolute bound (B.1): "ah that isn't what I intended! it's a
     likely cause for major slow downs".
  2. It is tried before the model is full. "Yes, we absolutely need to be
     packing before the model runs out of space."
  3. A rank-up is the last resort, and its source is not the bare
     eigenvector. "the need to rank up is real, but we want it to somewhat
     of a last resort"; "I would guess that the exact eigenvector + some
     noise followed by another inverse solve would also be a good wall
     source; the idea is much the same as the sign flip"; "Something like
     the noise add this with eager packing (maybe relative 0.2) is
     probably about right".
  4. The count of a bordered system by elimination. Of the cubic count:
     "Cubic scaling is a total no go." Of the elimination: "a neat idea.
     It also fits with one of our general repository themes; feels like
     the right shape".
  On the whole: "this is almost settled enough to call the new method",
  "I think each choice is (coarsely) settled", "Overall some fairly
  important performance gains."
  Coarsely is his word. What is this session's choice and not his is
  marked (mine) below: the overlap's normalization, the noise's size, and
  what the runs left unbounded.

  5. What the evening's runs changed (C.8), and what Sean decided of it
     the same evening:
     - The source at a rank-up (3) stands: it is what makes the sums
       converge, and it costs the dependent programs nothing.
     - The relative measure (1) stands.
     - The merge before the model is full (2) does on the sums what it
       was meant to: it halves the model (5 walls for 12 at 2049
       variables, 125 ms a step for 237). On the programs of dependent
       families it breaks solves: `joint` takes 3291 steps for 136 at a
       bound of 0.2, and three of its family's eighteen programs do not
       converge at 0.05. The packs do it, not the compaction that tries
       them. Two guards were tried and neither is enough. With the
       relative measure at the package's own trigger, a full model, the
       family is as it ships.
     - The count (4) stands, and it needs no new code (E.6).
     Sean, asked whether to build the source and the relative measure
     at the package's trigger and to hold the merge before every
     source: "Yes, for now we only put in the sure improvements." Of a
     pack that can be re-weighted or undone (F.3): "This is a great
     experiment for the next session." Of the count: "Count, yes let's
     hand it over. Clear improvement."
     So, to build: the source (B.4), the count (E.6), and, if you take
     it now, the pack test relative at the trigger it has (B.2; safe,
     and small in what it changes: C.8.3). Not to build: B.3.

B. THE METHOD, AS IT WAS RUN

  1. What the package does today (src/qcqp/barrierModel.jl at 7125d3e).
     `_packingReport` (line 1525): P = the maximum over the families of
     `crossPairings!`, pairings = 2P, and a pair may not share a pack
     where pairings[k, l] > options.packTolerance or
     |gap[k, l]| > options.gapTolerance * D; the packs are the classes of
     `_budgetedColouring` under the same two numbers as budgets of a
     class. packTolerance is feasTolerance unless given, for which the
     playground passes its policy's `deflation`: 1e-6. `_observeWall!`
     (line 643) tries `consolidateWalls!(...; pack = true)` only inside
     `if full()`, then `_growWhenFull!`, then onFull.
     Measured on the shipped sums at the one compaction that each reaches:
     the pairings on offer are 0.0069 to 91 (sum81), 0.00023 to 0.29
     (sum129), 0.012 to 1.9 (sum128). Nothing packs. With the package's
     two numbers passed through the hook the six shipped cases reproduce
     count for count, so the hook itself changes nothing.

  2. The merge's measure (faceSources.jl --packRelative=RHO; mine: the
     normalization). In `_packingReport` the edge test becomes
         P[k, l] / sqrt(P[k, k] * P[l, l]) > RHO
     with the same P: the pairing of two fields over the fields' own. It
     is 0 to 1 for the sums and can pass 1 where the constraints'
     quadratic parts are indefinite (the lifted programs: up to 1.07).
     In these runs a class has no budget of its own and the gap term's
     move no bound (mine: the package's bound of gapTolerance * D on the
     gap term was simply left out). C.8 puts that bound back in another
     scale, --packValue=0.1 (marked V in its tables): a pack, and a class
     as a whole, may move the gap term by a tenth of the barrier's energy
     at the point (half the trace of `energyOffsets`), the fraction of a
     stage's own test.

  3. The merge's trigger (--packFrom=2). In the playground's `_rankUp!`
     (src/dual/wall.jl), after `direction === nothing && return :none`:
     where the model holds two sources or more and the current slot is
     solved and not violated,
         _atVerified(state, "packing") do
             consolidateWalls!(L, cur; pack = true, setups = state.setups)
         end
     and the slot is read again where the model changed. So a source is
     added to what the merge has left, at every rank-up that has a
     direction. Variants of C.8: --packOnly (`_packWalls!` in the place
     of the whole compaction), --packUntilBlind (the early merge stops
     at the first wall direction whose blind weight for a pack reaches
     the package's `blindSpotFraction`; `_dissolveBlindSpots!` is
     wrapped to say so). --trace prints a solve's passes with the packs
     made between them.

  4. The source at a rank-up (--source=noisy --noise=ETA). Where the
     direction is the vector w of a check that refused a trial, the source
     is the normalized
         A^-1 (w + ETA z / sqrt(n)),   z of random signs,
     by one more column of the solve that the current slot has
     (`solve!(Z, L, cur, G; method = _methodFor(state, :newton),
     deflation, setup = state.setups[cur])`). ETA = 1 is noise of w's own
     norm (mine: the size; see C.4). `--source=field` is the noise alone,
     A^-1 z. A source along the cap's Ritz vector, or one named on the
     face by `_unseenWall`, goes in as before.

  5. The count (--arrow=64): section E.

C. WHAT IT DOES
  All on stage 3 at 7125d3e, the default bracket, the campaign's start
  unless starts are named, four Julia and four BLAS threads on the
  performance cores. From 16:12 on another session's Julia processes
  ran on the efficiency cores during most records; each record's sheet
  says whether, and where it does the seconds are upper estimates. A
  cell is steps/walls at the end; n.c. is not converged (the 300 outer
  passes: 222 s and 169 s).

  1. The noisy source with the merge before every source, by the
     merge's bound (noise 1; this is A.3's rule as first settled, and
     C.8 has what the merge's trigger does elsewhere):
                    s21     s81    s129    s128    s256    s257   cut32   lift5
   as shipped     93/12  140/24  129/20  106/13    n.c.    n.c.    90/6   128/7
   bound 0.05      95/8    96/9  108/11  101/10   105/7    83/8   106/5   146/7
   bound 0.1       88/6   110/6   109/9   97/14   122/8    88/7   106/5   146/7
   bound 0.2       99/6    88/5   110/6   114/5   138/8   111/5   102/5   146/7
   bound 0.3       98/4   124/6   119/6   123/5   131/5   118/3   104/6   176/6
   bound 0.5      125/7   159/5   126/4   144/8   150/4   141/3   107/4 stalled
     Every case converges at every bound from 0.05 to 0.3. The six sums
     take 588, 614, 660, 713 and 845 steps together at 0.05, 0.1, 0.2,
     0.3 and 0.5, and end with 53, 50, 35, 29 and 31 walls together: a
     smaller bound trades steps for walls, and their seconds are flat
     from 0.05 to 0.3 (9 to 11 s together). At 0.5 lifted5 stalls at a
     certified dual of 0.118 where the optimum is -1/4.

  2. The merge alone (the source as shipped):
                    s21     s81    s129    s128    s256    s257   cut32   lift5
   bound 0.03     97/12  148/12  145/10   104/8   173/9  349/15    91/5   146/7
   bound 0.05     98/10   171/8   154/6   106/6   165/7  527/12    91/5   146/7
   bound 0.1       90/6   183/6   149/6    99/7   219/4   379/7    95/5   146/7
   bound 0.2       99/5   180/4   150/5   154/3   323/6   384/3    99/6   146/7
   bound 0.3      104/5   183/5   153/4   172/7   354/8   418/6   126/5   176/6
     It rescues the larger sums and does not make them quick: the merged
     sum of 257 still adds a source for every second or third coordinate
     (83 to 121 of them, for 3 to 15 walls at the end).
     When it is tried matters as much as its bound. At the package's
     trigger, a full model, the same relative 0.3 leaves sum257 with 24
     walls after 13 replaced sources and 59 s, and sum256 with 24 after
     22 s, where before every source they take 28 and 14 s and end with 6
     and 8. The capacity is the count at which packing starts, so the
     solve pays for a full model before it packs.
     With the noisy source the package's trigger is another matter:
     C.8.3.

  3. The noise's size, at a bound of 0.2:
                    s21     s81    s129    s128    s256    s257   cut32   lift5
   noise 0.3       96/4   188/5   203/4   222/5   177/4   163/6    93/5   146/7
   noise 1         99/6    88/5   110/6   114/5   138/8   111/5   102/5   146/7
   noise 3         93/5    92/7   100/5  102/11    82/5    86/6    99/5   146/7
   noise alone   107/10    83/6   114/6    99/6    88/7    92/6    97/5   146/7
     More noise is better on the sums: 1049, 660, 555 and 583 steps
     together. The refused check's vector sits on one coordinate, and
     what the sums need is the part of the source that is not along it.
     With noise of 0.3 or less the sums of 81 to 129 take more steps than
     with the merge alone. (mine: I would take 3, or the noise alone;
     Sean's words are "some noise".)
     Seconds of the sums at 0.2 (busy machine):
                    s21     s81    s129    s128    s256    s257
   as shipped      0.75    7.79    3.89    1.86    n.c.    n.c.
   merge alone     0.25    1.02    1.31    0.93    5.94   22.33
   noise 1         0.26    0.63    1.34    1.14    3.76    2.92
   noise 3         0.31    0.87    1.38    2.34    1.33    1.61
   noise alone     0.53    0.74    2.28    0.96    2.04    1.94

  4. From six starts each (sum256, sum257; a quiet machine), at 0.2:
     24 of 24 converge. Noise 1: 85 to 229 steps, 4 to 12 walls, 1.6 to
     7.1 s. Noise 3: 82 to 135 steps, 5 to 16 walls, 1.5 to 7.6 s. (The
     7.1 has 3.2 s of a face check's compilation in it; the 7.6 spends
     4.1 s in its feasibility phase, with 16 walls.) With the larger
     model and the shipped rule the same sums took 3.7 s to more than
     eight minutes by the start, and at the shipped capacity they do not
     converge.

  5. Its price on the two other cases of the eight.
     - lifted5: 146 steps for 128 under any eager merge, by one pack of
       two fields whose overlap is 4.9e-13; 176 at 0.3 (two compactions
       pack, no pack is left at the end); a stall at 0.5 (13 of 29
       pack). A pack fixes its constituents' weights against each other,
       and the program wants them apart. The source's rule never acts on
       lifted5: none of its sources comes from a refused check.
     - cut32: 93 to 114 steps for 90 with a noisy source, at bounds under
       which nothing is packed too; the merge alone costs it 1 to 9 steps
       up to 0.2 and 36 at 0.3.
  6. Seven more programs, at 0.2 (steps/walls; own and joint start
     without the script's hook on the checks, so only the merge acts on
     them):
                   knap12    lift3      own    joint    lift6    lift7    lift8
   as shipped        77/2     65/2   115/11   136/11   302/14   162/24   175/24
   merge alone       82/3     65/2   144/11  3291/11   311/14   192/24   194/24
   noise 1           82/3     65/2   144/11  3291/11   311/14   192/24   194/24
   noise 3           79/3     65/2   144/11  3291/11   311/14   192/24   194/24
   noise 1, full     82/2     65/2   115/11   138/11   302/14   162/24   192/24
     Seconds of the three larger ones:
                    lift6    lift7    lift8
   as shipped       57.63    41.37   143.23
   merge alone      58.81    48.86   111.01
   noise 1          61.05    50.62   115.56
   noise 3          59.20    50.29   124.00
   noise 1, full    60.26    43.83   210.04
     The first four lines are of the merge before every source. own,
     joint, lifted3, lifted7 and lifted8 are one solve under the merge
     alone and under either noise (the rule has nothing to act on
     there); it replaces six sources of lifted6 for the same steps, and
     one of knap12's five. So what moves these programs there is the
     merge: knap12 79 to 82 steps for 77, level two of 6 to 8 3 to 19%
     more, own 144 for 115, and joint 3291 for 136 (C.8).
     "noise 1, full" is the noisy source with the measure at a full
     model (records of 20:46 and 20:57, with eight Julia processes of
     the accuracy study on the efficiency cores: its seconds are not to
     be read beside the others'). Five programs are as shipped or within
     two steps. knap12 takes 82 for 77 there too: no merge is tried (its
     model holds 2 of 12), and the rule replaces one of its three
     sources. lifted8, the one program whose model stays full, takes 192
     for 175: the test packs two pairs at measures of 0.196 and 0.198,
     and with the bound at 0.15, under which neither packs, the solve is
     as shipped to the count (175 steps, 210 checks; 191 s on that busy
     machine, where the solve at 0.2 took 210).
     own's seconds in these records are no measure: it is the first
     two-block program of its process and carries its compilation, some
     twenty seconds of it in the first count under the margin. Solved
     twice in one process, its second solve takes 1.28 s as shipped and
     3.11 s under the merge at 0.2.

  7. The larger sums, one start each, at 0.2 (steps/walls and seconds;
     one more Julia process of this study ran on the efficiency cores):
                                      sum513      sum1025      sum2049
     noise 1, counts by structure    82/4  3.5   201/7 17.9   107/5 13.3
     noise 3, counts by structure   116/7  5.0   115/7 14.7   147/9 43.2
     noise 1, counts as they are    153/4  5.6   133/6 15.1  208/10 60.5
     Three paths, not one path counted three ways: a certain count ends
     one check's bisection at another bracket (E.4) and the solves differ
     from there. Each converges, in steps within what the starts spread
     at 256 and 257 (82 to 229), and the seconds follow the steps and the
     walls kept: a check of the line search at 2049 variables takes 74 ms
     where the solve ends with 5 walls and 161 ms where it ends with 9.
     The flat-diagonal check of E is in all six solves that count by the
     structure: 7 to 9 counts each, none left open.

  9. The ends. Forty-five ends of this study's solves were recomputed in
     BigFloat from the instances' dense terms (the README's section 1),
     and each is what its solve says. Five of them are of the noisy
     source with the measure at the package's trigger (sum81, sum129,
     cut32, sum256, sum257: exact gaps 1.2 to 9.0e-8 of the 1e-7 asked,
     exact residuals 7e-14 at most). No end of a solve with the merge
     before every source was audited; those are the solve's own test.

  8. The merge before every source on the programs of dependent families
     (the merge alone unless a source is named; `joint` and `own` are
     the clocks' two; the family is dependentConstraints.jl's set
     `joint` at the width 1e-5, seeds 3 to 20, twelve variables, first
     start: faceSources.jl's cases joint3..20, of which `joint` is
     joint7).

     8.1 By the bound and the trigger ("every source": the merge before
     every source; steps/walls):
                                       own    joint    lift6    lift7
   as shipped                       115/11   136/11   302/14   162/24
   0.2, at a full model             115/11   138/11   302/14   162/24
   0.05, every source               127/11   125/11   311/14   176/24
   0.1, every source                 115/9   133/11   311/14   176/24
   0.2, every source                144/11  3291/11   311/14   192/24
   0.2, once the model holds 8      150/10   824/11   311/14   169/24
   0.2, every source, V             144/11   738/10   311/14   192/24
     Level two of 6 packs nothing at any of these bounds (its pairs'
     measure is 0.27 at least) and pays 9 steps for the compaction.

     8.2 The family (steps of the eighteen together, their median and
     largest; walls at the end; how the others ended):
                                 converged  steps  median    max  walls
   as shipped                    18 of 18   1900     103    148   9 to 11
   0.2, at a full model          18 of 18   1902     103    148   9 to 11
   noisy 1                       18 of 18   1892   102.5    148   9 to 11
   noisy 1; 0.2, at a full model 18 of 18   1894   102.5    148   9 to 11
   the same, same wall           17 of 18  19157   139.5  15000   2 to 11
                                 (1 at the step budget)
   every source: bound 0         18 of 18   1908     102    148   9 to 11
   every source: 0.05            15 of 18   2481   116.5    387   4 to 11
                                 (2 in the polish, 1 at the resolution)
   every source: 0.1             13 of 18  19108     135  15000   4 to 11
                                 (1 ended `failure`, 1 in the polish, 2 at the
                                 resolution, 1 at the step budget)
   every source: 0.2             15 of 18   6202     151   3291   5 to 11
                                 (1 ended `failure`, 2 in the polish)
   every source: 0.2, V          16 of 18   3262   146.5    738   5 to 11
                                 (1 ended `failure`, 1 in the polish)
   the same, the packing alone   16 of 18   4717     144   1647   5 to 11
                                 (1 ended `failure`, 1 in the polish)
   the same, until a blind spot  15 of 18   3409     115   1324   8 to 11
                                 (3 at the resolution)
     As shipped the eighteen end with 9 to 11 walls of a capacity of 11.
     The same family at 24 variables, seeds 3 to 10 (it is not a matter
     of twelve variables: as shipped these end with 17 to 22 walls, the
     model grown to 24):
                                 converged  steps  median    max  walls
   as shipped                     8 of 8    1004   121.5    145  17 to 22
   every source: 0.2, V           7 of 8    1621   170.5    458  11 to 17
                                 (1 in the polish)
     No bound tried is safe before every source, and a smaller one is
     not safer: thirteen of eighteen converge at 0.1, fifteen at 0.05
     and at 0.2. The compaction is not the cause: with a bound of zero,
     under which nothing packs, the family is as shipped. The packs are.

     8.3 What is safe, and what it costs the sums (the noisy source at
     noise 1 in every line; "every source" is the merge before every
     source; steps/walls, then seconds of the sums):
                           s21    s81   s129   s128   s256   s257  cut32  lift5
   no merge              94/12  94/12 104/16 104/16  99/14  87/13  105/7  128/7
   0.2, at a full model  94/12  94/12 105/13 101/14  98/10   87/8  105/7  128/7
   0.2, every source      99/6   88/5  110/6  114/5  138/8  111/5  102/5  146/7
   the same, V            99/6   88/5  110/6  114/5  138/8  111/5  106/5  146/7
   full model, wait 4     87/4   97/4  135/9  124/7 134/12  100/6  137/4 905/10
   full model, wait 8    115/3  166/7  191/8  204/3  152/8  159/9  371/3 4922/9
   full model, same      126/6   75/4  124/9 131/11 124/10 132/10  123/4  235/5
                           s21    s81   s129   s128   s256   s257
   no merge               0.84   1.51   2.99   2.40   3.30   3.14
   0.2, at a full model   0.88   1.63   2.81   2.37   3.23   3.67
   0.2, every source      0.26   0.63   1.34   1.14   3.76   2.92
     and at 513 to 2049 variables, with the counts of E (steps/walls,
     then seconds):
                            s513    s1025    s2049
   0.2, at a full model    78/12   118/14    85/12
   0.2, every source        82/4    201/7    107/5
   0.2, at a full model     5.19    15.44    20.13
   0.2, every source        3.49    18.04    13.40
     "wait M": a source only after M blocked steps in a row
     (`InnerPolicy.blockSteps`, 2 as shipped; --blockSteps=M), with the
     measure at a full model: the model stays small without a pack (four
     sources in all at 21 and 81 variables), and lifted5 pays for it,
     905 steps for 128 (4922 with 8). "same": the policy's 2, and a
     source only where the solve asks for one along the same wall twice
     in a row (--sameWall): fewer walls for a quarter more steps on the
     sums, lifted5 235 steps, and one of the family's eighteen at its
     budget of 15000 steps (8.2). Any rule that keeps the model small without
     asking whether the program needs the source costs the programs
     that do: the early pack, a limit on the count, the later rank-up.
     With the measure at the package's trigger the sums converge by the
     source alone (at 513 and 2049 variables the model of twelve never
     fills, and no merge is tried). The merge before every source then
     buys the smaller model: 4 to 8 walls for 8 to 14, and at 2049
     variables 125 ms a step for 237.
     Safe means that every program converges, not that a pack is free:
     at the package's own trigger lifted8 pays 17 steps in 175 for two
     packs (C.6).
     With the package's bound on the gap term kept beside the relative
     test (1e-7 |D|, --packGap=1e-7: the form of Quadratics' pull request
     51; two records of 2026-12-29, 00:00) nothing packs on joint or on
     lifted8, which are as shipped to the count (136 and 175 steps), and
     of the four larger sums under the noisy source only sum256 packs
     (98/10); sum129, sum128 and sum257 are as with no merge (104/16,
     104/16, 87/13). So that bound, and not the measure, decides what
     packs there: it keeps lifted8's cost away and most of the sums'
     smaller model with it.

     8.4 What a pack does to such a solve (from --trace):
     - A late pack moves the dual's value by far more than its stage
       resolves. In joint at 0.2 the three packs made at stage 8, where
       the barrier's energy is 4e-8, move the gap term by 74 to 127 times
       that energy; one at stage 9 by 5300 times its stage's, one at
       stage 10 by 1500. A stage's test is of a tenth of the energy.
       The solve is thrown back two stages while the barrier stays
       where it is, and crawls: 3182 of its 3291 steps come after the
       first such pack. With the bound V, joint takes 738 steps, and
       the six sums are unchanged to the step (their packs move the gap
       term by 0.03 to 0.09 of the energy).
     - A pack is one column where the program needs two. With V, joint
       holds 10 packed columns through stages 7 to 9 with its best
       certified dual 2.2 to 2.6e-6 above the optimum (as shipped it
       holds 10 or 11 unpacked sources from stage 3 on and is within
       6e-8 at stage 8). The stages' tests pass: the solve has converged
       for the model it has. Inner solves then run to their 200 steps,
       and the value falls to the optimum's when an eleventh source goes
       in. Without V, 8 of the 37 wall directions that the model took
       in fell in a pack's blind spot and 3 packs were dissolved: the
       model had no room for the others' members.
     - The feasibility phase fails on a packed model. joint9 with V
       reaches the optimum's dual with five columns of eleven sources
       and ends `failure` in its polish (residual 2); joint14 ends in
       the polish, as joint4 and joint18 do at 0.05.
     8.5 The package's own sign of a wrong pack (a wall direction with
     half its weight in a pack's blind spot; the pack is dissolved,
     room permitting) fires on joint at stage 4 and does not save it:
     with the early merge stopped there the solve ends at the method's
     resolution, at a certified dual of -0.0099657 for -0.0099993.
     Of the family's eighteen under that guard fifteen converge and
     three end at the resolution (8.2's last line); the sign fires in
     every one of the eighteen solves, one to six times.

D. WHY, IN SHORT (experimental/faceSources/README.md, sections 2 to 5)
  - For a sum of ones A = 11' + Diag(multipliers): one wall a multiplier,
    each wall's direction on one coordinate, all n of them met at the
    optimum, where n - 1 eigenvalues of A are zero and the moment has one
    or two columns. A refused check returns the trial's lowest
    eigenvector exactly (under either bracket), which is on one
    coordinate.
  - With K sources on single coordinates the penalized dual has no
    stationary point inside the wall unless n - K < sqrt(K), 242 of 257:
    a closed form, checked densely at 20, 21, 81 and 257 variables
    (faceStationary.jl). With two sources that have an entry on every
    coordinate it has one.
  - So as shipped a sum's solve gathers single-coordinate sources until
    its model is full, cannot merge them (B.1), and replaces its weakest:
    sum256 and sum257 do not converge. With a larger model the seconds
    are the path's chance: the same sum from six starts takes 5.6 to
    200 s, by whether the cap's Ritz vectors, which are spread over some
    ten coordinates, come among the first sources.
  - Each remedy alone works on the sums and leaves something: the merge
    alone keeps the count small but still adds a source for about every
    second coordinate (C.2); a spread source alone needs few sources, but
    nothing keeps the model from growing (C.4).

E. THE COUNT AT A FLAT DIAGONAL (src/solve/bordered.jl)
  1. What happens. With few walls a sum's solve is its checks, and at
     2049 variables one check was 37 s of the solve's 47: the first after
     the first source. At that trial every multiplier has one value, to 0
     to 2 units in the last place (the family's uniform point). A is then
     d I plus a part of low rank, its lowest eigenvalue is d itself, n - 2
     fold, and the bisection for lambda_min closes in on it; within
     sqrt(eps) d_max of d (`smallDiagonal`) every row is in the small set.
     `_borderedSystem` then makes B = zeros(T, m + p, m + p) with m = n
     and p = 2: an arrow, allocated dense and factored dense
     (`_negativeInertia`, `_certifiedNegativeInertia`: faer's LBLt and
     the certificate's products). Of that check's systems 98 of 101 are
     of the order n + 2 at 257 variables, 152 of 153 at 513, 157 of 161
     at 1025 and at 2049.
  2. The dense count is not certain there either: certified in 3 of 98,
     3 of 152, 0 of 157 and 0 of 157. The m - p eigenvalues of B that
     equal d - sigma lie under a dense factorization's backward error, and
     the counts come back with bounds as wide as [2, 513]. That is why the
     check builds 100 to 160 systems: with certain counts it builds 6 to 9
     (4 below).
  3. The count by elimination (dearCheck.jl `eliminatedInertia`; in the
     solve's place faceSources.jl `arrowCount`). B = [Delta U; U' C]:
     Delta the shifted diagonal on the small set, U its p columns of the
     border, C the core.
       - Rows with delta_i != 0 leave through the diagonal, which makes no
         fill: i-(B) = #{delta_i < 0} + i-(S), S = C - U' Delta^-1 U.
       - S is counted by `_countWithin` within an entrywise bound: the
         core's own `_formationBound`, plus gamma / (1 - gamma) times
         |C| + |U|' |Delta|^-1 |U|, gamma = (m + 6) eps (a term's quotient
         and product, the sum's additions; delta_i = d_i - sigma itself
         rounds nothing where the two are near).
       - Rows with delta_i == 0 exactly stay, rotated onto p rows (the R
         of their QR factorization), so what is counted has the order p
         to 2p.
     O(m p^2): two thin products of the border with itself.
     Against the exact inertia, in rational arithmetic, of each matrix as
     stored, on the 407 full-order counts of the solves at 257, 513 and
     1025 variables (the reference itself checked on 1923 small arrows):
                         value exact   certain   certain and wrong
       the package's         398           6            0
       by rotation           404         357            0
       by elimination        407         407            0
     (By rotation: the QR of the border within the groups of equal delta,
     the rows that decouple counted by their sign; it needs equal
     entries.) Seconds of those counts at 257 / 513 / 1025 / 2049
     variables: the package's 0.22 / 1.2 / 5.8 / 35.7, the elimination's
     0.004 / 0.011 / 0.007 / 0.013.
     Where the solves do not test it (arrowCounts.jl: matrices made for
     it, clusters of unequal entries of a relative width 1e-15 to 1e-2):
       - shifted entries of both signs: 2000 counts, 2000 certain, 2000
         exact;
       - the shift walked onto an eigenvalue: certain in every count from
         one unit in the last place on (643 of 648; the 5 open ones are at
         the two neighbouring numbers themselves), where the package's
         count of the dense matrix is certain in none of 504 within 4096
         units, in 38 of 72 at 2^20 and in 66 of 72 at 2^30.
       Neither is certain and wrong anywhere.
  4. In the solve's place (faceSources.jl --arrow=64: `_negativeInertia`
     and `_smallSolve` defined again, each calling the package's own
     where the structure is not used or leaves a count open). Solves with
     four `field` sources at most, three starts a size:
                     seconds as it is    by the structure
       sum256         1.32 to 1.58        1.26 to 1.91
       sum257         1.60 to 1.72        1.46 to 2.60
       sum512         2.82 to 3.54        2.02 to 3.17
       sum513         2.37 to 3.47        2.74 to 4.13
       sum1025        8.19 to 9.16        3.86 to 6.11
       sum2049        39.8 to 42.4        10.4 to 13.1
     (The first column is of a quiet machine; the second was timed with
     other Julia processes on the efficiency cores, a load of 7 to 9, and
     its 2.60 is the process's first solve, which compiles the new
     functions.) Every count by the structure was certain, 6 to 9 a
     solve, and none went back to the dense count; the three solves of
     the 18 that have no such check reproduce to the digit. The path
     moves a little where the structure is used: 78.9 steps in the mean
     for 79.1.
     What is left of that check (--dear, one start a size): it is no
     longer among a solve's eight dearest checks at 1025 and 2049
     variables (0.07 to 0.13 s and 0.20 to 0.29 s each), where it took
     5.5 and 37.2 s; at 513 it takes 5 counts for 77. The checks of the
     solve of 2049 then take 10.7 s together, 0.09 s each: linear in the
     rows, and the next cost (Part II's subject).
     Where such a check occurs: not in the shipped solves of 81 to 129
     variables (dearCheck.jl: none of their 132 to 183 checks builds a
     system that keeps half of the rows); with a noisy first source from
     257 variables up, one a solve, the first check after the first
     source (not at 129); and in every solve of B.2 to B.4 at 513
     to 2049 variables. At these starts it comes with a first source that
     is spread.
  5. The solve at the same shift (`_smallSolve`, the Rayleigh quotient's,
     for which the package factors B a second time by an LU) does need
     the small set. By rotations within the groups of equal delta (the QR
     of a group's rows of the border, an LU of the order p a group plus
     p, a division a row) it is O(m p^2), and nearer the solve in BigFloat
     than the dense LU on 576 systems (8.3e-14 for 1.5e-12 at worst). It
     is a solve for the flat diagonal only: for unequal small entries
     nothing was built, and the dense factorization stays.
  6. What to build, in the package's own terms (Sean, on hearing of it:
     "wherever possible we want to reuse existing code"). The package's
     bound of a core's formation is already entrywise in the magnitudes
     of the eliminated terms (`_formationTimes`:
     gamma_K |U_rest|' |D_rest - sigma|^-1 |U_rest|), so it holds for
     small pivots as it stands, and the small set is the partition's
     threshold and nothing else.
       a. A count taken alone: `_partition(compressed, sigma, 0)` (the
          small set is the rows with d_i == sigma exactly), then
          `_borderedSystem(...; forSolving = false)` and
          `_negativeInertia` as they are. At stage 4 that is
          `_countBelowAt` (src/solve/direct/shifts.jl) passing 0 where it
          passes `_threshold(systems)`, and no pivot test.
       b. A shift on a flat diagonal's own value, where every row is an
          exact zero: [0 U; U' C] has as many negative eigenvalues as U
          has columns wherever U has full column rank, whatever C is (it
          is congruent to [0 R; R' 0] and zeros). The rank is certified
          by `_countWithin` of U'U within its product's rounding, and no
          matrix of the order of the rows is formed. (In the prototype:
          from 17 exact zeros.)
       c. A count that a or b leaves open: the present threshold, then
          the extended precision, as now. With a threshold of zero the
          bordered matrix has the order of the exact zeros and the
          columns, so `_formedAgain` (orders up to 200) always applies.
       d. A count read off a system that was built for solving (stage
          4's `_inertiaCount(structure)`, the check's count at the shift
          it solves at): eliminate that system's small set through its
          diagonal on the host, where U_S and d_S are already
          (`_Partition`), with the same entrywise bound; that is
          `arrowCount`. Or take the count alone as in a.
     Measured:
       - faceSources.jl --zeroSet=64 does a to c with the package's own
         functions and nothing else (its `zeroSetCount`, 30 lines). The
         18 solves of 4, and three more by B.2 to B.4 at 513 to
         2049 variables, are then --arrow's to every count and digit
         printed; every count is certain, none left open; in 4 of the 15
         solves that have such a check the shift lands on the diagonal's
         own value (three counts each) and b decides; the seconds at 2049
         variables are 9.6 to 12.3.
       - arrowCounts.jl, test 4, with no function defined again:
         `_countBelowAt` of quadratics whose diagonal is a cluster, with
         the method's smallDiagonal at its sqrt(eps) and at zero. In and
         about the cluster (60 and 300 rows): certain in 661 of 1000 as
         it is, 928 emptied (the 72 open ones at a width of 1e-15). At
         300 rows as it is, no count of a cluster within the small set's
         threshold is certain (0 of 300). The shift walked onto an
         eigenvalue (40 and 200 rows): 552 of 648 as it is, 648 of 648
         emptied. No certain count of either setting is other than the
         exact count of the quadratic as stored (3296 counts).
     What stays: the dense bordered matrix for SOLVING is n^2 in memory
     wherever the small set is all rows, unless 5 is built.
     A flat diagonal is not a special state: where the members of a
     family share a multiplier, as at the lower levels of the hierarchy,
     the diagonal is constant on the family's support, its lowest plateau
     under a part of low rank is an eigenvalue of high multiplicity, and
     a bisection for lambda_min ends on it.
  7. Not covered: product terms and the border's loose rows (the hook
     leaves those systems to the package); complex and mixed quadratics;
     pointwise couplings and rule parts in the diagonal's place; the
     bordered systems of the solves themselves (`forSolving`), whose
     small set is taken at the shift zero; small sets that are neither a
     few rows nor nearly all.

F. WHAT IS NOT SETTLED, AND WHAT WAS NOT LOOKED AT
  1. The overlap's normalization is mine (B.2). Each of its three
     pairings is taken at the constraint where it is largest, so the
     ratio compares the largest cross term with the largest own terms:
     for a sum, max_i |y_ki y_li| over max_i |y_ki| max_i |y_li|. It is
     small for two fields that load different constraints and near one
     for two spread fields, whatever their inner product, which is what
     the superposition of a pack asks; and it passes one for indefinite
     constraints. A ratio taken constraint by constraint, or by the
     fields' Gram, was not tried.
  2. The package's two other guards. The gap term's bound, set against
     the barrier's energy (V of C.8), costs the sums nothing and takes
     the worst of a late pack away; a tenth is the fraction of a
     stage's test and was not swept. A class's accumulated budget was
     not run with the relative measure (--packClass).
  3. A merge that could be tried before every source. As the pack is
     built it cannot (C.8). Three things it would need, none built or
     tried: (a) a pack whose members' weights follow their shares, set
     again at each re-centring from the members' own fields (a solve a
     member a stage, where a pack now saves a column a solve), so that
     a pack saves a column without fixing a ratio; (b) the feasibility
     phase on the members' directions, which the model's memory holds;
     (c) a pack undone where the model has no room for its members: the
     package dissolves one "room permitting", and a full model replaces
     its weakest source instead. And a test of "apart" that the overlap
     is not: the pairs whose packs broke three of the family's programs
     had measures of 0.05 at most.
  4. The trigger: C.8. "Before every rank-up that has a direction, once
     the model holds two" is what was run, and "once it holds eight"
     on the four programs of C.8.1. The compaction then runs where no
     source is added in the end too (a direction that `_seen` covers),
     and it costs: on own, 17 compactions take about a second of a
     solve of 3.1 s (1.3 s as shipped).
  5. The packs' constituents stay in the model's memory of directions (16
     columns in the playground's policy), which fills, and the model then
     grows, its capacity with its memory, though it holds 3 to 8 sources:
     "it grew 1 times" in most sums' records. A pack is cheap as a
     column of the solve and not as host memory.
  6. The noise: C.3. z is drawn anew at each source
     (Xoshiro(1000 + the sources so far)); the starts of C.4 vary the
     multipliers, not the draws.
  7. Coverage by the span (`wallCoverage`, `_seen`, `_unseenWall`). After
     the first stage of the two solves traced, 8 of 10 and 6 of 13 later
     sources were named on the face as another direction of a wall that
     the sources span already, where the barrier held every multiplier.
     With the merge before every source such sources are packed again;
     whether the coverage test itself should change was not studied.
  8. The programs: sums of ones to 2049 variables, cut32, knap12, level
     two of 1..k for k = 3 and 5 to 8, own and joint (the merge only, on
     those two), and joint's family: eighteen programs of twelve
     variables and eight of 24. No weighted sum, no photonic operator,
     nothing complex, one start each outside C.4.
  9. `--limit=4` (no source once the model holds four) appears in E.4
     and in the README's section 5. It is a probe that suits the sums,
     not a rule: lifted5 fails with it.

=====================================================================
PART II. THE ADDENDUM TO THIS MORNING'S MESSAGE
=====================================================================
1. THE SOLVES THAT WERE RUN
   Six cases, each alone, four Julia and four BLAS threads, warm seconds;
   stage 3 at 7125d3e with the playground's stage 2 at ecae646, the
   functions in question defined again in the session.

                       sum21   sum81  sum129  sum128   cut32 lifted5
   52754e0 as it is    0.777   8.604   3.944   1.782   0.251   7.878
   stage 3 as it is    0.660   7.301   3.581   1.687   0.272   7.741
   lean                0.610   6.393   3.297   1.607   0.239   7.572
   product             0.668   6.595   3.123   1.459   0.233   7.794
   vectors             0.648   6.889   3.462   1.643   0.241   7.617
   those three         0.553   5.161   2.764   1.349   0.259   7.776
   inertia             0.534   5.773   3.054   1.501   0.241   7.497
   those four          0.441   4.107   2.420   1.198   0.235   7.610
   turned              0.628   5.677   3.286   1.649   0.241   7.516
   inertia+turned      0.505   4.775   2.949   1.459   0.240   7.525
   the four + turned   0.459   3.811   2.363   1.289   0.237   7.619
   inertia+rayleigh    0.398   4.200   2.683   1.377   0.263   7.450
   none                0.363   3.223   2.147   1.208   0.231   7.476

   - The 1.8 and the 1.5: C.7a, your stage 3, is 1.18 at sum81. With C.7b
     and C.7c on it, 8.604 to 4.775 s and 0.777 to 0.505 s: 1.80 and 1.54.
   - `none` is inertia+rayleigh+lean+product: no decomposition of the
     extended type is left in a count. 2.27 times at sum81 from stage 3,
     2.67 from 52754e0, by the same steps to the same certified dual in
     all 17 digits in the four sums and cut32.
   - lean: the sweeps with their rows mirrored (LeanRotations.jacobi!).
     product: St = V' * AV by _addTwiceTimes! (spanProduct). vectors: the
     readings' two eigenvectors from the recorded rotations (vectorsOf).
     inertia: `counted` by hermitianInertia of S̃ − tI, the parts taken
     with eigen = false through _wallRefined. rayleigh: _wallReadings'
     two eigenpairs from Float64's eigenvectors of S̃, each eigenvalue its
     vector's Rayleigh quotient in the extended type (readingPairs).
     turned: experimental/turnedRotations.
   - cut32 and lifted5 do not move: their seconds are not in the counts.

2. WHICH OF THEM MOVE BITS (your harnesses compare bit for bit)
   lean      the same bits of H, V and the rotations recorded (its test
             asserts it on every family of experimental/turnedRotations,
             complex and BigFloat too).
   inertia   every step and digit as it is, in all six.
   vectors   every step and digit as it is, in all six (the two vectors
             are the accumulated ones' columns to 2 ε).
   product   lifted5's certified dual moves in its twelfth digit, at the
             same steps; the other five as they are.
   rayleigh  lifted5's certified dual moves in its twelfth digit; the
             sums and cut32 as they are.
   turned    sum81 takes 143 steps for 140; the other five as they are.
   Neither move was traced.

3. C.7b, THE PROBE (checkInertia.jl without --variant)
   21 164 S̃ read by the counts of the six solves: the three counts by
   inertia are the eigenvalues' on every one. 2 604 matrices made with an
   eigenvalue a quarter to 1 024 ε‖S̃‖ from zero: the inertia is right on
   every one, the rotations wrong on 2 of 372 at a quarter of an ε, 496
   checked against BigFloat. The allowance is not read from the
   eigenvalues. Of the 21 164, 45% leave an eigenvalue undecided, 33% are
   decided by less than Float64's allowance would be, and 22% have room
   for it: an upper bound on what a first pass in the working precision
   could decide.

4. C.7c, AND A CORRECTION
   experimental/turnedRotations is final: 324 assertions (351 with
   recorded rotations), the table by order and the table by family (53
   matrices). This morning I wrote that turned is as accurate or closer on
   all of them. It is within nε on every matrix in Double64 and 1.5 nε in
   BigFloat, and the closer of the two on 38 to 41 of the 46 turned ones,
   depending on the measure; on five matrices graded over 30 orders of
   magnitude and four of BigFloat's the package's rotations as they are
   come closer, by up to 3.7 times. LAPACK's vectors must not be used for
   the turn (the small eigenvalues of a graded matrix are lost).
   With `none` a count has no decomposition left for it to speed; it
   stands for hermitianEigen's other callers.

5. THE KERNELS ALONE (experimental/eigenCore/measure.jl, one thread)
   lean       1.3 to 1.5 times for the eigenvalues alone from order 8, 1.2
              to 1.35 with the vectors; the same bits in every line.
   vectorsOf  two eigenvectors: 4 times at order 8, 12 at 24, 32 at 64.
   spanProduct  7.4 to 8.4 times from 81 rows, 1 ns a term for 7.3 to
              7.7, as near BigFloat's product as the generic one. At 10⁵
              rows and 96 columns 0.84 s for 6.7 s.
   On main at 29b1252 the same; and its threaded kernel takes this
   product in one piece (the pieces are rows of the result, of which a K
   by K result has K): 835 ms on four threads, 838 on one. The
   projections' measures Fᴴ· have that shape too. Split over the second
   factor's columns they would have the threads and keep their bits.

6. WHAT IS LEFT OF A CHECK UNDER `none` (checkLeft.jl; sum81, sum129)
   The checks go from 6.3 to 2.6 s and from 2.8 to 1.6 s. Of what is left:
   _addTwiceTimes! with its wrapper 33% and 39%, and at these sizes as
   much of that is around the loop as in it (multiply!'s Matrix(B) and
   Matrix(A), lines 29 and 31; the three arrays made and the result put
   together, lines 46 and 60: 14% and 21% of a check's samples, the
   loop's lines 20% and 21%); _gramSolve's substitutions 16% and 8%;
   _wallParts' own arrays 13% and 17%; the three inertias 7% and 3%; the
   readings 6% and 7%.

7. THE CHECKS' BRACKET (Sean's question of what is essential, and his
   suggestion on seeing the first table)
   - checkTolerance.jl: the six solves with DirectEigen's tolerance at 9,
     45, 450, 4 500 and 4.5 × 10⁵ ε. 29 of 30 converge by the solve's own
     test, by other paths. The seconds follow the walls a path gathers:
     12 to 15 walls, 1.5 to 3.1 s at 81 to 129 variables; 20 to 22, 2.6 to
     4.2 s; 24 (the model's limit), 5.5 s, 7.3 s (sum81 as it is) and
     sum129 at 9 ε, which spends its 300 outer passes (157 s).
   - Sean: "the path is not essential by any means", and the bracket
     could be tightened as a solve approaches convergence. So a change
     that moves a path is acceptable to him where the solve converges to
     the same accuracy.
   - checkSchedule.jl: every DirectEigen of the session reads its
     tolerance from one place (its `tolerance` property defined again in
     the session), set at each pass of the outer loop to
     clamp(θ R/s, 4 ε, 10⁻⁸), and to 4 ε for the feasibility phase. Every
     solve converges, to the default's gap and residual or better. A check
     costs 1.5 to 2.5 times less while R/s is at least 10⁻³, 1.4 to 1.8
     down to 10⁻⁶, and nothing less in the last pass. The passes under
     R/s = 10⁻³ and the feasibility phase are 53 to 73% of a sum's seconds
     with the default and 51 to 80% with a schedule: a late check reads as
     many S̃ as an early one (23 to 45), and at sum81 each costs four to
     five times as much as the walls grow from 14 to 24. With `none` as
     well: sum21 0.67 to 0.24 s, sum81 7.2 to 3.8 s.
   - A wider bracket does not take the extended precision out of a sum's
     counts: at 4 500 ε four in ten S̃ still leave an eigenvalue undecided
     (the first solve's residual near the wall), and half of the decided
     ones need the extended allowance.

8. TWO MORE CORRECTIONS TO THIS MORNING'S MESSAGE
   - Its section 2 listed the nearly free changes as written and not run.
     They are run: section 1 above.
   - Its section 3 said the decomposition's sweeps are not needed "if the
     readings take two eigenvectors to a few digits". Measured: the
     eigenvalues so read are within 0.02 and 0.74 of one rounding of ‖S̃‖
     in Float64 of the rotations' on every S̃, the rate ‖Ṽu‖² of the one
     nearest zero within 0.6% on 99 of 100 and 15% at the most; by their
     own size they are far off where they are nothing beside ‖S̃‖.

9. NOT DONE
   The four harnesses for stage 3 (your item 3). The kernel on arrays it
   is given, the wide products on threads, a first pass of a count in the
   working precision, a device's kernel: measured as shares, not built.
