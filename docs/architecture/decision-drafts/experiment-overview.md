# ADR experiments - overview

## Summary

Between 2026-11-27 and 2026-11-30 we ran one experiment per ADR draft on a local branch. An Opus implementer built as
much of each ADR as fit into one or two rounds, and an independent reviewer reran the tests and graded the effort, the
risk and the share of the ADR the experiment covered. The grades judge technical difficulty only: we do not count the
acceptance of changes by the powsybl maintainers as a risk, and we count work in powsybl that an ADR needs as our own
work with its technical size and difficulty.

The grades and the risks are relative to this set of ADRs, so that the three levels separate them: four ADRs are easy,
six medium and six hard. Taken as written, the ADRs add up to about 420 - 800 person-days, which is roughly two to four
developer-years. Open technical questions remain for ADR-013 (no throughput gain shown yet, Woodbury against LU updates
unanswered), ADR-010 (the strategy experiment never ran), phase 2 of ADR-003 (curative states in the DC stage) and the
switch current limits in openloadflow that ADR-007 needs. ADR-014 answered its question with a recommendation to reject
it.

Set against the grades, the best value for the effort lies with ADR-011 and ADR-016 (easy, high impact on their aim),
ADR-001 (medium, high impact on both counts) and ADR-008 (medium, high impact on the other reworks). ADR-012 and ADR-015
are easy with medium impact. ADR-002 is high on both counts but hard. ADR-004 and ADR-014 deliver little for their aim
as written. Each ADR folder has an `experiment-report.md` with the details, the learnings and the caveats.

## Effort, risk and impact per ADR

| ADR | Topic | Grade | Effort (person-days) | Risk | Impact (others / aim) | Covered | Grade driver |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [001][r001] | CRAC rework | medium | 18 - 35 | medium | high / high | 55 % | breaks import command and folder |
| [002][r002] | postgres coordination | hard | 35 - 65 | high | high / high | 60 % | size, failure semantics |
| [003][r003] | curative actions | hard | 40 - 90 | high | low / high | 45 % | phase 2 in DC open |
| [004][r004] | asset topology in powsybl | medium | 25 - 45 | medium | low / low | 30 % | real-grid behaviour change |
| [005][r005] | importing ahead of time | medium | 18 - 36 | medium | low / medium | 55 % | reuse hit rate unmeasured |
| [006][r006] | powsybl RA API | hard | 28 - 55 + powsybl | medium | low / medium | 25 % | fitness sign change |
| [007][r007] | violations dataframe | hard | 45 - 80 | high | medium / high | 30 % | switch currents in openloadflow |
| [008][r008] | cleanup 2026 | medium | 20 - 38 | low | high / medium | 60 % | touches all six packages |
| [009][r009] | time-series evaluation | medium | 25 - 45 | medium | medium / high | 55 % | size, memory at scale |
| [010][r010] | time-series optimization | hard | 50 - 100 | high | low / high | 20 % | strategy question open |
| [011][r011] | arbitrary topologies | easy | 18 - 30 | medium | medium / high | 70 % | contract changes, 3 packages |
| [012][r012] | phase angles in DC | easy | 13 - 25 | low | low / medium | 75 % | angle margin uncalibrated |
| [013][r013] | sparse PTDF, route 1 | hard | 30 - 60 | high | low / high | 40 % | no throughput gain on CPU |
| [013][r013] | sparse PTDF, route 2 (Rust) | hard | 55 - 110 | high | low / high | - | desk estimate only |
| [014][r014] | DC solver behind powsybl | medium | 25 - 45 | low | low / low | 45 % | 460 - 1,700x slower; reject |
| [015][r015] | bruteforce mode | easy | 11 - 22 | low | medium / medium | 70 % | three persisted formats |
| [016][r016] | stored action sets | easy | 18 - 32 | low | medium / high | 60 % | real operator files untested |

| Grade | ADRs | Effort (person-days) |
| --- | --- | --- |
| easy | 011, 012, 015, 016 | 60 - 109 |
| medium | 001, 004, 005, 008, 009, 014 | 131 - 244 |
| hard | 002, 003, 006, 007, 010, 013 (route 1) | 228 - 450 |
| all | 16 | 419 - 803 |

The effort includes the work in powsybl for ADR-004 (12 - 20 person-days) and ADR-007 (25 - 40 person-days). For
ADR-006 the experiment did not size it: #4223 covers only remedial actions, so the monitored elements, the objective
and the constraints need a second API, and both need pypowsybl bindings. The totals add the low and the high ends of
the ranges, so the real total most likely sits between them. They overstate the work in two places. If we follow the
ADR-014 recommendation and build only the solver seam, that ADR shrinks to about 8 - 14 person-days, and ADR-008 shares
changed files with 13 of the 15 other branches, so part of its effort is also counted elsewhere. Route 2 of ADR-013
instead of route 1 would add about 25 - 50 person-days.

The grades are relative to this set of ADRs. Easy means about 25 person-days or less, an approach that the experiment
showed working end to end, and no open technical question. Medium means about 25 - 40 person-days, or breaking changes
to messages and stored files across most packages, or an open question whether the approach pays off or scales that
needs measurements on real grids. Hard means more than about 40 person-days, an unsolved technical problem or a high
regression risk in the hot path. The effort is what one experienced ToOp developer needs for the ADR, including tests,
documentation and review.

The risk is relative as well and says how likely the estimate or the approach turns out wrong. Low means the approach
is verified and what remains is known work or decisions. Medium means it is verified on test grids only, or important
parts are unreviewed or unmeasured. High means an unsolved problem, new defects in every review round or a central
claim that the experiment could not show.

## Impact

The impact column rates two things from low to high. The first value says how much the other reworks depend on the ADR
or profit from it. The second says how much the ADR, built as written, delivers for its own aim, which is usually
performance or added flexibility. Cost and risk are not part of the impact; the grade and the risk columns carry them.
We rated the impact from the experiment reports after the reviews, so it has not been reviewed independently.

- **ADR-001** (high / high): ADR-005, ADR-006 and ADR-015 build on its N-1 definition and remedial action scope, and
  ADR-007, ADR-012 and ADR-016 have to fit its limit bands and formats. Precise and reusable operational configuration
  is what the area settings cannot deliver, and step 1 already reproduces the legacy results on five test grids.
- **ADR-002** (high / high): ADR-009 needs its job types for the user-triggered evaluation, ADR-011 its ingestion flow,
  and ADR-010 follows ADR-009. Job state in one place, priorities and preemption by user-triggered jobs all work end to
  end, and 16 workers load the database with only 43 transactions per second.
- **ADR-003** (low / high): only the curative parts of ADR-006 and the action format of ADR-016 touch it. Curative
  actions are a new capability that no other rework delivers, and phase 1 already works end to end in AC.
- **ADR-004** (low / low): ADR-005 becomes less urgent once the asset topology is fast, and the move would invalidate
  the switch index that ADR-016 builds on. The speed-up is real (minutes per import on large grids), but it comes from
  leaving pandas, networkx and pandera, which the lean Python port delivers for 8 - 13 person-days without powsybl, and
  the adoption gain is partial because a ToOp mapping layer stays.
- **ADR-005** (low / medium): no other ADR builds on it. With 200 - 500 relevant stations the reused enumeration and
  master asset topology save tens of seconds each in the time-critical window, but nobody measured how often real
  D-2/D-1 grid pairs pass the guards, and the lean asset topology port of ADR-004 would shrink part of the saving.
- **ADR-006** (low / medium): only the remove overwrite of ADR-001 and a later format change of ADR-016 wait for it. A
  shared format lets ToOp exchange problems and results with other RAOs, but the semantic mapping stays in ToOp
  whatever the transport, so only about a fifth of the glue disappears.
- **ADR-007** (medium / high): ADR-009 and ADR-010 profit most from the memory saving, ADR-003 from the violation
  table, and ADR-012 gains value because the DC check becomes the only angle check. A full N-1 on case1354 runs about
  2.7x faster with about 4.9x less memory, and the gain grows with the grid.
- **ADR-008** (high / medium): its branch overlaps 13 of the 15 other branches, and landing its moves first (optimizer
  interfaces, kafka client, test grid package, the end of the import cycle) shrinks what every later rework has to
  touch. Maintenance and the ty integration get easier, with no change users would notice.
- **ADR-009** (medium / high): ADR-010 builds on its strategy concept and on aligning elements across timesteps. It
  delivers the time-series evaluation the business requires, and the questions the ADR calls difficult have working
  answers.
- **ADR-010** (low / high): no other ADR builds on it. Time-series optimization is a business requirement, and the
  low-rank core handles structural changes between timesteps with less memory than PTDF copies at the same CPU
  runtime; the open strategy question decides how good the results get.
- **ADR-011** (medium / high): ADR-009 needs its topology representation, unless it ships first with action indices,
  and ADR-010 follows ADR-009. Operators can evaluate hand-edited topologies, which the human-triggered evaluation of
  ADR-009 needs, and a DC topology gives the same AC metrics whether it is sent as an update or as indices.
- **ADR-012** (low / medium): nothing waits for it; ADR-013 only has to follow it or go together with it. The DC stage
  can reject topologies with large angles before AC and the angles are exact against DC references, but DC
  underestimates the AC angle by 10 - 15 % on transmission grids (30 - 60 % on the MV grid), so the DC limit needs a
  calibrated margin.
- **ADR-013** (low / high): no other ADR builds on it. It is the only route to grids well above 10k buses, because the
  memory grows linearly (1.87 GB at 46k buses against 5.5 GB for one dense topology at 9k), although a useful search
  throughput is not shown yet.
- **ADR-014** (low / low): only its solver seam matters, as the entry point for ADR-013. The powsybl backend works and
  matches the jax solver, but at 460 - 1,700x slower it is no usable alternative solver for the optimizer.
- **ADR-015** (medium / medium): until the two optimizers are one, every new DC feature has to be wired into both, as
  ADR-012 had to be. The seed-then-explore use case works with a scoring path at least as fast as before, but the gain
  from seeding with trusted actions on real grids is unmeasured.
- **ADR-016** (medium / high): ADR-015 takes its trusted actions from it, ADR-006 needs its switch-state application
  for foreign actions, and ADR-005 and ADR-011 can reuse its format and functions. Operators can pass in their own
  action sets, and the translation is lossless for every action the DC action model can represent (127 of 127 and 133
  of 133 on the complex grid).

## Why the hard ADRs are hard

- **Large and coupled, but feasible:** ADR-002 replaces kafka with postgres as the contract with the api service, and
  its failure semantics found new defects in every review round, with two known hangs unfixed. ADR-006 changes the
  direction of the fitness in the GA, the kafka results and the stored results, its ToOp side alone is 28 - 55
  person-days, and the API work in powsybl comes on top.
- **Open technical question:** ADR-013 is correct and its memory grows linearly, but on the same CPU the sparse batch
  is still about 15 % slower than the dense one at 9k buses, and there is no GPU baseline. ADR-010 has a working
  low-rank DC core for time series but no result for the strategy question. ADR-003 has phase 1 working, while phase 2
  needs a projection of switch actions into the DC action space that the toy-grid spikes do not settle. ADR-007 needs
  current limits on switches and terminals, for which openloadflow has to compute currents through zero-impedance
  switches that are not unique in loops; the ToOp-side switch-over alone would be medium and makes a full N-1 on
  case1354 about 2.7x faster with about 4.9x less memory.

Three medium ADRs deserve a note. ADR-014 is medium in effort but answered with "no": it matches the jax solver to
about 1e-12 MW but is 460 - 1,700x slower per topology, so only its solver seam is worth keeping, as the entry point for
ADR-013. ADR-004 became medium when we stopped counting upstream acceptance: the Java classifier matches production on
all test grids and on 90 voltage levels of a 6,470-bus grid, and the lean Python port (8 - 13 person-days) delivers the
same speed-up without any Java. ADR-009 is medium because its difficult questions have working answers; what stays
open is its memory use on large grids.

## Ordering

The reports name these dependencies between the ADRs. They constrain the order of the work but do not change the
grades:

- ADR-008 should land its pure moves (optimizer interfaces, kafka client, pipeline rename, test grid package) first or
  right after a release, because its branch overlaps most of the others.
- ADR-002 comes before ADR-009 (job type for the human trigger) and provides the ingestion flow of ADR-011. ADR-011
  should settle the topology representation before ADR-009 fixes its storage, and ADR-010 comes after ADR-009.
- ADR-001 comes before ADR-005 and ADR-006; building ADR-005 first means building its guards twice.
- ADR-016 comes before the trusted-action part of ADR-015; the rest of ADR-015 can merge first. We should decide the
  order of ADR-004 and ADR-016 early, because ADR-004 would invalidate the switch index that ADR-016 builds on.
- ADR-012 comes before ADR-013 or together with it, because its angle rows rely on dense PTDF updates. ADR-013 needs
  only the seam from ADR-014.

## Caveats on the numbers

- For ADR-001, 003, 005, 008, 009, 010, 011, 012, 013 and 015 a second round ran but was never reviewed. The reports
  fold it in as unverified and widen the ranges or raise the risk. ADR-002, 004, 006, 007, 014 and 016 had one
  reviewed round only.
- A Fable reviewer graded round 1 of ADR-001, 003, 005, 008, 009, 010, 011, 012, 013 and 015 on 2026-11-27; an Opus
  reviewer graded ADR-002, 004, 006, 007, 014 and 016 on 2026-11-30. The reviewers used an absolute scale (easy up to
  about 10 person-days, hard above about 30) and still counted upstream acceptance. Afterwards and without new tests,
  we regraded ADR-004, 006 and 007 on technical difficulty only, moved all grades and risks to the relative scale
  above, and added the impact ratings.
- The machine had no GPU. Every runtime figure is from a CPU, so ADR-010, 012, 013 and 014 still need a GPU run before
  their performance conclusions hold.
- The experiment code is not meant for review. It lives on the local branches `experiment/adr-<folder>` (ADR-002 on
  `experiment/adr-002-postgres-followup`), with worktrees in `.claude/worktrees/adr-0XX` and the implementer notes in
  `docs/experiments/adr-0XX/NOTES.md` on each branch. Nothing was pushed.

[r001]: 001-crac-rework/experiment-report.md
[r002]: 002-postgres-commands/experiment-report.md
[r003]: 003-curative-actions/experiment-report.md
[r004]: 004-asset-topology-in-powsybl/experiment-report.md
[r005]: 005-importing-ahead-of-time/experiment-report.md
[r006]: 006-powsybl-ra-api/experiment-report.md
[r007]: 007-violations-dataframe/experiment-report.md
[r008]: 008-cleanup-2026/experiment-report.md
[r009]: 009-timeseries-eval/experiment-report.md
[r010]: 010-timeseries-optim/experiment-report.md
[r011]: 011-evaluate-arbitrary-topologies/experiment-report.md
[r012]: 012-phase-angles-in-dc/experiment-report.md
[r013]: 013-sparse-ptdf/experiment-report.md
[r014]: 014-dc-in-powsybl/experiment-report.md
[r015]: 015-bruteforce-mode-in-optimizer/experiment-report.md
[r016]: 016-stored-action-sets/experiment-report.md
