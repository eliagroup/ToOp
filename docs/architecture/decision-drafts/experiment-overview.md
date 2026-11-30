# ADR experiments - overview

## Summary

Between 2026-11-27 and 2026-11-30 we ran one experiment per ADR draft on a local branch. An Opus implementer built as
much of each ADR as fit into one or two rounds, and an independent reviewer reran the tests and graded the effort, the
risk and the share of the ADR the experiment covered. The grades judge technical difficulty only: we do not count the
acceptance of changes by the powsybl maintainers as a risk, and we count work in powsybl that an ADR needs as our own
work with its technical size and difficulty.

None of the 16 ADRs came out easy: eight are medium and eight are hard. Taken as written, they add up to about 420 - 800
person-days, which is roughly two to four developer-years. Most hard grades come from size and from contract changes
across packages, not from doubts about feasibility. Open technical questions remain for ADR-013 (no throughput gain
shown yet, Woodbury against LU updates unanswered), ADR-010 (the strategy experiment never ran), phase 2 of ADR-003
(curative states in the DC stage) and the switch current limits in openloadflow that ADR-007 needs. ADR-014 answered
its question with a recommendation to reject it. Each ADR folder has an `experiment-report.md` with the details, the
learnings and the caveats.

## Effort and risk per ADR

| ADR | Topic | Grade | Effort (person-days) | Risk | Covered | What drives the grade |
| --- | --- | --- | --- | --- | --- | --- |
| [001][r001] | CRAC rework | medium | 18 - 35 | medium | 55 % | breaks the import command and folder |
| [002][r002] | postgres coordination | hard | 35 - 65 | high | 60 % | size, failure semantics not yet robust |
| [003][r003] | curative actions | hard | 40 - 90 | high | 45 % | phase 2 in DC open; phase 1 is 14 - 25 |
| [004][r004] | asset topology in powsybl | medium | 25 - 45 | medium | 30 % | behaviour change on real CGMES grids |
| [005][r005] | importing ahead of time | medium | 18 - 36 | medium | 55 % | payoff on real grid pairs unmeasured |
| [006][r006] | powsybl RA API | hard | 28 - 55 + powsybl | medium | 25 % | fitness sign change in GA and results |
| [007][r007] | violations dataframe | hard | 45 - 80 | high | 30 % | switch currents in openloadflow |
| [008][r008] | cleanup 2026 | medium | 20 - 38 | medium | 60 % | touches all six packages |
| [009][r009] | time-series evaluation | hard | 25 - 45 | high | 55 % | size, memory at scale unclear |
| [010][r010] | time-series optimization | hard | 50 - 100 | high | 20 % | strategy question open, no GPU run |
| [011][r011] | arbitrary topologies | medium | 18 - 30 | medium | 70 % | contract changes across three packages |
| [012][r012] | phase angles in DC | medium | 13 - 25 | medium | 75 % | DC angle margin not calibrated |
| [013][r013] | sparse PTDF, route 1 | hard | 30 - 60 | high | 40 % | no throughput gain shown on CPU |
| [013][r013] | sparse PTDF, route 2 (Rust) | hard | 55 - 110 | high | - | desk estimate, not prototyped |
| [014][r014] | DC solver behind powsybl | hard | 25 - 45 | medium | 45 % | 460 - 1,700x slower; reject |
| [015][r015] | bruteforce mode | medium | 11 - 22 | medium | 70 % | three persisted formats change |
| [016][r016] | stored action sets | medium | 18 - 32 | medium | 60 % | real operator files untested |

| Grade | ADRs | Effort (person-days) |
| --- | --- | --- |
| medium | 001, 004, 005, 008, 011, 012, 015, 016 | 141 - 263 |
| hard | 002, 003, 006, 007, 009, 010, 013 (route 1), 014 | 278 - 540 |
| all | 16 | 419 - 803 |

The effort includes the work in powsybl for ADR-004 (12 - 20 person-days) and ADR-007 (25 - 40 person-days). For
ADR-006 the experiment did not size it: #4223 covers only remedial actions, so the monitored elements, the objective
and the constraints need a second API, and both need pypowsybl bindings. The totals add the low and the high ends of
the ranges, so the real total most likely sits between them. They overstate the work in two places. If we follow the
ADR-014 recommendation and build only the solver seam, that ADR shrinks to about 8 - 14 person-days, and ADR-008 shares
changed files with 13 of the 15 other branches, so part of its effort is also counted elsewhere. Route 2 of ADR-013
instead of route 1 would add about 25 - 50 person-days.

The grades follow one rubric. Easy means up to about 10 person-days, mostly in one package, with no more than additive
changes to messages and stored files and low risk. Medium means about 10 - 30 person-days, or work across packages, or
a changed message or file format, with known and manageable risks. Hard means more than about 30 person-days, an open
research question or a high regression risk in the hot path. The effort is what one experienced ToOp developer needs
for the ADR, including tests, documentation and review.

## Why the hard ADRs are hard

- **Large and coupled, but feasible:** ADR-002 replaces kafka with postgres as the contract with the api service, and
  its failure semantics found new defects in every review round, with two known hangs unfixed. ADR-006 changes the
  direction of the fitness in the GA, the kafka results and the stored results, and the ToOp side alone is above 30
  person-days. ADR-009 is above 30 person-days and its memory use on large grids is unclear.
- **Open technical question:** ADR-013 is correct and its memory grows linearly, but on the same CPU the sparse batch
  is still about 15 % slower than the dense one at 9k buses, and there is no GPU baseline. ADR-010 has a working
  low-rank DC core for time series but no result for the strategy question. ADR-003 has phase 1 working, while phase 2
  needs a projection of switch actions into the DC action space that the toy-grid spikes do not settle. ADR-007 needs
  current limits on switches and terminals, for which openloadflow has to compute currents through zero-impedance
  switches that are not unique in loops; the ToOp-side switch-over alone would be medium and makes a full N-1 on
  case1354 about 2.7x faster with about 4.9x less memory.
- **Answered with "no":** ADR-014 matches the jax solver to about 1e-12 MW but is 460 - 1,700x slower per topology.
  Only its solver seam is worth keeping, as the entry point for ADR-013.

ADR-004 moved from hard to medium when we stopped counting upstream acceptance: the Java classifier matches production
on all test grids and on 90 voltage levels of a 6,470-bus grid, and its remaining risk is the behaviour change on real
CGMES exports. The lean Python port (8 - 13 person-days) delivers the same speed-up without any Java.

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
  reviewer graded ADR-002, 004, 006, 007, 014 and 016 on 2026-11-30. The reviewers still counted upstream acceptance;
  we regraded ADR-004, 006 and 007 afterwards on technical difficulty only, without new tests.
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
