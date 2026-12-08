# ADR-011 experiment report

## Summary

| Grade | Effort | Risk | Impact (others / aim) | Share of the ADR covered by the experiment |
| --- | --- | --- | --- | --- |
| easy | 18 - 30 person-days | medium | medium / high | 70 % |

We tried the riskiest slice of the ADR for real: a node-breaker update that an operator edited by hand is fed back as
a custom topology and runs through the real AC validator (listener, storage, pull, worst-k and remaining stages with a
real `PowsyblRunner`, result message, ORAO summary), and the DC optimizers send every topology of a node-breaker grid
with an annotated node-breaker update next to its action indices. This works end to end on the branch, and a DC
topology gives the same AC metrics and the same strategy hash whether it is sent by update or by indices. The
unreviewed round 2 claims to have resolved the review's cost and robustness objections (strict records on the wire,
parse, hash and warm translation below 1 ms, malformed messages rejected with a reason) and moved the node-breaker
decision onto the preprocessed grid. On the relative scale of the [overview](../experiment-overview.md) the ADR is
easy: the riskiest slice works end to end, the estimate is at the low end of the set, and there is no research question
and no change to the JAX hot path. Most of the work is in the contracts of three packages (the `Topology` message, the
topology table, `OptimizerType`, the stored action set and the meaning of the strategy hash). What keeps the risk at
medium are decisions rather than code: the identity of a topology (which base grid state every hashing consumer
applies), the ingestion flow, which only ADR-002 provides, and the backend, which nobody inspected.

Impact on the other reworks is medium: ADR-009 needs its topology representation, unless it ships first with action
indices, and ADR-010 follows ADR-009. Impact on the aim of this ADR is high: operators can evaluate hand-edited
topologies, which the human-triggered evaluation of ADR-009 needs, and a DC topology gives the same AC metrics whether
it is sent as an update or as indices.

## Learnings and caveats

- Ordering: the branch builds on two unmerged local branches of the ADR author (`feat/orao-export-pst-taps`,
  `fix/ac-validate-exported-node-breaker-updates`, both breaking, about 725 changed lines), which provide the PST
  support of the node-breaker update. They must be reviewed and merged before any ADR-011 PR.
- ADR-002 is a real prerequisite for the operator flow, not only for transport. The AC worker evaluates a custom
  topology only inside a running optimization (after the first DC results and within `runtime_seconds`), and the
  listener has a base grid state, and thus a PST check and a reject target, only then. Malformed messages that arrive
  while the worker idles are only logged. The data model, the annotations, the hash and the message changes can ship
  before ADR-002; the stand-in `OptimizerType.CUSTOM` on the result topic should become an origin column there.
- The ADR text needs corrections, and the implementer proposed a replacement text in NOTES.md: custom topologies are
  evaluated by the AC stage only and only on node-breaker grids (the DC stage is index-based and can neither evaluate
  nor mutate them unless they are decomposed into actions, about 2 person-days, optional); the update travels in
  addition to the action indices and not instead (dropping the indices is a later, separate breaking change, they are
  still read by the DC worker's sent-set, the descriptors, the ORAO fallback and probably the backend); whether a grid
  sends updates is a property of the preprocessed grid, not of a run.
- The strategy hash is the main design decision. A topology with an update is hashed by the canonical form of its
  update, one without by its indices, so every consumer that joins DC and AC results by hash needs both sides in the
  same mode. Round 2 hashes against the base grid state, but only the AC listener applies it, and the action set knows
  only the starting PST taps and coupler states, so a no-op selector or breaker row still changes the hash. Either every
  hashing consumer including the backend applies the same base state, or the hash is computed once by the producer or
  in postgres (ADR-002) and read by everyone. The ADR should decide this. Any new producer of topologies that bypasses
  `attach_node_breaker_updates` reintroduces a hash mismatch, as round 2 found for the unsplit topology.
- Contract and migration changes to plan: `Topology.node_breaker_update` (optional, ignored by old consumers), a JSON
  column on the topology table (JSONB with postgres), `OptimizerType.CUSTOM` (old consumers fail to parse it, and a
  native postgres enum needs a migration), `ActionSet.node_breaker` in the stored action set, and the removal of
  `DCOptimizerParameters.send_node_breaker_updates`. Grid folders preprocessed before the flag load as bus-branch and
  silently send no updates until they are preprocessed again. The flag is read from the first relevant bus group only.
- The strict records use `extra="forbid"`. That rejects typos in hand-written input, but it also makes an older AC
  worker reject a record from a newer producer with an extra key, so the forward compatibility rule has to be decided.
  Records on the wire and pandera dataframes in the runner and exports are two shapes of one update; we should settle on
  one boundary.
- Do not carry pandera dataframes in messages. Round 1 measured about 9 ms to parse one topology with an update against
  0.06 ms without, in a listener that takes up to 10000 messages per poll. Round 2 claims 0.08 to 0.11 ms with records,
  and below 1 ms for hashing and the warm translation also on the large grid (unverified).
- The remaining CPU cost is the first translation of each action, about 11 ms on the large grid through the
  pandera-validated export. About a third of it is pandera's failed `import xarray` probe on every `@pa.check_types`
  call, a pre-existing cost of the whole repository that is worth an issue of its own (pandera 0.34.1). On a grid with
  47028 actions the per-action cache rarely hits early, so a long run spends tens of seconds on first translations.
- Message size: the update makes a `Topology` message 2.3 times larger on the 9-station complex grid (about 1.9 kB) and
  3.6 times on a 200-station grid (about 2.9 kB median, 5.9 kB max), below 100 kB of extra kafka traffic per DC epoch at
  the observed epoch sizes. For time series (ADR-009/010) a strategy is one kafka message, so 96 timesteps at these
  sizes land at roughly 0.3 to 0.6 MB, below but not far from kafka's default 1 MB limit.
- Input validation at the new boundary was the weak spot of round 1 (`"open": "false"` read as open, a null open read
  as closed, a float tap truncated, a missing column stopping the AC listener). Round 2 claims all of these are rejected
  now. Two gaps remain: unknown switch ids are caught only when powsybl applies the update in the runner, and the PST
  range check reads `PSTRange.high_tap`, which `network_data.py` still builds as `low + len(taps)`, one past the highest
  tap, so the listener accepts one tap too many and powsybl rejects it later in the runner.
- Annotations are provenance only. They are indices into `ActionSet.local_actions` and `disconnectable_branches`, so
  they are meaningful only together with the identity of the action set (ADR-016), and the frontend must show the
  validated ones. When an action still counts as realized after a hand edit is a rule, not a fact: round 2 first
  tightened it, which broke a round-1 end-to-end test, and then restricted it to couplers, coupler bays and busbar
  selectors. `split_subs` and `disconnected_branches` of custom topologies are now counted from the update; hand-opened
  injection breakers are not counted.
- Coupling with other ADRs: ADR-016 should carry the node-breaker flag, the PST tap ranges and, ideally, the full
  switch states of the base grid state. ADR-015's bruteforce optimizer must keep attaching updates in both of its
  producers. Consolidating the two bus-group-to-switch-update implementations overlaps with ADR-004, a node-breaker
  update maps directly onto powsybl switch and tap changer remedial actions (ADR-006), and curative actions
  (ADR-001/003) would need one update per contingency state, which this format does not cover.
- The runner contract still holds the action set and the N-1 definition as mutable runner state; a clean
  `run_ac_loadflow(update, contingencies)` is about 3 person-days and touches the Ray runner groups. On the way we fixed
  a pre-existing bug where a failing topology left the AC runner on the worst-k contingency subset.
- Outside this repository: the backend and frontend were not inspected by anyone. They must read the update instead of
  the action-set lookup, accept `custom`, cope with strategy hashes that change meaning and with rejections that carry
  an empty strategy, and offer an API for edited topologies. The review guessed 3 to 8 person-days for that team. No
  powsybl or other upstream work is needed.
- Testing gaps: the kafka-based `main` worker tests and the full package suites never ran, and round 2's own targeted
  runs missed a regression it introduced, so every PR of the rework needs a full suite run. No realistic CGMES grid was
  used: the large grid is a public PGLib case converted to node-breaker form (no PSTs, no N-1 overloads, so the real DC
  filter sends nothing and the epoch numbers there are an upper bound with every topology sent).
- Hardware: everything ran on CPU only (no GPU on the machine), with 2 threads on a shared 16-core machine at load 20
  to 65, so absolute timings are noisy and pessimistic. The DC worker's Python-side translation sits between GPU epochs
  and should be measured again on the production machine with a real repertoire size. Large imports need a cgroup memory
  cap (`systemd-run --user --scope -p MemoryMax=16G`); `ulimit -v` makes the pypowsybl and JAX runtimes fail.

## Experiment state

Branch `experiment/adr-011-evaluate-arbitrary-topologies` (local only, not pushed) in worktree
`.claude/worktrees/adr-011`, head `151fae5d`; the implementer's notes are `docs/experiments/adr-011/NOTES.md` there.
Implemented: annotated node-breaker updates with switching groups and PST taps, strict records on the wire and in
storage, the canonical hash against the base grid state (PST taps and couplers), the node-breaker flag on the stored
action set with one exporter per timestep in both DC optimizers, custom topologies through the AC validator with
metrics from the update, and rejections of malformed input with a reason. Not implemented: ingestion through ADR-002,
the backend and frontend, the full base grid state (selectors and breakers), the runner contract, the consolidation of
the two bus-group-to-switch-update implementations, bus-branch custom topologies and dropping the action indices.

Round 1 (up to `e88476f8`) was reviewed by an independent Fable reviewer on 2026-11-27, who re-ran the targeted tests
and the benchmark and graded it medium, 18 to 30 person-days from main, medium risk, 60 % of the ADR. Round 2
(`635677ea` to `151fae5d`, 31 commits, +2090/-296 lines in the packages) is unreviewed: it was interrupted twice, left
the two WIP commits `0ed31618` and `553f97a0`, and was resumed on 2026-11-30 by the same implementer, who checked and
kept them. We folded round 2 in on 2026-11-30 by reading its commits, the notes and the code, without running tests
or benchmarks, so its measurements and test results are the implementer's claims. Round 2 addresses all seven requests
of the review at least partly, which raises the scope from 60 to 70 %; we kept the grade, the effort range and the risk
because round 2 is unverified, leaves the hash identity, ADR-002 and the backend open, and adds new open decisions
(forward compatibility of the records, re-preprocessing of old grid folders).

The test that sums up the new behaviour is
`test_ac_epoch_evaluates_hand_edited_switch_update_fed_back_as_custom_topology` in
`packages/topology_optimizer_pkg/tests/ac/test_ac_acceptance_integration.py`. The key measurements come from
`docs/experiments/adr-011/bench_node_breaker_update.py --grid complex --out <scratch dir> --n 200` (message size,
export, parse and hash time) and `bench_dc_epoch_topologies.py --data-folder <preprocessed folder> --epochs 10` (new
topologies per DC epoch), both run from the worktree root under `nice -n 15` with `JAX_PLATFORMS=cpu`,
`ENABLE_BEARTYPE=false` and 2 threads, as written down in NOTES.md. The large-grid run uses `--grid-file` with the
PGLib conversion `case6470rte_node_breaker.xiidm`, which lives outside this repository, plus `--import-contingencies 50`
and `--rows-sample 1000` inside a cgroup memory cap.
