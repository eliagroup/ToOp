# ADR-015 experiment report

## Summary

| Grade | Effort | Risk | Impact (others / aim) | Share of the ADR covered by the experiment |
| --- | --- | --- | --- | --- |
| easy | 11 - 22 person-days | low | medium / medium | 70 % |

We tried to merge the bruteforce optimizer into the Map-Elites DC worker: one worker with a search-strategy seam
selected by the start command, the exhaustive search as a seed phase that scores through the scoring function of the
genetic search, and the use case of the ADR (score every trusted single action, seed the repertoire, then continue with
the genetic search). Round 1 did this and deleted `dc_bruteforce` together with the last use of `run_solver_symmetric`
in the optimizer package. The reviewer confirmed the result and re-measured on CPU that the unified scoring path is at
least as fast as the deleted one. An unreviewed round 2 claims to close most of the reviewer's requests: the duplicate
push is fixed, the seed phase runs distributed, the docs and the `.c4` model are updated, and a trusted marker is
carried from `NetworkData` into the stored and the JAX action set. On the relative scale of the
[overview](../experiment-overview.md) the ADR is easy: the reviewed round already merged the two optimizers, the
estimate is the smallest of the set and there is no research question. The work crosses `interfaces_pkg`,
`dc_solver_pkg` and `topology_optimizer_pkg`, changes three persisted formats and the start command, and its last part
waits for ADR-016, which does not yet define where operators specify trusted actions. We widened the effort range
because round 2 is unverified. The risk is low, because the reviewer re-measured the unified scoring path as at least
as fast as the deleted one; nothing ran on a GPU or on a grid with a realistic action set yet.

Impact on the other reworks is medium: until the two optimizers are one, every new DC feature has to be wired into both,
as ADR-012 had to be. Impact on the aim of this ADR is medium: the seed-then-explore use case works with a scoring path
at least as fast as before, but the gain from seeding with trusted actions on real grids is unmeasured.

## Learnings and caveats

- Ordering: the unification (one worker, seam, seed phase, exhaustive strategy, deletion of `dc_bruteforce`) depends on
  no other ADR and can merge first. Only the source of the trusted actions waits for ADR-016. We should merge the
  trusted marker together with ADR-016's input format, so that `action_set.json` and `static_information.hdf5` change
  once and not twice.
- ADR-001 is named as a dependency, but neither ADR-001 nor its design details mention trusted actions or
  remedial-action selection. Either the dependency is on a part of ADR-001 that is not written yet, or `depends_on`
  should drop it.
- ADR-016 is a one-paragraph draft. The branch proposes to match the operator-given actions (bus group id and asset
  assignment) against the final `local_actions` at the end of preprocessing, because at least four preprocessing steps
  rewrite `branch_action_set` and threading indices through them would be fragile. This matching is not written yet and
  its effort is the least certain item of the ADR.
- Persisted formats (round 2, unverified): `action_set.json` gets an optional `trusted_actions` key, left out while
  empty; because the stored `ActionSet` forbids extra fields, older readers reject every file that marks a trusted
  action. `static_information.hdf5` gets an optional dataset that older readers should ignore (not tested), and the
  `NetworkData` pickle gets an optional field (loading old pickles not tested). We roll out readers before writers.
  The stored model uses `Field(exclude_if=...)`, a recent pydantic 2 feature, while `interfaces_pkg` still declares
  pydantic >=1.10.3.
- The committed fixtures `test_grid_node_breaker/action_set.json` and `static_information.hdf5` in `dc_solver_pkg` no
  longer load with the current loaders, so the repository has no real old-format fixtures for compatibility tests. This
  also matters for the migrations of ADR-016.
- The placeholder `trusted_action_indices` (JAX action indices or `"all"`) changes with every preprocessing run and must
  not reach operators or a stable API. Round 2 adds `"action_set"` to seed from the stored marker; the final interface
  should be a flag.
- Round 2 wrote decisions into the ADR draft on the branch only, not on main: only split actions can be trusted for now
  (disconnections later at small cost, PST taps not), non-improving trusted actions are not pushed, and every improving
  seed topology is pushed once, also if it loses its repertoire cell. The owner should review these before planning.
- Still open in the ADR: where operators see a verdict for every trusted action including the non-improving ones
  (heartbeat field, stopped result or an ADR-002 table, each a message change), which fitness difference counts as an
  improvement (differences of about 1e-12 count today on the complex grid), and whether the exhaustive strategy needs a
  cap on pushed topologies, since it pushes every improving topology and can flood the AC validator on a realistic
  action set.
- "Populates the initial repertoire" holds only per cell: with `cell_depth` 1 only the best seed of each cell stays as a
  parent for the genetic search, while all improving seeds are sent to the results topic.
- Distributed runs: round 1 rejected them with a `ValueError`. Round 2 adds a pmapped twin of the seed scan with
  `all_gather` (about 200 lines, unreviewed), tested on two CPU devices only. The docstring of
  `DCOptimizerParameters.search_strategy` still says the exhaustive search has no distributed optimization.
- Rollout: an old DC worker that receives `search_strategy="exhaustive"` silently runs Map-Elites, because unknown
  fields are ignored, so workers roll out before senders. Deployments that start `dc_bruteforce.worker.main` must switch
  to `dc.worker.worker.main`; the deployment repository is not visible from this machine.
- Behaviour change: the exhaustive search now runs the in-the-loop PST optimization and several timesteps, which the old
  optimizer rejected. `convert_to_topologies` still asserts a single timestep when PSTs are optimized (ADR-010). The
  seed phase moves PSTs only through the in-the-loop optimization; on the complex grid every seed kept its starting
  taps.
- Hardware: the machine has no GPU. The CPU measurements ran with 2 to 4 threads under load averages of 14 to 40 from
  other agents. The seed phase compiles its own scan, once per distinct number of batches (at most two per run); on
  Oberrhein the first seed epoch took 3.4 s (round-1 review) and 5.86 s (round 2), against about 0.05 s warm. Host-side
  enumeration is single-threaded Python (64k to 78k rows/s for a synthetic set of 5000 actions) and can cap the
  exhaustive strategy on a GPU. The example grids (case14 with 24 actions, Oberrhein with 22) are too small for a
  realistic statement.
- The thread settings used for the benchmarks pass `intra_op_parallelism_threads=2` in `XLA_FLAGS` without leading
  dashes, which ends the flag parsing; later flags, and probably this one, are ignored. Repeated measurements should
  fix the flags first.
- ADR-008: the optimizer package no longer uses `run_solver_symmetric`; its remaining users are
  `validate_loadflow_results.py` and `benchmarks.py` in `dc_solver_pkg`.
- ADR-011 can reuse the seed phase with a custom workset as a third workset source instead of a third code path; we
  should plan both together. ADR-010 and ADR-012 reach the exhaustive search for free through the shared scoring
  function.
- Test infrastructure: the Kafka fixtures start a container with the fixed name `test_kafka` on port 9092 and remove
  every container of that name, which collides between xdist workers and between agents. The branch makes the fixture
  of `topology_optimizer_pkg` configurable (`TOOP_TEST_KAFKA_CONTAINER`, `TOOP_TEST_KAFKA_PORT`); the importer, DC
  solver and contingency analysis packages still use the fixed name. The Kafka tests need `--dist loadgroup`.

## Experiment state

The branch `experiment/adr-015-bruteforce-mode-in-optimizer` is local only and not pushed; the worktree is
`.claude/worktrees/adr-015`, base `9c21534d`, round-1 head `d9df9623`, head `e5cdcadb`. The implementer's notes are in
`docs/experiments/adr-015/NOTES.md` on the branch.

Implemented: one DC worker with `search_strategy` (`map_elites` or `exhaustive`) and `trusted_action_indices` in
`DCOptimizerParameters`, the seed phase as one jitted scan over the GA scoring function, host-side
`convert_to_topologies`, the exhaustive strategy that stops with "search space exhausted", launcher flags, migrated
notebooks and the deletion of `dc_bruteforce`. Round 2 adds the duplicate-push fix, the distributed seed phase, tests
for `cell_depth` 3, nodal injection and parallel PST groups, the configurable Kafka fixture, the trusted marker in both
action sets fed from `NetworkData.trusted_actions`, the decisions in the ADR draft, and updates of the glossary,
`docs/topology_optimizer/structure.md`, the package README and `03-storage.c4`, `06-dc-optimizer.c4`,
`11-relations.c4` and `12-parameters.c4` (not validated with the likec4 CLI).

Remaining: setting `NetworkData.trusted_actions` from ADR-016's input, the flag that replaces the placeholder indices,
trusted disconnections, the GPU and large-grid measurement, operator verdicts and seed progress in a message, the
improvement tolerance, the deployment migration and release note, and the Kafka fixtures of the other packages.

Assessment: an Opus implementer ran round 1, which a Fable reviewer graded on 2026-11-27 (medium, 12 to 20
person-days, medium risk, 60 %). The 14 commits after `d9df9623` (round 2) are unreviewed; only the last one carries
the `wip:` prefix and changes only the notes. On 2026-11-30 we folded round 2 into this report from the git history and
the notes, without running tests or benchmarks, and took its claims as unverified: we raised the scope to 70 % and
widened the effort range, and kept the grade and the risk.

Reproduce the key measurements with `JAX_PLATFORMS=cpu` and `nice -n 15` from the worktree root:

- Throughput of both scoring paths: `git checkout 66b8602f` (the last commit with both), then
  `uv run python docs/experiments/adr-015/benchmark_seed_vs_exhaustive.py <data_dir> <case14|oberrhein> <batch_size>
  <n_rows>`.
- Compile time, throughput and host share at the head:
  `uv run python docs/experiments/adr-015/benchmark_seed_compile.py <data_dir> oberrhein 16 4 3`; it is ready for a GPU
  host.
- Duplicate push: `uv run pytest packages/topology_optimizer_pkg/tests/dc/worker/test_seed_phase.py -k no_duplicate`
  fails at `d9df9623` (6 hashes, 5 unique) and should pass at the head.
- Kafka-backed worker tests: `TOOP_TEST_KAFKA_CONTAINER=<name> TOOP_TEST_KAFKA_PORT=<port> uv run pytest
  packages/topology_optimizer_pkg/tests/dc/worker/test_dc_optimizer_worker.py -k "test_main_simple or test_main" -n 2
  --dist loadgroup`.
