# ADR-002 experiment report

## Summary

| Grade | Effort | Risk | Impact (others / aim) | Share of the ADR covered by the experiment |
| --- | --- | --- | --- | --- |
| hard | 35 - 65 person-days | high | high / high | 60 % |

We moved the optimizer coordination from kafka to postgres in two experiments. The first one (2026-11-16/17) built the
queue tables, the DC and the AC worker on postgres and measured the database load. The follow-up (2026-11-27) merged
current main, moved the bruteforce DC search onto the queue, removed kafka from the optimizer package and added
prototypes of versioned schema migrations and of the retention. The mechanism holds: both workers run a job through a
real postgres 17 end to end, including a killed worker, a cancellation, a database outage and a user-triggered
validation job that preempts, and the planned setup of 16 workers loaded the database with 43 transactions per second
on 0.08 of 4 cores. The grade is hard because of size and coupling and not because of feasibility: the remaining work
is well above 30 person-days, the postgres schema replaces the kafka messages as the contract with the api service
outside this repo, which has to switch in lockstep, and a production postgres with a purge has to be operated from the
first day. The risk is high because the failure semantics found new defects in every review round, two known hangs are
unfixed, the liveness rule rests on a variant that never ran against the real workers, and nothing ran on a GPU,
against a truly remote postgres or for hours.

Impact on the other reworks is high: ADR-009 needs its job types for the user-triggered evaluation, ADR-011 its
ingestion flow, and ADR-010 follows ADR-009. Impact on the aim of this ADR is high: job state in one place, priorities
and preemption by user-triggered jobs all work end to end, and 16 workers load the database with only 43 transactions
per second.

## Learnings and caveats

- **Where the effort goes.** The optimizer side needs 29 to 50 person-days from the branch: the open failure policies
  8 to 14, landing the branch as reviewable PRs with human review and merges with main 6 to 10, retention 3 to 5,
  deployment 3 to 6, verification on GPU, remote postgres and soak 3 to 5, the liveness rule 2 to 4, the optional
  derived-open-work variant (V1) 0 to 4, docs and the `.c4` model 2 to 3, a rolling-upgrade rule for migrations 1 to 3
  and a bound on what bruteforce jobs store 1 to 2. The importer queue adds 6 to 10 and is the least grounded item,
  because it was not prototyped. We widened the high end from 60 to 65 because three open checks can change the
  design rather than only cost time: V2 on the real workers, heartbeat gaps during JIT compilation on a GPU, and the
  purge running for hours against the insert stream. Not included: the api side (the reviewer guesses 5 to 15
  person-days on that team) and the loadflow service of `contingency_analysis_pkg` (about 4 more if it is in scope).
  Without the experiments we would expect about 70 to 100 person-days.
- **The schema becomes a cross-team contract.** The api service has to stop producing `StartOptimizationCommand` and
  consuming the results and heartbeat topics, and use `start_optimization`, `start_validation`, `fetch_results` with
  its `(txid, id)` cursor, `get_stage_states` and `cancel_job` instead, with UUIDs as job ids. If that client is not
  written in python, the SQL statements and the schema version are a cross-language contract, which argues for a thin
  client library or service. Workers accept only their exact schema version, so every schema step stops the whole
  fleet; a compatible-range rule (additive steps only) is needed before the api team builds on it.
- **No dual transport.** The branch deletes the kafka path of the optimizer completely. The cutover needs the api side
  switched in lockstep, or old kafka images running beside the new ones, plus a plan for jobs in flight.
- **Ordering with other ADRs.** ADR-009 and ADR-011 depend on ADR-002, so 002 lands first. ADR-011 will change the
  topology table, which stores action indices and hashes them into the topology id, and ADR-010 probably needs the
  timestep or strategy dimension that the experiment dropped. We should design the first schema with these extensions
  in mind, otherwise each later ADR is a migration step that stops the fleet. ADR-015 couples to the new
  `DCOptimizerParameters.optimizer` field ("genetic" or "bruteforce") and the `DcSearch` seam in `dc/worker/worker.py`;
  a CPU-only bruteforce fleet would bring back a routing filter in the claim. The importer queue should be designed
  together with ADR-005. ADR-008 cannot remove kafka completely until the importer, the loadflow service and the kafka
  messages in `interfaces_pkg` have moved.
- **The ADR text is behind the experiment.** A job switch takes 28.7 s, 51 s when two workers load at once, and 10 to
  20 GiB per worker, not "ca 10s". The experiment dropped the per-epoch DC lease (the heartbeat is the only lease),
  StageExecutionHistory, the Strategy table, random topology UUIDs with a hash as unique key (the id is derived from
  the job and the content) and the three statements per epoch (one statement with CTEs), all without harm. It
  recommends against a topology work item per DC topology (V1 saved 18 % disk and 20 % WAL), and the AC selection
  runs in the worker with a random stream per worker, not in a transaction. The preemption rule says when to leave a
  job but not where to go; it should read "the worker moves to the most urgent unattended job above its own". One
  attempt counter answers two questions: a graceful stop, a preemption or a lost response must not use up an attempt,
  as three rolling restarts failed a job. The shared AC stage has no owner: no failure path, nobody who completes it
  and no home for the summary. The confirmation section can now name the end-to-end test and the load measurement,
  which both exist. We should update the ADR and its design details before the implementation starts.
- **Product decisions block the failure policies.** The planned failover time of postgres against the heartbeat
  timeout picks the liveness rule (plain takeover with one fleet-wide timeout, V2, or the watch rule of the branch).
  Also open: the retention period and whether every DC topology is stored, who completes AC stages and writes the
  summary when no AC worker runs, whether a failed loadflow store fails the topology or the worker, whether the AC
  budget includes the grid load and a late full evaluation is accepted, whether a shared loadflow filesystem for all
  AC workers is a requirement, and whether `synchronous_commit = off` is acceptable.
- **Known defects that production has to fix.** A hung main loop keeps its claims for ever, because the heartbeat
  thread proves that the process lives, not that it makes progress. A lasting server error such as a full disk looks
  like "no answer", so the DC worker repeats its last write for ever. AC workers that start together pile up on one
  job (6 of 8 in the clean run, while 22 jobs had no AC worker). Further open: the idle tail of the AC budget, a single
  summary writer, a topology whose failure takes its batch-mates with it, back-off between DC attempts, a grace period
  for full evaluations claimed in time, and a maximum age for jobs that nobody starts (`max_command_age_hours` is
  gone).
- **Storage drives the operations.** A DC topology costs about 1.46 kB of tables and 1.95 kB of WAL, and the AC stage
  looks at about 0.1 % of them; at the DC peak this extrapolates to 55 to 85 GB per day. Bruteforce jobs write 21.7 to
  29.2 % of their workset (oberrhein, a tiny workset). Loadflow files are about 105 MB per evaluated topology under
  `{job_id}/`. `purge_expired_jobs` exists but nothing calls it yet; partitioning by day instead of `DELETE` would cost
  2 to 3 person-days more.
- **Database operations.** `fetch_results` pages below the cluster-wide snapshot xmin, so any long write transaction
  on the same postgres server, also of other applications, stalls every result reader; this argues for a dedicated
  server or at least monitoring. Behind pgbouncer in transaction mode the engine needs `prepare_threshold=None` (30 of
  174 iterations failed without it), and the role needs `statement_timeout`, `lock_timeout` and `jit=off`. Plans on
  tables without statistics were 100 to 500 times slower, so plan checks belong in the test suite. Ops has to provide
  the production postgres, pgbouncer, credentials, monitoring of queue depth, stuck stages and dead workers, an init
  job for the migrations, and the removal of the three optimizer topics. No upstream library work is needed (postgres
  17, psycopg 3, SQLAlchemy 2).
- **The AC stage behaves differently.** `ac/worker.py` and `ac/optimizer.py` are largely rewritten. The runtime
  budget now includes the grid load, survivors are evaluated right after their batch, the selection is no longer
  reproducible from the seed, and a late full evaluation is thrown away. `ACOptimizerParameters` lost
  `remaining_loadflow_wait_seconds` and `max_initial_wait_seconds`; pydantic ignores the extra fields, so old payloads
  still validate with a changed meaning. The first port silently dropped the check for a coupled first grid
  file of the kafka command, so all deleted kafka code needs an audit for further checks. No bruteforce job ran
  through the AC stage end to end.
- **Merge churn.** The branch is about +17 000 / -8 700 lines against main in the packages and the load harness, all
  written by agents with subtle concurrency semantics. The last merge of 14 main commits had 11 conflicting files and
  3 silent breaks without a textual conflict; keeping the branch alive costs about an hour per week of main activity.
  We should land it soon as a PR series (database layer, DC worker, AC worker, removal of kafka) or freeze the AC
  worker on main meanwhile.
- **Test infrastructure.** CI needs docker for postgres 17 and headroom: the end-to-end tests assert takeover times
  within a few seconds, run against pytest timeouts of 300 to 400 s, and two tests timed out under load in the full
  suite (434 passed, 1 skipped, 2 timed out, 37 minutes with two processes) and passed alone. The `grid_folder`
  session fixture takes about 170 s per module under load. The bruteforce tests on main ran on case14, where no split
  improves, and never checked that the bruteforce finds anything.
- **Hardware.** There was no GPU. The DC stage ran on CPU at about 1 topology per second against about 100 planned in
  production. The load figures come from simulated workers against a local postgres behind a 0.5 ms injected delay,
  single runs on a quiet machine. The write cap of 5 000 topologies, the 13 ms epoch write, heartbeat gaps during JIT
  compilation and the determinism of a retry still need a GPU and a remote postgres.

## Experiment state

The branch `experiment/adr-002-postgres-followup` (local only, not pushed, head `6a0aa018`) is checked out in the
worktree `/home/gk5557/Projects/ToOp/.claude/worktrees/adr-002`; the notes are `docs/experiments/adr-002/NOTES.md` and
the report of the first experiment is `docs/experiments/postgres-queue/REPORT.md` there. The liveness variants V1
(`experiment/postgres-queue-derived-work`) and V2 (`experiment/postgres-queue-plain-takeover`) live in the worktrees
`postgres-queue-derived` and `postgres-queue-plain-takeover` next to it and are not merged; a dry run of V2 conflicts
in 5 files.

Implemented and tested against postgres 17: the queue (a job row and one stage work item per stage, priority and FIFO
claims with `SKIP LOCKED`, the heartbeat as the only lease, ownership checks inside the writes, a cancellation that is
never taken back, the job status inferred from its stages, deduplication by topology id, user-triggered validation jobs
with preemption, the staged run of DC, fast-failing AC and AC), the DC worker for the genetic and the bruteforce
search, several AC workers on one job, the incremental result cursor, the end-to-end scenarios, the load measurement,
kafka removed from the optimizer package, and prototypes of the migrations and the retention. Remaining: the liveness
rule, about ten failure policies, the retention wiring, a rolling-upgrade rule, the production deployment, the
importer queue, the api-side switch, the `.c4` model, glossary and `AGENTS.md`, verification on GPU, remote postgres
and soak, and landing the branch as PRs.

There is no unreviewed work for this ADR: no round 2 ran, the branch has no commits after the reviewed head and the
worktree is clean (the `wip:` commits on the machine belong to other ADRs). An Opus implementer ran round 1 on
2026-11-27, and an independent Opus reviewer graded it on 2026-11-30 after rerunning `tests/database` (133 passed),
eight targeted tests (three of them end-to-end scenarios) and the bruteforce share probe. On 2026-11-30 we checked for
round-2 work without running tests, kept grade, risk and scope of the review and widened the high end of the effort for
its open requests.

To reproduce, with docker available (the fixtures start `postgres:17`) and `export
TOOP_TEST_POSTGRES_CONTAINER_PREFIX=adr-002-pg JAX_PLATFORMS=cpu OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
MKL_NUM_THREADS=2 NUMBA_NUM_THREADS=2`:

```bash
cd /home/gk5557/Projects/ToOp/.claude/worktrees/adr-002
uv run pytest packages/topology_optimizer_pkg/tests/database        # 133 passed, about 1 minute
uv run pytest packages/topology_optimizer_pkg/tests/dc/worker/test_dc_worker.py \
    packages/topology_optimizer_pkg/tests/ac/test_ac_worker.py \
    packages/topology_optimizer_pkg/tests/test_ac_dc_integration.py -p no:randomly   # 77 passed, 17.5 minutes loaded
uv run python benchmarks/postgres_queue/load_suite.py production latency sweep headroom size selection plan choose \
    outage idle memory --tag final --duration 600 --package HEAD    # load figures, about 51 minutes, quiet machine
```

The bruteforce share probe (`probe_brute.py` in the notes) is not in the repo; the reviewer reproduced it with an own
script that runs the bruteforce optimizer offline on oberrhein.
