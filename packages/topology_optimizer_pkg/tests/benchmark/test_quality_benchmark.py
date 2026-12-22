# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

"""End-to-end test of the quality benchmark, started from the command line like a user does."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
from toop_engine_grid_helpers.powsybl.example_grids import (
    create_complex_grid_battery_hvdc_svc_3w_trafo,
    create_complex_grid_nminus1_definition,
)
from toop_engine_interfaces.nminus1_definition import save_nminus1_definition

REPO_ROOT = Path(__file__).parents[4]
BENCHMARK_SCRIPT = REPO_ROOT / "toop-engine-benchmark" / "quality_benchmark.py"
CONFIG_DIR = REPO_ROOT / "toop-engine-benchmark" / "configs"
N_SELECTION_SEEDS = 3


@pytest.fixture(scope="module")
def grid_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """One folder per grid: the complex grid with its input N-1 definition, and a grid file that cannot be read."""
    root = tmp_path_factory.mktemp("grids")
    for name in ("complex_grid", "broken_grid"):
        (root / name).mkdir()
        save_nminus1_definition(
            root / name / "input_nminus1_definition.json",
            create_complex_grid_nminus1_definition(),
        )
    create_complex_grid_battery_hvdc_svc_3w_trafo(connect_line_out_of_service=True).save(
        root / "complex_grid" / "grid.xiidm"
    )
    (root / "broken_grid" / "grid.xiidm").write_text("not a grid")
    return root


@pytest.fixture(scope="module")
def benchmark_run(grid_dir: Path, tmp_path_factory: pytest.TempPathFactory) -> tuple[subprocess.CompletedProcess[str], Path]:
    """Run the benchmark once with the shipped complex grid configs, shortened to about one second of DC search."""
    work_dir = tmp_path_factory.mktemp("benchmark")
    optimizer_config = json.loads((CONFIG_DIR / "complex_grid_optimizer.json").read_text())
    optimizer_config["dc_params"]["ga_config"]["runtime_seconds"] = 1
    optimizer_config_file = work_dir / "optimizer.json"
    optimizer_config_file.write_text(json.dumps(optimizer_config))

    output_dir = work_dir / "results"
    process = subprocess.run(  # noqa: S603
        [
            sys.executable,
            str(BENCHMARK_SCRIPT),
            f"--grid-dir={grid_dir}",
            f"--importer-config={CONFIG_DIR / 'complex_grid_importer.json'}",
            f"--optimizer-config={optimizer_config_file}",
            f"--output-dir={output_dir}",
            f"--selection-seeds={N_SELECTION_SEEDS}",
        ],
        env={**os.environ, "JAX_PLATFORMS": "cpu"},
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    return process, output_dir


@pytest.mark.timeout(360)
def test_quality_benchmark_reports_dc_ac_mismatch_and_selection_order_when_run_from_cli(
    benchmark_run: tuple[subprocess.CompletedProcess[str], Path],
) -> None:
    process, output_dir = benchmark_run

    # A grid that fails is reported and does not stop the others, but the exit code tells the caller about it
    assert process.returncode == 1, process.stderr[-3000:]
    summary = json.loads((output_dir / "summary.json").read_text())
    grids = {grid["grid"]: grid for grid in summary["grids"]}
    assert set(grids) == {"complex_grid", "broken_grid"}
    assert grids["broken_grid"]["error"]
    grid = grids["complex_grid"]
    assert grid["error"] is None

    # Stage metrics
    importing, dc, ac = (grid["stages"][stage] for stage in ("import", "dc_optimization", "ac_validation"))
    assert min(stage["seconds"] for stage in (importing, dc, ac)) > 0
    assert (importing["n_branches"], importing["n_nodes"], importing["n_relevant_subs"]) == (62, 59, 7)
    assert (importing["n_contingencies"], importing["n_non_converged_contingencies"]) == (8, 1)
    assert importing["n_monitored_elements"] > 0
    assert dc["n_epochs"] >= 1

    # One row per strategy, on both sides of the unsplit grid in DC. The unsplit grid itself is not a strategy.
    strategies = pd.read_csv(output_dir / "strategies.csv")
    assert set(strategies["grid"]) == {"complex_grid"}
    assert strategies["strategy_id"].is_unique
    assert dc["n_strategies"] == ac["n_strategies"] == len(strategies)
    assert (strategies["dc_improvement"] > 0).any()
    assert (strategies["dc_improvement"] < 0).any()
    assert (strategies["dc_improvement"].abs() > 1e-6).all()
    assert {"actions", "disconnections", "pst_setpoints", "rejection_reason"} <= set(strategies.columns)
    assert strategies["epoch"].between(1, dc["n_epochs"]).all()

    # Positive is better on both axes: the DC fitness is maximised, the AC fitness is an overload current in A
    assert strategies["dc_improvement"].to_numpy() == pytest.approx(
        (strategies["dc_fitness"] - dc["unsplit_fitness"]).to_numpy()
    )
    assert strategies["ac_improvement"].to_numpy() == pytest.approx(
        (ac["unsplit_fitness"] - strategies["ac_fitness"]).to_numpy()
    )
    assert ac["unsplit_fitness"] == pytest.approx(997.696, abs=0.01)

    # The main result: how often a DC improvement is confirmed in AC
    dc_better, ac_better = strategies["dc_improvement"] > 0, strategies["ac_improvement"] > 0
    mismatch = grid["mismatch"]
    assert mismatch["dc_better_ac_better"] == (dc_better & ac_better).sum() > 0
    assert mismatch["dc_better_ac_worse"] == (dc_better & ~ac_better).sum()
    assert mismatch["dc_worse_ac_better"] == (~dc_better & ac_better).sum()
    assert mismatch["dc_worse_ac_worse"] == (~dc_better & ~ac_better).sum()
    assert mismatch["confirmed_ratio"] == pytest.approx(ac_better[dc_better].mean())

    # Both settings of the flag replay the order in which production would pick the strategies, which are those that
    # improve in DC. Every replay picks each of them exactly once.
    selection = pd.read_csv(output_dir / "selection.csv")
    candidates = sorted(strategies.loc[dc_better, "strategy_id"])
    replays = selection.groupby(["lower_scores_are_better", "seed"])
    assert set(replays.groups) == {(flag, seed) for flag in (True, False) for seed in range(N_SELECTION_SEEDS)}
    for _, replay in replays:
        assert sorted(replay["strategy_id"]) == candidates
        assert sorted(replay["position"]) == list(range(1, len(candidates) + 1))

    assert set(grid["selection"]) == {"lower_scores_are_better", "higher_scores_are_better"}
    for result in grid["selection"].values():
        assert 1 <= result["median_position_of_best_ac_strategy"] <= len(candidates)

    assert (output_dir / "mismatch.html").stat().st_size > 0
    assert (output_dir / "selection.html").stat().st_size > 0
