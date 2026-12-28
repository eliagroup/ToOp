# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

"""Unit tests of the evaluation in the quality benchmark, on hand-made strategies."""

import importlib.util
import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from types import ModuleType

import pandas as pd
import plotly.graph_objects as go
import pytest
from toop_engine_grid_helpers.powsybl.example_grids import basic_node_breaker_network_powsybl
from toop_engine_interfaces.messages.preprocess.preprocess_commands import (
    AreaSettings,
    CgmesImporterParameters,
    PreprocessParameters,
)
from toop_engine_topology_optimizer.ac.scoring_functions import INF_FITNESS
from toop_engine_topology_optimizer.interfaces.messages.ac_params import ACGAParameters
from toop_engine_topology_optimizer.interfaces.messages.results import Metrics, Topology, TopologyRejectionReason
from toop_engine_topology_optimizer.pipeline import ACScore, DCSearchResult, FoundTopology, import_grid

AC_UNSPLIT_FITNESS = 100.0


@pytest.fixture(scope="module")
def benchmark() -> ModuleType:
    """The benchmark script, which is not part of a package."""
    path = Path(__file__).parents[4] / "toop-engine-benchmark" / "quality_benchmark.py"
    spec = importlib.util.spec_from_file_location("quality_benchmark", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def results() -> tuple[DCSearchResult, list[ACScore]]:
    """Five strategies with the DC/AC improvements 40/10, 20/50, 10/failed, -10/5 and -20/-30."""
    dc_fitness = [-60.0, -80.0, -90.0, -110.0, -120.0]
    ac_fitness = [90.0, 50.0, INF_FITNESS, 95.0, 130.0]
    found = [
        FoundTopology(
            epoch=1,
            topology=Topology(
                actions=[index],
                disconnections=[],
                pst_setpoints=None,
                metrics=Metrics(fitness=fitness, extra_scores={"split_subs": 1}),
            ),
        )
        for index, fitness in enumerate(dc_fitness)
    ]
    error = TopologyRejectionReason(criterion="error", value_after=0.0, value_before=0.0, threshold=0.0)
    scores = [
        ACScore(
            metrics=Metrics(fitness=fitness, extra_scores={"split_subs": 1}),
            rejection_reason=error if fitness == INF_FITNESS else None,
        )
        for fitness in ac_fitness
    ]
    unsplit = Metrics(fitness=-100.0, extra_scores={})
    return DCSearchResult(unsplit=unsplit, found=found, n_epochs=1), scores


@pytest.fixture
def names(benchmark: ModuleType) -> object:
    """The names of the elements that the strategies of the results fixture change."""
    return benchmark.ElementNames(
        substations=[f"Station {index} (380 kV)" for index in range(5)],
        disconnectable_branches=["Line A", "Line <B>"],
        psts=["PST 1", "PST 2"],
        starting_taps=[5, -3],
    )


def test_mismatch_metrics_counts_failed_validation_as_worse_when_dc_improves(
    benchmark: ModuleType, results: tuple[DCSearchResult, list[ACScore]], names: object
) -> None:
    strategies = benchmark.strategy_table("grid", results[0], AC_UNSPLIT_FITNESS, results[1], names)

    assert strategies["dc_improvement"].tolist() == [40, 20, 10, -10, -20]
    assert strategies["ac_improvement"].tolist() == pytest.approx([10, 50, float("nan"), 5, -30], nan_ok=True)
    metrics = benchmark.mismatch_metrics(strategies)
    assert metrics["dc_better_ac_better"] == 2
    assert metrics["dc_better_ac_worse"] == 1
    assert metrics["dc_worse_ac_better"] == 1
    assert metrics["dc_worse_ac_worse"] == 1
    assert metrics["confirmed_ratio"] == pytest.approx(2 / 3)
    assert metrics["spearman_dc_better"] == pytest.approx(-1.0)


def test_strategy_table_describes_what_a_strategy_changes_when_it_has_all_kinds_of_actions(
    benchmark: ModuleType, results: tuple[DCSearchResult, list[ACScore]], names: object
) -> None:
    dc, scores = results
    changes = {"actions": [1, 3], "disconnections": [0], "pst_setpoints": [5, 1]}
    dc.found[0] = replace(dc.found[0], topology=dc.found[0].topology.model_copy(update=changes))
    scores[0] = replace(scores[0], metrics=Metrics(fitness=90.0, extra_scores={"switching_distance": 7}))

    row = benchmark.strategy_table("grid", dc, AC_UNSPLIT_FITNESS, scores, names).iloc[0]

    assert row["ac_unsplit_fitness"] == AC_UNSPLIT_FITNESS
    assert json.loads(row["split_substations"]) == ["Station 1 (380 kV)", "Station 3 (380 kV)"]
    assert json.loads(row["disconnected_branches"]) == ["Line A"]
    assert json.loads(row["changed_psts"]) == ["PST 2: tap -3 to 1"]
    counts = ["n_split_substations", "n_disconnections", "n_changed_psts", "pst_tap_steps", "n_switches_operated"]
    assert row[counts].tolist() == [2, 1, 1, 4, 7]


def test_plot_mismatch_provides_filters_and_hover_text_when_there_are_two_grids(
    benchmark: ModuleType, results: tuple[DCSearchResult, list[ACScore]], names: object
) -> None:
    dc, scores = results
    dc.found[1] = replace(dc.found[1], topology=dc.found[1].topology.model_copy(update={"disconnections": [0, 1]}))
    tables = [benchmark.strategy_table(grid, dc, AC_UNSPLIT_FITNESS, scores, names) for grid in ("first", "second")]

    figure = benchmark.plot_mismatch(pd.concat(tables))

    assert [trace.name for trace in figure.data] == ["first", "second"]
    filters = {item["label"]: (index, item["max"]) for index, item in enumerate(figure.layout.meta["filters"])}
    column, maximum = filters["Disconnections"]
    assert maximum == 2
    assert [values[column] for values in figure.data[0].customdata] == [0, 2, 0, 0, 0]
    # The DC switching distance was not observed in these results, so it cannot be filtered
    assert "Switching distance" not in filters
    hover = figure.data[1].text[1]
    assert "Station 1 (380 kV)" in hover
    assert "Line A, Line &lt;B&gt;" in hover
    assert "100 A initially → 50 A (-50 A)" in hover


@pytest.mark.parametrize("plot", ["plot_mismatch", "plot_selection"])
def test_plots_keep_panel_height_when_there_are_many_grids(
    benchmark: ModuleType, results: tuple[DCSearchResult, list[ACScore]], names: object, plot: str
) -> None:
    strategies = benchmark.strategy_table("grid", results[0], AC_UNSPLIT_FITNESS, results[1], names)
    selection = benchmark.selection_table("grid", *results, strategies, ACGAParameters(), seeds=1)
    table = strategies if plot == "plot_mismatch" else selection

    figure = getattr(benchmark, plot)(pd.concat([table.assign(grid=f"grid {index:02}") for index in range(40)]))

    bottom, top = figure.layout.yaxis.domain
    plot_height = figure.layout.height - figure.layout.margin.t - figure.layout.margin.b
    assert (top - bottom) * plot_height > 250


def test_load_element_names_returns_substation_with_voltage_when_grid_is_imported(
    benchmark: ModuleType, tmp_path: Path
) -> None:
    basic_node_breaker_network_powsybl().save(tmp_path / "grid.xiidm")
    imported = import_grid(
        source_dir=tmp_path,
        work_dir=tmp_path,
        importer_parameters=CgmesImporterParameters(
            grid_model_file="grid.xiidm",
            data_folder="grid",
            area_settings=AreaSettings(cutoff_voltage=10, control_area=[""], view_area=[""], nminus1_area=[""]),
        ),
        preprocess_parameters=PreprocessParameters(action_set_clip=2**10),
    )

    names = benchmark.load_element_names(tmp_path)

    assert len(names.substations) == imported.static_information_stats.n_actions
    assert set(names.substations) == {"Station2 (225 kV)"}


@pytest.mark.parametrize(("flag", "never_first"), [(True, 0), (False, 2)])
def test_replay_selection_never_starts_with_least_preferred_strategy_when_flag_is_set(
    benchmark: ModuleType, results: tuple[DCSearchResult, list[ACScore]], flag: bool, never_first: int
) -> None:
    """The flag prefers the lowest DC fitness and gives the best DC strategy no weight.

    Without the flag, the scores are shifted by the lowest one, so the worst DC strategy gets no weight.
    """
    orders = [benchmark.replay_selection(*results, ACGAParameters(), flag, seed) for seed in range(50)]

    assert all(sorted(order) == [0, 1, 2] for order in orders)
    assert never_first not in {order[0] for order in orders}


def test_selection_metrics_reports_position_and_reached_share_when_best_is_picked_late(benchmark: ModuleType) -> None:
    strategies = pd.DataFrame({"strategy_id": [0, 1, 2], "ac_improvement": [10.0, 50.0, float("nan")]})
    orders = {True: [2, 0, 1], False: [1, 0, 2]}
    benchmark_replay, benchmark.replay_selection = (
        benchmark.replay_selection,
        lambda _dc, _scores, _config, flag, _seed: orders[flag],
    )
    try:
        table = benchmark.selection_table("grid", None, [], strategies, ACGAParameters(), seeds=2)
    finally:
        benchmark.replay_selection = benchmark_replay

    late = table[(table["lower_scores_are_better"]) & (table["seed"] == 0)]
    assert late["best_share"].tolist() == pytest.approx([0.0, 0.2, 1.0])
    metrics = benchmark.selection_metrics(table)
    assert metrics["lower_scores_are_better"]["median_position_of_best_ac_strategy"] == 3
    assert metrics["higher_scores_are_better"]["median_position_of_best_ac_strategy"] == 1
    assert metrics["higher_scores_are_better"]["mean_best_share_after_picks"][1] == 1.0


@pytest.fixture
def run_benchmark(benchmark: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[..., Path]:
    """Run the benchmark on a good and a failing grid, with stages that only write the files of a work directory."""
    for name in ("bad", "good"):
        (tmp_path / "input" / name).mkdir(parents=True)

    def fake_run_grid(grid: Path, work_dir: Path, *_args: object, **_kwargs: object) -> tuple:
        for file in ("processed/grid/static_information.hdf5", "loadflows/initial/branch_results.parquet"):
            (work_dir / file).parent.mkdir(parents=True)
            (work_dir / file).write_text("large")
        if grid.name == "bad":
            raise ValueError("broken")
        strategies = pd.DataFrame({"grid": [grid.name], "strategy_id": [0]})
        return {"grid": grid.name, "error": None}, strategies, strategies

    monkeypatch.setattr(benchmark, "run_grid", fake_run_grid)
    for plot in ("plot_mismatch", "plot_selection"):
        monkeypatch.setattr(benchmark, plot, lambda _table: go.Figure())

    def run(**options: object) -> Path:
        configs = Path(benchmark.__file__).parent / "configs"
        exit_code = benchmark.main(
            output_dir=tmp_path / "results",
            grid_dir=tmp_path / "input",
            importer_config=configs / "complex_grid_importer.json",
            optimizer_config=configs / "complex_grid_optimizer.json",
            **options,
        )
        assert exit_code == 1  # one grid is broken
        return tmp_path / "results"

    return run


RESULT_FILES = {"summary.json", "strategies.csv", "selection.csv", "mismatch.html", "selection.html"}


def test_main_keeps_only_result_files_when_grids_succeed_or_fail(run_benchmark: Callable[..., Path]) -> None:
    results = run_benchmark()

    assert {path.name for path in results.iterdir()} == RESULT_FILES


def test_run_cli_removes_kept_grid_files_when_cleaning_up_after_a_run(
    benchmark: ModuleType, run_benchmark: Callable[..., Path]
) -> None:
    results = run_benchmark(keep_grid_files=True)
    assert (results / "grids/good/processed/grid/static_information.hdf5").exists()
    assert (results / "grids/bad/loadflows/initial/branch_results.parquet").exists()
    contents = {name: (results / name).read_bytes() for name in RESULT_FILES}

    assert benchmark.run_cli(["--output-dir", str(results), "--clean-up"]) == 0

    assert {path.name: path.read_bytes() for path in results.iterdir()} == contents


def test_run_cli_keeps_foreign_files_when_cleaning_up(benchmark: ModuleType, tmp_path: Path) -> None:
    grid = tmp_path / "grids" / "grid"
    (grid / "processed").mkdir(parents=True)
    (grid / "grid.zip").write_text("an input grid")

    benchmark.run_cli(["--clean-up", "--output-dir", str(tmp_path)])

    assert [path.name for path in grid.iterdir()] == ["grid.zip"]


@pytest.fixture
def old_run(
    benchmark: ModuleType,
    results: tuple[DCSearchResult, list[ACScore]],
    names: object,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Path, pd.DataFrame]:
    """The output folder of a run from before the changes were described, and the strategies of a current run."""
    dc, scores = results
    dc.found[0] = replace(
        dc.found[0],
        topology=dc.found[0].topology.model_copy(update={"actions": [1, 3], "disconnections": [1], "pst_setpoints": [5, 1]}),
    )
    scores[0] = replace(scores[0], metrics=Metrics(fitness=90.0, extra_scores={"switching_distance": 7}))
    current = benchmark.strategy_table("20260101", dc, AC_UNSPLIT_FITNESS, scores, names)
    selection = benchmark.selection_table("20260101", dc, scores, current, ACGAParameters(), seeds=1)
    old_columns = [name for name in current if name != "ac_unsplit_fitness" and name not in benchmark.CHANGE_COLUMNS]
    current[old_columns].to_csv(tmp_path / "strategies.csv", index=False)
    selection.to_csv(tmp_path / "selection.csv", index=False)
    grid = {"grid": "20260101", "stages": {"ac_validation": {"unsplit_fitness": AC_UNSPLIT_FITNESS}}}
    (tmp_path / "summary.json").write_text(json.dumps({"grids": [{"grid": "broken", "error": "failed"}, grid]}))
    (tmp_path / "grids" / "20260101" / "processed").mkdir(parents=True)
    monkeypatch.setattr(benchmark, "load_element_names", lambda _work_dir: names)
    return tmp_path, current


def test_run_cli_adds_changes_to_old_results_when_replotting(
    benchmark: ModuleType, old_run: tuple[Path, pd.DataFrame]
) -> None:
    output_dir, current = old_run
    before = (output_dir / "strategies.csv").read_bytes()

    assert benchmark.run_cli(["--replot", "--output-dir", str(output_dir)]) == 0

    replotted = pd.read_csv(output_dir / "strategies.csv", dtype={"grid": str})
    current.to_csv(output_dir / "expected.csv", index=False)
    expected = pd.read_csv(output_dir / "expected.csv", dtype={"grid": str})
    pd.testing.assert_frame_equal(replotted, expected, check_like=True)
    assert (output_dir / "strategies_before_replot.csv").read_bytes() == before
    mismatch = (output_dir / "mismatch.html").read_text()
    assert "Station 3 (380 kV)" in mismatch
    assert "Rejected in AC: no" in mismatch
    assert (output_dir / "selection.html").exists()


def test_run_cli_replots_without_grid_files_when_changes_are_known(
    benchmark: ModuleType, old_run: tuple[Path, pd.DataFrame]
) -> None:
    output_dir, _ = old_run
    benchmark.run_cli(["--replot", "--output-dir", str(output_dir)])
    benchmark.run_cli(["--clean-up", "--output-dir", str(output_dir)])
    (output_dir / "strategies_before_replot.csv").unlink()
    (output_dir / "mismatch.html").unlink()
    strategies = (output_dir / "strategies.csv").read_bytes()

    benchmark.run_cli(["--replot", "--output-dir", str(output_dir)])

    assert (output_dir / "mismatch.html").exists()
    assert (output_dir / "strategies.csv").read_bytes() == strategies
    assert not (output_dir / "strategies_before_replot.csv").exists()


def test_run_cli_changes_nothing_when_replotting_old_results_without_grid_files(
    benchmark: ModuleType, old_run: tuple[Path, pd.DataFrame]
) -> None:
    output_dir, _ = old_run
    benchmark.run_cli(["--clean-up", "--output-dir", str(output_dir)])
    before = {path.name: path.read_bytes() for path in output_dir.iterdir()}

    with pytest.raises(SystemExit, match="20260101"):
        benchmark.run_cli(["--replot", "--output-dir", str(output_dir)])

    assert {path.name: path.read_bytes() for path in output_dir.iterdir()} == before
