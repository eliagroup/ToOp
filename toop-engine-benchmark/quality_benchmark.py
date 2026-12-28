# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

"""Benchmark how well the strategies found in DC hold in AC, and how early the AC stage picks the best ones.

Runs import, DC optimization and AC validation on every grid of a folder and validates all strategies found.
See docs/benchmark.md for the input and output files.

Usage:
  uv run python toop-engine-benchmark/quality_benchmark.py --grid-dir grids --output-dir results \
      --importer-config toop-engine-benchmark/configs/complex_grid_importer.json \
      --optimizer-config toop-engine-benchmark/configs/complex_grid_optimizer.json
"""

import html
import json
import shutil
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import polars as pl
import pypowsybl
import structlog
import tyro
from fsspec.implementations.dirfs import DirFileSystem
from plotly.subplots import make_subplots
from pydantic import BaseModel, ConfigDict, TypeAdapter
from toop_engine_interfaces.folder_structure import PREPROCESSING_PATHS
from toop_engine_interfaces.loadflow_result_helpers_polars import load_loadflow_results_polars
from toop_engine_interfaces.loadflow_results import ConvergenceStatus
from toop_engine_interfaces.messages.preprocess.preprocess_commands import (
    CgmesImporterParameters,
    PreprocessParameters,
    UcteImporterParameters,
)
from toop_engine_interfaces.messages.preprocess.preprocess_results import PreprocessingSuccessResult
from toop_engine_interfaces.nminus1_definition import load_nminus1_definition
from toop_engine_interfaces.stored_action_set import GridElement, load_action_set
from toop_engine_topology_optimizer.ac.evolution_functions import default_scorer
from toop_engine_topology_optimizer.ac.select_strategy import select_strategy
from toop_engine_topology_optimizer.ac.storage import ACOptimTopology
from toop_engine_topology_optimizer.interfaces.messages.ac_params import ACGAParameters, ACOptimizerParameters
from toop_engine_topology_optimizer.interfaces.messages.commons import OptimizerType
from toop_engine_topology_optimizer.interfaces.messages.dc_params import DCOptimizerParameters
from toop_engine_topology_optimizer.pipeline import (
    GRID_FILE,
    ACScore,
    DCSearchResult,
    FoundTopology,
    import_grid,
    search_dc,
    validate_ac,
)

logger = structlog.get_logger(__name__)

GRID_SUFFIXES = (".zip", ".xiidm", ".uct")
SELECTION_SETTINGS = {"lower_scores_are_better": True, "higher_scores_are_better": False}

PANEL_HEIGHT = 420
PANEL_GAP = 110
# Columns of strategies.csv that can be filtered in the mismatch plot. A column without values is left out.
MISMATCH_FILTERS = {
    "n_split_substations": "Split substations",
    "n_disconnections": "Disconnections",
    "n_changed_psts": "Changed PSTs",
    "pst_tap_steps": "PST tap steps",
    "dc_switching_distance": "Switching distance",
    "n_switches_operated": "Switches operated",
}


class ImporterConfig(BaseModel):
    """The parameters of the import command, without the file paths that the benchmark sets per grid."""

    model_config = ConfigDict(extra="forbid")

    importer_parameters: dict[str, Any]
    preprocess_parameters: PreprocessParameters


class OptimizerConfig(BaseModel):
    """The parameters of the optimization command."""

    model_config = ConfigDict(extra="forbid")

    dc_params: DCOptimizerParameters
    ac_params: ACOptimizerParameters


def importer_parameters_for(grid: Path, config: ImporterConfig) -> CgmesImporterParameters | UcteImporterParameters:
    """Add the files of a grid folder to the importer parameters."""
    grid_files = [file.name for file in grid.iterdir() if file.suffix in GRID_SUFFIXES]
    if len(grid_files) != 1:
        raise ValueError(f"Expected one grid file ({', '.join(GRID_SUFFIXES)}) in {grid}, found {grid_files}")
    return TypeAdapter(CgmesImporterParameters | UcteImporterParameters).validate_python(
        {
            **config.importer_parameters,
            "grid_model_file": grid_files[0],
            "input_nminus1_definition_file": PREPROCESSING_PATHS["input_nminus1_definition_file_path"],
            "data_folder": GRID_FILE.grid_folder,
        }
    )


def import_metrics(result: PreprocessingSuccessResult, work_dir: Path) -> dict[str, Any]:
    """Size of the imported grid and convergence of its initial AC N-1 analysis."""
    definition = load_nminus1_definition(work_dir / "processed" / GRID_FILE.nminus1_definition_file)
    loadflow = load_loadflow_results_polars(DirFileSystem(str(work_dir / "loadflows")), reference=result.initial_loadflow)
    non_converged = loadflow.converged.filter(pl.col("status").is_in(ConvergenceStatus.failed_values()))
    return {
        **result.static_information_stats.model_dump(include={"n_branches", "n_nodes", "n_relevant_subs", "n_actions"}),
        "n_dc_outages": result.static_information_stats.n_nminus1_cases,
        "n_monitored_elements": len(definition.monitored_elements),
        "n_contingencies": len(definition.contingencies),
        "n_non_converged_contingencies": non_converged.select(pl.col("contingency").n_unique()).collect().item(),
    }


@dataclass(frozen=True)
class ElementNames:
    """The names of what the indices in a strategy refer to."""

    substations: list[str]
    """The substation that each action splits."""

    disconnectable_branches: list[str]
    """The branch of each disconnection."""

    psts: list[str]
    """The PST of each setpoint."""

    starting_taps: list[int]
    """The tap of each PST in the unsplit grid."""


def load_element_names(work_dir: Path) -> ElementNames:
    """Load the names of the elements that the strategies of an imported grid can change."""
    processed = work_dir / "processed"
    action_set = load_action_set(processed / GRID_FILE.action_set_file, processed / GRID_FILE.action_set_diff_file)
    # The name of a station is the one of its voltage level, which does not always tell the substation
    network = pypowsybl.network.load(str(processed / GRID_FILE.grid_file))
    levels = network.get_voltage_levels().join(network.get_substations()["name"].rename("substation"), on="substation_id")
    substations = {
        level.Index: f"{level.substation or level.name or level.Index} ({level.nominal_v:g} kV)"
        for level in levels.itertuples()
    }

    def element_name(element: GridElement) -> str:
        # Without a name of its own, a branch is only named after its two buses: "bus 1 ## bus 2 ## "
        name = (element.name or "").strip()
        return element.id if not name or name.endswith("##") else name

    return ElementNames(
        substations=[
            substations.get(station.voltage_level_id, station.name or station.grid_model_id)
            for station in action_set.local_actions
        ],
        disconnectable_branches=[element_name(branch) for branch in action_set.disconnectable_branches],
        psts=[element_name(pst) for pst in action_set.pst_ranges],
        starting_taps=[pst.starting_tap for pst in action_set.pst_ranges],
    )


CHANGE_COLUMNS = (
    "n_split_substations",
    "n_disconnections",
    "n_changed_psts",
    "pst_tap_steps",
    "n_switches_operated",
    "split_substations",
    "disconnected_branches",
    "changed_psts",
)


def describe_changes(strategy: dict[str, Any], names: ElementNames) -> dict[str, Any]:
    """Name and count what a strategy changes, as the CHANGE_COLUMNS of its row in the strategy table."""
    actions, disconnections, setpoints = (
        json.loads(strategy[column]) for column in ("actions", "disconnections", "pst_setpoints")
    )
    tap_changes = [
        (name, start, tap)
        for name, start, tap in zip(names.psts, names.starting_taps, setpoints or names.starting_taps, strict=True)
        if tap != start
    ]
    # The AC stage counts the switches it operates in the grid, and leaves the metric out without any action
    switches = strategy.get("ac_switching_distance", np.nan)
    if pd.isna(switches) and strategy["rejection_reason"] != "error":
        switches = 0
    listed = {
        "split_substations": [names.substations[action] for action in actions],
        "disconnected_branches": [names.disconnectable_branches[index] for index in disconnections],
        "changed_psts": [f"{name}: tap {start} to {tap}" for name, start, tap in tap_changes],
    }
    return {
        "n_split_substations": len(actions),
        "n_disconnections": len(disconnections),
        "n_changed_psts": len(tap_changes),
        "pst_tap_steps": sum(abs(tap - start) for _, start, tap in tap_changes),
        "n_switches_operated": switches,
        **{column: json.dumps(values, ensure_ascii=False) for column, values in listed.items()},
    }


def strategy_table(
    grid: str, dc: DCSearchResult, ac_unsplit_fitness: float, scores: list[ACScore], names: ElementNames
) -> pd.DataFrame:
    """One row per strategy. Positive improvements are better than the unsplit grid, in DC and in AC."""

    def row(strategy_id: int, found: FoundTopology, score: ACScore) -> dict[str, Any]:
        topology, reason = found.topology, score.rejection_reason
        # A failed validation has a placeholder fitness, which must not end up in the plot
        ac_fitness = np.nan if reason is not None and reason.criterion == "error" else score.metrics.fitness
        strategy = {
            "grid": grid,
            "strategy_id": strategy_id,
            "epoch": found.epoch,
            "dc_fitness": topology.metrics.fitness,
            "ac_fitness": ac_fitness,
            "ac_unsplit_fitness": ac_unsplit_fitness,
            # The DC fitness is maximised, the AC fitness is an overload current that is minimised
            "dc_improvement": topology.metrics.fitness - dc.unsplit.fitness,
            "ac_improvement": ac_unsplit_fitness - ac_fitness,
            "rejection_reason": None if reason is None else reason.criterion,
            "actions": json.dumps(topology.actions),
            "disconnections": json.dumps(topology.disconnections),
            "pst_setpoints": json.dumps(topology.pst_setpoints),
            **{f"dc_{name}": value for name, value in topology.metrics.extra_scores.items()},
            **{f"ac_{name}": value for name, value in score.metrics.extra_scores.items()},
        }
        return strategy | describe_changes(strategy, names)

    return pd.DataFrame([row(index, *pair) for index, pair in enumerate(zip(dc.found, scores, strict=True))])


def mismatch_metrics(strategies: pd.DataFrame) -> dict[str, Any]:
    """Count the quadrants of the DC against AC improvement. A failed AC validation counts as worse."""
    dc_better, ac_better = strategies["dc_improvement"] > 0, strategies["ac_improvement"] > 0

    def spearman(rows: pd.DataFrame) -> float | None:
        value = rows["dc_improvement"].corr(rows["ac_improvement"], method="spearman")
        return None if pd.isna(value) else float(value)

    return {
        "dc_better_ac_better": int((dc_better & ac_better).sum()),
        "dc_better_ac_worse": int((dc_better & ~ac_better).sum()),
        "dc_worse_ac_better": int((~dc_better & ac_better).sum()),
        "dc_worse_ac_worse": int((~dc_better & ~ac_better).sum()),
        "confirmed_ratio": float(ac_better[dc_better].mean()) if dc_better.any() else None,
        "spearman": spearman(strategies),
        "spearman_dc_better": spearman(strategies[dc_better]),
    }


def replay_selection(
    dc: DCSearchResult, scores: list[ACScore], ga_config: ACGAParameters, lower_scores_are_better: bool, seed: int
) -> list[int]:
    """Replay the order in which the AC stage picks the strategies, if all of them are available from the start.

    Like in production, only strategies that improve in DC are candidates, and the filter sees the AC results of the
    strategies that were picked before.
    """

    def db_topology(index: int, optimizer_type: OptimizerType) -> ACOptimTopology:
        dc_metrics = dc.found[index].topology.metrics
        is_ac = optimizer_type == OptimizerType.AC
        metrics = scores[index].metrics if is_ac else dc_metrics
        return ACOptimTopology(
            id=index + len(dc.found) if is_ac else index,
            actions=[],
            disconnections=[],
            unsplit=False,
            timestep=0,
            strategy_hash=str(index).encode(),
            optimization_id="replay",
            optimizer_type=optimizer_type,
            fitness=metrics.fitness,
            metrics={**metrics.extra_scores, "fitness_dc": dc_metrics.fitness},
        )

    rng = np.random.default_rng(seed)
    strategies = [
        db_topology(index, OptimizerType.DC)
        for index, found in enumerate(dc.found)
        if found.topology.metrics.fitness > dc.unsplit.fitness
    ]
    validated: list[ACOptimTopology] = []
    order: list[int] = []
    while len(order) < len(strategies):
        picked = select_strategy(
            rng=rng,
            repertoire=[*strategies, *validated],
            candidates=[strategy for strategy in strategies if strategy.id not in order],
            interest_scorer=default_scorer,
            batch_size=ga_config.worst_k_runner_processes,
            lower_scores_are_better=lower_scores_are_better,
            filter_strategy=ga_config.filter_strategy,
        )
        picked_ids = [strategy.id for strategy in picked if strategy.id is not None]
        order += picked_ids
        validated += [db_topology(strategy_id, OptimizerType.AC) for strategy_id in picked_ids]
    return order


def selection_metrics(selection: pd.DataFrame) -> dict[str, Any]:
    """How early each setting picks the best AC strategy, over all seeds."""
    metrics: dict[str, Any] = {}
    for name, flag in SELECTION_SETTINGS.items():
        replays = selection[selection["lower_scores_are_better"] == flag]
        best = replays[replays["ac_improvement"] == replays["ac_improvement"].max()]
        first_best = best.groupby("seed")["position"].min()
        metrics[name] = {
            "median_position_of_best_ac_strategy": None if first_best.empty else float(first_best.median()),
            # Of the largest AC improvement available, 1 means that the best strategy was among the first k picks
            "mean_best_share_after_picks": {
                k: float(replays.loc[replays["position"] <= k].groupby("seed")["best_share"].max().mean())
                for k in (1, 5, 10, 20, 50)
                if not replays["best_share"].isna().all()
            },
        }
    return metrics


def selection_table(
    grid: str, dc: DCSearchResult, scores: list[ACScore], strategies: pd.DataFrame, ga_config: ACGAParameters, seeds: int
) -> pd.DataFrame:
    """One row per pick of every replay, with the share of the best AC improvement that was reached up to this pick."""
    rows = [
        (grid, flag, seed, position, strategy_id)
        for flag in SELECTION_SETTINGS.values()
        for seed in range(seeds)
        for position, strategy_id in enumerate(replay_selection(dc, scores, ga_config, flag, seed), start=1)
    ]
    table = pd.DataFrame(rows, columns=["grid", "lower_scores_are_better", "seed", "position", "strategy_id"])
    table["ac_improvement"] = table["strategy_id"].map(strategies.set_index("strategy_id")["ac_improvement"])
    best = table["ac_improvement"].max()
    reached = table["ac_improvement"].fillna(-np.inf).groupby([table["lower_scores_are_better"], table["seed"]]).cummax()
    # Without a pick that improves in AC, nothing of the best improvement is reached yet
    table["best_share"] = reached.clip(lower=0) / best if best > 0 else np.nan
    return table


def remove_grid_files(output_dir: Path) -> None:
    """Remove the processed grids and loadflow results of a run, which are not needed once the metrics are computed.

    Only removes the folders that import_grid creates, so other files in the output folder are safe.

    Parameters
    ----------
    output_dir : Path
        The output folder of the run.
    """
    grids_dir = output_dir / "grids"
    free_before = shutil.disk_usage(output_dir).free
    for work_dir in sorted(grids_dir.glob("*/")):
        for name in ("processed", "loadflows"):
            shutil.rmtree(work_dir / name, ignore_errors=True)
            if (work_dir / name).exists():
                logger.warning("Could not remove all grid files", folder=str(work_dir / name))
        if not any(work_dir.iterdir()):
            work_dir.rmdir()
    if grids_dir.exists() and not any(grids_dir.iterdir()):
        grids_dir.rmdir()
    free = shutil.disk_usage(output_dir).free
    logger.info("Removed grid files", freed_gb=round((free - free_before) / 1e9, 2), free_gb=round(free / 1e9, 2))


def run_grid(
    grid: Path,
    work_dir: Path,
    importer_config: ImporterConfig,
    optimizer_config: OptimizerConfig,
    seeds: int,
    max_epochs: int,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Run all stages on one grid. Returns its summary, the strategies and the selection replays."""
    jax.clear_caches()
    times = [time.perf_counter()]
    imported = import_grid(
        grid, work_dir, importer_parameters_for(grid, importer_config), importer_config.preprocess_parameters
    )
    times.append(time.perf_counter())
    dc = search_dc(work_dir, optimizer_config.dc_params, max_epochs)
    times.append(time.perf_counter())
    ac_unsplit, scores = validate_ac(
        work_dir, optimizer_config.ac_params, [found.topology for found in dc.found], imported.initial_loadflow
    )
    times.append(time.perf_counter())
    if not dc.found:
        raise ValueError("The DC optimization found no strategies")

    strategies = strategy_table(grid.name, dc, ac_unsplit.fitness, scores, load_element_names(work_dir))
    selection = selection_table(grid.name, dc, scores, strategies, optimizer_config.ac_params.ga_config, seeds)
    n_unsplit_failures = ac_unsplit.extra_scores.get("non_converging_loadflows", 0)
    import_seconds, dc_seconds, ac_seconds = np.diff(times).tolist()
    summary = {
        "grid": grid.name,
        "error": None,
        "stages": {
            "import": {"seconds": import_seconds, **import_metrics(imported, work_dir)},
            "dc_optimization": {
                "seconds": dc_seconds,
                "n_epochs": dc.n_epochs,
                "n_strategies": len(dc.found),
                "unsplit_fitness": dc.unsplit.fitness,
            },
            "ac_validation": {
                "seconds": ac_seconds,
                "n_strategies": len(scores),
                "unsplit_fitness": ac_unsplit.fitness,
                "n_rejected": dict(Counter(strategies["rejection_reason"].dropna())),
                "n_with_more_non_converged_contingencies": sum(
                    score.metrics.extra_scores.get("non_converging_loadflows", 0) > n_unsplit_failures for score in scores
                ),
            },
        },
        "mismatch": mismatch_metrics(strategies),
        "selection": selection_metrics(selection),
    }
    return summary, strategies, selection


def _style(figure: go.Figure, title: str) -> go.Figure:
    figure.for_each_annotation(lambda note: note.update(text=note.text.removeprefix("grid=")))
    figure.update_xaxes(gridcolor="#e7e7e7", showticklabels=True)
    figure.update_yaxes(gridcolor="#e7e7e7", showticklabels=True)
    return figure.update_layout(
        title=title, plot_bgcolor="#ffffff", paper_bgcolor="#ffffff", font_color="#666666", title_font_color="#191919"
    )


def _panel_layout(n_grids: int) -> tuple[int, int, float]:
    """Rows of two panels, the height of the figure and the gap between the rows, so that panels keep their size."""
    rows = (n_grids + 1) // 2
    plot_height = rows * PANEL_HEIGHT + (rows - 1) * PANEL_GAP
    return rows, plot_height + 200, PANEL_GAP / plot_height


def _hover_text(strategy: pd.Series) -> str:
    """Describe what a strategy changes and what it achieves."""

    def listed(column: str) -> str:
        return html.escape(", ".join(json.loads(strategy[column])), quote=False) or "none"

    before, after = strategy["ac_unsplit_fitness"], strategy["ac_fitness"]
    lines = [
        f"<b>Strategy {strategy['strategy_id']}</b>, found in epoch {strategy['epoch']}",
        f"Split substations: {listed('split_substations')}",
        f"Disconnected: {listed('disconnected_branches')}",
        f"PSTs: {listed('changed_psts')}",
        f"AC N-1 overload current: {before:.0f} A initially → {after:.0f} A ({after - before:+.0f} A)",
        f"DC fitness improvement: {strategy['dc_improvement']:.1f}",
        *(
            f"{MISMATCH_FILTERS[name]}: {strategy[name]:.0f}"
            for name in ("dc_switching_distance", "n_switches_operated")
            if pd.notna(strategy.get(name))
        ),
        f"Rejected in AC: {strategy['rejection_reason'] or 'no'}",
    ]
    return "<br>".join(lines)


def plot_mismatch(strategies: pd.DataFrame) -> go.Figure:
    """Scatter the DC against the AC improvement, one panel per grid.

    The figure carries the values to filter by, mismatch_filters.js adds the controls for them to the page.
    """
    grids = strategies["grid"].unique()
    rows, height, gap = _panel_layout(len(grids))
    figure = make_subplots(
        rows=rows, cols=min(len(grids), 2), subplot_titles=[html.escape(grid) for grid in grids], vertical_spacing=gap
    )
    filters = [name for name in MISMATCH_FILTERS if name in strategies and strategies[name].notna().any()]
    for index, grid in enumerate(grids):
        table = strategies[strategies["grid"] == grid]
        # Lists instead of arrays, as Plotly encodes arrays in a way that the script of the page cannot read
        figure.add_scatter(
            name=grid,
            x=table["dc_improvement"].tolist(),
            y=table["ac_improvement"].tolist(),
            customdata=table[filters].astype(object).where(table[filters].notna(), None).to_numpy().tolist(),
            text=[_hover_text(strategy) for _, strategy in table.astype(object).iterrows()],
            hoverinfo="text",
            hoverlabel_align="left",
            mode="markers",
            marker={
                "size": 9,
                "line": {"width": 1, "color": "#ffffff"},
                "color": table["epoch"].tolist(),
                "coloraxis": "coloraxis",
            },
            row=index // 2 + 1,
            col=index % 2 + 1,
        )
    figure.add_hline(y=0, line_color="#666666", line_width=1).add_vline(x=0, line_color="#666666", line_width=1)
    figure.update_xaxes(title="DC fitness improvement").update_yaxes(title="AC N-1 overload current reduction [A]")
    figure.update_layout(
        height=height,
        margin={"t": 120, "b": 80},
        showlegend=False,
        coloraxis={"colorscale": ["#b7d3f8", "#257de0", "#0b2e5c"], "colorbar": {"title": "Found in epoch"}},
        meta={"filters": [{"label": MISMATCH_FILTERS[name], "max": float(strategies[name].max())} for name in filters]},
    )
    return _style(figure, "Strategies in the upper right improve in DC and in AC")


def plot_selection(selection: pd.DataFrame) -> go.Figure:
    """Plot how much of the best AC improvement is reached after each pick, averaged over the seeds."""
    curves = selection.groupby(["grid", "lower_scores_are_better", "position"], as_index=False)["best_share"].mean()
    curves["setting"] = curves["lower_scores_are_better"].map({flag: name for name, flag in SELECTION_SETTINGS.items()})
    _, height, gap = _panel_layout(curves["grid"].nunique())
    figure = px.line(
        curves,
        x="position",
        y="best_share",
        color="setting",
        line_dash="setting",
        color_discrete_map={"lower_scores_are_better": "#257de0", "higher_scores_are_better": "#f47230"},
        facet_col="grid",
        facet_col_wrap=2,
        facet_row_spacing=gap,
        height=height,
        labels={
            "position": "Strategies picked (log scale)",
            "best_share": "Share of the best AC improvement",
            "setting": "Selection",
        },
    )
    # Most of the improvement is reached within the first picks
    figure.update_xaxes(matches=None, type="log", dtick=1).update_yaxes(range=[0, 1.05], tickformat=".0%")
    return _style(figure, "How early the AC stage picks the best strategies").update_layout(
        hovermode="x unified", margin={"t": 120, "b": 80}
    )


def write_plots(output_dir: Path, strategies: pd.DataFrame, selection: pd.DataFrame) -> None:
    """Write mismatch.html and selection.html."""
    filters = Path(__file__).with_name("mismatch_filters.js").read_text()
    plot_mismatch(strategies).write_html(output_dir / "mismatch.html", post_script=filters)
    plot_selection(selection).write_html(output_dir / "selection.html")


def replot(output_dir: Path) -> None:
    """Write the plots of an earlier run again, without running any stage.

    The results of older versions do not describe what the strategies change. This is added to strategies.csv, which needs
    the processed grids of the run, and the original file is kept as strategies_before_replot.csv.

    Parameters
    ----------
    output_dir : Path
        The output folder of the run.
    """
    # Only empty cells are missing values, as the setpoints are "null" if the PSTs were not optimized
    strategies = pd.read_csv(output_dir / "strategies.csv", dtype={"grid": str}, keep_default_na=False, na_values=[""])
    selection = pd.read_csv(output_dir / "selection.csv", dtype={"grid": str})
    strategies["rejection_reason"] = strategies["rejection_reason"].astype(object).where(lambda column: column.notna(), None)
    if not set(CHANGE_COLUMNS) <= set(strategies.columns):
        grids = strategies["grid"].unique()
        missing = [grid for grid in grids if not (output_dir / "grids" / grid / "processed").exists()]
        if missing:
            raise SystemExit(f"The processed grids of {', '.join(missing)} are needed, but were removed from {output_dir}")
        summary = json.loads((output_dir / "summary.json").read_text())
        unsplit_fitness = {
            grid["grid"]: grid["stages"]["ac_validation"]["unsplit_fitness"] for grid in summary["grids"] if "stages" in grid
        }
        names = {grid: load_element_names(output_dir / "grids" / grid) for grid in grids}
        strategies["ac_unsplit_fitness"] = strategies["grid"].map(unsplit_fitness)
        changes = [describe_changes(strategy, names[strategy["grid"]]) for strategy in strategies.to_dict("records")]
        strategies = strategies.join(pd.DataFrame(changes))
        (output_dir / "strategies.csv").rename(output_dir / "strategies_before_replot.csv")
        strategies.to_csv(output_dir / "strategies.csv", index=False)
    write_plots(output_dir, strategies, selection)
    logger.info("Wrote the plots", folder=str(output_dir))


def main(
    grid_dir: Path,
    importer_config: Path,
    optimizer_config: Path,
    output_dir: Path,
    selection_seeds: int = 20,
    max_epochs: int = 20,
    keep_grid_files: bool = False,
) -> int:
    """Benchmark all grids of a folder.

    Two other commands work on the results of an earlier run:
    --replot --output-dir PATH writes the plots again.
    --clean-up --output-dir PATH removes the processed grids and loadflow results.

    Parameters
    ----------
    grid_dir : Path
        Folder with one subfolder per grid, each with a grid file and an input_nminus1_definition.json.
    importer_config : Path
        JSON file with importer_parameters and preprocess_parameters, like in the import command.
    optimizer_config : Path
        JSON file with dc_params and ac_params, like in the optimization command.
    output_dir : Path
        Folder for the results. It must not hold the results of another run.
    selection_seeds : int
        How many times to replay the selection of strategies for the AC validation.
    max_epochs : int
        Stop the DC optimization after this many epochs, or after its runtime_seconds if that comes first.
    keep_grid_files : bool
        Keep the processed grids and loadflow results, which are otherwise removed after each grid.

    Returns
    -------
    int
        The exit code, 1 if any grid failed.
    """
    importer = ImporterConfig.model_validate_json(importer_config.read_text())
    optimizer = OptimizerConfig.model_validate_json(optimizer_config.read_text())
    grids = sorted(folder for folder in grid_dir.iterdir() if folder.is_dir())
    if not grids:
        raise SystemExit(f"No grid folders in {grid_dir}")
    if (output_dir / "summary.json").exists():
        raise SystemExit(f"{output_dir} already holds the results of another run")
    output_dir.mkdir(parents=True, exist_ok=True)

    summaries: list[dict[str, Any]] = []
    strategies: list[pd.DataFrame] = []
    selections: list[pd.DataFrame] = []
    for grid in grids:
        logger.info("Benchmarking grid", grid=grid.name)
        try:
            summary, grid_strategies, grid_selection = run_grid(
                grid, output_dir / "grids" / grid.name, importer, optimizer, selection_seeds, max_epochs
            )
            strategies.append(grid_strategies)
            selections.append(grid_selection)
        except Exception as error:
            logger.exception("Grid failed", grid=grid.name)
            summary = {"grid": grid.name, "error": f"{type(error).__name__}: {error}"}
        if not keep_grid_files:
            remove_grid_files(output_dir)
        summaries.append(summary)
        # Written after every grid, so that an interrupted run keeps its results
        config = {"importer": json.loads(importer_config.read_text()), "optimizer": json.loads(optimizer_config.read_text())}
        (output_dir / "summary.json").write_text(json.dumps({"config": config, "grids": summaries}, indent=2))
        if strategies:
            all_strategies, all_selections = pd.concat(strategies), pd.concat(selections)
            all_strategies.to_csv(output_dir / "strategies.csv", index=False)
            all_selections.to_csv(output_dir / "selection.csv", index=False)
            write_plots(output_dir, all_strategies, all_selections)
    return int(any(summary["error"] for summary in summaries))


def run_cli(args: list[str]) -> int:
    """Run the benchmark, or with --replot or --clean-up only work on the results of an earlier run."""
    for flag, command in (("--replot", replot), ("--clean-up", remove_grid_files)):
        if flag in args:
            tyro.cli(command, args=[arg for arg in args if arg != flag])
            return 0
    return tyro.cli(main, args=args)


if __name__ == "__main__":
    sys.exit(run_cli(sys.argv[1:]))
