"""N-2- und N-3-Analyse nur mit Split MODF (GPU) für alle Netze. Ergebnisse als CSV.

Der Code für Netzmodell und Split MODF stammt aus den Zellen 1 bis 4 von lodf_vs_modf.ipynb. Jedes Netz läuft in einem
eigenen Prozess (N-2 und N-3 nacheinander mit demselben Modell).

Wenn es mehr Kombinationen gibt, als im Zeitbudget (BUDGET_S je Netz und Ausfalltiefe) gerechnet werden können, wird eine
gleichverteilte Zufallsstichprobe aller Ausfallmengen gezogen (Spalte "modus" = "stichprobe"), sonst werden alle gerechnet
("voll").

Kontrollen je Lauf (ohne LODF als Hauptverfahren):
- Netzteilung der GPU gegen networkx an einer Stichprobe,
- ausgefallene Zweige haben Fluss 0, behaltene Flüsse sind endlich,
- rank_loss passt zur Netzteilung (ohne Teilung 0, mit Teilung mindestens 1),
- kleine Stichprobe nicht teilender Fälle gegen sequentielle LODF.

Aufruf (aus dem Ordner ToOp, GPU möglichst frei):
    .venv/bin/python packages/dc_solver_pkg/src/toop_engine_dc_solver/eigene_nodebooks/run_n2_n3_split_modf.py
Einzelnes Netz:  ... run_n2_n3_split_modf.py case14
Anderes Budget: ... run_n2_n3_split_modf.py --budget 120
"""

import itertools
import json
import re
import subprocess
import sys
import time
import warnings
from math import comb
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_alle_netze as base  # noqa: E402  (Netzliste und Pfade)

ERGEBNIS_DIR = HERE / "ergebnisse"
AUSFALL_TIEFEN = (2, 3)
BUDGET_S = 60.0  # reine GPU-Rechenzeit je Netz und Ausfalltiefe
MIN_FAELLE = 2000
MAX_FAELLE = 2_000_000
STICHPROBE_NETWORKX = 200
STICHPROBE_LODF = 500
SEED = 0


def _load_notebook_namespace() -> dict:
    """Führt die Zellen 1 bis 4 des Notebooks aus und liefert deren Namensraum."""
    warnings.filterwarnings("ignore")
    cells = ["".join(c["source"]) for c in json.loads(base.NOTEBOOK.read_text())["cells"]][:4]
    code = "display = print\n" + "\n\n".join(cells)
    code = re.sub(r"^NETZ = .*$", "NETZ = None", code, count=1, flags=re.M)
    ns: dict = {"__name__": "run_n2_n3"}
    exec(compile(code, "notebook", "exec"), ns)  # noqa: S102
    return ns


def _enumerate_all(n_branches: int, k: int, np) -> "np.ndarray":
    """Alle k-elementigen Ausfallmengen (aufsteigend sortierte Zweig-Indizes)."""
    flat = np.fromiter(
        itertools.chain.from_iterable(itertools.combinations(range(n_branches), k)),
        dtype=np.int32,
        count=comb(n_branches, k) * k,
    )
    return flat.reshape(-1, k)


def _sample(n_branches: int, k: int, n_wanted: int, rng, np) -> "np.ndarray":
    """Gleichverteilte Zufallsstichprobe verschiedener k-elementiger Ausfallmengen (ohne doppelte Mengen)."""
    found = np.empty((0, k), dtype=np.int32)
    while len(found) < n_wanted:
        draw = np.sort(rng.integers(0, n_branches, size=(int((n_wanted - len(found)) * 1.2) + 16, k), dtype=np.int32), axis=1)
        draw = draw[(np.diff(draw, axis=1) > 0).all(axis=1)]
        found = np.unique(np.concatenate([found, draw]), axis=0)
    return found[rng.permutation(len(found))[:n_wanted]]


def run_one(name: str) -> list[dict]:
    """Rechnet N-2 und N-3 für ein Netz im aktuellen Prozess."""
    ns = _load_notebook_namespace()
    np, pd, jax, jnp = ns["np"], ns["pd"], ns["jax"], ns["jnp"]

    start = time.perf_counter()
    model = ns["_build_model"](ns["make_factory"](str(base.NETZE_DIR / base.NETZE[name])))
    t_model = time.perf_counter() - start
    n_branches = len(model["branches"])
    arrays = ns["_to_device"](model)
    n_real = arrays["n_real_buses"]
    intact_islands = ns["_count_islands"](model, set())
    block_size = int(min(8192, max(64, 2e9 / (80 * n_branches))))

    @jax.jit
    def metrics(split_flow, main_bus, main_monitored, imbalance, rank_loss, outages):
        """Kennzahlen je Ausfallmenge, auf der GPU aus den Split-MODF-Ergebnissen berechnet."""
        splits = ~main_bus[:, :n_real].all(axis=1)
        finite = jnp.where(main_monitored, jnp.isfinite(split_flow), True).all(axis=1)
        valid = outages >= 0
        safe = jnp.where(valid, outages, 0)
        outage_flow = jnp.abs(jnp.take_along_axis(split_flow, safe, axis=1))
        outage_kept = jnp.take_along_axis(main_monitored, safe, axis=1)
        outage_err = jnp.where(valid & outage_kept, outage_flow, 0.0).max(axis=1)
        return splits, main_monitored.sum(axis=1), finite, outage_err, jnp.abs(imbalance), rank_loss

    def run_block(block):
        flow, main_bus, main_monitored, imbalance, rank_loss = ns["_split_modf_block"](arrays, block)
        return metrics(flow[0], main_bus, main_monitored, imbalance[0], rank_loss, block)

    rng = np.random.default_rng(SEED)
    rows = []
    for k in AUSFALL_TIEFEN:
        total = comb(n_branches, k)
        # Zeit je Fall an einem Probeblock messen (nach Aufwärmlauf), daraus die Zahl der Fälle im Zeitbudget bestimmen
        probe = jnp.asarray(_sample(n_branches, k, min(block_size, total), rng, np), dtype=jnp.int32)
        jax.block_until_ready(run_block(probe))
        t0 = time.perf_counter()
        jax.block_until_ready(run_block(probe))
        per_case = (time.perf_counter() - t0) / len(probe)
        n_wanted = int(min(MAX_FAELLE, max(MIN_FAELLE, BUDGET_S / per_case)))
        if total <= n_wanted:
            outages, mode = _enumerate_all(n_branches, k, np), "voll"
        else:
            outages, mode = _sample(n_branches, k, n_wanted, rng, np), "stichprobe"

        blocks = ns["_blocks"](outages, block_size)
        parts, seconds = [], 0.0
        for block in blocks:
            t0 = time.perf_counter()
            result = jax.block_until_ready(run_block(block))
            seconds += time.perf_counter() - t0
            parts.append(jax.device_get(result))
        n = len(outages)
        splits, n_kept, finite, outage_err, imbalance, rank_loss = (np.concatenate(c)[:n] for c in zip(*parts, strict=True))

        # Kontrolle 1: Netzteilung der GPU gegen networkx
        sample = rng.choice(n, min(STICHPROBE_NETWORKX, n), replace=False)
        nx_splits = np.array([ns["_count_islands"](model, set(outages[i].tolist())) > intact_islands for i in sample])
        nx_mismatch = int((nx_splits != splits[sample]).sum())

        # Kontrolle 2: nicht teilende Fälle gegen sequentielle LODF (nur eine kleine Stichprobe)
        nonsplit_idx = np.flatnonzero(~splits)
        lodf_n, lodf_max, lodf_undef = 0, float("nan"), 0
        if len(nonsplit_idx):
            pick = rng.choice(nonsplit_idx, min(STICHPROBE_LODF, len(nonsplit_idx)), replace=False)
            check = jnp.asarray(outages[pick], dtype=jnp.int32)
            s_flow, s_bus, s_mon, _, _ = ns["_split_modf_block"](arrays, check)
            l_flow, l_def = ns["_lodf_block"](arrays, check)
            diff = ns["_block_metrics"](s_flow[0], l_flow, s_mon, s_bus[:, :n_real])[0]
            lodf_n, lodf_max, lodf_undef = len(pick), float(diff.max()), int((~l_def).sum())

        nonsplit = ~splits
        rows.append(
            {
                "netz": name,
                "k": k,
                "modus": mode,
                "kombinationen_gesamt": total,
                "faelle": n,
                "teilend": int(splits.sum()),
                "nicht_teilend": int(nonsplit.sum()),
                "anteil_teilend": float(splits.mean()),
                "gpu_split_s": seconds,
                "us_pro_fall": seconds / n * 1e6,
                "faelle_pro_s": n / seconds,
                "nicht_endlich": int((~finite).sum()),
                "ausfallfluss_max_mw": float(outage_err.max()),
                "rank_loss_max": int(rank_loss.max()),
                "rank_loss_ohne_teilung_gt0": int(((rank_loss > 0) & nonsplit).sum()),
                "rank_loss_mit_teilung_eq0": int(((rank_loss == 0) & splits).sum()),
                "leere_slack_insel": int((n_kept == 0).sum()),
                "verworfene_bilanz_max_mw": float(imbalance.max()),
                "networkx_stichprobe": len(sample),
                "networkx_abweichungen": nx_mismatch,
                "lodf_kontrolle_faelle": lodf_n,
                "lodf_kontrolle_max_abw_mw": lodf_max,
                "lodf_kontrolle_undefiniert": lodf_undef,
                "zweige": n_branches,
                "busse_modell": int(model["n_buses"]),
                "block_size": block_size,
                "budget_s": BUDGET_S,
                "modellbau_s": t_model,
                "fehler": "",
            }
        )
        print(f"{name} k={k} {mode} {n} Fälle {seconds:.1f} s", file=sys.stderr, flush=True)
    return rows


def main() -> None:
    """Ohne Netzname alle Netze (je ein Prozess), mit Netzname ein Netz im aktuellen Prozess."""
    global BUDGET_S  # noqa: PLW0603
    args = sys.argv[1:]
    if "--budget" in args:
        i = args.index("--budget")
        BUDGET_S = float(args[i + 1])
        del args[i : i + 2]
    if args:
        for row in run_one(args[0]):
            print("ERGEBNIS_JSON " + json.dumps(row))
        return
    import pandas as pd

    ERGEBNIS_DIR.mkdir(exist_ok=True)
    rows = []
    for name in (n for n in base.NETZE if (base.NETZE_DIR / base.NETZE[n]).exists()):
        start = time.time()
        proc = subprocess.run(
            [sys.executable, str(Path(__file__)), name, "--budget", str(BUDGET_S)], capture_output=True, text=True, check=False
        )
        found = [json.loads(ln[len("ERGEBNIS_JSON ") :]) for ln in proc.stdout.splitlines() if ln.startswith("ERGEBNIS_JSON ")]
        if not found:
            tail = (proc.stderr.strip().splitlines() or ["unbekannt"])[-1][:200]
            found = [{"netz": name, "k": k, "fehler": tail} for k in AUSFALL_TIEFEN]
        rows += found
        print(f"{name:18s} {time.time() - start:6.0f} s  {found[0].get('fehler') or 'ok'}", flush=True)
        pd.DataFrame(rows).to_csv(ERGEBNIS_DIR / "n2_n3_split_modf.csv", index=False)


if __name__ == "__main__":
    main()
