"""N-2-Vergleich LODF (zwei LODFs hintereinander) gegen Split MODF für alle Netze, beide auf der GPU. Ergebnisse als CSV.

Netzmodell, beide Verfahren und die Vergleichsfunktion stammen unverändert aus den Zellen 1 bis 4 von lodf_vs_modf.ipynb.
Passen nicht alle Paare ins Zeitbudget (BUDGET_S reine GPU-Zeit für Split MODF je Netz), wird eine gleichverteilte
Zufallsstichprobe von Paaren gezogen (Spalte "modus" = "stichprobe"), sonst werden alle Paare gerechnet ("voll").

Aufruf (aus dem Ordner ToOp, GPU möglichst frei):
    .venv/bin/python packages/dc_solver_pkg/src/toop_engine_dc_solver/eigene_nodebooks/run_n2_lodf_vs_split_modf.py
Einzelnes Netz:  ... run_n2_lodf_vs_split_modf.py case14
Anderes Budget: ... run_n2_lodf_vs_split_modf.py --budget 120
Andere Tiefe:   ... run_n2_lodf_vs_split_modf.py --k 3 --netze case14,case30 --max-faelle 3000000 --budget 600
--inseln-ueberspringen: teilende Ausfallmengen nicht rechnen (CSV n<k>_lodf_vs_split_modf_ohne_inseln.csv)
(--k 3 schreibt ergebnisse/n3_lodf_vs_split_modf.csv; Name der Datei: n<k>_lodf_vs_split_modf.csv)
"""

import json
import subprocess
import sys
import time
from math import comb
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_alle_netze as base  # noqa: E402  (Netzliste und Pfade)
import run_n2_n3_split_modf as split_only  # noqa: E402  (Notebook laden, Ausfallmengen erzeugen)

ERGEBNIS_DIR = HERE / "ergebnisse"
BUDGET_S = 60.0
SKIP_ISLANDS = False  # per --inseln-ueberspringen: teilende Ausfallmengen werden vorab aussortiert und nicht gerechnet
K = 2  # Ausfalltiefe (2 = N-2, 3 = N-3), per --k änderbar
MIN_FAELLE = 2000
MAX_FAELLE = 2_000_000  # per --max-faelle änderbar
WIEDERHOLUNGEN = 2  # Zeiten: kleinster Wert
STICHPROBE_NETWORKX = 200
SEED = 0


def run_one(name: str) -> dict:
    """Rechnet N-K (K = 2 oder 3) für ein Netz im aktuellen Prozess und liefert die Kennzahlen."""
    ns = split_only._load_notebook_namespace()  # noqa: SLF001
    np, jnp, jax = ns["np"], ns["jnp"], ns["jax"]

    start = time.perf_counter()
    model = ns["_build_model"](ns["make_factory"](str(base.NETZE_DIR / base.NETZE[name])))
    t_model = time.perf_counter() - start
    n_branches = len(model["branches"])
    arrays = ns["_to_device"](model)
    block_size = int(min(8192, max(64, 1e9 / (80 * n_branches))))
    ns["BLOCK_SIZE"] = block_size

    rng = np.random.default_rng(SEED)
    total = comb(n_branches, K)
    # Probeblock (nach Aufwärmlauf): Zeit je Fall von Split MODF bestimmt die Zahl der Fälle im Budget
    probe = jnp.asarray(split_only._sample(n_branches, K, min(block_size, total), rng, np), dtype=jnp.int32)  # noqa: SLF001
    jax.block_until_ready(ns["_split_modf_block"](arrays, probe))
    t0 = time.perf_counter()
    jax.block_until_ready(ns["_split_modf_block"](arrays, probe))
    per_case = (time.perf_counter() - t0) / len(probe)
    n_wanted = int(min(MAX_FAELLE, max(MIN_FAELLE, BUDGET_S / per_case)))
    if total <= n_wanted:
        outages, mode = split_only._enumerate_all(n_branches, K, np), "voll"  # noqa: SLF001
    else:
        outages, mode = split_only._sample(n_branches, K, n_wanted, rng, np), "stichprobe"  # noqa: SLF001

    all_outages, splits_all, n_skipped = outages, None, 0
    if SKIP_ISLANDS:
        splits_all = ns["_splitting_mask"](arrays, all_outages, block_size)  # Erreichbarkeit vom Slack-Bus, billig
        n_skipped = int(splits_all.sum())
        outages = all_outages[~splits_all]

    runs = [ns["compare_lodf_with_split_modf"](model, outages) for _ in range(WIEDERHOLUNGEN)]
    comparison = runs[-1]
    t_lodf = min(r.attrs["seconds"]["lodf"] for r in runs)
    t_split = min(r.attrs["seconds"]["split"] for r in runs)

    # Kontrolle der GPU-Netzteilung gegen networkx
    intact = ns["_count_islands"](model, set())
    gpu_splits = splits_all if splits_all is not None else comparison.splits_grid.to_numpy()
    sample = rng.choice(len(all_outages), min(STICHPROBE_NETWORKX, len(all_outages)), replace=False)
    nx_splits = np.array([ns["_count_islands"](model, set(all_outages[i].tolist())) > intact for i in sample])
    nx_mismatch = int((nx_splits != gpu_splits[sample]).sum())

    nonsplit = comparison[~comparison.splits_grid]
    split = comparison[comparison.splits_grid]
    return {
        "netz": name,
        "k": K,
        "modus": mode,
        "zweige": n_branches,
        "kombinationen_gesamt": total,
        "faelle": len(comparison),
        "inseln_uebersprungen": SKIP_ISLANDS,
        "uebersprungen": n_skipped,
        "nicht_teilend": len(nonsplit),
        "teilend": n_skipped if SKIP_ISLANDS else len(split),
        "lodf_definiert_nicht_teilend": int(nonsplit.lodf_defined.sum()),
        "lodf_undefiniert_nicht_teilend": int((~nonsplit.lodf_defined).sum()),
        "lodf_definiert_teilend": int(split.lodf_defined.sum()),
        "flow_ok_nicht_teilend": int(nonsplit.flow_ok.sum()),
        "max_abw_mw_nicht_teilend": float(nonsplit.max_diff_mw.max()) if len(nonsplit) else float("nan"),
        "split_erkennt_insel_teilend": int(split.split_sees_island.sum()),
        "max_rank_loss": int(comparison.rank_loss.max()),
        "networkx_stichprobe": len(sample),
        "networkx_abweichungen": nx_mismatch,
        "gpu_lodf_s": t_lodf,
        "gpu_split_s": t_split,
        "faktor": t_split / t_lodf if t_lodf > 0 else float("nan"),
        "us_pro_fall_lodf": t_lodf / len(comparison) * 1e6,
        "us_pro_fall_split": t_split / len(comparison) * 1e6,
        "block_size": block_size,
        "budget_s": BUDGET_S,
        "wiederholungen": WIEDERHOLUNGEN,
        "modellbau_s": t_model,
        "fehler": "",
    }


def main() -> None:
    """Ohne Netzname alle Netze (je ein Prozess), mit Netzname ein Netz im aktuellen Prozess."""
    global BUDGET_S, K, MAX_FAELLE, SKIP_ISLANDS  # noqa: PLW0603
    args = sys.argv[1:]
    only: list[str] | None = None
    if "--inseln-ueberspringen" in args:
        SKIP_ISLANDS = True
        args.remove("--inseln-ueberspringen")
    for flag in ("--budget", "--k", "--max-faelle", "--netze"):
        if flag in args:
            i = args.index(flag)
            value = args[i + 1]
            del args[i : i + 2]
            if flag == "--budget":
                BUDGET_S = float(value)
            elif flag == "--k":
                K = int(value)
            elif flag == "--max-faelle":
                MAX_FAELLE = int(value)
            else:
                only = value.split(",")
    if args:
        print("ERGEBNIS_JSON " + json.dumps(run_one(args[0])))
        return
    import pandas as pd

    ERGEBNIS_DIR.mkdir(exist_ok=True)
    rows = []
    for name in (n for n in base.NETZE if (base.NETZE_DIR / base.NETZE[n]).exists() and (only is None or n in only)):
        start = time.time()
        proc = subprocess.run(
            [sys.executable, str(Path(__file__)), name, "--budget", str(BUDGET_S), "--k", str(K), "--max-faelle", str(MAX_FAELLE),
             *(["--inseln-ueberspringen"] if SKIP_ISLANDS else [])],
            capture_output=True,
            text=True,
            check=False,
        )
        line = next((ln for ln in proc.stdout.splitlines() if ln.startswith("ERGEBNIS_JSON ")), None)
        if line:
            row = json.loads(line[len("ERGEBNIS_JSON ") :])
        else:
            row = {"netz": name, "k": K, "fehler": (proc.stderr.strip().splitlines() or ["unbekannt"])[-1][:200]}
        rows.append(row)
        print(f"{name:18s} {time.time() - start:6.0f} s  {row.get('fehler') or 'ok'}", flush=True)
        suffix = "_ohne_inseln" if SKIP_ISLANDS else ""
        pd.DataFrame(rows).to_csv(ERGEBNIS_DIR / f"n{K}_lodf_vs_split_modf{suffix}.csv", index=False)


if __name__ == "__main__":
    main()
