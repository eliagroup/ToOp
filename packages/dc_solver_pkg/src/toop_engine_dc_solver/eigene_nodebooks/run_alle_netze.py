"""Rechnet den N-1-Vergleich LODF gegen Split MODF für alle Netze und speichert die Ergebnisse als CSV.

Der Code stammt unverändert aus den Zellen 1 bis 4 von lodf_vs_modf.ipynb. Jedes Netz läuft in einem eigenen Prozess,
damit sich GPU-Speicher und JIT-Caches nicht gegenseitig beeinflussen.

Aufruf (aus dem Ordner ToOp, GPU möglichst frei):
    .venv/bin/python packages/dc_solver_pkg/src/toop_engine_dc_solver/eigene_nodebooks/run_alle_netze.py
Einzelnes Netz:
    .venv/bin/python .../run_alle_netze.py case14
"""

import json
import re
import subprocess
import sys
import time
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
NETZE_DIR = HERE / "Netzmodelle"
ERGEBNIS_DIR = HERE / "ergebnisse"
NOTEBOOK = HERE / "lodf_vs_modf.ipynb"

BLOCK_SIZE = 512
WIEDERHOLUNGEN = 3  # Zeiten: kleinster Wert aus allen Wiederholungen
STICHPROBE_NETWORKX = 200

# Name -> Datei in Netzmodelle/
NETZE = {
    "case14": "case14.xiidm",
    "case30": "case30.xiidm",
    "case57": "case57.xiidm",
    "case118": "case118.m",
    "case_illinois200": "case_illinois200.xiidm",
    "CGMES_001": "20260302T0030Z_CGMES_001.zip",
    "case1354pegase": "case1354pegase 2.xiidm",
    "case1888rte": "case1888rte 2.xiidm",
    "case2848rte": "case2848rte.xiidm",
    "case2869pegase": "case2869pegase.xiidm",
    "case3120sp": "case3120sp.xiidm",
    "GBnetwork": "GBnetwork.xiidm",
    "case6468rte": "case6468rte.m",
    "case6470rte": "case6470rte.xiidm",
    "case6495rte": "case6495rte.xiidm",
    "case6515rte": "case6515rte.xiidm",
    "case8387pegase": "case8387pegase.m",
    "case9241pegase": "case9241pegase.xiidm",
    "case13659pegase": "case13659pegase.xiidm",
}


def run_one(name: str) -> dict:
    """Rechnet ein Netz im aktuellen Prozess und liefert die Kennzahlen."""
    warnings.filterwarnings("ignore")
    cells = ["".join(c["source"]) for c in json.loads(NOTEBOOK.read_text())["cells"]][:4]
    code = "display = print\n" + "\n\n".join(cells)
    code = re.sub(r"^NETZ = .*$", "NETZ = None", code, count=1, flags=re.M)
    code = code.replace("MAX_AUSFAELLE = 2", "MAX_AUSFAELLE = 1")
    code = re.sub(r"^BLOCK_SIZE = .*$", f"BLOCK_SIZE = {BLOCK_SIZE}", code, count=1, flags=re.M)
    ns: dict = {"__name__": "run_alle_netze"}
    exec(compile(code, "notebook", "exec"), ns)  # noqa: S102
    np, pd = ns["np"], ns["pd"]

    start = time.perf_counter()
    path = NETZE_DIR / NETZE[name]
    model = ns["_build_model"](ns["make_factory"](str(path)))
    t_model = time.perf_counter() - start
    n_branches = len(model["branches"])
    outages = ns["_all_outage_sets"](n_branches, 1)

    runs = [ns["compare_lodf_with_split_modf"](model, outages) for _ in range(WIEDERHOLUNGEN)]
    comparison = runs[-1]
    t_lodf = min(r.attrs["seconds"]["lodf"] for r in runs)
    t_split = min(r.attrs["seconds"]["split"] for r in runs)

    # Kontrolle der GPU-Netzteilung gegen networkx an einer Stichprobe
    rng = np.random.default_rng(0)
    sample = rng.choice(len(outages), min(STICHPROBE_NETWORKX, len(outages)), replace=False)
    intact = ns["_count_islands"](model, set())
    nx_splits = np.array([ns["_count_islands"](model, {int(outages[i][0])}) > intact for i in sample])
    nx_mismatch = int((nx_splits != comparison.splits_grid.to_numpy()[sample]).sum())

    nonsplit = comparison[~comparison.splits_grid]
    split = comparison[comparison.splits_grid]
    return {
        "netz": name,
        "datei": NETZE[name],
        "zweige": n_branches,
        "busse_modell": int(model["n_buses"]),
        "faelle": len(comparison),
        "nicht_teilend": len(nonsplit),
        "teilend": len(split),
        "lodf_definiert_nicht_teilend": int(nonsplit.lodf_defined.sum()),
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
        "modellbau_s": t_model,
        "block_size": BLOCK_SIZE,
        "wiederholungen": WIEDERHOLUNGEN,
        "fehler": "",
    }


def main() -> None:
    """Ohne Argument alle Netze (je ein Prozess), mit Argument ein Netz im aktuellen Prozess."""
    if len(sys.argv) > 1 and sys.argv[1] != "--alle":
        print("ERGEBNIS_JSON " + json.dumps(run_one(sys.argv[1])))
        return
    import pandas as pd

    ERGEBNIS_DIR.mkdir(exist_ok=True)
    namen = [n for n in NETZE if (NETZE_DIR / NETZE[n]).exists()]
    rows = []
    for name in namen:
        start = time.time()
        proc = subprocess.run([sys.executable, str(Path(__file__)), name], capture_output=True, text=True, check=False)
        line = next((ln for ln in proc.stdout.splitlines() if ln.startswith("ERGEBNIS_JSON ")), None)
        if line:
            row = json.loads(line[len("ERGEBNIS_JSON ") :])
        else:
            tail = (proc.stderr.strip().splitlines() or ["unbekannt"])[-1][:200]
            row = {"netz": name, "datei": NETZE[name], "fehler": tail}
        rows.append(row)
        print(f"{name:18s} {time.time() - start:6.0f} s  {row.get('fehler') or 'ok'}", flush=True)
        pd.DataFrame(rows).to_csv(ERGEBNIS_DIR / "n1_alle_netze.csv", index=False)
    print(pd.DataFrame(rows).drop(columns=["datei", "fehler"], errors="ignore").to_string(index=False))


if __name__ == "__main__":
    main()
