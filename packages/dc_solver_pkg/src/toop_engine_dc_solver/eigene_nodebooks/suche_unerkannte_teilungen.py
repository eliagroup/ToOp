"""Sucht in ALLEN N-2-Paaren nach Netzteilungen, die die LODF nicht erkennt (LODF "definiert", obwohl das Netz geteilt wird).

Je Paar werden nur die billigen Teile gerechnet: Erreichbarkeit vom Slack-Bus (Netzteilung) und die zwei hintereinander gerechneten LODFs.
Split MODF läuft nur für die Treffer. Zusätzlich wird der umgekehrte Fall gezählt (LODF undefiniert, obwohl das Netz nicht geteilt wird).

Code für Netzmodell, LODF und Split MODF: Zellen 1 bis 4 von lodf_vs_modf.ipynb.

Aufruf (aus dem Ordner ToOp, GPU möglichst frei):
    .venv/bin/python packages/dc_solver_pkg/src/toop_engine_dc_solver/eigene_nodebooks/suche_unerkannte_teilungen.py
Einzelnes Netz: ... suche_unerkannte_teilungen.py case1888rte
Ergebnisse: ergebnisse/n2_unerkannte_teilungen_netze.csv (je Netz) und n2_unerkannte_teilungen_faelle.csv (je Treffer)
"""

import itertools
import json
import subprocess
import sys
import time
from math import comb
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_alle_netze as base  # noqa: E402
import run_n2_n3_split_modf as split_only  # noqa: E402

ERGEBNIS_DIR = HERE / "ergebnisse"
K = 2
CHUNK = 1_000_000  # Paare je Erzeugungsschritt (Arbeitsspeicher)
NETZE = ["case14", "case30", "case57", "case118", "case_illinois200", "CGMES_001", "case1354pegase", "case1888rte",
         "case2848rte", "case2869pegase", "case3120sp", "GBnetwork"]


def run_one(name: str) -> dict:
    """Prüft alle Paare eines Netzes und liefert Zusammenfassung und Treffer."""
    ns = split_only._load_notebook_namespace()  # noqa: SLF001
    np, jnp, jax = ns["np"], ns["jnp"], ns["jax"]
    model = ns["_build_model"](ns["make_factory"](str(base.NETZE_DIR / base.NETZE[name])))
    n_branches = len(model["branches"])
    arrays = ns["_to_device"](model)
    n_real = arrays["n_real_buses"]
    block = int(min(4096, max(64, 5e8 / (80 * n_branches))))
    total = comb(n_branches, K)

    @jax.jit
    def scan(outages):
        main_bus = ns["main_grid_reachable_masks_parallel"](
            from_node=arrays["from_node"], to_node=arrays["to_node"], outages=outages, slack_bus=arrays["slack"], n_bus=arrays["n_buses"]
        )
        _, defined = ns["_lodf_flows"](arrays["ptdf"], arrays["from_node"], arrays["to_node"], arrays["n_0_flow"][0], outages)
        return ~main_bus[:, :n_real].all(axis=1), defined

    pairs = itertools.combinations(range(n_branches), K)
    scanned = n_split = n_undef_nonsplit = 0
    hits = []
    start = time.perf_counter()
    while True:
        flat = np.fromiter(itertools.chain.from_iterable(itertools.islice(pairs, CHUNK)), dtype=np.int32)
        if not len(flat):
            break
        chunk = flat.reshape(-1, K)
        size = min(block, len(chunk))
        for i, blk in enumerate(ns["_blocks"](chunk, block)):
            real = min(size, len(chunk) - i * size)  # der letzte Block ist mit Kopien aufgefüllt
            splits, defined = jax.device_get(scan(blk))
            splits, defined = splits[:real], defined[:real]
            n_split += int(splits.sum())
            n_undef_nonsplit += int((~splits & ~defined).sum())
            hit_idx = np.flatnonzero(splits & defined)
            if len(hit_idx):
                hits.append(np.asarray(blk)[hit_idx])
        scanned += len(chunk)
    seconds = time.perf_counter() - start

    hit_pairs = np.concatenate(hits) if hits else np.empty((0, K), dtype=np.int32)
    cases = []
    if len(hit_pairs):
        compare = ns["compare_lodf_with_split_modf"](model, hit_pairs)
        for i, pair in enumerate(hit_pairs):
            row = compare.iloc[i]
            cases.append(
                {
                    "netz": name,
                    "zweig_a": model["branches"].index[pair[0]],
                    "zweig_b": model["branches"].index[pair[1]],
                    "behaltene_zweige": int(row.n_kept_branches),
                    "zweige_gesamt": n_branches,
                    "max_abw_mw": float(row.max_diff_mw),
                    "verworfene_bilanz_mw": float(row.discarded_imbalance_mw),
                    "rank_loss": int(row.rank_loss),
                    "max_abs_fluss_ausfaelle_mw": float(np.abs(model["n_0_flow"][pair]).max()),
                }
            )
    return {
        "summary": {
            "netz": name,
            "zweige": n_branches,
            "paare_gesamt": total,
            "paare_geprueft": scanned,
            "teilend": n_split,
            "unerkannt_lodf_definiert": len(hit_pairs),
            "davon_abw_ueber_1e-6_mw": sum(c["max_abw_mw"] > 1e-6 for c in cases),
            "lodf_undefiniert_ohne_teilung": n_undef_nonsplit,
            "sekunden_scan": seconds,
            "fehler": "",
        },
        "cases": cases,
    }


def main() -> None:
    """Ohne Argument alle Netze (je ein Prozess), mit Netzname ein Netz im aktuellen Prozess."""
    args = sys.argv[1:]
    if args:
        print("ERGEBNIS_JSON " + json.dumps(run_one(args[0])))
        return
    import pandas as pd

    ERGEBNIS_DIR.mkdir(exist_ok=True)
    summaries, cases = [], []
    for name in NETZE:
        start = time.time()
        proc = subprocess.run([sys.executable, str(Path(__file__)), name], capture_output=True, text=True, check=False)
        line = next((ln for ln in proc.stdout.splitlines() if ln.startswith("ERGEBNIS_JSON ")), None)
        if line:
            result = json.loads(line[len("ERGEBNIS_JSON ") :])
            summaries.append(result["summary"])
            cases += result["cases"]
        else:
            summaries.append({"netz": name, "fehler": (proc.stderr.strip().splitlines() or ["unbekannt"])[-1][:200]})
        print(f"{name:18s} {time.time() - start:6.0f} s  {summaries[-1].get('fehler') or 'ok'}", flush=True)
        pd.DataFrame(summaries).to_csv(ERGEBNIS_DIR / "n2_unerkannte_teilungen_netze.csv", index=False)
        pd.DataFrame(cases).to_csv(ERGEBNIS_DIR / "n2_unerkannte_teilungen_faelle.csv", index=False)


if __name__ == "__main__":
    main()
