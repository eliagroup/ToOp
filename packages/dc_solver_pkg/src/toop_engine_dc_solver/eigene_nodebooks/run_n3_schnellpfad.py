"""Schneller N-k-Pfad nur für Ausfälle OHNE Netzteilung (GPU), geprüft gegen Split MODF.

Ausfälle, die das Netz teilen, werden nicht gerechnet, sondern nur erkannt und übersprungen. Für alle anderen Ausfälle
wird die MODF in Ausfall-Raum gelöst (k x k Gleichungssystem) und der Fluss mit einem Rang-k-Update berechnet:

    Fluss = n_0_flow + (PTDF[:, von] - PTDF[:, nach]) @ x     mit   D x = n_0_flow[Ausfälle],  D = I - H_OO

Das ist O(n_Zweige * k) je Fall. Split MODF rechnet dagegen je Fall `delta_p @ ptdf.T` (O(n_Zweige * n_Bus)), weil sich bei
Inselbildung der Einspeisevektor ändert.

Netzteilung: D ist bei einer Teilung singulär (det = 0). Ist |det| größer als DET_SCHWELLE, teilt der Ausfall sicher nicht.
Nur die Fälle mit kleinerem |det| werden mit der Erreichbarkeitssuche (wie bei Split MODF) geprüft.

Aufruf (aus dem Ordner ToOp):
    .venv/bin/python .../run_n3_schnellpfad.py pruefen case118          # alle Tripel, Vergleich mit Split MODF
    .venv/bin/python .../run_n3_schnellpfad.py bench case1888rte 200000  # Zufallsstichprobe, Zeitvergleich
"""

import itertools
import sys
import time
from math import comb
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_alle_netze as base  # noqa: E402
import run_n2_n3_split_modf as split_only  # noqa: E402

DET_SCHWELLE = 1e-6
SPEICHER_BYTES = 6e8  # Ziel für die größten Zwischenfelder je Block


def build_kernel(ns: dict, arrays: dict, k: int, with_flow: bool = False):  # noqa: ANN201, FBT001, FBT002
    """Erzeugt die JIT-Funktion für Blöcke von je k Ausfällen (ohne Auffüllwerte)."""
    jax, jnp = ns["jax"], ns["jnp"]
    ptdf = arrays["ptdf"]
    ptdf_t = ptdf.T  # Zeilen je Bus zusammenhängend: Gather liest ganze Zeilen
    from_node, to_node = arrays["from_node"], arrays["to_node"]
    n_0_flow = arrays["n_0_flow"][0]
    n_branches = ptdf.shape[0]
    eye = jnp.eye(k, dtype=ptdf.dtype)

    @jax.jit
    def kernel(outages):  # noqa: ANN001, ANN202
        f, t = from_node[outages], to_node[outages]  # (B, k)
        h_oo = ptdf[outages[:, :, None], f[:, None, :]] - ptdf[outages[:, :, None], t[:, None, :]]
        d = eye - h_oo
        det = jnp.linalg.det(d)
        x = jnp.linalg.solve(d, n_0_flow[outages][..., None])[..., 0]  # (B, k)
        flow = jnp.broadcast_to(n_0_flow, (outages.shape[0], n_branches))
        for j in range(k):
            flow = flow + x[:, j, None] * (ptdf_t[f[:, j]] - ptdf_t[t[:, j]])
        rows = jnp.arange(outages.shape[0])[:, None]
        flow = flow.at[rows, outages].set(0.0)
        magnitude = jnp.abs(flow)
        summary = (det, magnitude.max(axis=1), magnitude.argmax(axis=1))
        return (*summary, flow) if with_flow else summary

    return kernel


def classify(ns: dict, arrays: dict, outages, det, block_size: int, np):  # noqa: ANN001, ANN201
    """Bestimmt je Fall, ob das Netz geteilt wird. Erreichbarkeitssuche nur bei kleinem |det| oder nicht endlichem Wert."""
    suspect = ~(np.abs(det) > DET_SCHWELLE)  # NaN zählt als verdächtig
    splits = np.zeros(len(det), dtype=bool)
    idx = np.flatnonzero(suspect)
    if len(idx):
        splits[idx] = ns["_splitting_mask"](arrays, outages[idx], block_size)
    return splits, int(suspect.sum())


def enumerate_all(n_branches: int, k: int, np):  # noqa: ANN001, ANN201
    """Alle k-elementigen Ausfallmengen (aufsteigend)."""
    flat = np.fromiter(
        itertools.chain.from_iterable(itertools.combinations(range(n_branches), k)),
        dtype=np.int32,
        count=comb(n_branches, k) * k,
    )
    return flat.reshape(-1, k)


def setup(name: str, k: int) -> tuple:
    """Lädt Notebook-Code, Netzmodell und GPU-Daten."""
    ns = split_only._load_notebook_namespace()  # noqa: SLF001
    model = ns["_build_model"](ns["make_factory"](str(base.NETZE_DIR / base.NETZE[name])))
    arrays = ns["_to_device"](model)
    n_branches = len(model["branches"])
    block = int(min(32768, max(64, SPEICHER_BYTES / (8 * 3 * n_branches))))
    return ns, model, arrays, n_branches, block, build_kernel(ns, arrays, k)


def run_fast(ns: dict, arrays: dict, kernel, outages, block: int):  # noqa: ANN001, ANN201
    """Rechnet alle Fälle blockweise. Liefert det, max |Fluss|, argmax und Rechenzeit der GPU."""
    np, jnp, jax = ns["np"], ns["jnp"], ns["jax"]
    blocks = ns["_blocks"](outages, block)
    jax.block_until_ready(kernel(blocks[0]))  # Aufwärmen (Kompilierung)
    seconds, parts = 0.0, []
    for b in blocks:
        t0 = time.perf_counter()
        result = jax.block_until_ready(kernel(b))
        seconds += time.perf_counter() - t0
        parts.append(jax.device_get(result))
    n = len(outages)
    cols = [np.concatenate(c)[:n] for c in zip(*parts, strict=True)]
    return cols, seconds


def pruefen(name: str, k: int) -> None:
    """Alle k-Ausfälle: Erkennung und Flüsse gegen Split MODF und Erreichbarkeitssuche prüfen."""
    ns, model, arrays, n_branches, block, kernel = setup(name, k)
    np, jnp, jax = ns["np"], ns["jnp"], ns["jax"]
    outages = enumerate_all(n_branches, k, np)
    (det, mx, am), t_fast = run_fast(ns, arrays, kernel, outages, block)
    t0 = time.perf_counter()
    truth = ns["_splitting_mask"](arrays, outages, block)
    t_reach = time.perf_counter() - t0
    splits, n_suspect = classify(ns, arrays, outages, det, block, np)
    print(f"{name} k={k}: {len(outages)} Fälle, teilend (Erreichbarkeit) {truth.sum()}, nicht teilend {(~truth).sum()}")
    print(f"  Erkennung mit det-Vorfilter: Abweichungen {(splits != truth).sum()}, verdächtig {n_suspect}")
    print(f"  |det| nicht teilend: min {np.abs(det[~truth]).min():.3e}   |det| teilend: max {np.abs(det[truth]).max():.3e}")
    print(f"  Zeit: Schnellpfad {t_fast:.3f} s ({t_fast / len(outages) * 1e6:.2f} µs/Fall), Erreichbarkeit alle {t_reach:.3f} s")

    # Flüsse gegen Split MODF an einer Stichprobe nicht teilender Fälle
    rng = np.random.default_rng(0)
    ok_idx = np.flatnonzero(~truth)
    pick = rng.choice(ok_idx, min(5000, len(ok_idx)), replace=False)
    sel = jnp.asarray(outages[pick], dtype=jnp.int32)
    s_flow, _, s_mon, _, _ = ns["_split_modf_block"](arrays, sel)
    _, _, _, f_flow = build_kernel(ns, arrays, k, with_flow=True)(sel)
    diff = jnp.abs(jnp.where(s_mon, s_flow[0] - f_flow, 0.0)).max()
    print(f"  Flüsse gegen Split MODF ({len(pick)} Fälle): größte Abweichung {float(diff):.2e} MW")
    ok_fast = np.abs(mx[pick] - np.asarray(jnp.abs(s_flow[0]).max(axis=1))).max()
    print(f"  max |Fluss| je Fall gegen Split MODF: {ok_fast:.2e} MW")


def bench(name: str, k: int, n_cases: int) -> None:
    """Zufallsstichprobe: Zeit je Fall Schnellpfad (inkl. Teilungsprüfung) gegen Split MODF."""
    ns, model, arrays, n_branches, block, kernel = setup(name, k)
    np, jnp, jax = ns["np"], ns["jnp"], ns["jax"]
    rng = np.random.default_rng(0)
    outages = split_only._sample(n_branches, k, n_cases, rng, np)  # noqa: SLF001
    (det, mx, am), t_fast = run_fast(ns, arrays, kernel, outages, block)
    t0 = time.perf_counter()
    splits, n_suspect = classify(ns, arrays, outages, det, block, np)
    t_check = time.perf_counter() - t0

    # Split MODF auf derselben Menge (kleinerer Block, wie im bisherigen Lauf)
    split_block = int(min(8192, max(64, 2e9 / (80 * n_branches))))
    blocks = ns["_blocks"](outages[: min(len(outages), 4 * split_block)], split_block)
    jax.block_until_ready(ns["_split_modf_block"](arrays, blocks[0]))
    t_split, n_split = 0.0, 0
    for b in blocks:
        t0 = time.perf_counter()
        jax.block_until_ready(ns["_split_modf_block"](arrays, b))
        t_split += time.perf_counter() - t0
        n_split += len(b)
    us_fast = (t_fast + t_check) / len(outages) * 1e6
    us_split = t_split / n_split * 1e6
    print(
        f"{name} k={k} Zweige {n_branches}: {len(outages)} Fälle, teilend {splits.sum()} ({splits.mean():.1%}), verdächtig {n_suspect}\n"
        f"  Schnellpfad {t_fast:.2f} s + Teilungsprüfung {t_check:.2f} s = {us_fast:.2f} µs/Fall (Block {block})\n"
        f"  Split MODF  {us_split:.1f} µs/Fall (gemessen an {n_split} Fällen)  ->  Faktor {us_split / us_fast:.1f}"
    )


if __name__ == "__main__":
    mode, net = sys.argv[1], sys.argv[2]
    depth = 3
    if mode == "pruefen":
        pruefen(net, depth)
    else:
        bench(net, depth, int(sys.argv[3]))
