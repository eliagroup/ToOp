# Nachbau auf einer anderen VM (identischer Code, GPU)

Ziel: `lodf_vs_modf.ipynb` auf einer neuen Linux-VM mit NVIDIA-GPU so zum Laufen bringen wie auf der aktuellen VM.
Der Code liegt vollständig in git. Nicht in git sind nur die **Netzdateien** (`.gitignore` schließt `*.xiidm`, `*.zip`, `*.pdf` aus)
und die **Python-Umgebung**.

Stand der Referenz-VM: 10.12.2026.

## 0. Auf einen Blick (Kurzfassung)

```bash
# 1. uv installieren (falls nicht vorhanden)
curl -LsSf https://astral.sh/uv/install.sh | sh && source ~/.bashrc

# 2. Code holen, auf den exakten Stand wechseln
git clone https://github.com/eliagroup/ToOp.git && cd ToOp
git switch feat/split_modf_test && git checkout 5c2c0158

# 3. Umgebung bauen (genau diese Reihenfolge, danach NIE wieder "uv sync" oder "uv run")
uv sync --frozen
uv pip install "jax[cuda12]==0.5.3" "pypowsybl==1.17.1" "pandas==2.3.3" "numpy==1.26.4"

# 4. GPU prüfen
.venv/bin/python scripts/check_jax_gpu.py

# 5. Netzdateien von der alten VM kopieren (siehe Abschnitt 5)
# 6. Notebook in VS Code öffnen, Kernel ".venv" wählen, Zelle 2 anpassen (Abschnitt 6)
```

Danach Abschnitt 7 (Kontrolle mit erwarteten Zahlen) ausführen.

---

## 1. Voraussetzungen

| Punkt | Referenz-VM | Mindestens |
|---|---|---|
| Betriebssystem | Ubuntu 24.04.5, x86_64 | Linux x86_64 |
| GPU | NVIDIA Tesla T4, 16 GB | NVIDIA-GPU; für N-1 reichen wenige GB |
| NVIDIA-Treiber | 620.70.10 (zeigt "CUDA 13.5") | Treiber, der CUDA 12.x kann (nach NVIDIA-Angabe ab Version 525). Kein CUDA-Toolkit nötig |
| Python | 3.11.18 (von uv verwaltet) | genau 3.11 (`requires-python = ">=3.11,<3.12"`), uv lädt es selbst |
| uv | 0.13.13 | aktuelles uv |
| RAM | 27 GB | N-1: wenige GB. N-2 mit 3,2 Mio. Fällen lief hier; den Spitzenbedarf habe ich nicht gemessen |
| Festplatte | `.venv` = 6,8 GB (davon 4,0 GB NVIDIA-Bibliotheken) | etwa 10 GB frei |
| Netz | Zugriff auf github.com und pypi.org | |

Prüfen:

```bash
nvidia-smi            # Treiber und GPU sichtbar?
uv --version
git --version
```

Java wird **nicht** gebraucht. pypowsybl bringt seine native Bibliothek mit. Die Meldungen
`WARNING: A restricted method in java.lang.System ...` beim ersten Import sind harmlos.

---

## 2. Code holen

```bash
git clone https://github.com/eliagroup/ToOp.git
cd ToOp
git switch feat/split_modf_test
git checkout 5c2c0158        # exakter Stand der Referenz-VM (Commit "lodf_vs_modf")
```

Der Branch `feat/split_modf_test` ist auf `origin` gepusht (`5c2c0158`). **Hinweis:** Die Unterstützung für MATPOWER-`.m`-Dateien
(`NETZ = ".../case.m"`) kam danach dazu und ist erst in einem späteren Commit enthalten. Wer sie braucht, lässt `git checkout 5c2c0158`
weg und nutzt den aktuellen Branch-Stand. Er enthält:

- `packages/dc_solver_pkg/src/toop_engine_dc_solver/eigene_nodebooks/lodf_vs_modf.ipynb` (das Notebook)
- `modef_test_2.ipynb` (Vorbild) und die übrigen Notebooks
- `scripts/check_jax_gpu.py` (GPU-Test)

Nur lokal vorhanden und nicht in git: `lodf_vs_modf_erkenntnisse.md` / `.pdf` und die Netzdateien. Wer sie braucht,
kopiert sie wie in Abschnitt 5.

Wer später mit dem aktuellen Stand des Branches arbeiten will, lässt den Befehl `git checkout 5c2c0158` weg. Dann gilt
nicht mehr der exakte Stand der Referenz-VM.

---

## 3. Python-Umgebung bauen

```bash
uv sync --frozen
uv pip install "jax[cuda12]==0.5.3" "pypowsybl==1.17.1" "pandas==2.3.3" "numpy==1.26.4"
```

Was die Befehle tun und warum:

| Schritt | Grund |
|---|---|
| `uv sync --frozen` | installiert exakt `uv.lock` in `.venv` (alle Pakete des Monorepos, editierbar, inklusive `dev`-Gruppe mit `ipykernel`, `jupyter`, `pypowsybl-jupyter`). Die Datei `uv.lock` wird nicht verändert |
| `jax[cuda12]==0.5.3` | `uv.lock` enthält nur die CPU-Version von JAX. Dieser Befehl installiert die CUDA-12-Bibliotheken (`jax-cuda12-plugin` und `jax-cuda12-pjrt` 0.5.3, `nvidia-cuda-runtime-cu12` 12.9.79, `nvidia-cudnn-cu12` 9.29.0.40 und weitere). Ohne ihn rechnet JAX auf der CPU |
| `pypowsybl==1.17.1` | **`uv.lock` enthält 1.15.0, die Referenz-VM läuft mit 1.17.1.** Alle meine Ergebnisse stammen aus 1.17.1 |
| `pandas==2.3.3`, `numpy==1.26.4` | entspricht der Referenz-VM und dem Lock. Sichert nur ab, falls die CUDA-Installation etwas verschoben hat |

### Wichtig: danach nicht mehr `uv sync` und nicht `uv run` benutzen

- `uv sync` entfernt Pakete, die nicht im Lock stehen (also das CUDA-Plugin) und setzt `pypowsybl` auf 1.15.0 zurück.
- `uv run ...` gleicht die Umgebung ebenfalls mit dem Lock ab und kann `pypowsybl` zurücksetzen.
- Stattdessen immer direkt `.venv/bin/python` benutzen (oder `uv run --no-sync ...`).

Falls es doch passiert ist: den zweiten Befehl (`uv pip install ...`) einfach erneut ausführen.

### Versionen der Referenz-VM (zum Abgleichen)

| Paket | Version |
|---|---|
| jax / jaxlib | 0.5.3 / 0.5.3 |
| jax-cuda12-plugin / jax-cuda12-pjrt | 0.5.3 |
| nvidia-cuda-runtime-cu12 | 12.9.79 |
| nvidia-cudnn-cu12 | 9.29.0.40 |
| pypowsybl | 1.17.1 |
| pypowsybl-jupyter | 1.3.0 |
| numpy / pandas / scipy | 1.26.4 / 2.3.3 / 1.17.1 |
| networkx | 3.6.1 |
| equinox / jaxtyping / beartype | 0.11.12 / 0.2.38 / 0.22.9 |
| h5py / numba | 3.12.1 / 0.58.1 |
| ipykernel / nbformat | 7.3.0 / 5.10.4 |
| toop_engine_dc_solver | 0.11.0.dev… (editierbar aus dem Repo) |

Kontrolle:

```bash
.venv/bin/python - <<'EOF'
import importlib.metadata as m
for p in ["jax","jaxlib","jax-cuda12-plugin","pypowsybl","pypowsybl-jupyter","numpy","pandas","networkx","ipykernel"]:
    print(p, m.version(p))
EOF
```

---

## 4. GPU prüfen

```bash
.venv/bin/python scripts/check_jax_gpu.py
```

Erwartet: `Default backend: gpu` und eine Zeile mit `CudaDevice(id=0)`. Der Befehl endet mit Exit-Code 0.

Schnelltest in einer Zeile:

```bash
.venv/bin/python -c "import jax; print(jax.devices(), jax.default_backend())"
# [CudaDevice(id=0)] gpu
```

Das Notebook selbst warnt in Zelle 1 mit `ACHTUNG: JAX rechnet NICHT auf der Grafikkarte`, wenn der Backend nicht `gpu` ist.

Wenn `cpu` herauskommt:

- `nvidia-smi` funktioniert nicht: Treiber installieren.
- `jax-cuda12-plugin` fehlt: den `uv pip install`-Befehl aus Abschnitt 3 wiederholen (häufig nach einem versehentlichen `uv sync`).
- Umgebungsvariable `JAX_PLATFORMS=cpu` gesetzt: `unset JAX_PLATFORMS`.

---

## 5. Netzdateien kopieren (nicht in git)

Der Ordner `Netzmodelle/` liegt in `.gitignore`. Er ist etwa 30 MB groß:

| Datei | Größe |
|---|---|
| `20260302T0030Z_CGMES_001.zip` | 6,9 MB |
| `case1888rte 2.xiidm` | 5,7 MB |
| `case1354pegase 2.xiidm` | 5,0 MB |
| `case14.xiidm`, `case30.xiidm`, `case57.xiidm` | 40 KB, 92 KB, 144 KB |
| `*_iidm1_16.xiidm` (Varianten im älteren Format) | je etwas größer |

Auf der **neuen** VM (Zielordner anlegen), dann von der **alten** VM kopieren:

```bash
# auf der neuen VM
mkdir -p ~/ToOp/packages/dc_solver_pkg/src/toop_engine_dc_solver/eigene_nodebooks/Netzmodelle

# von der alten VM aus (Benutzer und Host anpassen)
rsync -avz /home/vc8596/ToOp/packages/dc_solver_pkg/src/toop_engine_dc_solver/eigene_nodebooks/Netzmodelle/ \
  NEUER_USER@NEUE_VM:~/ToOp/packages/dc_solver_pkg/src/toop_engine_dc_solver/eigene_nodebooks/Netzmodelle/
```

Hinweise:

- Der Dateiname enthält Leerzeichen (`case1888rte 2.xiidm`). Pfade in Anführungszeichen setzen.
- Das CGMES-ZIP ist ein Netzdatensatz. Er gehört nicht in git (ist durch `.gitignore` ausgeschlossen), nur über einen internen Weg kopieren.
- Nur zum Ausprobieren reichen auch eingebaute Testnetze ohne Kopieren: in Zelle 2 `NETZ = pn.create_ieee14`
  (`create_ieee30`, `create_ieee57` gehen ebenfalls). Sie erzeugen kleine Netze und prüfen den Code, ersetzen aber nicht
  `case1888rte` oder das CGMES-Netz.
- Die Netze `case1888rte` und `case1354pegase` stammen nicht aus pypowsybl. Woher meine Dateien ursprünglich kommen, weiß ich nicht.
  Ohne Kopie von der alten VM kann ich sie nicht neu erzeugen.

---

## 6. Notebook in VS Code öffnen und anpassen

1. VS Code mit der Remote-Verbindung zur neuen VM öffnen, Ordner `ToOp` öffnen.
2. Erweiterungen auf der VM: `ms-python.python`, `ms-toolsai.jupyter` (Pylance ist optional).
3. `packages/dc_solver_pkg/src/toop_engine_dc_solver/eigene_nodebooks/lodf_vs_modf.ipynb` öffnen.
4. **Kernel wählen:** oben rechts "Select Kernel" → "Python Environments" → die Umgebung `ToOp/.venv`
   (Python 3.11). Im Notebook ist der Anzeigename `toop-loadflow-solver (3.11.18)` gespeichert, den es auf der neuen VM nicht gibt.
   VS Code fragt dann nach einem Kernel. Der Kernel `python3` aus `.venv/share/jupyter/kernels/` ist genau der richtige.
5. **Zelle 2 anpassen:** In der Zelle steht der Pfad der alten VM fest eingetragen:

   ```python
   NETZ = "/home/vc8596/ToOp/packages/dc_solver_pkg/src/toop_engine_dc_solver/eigene_nodebooks/Netzmodelle/20260302T0030Z_CGMES_001.zip"
   ```

   Auf der neuen VM nur diese Zeile ändern. Das Notebook läuft standardmäßig im Ordner `eigene_nodebooks`, deshalb genügt ein relativer Pfad:

   ```python
   NETZ = "Netzmodelle/case1888rte 2.xiidm"
   # oder: NETZ = "Netzmodelle/20260302T0030Z_CGMES_001.zip"
   ```

   Falls ein Fehler wie `File not found` kommt: in einer Zelle `import os; print(os.getcwd())` ausführen und den Pfad entsprechend setzen
   oder einen absoluten Pfad eintragen. Alle anderen Zellen bleiben unverändert (identischer Code).
6. Die übrigen Einstellungen in Zelle 2 stehen im Commit so: `MAX_AUSFAELLE = 1`, `BLOCK_SIZE = 9000`,
   `MAX_KOMBINATIONEN = 200000000`. Sie sind frei wählbar (siehe Abschnitt 8).
7. Zellen 1 bis 5 der Reihe nach ausführen (7 Zellen im Notebook, die letzten zwei sind Details).

---

## 7. Kontrolle: Stimmen die Ergebnisse mit der Referenz-VM überein?

### 7.1 Schnelltest ohne VS Code (etwa 20 Sekunden, nur `case14`)

Im Repo-Hauptordner `ToOp/`:

```bash
XLA_PYTHON_CLIENT_MEM_FRACTION=0.2 .venv/bin/python - <<'EOF'
import json, re
p = "packages/dc_solver_pkg/src/toop_engine_dc_solver/eigene_nodebooks/lodf_vs_modf.ipynb"
cells = ["".join(c["source"]) for c in json.load(open(p))["cells"]][:5]
src = "display = print\n" + "\n\n".join(cells)
src = re.sub(r"^NETZ = .*$",
             'NETZ = "packages/dc_solver_pkg/src/toop_engine_dc_solver/eigene_nodebooks/Netzmodelle/case14.xiidm"',
             src, count=1, flags=re.M)
exec(compile(src, "nb", "exec"))
print(comparison.groupby("splits_grid").size().to_dict(),
      "max_diff nicht teilend:", comparison[~comparison.splits_grid].max_diff_mw.max())
EOF
```

Erwartet (so auf der Referenz-VM ausgegeben):

```
JAX-Geräte: [CudaDevice(id=0)]
20 Zweige, 14 Busse, Slack-Bus Index 0
20 Ausfallmengen
Stichprobe networkx (20 Ausfallmengen): 0 Abweichungen bei der Netzteilung
{False: 19, True: 1} max_diff nicht teilend: ~1e-14
```

(`XLA_PYTHON_CLIENT_MEM_FRACTION=0.2` begrenzt den von JAX reservierten GPU-Speicher. Nützlich, wenn nebenher ein Notebook-Kernel läuft.)

### 7.2 Erwartete Werte im Notebook (Zelle 5)

| Netz, Einstellung | Zweige / Busse / Slack | Ausfallmengen | ohne Netzteilung | mit Netzteilung | größte Abweichung (nicht teilend) |
|---|---|---|---|---|---|
| `case14`, N-1 | 20 / 14 / 0 | 20 | 19 | 1 | etwa 1e-14 MW |
| `case1888rte`, N-1 | 2531 / 1888 / 1583 | 2 531 | 1 567 | 964 | etwa 2,7e-12 MW |
| `case1888rte`, N-2 | 2531 / 1888 / 1583 | 3 204 246 | 1 227 788 | 1 976 458 | im Bereich 1e-12 MW (Zahl für N-2 nicht gespeichert) |
| CGMES-ZIP, N-1 | 1377 / 755 (Busse im Modell) / 530 | 1 377 | 1 035 | 342 | etwa 4,6e-12 MW |

Weitere Erwartungen:

- Bei Netzteilung ist `LODF definiert = 0`. Die "rohe" Abweichung ist dort `inf`. Das ist richtig.
- Stichprobe networkx: **0 Abweichungen**.
- Rechenzeiten (GPU T4, nur reine Rechenzeit): `case1888rte` N-1 LODF etwa 0,005 bis 0,04 s, Split MODF etwa 0,16 bis 0,33 s;
  N-2 mit 3,2 Mio. Fällen: LODF etwa 6 bis 7 s, Split MODF etwa 250 s, Gesamtlauf etwa 4 min 40 s. Auf einer anderen GPU
  sind die Zeiten anders (Split MODF ist durch die float64-Leistung der Karte begrenzt).
- Die CGMES-Zahlen stammen vom Stand kurz **vor** der letzten Ergänzung (Dangling Lines in der Suszeptanz-Schätzung). Zweige,
  Busse und die Aufteilung teilend/nicht teilend sollten gleich bleiben, die Suszeptanzen einzelner Zweige ändern sich. Einen
  kompletten Notebook-Lauf nach dieser Ergänzung habe ich nicht wiederholt.

Wenn die Zahlen abweichen: zuerst Abschnitt 3 (Versionen, besonders `pypowsybl==1.17.1`) und Abschnitt 4 (GPU) prüfen.

---

## 8. Einstellungen und typische Probleme

**BLOCK_SIZE:** Zellen laufen blockweise auf der GPU. Empfohlen 8 192 bis 32 768.

- Der Speicherbedarf wächst linear: bei `case1888rte` und 2 Ausfällen etwa 1,5 GiB bei 8 192 Fällen (etwa 0,19 MB je Fall).
- Ein Notebook-Kernel reserviert standardmäßig etwa 75 % des GPU-Speichers. Auf einer 16-GB-Karte stehen ihm damit rund 12 GB zur Verfügung.
- Fehler `RESOURCE_EXHAUSTED: Out of memory while trying to allocate ...`: `BLOCK_SIZE` verkleinern (Tippfehler prüfen; einmal stand
  versehentlich `819200` statt `8192` darin). Sonst Kernel neu starten, damit der reservierte Speicher frei wird.
- Größere Blöcke machen N-2 nicht schneller: Ab etwa 4 096 ist die GPU ausgelastet.

**Zwei Prozesse auf einer GPU:** Läuft ein Notebook-Kernel, kann ein zweiter Prozess scheitern (zu wenig freier Speicher).
Kernel beenden oder im zweiten Prozess `XLA_PYTHON_CLIENT_MEM_FRACTION=0.2` setzen.

**MAX_AUSFAELLE = 2:** 3,2 Millionen Fälle bei `case1888rte`. Nur mit der aktuellen Fassung sinnvoll
(Netzteilung auf der GPU). Die erste Fassung brauchte allein für die Inselzählung etwa 3,7 Stunden und etwa 121 GiB RAM.

**Netze mit Knoten-Topologie** (Schalter und Trenner im Modell): Fehler `Ein Zweig hängt an einem Bus, der in get_buses() fehlt`.
Das Notebook rechnet mit der Bus-Ansicht. Das ist eine bekannte Einschränkung.

**Dreiwicklungstrafos, mehrere Inseln, Selbstschleifen:** werden vom Notebook behandelt (Details in
`lodf_vs_modf_erkenntnisse.md`, Abschnitt 8). Ein Netz mit mehreren elektrischen Inseln wird auf die Insel mit dem Slack-Bus beschränkt.

**Kernel startet nicht / `ModuleNotFoundError: toop_engine_dc_solver`:** falscher Kernel. In VS Code den Kernel der `.venv` wählen.
Prüfung: `.venv/bin/python -c "import toop_engine_dc_solver; print(toop_engine_dc_solver.__file__)"`.

**Alte Ausgaben in den Zellen:** Der Commit enthält Ausgaben von der Referenz-VM. Sie werden beim Ausführen überschrieben.

---

## 9. Optional: Umgebung nicht neu bauen, sondern übertragen

Nicht empfohlen. `.venv` enthält absolute Pfade (zum Beispiel `/home/vc8596/ToOp/.venv`) und ist 6,8 GB groß.
Ein Kopieren der `.venv` funktioniert nur, wenn die neue VM denselben Benutzernamen und dieselbe Ordnerstruktur hat
(`/home/vc8596/ToOp`). Der Neuaufbau aus Abschnitt 3 ist zuverlässiger, die Pakete kommen aus dem uv-Cache und aus PyPI.

---

## 10. Checkliste

- [ ] `nvidia-smi` zeigt die GPU
- [ ] `git checkout 5c2c0158` (Branch `feat/split_modf_test`)
- [ ] `uv sync --frozen`
- [ ] `uv pip install "jax[cuda12]==0.5.3" "pypowsybl==1.17.1" "pandas==2.3.3" "numpy==1.26.4"`
- [ ] `.venv/bin/python scripts/check_jax_gpu.py` meldet `gpu`
- [ ] `Netzmodelle/` kopiert
- [ ] Kernel `.venv` gewählt, `NETZ` in Zelle 2 angepasst
- [ ] Schnelltest (Abschnitt 7.1) liefert `{False: 19, True: 1}`
- [ ] Notebook-Lauf mit `case1888rte` N-1 liefert 1 567 / 964
- [ ] danach kein `uv sync` und kein `uv run` mehr
