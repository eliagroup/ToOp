# N-3: LODF gegen Split MODF (GPU), fünf kleine Netze

Skript: [run_n2_lodf_vs_split_modf.py](./run_n2_lodf_vs_split_modf.py) mit `--k 3`. Rohdaten: [ergebnisse/n3_lodf_vs_split_modf.csv](./ergebnisse/n3_lodf_vs_split_modf.csv).

```bash
.venv/bin/python packages/dc_solver_pkg/src/toop_engine_dc_solver/eigene_nodebooks/run_n2_lodf_vs_split_modf.py \
  --k 3 --netze case14,case30,case57,case118,case_illinois200 --max-faelle 3000000 --budget 600
```

Es wurden **alle** Ausfallmengen mit genau 3 Zweigen gerechnet (Modus `voll`, keine Stichprobe), insgesamt 3.570.290 Tripel. Beide Verfahren laufen auf der
GPU (Tesla T4, float64) mit einem einzelnen Slack und dem Netzmodell aus [lodf_vs_modf.ipynb](./lodf_vs_modf.ipynb). Die LODF läuft dreimal
hintereinander (PTDF und Fluss werden nach jedem Ausfall aktualisiert). Zeiten: kleinster Wert aus 2 Wiederholungen.

## 1. Ergebnisse

| Netz | Zweige | Tripel (alle gerechnet) | nicht teilend | teilend | LODF definiert bei nicht teilend | LODF definiert bei teilend | größte Abweichung nicht teilend [MW] | LODF [µs/Tripel] | Split MODF [µs/Tripel] | Faktor |
|---|---|---|---|---|---|---|---|---|---|---|
| case14 | 20 | 1.140 | 823 | 317 | 823 von 823 | 0 | 3,2e-12 | 0,48 | 19,7 | 41 |
| case30 | 41 | 10.660 | 7.504 | 3.156 | 7.504 von 7.504 | 0 | 1,4e-12 | 0,14 | 7,9 | 58 |
| case57 | 80 | 82.160 | 74.660 | 7.500 | 74.660 von 74.660 | 0 | 2,5e-11 | 0,12 | 8,5 | 73 |
| case118 | 186 | 1.055.240 | 895.649 | 159.591 | 895.649 von 895.649 | 0 | 2,8e-11 | 0,17 | 7,1 | 42 |
| case_illinois200 | 245 | 2.421.090 | 821.498 | 1.599.592 | 821.498 von 821.498 | 0 | 4,9e-11 | 0,21 | 8,0 | 37 |

## 2. Befunde

1. **Bei nicht teilenden Tripeln stimmen LODF und Split MODF in allen fünf Netzen überein.** Das sind 1,8 Mio. Tripel, die größte Abweichung liegt bei
   **4,9e-11 MW**. Die LODF war dort nie undefiniert.
2. **Bei teilenden Tripeln (1,77 Mio.) ist die LODF in keinem Fall "definiert".** Split MODF erkennt bei jedem dieser Tripel die Insel. Die in N-2
   gefundene Schwäche der LODF-Erkennung (Abschnitt 4 in [lodf_vs_modf_n2.md](./lodf_vs_modf_n2.md)) tritt in diesen fünf Netzen auch bei N-3 nicht auf.
3. **Die Netzteilung der GPU stimmt mit networkx überein:** 0 Abweichungen (je Netz bis zu 200 Tripel).
4. **Der Anteil teilender Tripel hängt stark vom Netz ab:** `case57` 9,1 %, `case118` 15,1 %, `case14` 27,8 %, `case30` 29,6 %,
   `case_illinois200` 66,1 %. Die höchste `rank_loss` ist je Netz 2 oder 3 (höchstens k).
5. **Zeit:** Split MODF braucht je Tripel 7 bis 20 µs, die LODF 0,1 bis 0,5 µs. Der Faktor liegt bei 37 bis 73. Die gesamte Rechnung (alle fünf Netze) dauerte
   unter 2 Minuten.

## 3. Grenzen

- Nur fünf kleine Netze (bis 245 Zweige). Bei diesen Netzen sind die Zeiten Mikrosekunden je Fall, der Faktor ist dort vom Overhead mitbestimmt.
- Ein einzelner Slack. Kein Vergleich mit pypowsybl. Eine unabhängige numpy-Gegenprobe wie bei N-2 habe ich für N-3 nicht gemacht.
- Seltene Fälle wie die 15 in N-2 (LODF meldet Netzteilung nicht) sind hier wegen der vollständigen Rechnung ausgeschlossen: In diesen fünf Netzen kommt kein
  solcher Fall vor.
- Die größeren Netze (CGMES-Netz ab etwa 4 Stunden, danach noch länger) wurden nicht gerechnet, siehe
  [lodf_vs_modf_n2_n3_split_modf.md](./lodf_vs_modf_n2_n3_split_modf.md) für Stichproben mit Split MODF.

## 4. Dokumentation: Vorgehen

1. **Netzmodell:** Je Netz wird einmal aus dem intakten Netz mit pypowsybl PTDF, Basisflüsse und Knoteneinspeisungen gebaut (Zelle 3 des Notebooks, ein Slack).
2. **Ausfallmengen:** Alle Kombinationen aus genau 3 Zweigen (`itertools.combinations`, Zweig-Indizes aufsteigend). Weil die Zahl der Tripel kleiner ist als
   `--max-faelle` (3 Mio.), werden alle gerechnet. Ist sie größer als die Zahl der Fälle im Zeitbudget, würde das Skript stattdessen eine Zufallsstichprobe ziehen
   (`modus = stichprobe`). Hier war das nie nötig.
3. **Rechnung:** Die Tripel gehen blockweise auf die GPU (Blockgröße aus der Zweigzahl abgeleitet, höchstens 8.192). Pro Block rechnen beide Verfahren:
   - LODF: drei `calc_lodf`-Schritte hintereinander, nach jedem Schritt PTDF und Fluss aktualisiert (`_lodf_flows`, Zelle 4).
   - Split MODF: `compute_split_modf_main_grid`.
4. **Auswertung:** Die Funktion `compare_lodf_with_split_modf` (Zelle 4) reduziert jeden Block auf Kennzahlen: Netzteilung (ein echter Bus ist vom Slack nicht erreichbar),
   `lodf_defined`, größte Flussabweichung auf der behaltenen Insel, `rank_loss`. Verglichen werden nur nicht teilende Tripel.
5. **Kontrolle:** Die Netzteilung der GPU wird an bis zu 200 Tripeln je Netz mit networkx nachgezählt.
6. **Zeiten:** Reine GPU-Rechenzeit je Verfahren ohne Kompilierung, kleinster Wert aus 2 Wiederholungen.

## 5. Änderungen am Skript

Das Skript [run_n2_lodf_vs_split_modf.py](./run_n2_lodf_vs_split_modf.py) war vorher nur für N-2 gedacht. Neu sind:

| Option | Bedeutung | Standard |
|---|---|---|
| `--k` | Ausfalltiefe (2 = N-2, 3 = N-3) | 2 |
| `--netze a,b,c` | nur diese Netze rechnen (Namen wie in `run_alle_netze.py`) | alle 19 |
| `--max-faelle` | Obergrenze der gerechneten Fälle je Netz | 2.000.000 |
| `--budget` | GPU-Zeit in Sekunden für Split MODF je Netz, bestimmt die Zahl der Fälle bei Stichproben | 60 |

- Die Ausgabedatei heißt `ergebnisse/n<k>_lodf_vs_split_modf.csv`. Mit `--k 2` entsteht dieselbe Datei wie vorher.
- Die CSV hat eine neue Spalte `k`.
- Netzmodell und Rechnung sind unverändert (Zellen 1 bis 4 des Notebooks). Am Solver (`toop_engine_dc_solver`) habe ich nichts geändert.

Die Standardwerte `--max-faelle 2000000` hätten für `case_illinois200` (2,42 Mio. Tripel) nur eine Stichprobe von 2 Mio. ergeben. Deshalb wurde der Lauf mit
`--max-faelle 3000000 --budget 600` gestartet.

## 6. CSV-Spalten (`n3_lodf_vs_split_modf.csv`)

| Spalte | Bedeutung |
|---|---|
| `netz`, `k`, `modus` | Netzname, Ausfalltiefe, `voll` oder `stichprobe` |
| `zweige`, `kombinationen_gesamt`, `faelle` | Zweige im Modell, alle möglichen Tripel, gerechnete Tripel |
| `nicht_teilend`, `teilend` | Tripel ohne beziehungsweise mit Netzteilung |
| `lodf_definiert_nicht_teilend`, `lodf_undefiniert_nicht_teilend` | LODF-Nenner gültig, bei nicht teilenden Tripeln |
| `lodf_definiert_teilend` | LODF als definiert gemeldet, obwohl das Netz geteilt wird (Auffälligkeit aus N-2) |
| `flow_ok_nicht_teilend` | nicht teilende Tripel mit definierter LODF und Abweichung unter 1e-6 MW |
| `max_abw_mw_nicht_teilend` | größte Flussabweichung LODF gegen Split MODF, nur nicht teilende Tripel |
| `split_erkennt_insel_teilend` | teilende Tripel, bei denen Split MODF nicht alle Zweige behält |
| `max_rank_loss` | größter `rank_loss` der MODF-Nennermatrix |
| `networkx_stichprobe`, `networkx_abweichungen` | Zahl der geprüften Tripel und Abweichungen der GPU-Netzteilung zu networkx |
| `gpu_lodf_s`, `gpu_split_s`, `faktor` | GPU-Zeit je Verfahren und Verhältnis Split MODF zu LODF |
| `us_pro_fall_lodf`, `us_pro_fall_split` | Zeit je Tripel in Mikrosekunden |
| `block_size`, `budget_s`, `wiederholungen`, `modellbau_s` | Rechenparameter und Dauer des Modellbaus |
| `fehler` | Fehlertext, leer bei Erfolg |

## 7. Nachrechnen

```bash
# aus dem Ordner ToOp, GPU frei (Notebook-Kernel beenden), Netzdateien in eigene_nodebooks/Netzmodelle/
.venv/bin/python packages/dc_solver_pkg/src/toop_engine_dc_solver/eigene_nodebooks/run_n2_lodf_vs_split_modf.py \
  --k 3 --netze case14,case30,case57,case118,case_illinois200 --max-faelle 3000000 --budget 600
```

Der Lauf dauerte etwa 100 Sekunden (je Netz 7 bis 51 s inklusive Modellbau und Kompilierung). Das Skript braucht `run_alle_netze.py` und `run_n2_n3_split_modf.py`
im selben Ordner. Die Ergebnisse von N-1 und N-2 stehen in [ergebnisse_n1_n2.md](./ergebnisse_n1_n2.md).
