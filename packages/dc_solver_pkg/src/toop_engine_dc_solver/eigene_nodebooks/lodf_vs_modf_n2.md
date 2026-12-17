# N-2: LODF gegen Split MODF (GPU)

Skript: [run_n2_lodf_vs_split_modf.py](./run_n2_lodf_vs_split_modf.py). Rohdaten: [ergebnisse/n2_lodf_vs_split_modf.csv](./ergebnisse/n2_lodf_vs_split_modf.csv)
(19 Netze, keine Fehler).

Verglichen werden **zwei LODFs hintereinander** (Zelle 4 des Notebooks: erst Ausfall a, PTDF und Fluss aktualisieren, dann Ausfall b) mit
`compute_split_modf_main_grid`. Beide rechnen auf der GPU (Tesla T4, float64) mit einem einzelnen Slack und demselben Netzmodell wie
[lodf_vs_modf.ipynb](./lodf_vs_modf.ipynb). Die Auswertung nutzt dessen Funktion `compare_lodf_with_split_modf` unverändert.

## 1. Vorgehen

- Passen alle Paare ins Budget von 60 s reiner GPU-Zeit für Split MODF je Netz, werden **alle** gerechnet (`voll`, 6 Netze). Sonst wird eine
  gleichverteilte Zufallsstichprobe von Paaren gezogen (`stichprobe`, 13 Netze).
- Insgesamt wurden **4,8 Mio. Paare** gerechnet. Zeiten: kleinster Wert aus 2 Wiederholungen, ohne Kompilierung.
- Vergleichbar sind nur Paare, die das Netz **nicht teilen**. Bei Teilung ist die LODF nicht definiert.
- Kontrolle der GPU-Netzteilung gegen networkx an bis zu 200 Paaren je Netz.

## 2. Ergebnisse

LODF "definiert" = beide LODF-Nenner gültig. "Abweichung" = größter Unterschied der Flüsse auf allen Zweigen der behaltenen Insel.

| Netz | Zweige | Kombinationen | gerechnet | Modus | nicht teilend | teilend | LODF definiert bei nicht teilend | LODF definiert bei teilend | größte Abweichung nicht teilend [MW] | LODF µs/Fall | Split µs/Fall | Faktor |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| case14 | 20 | 190 | 190 | voll | 163 | 27 | 163 von 163 | 0 | 1,4e-13 | 2,3 | 13 | 6 |
| case30 | 41 | 820 | 820 | voll | 677 | 143 | 677 von 677 | 0 | 2,8e-13 | 0,6 | 9 | 14 |
| case57 | 80 | 3.160 | 3.160 | voll | 3.024 | 136 | 3.024 von 3.024 | 0 | 8,1e-12 | 0,2 | 6 | 36 |
| case118 | 186 | 17.205 | 17.205 | voll | 15.502 | 1.703 | 15.502 von 15.502 | 0 | 2,0e-12 | 0,2 | 8 | 47 |
| case_illinois200 | 245 | 29.890 | 29.890 | voll | 14.723 | 15.167 | 14.723 von 14.723 | 0 | 8,5e-12 | 0,2 | 7 | 41 |
| CGMES_001 | 1.377 | 947.376 | 947.376 | voll | 534.768 | 412.608 | 534.768 von 534.768 | **10** | 3,6e-10 | 0,8 | 30 | 37 |
| case1354pegase | 1.991 | 1.981.045 | 1.043.427 | stichprobe | 538.243 | 505.184 | alle | 0 | 1,7e-10 | 3,3 | 58 | 18 |
| case1888rte | 2.531 | 3.201.715 | 723.843 | stichprobe | 277.695 | 446.148 | alle | 0 | 1,9e-10 | 4,4 | 83 | 19 |
| case2848rte | 3.776 | 7.127.200 | 381.179 | stichprobe | 150.026 | 231.153 | alle | 0 | 1,0e-10 | 7,3 | 159 | 22 |
| case2869pegase | 4.582 | 10.495.071 | 293.826 | stichprobe | 201.875 | 91.951 | alle | 0 | 3,1e-10 | 11,1 | 205 | 19 |
| case3120sp | 3.693 | 6.817.278 | 375.307 | stichprobe | 241.217 | 134.090 | alle | **1** | 1,0e-9 | 8,0 | 161 | 20 |
| GBnetwork | 3.207 | 5.140.821 | 508.148 | stichprobe | 314.011 | 194.137 | alle | **3** | 3,9e-9 | 4,8 | 119 | 25 |
| case6468rte | 9.000 | 40.495.500 | 94.131 | stichprobe | 48.978 | 45.153 | alle | 0 | 2,5e-10 | 18,6 | 643 | 35 |
| case6470rte | 9.005 | 40.540.510 | 94.139 | stichprobe | 48.980 | 45.159 | alle | 0 | 8,1e-11 | 21,9 | 645 | 29 |
| case6495rte | 9.019 | 40.666.671 | 93.501 | stichprobe | 48.121 | 45.380 | alle | 0 | 3,7e-10 | 18,4 | 650 | 35 |
| case6515rte | 9.037 | 40.829.166 | 93.061 | stichprobe | 47.811 | 45.250 | alle | 0 | 2,4e-10 | 18,4 | 654 | 36 |
| case8387pegase | 14.561 | 106.004.080 | 45.897 | stichprobe | 36.500 | 9.397 | alle | 0 | 2,5e-10 | 30,4 | 1.324 | 44 |
| case9241pegase | 16.049 | 128.777.176 | 36.571 | stichprobe | 29.333 | 7.238 | alle | 0 | 3,1e-10 | 35,1 | 1.677 | 48 |
| case13659pegase | 20.467 | 209.438.811 | 21.098 | stichprobe | 10.379 | 10.719 | alle | **1** | 5,5e-10 | 41,7 | 2.861 | 69 |

## 3. Befunde

1. **Bei nicht teilenden Paaren stimmen LODF und Split MODF in allen 19 Netzen überein.** Größte Abweichung überhaupt: **3,9e-9 MW**
   (`GBnetwork`), sonst höchstens 1e-9 MW. Die LODF war bei nicht teilenden Paaren nie undefiniert. Die Abweichungen sind größer als bei
   N-1 (dort höchstens 1,2e-10 MW), aber weiter reines Rundungsrauschen.
2. **Unabhängige Gegenprobe:** An je 190 bis 400 Paaren in `case14`, `case118` und `case1888rte` habe ich beide Verfahren mit einer
   getrennten numpy-Rechnung (geschlossene 2x2-MODF) verglichen. Split MODF weicht höchstens 5,1e-13 MW ab, die LODF höchstens 6,8e-13 MW.
   Die Gegenprobe ist nicht Teil des Skripts.
3. **Die Netzteilung stimmt:** 0 Abweichungen zu networkx (bis zu 200 Paare je Netz). Split MODF erkennt bei jedem teilenden Paar die Insel.
4. **Bei Teilung ist die LODF fast immer nicht definiert, aber nicht immer** (siehe Abschnitt 4).
5. **Zeit:** Split MODF braucht je Paar etwa 6 bis 69-mal so lange wie die zwei LODFs. Der Faktor wächst mit der Netzgröße. Je Fall dauert
   Split MODF von 6 µs (`case57`) bis 2,9 ms (`case13659pegase`), die LODF von 0,2 µs bis 42 µs.
6. **Der Anteil teilender Paare unterscheidet sich stark zwischen den Netzen** (von 4 % in `case57` bis 62 % in `case1888rte`).
   Er hängt nicht von der Netzgröße ab (`case9241pegase` nur 20 %).

## 4. Auffälligkeit: LODF meldet manche Netzteilungen als "definiert"

In 15 teilenden Paaren ist die LODF "definiert" (CGMES 10, `case3120sp` 1, `GBnetwork` 3, `case13659pegase` 1). Im CGMES-Netz habe ich die zehn
Paare angesehen (alle vollständig gerechnet):

| Paar (Kurz-ID) | behaltene Zweige von 1.377 | Abweichung LODF zu Split MODF [MW] | verworfene Bilanz [MW] | det(I − H_OO) |
|---|---|---|---|---|
| 0a15ca1f + e879f36a | 1.375 | 6,3e-11 | 3,9e-11 | −4,8e-14 |
| 24a00531 + 932bcf3d | 1.375 | 2,0e-11 | 1,7e-11 | −5,7e-14 |
| 4f994120 + e879f36a | 1.372 | **178** | 181 | −3,1e-14 |
| 717c99f4 + 16b6836c | 1.364 | **153** | 153 | 2,0e-14 |
| 717c99f4 + 664f2061 | 1.373 | 2,2e-12 | 1,9e-12 | 1,4e-14 |
| 717c99f4 + d81b92cc | 1.374 | 4,4e-12 | 3,2e-12 | 2,2e-14 |
| 8c300d0f + 3d12e8a9 | 1.375 | 1,4e-11 | 5,1e-12 | −5,9e-15 |
| 8c300d0f + a7de6c82 | 1.372 | **0,23** | 0,065 | −5,9e-15 |
| d39721f2 + 3d12e8a9 | 1.372 | **0,034** | 0,065 | −2,5e-14 |
| d39721f2 + a7de6c82 | 1.375 | 1,0e-11 | 2,1e-11 | −2,5e-14 |

- Alle zehn teilen das Netz wirklich: Die Determinante der 2x2-Matrix ist praktisch 0, und Split MODF verwirft eine Bilanz.
- Die LODF flaggt sie nicht, weil jeder **einzelne** Nenner knapp über der festen Schwelle von 1e-11 in `calc_lodf` liegt
  (`success = abs(denom) > 1e-11`). Bei zwei hintereinander gerechneten LODFs ist der zweite Nenner das Produkt aus Determinante und
  dem Kehrwert des ersten Nenners.
- Wo die abgetrennte Insel keine Bilanz hat (verworfene Bilanz etwa 1e-11), stimmen beide Ergebnisse trotzdem überein. Wo sie eine hat
  (0,065 bis 181 MW), **liefert die LODF ohne Warnung falsche Flüsse**, in vier der zehn Paare, bis 178 MW Abweichung.
- Das ist ein Befund, keine Änderung am Solver. Das `success`-Flag der LODF reicht bei Mehrfachausfällen offenbar nicht, um eine Netzteilung
  sicher zu erkennen. Ursache ist die feste absolute Schwelle. Eine Prüfung mit der Determinante oder mit der Erreichbarkeit (wie Split MODF)
  würde sie erkennen. Für die übrigen fünf Paare in `case3120sp`, `GBnetwork` und `case13659pegase` habe ich die Abweichungen nicht angesehen.
- Ein ähnlicher Randfall tritt schon bei N-1 auf (`case13659pegase`, Trafo `TWT-3876-1` am Slack-Bus, Nenner 1,17e-11).

## 5. Grenzen

- Bei Stichproben (13 Netze) sind die Anteile teilender Paare Schätzungen. Bei 21.000 Paaren (`case13659pegase`) beträgt der 95-%-Fehler höchstens
  etwa ±0,7 Prozentpunkte, bei 94.000 Paaren etwa ±0,3. Die Auswahl ist zufällig und deckt besonders kritische Kombinationen nicht gezielt ab.
- Seltene Fälle wie die 15 aus Abschnitt 4 können in Stichproben leicht fehlen. In den vollständig gerechneten Netzen (6 Stück) kommt das
  nur im CGMES-Netz vor.
- Ein einzelner Slack. Kein Vergleich mit pypowsybl bei N-2. Das CGMES-Modell ist auf die Hauptinsel beschränkt.
- Zeiten sind der kleinste Wert aus zwei Wiederholungen auf einer sonst freien GPU.

## 6. Nachrechnen

```bash
# aus dem Ordner ToOp, GPU frei (Notebook-Kernel beenden)
.venv/bin/python packages/dc_solver_pkg/src/toop_engine_dc_solver/eigene_nodebooks/run_n2_lodf_vs_split_modf.py            # alle Netze
.venv/bin/python packages/dc_solver_pkg/src/toop_engine_dc_solver/eigene_nodebooks/run_n2_lodf_vs_split_modf.py case14     # ein Netz
.venv/bin/python packages/dc_solver_pkg/src/toop_engine_dc_solver/eigene_nodebooks/run_n2_lodf_vs_split_modf.py --budget 120
```

Der Lauf mit 60 s Budget dauerte etwa 45 Minuten (ohne den Modellbau der großen Netze zu messen; Schätzung aus den Einzelzeiten). Das Skript braucht `run_alle_netze.py` und `run_n2_n3_split_modf.py` im selben Ordner.
