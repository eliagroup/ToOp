# Ergebnisse N-1 und N-2: LODF gegen Split MODF

Alle Zahlen stammen aus den CSV-Dateien [n1_alle_netze.csv](./ergebnisse/n1_alle_netze.csv) und
[n2_lodf_vs_split_modf.csv](./ergebnisse/n2_lodf_vs_split_modf.csv). Beide Verfahren rechnen auf der GPU (Tesla T4, JAX, float64) mit
einem **einzelnen Slack** und demselben Netzmodell aus [lodf_vs_modf.ipynb](./lodf_vs_modf.ipynb). 19 Netze.

- **LODF:** bei N-2 zwei LODFs hintereinander (PTDF und Fluss werden nach dem ersten Ausfall aktualisiert).
- **Split MODF:** `compute_split_modf_main_grid`, rechnet bei Netzteilung nur die Insel mit dem Slack-Bus.
- **"Nicht teilend":** Der Ausfall zerlegt das Netz nicht. Nur dort sind die Verfahren vergleichbar. **"Teilend":** Ein Bus ist vom Slack nicht
  mehr erreichbar, die LODF ist nicht definiert.
- **Abweichung:** größter Flussunterschied zwischen LODF und Split MODF auf der behaltenen Insel, nur bei nicht teilenden Ausfällen.

## 1. Kurzfassung

| Frage | Antwort |
|---|---|
| Stimmen LODF und Split MODF bei nicht teilenden Ausfällen überein? | **Ja, in allen 19 Netzen.** N-1: höchstens 1,2e-10 MW. N-2: höchstens 3,9e-9 MW. Das ist Rundungsrauschen. |
| Rechnet die LODF auch bei Netzteilung? | **Nein.** Der Nenner wird 0. Split MODF liefert dort ein Ergebnis für die Slack-Insel. Ausnahmen siehe Abschnitt 4. |
| Stimmt die Erkennung der Netzteilung auf der GPU? | **Ja.** Stichprobe gegen networkx: 0 Abweichungen bei N-1 (3.327 Fälle) und N-2 (bis 200 Paare je Netz). |
| Welches Verfahren ist schneller? | **LODF.** N-1: Split MODF ist 1- bis 149-mal langsamer. N-2: 6- bis 69-mal langsamer. Der Faktor wächst mit der Netzgröße. |
| Wurde ein Rechenfehler gefunden? | Kein Rechenfehler. Eine Schwäche der LODF-Erkennung bei Mehrfachausfällen (Abschnitt 4). |

## 2. N-1 (alle Einzelausfälle)

Alle Zweige jedes Netzes wurden einzeln ausgefällt (insgesamt 108.867 Fälle). Zeiten: reine GPU-Rechenzeit, kleinster Wert aus 3 Wiederholungen,
`BLOCK_SIZE` 512.

| Netz | Zweige | Fälle | nicht teilend | teilend | größte Abweichung [MW] | LODF [s] | Split MODF [s] | Faktor |
|---|---|---|---|---|---|---|---|---|
| case14 | 20 | 20 | 19 | 1 | 1,1e-14 | 0,0004 | 0,0004 | 1 |
| case30 | 41 | 41 | 38 | 3 | 1,1e-14 | 0,0004 | 0,0005 | 1 |
| case57 | 80 | 80 | 79 | 1 | 4,3e-14 | 0,0004 | 0,0007 | 2 |
| case118 | 186 | 186 | 177 | 9 | 7,1e-14 | 0,0004 | 0,0008 | 2 |
| case_illinois200 | 245 | 245 | 173 | 72 | 1,7e-13 | 0,0004 | 0,0013 | 4 |
| CGMES_001 | 1.377 | 1.377 | 1.035 | 342 | 4,6e-12 | 0,0021 | 0,0397 | 19 |
| case1354pegase | 1.991 | 1.991 | 1.430 | 561 | 5,7e-13 | 0,0044 | 0,0779 | 18 |
| case1888rte | 2.531 | 2.531 | 1.567 | 964 | 2,7e-12 | 0,0053 | 0,14 | 26 |
| case2848rte | 3.776 | 3.776 | 2.366 | 1.410 | 2,8e-12 | 0,0103 | 0,45 | 44 |
| case2869pegase | 4.582 | 4.582 | 3.804 | 778 | 4,5e-13 | 0,0213 | 0,68 | 32 |
| case3120sp | 3.693 | 3.693 | 2.962 | 731 | 2,4e-11 | 0,0125 | 0,46 | 37 |
| GBnetwork | 3.207 | 3.207 | 2.521 | 686 | 1,2e-10 | 0,0069 | 0,28 | 40 |
| case6468rte | 9.000 | 9.000 | 6.509 | 2.491 | 1,3e-11 | 0,0633 | 4,88 | 77 |
| case6470rte | 9.005 | 9.005 | 6.498 | 2.507 | 1,0e-11 | 0,0674 | 4,92 | 73 |
| case6495rte | 9.019 | 9.019 | 6.474 | 2.545 | 8,6e-12 | 0,0655 | 4,94 | 75 |
| case6515rte | 9.037 | 9.037 | 6.474 | 2.563 | 8,1e-12 | 0,0676 | 4,97 | 74 |
| case8387pegase | 14.561 | 14.561 | 12.969 | 1.592 | 2,3e-11 | 0,21 | 16,5 | 79 |
| case9241pegase | 16.049 | 16.049 | 14.384 | 1.665 | 1,3e-12 | 0,27 | 22,7 | 84 |
| case13659pegase | 20.467 | 20.467 | 14.384 | 6.083 | 9,2e-12 | 0,34 | 50,8 | 149 |

- Bei allen nicht teilenden Ausfällen ist die LODF definiert und stimmt mit Split MODF überein.
- Bei den sehr kleinen Netzen (bis 245 Zweige) liegen beide Zeiten im Bereich von Mikro- bis Millisekunden und sind vom Overhead bestimmt. Der
  Faktor ist dort wenig aussagekräftig.
- `case13659pegase`: Bei einem teilenden Ausfall (Trafo `TWT-3876-1` am Slack-Bus) meldet die LODF "definiert", obwohl der Slack-Bus allein
  übrig bleibt (Nenner 1,17e-11, knapp über der Schwelle 1e-11). Es ist der einzige solche Fall bei N-1.

## 3. N-2 (alle Paare oder Stichprobe)

Bei 6 Netzen wurden **alle** Paare gerechnet (`voll`). Bei den übrigen 13 passten nicht alle Paare ins Budget von 60 s GPU-Zeit je Netz, dort wurde eine
gleichverteilte Zufallsstichprobe gezogen (`stichprobe`). Insgesamt 4,8 Mio. Paare. Zeiten: kleinster Wert aus 2 Wiederholungen.

| Netz | Zweige | Paare gesamt | gerechnet | Modus | nicht teilend | teilend | größte Abweichung [MW] | LODF [µs/Paar] | Split MODF [µs/Paar] | Faktor |
|---|---|---|---|---|---|---|---|---|---|---|
| case14 | 20 | 190 | 190 | voll | 163 | 27 | 1,4e-13 | 2,3 | 13 | 6 |
| case30 | 41 | 820 | 820 | voll | 677 | 143 | 2,8e-13 | 0,6 | 9 | 14 |
| case57 | 80 | 3.160 | 3.160 | voll | 3.024 | 136 | 8,1e-12 | 0,2 | 6 | 36 |
| case118 | 186 | 17.205 | 17.205 | voll | 15.502 | 1.703 | 2,0e-12 | 0,2 | 8 | 47 |
| case_illinois200 | 245 | 29.890 | 29.890 | voll | 14.723 | 15.167 | 8,5e-12 | 0,2 | 7 | 41 |
| CGMES_001 | 1.377 | 947.376 | 947.376 | voll | 534.768 | 412.608 | 3,6e-10 | 0,8 | 30 | 37 |
| case1354pegase | 1.991 | 1.981.045 | 1.043.427 | stichprobe | 538.243 | 505.184 | 1,7e-10 | 3,3 | 58 | 18 |
| case1888rte | 2.531 | 3.201.715 | 723.843 | stichprobe | 277.695 | 446.148 | 1,9e-10 | 4,4 | 83 | 19 |
| case2848rte | 3.776 | 7.127.200 | 381.179 | stichprobe | 150.026 | 231.153 | 1,0e-10 | 7,3 | 159 | 22 |
| case2869pegase | 4.582 | 10.495.071 | 293.826 | stichprobe | 201.875 | 91.951 | 3,1e-10 | 11,1 | 205 | 19 |
| case3120sp | 3.693 | 6.817.278 | 375.307 | stichprobe | 241.217 | 134.090 | 1,0e-9 | 8,0 | 161 | 20 |
| GBnetwork | 3.207 | 5.140.821 | 508.148 | stichprobe | 314.011 | 194.137 | 3,9e-9 | 4,8 | 119 | 25 |
| case6468rte | 9.000 | 40.495.500 | 94.131 | stichprobe | 48.978 | 45.153 | 2,5e-10 | 18,6 | 643 | 35 |
| case6470rte | 9.005 | 40.540.510 | 94.139 | stichprobe | 48.980 | 45.159 | 8,1e-11 | 21,9 | 645 | 29 |
| case6495rte | 9.019 | 40.666.671 | 93.501 | stichprobe | 48.121 | 45.380 | 3,7e-10 | 18,4 | 650 | 35 |
| case6515rte | 9.037 | 40.829.166 | 93.061 | stichprobe | 47.811 | 45.250 | 2,4e-10 | 18,4 | 654 | 36 |
| case8387pegase | 14.561 | 106.004.080 | 45.897 | stichprobe | 36.500 | 9.397 | 2,5e-10 | 30,4 | 1.324 | 44 |
| case9241pegase | 16.049 | 128.777.176 | 36.571 | stichprobe | 29.333 | 7.238 | 3,1e-10 | 35,1 | 1.677 | 48 |
| case13659pegase | 20.467 | 209.438.811 | 21.098 | stichprobe | 10.379 | 10.719 | 5,5e-10 | 41,7 | 2.861 | 69 |

- Bei **allen** nicht teilenden Paaren (in allen 19 Netzen) ist die LODF definiert und stimmt mit Split MODF überein.
- Eine getrennte numpy-Rechnung (geschlossene 2x2-MODF) bestätigt das an `case14`, `case118` und `case1888rte` (190 bis 400 Paare je Netz): Split MODF
  und LODF weichen von ihr höchstens 5,1e-13 MW beziehungsweise 6,8e-13 MW ab. Diese Gegenprobe ist nicht Teil der CSV.
- Der Anteil teilender Paare steigt gegenüber N-1. Beispiele (N-1 gegen N-2): `case1888rte` 38,1 % gegen 61,6 %, `case9241pegase` 10,4 % gegen
  19,8 %, `case13659pegase` 29,7 % gegen 50,8 %. Bei den Stichproben sind die Anteile Schätzungen (95-%-Fehler bei 21.000 Paaren etwa
  ±0,7 Prozentpunkte, bei 94.000 etwa ±0,3).

## 4. Auffälligkeit: LODF meldet manche Netzteilungen als "definiert"

Bei N-2 gibt es 15 teilende Paare mit "LODF definiert": CGMES 10, `case3120sp` 1, `GBnetwork` 3, `case13659pegase` 1. Im CGMES-Netz sind alle zehn
angesehen worden (vollständig gerechnet):

- Alle zehn teilen das Netz wirklich (Determinante der 2x2-Matrix etwa 1e-14, Split MODF verwirft eine Bilanz).
- Jeder einzelne LODF-Nenner liegt knapp über der festen Schwelle von 1e-11 in `calc_lodf`, deshalb setzt die LODF kein "nicht definiert".
- In 6 der 10 Paare ist die verworfene Bilanz praktisch 0, und beide Verfahren stimmen auf 1e-11 MW überein.
- In **4 von 10** Paaren liefert die LODF ohne Warnung falsche Flüsse: Abweichung zu Split MODF **178 MW, 153 MW, 0,23 MW und 0,034 MW**.
- Für die fünf Paare in `case3120sp`, `GBnetwork` und `case13659pegase` habe ich die Abweichungen nicht angesehen.
- Bewertung: Das ist eine Beobachtung. Das `success`-Flag der LODF erkennt bei Mehrfachausfällen nicht jede Netzteilung sicher. Am Solver
  habe ich nichts geändert. Seltene Fälle wie diese können in den Stichproben fehlen.

## 5. Vergleich N-1 gegen N-2

| | N-1 | N-2 |
|---|---|---|
| Abweichung LODF zu Split MODF (nicht teilend), Maximum über alle Netze | 1,2e-10 MW (`GBnetwork`) | 3,9e-9 MW (`GBnetwork`) |
| Zeitfaktor Split MODF gegen LODF | 1 bis 149 | 6 bis 69 |
| Split MODF je Fall bei `case1888rte` | 53 µs (0,135 s für 2.531 Fälle) | 83 µs |
| Split MODF je Fall bei `case13659pegase` | 2,5 ms | 2,9 ms |
| LODF definiert bei Netzteilung | 1 Fall (`case13659pegase`) | 15 Fälle (4 Netze) |

Die Abweichungen sind bei N-2 etwas größer als bei N-1, bleiben aber weit unter einer sinnvollen Toleranz (1e-6 MW im Notebook).

## 6. Grenzen

- Nur ein Slack. Kein Vergleich mit pypowsybl für diese Läufe. (Für 40 N-1-Ausfälle im CGMES-Netz gibt es ihn: größte Abweichung 7,3e-10 MW, siehe
  [lodf_vs_modf_ergebnisse.md](./lodf_vs_modf_ergebnisse.md).)
- Das CGMES-Netz ist auf die Hauptinsel beschränkt und wurde für das Notebook angepasst (Details in
  [lodf_vs_modf_erkenntnisse.md](./lodf_vs_modf_erkenntnisse.md)).
- Die größeren Netze außer `case1888rte` und dem CGMES-Netz sind synthetische MATPOWER-Testnetze, keine echten Netzdaten.
- N-2 bei 13 Netzen sind Stichproben. Zeiten sind Einzelläufe (Minimum aus 2 bis 3 Wiederholungen).
- Die Zeitfaktoren hängen von der GPU ab. Split MODF ist durch die float64-Leistung der T4 begrenzt.

## 7. Nachrechnen

```bash
# aus dem Ordner ToOp, GPU frei (Notebook-Kernel beenden)
.venv/bin/python packages/dc_solver_pkg/src/toop_engine_dc_solver/eigene_nodebooks/run_alle_netze.py             # N-1, alle Netze
.venv/bin/python packages/dc_solver_pkg/src/toop_engine_dc_solver/eigene_nodebooks/run_n2_lodf_vs_split_modf.py  # N-2, alle Netze
```

Weitere Details: [lodf_vs_modf_n2.md](./lodf_vs_modf_n2.md) (N-2 ausführlich), [lodf_vs_modf_n2_n3_split_modf.md](./lodf_vs_modf_n2_n3_split_modf.md)
(N-2 und N-3 nur mit Split MODF).
