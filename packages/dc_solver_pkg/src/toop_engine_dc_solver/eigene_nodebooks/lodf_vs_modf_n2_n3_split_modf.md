# N-2 und N-3 mit Split MODF (GPU)

Skript: [run_n2_n3_split_modf.py](./run_n2_n3_split_modf.py). Rohdaten: [ergebnisse/n2_n3_split_modf.csv](./ergebnisse/n2_n3_split_modf.csv)
(eine Zeile je Netz und Ausfalltiefe, 38 Zeilen, keine Fehler).

Gerechnet wurde nur `compute_split_modf_main_grid` (ein Slack, float64, Tesla T4). Netzmodell und Code stammen aus den Zellen 1 bis 4
von [lodf_vs_modf.ipynb](./lodf_vs_modf.ipynb). Alle 19 Netze aus dem N-1-Lauf sind dabei.

## 1. Vorgehen

- Je Netz werden **alle** Ausfallmengen mit genau 2 beziehungsweise 3 Zweigen betrachtet, sofern sie ins Zeitbudget passen
  (Modus `voll`). Sonst wird eine **gleichverteilte Zufallsstichprobe** gezogen (Modus `stichprobe`, feste Zufallszahl, keine doppelten
  Mengen). Das Budget beträgt 60 s reine GPU-Rechenzeit je Netz und Ausfalltiefe, höchstens 2 Mio. Fälle. Die Zahl der Fälle wird aus
  einem gemessenen Probeblock abgeleitet.
- Insgesamt wurden **13,4 Mio. Ausfallmengen** gerechnet. Davon wurden 10 von 38 Läufen vollständig gerechnet:
  N-2 bis einschließlich CGMES-Netz und N-3 bis einschließlich `case118`.
- Die Netzteilung (ein echter Bus ist vom Slack-Bus nicht mehr erreichbar) bestimmt die GPU. Split MODF rechnet bei Teilung nur die
  Insel mit dem Slack-Bus.

## 2. Kontrollen (alle bestanden)

Es gibt für N-2 und N-3 keine Referenzrechnung, die alle Fälle abdeckt. Deshalb laufen diese Kontrollen mit:

| Kontrolle | Umfang | Ergebnis |
|---|---|---|
| Netzteilung der GPU gegen networkx | 7 590 Ausfallmengen (bis 200 je Lauf) | **0 Abweichungen** |
| Flüsse auf der behaltenen Insel endlich | alle 13,4 Mio. Fälle | **0 Fälle mit NaN oder inf** |
| ausgefallene Zweige auf der behaltenen Insel haben Fluss 0 | alle Fälle | größter Wert **0,0 MW** |
| `rank_loss` passt zur Netzteilung (ohne Teilung 0, mit Teilung mindestens 1) | alle Fälle | **0 Verstöße** |
| `rank_loss` höchstens k | alle Läufe | erfüllt (Maximum meist genau k) |
| nicht teilende Fälle gegen sequentielle LODF | 18 663 Fälle (bis 500 je Lauf) | größte Abweichung **1,0e-10 MW**, LODF nie undefiniert |

Die LODF dient hier nur als Stichprobenkontrolle für nicht teilende Fälle. Bei Teilung ist sie nicht definiert und wird nicht verwendet.

## 3. Ergebnisse N-2

"µs je Fall" ist die reine GPU-Zeit je Ausfallmenge (ohne Kompilierung). "volle Rechnung geschätzt" = Kombinationen mal µs je Fall.
Das ist eine Hochrechnung, keine Messung.

| Netz | Zweige | Kombinationen | gerechnet | Modus | teilend | µs je Fall | GPU-Zeit | volle Rechnung geschätzt |
|---|---|---|---|---|---|---|---|---|
| case14 | 20 | 190 | 190 | voll | 14,2 % | 14 | 0 s | 0 s |
| case30 | 41 | 820 | 820 | voll | 17,4 % | 9 | 0 s | 0 s |
| case57 | 80 | 3.160 | 3.160 | voll | 4,3 % | 6 | 0 s | 0 s |
| case118 | 186 | 17.205 | 17.205 | voll | 9,9 % | 8 | 0 s | 0 s |
| case_illinois200 | 245 | 29.890 | 29.890 | voll | 50,7 % | 7 | 0 s | 0 s |
| CGMES_001 | 1.377 | 947.376 | 947.376 | voll | 43,6 % | 31 | 29 s | 29 s |
| case1354pegase | 1.991 | 1.981.045 | 1.047.295 | stichprobe | 48,4 % | 57 | 60 s | 114 s |
| case1888rte | 2.531 | 3.201.715 | 729.108 | stichprobe | 61,7 % | 83 | 61 s | 4 min |
| case2848rte | 3.776 | 7.127.200 | 382.836 | stichprobe | 60,7 % | 157 | 60 s | 19 min |
| case2869pegase | 4.582 | 10.495.071 | 296.706 | stichprobe | 31,2 % | 205 | 61 s | 36 min |
| case3120sp | 3.693 | 6.817.278 | 377.188 | stichprobe | 35,7 % | 160 | 60 s | 18 min |
| GBnetwork | 3.207 | 5.140.821 | 510.841 | stichprobe | 38,2 % | 118 | 60 s | 10 min |
| case6468rte | 9.000 | 40.495.500 | 93.638 | stichprobe | 48,0 % | 650 | 61 s | 7 h |
| case6470rte | 9.005 | 40.540.510 | 93.539 | stichprobe | 48,1 % | 653 | 61 s | 7 h |
| case6495rte | 9.019 | 40.666.671 | 93.864 | stichprobe | 48,4 % | 651 | 61 s | 7 h |
| case6515rte | 9.037 | 40.829.166 | 93.453 | stichprobe | 48,8 % | 656 | 61 s | 7 h |
| case8387pegase | 14.561 | 106.004.080 | 47.407 | stichprobe | 20,6 % | 1.291 | 61 s | 38 h |
| case9241pegase | 16.049 | 128.777.176 | 37.798 | stichprobe | 20,0 % | 1.636 | 62 s | 59 h |
| case13659pegase | 20.467 | 209.438.811 | 21.216 | stichprobe | 50,7 % | 2.920 | 62 s | 170 h |

## 4. Ergebnisse N-3

| Netz | Zweige | Kombinationen | gerechnet | Modus | teilend | µs je Fall | GPU-Zeit | volle Rechnung geschätzt |
|---|---|---|---|---|---|---|---|---|
| case14 | 20 | 1.140 | 1.140 | voll | 27,8 % | 20 | 0 s | 0 s |
| case30 | 41 | 10.660 | 10.660 | voll | 29,6 % | 8 | 0 s | 0 s |
| case57 | 80 | 82.160 | 82.160 | voll | 9,1 % | 9 | 1 s | 1 s |
| case118 | 186 | 1.055.240 | 1.055.240 | voll | 15,1 % | 8 | 9 s | 9 s |
| case_illinois200 | 245 | 2.421.090 | 2.000.000 | stichprobe | 66,1 % | 8 | 17 s | 20 s |
| CGMES_001 | 1.377 | 434.214.000 | 1.791.063 | stichprobe | 57,6 % | 34 | 61 s | 4 h |
| case1354pegase | 1.991 | 1.313.432.835 | 989.508 | stichprobe | 63,0 % | 61 | 60 s | 22 h |
| case1888rte | 2.531 | 2.699.045.745 | 697.242 | stichprobe | 76,3 % | 87 | 61 s | 65 h |
| case2848rte | 3.776 | 8.966.017.600 | 369.178 | stichprobe | 75,4 % | 164 | 60 s | 408 h |
| case2869pegase | 4.582 | 16.022.475.060 | 283.545 | stichprobe | 43,0 % | 213 | 60 s | 39 Tage |
| case3120sp | 3.693 | 8.387.524.366 | 363.938 | stichprobe | 48,6 % | 166 | 60 s | 386 h |
| GBnetwork | 3.207 | 5.492.110.435 | 495.932 | stichprobe | 51,5 % | 122 | 60 s | 186 h |
| case6468rte | 9.000 | 121.459.503.000 | 90.357 | stichprobe | 62,2 % | 676 | 61 s | 3 Jahre |
| case6470rte | 9.005 | 121.662.070.510 | 90.721 | stichprobe | 62,1 % | 672 | 61 s | 3 Jahre |
| case6495rte | 9.019 | 122.230.457.469 | 90.630 | stichprobe | 63,0 % | 675 | 61 s | 3 Jahre |
| case6515rte | 9.037 | 122.963.838.270 | 90.192 | stichprobe | 63,0 % | 680 | 61 s | 3 Jahre |
| case8387pegase | 14.561 | 514.437.800.240 | 46.394 | stichprobe | 29,6 % | 1.352 | 63 s | 22 Jahre |
| case9241pegase | 16.049 | 688.829.114.424 | 37.156 | stichprobe | 28,0 % | 1.629 | 61 s | 36 Jahre |
| case13659pegase | 20.467 | 1.428.721.755.705 | 21.114 | stichprobe | 65,8 % | 2.979 | 63 s | 135 Jahre |

## 5. Befunde

1. **Split MODF rechnet bei N-2 und N-3 in allen 19 Netzen stabil.** Keine nicht endlichen Flüsse, keine Verstöße bei `rank_loss`,
   die GPU-Netzteilung stimmt mit networkx überein, und bei nicht teilenden Fällen stimmt das Ergebnis mit der LODF auf höchstens 1,0e-10 MW
   überein. Ein Fehler wurde nicht gefunden.
2. **Der Anteil teilender Ausfallmengen steigt mit der Tiefe.** Beispiele (N-2 gegen N-3): `case1888rte` 61,7 % gegen 76,3 %,
   `case118` 9,9 % gegen 15,1 %, `case13659pegase` 50,7 % gegen 65,8 %. Der Anteil hängt stark vom Netz ab und wächst nicht mit der Größe
   (`case8387pegase` und `case9241pegase` liegen bei N-2 nur bei etwa 20 %).
3. **Die Rechenzeit je Fall wächst mit der Netzgröße und kaum mit der Ausfalltiefe.** In den Netzen ab 1.000 Zweigen kostet N-3 je Fall
   zwischen 0 und 11 % mehr als N-2, meist etwa 3 bis 5 % (zum Beispiel `case1888rte` 83 gegen 87 µs). Von 20 Zweigen bis 20.467 Zweigen
   steigt sie von etwa 10 µs auf etwa 3 ms.
4. **Eine volle Rechnung lohnt nur für kleine Netze.** N-2 ist bis etwa `case1888rte` in Minuten machbar, bei den 9.000 bis 20.000-Zweig-Netzen
   dauert es Stunden bis Tage. N-3 ist ab etwa 2.000 Zweigen nur noch als Stichprobe sinnvoll.
5. **Slack-Insel ohne Zweig:** In einigen Läufen bleibt der Slack-Bus allein übrig (Spalte `leere_slack_insel`), zum Beispiel in
   `case_illinois200` (244 von 29.890 bei N-2, 24.502 von 2 Mio. bei N-3) und `case2848rte` (205 beziehungsweise 277 Fälle).
   Split MODF behält dort 0 Zweige. Das ist erwartetes Verhalten, ändert aber, was "teilend" für die Auswertung bedeutet.
6. Die verworfene Leistungsbilanz abgetrennter Inseln erreicht im Maximum zum Beispiel 3.622 MW (`case1888rte`, N-3) und 9.032 MW
   (`case13659pegase`, dort fällt der Trafo am Slack-Bus aus).

## 6. Grenzen

- **Stichproben:** Der Anteil teilender Fälle ist bei Stichproben eine Schätzung. Der 95-%-Fehler beträgt bei 21.000 Fällen
  (`case13659pegase`) höchstens etwa ±0,7 Prozentpunkte, bei 90.000 Fällen etwa ±0,3 und bei 1 Mio. Fällen etwa ±0,1. Die Aussage gilt für
  gleichverteilt gezogene Ausfallmengen, nicht für besonders kritische Kombinationen.
- **Hochrechnungen der vollen Rechenzeit** beruhen auf der gemessenen Zeit je Fall und nehmen sie als konstant an.
- **Kein Vergleich mit pypowsybl** für N-2 und N-3. Die Referenz ist nur networkx (Netzteilung) und die LODF (nicht teilende Stichprobe).
  Die Flüsse bei Netzteilung wurden für N-2 und N-3 nicht gegen eine unabhängige Rechnung geprüft. Für N-1 im CGMES-Netz gibt es diesen
  Vergleich (40 Fälle, siehe [lodf_vs_modf_ergebnisse.md](./lodf_vs_modf_ergebnisse.md)).
- **Ein einzelner Slack**, Basisfälle wie bei N-1. Das CGMES-Modell ist auf die Hauptinsel beschränkt (Details in
  [lodf_vs_modf_erkenntnisse.md](./lodf_vs_modf_erkenntnisse.md)).
- Die Läufe liefen auf einer sonst freien GPU. Die Zeiten sind je Netz ein Einzelwert, nicht der Minimalwert mehrerer Wiederholungen.

## 7. Nachrechnen

```bash
# aus dem Ordner ToOp, GPU frei (Notebook-Kernel beenden)
.venv/bin/python packages/dc_solver_pkg/src/toop_engine_dc_solver/eigene_nodebooks/run_n2_n3_split_modf.py            # alle Netze, 60 s Budget
.venv/bin/python packages/dc_solver_pkg/src/toop_engine_dc_solver/eigene_nodebooks/run_n2_n3_split_modf.py case14     # ein Netz
.venv/bin/python packages/dc_solver_pkg/src/toop_engine_dc_solver/eigene_nodebooks/run_n2_n3_split_modf.py --budget 120
```

Der Gesamtlauf mit 60 s Budget dauerte etwa 52 Minuten (der Modellbau der großen Netze braucht bis zu 2,5 Minuten je Netz).
Das Skript braucht `run_alle_netze.py` im selben Ordner und die Netzdateien in `Netzmodelle/`.
