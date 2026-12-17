# LODF gegen Split MODF: Ergebnisse

Notebook: [lodf_vs_modf.ipynb](./lodf_vs_modf.ipynb). Beide Verfahren rechnen mit **einem einzelnen Slack** auf der GPU
(Tesla T4, JAX, float64). Ausführlicher Bericht: [lodf_vs_modf_erkenntnisse.md](./lodf_vs_modf_erkenntnisse.md).

## 1. Kernaussagen

1. **Wo die LODF definiert ist (Ausfall teilt das Netz nicht), rechnen LODF und Split MODF dasselbe.**
   Größte Abweichung in allen Netzen: höchstens **2,3e-11 MW** (Rundungsrauschen).
2. **Teilt ein Ausfall das Netz, ist die LODF nicht definiert** (Nenner = 0, in allen geprüften Fällen `LODF definiert = 0`).
   Split MODF rechnet dort weiter, auf der Insel mit dem Slack-Bus.
3. **Split MODF ist auf der GPU deutlich langsamer als LODF**: etwa 9- bis 80-mal bei N-1, der Faktor steigt mit der Netzgröße.
4. Die GPU-Erkennung der Netzteilung stimmt mit networkx überein (Stichprobe von 200 Fällen: **0 Abweichungen** in jedem Lauf).
5. Gegen einen echten pypowsybl-DC-Lastfluss nach dem Ausfall stimmt Split MODF ebenfalls überein (siehe Abschnitt 4).
6. Ein Rechenfehler in LODF oder Split MODF wurde nicht gefunden. Am Solver-Code wurde nichts geändert.

## 2. N-1 in verschiedenen Netzen

Alle Einzelausfälle, ein Slack. "Teilend" = Ausfall zerlegt das Netz (Brücke).

| Netz | Zweige | Fälle | nicht teilend | teilend | größte Abweichung (nicht teilend) | GPU LODF | GPU Split MODF | Faktor |
|---|---|---|---|---|---|---|---|---|
| `case14` | 20 | 20 | 19 | 1 | 1e-14 MW | 0,001 s | 0,001 s | 0,9 |
| `case118` (.m) | 186 | 186 | 177 | 9 | 7,1e-14 MW | 0,001 s | 0,004 s | 6,2 |
| CGMES-ZIP (Firmennetz) | 1 377 | 1 377 | 1 035 | 342 | 4,6e-12 MW | 0,002 s | 0,04 s | 19,2 |
| `case1888rte` | 2 531 | 2 531 | 1 567 | 964 | 2,7e-12 MW | 0,037 s | 0,329 s | 8,9 |
| `case2869pegase` | 4 582 | 4 582 | 3 804 | 778 | alle `LODF == Split MODF` (unter 1e-6 MW) | 0,021 s | 0,75 s | 36 |
| `case6468rte` (.m) | 9 000 | 9 000 | 6 509 | 2 491 | 1,3e-11 MW | 0,068 s | 4,9 s | 72 |
| `case8387pegase` (.m) | 14 561 | 14 561 | 12 969 | 1 592 | 2,3e-11 MW | 0,246 s | 19,7 s | 80 |
| `case9241pegase` | 16 049 | 16 049 | 14 384 | 1 665 | 1,3e-12 MW | 0,32 s | 22,7 s | 71 |

Hinweise:

- Die Zeiten sind reine GPU-Rechenzeiten ohne JIT-Kompilierung. Block- und Kernelbelegung der GPU waren nicht immer gleich,
  die Faktoren sind Richtwerte.
- `case1888rte`: 0,037 s / 0,329 s stammen aus deinem Kernel-Lauf. Mein Skriptlauf mit `BLOCK_SIZE` 1024 ergab 0,005 s / 0,16 s.
- `case8387pegase` ist dein eigener Notebook-Lauf (Zellenausgabe). Mein Lauf: 0,275 s / 16,5 s.
- Bei teilenden Ausfällen zeigt die Spalte "größte Abweichung roh" hohe Werte oder `inf`. Das sind die ungeprüften LODF-Werte
  (Division durch null), keine echte Abweichung. Die Aussage liefert nur die Zeile "nicht teilend".
- Die Flüsse ändern sich durch die Ausfälle real um bis zu 980 MW (CGMES-Netz). Die Übereinstimmung ist kein Nullvergleich.

## 3. N-2 in `case1888rte`

| | Wert |
|---|---|
| Ausfallmengen | 3 204 246 |
| nicht teilend / teilend | 1 227 788 / 1 976 458 |
| LODF definiert bei Teilung | 0 |
| GPU LODF / Split MODF | 5,9 s / 255 s (`BLOCK_SIZE` 4096), 6,9 s / 252 s (`BLOCK_SIZE` 32000) |
| Gesamtdauer | 4 min 40 s |

- Zusätzlich `case57`, N-2: 3 103 nicht teilende Fälle stimmen überein, 137 teilende haben keine definierte LODF.
- Größere Blöcke machen es nicht schneller. Ab etwa 4 096 Fällen pro Block ist die GPU ausgelastet.
- Für N-2 bei Netzen ab einigen tausend Zweigen wächst die Fallzahl quadratisch (bei 2 531 Zweigen 3,2 Mio.).
  Bei `case6468rte` und größer ist N-2 nicht mehr sinnvoll.

## 4. Split MODF gegen echten pypowsybl-Lauf (CGMES-Netz)

40 zufällige Einzelausfälle (Leitungen und Zweiwicklungstrafos, die das Netz nicht teilen). Zweig in pypowsybl wirklich geöffnet,
DC mit einem Slack-Bus gerechnet, alle 1 377 Zweigflüsse verglichen.

| Ausfalltyp | Fälle | größte Abweichung |
|---|---|---|
| Leitung | 36 | 7,3e-10 MW |
| Zweiwicklungstrafo | 2 | 2,1e-12 MW |
| Phasenschieber | 2 | 8,0e-11 MW |

- **0 von 40 Fällen über 1e-6 MW.**
- Voraussetzung für eine gültige Referenz: Der Zweig muss in pypowsybl wirklich offen sein. Bei diesem Netz mit Schaltern
  reichte `connected1/2 = False` nur in 9 von 40 Fällen. In 3 Fällen war `disconnect(...)` nötig, in 28 Fällen musste der Zweig
  entfernt werden. Außerdem muss der Slack-Bus fest vorgegeben werden, sonst wählt pypowsybl nach dem Öffnen teils einen anderen.
- Frühere Messungen mit Abweichungen bis 289 MW waren ein Fehler im Referenztest (Zweig nicht geöffnet), nicht in Split MODF.

## 5. Woher die Rechenzeit kommt

Pro 2 048 Fälle (`case1888rte`, N-2): Insel-Suche 61 ms, Split MODF komplett 367 ms, LODF 11 ms, SVD der 2x2-Matrizen 13 ms.

- Hauptursache: Pro Fall ändert sich der Einspeisungsvektor (Einspeisungen abgetrennter Inseln entfallen). Dadurch wird pro Fall eine
  dichte Matrixmultiplikation `delta_p @ ptdf[monitored].T` gerechnet.
- Die T4 schafft in float64 nur etwa 0,1 TFLOPS. Dieselbe Multiplikation: 179 ms in float64 gegen 8 ms in float32.
- Senken ließe sich die Zeit nur mit float32 (Genauigkeit sinkt auf etwa 1e-4 MW), einer GPU mit besserer float64-Leistung oder
  weniger Fällen.

## 6. Netzformate und Netze

- `NETZ` akzeptiert alles, was `pn.load` liest (xiidm, CGMES-ZIP, `.mat`, UCTE ...). **MATPOWER-Dateien (`.m`)** wandelt das Notebook selbst
  um. `Inf`-Grenzen (z. B. in `case8387pegase.m`) werden dabei durch ±1e9 ersetzt.
- Im Notebook-Code durchgelaufen sind `.xiidm`, CGMES-ZIP, `.mat` und `.m`. UCTE und PSS/E habe ich nicht getestet.
- Größere Netze: MATPOWER-Sammlung (`https://github.com/MATPOWER/matpower/tree/master/data`, z. B. `case13659pegase.m`,
  `case_ACTIVSg10k.m`) und PGLib-OPF (`https://github.com/power-grid-lib/pglib-opf`). `case13659pegase` wurde geladen
  (13 659 Busse, DC konvergiert), aber nicht im Notebook gerechnet.
- Das CGMES-Netz musste für das Notebook angepasst werden (Dreiwicklungstrafos mit abgeschalteter Wicklung zusammengefasst,
  276 Selbstschleifen entfernt, nur die Hauptinsel von 4 Inseln, unbelastete Wicklungen mit Ersatz-Suszeptanz, Dangling Lines in der
  Suszeptanz-Schätzung mitgestört). Details im Bericht.

## 7. Grenzen

- Nur Ausfälle ohne Netzteilung sind zwischen LODF und Split MODF vergleichbar.
- Der Vergleich gegen pypowsybl lief nur an 40 Fällen und nur für das CGMES-Netz. Brücken, Mehrfachausfälle und Ausfälle von
  Dreiwicklungs-Wicklungen sind nicht gegen pypowsybl geprüft.
- Nur ein einzelner Slack. Verteilter Slack wird nicht betrachtet.
- Die Zellen wurden überwiegend als Skript getestet, mit Ausnahme der Läufe in deinem Kernel (`case1888rte`, `case8387pegase`).
- Die PDF `lodf_vs_modf_erkenntnisse.pdf` ist veraltet (enthält noch die falschen Abweichungen zu pypowsybl).
