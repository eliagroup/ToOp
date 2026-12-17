# LODF gegen Split MODF: Vorgehen und Ergebnisse

Stand: 10.12.2026. Notebook: [lodf_vs_modf.ipynb](./lodf_vs_modf.ipynb). Vorbild: [modef_test_2.ipynb](./modef_test_2.ipynb).

Alle Zahlen stammen aus Läufen auf der Tesla T4 (16 GB, JAX, float64). Die Zellen des Notebooks habe ich überwiegend
als Skript ausgeführt (aus dem Notebook-JSON zusammengesetzt), nicht im Notebook-Kernel. Die Läufe aus deinem
Kernel (N-1, N-2, Rechenzeiten) habe ich aus den gespeicherten Zellenausgaben gelesen.

## Inhalt

1. [Aufgabe und Ergebnis in Kürze](#1-aufgabe-und-ergebnis-in-kürze)
2. [Was ich gebaut habe](#2-was-ich-gebaut-habe)
3. [Warum die LODF bei Netzteilung nicht definiert ist](#3-warum-die-lodf-bei-netzteilung-nicht-definiert-ist)
4. [Ergebnisse im Testnetz case1888rte](#4-ergebnisse-im-testnetz-case1888rte)
5. [Woher die Rechenzeit kommt](#5-woher-die-rechenzeit-kommt)
6. [BLOCK_SIZE](#6-block_size)
7. [Umbau für N-2](#7-umbau-für-n-2)
8. [CGMES-Netz: Probleme und Lösungen](#8-cgmes-netz-probleme-und-lösungen)
9. [Die letzte Untersuchung: Split MODF gegen pypowsybl](#9-die-letzte-untersuchung-split-modf-gegen-pypowsybl)
10. [Offene Punkte](#10-offene-punkte)
11. [Bedienung des Notebooks](#11-bedienung-des-notebooks)
12. [Dateien](#12-dateien)

---

## 1. Aufgabe und Ergebnis in Kürze

**Aufgabe:** In `modef_test_2.ipynb` wird `compute_split_modf_main_grid` gegen pypowsybl geprüft. Im neuen Notebook
wird der pypowsybl-Teil durch LODF ersetzt. Beide Verfahren sollen auf der Grafikkarte rechnen.

**Ergebnisse:**

- Wo die LODF definiert ist (Ausfall teilt das Netz nicht), rechnen LODF und Split MODF **dasselbe**.
  Größte Abweichung: **4,6e-12 MW** (reines Rundungsrauschen).
- Wo ein Ausfall das Netz teilt, ist die LODF **nicht definiert** (Nenner = 0). Nur Split MODF liefert dort ein Ergebnis
  (für die Insel mit dem Slack-Bus).
- Split MODF braucht auf der GPU länger als LODF: etwa 9- bis 32-mal bei N-1 und etwa 36- bis 43-mal bei N-2.
- Die Rechenzeit entsteht fast vollständig in Split MODF (dichte Matrixmultiplikation in float64).
- Ein Rechenfehler in LODF oder Split MODF wurde nicht gefunden.
- Das Notebook läuft jetzt auch mit dem CGMES-Netz `20260302T0030Z_CGMES_001.zip`.
- **Split MODF stimmt im CGMES-Netz auch mit einem echten pypowsybl-DC-Lauf nach dem Ausfall überein** (40 Fälle,
  größte Abweichung 7,3e-10 MW, siehe Abschnitt 9). Frühere Abweichungen kamen von einem Fehler in meinem Referenztest
  (Zweig war in pypowsybl nicht wirklich geöffnet).

---

## 2. Was ich gebaut habe

Das Notebook hat 7 Zellen:

| Zelle | Inhalt |
|---|---|
| 1 | Imports, Anzeige der JAX-Geräte (Warnung, wenn nicht GPU) |
| 2 | Konfiguration (`NETZ`, `MAX_AUSFAELLE`, `INSELN_UEBERSPRINGEN`, `MAX_KOMBINATIONEN`, `BLOCK_SIZE`, `TOL`, `STICHPROBE_NETWORKX`, `AUSFALL_ANSEHEN`) |
| 3 | Hilfsfunktionen für das Netzmodell (PTDF, Basisflüsse, Suszeptanzen) aus dem intakten Netz mit pypowsybl |
| 4 | Die beiden GPU-Verfahren, Kennzahlen je Block, Vergleichsfunktion |
| 5 | Vergleich ausführen, Zusammenfassung, Rechenzeit, networkx-Stichprobe |
| 6 | Details: teilende Ausfälle und die größten Abweichungen bei nicht teilenden Ausfällen |
| 7 | Tabelle Zweig für Zweig für eine Ausfallmenge (vor Ausfall, Split MODF, LODF, Differenz) |

**pypowsybl** liefert nur noch das intakte Netz (PTDF, Basisflüsse, Einspeisungen). Es wird kein getrenntes Netz mehr
gerechnet.

**LODF (sequentiell, GPU):** Nutzt `calc_lodf` aus `toop_engine_dc_solver.jax.lodf`. Ausfälle einer Menge werden
nacheinander eingerechnet. Nach jedem Zweig:

- Fluss: `flow_neu = flow + lodf * flow[b]`
- PTDF: `ptdf_neu = ptdf + lodf * ptdf[b]`

Kürzere Ausfallmengen sind mit `-1` aufgefüllt (kein Ausfall). Bei einem Nenner von 0 ist `lodf_defined = False`.

**Split MODF (GPU):** `compute_split_modf_main_grid` blockweise. Zweige außerhalb der Slack-Insel sind `NaN`.

**Kennzahlen je Ausfallmenge** (statt aller Flüsse im RAM):

| Spalte | Bedeutung |
|---|---|
| `splits_grid` | ein echter Bus ist vom Slack-Bus nicht mehr erreichbar (Netz geteilt), auf der GPU bestimmt |
| `lodf_defined` | alle LODF-Nenner der Menge sind gültig |
| `split_sees_island` | Split MODF behält nicht alle Zweige |
| `n_kept_branches` | Zahl der behaltenen Zweige |
| `max_diff_mw` | größte Flussabweichung auf der behaltenen Insel; die LODF-Werte werden roh genommen, `NaN` zählt als unendlich |
| `flow_ok` | LODF definiert und Abweichung unter `TOL` |
| `discarded_imbalance_mw` | Bilanz der abgetrennten Inseln, die Split MODF verwirft |
| `rank_loss` | numerischer Rangverlust der MODF-Nennermatrix |

**Reine GPU-Rechenzeit** wird je Verfahren getrennt gemessen, nach einem Aufwärmlauf ohne JIT-Kompilierung.

---

## 3. Warum die LODF bei Netzteilung nicht definiert ist

```
LODF(a,b) = (PTDF(a,von_b) - PTDF(a,nach_b)) / (1 - (PTDF(b,von_b) - PTDF(b,nach_b)))
```

- Ist Zweig b **keine Brücke**, gibt es Parallelwege. Der Wert `PTDF(b,von) - PTDF(b,nach)` ist kleiner als 1, der Nenner
  positiv.
- Ist b eine **Brücke**, geht die gesamte Leistung über b. Der Wert ist 1, der **Nenner wird 0**. Numerisch entstehen
  `NaN` oder `inf`.
- Physikalisch: Der abgetrennte Teil hat keinen Weg mehr zum Slack. Die LODF-Annahme (Umverteilung auf andere Zweige)
  gilt nicht mehr. Split MODF verwirft die Bilanz der abgetrennten Insel (`discarded_imbalance_mw`).

**Begriff "non-bridging branches":** alle Zweige, die keine Brücke sind. In Zelle 5 entspricht das der Zeile
`Netz wird geteilt = False`. Für die Aufgabe "N-1 als LODF gegen Split MODF, nur nicht-brückende Zweige":
`MAX_AUSFAELLE = 1`, Zelle 5 laufen lassen und diese Zeile ablesen. Die Brücken werden mitgerechnet und in der Zeile
`True` ausgewiesen. Einen eigenen Schalter "nur Nicht-Brücken" gibt es nicht, weil er bei N-1 kaum Zeit spart.

**Hinweis zur Spalte "größte Abweichung roh":** Bei Netzteilung zeigt sie hohe Werte oder `inf`. Das ist keine Abweichung
zweier gültiger Ergebnisse, sondern die ungeprüften LODF-Zahlen (Division durch null).

---

## 4. Ergebnisse im Testnetz case1888rte

Netz: 2531 Zweige, 1888 Busse, Slack-Bus Index 1583. Eine einzige elektrische Insel.

| Lauf | Ausfallmengen | ohne Netzteilung | mit Netzteilung | LODF definiert (mit Netzteilung) |
|---|---|---|---|---|
| N-1 | 2 531 | 1 567 | 964 | 0 |
| N-2 | 3 204 246 | 1 227 788 | 1 976 458 | 0 |

- Ohne Netzteilung stimmen LODF und Split MODF überein: größte Abweichung bei N-1 **2,66e-12 MW**.
- Mit Netzteilung ist die LODF nirgends definiert. Split MODF erkennt die Insel (`split_sees_island = True`).
- `rank_loss`: bis 1 bei N-1, bis 2 bei N-2 (nur bei Netzteilung).
- Zusätzlich `case57`, N-2: 3 103 Fälle ohne Netzteilung stimmen überein, 137 mit Netzteilung haben keine definierte LODF.
- `case14`: 20 Zweige, 1 Brücke (`BRANCH_14`); bei N-2 stimmen alle nicht teilenden Fälle auf etwa 1e-13 MW überein.

**Reine GPU-Rechenzeit:**

| Lauf | LODF | Split MODF | Faktor |
|---|---|---|---|
| N-1, 2 531 Fälle (dein Kernel, erste Fassung) | 0,037 s | 0,329 s | 8,9 |
| N-1, 2 531 Fälle (mein Skriptlauf, `BLOCK_SIZE` 1024) | 0,005 s | 0,160 s | 31,8 |
| N-2, 3,2 Mio. Fälle, `BLOCK_SIZE` 4096 (mein Lauf) | 5,9 s | 255 s | 43 |
| N-2, 3,2 Mio. Fälle, `BLOCK_SIZE` 32000 (dein Lauf) | 6,9 s | 252 s | 36,5 |

Der N-2-Lauf dauerte insgesamt 4 min 40 s (mein Lauf mit `BLOCK_SIZE` 4096).

---

## 5. Woher die Rechenzeit kommt

Gemessen pro 2 048 Ausfallmengen (case1888rte, N-2). Die GPU war durch deinen Notebook-Kernel mitbelegt, die absoluten
Zeiten sind also etwas zu hoch. Die Anteile stimmen.

| Teil | Zeit |
|---|---|
| Insel-Suche (Erreichbarkeit vom Slack-Bus, 14 Runden Label-Propagation) | 61 ms |
| Split MODF ab fertiger Maske (Matrix, SVD, Flüsse) | 308 ms |
| Split MODF komplett | 367 ms |
| LODF | 11 ms |
| SVD der 2x2-Matrizen allein | 13 ms |

Kosten laut XLA (pro Fall, `BLOCK_SIZE` 1024, 2 Ausfälle): Erreichbarkeit 0,06 MFLOP, Split MODF komplett 0,14 MFLOP,
LODF 19,2 MFLOP. Die XLA-Zahlen erfassen die große Matrixmultiplikation vermutlich nicht vollständig und erklären die
Zeitunterschiede nicht allein.

**Ursachen:**

1. **Dichte Matrixmultiplikation pro Fall.** Split MODF wirft die Einspeisungen abgetrennter Inseln weg. Dadurch hat jeder
   Fall einen anderen Einspeisungsvektor, und `delta_p @ ptdf[branches_monitored].T` wird pro Fall gerechnet
   (1888 x 2531, rund 10 MFLOP). Die LODF braucht nur wenige PTDF-Spalten.
2. **float64 auf der T4.** Die Karte schafft in doppelter Genauigkeit nur etwa 0,1 TFLOPS. Dieselbe Multiplikation
   (2048 x 1888 mal 1888 x 2531): 179 ms in float64 gegen 8 ms in float32 (2,54 TFLOPS).
3. **Insel-Suche:** etwa 17 % der Split-MODF-Zeit.
4. **SVD der kleinen Matrizen:** etwa 4 %.

**Was die Zeit senken würde (nicht umgesetzt):** float32 (Abweichungen steigen von etwa 1e-12 auf etwa 1e-4 MW), eine GPU mit
besserer float64-Leistung, weniger Fälle (`INSELN_UEBERSPRINGEN = True`, kleineres `MAX_AUSFAELLE`).

---

## 6. BLOCK_SIZE

- **Speicher** wächst linear. Gemessen bei `BLOCK_SIZE` 8192 (N-2): **1,5 GiB Spitze** für LODF, Split MODF und Kennzahlen,
  also etwa 0,19 MB pro Ausfallmenge (case1888rte). Berechneter Bedarf aus dem kompilierten Programm bei k=2:
  LODF 0,15 GB und Split MODF 0,95 GB bei 8192; bei k=3: 0,31 GB und 1,39 GB.
- Der Notebook-Kernel hat nur etwa **12 GB**, weil JAX beim Start rund 75 % der 16 GB reserviert (`nvidia-smi` zeigt
  deshalb dauerhaft 12 GB).
- **Fehler in deinem Lauf:** `BLOCK_SIZE = 819200` (zwei Nullen zu viel) führte zu
  `RESOURCE_EXHAUSTED: Out of memory while trying to allocate 12389974016 bytes`.
- **Praktische Obergrenze:** 8 192 bis 32 768. Hochgerechnet liegt die theoretische Grenze bei etwa 65 000. Bei 16384 brach
  mein Test wegen zu wenig freiem Speicher ab (Kernel belegte 12 GB), eine exakte Obergrenze habe ich nicht gemessen.
- **Geschwindigkeit:** Ab etwa 4 096 ist die GPU ausgelastet. Der Lauf mit 32 000 war nicht schneller als der mit 4 096
  (252 s gegen 255 s).

---

## 7. Umbau für N-2

**Problem der ersten Fassung bei `MAX_AUSFAELLE = 2` (3,2 Mio. Fälle):**

- Die Inselzählung mit networkx lief pro Ausfallmenge auf der CPU: 4,2 ms, zusammen rund **3,7 Stunden**.
- Die Flüsse beider Verfahren für alle Fälle im RAM: etwa **121 GiB** (der Rechner hat 27 GiB).

**Lösung:**

- Netzteilung auf der GPU über `main_grid_reachable_masks_parallel` (ein echter Bus ist vom Slack-Bus nicht erreichbar).
- Pro Block nur Kennzahlen behalten (`_block_metrics` auf der GPU).
- Stichprobe mit networkx als Kontrolle (`STICHPROBE_NETWORKX`, Standard 200): in allen Läufen **0 Abweichungen** bei der
  Netzteilung.
- `INSELN_UEBERSPRINGEN = True` rechnet vorab nur die Erreichbarkeit und danach nur die nicht teilenden Ausfallmengen (die teilenden werden übersprungen).
- Fortschrittsanzeige `Block x/y`, Zweig-IDs nur für die angezeigten Zeilen (`with_labels`).

Das Notebook im Kernel (dein Lauf) zeigte für N-2 `Block 101/101`, LODF 6,9 s, Split MODF 252 s.

---

## 8. CGMES-Netz: Probleme und Lösungen

CGMES-ZIPs können direkt als `NETZ` eingetragen werden (`pn.load` liest sie). Getestet:

| Datei | Ergebnis |
|---|---|
| `packages/importer_pkg/tests/files/CGMES_Full.zip` | lief sofort: 17 Zweige, 12 Busse, 13 Fälle ohne Netzteilung, 4 mit; Stichprobe 0 Abweichungen |
| `Netzmodelle/20260302T0030Z_CGMES_001.zip` | brach zunächst ab, läuft nach den Änderungen unten |

**Netz `20260302T0030Z_CGMES_001.zip`:** 1026 Leitungen, 72 Zweiwicklungstrafos, 209 Dreiwicklungstrafos, 576 Busse,
27 Dangling Lines, 147 Shunts, 1640 Generatoren, 2186 Lasten, 14 Phasenschieber.

### 8.1 Dreiwicklungstrafos mit abgeschalteter Wicklung

- 9 von 209 Dreiwicklungstrafos haben mindestens eine abgeschaltete Wicklung. Geprüft habe ich davon 8: 6 komplett
  abgeschaltet (keine Bus-ID), 2 mit genau einer abgeschalteten Wicklung (`244c7a97…`, `329e8246…`, Wicklung 3 aus).
  Der neunte Trafo wurde nicht näher untersucht.
- Ursprünglicher Fehler: `ValueError: Ein 3W-Trafo mit abgeschalteter Wicklung wird nicht unterstützt.`
- Ich habe die Trafos **nicht weggelassen**, weil das Ziel das Fehlersuchen ist und Sonderfälle dazugehören.
- **Lösung:** Bei zwei aktiven Wicklungen werden sie zu **einem** Zweig zusammengefasst (ID `<trafo>__legs<a><b>`, Fluss der
  ersten aktiven Wicklung). Trafos mit höchstens einer aktiven Wicklung kommen nicht ins Modell (sie übertragen nichts).

### 8.2 Selbstschleifen

- 276 Leitungen haben beide Enden am selben Bus der Bus-Ansicht (kein Fluss, pypowsybl liefert `NaN`).
- **Lösung:** Aus dem Modell entfernt (`bus1_id != bus2_id`).

### 8.3 Mehrere elektrische Inseln im intakten Netz

- Das Netz hat **4 Inseln**: 557, 17, 1 und 1 Bus (Hauptinsel 0 mit dem Slack-Bus). Im Testnetz case1888rte gibt es nur eine.
- **Lösung:** Das Modell enthält nur die Hauptinsel. Die 19 Busse der anderen drei Inseln fehlen im Vergleich.
- Das Modell hat 755 Busse (557 echte Busse der Hauptinsel plus Sternpunkte der Dreiwicklungstrafos) und 1377 Zweige.
- Zusätzlich: Fehlt ein Basisfluss (`NaN`), bricht das Notebook jetzt mit einer klaren Meldung ab.

### 8.4 Wicklungen ohne Flussänderung

- 152 Wicklungen von Dreiwicklungstrafos zeigten in den Störungsläufen keine Flussänderung (etwa 1e-14 MW). Die
  Suszeptanz war nicht bestimmbar (Schätzwerte um 1e19).
- **Lösung:** Je Trafo werden nur aktive Wicklungen geschätzt (Flussenergie über 1e-12). Die übrigen bekommen den Median der
  Suszeptanzen der gewöhnlichen Zweige. Der Sternpunktwinkel wird aus den aktiven Wicklungen bestimmt.

### 8.5 Dangling Lines in der Störung (zuletzt ergänzt)

- Sechs Zweige hatten die Suszeptanz `b = 751,058` (der Median-Ersatzwert), obwohl sie bis zu 731 MW führen.
- Ursache: Die Schätzung variierte nur Generatoren und Lasten. Diese Zweige reagieren nur auf die 27 **Dangling Lines**
  (zusammen Summe |p0| etwa 7989 MW, 26 mit p0 ungleich 0). Mit allen Dangling Lines x0,5 änderten sich ihre Flüsse um bis zu 366 MW.
- **Lösung:** Die Störungsläufe variieren jetzt auch `p0` der Dangling Lines.
- Danach liegen die Suszeptanzen bei etwa 10 000 bis 48 000, und alle 2W-Phasenschieber im Modell haben keinen Versatz mehr.
- Auf die Modellfehler und die Abweichungen in Abschnitt 9 hatte das keinen messbaren Einfluss (radiale Zuleitungen).

### 8.6 Ergebnis (N-1, 1377 Zweige)

| Fälle | Anzahl | LODF definiert | Ergebnis |
|---|---|---|---|
| ohne Netzteilung | 1 035 | alle | LODF = Split MODF, größte Abweichung 4,56e-12 MW |
| mit Netzteilung | 342 | keiner | Split MODF erkennt die Insel |

- Der Vergleich ist nicht trivial: Die Flüsse ändern sich durch die Ausfälle um bis zu **980 MW**.
- 911 von 1035 nicht teilenden Fällen haben eine Abweichung ungleich 0 (alle unter 5e-12 MW).
- GPU-Zeit: LODF 0,002 s, Split MODF 0,04 s. Networkx-Stichprobe: 0 Abweichungen.
- Der Lauf mit den Dangling-Line-Störungen wurde nicht erneut als vollständiger Notebooklauf wiederholt. Die
  LODF-gegen-Split-MODF-Aussage gilt für den Stand vor dieser letzten Ergänzung. Es spricht nichts dagegen, dass sie
  weiter gilt (beide Verfahren nutzen dasselbe Modell), ich habe es aber nicht neu gemessen.

---

## 9. Die letzte Untersuchung: Split MODF gegen pypowsybl

Frage: Kommt beim Vergleich von Split MODF mit pypowsybl ein Unterschied in den Lastflüssen heraus?

### 9.1 Modell gegen pypowsybl im Normalzustand

`PTDF @ Einspeisung - Basisfluss` im CGMES-Netz:

- Maximum **139,7 MW**, 707 von 1377 Zweigen über 1e-3 MW, größter Basisfluss 980,8 MW.
- Im Testnetz case1888rte habe ich diesen Wert nicht gemessen.

**Reaktion des Modells auf Änderungen:** Ich habe 3-mal die Einspeisungen zufällig um ±30 % verändert (Generatoren und Lasten)
und pypowsybl neu rechnen lassen. Die PTDF sagt die Flussänderung auf **1e-11 MW** voraus (Änderungen bis 221 MW).
Suszeptanzen und Topologie sind also richtig. Der Fehler ist ein **fester Versatz** im Basisfall.

### 9.2 Ursache des Versatzes: zwei Phasenschieber (bestätigt)

- Das Netz hat 14 Phasenschieber. 12 stehen bei Winkel 0° (keine Wirkung), 2 sind **Dreiwicklungstrafos** (`0a145420…`,
  `4dde91af…`) mit **−7,43°**. Alle 14 haben `regulating = False`, Modus `CURRENT_LIMITER`.
- Ein Winkelversatz `s` an Zweig k wirkt als `r = e_k - H·(e_von - e_nach)` mal `b·s` (H = PTDF). Mit diesem Ansatz erklären die
  6 Zweige der beiden Trafos den Versatz vollständig: Fehler **1,8e-10 MW**, 0 Zweige über 1e-3 MW.
- **Korrektur einer früheren Aussage:** Ein erster Test mit falschem Vorzeichen (`+` statt `-`) ergab fälschlich, die
  Phasenschieber erklärten den Versatz nicht. Dieser Test war ungültig. Auch die anschließende "gierige" Suche nach
  einzelnen Zweigen mit dem falschen Vorzeichen war wertlos.
- Für den Vergleich LODF gegen Split MODF spielt der Versatz keine Rolle. Beide nutzen denselben Basisfluss, und die
  LODF-Aktualisierung ist für konstante Verschiebungen exakt.

### 9.3 Vergleich nach dem Ausfall mit echtem pypowsybl-Lauf

Beide Seiten rechnen mit **einem einzelnen Slack** (`distributed_slack = False`).

**Vorgehen:** 40 zufällige Einzelausfälle (Leitungen und Zweiwicklungstrafos, die das Netz nicht teilen, Zufallsstart 1).
Zweig in pypowsybl wirklich öffnen, DC (ALL_CONNECTED, ein Slack) rechnen, Flüsse aller 1377 Modellzweige mit Split MODF
vergleichen (ausgefallener Zweig = 0).

**Ergebnis mit korrektem Öffnen und festem Slack-Bus:**

| Ausfalltyp | Fälle | größte Abweichung zu pypowsybl |
|---|---|---|
| Leitung | 36 | 7,3e-10 MW |
| Zweiwicklungstrafo, kein Phasenschieber | 2 | 2,1e-12 MW |
| Phasenschieber | 2 | 8,0e-11 MW |

- **0 von 40 Fällen über 1e-6 MW.** Median 8,0e-11 MW.
- Darunter 22 Fälle mit einem Basisfluss über 1 MW auf dem ausgefallenen Zweig (bis 132 MW). Dort ist die Abweichung höchstens 7,3e-10 MW.
- Split MODF und pypowsybl rechnen im CGMES-Netz bei Ausfällen, die das Netz nicht teilen, dasselbe.

**Warum meine ersten Messungen falsch waren (Fehler im Referenztest, nicht in Split MODF):**

1. **Zweig war nicht wirklich geöffnet.** Im CGMES-Netz mit Schaltern setzt `update_lines(..., connected1=False, connected2=False)`
   die Anschlüsse in pypowsybl oft still nicht um. Nach dem Befehl stand `connected1/2 = True`, und der Zweig führte seinen vollen
   Fluss weiter (zum Beispiel 331,9 MW). Ich hatte den Fluss des Zweigs nur von Hand auf 0 gesetzt. Dadurch war die
   Einspeisungsbilanz an den zwei Endbussen um etwa den Vorfluss verletzt. Das war das Muster in jedem Fall mit Abweichung.
   `modef_test_2` prüft das und geht dann stufenweise vor. Das habe ich nachgeholt:
   1. `update_*(connected1=False, connected2=False)`
   2. wenn noch verbunden: `disconnect(id, operate_disconnectors=True, operate_fictitious=True)`
   3. wenn noch verbunden: `remove_elements([id])`

   Von den 40 Fällen reichte bei 9 der erste Schritt, bei 3 der zweite, bei **28 musste der Zweig entfernt werden**.
2. **Slack-Bus.** Ohne festen Slack wählt pypowsybl nach dem Öffnen teils einen anderen Bus (Standard: meistvermaschter Bus).
   Das war die Ursache der zwei Leitungsfälle mit etwa 75 MW in der ersten Messreihe. Mit festem Slack
   (`slackBusSelectionMode = NAME`, Spannungsebene des Referenzbusses) sind sie weg.

**Frühere (ungültige) Zwischenergebnisse, nur zur Nachvollziehbarkeit:** 21 von 40 Fällen über 1e-6 MW (drei große bis 289 MW)
ohne festen Slack; 19 von 40 mit festem Slack, aber unvollständig geöffneten Zweigen (Phasenschieber bis 289 MW,
Leitungen bis 1,25 MW). Diese Werte sind nicht als Befund zu lesen.

**Einschränkungen:**

- Nur 40 Fälle, davon 2 Phasenschieber und 2 Zweiwicklungstrafos.
- Nur Ausfälle, die das Netz nicht teilen. Brücken (Netzteilung) und Mehrfachausfälle habe ich nicht gegen pypowsybl geprüft.
- Zweige, die zu Dreiwicklungstrafos gehören, wurden nicht als Ausfall getestet (es wurden nur Leitungen und Zweiwicklungstrafos
  geöffnet). Ihre Flüsse sind aber Teil der verglichenen 1377 Zweige.
- Beim Testnetz case1888rte stimmte der Vergleich mit pypowsybl laut den früheren Notizen (`erkenntnisse_split_modf.txt`)
  auf unter 1e-9 MW.

---

## 10. Offene Punkte

1. **Mehr Absicherung gegen pypowsybl:** Der Vergleich Split MODF gegen pypowsybl lief nur an 40 Fällen. Sinnvoll wären
   alle nicht teilenden Einzelausfälle, Ausfälle von Dreiwicklungstrafo-Wicklungen und Mehrfachausfälle. Dafür muss das Öffnen
   wie in Abschnitt 9.3 (drei Stufen) umgesetzt werden, sonst ist die Referenz ungültig.
2. **Referenz prüfen, bevor man vergleicht:** Nach dem Öffnen eines Zweigs in pypowsybl immer kontrollieren, dass er
   wirklich offen ist. Das gilt für alle Netze mit Schaltern (CGMES).
3. Das Modell enthält nicht alles aus dem Originalnetz: 3 weitere Inseln (19 Busse), 276 Selbstschleifen, 6 komplett
   abgeschaltete Dreiwicklungstrafos und eventuell der nicht geprüfte neunte Trafo fehlen.
4. **Verteilter Slack:** Split MODF rechnet mit einem Slack. Der Produktiv-Runner nutzt verteilten Slack; Abweichungen zu pypowsybl
   sind dort laut früheren Notizen erwartbar. Das wird hier nicht geprüft.
5. Das Notebook wurde als Skript aus seinen Zellen getestet. **Ein vollständiger Lauf im Notebook-Kernel nach den
   letzten Änderungen steht aus.** Kernel vorher neu starten, damit der GPU-Speicher frei ist.
6. Die PDF [lodf_vs_modf_erkenntnisse.pdf](./lodf_vs_modf_erkenntnisse.pdf) ist noch nicht aktualisiert. Sie enthält noch den
   Hinweis, die Phasenschieber-Erklärung sei "nicht bestätigt" (ist inzwischen bestätigt), und sie kennt Abschnitt 8.5 und
   Abschnitt 9.3 nicht.

---

## 11. Bedienung des Notebooks

Einstellungen in Zelle 2:

| Einstellung | Bedeutung |
|---|---|
| `NETZ` | Pfad zu xiidm, uct oder CGMES-ZIP, oder eine pypowsybl-Testnetzfunktion (`pn.create_ieee14`) |
| `MAX_AUSFAELLE` | 1 = N-1, 2 = N-2. Bei 2 531 Zweigen sind das 2 531 beziehungsweise 3,2 Mio. Fälle |
| `INSELN_UEBERSPRINGEN` | `True`: Ausfälle, die das Netz teilen, werden übersprungen. `False`: alle werden gerechnet |
| `MAX_KOMBINATIONEN` | Schutz gegen zu große Läufe |
| `BLOCK_SIZE` | Fälle pro GPU-Block, empfohlen 8 192 bis 32 768 |
| `TOL` | Toleranz in MW für `flow_ok` |
| `STICHPROBE_NETWORKX` | Zahl der mit networkx nachgezählten Ausfallmengen (0 = keine) |
| `AUSFALL_ANSEHEN` | Zweig-IDs für die Tabelle in Zelle 7 (`None` = eine teilende Ausfallmenge) |

Aktuell stehen in deiner Zelle 2: `NETZ` = CGMES-ZIP, `MAX_AUSFAELLE = 1`, `BLOCK_SIZE = 9000`
(Stand der letzten gelesenen Fassung).

**Netzformate:** `NETZ` akzeptiert alles, was `pn.load` liest (xiidm, CGMES-ZIP, `.mat`, UCTE und weitere). **MATPOWER-Dateien (`.m`)**
wandelt das Notebook selbst nach `.mat` um (Funktion `_matpower_m_to_mat` in Zelle 3, nutzt `matpowercaseframes` und `scipy`).
Getestet im Notebook-Code: `case118.m` (186 Zweige, größte Abweichung 7,1e-14 MW) und `case6468rte.m` (9 000 Zweige,
6 509 ohne und 2 491 mit Netzteilung, größte Abweichung 1,3e-11 MW, GPU-Zeit LODF 0,07 s und Split MODF 4,9 s).

**Netze mit Einschränkungen:** Netze mit Knoten-Topologie scheitern mit "Ein Zweig hängt an einem Bus, der in
`get_buses()` fehlt". Netze mit mehr als einer Insel werden auf die Slack-Insel beschränkt.

---

## 12. Dateien

| Datei | Inhalt |
|---|---|
| `eigene_nodebooks/lodf_vs_modf.ipynb` | das Notebook (neu, noch nicht in git) |
| `eigene_nodebooks/lodf_vs_modf_erkenntnisse.pdf` | PDF-Zusammenfassung (Stand vor Abschnitt 9, durch `.gitignore` `*.pdf` nicht in git) |
| `eigene_nodebooks/lodf_vs_modf_erkenntnisse.md` | diese Datei |
| `eigene_nodebooks/modef_test_2.ipynb` | Vorbild, unverändert |

Temporäre Skripte und Backups unter `/tmp` habe ich gelöscht. An anderen Dateien im Repository habe ich nichts geändert
(`modf_test_3.ipynb` war schon vorher geändert).
