# Pyxis receptors

Download the PDBQT files from the Pyxis Zenodo record and place them directly in the repository?s `receptors/` directory using the lowercase filenames below. To use another directory, set `PYXIS_RECEPTOR_DIR` to its absolute path before running Pyxis. If set, `PYXIS_EXTRA10_RECEPTOR_DIR` overrides that location for external targets.

| Set | Target | Receptor file | Active median docking score (kcal/mol) |
|---|---|---|---:|
| Benchmark | PARP1 | `parp1.pdbqt` | -10.00 |
| Benchmark | FA7 | `fa7.pdbqt` | -8.50 |
| Benchmark | 5HT1B | `5ht1b.pdbqt` | -8.7845 |
| Benchmark | BRAF | `braf.pdbqt` | -10.30 |
| Benchmark | JAK2 | `jak2.pdbqt` | -9.10 |
| Cross-family external | ESR1 | `esr1.pdbqt` | — |
| Cross-family external | PPARG | `pparg.pdbqt` | — |
| Cross-family external | BRD4 | `brd4.pdbqt` | — |
| Cross-family external | MDM2 | `mdm2.pdbqt` | — |
| Cross-family external | BACE1 | `bace1.pdbqt` | — |
| Cross-family external | HSD11B1 | `hsd11b1.pdbqt` | — |
| Cross-family external | HSP90A | `hsp90a.pdbqt` | — |
| Cross-family external | SERT | `sert.pdbqt` | — |
| Cross-family external | OPRM1 | `oprm1.pdbqt` | — |
| Cross-family external | CB1 | `cb1.pdbqt` | — |

External target medians are listed in `EXTRA10_ACTIVE_MEDIANS` in `pyxis/config.py`.
