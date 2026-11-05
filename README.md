# dengue-kriging-forecast

Code for the article *How recent incidence should enter small-area dengue forecasts: space–time kriging, areal models, and reporting delay* (Hernández-López, Wences, Solorio-Fernández, Herrera-Zúñiga, and Wang; submitted to *Acta Tropica*).

The code forecasts weekly confirmed dengue cases in 2,191 Mexican municipalities one to twelve weeks ahead. The methods are space–time Poisson kriging, regression kriging with a random-forest trend that sees recent incidence, and their ensemble with horizon-specific weights learned online. They are compared with NB-BYM2 (R-INLA) and hhh4 (`surveillance`) under a rolling-origin protocol: 104 forecast dates in 2022–2025 and 16 untouched dates in 2026. The scripts in `paper/` regenerate every number, table, and figure of the article from the saved runs; the scripts in `benchmark/` regenerate the runs themselves.

## Layout

```
benchmark/
  dengue_bench.py          forecasting engine: trends, kriging, calibration, scores, and statistical tests
  municipios_*.csv         municipal centroids, population discretization, and polygons (INEGI)
  runs/                    validation runs (development, 2026 test) and the learner sensitivity analysis
  comparadores/            NB-BYM2 and hhh4: input preparation (Python), fitting (R), and evaluation
  robustez/                perturbed-data scenarios and the reporting-delay completeness curves
paper/
  cifras_articulo.py       every number quoted in the text, written to cifras_rf.json
  tablas/                  Tables 5 and S1 (LaTeX)
  figuras/                 Figures 1–7, S1, and the graphical abstract
scripts/download_data.py   fetches the panel and the saved runs from Zenodo
DATA.md                    contents of the data deposit and meaning of the panel columns
```

Code comments are in Spanish. Internal method names differ from the names used in the paper (see the table at the end).

## Requirements

Python 3.12 or later with the packages in `requirements.txt` (the paper used Python 3.14.0):

```bash
pip install -r requirements.txt
```

The comparators also need R 4.6.1 with INLA 26.08.07, `surveillance` 1.26.1, and `Matrix`. R is not needed to reproduce the paper from the saved runs.

## Data

The weekly municipal panel and the saved runs are deposited at Zenodo (DOI to be added on publication); `DATA.md` lists their contents. Download and unpack them into the repository root:

```bash
python scripts/download_data.py --record <zenodo-record-id>
```

To keep the data elsewhere, set `DENGUE_BASE` to that folder before running any script. The code itself always runs from the repository.

## Reproducing the article from the saved runs

These commands take a few minutes on a laptop and need no R:

```bash
python paper/figuras/comparar_gbm_rf_cajas.py en      # Figure S1 and the equivalence tests it reports
DENGUE_TENDENCIA=rf python paper/cifras_articulo.py   # numbers in the text -> paper/cifras_rf.json
python paper/tablas/tabla_rf.py                       # Table S1 -> paper/tablas/tabla_rf.tex
python paper/tablas/tabla_robustez.py                 # Table 5 -> paper/tablas/tabla_robustez.tex
python paper/figuras/hacer_figuras.py                 # Figures 1-7, S1, and the graphical abstract -> paper/figuras/
```

Run `comparar_gbm_rf_cajas.py` first, because `cifras_articulo.py` reads the tests it writes. `hacer_figuras.py fig3` draws a single figure.

| Paper | File | Script |
|---|---|---|
| Fig. 1 | `fig1_contexto` | `hacer_figuras.py fig1` |
| Fig. 2 | `fig3_rangos` | `hacer_figuras.py fig3` |
| Fig. 3 | `fig2_horizonte` | `hacer_figuras.py fig2` |
| Fig. 4 | `fig4_costo` | `hacer_figuras.py fig4` |
| Fig. 5 | `fig5_prueba2026` | `hacer_figuras.py fig5` |
| Fig. 6 | `fig6_abanicos` | `hacer_figuras.py fig6` |
| Fig. 7 | `fig7_mapas_retraso` | `hacer_figuras.py fig7` |
| Graphical abstract | `resumen_grafico` | `hacer_figuras.py figGA` |
| Fig. S1 (supplementary material) | `figC_aprendiz` | `comparar_gbm_rf_cajas.py en` or `hacer_figuras.py figC` |
| Tables 3 and 4, text, supplementary text | `cifras_rf.json` | `cifras_articulo.py` |
| Table S1 (supplementary material) | `tabla_rf.tex` | `tablas/tabla_rf.py` |
| Table 5 | `tabla_robustez.tex` | `tablas/tabla_robustez.py` |

Tables 1 and 2 describe the data and the methods and have no script. On the saved runs, these commands reproduce the numbers and tables of the article exactly, and the figures pixel for pixel.

## Re-running the analyses

Every random component uses a fixed seed, so a re-run on the same software versions reproduces the saved runs; other versions of NumPy or scikit-learn can change the Monte Carlo draws slightly. Times are for a laptop using all its cores.

1. **Development run, 2022–2025** (about 2 h), written to `resultados_mejoras_rf/`:
   ```bash
   DENGUE_TENDENCIA=rf python benchmark/runs/run_mejoras.py
   ```
2. **Out-of-sample test, 2022–2026** (about 2 h), written to `resultados_prueba2026_rf/`; its 2022–2025 segment reproduces step 1 exactly:
   ```bash
   DENGUE_TENDENCIA=rf python benchmark/runs/run_prueba2026.py
   ```
3. **Comparators.** Fit NB-BYM2 and hhh4 in R and score them as described in `benchmark/comparadores/README.md` (40–60 min per model). This writes `resultados_comparadores/` and, with `DENGUE_ANIOS_EXTRA=2026`, `resultados_comparadores_2026/`. Then compare them with the random-forest run, after copying the comparator files `parteC_*` from `resultados_comparadores/` to `resultados_comparadores_rf/`:
   ```bash
   export DENGUE_MEJORAS=$PWD/resultados_mejoras_rf DENGUE_SALIDA=$PWD/resultados_comparadores_rf
   python benchmark/comparadores/comparar.py
   DENGUE_TENDENCIA=rf python benchmark/comparadores/costo_metodos.py   # about 45 min; run it alone
   python benchmark/comparadores/comparar_costo.py
   ```
   The log-scale WIS and the state-by-origin blocks of the comparators, used for the analyses without the year-end weeks, come from their saved forecasts, without R:
   ```bash
   python benchmark/comparadores/recalificar_comparadores.py
   ```
4. **Robustness** (about 2 h), written to `resultados_robustez_rf/`. The completeness curves in `resultados_robustez/` come from the dated DGE releases, which `estimar_completitud.py descargar FOLDER` downloads:
   ```bash
   python benchmark/robustez/estimar_completitud.py estimar FOLDER
   DENGUE_TENDENCIA=rf python benchmark/robustez/run_robustez.py
   ```
   NB-BYM2 and hhh4 under the reporting delay (Table 5) need R and a separate work folder, with origins every four weeks; their fits use the consolidated data and only the thinned counts at each origin change (about 3 h):
   ```bash
   export DENGUE_TRABAJO=/local/work_delay DENGUE_PASO=4
   python benchmark/comparadores/preparar_entradas.py --cada-bym2 8 --cada-hhh4 2
   python benchmark/comparadores/preparar_dlnm.py --cada 8
   python benchmark/robustez/retraso_comparadores.py preparar
   Rscript benchmark/comparadores/bym2_dlnm_inla.R "$DENGUE_TRABAJO" 8 200
   Rscript benchmark/comparadores/hhh4_surveillance.R "$DENGUE_TRABAJO" 1000
   python benchmark/robustez/retraso_comparadores.py evaluar
   ```
   For the delay corrected by the simple nowcast (visible cases divided by the completeness of their week), repeat the R step in a copy of the work folder that contains an empty file `solo_retraso`, after `retraso_comparadores.py preparar --nowcast`, and add `DENGUE_TRABAJO_NOWCAST=<that folder>` to the `evaluar` step. `run_robustez.py` runs the same scenario for the methods of the team.
5. **Learner sensitivity.** Gradient boosting replaces random forests in both trends:
   ```bash
   DENGUE_TENDENCIA=gbm python benchmark/runs/run_mejoras.py               # -> resultados_mejoras/
   DENGUE_RF=resultados_mejoras_rf python benchmark/runs/analizar_rf.py    # -> resultados_mejoras_rf/rf_*.csv
   python benchmark/runs/costo_rf.py                                        # -> resultados_rf/costo_rf_*.csv
   ```
6. Run the commands of the previous section.

## Method names

| Paper | Internal name |
|---|---|
| Persistence | `Persistencia` |
| RF (static trend) | `Tendencia GBM-Poisson` |
| Dynamic RF | `Tendencia GBM dinamica` |
| PK-ST | `PK-ET (Payares cap. 7)` |
| RK-ST | `RK-ET gaussiano (equipo)` |
| Dynamic RK-ST | `RK-ET dinamico (equipo + rezagos)` |
| ATA PK-ED | `PK-ET-ED GBM ATA (extension)` |
| Ensemble | `Ensamble PK-ET + RK-ET dinamico` |
| NB-BYM2 | `NB-BYM2 + casos + DLNM (INLA)` |
| hhh4 | `hhh4 (surveillance)` |

The memory variants add ` + memoria` to the name. "GBM" in the internal names of the trends is historical: the learner is the one set by `DENGUE_TENDENCIA` (random forests with `rf`, gradient boosting with `gbm`).

## License and citation

The code is released under the MIT License (`LICENSE`). The data deposit states its own terms at Zenodo; the case records, population, and climate data come from the Mexican Ministry of Health, CONAPO, and NASA POWER. If you use the code, please cite the article (`CITATION.cff`).
