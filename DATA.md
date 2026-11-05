# Data

The data are not stored in this repository. They are deposited at Zenodo (DOI: **to be added on publication**) as two zip archives and a manifest:

| File | Contents | Size (unzipped) |
|---|---|---|
| `dengue_panel.zip` | `Dengue_weekly_municipio_latest_unificado.csv`, the weekly municipal panel | 114 MB |
| `dengue_resultados.zip` | the saved runs (`resultados_*/`) read by the scripts in `paper/` | 592 MB |
| `MANIFEST.csv` | path, size, and SHA-256 of every file in the two archives | |

`python scripts/download_data.py --record <id>` downloads the archives, unpacks them into the data folder, and checks every file against the manifest. The data folder is the repository root unless the environment variable `DENGUE_BASE` points elsewhere; the scripts read the panel and the `resultados_*` folders from it. The three municipal tables (`benchmark/municipios_*.csv`) are small and ship with the code.

## Weekly municipal panel

One row per municipality and week, 2,191 municipalities, from week 49 of 2020 to week 32 of 2026.

| Column | Meaning | Source |
|---|---|---|
| `cvegeo` | Five-digit INEGI municipality code (state + municipality of residence) | DGE |
| `anio`, `semana` | Year and week of symptom onset (ISO week numbering of the symptom-onset date) | DGE |
| `casos_confirmados`, `casos_dengue` | Laboratory-confirmed cases (case status 2); the two columns are identical | DGE |
| `casos_probables`, `casos_descartados` | Probable (status 1) and discarded (status 3) notifications; not used by the models | DGE |
| `casos_hospitalizados`, `casos_hemorragicos`, `defunciones`, `casos_menores_15`, `casos_femeninos` | Counts among confirmed cases; not used by the models | DGE |
| `fecha_publicacion`, `source_zip`, `source_url` | Date, file name, and URL of the DGE open-data release from which the row was taken | DGE |
| `fila_sin_registros` | 1 when the release had no record for that municipality and week (counts set to zero) | derived |
| `casos_dengue_lag_1`, `casos_dengue_lag_4`, `casos_dengue_rolling_4` | Confirmed cases one and four weeks earlier, and their mean over the previous four weeks | derived |
| `poblacion_total` | Municipal population | CONAPO |
| `incidencia_100k` | Confirmed cases per 100,000 inhabitants | derived |
| `temperatura_media_c`, `precipitacion_mm`, `humedad_relativa_pct`, `dias_con_lluvia` | Weekly mean temperature, total precipitation, mean relative humidity, and number of rainy days | NASA POWER |
| `entidad_descripcion`, `municipio_descripcion` | State and municipality names | INEGI |

Sources: Dirección General de Epidemiología, open data on vector-borne diseases (gob.mx); Consejo Nacional de Población, municipal population reconstruction and projections 1990–2040; NASA POWER daily estimates at each municipality. The last weeks of each year are incomplete in the published files (see Section 2.1 of the paper); the panel keeps the counts as published.

## Saved runs

| Folder | Produced by | Contents |
|---|---|---|
| `resultados_mejoras_rf` | `benchmark/runs/run_mejoras.py` with `DENGUE_TENDENCIA=rf` | Development run, 2022–2025, the ten methods of the team with random-forest trends; `rf_*.csv` from `analizar_rf.py`; `parteC_bloques_entidad_origen.csv.gz`, scores by state and forecast origin (used for the log-scale WIS and the analyses without the year-end weeks) |
| `resultados_mejoras` | the same script with `DENGUE_TENDENCIA=gbm` | The same run with gradient-boosting trends (sensitivity analysis) |
| `resultados_prueba2026_rf` | `benchmark/runs/run_prueba2026.py` | 2022–2026 run for the out-of-sample test |
| `resultados_comparadores` | `benchmark/comparadores/` (R) | NB-BYM2 and hhh4 forecasts and scores, 2022–2025; `parteC_bloques_entidad_origen.csv.gz` from `recalificar_comparadores.py` |
| `resultados_comparadores_rf` | `comparar.py`, `costo_metodos.py`, `comparar_costo.py` with the random-forest run | Comparisons with the ensemble and computing cost |
| `resultados_comparadores_2026` | `benchmark/comparadores/` with `DENGUE_ANIOS_EXTRA=2026` | Comparators in the 2026 test |
| `resultados_robustez_rf` | `benchmark/robustez/run_robustez.py` and `retraso_comparadores.py` | Under-reporting, non-reporting, climate noise, and reporting delay with and without a simple nowcast; `robustez_comparadores_*.csv`, NB-BYM2 and hhh4 under the two delay scenarios |
| `resultados_robustez` | `benchmark/robustez/estimar_completitud.py` | Completeness curves of notification, national and by state |
| `resultados_rf` | `benchmark/runs/costo_rf.py` | Computing time of the four trends |

Each `parteC_*.csv` file has one row per method and year (`parteC_resultados`), per block of state-year or origin (`parteC_bloques`), or per forecast (`parteC_ejemplos`, `parteC_muestras`). Method names are internal: "Tendencia GBM-Poisson" and "Tendencia GBM dinamica" are the static and dynamic trends, whose learner is the one named by `DENGUE_TENDENCIA` (random forests in the `_rf` folders).
