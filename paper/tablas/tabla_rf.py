"""Tabla del articulo con bosques aleatorios contra gradient boosting (tabla_rf.tex), version del articulo con RF:
compara la corrida completa con RF (resultados_mejoras_rf/, con rf_pares.csv de analizar_rf.py con
DENGUE_RF=resultados_mejoras_rf) con la de GBM (resultados_mejoras/). WIS relativo a la persistencia con cada
algoritmo (promedio de los 12 horizontes), cambio del WIS nacional con GBM (positivo: GBM peor), estados-anio en que
gana el RF, Wilcoxon-Holm y, para las dos tendencias, la mediana de segundos por fecha de corte medida en una misma
sesion (resultados_rf/costo_rf_resumen.csv, costo_rf.py)."""
import os

import pandas as pd

RAIZ = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))   # raiz del repositorio (codigo)
B = os.environ.get("DENGUE_BASE") or RAIZ   # datos: el panel y las carpetas resultados_* (DATA.md)
AQUI = os.path.dirname(os.path.abspath(__file__))
RF = os.path.join(B, "resultados_mejoras_rf")
NOMBRES = {"Tendencia GBM-Poisson": "Static trend", "Tendencia GBM dinamica": "Dynamic trend",
           "RK-ET gaussiano (equipo)": "RK-ST", "RK-ET dinamico (equipo + rezagos)": "Dynamic RK-ST",
           "Ensamble PK-ET + RK-ET dinamico": "Ensemble"}
pares = pd.read_csv(os.path.join(RF, "rf_pares.csv"))
pares = pares[pares["h"] == "todos"].set_index("gbm")
rel = pd.read_csv(os.path.join(RF, "rf_por_horizonte.csv")).groupby("metodo")["wis_rel_persistencia"].mean()
costo = pd.read_csv(os.path.join(B, "resultados_rf", "costo_rf_resumen.csv")).set_index("metodo")["mediana_s_por_origen"]
texto_p = lambda p: "$<0.001$" if p < 0.001 else f"{p:.3f}" if p < 0.01 else f"{p:.2f}"

lineas = [r"\begin{tabular}{@{}lrrrrrrr@{}}", r"\toprule",
          r" & \multicolumn{2}{c}{Rel.\ WIS} & & & & \multicolumn{2}{c}{Cost (s)} \\",
          r"\cmidrule(lr){2-3}\cmidrule(lr){7-8}",
          r"Method & RF & GBM & Change (\%) & RF better & $p$ & RF & GBM \\", r"\midrule"]
for g, nombre in NOMBRES.items():
    f = pares.loc[g]
    cambio = 100 * (f["wis_gbm"] / f["wis_rf"] - 1)
    c_r, c_g = (f"{costo[g + ' [RF]']:.2f}", f"{costo[g]:.2f}") if g in costo.index else ("--", "--")
    lineas.append(f"{nombre} & {rel[g + ' [RF]']:.2f} & {rel[g]:.2f} & ${cambio:+.1f}$ & "
                  f"{int(f['bloques_gana_rf'])} & {texto_p(f['p_wilcoxon_holm'])} & {c_r} & {c_g} \\\\")
lineas += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(AQUI, "tabla_rf.tex"), "w", encoding="utf-8").write("\n".join(lineas) + "\n")
print("\n".join(lineas))
