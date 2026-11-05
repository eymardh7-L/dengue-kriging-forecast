"""Tabla de robustez del articulo (tabla_robustez.tex) a partir de resultados_robustez/robustez_resumen.csv:
cambio porcentual del WIS frente a la corrida sin perturbar, por escenario, metodo y horizonte, con asterisco
cuando la prueba de Wilcoxon por pares (origenes como bloques) es significativa tras el ajuste de Holm entre
metodos. Tambien imprime el WIS relativo a la persistencia bajo cada escenario, para el texto.
NB-BYM2 y hhh4 entran solo en el escenario de retraso (robustez_comparadores_resumen.csv, de
benchmark/robustez/retraso_comparadores.py); en los demas escenarios sus celdas quedan con una raya."""
import os

import numpy as np
import pandas as pd

RAIZ = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))   # raiz del repositorio (codigo)
B = os.environ.get("DENGUE_BASE") or RAIZ   # datos: el panel y las carpetas resultados_* (DATA.md)
AQUI = os.path.dirname(os.path.abspath(__file__))
# Version con bosques aleatorios (la de gradient boosting lee resultados_robustez/, en articulo_acta_tropica_gbm/)
r = pd.read_csv(os.path.join(B, "resultados_robustez_rf", "robustez_resumen.csv"))
NOMBRES = {"Persistencia": "Persistence", "PK-ET (Payares cap. 7)": "PK-ST", "RK-ET gaussiano (equipo)": "RK-ST",
           "RK-ET dinamico (equipo + rezagos)": "Dynamic RK-ST", "Ensamble PK-ET + RK-ET dinamico": "Ensemble",
           "Tendencia GBM-Poisson": "RF", "Tendencia GBM dinamica": "Dynamic RF",
           "PK-ET-ED GBM ATA (extension)": "ATA PK-ED"}
ORDEN = ["Persistence", "PK-ST", "Dynamic RK-ST", "Ensemble", "RF", "Dynamic RF", "RK-ST", "ATA PK-ED", "NB-BYM2", "hhh4"]
COMPARADORES = {"NB-BYM2 + casos + DLNM (INLA)": "NB-BYM2", "hhh4 (surveillance)": "hhh4"}
ESCENARIOS = [("retraso de notificacion", "Reporting delay"), ("15 % sin reportar", "15\\% non-reporting"),
              ("clima con ruido", "Climate noise"), ("subregistro 30 %", "30\\% under-reporting"),
              ("retraso con nowcast", "Delay with nowcast")]
# Bloques de la tabla, en este orden
TABLA = [ESCENARIOS[0], ESCENARIOS[4], ESCENARIOS[1]]
H = [1, 4, 8, 12]
r = r[r["metodo"].isin(NOMBRES)].copy()
r["metodo"] = r["metodo"].map(NOMBRES)
ruta_c = os.path.join(B, "resultados_robustez_rf", "robustez_comparadores_resumen.csv")
if os.path.exists(ruta_c):
    rc = pd.read_csv(ruta_c)
    rc["metodo"] = rc["metodo"].map(COMPARADORES)
    pers = r[r["metodo"] == "Persistence"].set_index(["escenario", "h"])["wis"]
    rc["wis_relativo"] = rc["wis"] / pers.reindex(pd.MultiIndex.from_frame(rc[["escenario", "h"]])).to_numpy()
    r = pd.concat([r, rc], ignore_index=True)


def holm(p):
    p = np.asarray(p, float)
    k = int(np.isfinite(p).sum())
    orden = np.argsort(np.where(np.isfinite(p), p, np.inf))
    adj, corr = np.full(len(p), np.nan), 0.0
    for i, idx in enumerate(orden[:k]):
        corr = max(corr, (k - i) * p[idx])
        adj[idx] = min(corr, 1.0)
    return adj


r["p_holm"] = np.nan
for (esc, h), d in r[r["escenario"] != "base"].groupby(["escenario", "h"]):
    r.loc[d.index, "p_holm"] = holm(d["p_wilcoxon"])

lineas = [r"\begin{tabular}{@{}l" + "r" * (len(H) * len(TABLA)) + "@{}}", r"\toprule"]
cab = " & ".join(r"\multicolumn{4}{c}{" + t + "}" for _, t in TABLA)
reglas = "".join(r"\cmidrule(lr){%d-%d}" % (2 + 4 * k, 5 + 4 * k) for k in range(len(TABLA)))
lineas += ["Method & " + cab + r" \\", reglas,
           " & " + " & ".join(" & ".join(f"$h={h}$" for h in H) for _ in TABLA) + r" \\", r"\midrule"]
for m in ORDEN:
    if m == "NB-BYM2":                 # comparadores aparte
        lineas.append(r"\midrule")
    celdas = []
    for esc, _ in TABLA:
        for h in H:
            f = r[(r["escenario"] == esc) & (r["metodo"] == m) & (r["h"] == h)]
            if f.empty:                    # comparadores fuera de los escenarios de retraso
                celdas.append("--")
                continue
            c, p = float(f["cambio_pct"].iloc[0]), float(f["p_holm"].iloc[0])
            celdas.append(f"{c:+.1f}" + (r"$^{*}$" if np.isfinite(p) and p < 0.05 else ""))
    lineas.append(m + " & " + " & ".join(celdas) + r" \\")
lineas += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(AQUI, "tabla_robustez.tex"), "w", encoding="utf-8").write("\n".join(lineas) + "\n")
print("\n".join(lineas))

pd.set_option("display.width", 250)
print("\n== subregistro 30 %: cambio % (rango entre metodos y horizontes)")
s = r[r["escenario"] == "subregistro 30 %"]
print(s.groupby("h")["cambio_pct"].agg(["min", "max"]).round(1).to_string())
print("\n== WIS relativo a la persistencia por escenario")
print(r.pivot_table(index="metodo", columns=["escenario", "h"], values="wis_relativo").reindex(ORDEN).round(2).to_string())
print("\n== WIS absoluto por escenario")
print(r.pivot_table(index="metodo", columns=["escenario", "h"], values="wis").reindex(ORDEN).round(3).to_string())
print("\n== fraccion de origenes en que el escenario es peor (retraso)")
print(r[r["escenario"] == "retraso de notificacion"].pivot_table(index="metodo", columns="h", values="frac_origenes_peor").reindex(ORDEN).round(2).to_string())
