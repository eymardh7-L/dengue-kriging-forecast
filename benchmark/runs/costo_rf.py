"""Costo de computo por origen de las tendencias con gradient boosting y con bosques aleatorios.

Cronometra en la misma maquina y en la misma sesion los pasos de las cuatro tendencias (GBM, RF, GBM dinamico y
RF dinamico) con el calendario del motor, como comparadores/costo_metodos.py: entrenamiento anual, incidencia
reciente (global), climatologia (anual) y prediccion por origen y horizonte. El costo de un origen se reparte
con comparar_costo.costo_equipo. Despues compara los cuatro costos con Friedman y Quade (bloques = los 104
origenes), Conover-Holm y letras. Hay que correrlo sin otro proceso pesado: run_rf.py ocupa todos los nucleos.

Salidas en resultados_rf/: costo_rf_componentes.csv, costo_rf_por_origen.csv, costo_rf_resumen.csv.
Uso: python costo_rf.py
"""
import os
import sys
import time
import warnings

RAIZ = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))   # raiz del repositorio (codigo)
B = os.environ.get("DENGUE_BASE") or RAIZ   # datos: el panel y las carpetas resultados_* (DATA.md)
sys.path[:0] = [os.path.join(RAIZ, "benchmark"), os.path.join(RAIZ, "benchmark", "comparadores")]
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import comparar_costo  # noqa: E402
import comun  # noqa: E402
from costo_metodos import Cronometro  # noqa: E402

db = comun.db
warnings.simplefilter("ignore")
RF = os.path.join(B, "resultados_rf")
COMPOSICION = {
    "Tendencia GBM-Poisson": ["tendencia gbm", "climatologia", "pred_tendencia gbm"],
    "Tendencia GBM-Poisson [RF]": ["tendencia rf", "climatologia", "pred_tendencia rf"],
    "Tendencia GBM dinamica": ["incidencia", "climatologia", "dinamica gbm", "pred_din gbm"],
    "Tendencia GBM dinamica [RF]": ["incidencia", "climatologia", "dinamica rf", "pred_din rf"],
}

if __name__ == "__main__":
    t_ini = time.time()
    semanal, _, ctx, _, _ = comun.cargar()
    cfgs = {}
    for modelo in ("gbm", "rf"):
        cfgs[modelo] = db.Config()
        cfgs[modelo].verbose = False
        cfgs[modelo].modelo_tendencia = modelo
    cfg = cfgs["gbm"]
    anios = [a for a in cfg.anios if a - 1 in set(semanal["anio"]) and db._anio_previo_completo(ctx["d"], a)]
    d = ctx["d"]
    cr = Cronometro()
    inc = cr.medir("incidencia", None, None, db.incidencia_reciente, ctx)
    for anio in anios:
        g_ini = int(d.loc[d["anio"] == anio, "g"].min())
        g_fin = int(d.loc[d["anio"] == anio, "g"].max())
        hist = (d["g"] < g_ini).to_numpy()
        clim = cr.medir("climatologia", anio, None, db._climatologia, ctx, g_ini - 1)
        mods, dins = {}, {}
        for modelo, c in cfgs.items():
            mods[modelo] = cr.medir(f"tendencia {modelo}", anio, None, db._modelo_tendencia, ctx, hist, c)
            dins[modelo] = cr.medir(f"dinamica {modelo}", anio, None, db._modelo_dinamico, ctx, inc, clim, g_ini - 1, c)
        print(f"{anio}: tendencias entrenadas ({time.time() - t_ini:.0f} s)", flush=True)
        for T in range(g_ini - 1, g_fin, cfg.paso_origen):
            for h in cfg.horizontes:
                g = T + h
                if g > g_fin:
                    break
                for modelo in cfgs:
                    cr.medir(f"pred_tendencia {modelo}", anio, T,
                             lambda: db._predecir_tendencia(mods[modelo], db._covs_objetivo(ctx, clim, T, g)))
                    cr.medir(f"pred_din {modelo}", anio, T,
                             lambda: db._predecir_tendencia(dins[modelo], db._rasgos_dinamicos(ctx, inc, clim, T, g)))
        print(f"{anio}: pronosticos listos ({time.time() - t_ini:.0f} s)", flush=True)
    comp = pd.DataFrame(cr.filas)
    os.makedirs(RF, exist_ok=True)
    comp.to_csv(os.path.join(RF, "costo_rf_componentes.csv"), index=False)

    cal = comun.calendario(ctx, cfg, anios)
    comparar_costo.COMPOSICION = COMPOSICION
    costo = comparar_costo.costo_equipo(comp, cal)
    costo.to_csv(os.path.join(RF, "costo_rf_por_origen.csv"), index=False)
    M = costo.pivot(index="origen", columns="metodo", values="segundos")[list(COMPOSICION)]
    c = db.comparacion_multiple(M)
    resumen = pd.DataFrame({"metodo": c["orden"],
                            "mediana_s_por_origen": [M[m].median() for m in c["orden"]],
                            "total_min": [M[m].sum() / 60 for m in c["orden"]],
                            "rango_medio": [c["friedman"]["rangos"][m] for m in c["orden"]],
                            "letras": [c["letras"][m] for m in c["orden"]],
                            "chi2_friedman": c["friedman"]["chi2"], "p_friedman": c["friedman"]["p_friedman"],
                            "W_kendall": c["friedman"]["W_kendall"], "F_quade": c["quade"]["F_quade"],
                            "p_quade": c["quade"]["p_quade"], "n_origenes": len(M)})
    resumen.to_csv(os.path.join(RF, "costo_rf_resumen.csv"), index=False)
    pd.set_option("display.width", 220)
    print(comp.groupby("componente")["segundos"].sum().round(1).to_string())
    print(resumen.round(4).to_string(index=False))
    print(f"listo ({time.time() - t_ini:.0f} s)")
