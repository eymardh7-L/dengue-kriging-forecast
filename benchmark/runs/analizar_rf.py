"""Gradient boosting contra bosques aleatorios: compara resultados_rf/ (run_rf.py) con resultados_mejoras/.

Los metodos de la corrida con bosques aleatorios llevan " [RF]". Se comparan las dos tendencias (estatica y
dinamica) y los tres metodos que las usan (RK-ET, RK-ET dinamico y el ensamble), con las mismas pruebas que la
comparacion final:
  - WIS nacional por horizonte (promedio de los anios) y su cociente con la persistencia de resultados_mejoras/;
  - pares GBM contra RF: cambio del WIS nacional, estados-anio que gana el GBM y Wilcoxon de rangos signados
    sobre log(WIS) por bloque, con Holm sobre los pares x horizontes (y aparte sobre el promedio de los 12);
  - Friedman y Quade con Conover-Holm y letras entre las cuatro tendencias, con todos los horizontes, con 1-3
    y con 4-12 semanas, y en 1, 4, 8 y 12.
Salidas en resultados_rf/: rf_por_horizonte.csv, rf_pares.csv, rf_friedman.csv.

Uso: python analizar_rf.py
"""
import os
import sys

RAIZ = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))   # raiz del repositorio (codigo)
B = os.environ.get("DENGUE_BASE") or RAIZ   # datos: el panel y las carpetas resultados_* (DATA.md)
sys.path.insert(0, os.path.join(RAIZ, "benchmark"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import dengue_bench as db  # noqa: E402

# DENGUE_RF: corrida con bosques aleatorios (resultados_rf, o resultados_mejoras_rf para la corrida completa de la
# version del articulo con RF); las salidas se escriben en esa misma carpeta
RF = os.path.join(B, os.environ.get("DENGUE_RF", "resultados_rf"))
MEJ = os.path.join(B, "resultados_mejoras")
ENS = "Ensamble PK-ET + RK-ET dinamico"
PARES = [(m, f"{m} [RF]") for m in ("Tendencia GBM-Poisson", "Tendencia GBM dinamica", "RK-ET gaussiano (equipo)",
                                    "RK-ET dinamico (equipo + rezagos)", ENS)]
TENDENCIAS = ["Tendencia GBM-Poisson", "Tendencia GBM-Poisson [RF]", "Tendencia GBM dinamica",
              "Tendencia GBM dinamica [RF]"]


def cargar():
    leer = lambda c, n, **kw: pd.read_csv(os.path.join(c, n), **kw)
    con_rf = lambda t: t.assign(metodo=t["metodo"] + " [RF]")
    b_rf = leer(RF, "parteC_bloques.csv", dtype={"bloque": str})
    r_rf = leer(RF, "parteC_resultados.csv")
    # La persistencia no usa la tendencia: solo sirve de control de que las dos corridas ven lo mismo
    control = r_rf[r_rf["metodo"] == "Persistencia"].groupby("h")["wis"].mean()
    b = pd.concat([leer(MEJ, "parteC_bloques.csv", dtype={"bloque": str}),
                   con_rf(b_rf[b_rf["metodo"] != "Persistencia"])], ignore_index=True)
    r = pd.concat([leer(MEJ, "parteC_resultados.csv"), con_rf(r_rf[r_rf["metodo"] != "Persistencia"])],
                  ignore_index=True)
    return b, r, control


def pares(b, r):
    w = r.groupby(["metodo", "h"])["wis"].mean().unstack()
    filas = []
    for h in [*range(1, 13), "todos"]:
        hs = None if h == "todos" else [h]
        for g, f in PARES:
            M = db.tablas_comparacion(b, [g, f, "Persistencia"], horizontes=hs)["wis"][0][[g, f]]
            p = db.comparaciones_pareadas(M, control=g, bayes=False).iloc[0]
            wg = w.loc[g].mean() if h == "todos" else w.loc[g, h]
            wf = w.loc[f].mean() if h == "todos" else w.loc[f, h]
            filas.append({"gbm": g, "rf": f, "h": h, "wis_gbm": wg, "wis_rf": wf, "cambio_pct_rf_vs_gbm": 100 * (wf / wg - 1),
                          "bloques_gana_gbm": int(p["gana_a"]), "bloques_gana_rf": int(p["gana_b"]), "n_bloques": int(p["n_bloques"]),
                          "razon_mediana_rf_gbm": 1 / p["razon_mediana"], "p_wilcoxon": p["p_wilcoxon"]})
    out = pd.DataFrame(filas)
    por_h = out["h"] != "todos"
    out["p_wilcoxon_holm"] = np.nan
    out.loc[por_h, "p_wilcoxon_holm"] = db.holm(out.loc[por_h, "p_wilcoxon"].to_numpy())
    out.loc[~por_h, "p_wilcoxon_holm"] = db.holm(out.loc[~por_h, "p_wilcoxon"].to_numpy())
    return out


def friedman(b):
    filas = []
    for nombre, hs in [("todos", None), ("1-3", range(1, 4)), ("4-12", range(4, 13)),
                       *[(str(h), [h]) for h in (1, 4, 8, 12)]]:
        M = db.tablas_comparacion(b, TENDENCIAS + ["Persistencia"], horizontes=hs)["wis"][0][TENDENCIAS]
        c = db.comparacion_multiple(M)
        for m in TENDENCIAS:
            filas.append({"horizontes": nombre, "metodo": m, "rango": c["friedman"]["rangos"][m], "letras": c["letras"][m],
                          "chi2": c["friedman"]["chi2"], "p_friedman": c["friedman"]["p_friedman"],
                          "W_kendall": c["friedman"]["W_kendall"], "F_quade": c["quade"]["F_quade"],
                          "p_quade": c["quade"]["p_quade"], "n_bloques": len(M)})
    return pd.DataFrame(filas)


if __name__ == "__main__":
    b, r, control = cargar()
    w = r.groupby(["metodo", "h"])["wis"].mean().unstack()
    pers = w.loc["Persistencia"]
    print("control de la persistencia (RF / mejoras - 1, %):", (100 * (control / pers - 1)).round(3).abs().max())
    metodos = [m for par in PARES for m in par]
    ph = w.loc[metodos].stack().rename("wis").reset_index()
    ph["wis_rel_persistencia"] = ph["wis"] / ph["h"].map(pers)
    ph.to_csv(os.path.join(RF, "rf_por_horizonte.csv"), index=False)
    pa, fr = pares(b, r), friedman(b)
    pa.to_csv(os.path.join(RF, "rf_pares.csv"), index=False)
    fr.to_csv(os.path.join(RF, "rf_friedman.csv"), index=False)
    pd.set_option("display.width", 230)
    rel = ph.pivot(index="metodo", columns="h", values="wis_rel_persistencia").loc[metodos]
    print(rel.assign(media=rel.mean(axis=1)).round(3).iloc[:, [0, 3, 7, 11, 12]].to_string())
    print(pa[pa["h"].isin([1, 4, 8, 12, "todos"])].round(4).to_string(index=False))
    print(fr.round(4).to_string(index=False))
