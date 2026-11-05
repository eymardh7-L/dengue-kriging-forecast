"""Costo de computo por origen de los 12 metodos y su comparacion con las mismas pruebas no parametricas que
la precision: Friedman y Quade con bloques = los 104 origenes, Conover-Holm y letras de grupo
(comparacion_multiple de dengue_bench).

Entradas, en resultados_comparadores/:
  costo_componentes.csv   tiempos de cada paso de los 10 metodos del equipo (costo_metodos.py)
  parteC_diagnosticos.csv tiempos de ajuste y de muestreo o simulacion de NB-BYM2 y hhh4 por origen
Salidas, en resultados_comparadores/:
  costo_por_origen.csv    segundos por origen y metodo (entrenar y pronosticar los 12 horizontes)
  costo_resumen.csv       mediana y total por metodo, rango medio, letras y WIS nacional promedio
  costo_pruebas.csv       Friedman, W de Kendall y Quade

Uso: python comparar_costo.py
"""
import os

import numpy as np
import pandas as pd

import comun

db = comun.db
PK = ["vario_pk", "krig_pk"]
RKD = ["incidencia", "climatologia", "dinamica", "vario_din", "pred_din", "krig_din"]
RKD_M = ["incidencia", "memoria", "climatologia", "dinamica + memoria", "vario_din + memoria", "pred_din + memoria",
         "krig_din + memoria"]
# Pasos de costo_metodos.py que usa cada metodo (un paso compartido cuenta completo en cada metodo que lo usa)
COMPOSICION = {
    "Persistencia": ["persistencia"],
    "Tendencia GBM-Poisson": ["tendencia", "climatologia", "pred_tendencia"],
    "Tendencia GBM dinamica": ["incidencia", "climatologia", "dinamica", "pred_din"],
    "PK-ET (Payares cap. 7)": PK,
    "PK-ET-ED GBM ATA (extension)": ["tendencia", "climatologia", "ata", "pred_tendencia", "krig_ata"],
    "RK-ET gaussiano (equipo)": ["tendencia", "climatologia", "vario_rk", "pred_tendencia", "krig_rk"],
    "RK-ET dinamico (equipo + rezagos)": RKD,
    "RK-ET dinamico (equipo + rezagos) + memoria": RKD_M,
    "Ensamble PK-ET + RK-ET dinamico": PK + RKD + ["ensamble"],
    "Ensamble PK-ET + RK-ET dinamico + memoria": PK + RKD_M + ["ensamble"],
}


def costo_equipo(comp, cal):
    """Segundos por origen de los 10 metodos: cada paso anual se reparte entre los origenes de su anio, cada
    paso global entre todos los origenes, y los pasos por origen se suman sobre los horizontes."""
    n_anio = cal.groupby("anio")["T"].size()
    glob = comp[comp["anio"].isna()].groupby("componente")["segundos"].sum() / len(cal)
    anual = comp[comp["anio"].notna() & comp["origen"].isna()].groupby(["anio", "componente"])["segundos"].sum()
    anual = anual / n_anio.reindex(anual.index.get_level_values("anio")).to_numpy()
    por_origen = comp[comp["origen"].notna()].groupby(["origen", "componente"])["segundos"].sum()
    filas = []
    for anio, T in zip(cal["anio"], cal["T"]):
        for metodo, pasos in COMPOSICION.items():
            s = 0.0
            for p in pasos:
                s += glob.get(p, 0.0) + anual.get((anio, p), 0.0) + por_origen.get((T, p), 0.0)
            filas.append({"anio": anio, "origen": T, "metodo": metodo, "segundos": s})
    return pd.DataFrame(filas)


def costo_comparadores(cal):
    """Segundos por origen de los comparadores de R: ajuste + muestreo de la posterior + simulacion o pronostico.
    NB-BYM2 basico y hhh4 se reajustan en cada origen; el NB-BYM2 reforzado cada 8 semanas, y su ajuste y sus
    pronosticos (una fila por reajuste) se reparten entre los origenes que cubre."""
    d = pd.read_csv(os.path.join(comun.CARPETA_SALIDA, "parteC_diagnosticos.csv"))
    d["total"] = d["segundos_ajuste"] + d["segundos_muestreo"].fillna(0) + d["segundos_simulacion"].fillna(0)
    filas = []
    for metodo, g in d.groupby("metodo"):
        total = g.set_index("R")["total"]
        Rs = np.sort(total.index.to_numpy())
        R_de = pd.Series([Rs[Rs <= T].max() for T in cal["T"]], index=cal["T"].to_numpy())  # ultimo reajuste <= T
        n_de = R_de.map(R_de.value_counts())                                                # origenes por reajuste
        for anio, T in zip(cal["anio"], cal["T"]):
            filas.append({"anio": anio, "origen": T, "metodo": metodo, "segundos": total[R_de[T]] / n_de[T]})
    return pd.DataFrame(filas)


if __name__ == "__main__":
    semanal, cfg, ctx, anios, _ = comun.cargar()
    cal = comun.calendario(ctx, cfg, anios)
    comp = pd.read_csv(os.path.join(comun.CARPETA_SALIDA, "costo_componentes.csv"))
    costo = pd.concat([costo_equipo(comp, cal), costo_comparadores(cal)], ignore_index=True)
    costo.to_csv(os.path.join(comun.CARPETA_SALIDA, "costo_por_origen.csv"), index=False)

    M = costo.pivot(index="origen", columns="metodo", values="segundos")
    bym2 = comun.BYM2_DLNM if comun.BYM2_DLNM in M.columns else comun.BYM2   # el de la comparacion principal
    metodos = [m for m in db.METODOS_FINALES + [bym2, comun.HHH4] if m in M.columns]
    for m in M.columns.difference(metodos):
        print(f"{m} (fuera de la comparacion): mediana {M[m].median():.1f} s por origen, total {M[m].sum() / 3600:.2f} h")
    M = M[metodos].dropna()
    c = db.comparacion_multiple(M)
    r = pd.concat([pd.read_csv(os.path.join(comun.CARPETA_MEJORAS, "parteC_resultados.csv")),
                   pd.read_csv(os.path.join(comun.CARPETA_SALIDA, "parteC_resultados.csv"))], ignore_index=True)
    wis = r.groupby(["metodo", "h"])["wis"].mean().unstack().mean(axis=1)
    resumen = pd.DataFrame({"metodo": c["orden"],
                            "mediana_s_por_origen": [M[m].median() for m in c["orden"]],
                            "media_s_por_origen": [M[m].mean() for m in c["orden"]],
                            "total_h": [M[m].sum() / 3600 for m in c["orden"]],
                            "rango_medio": [c["friedman"]["rangos"][m] for m in c["orden"]],
                            "letras": [c["letras"][m] for m in c["orden"]],
                            "wis_nacional_12h": [wis[m] for m in c["orden"]]})
    resumen.to_csv(os.path.join(comun.CARPETA_SALIDA, "costo_resumen.csv"), index=False)
    pruebas = pd.DataFrame([{"n_origenes": len(M), "n_metodos": len(metodos), "chi2_friedman": c["friedman"]["chi2"],
                             "p_friedman": c["friedman"]["p_friedman"], "W_kendall": c["friedman"]["W_kendall"],
                             "F_quade": c["quade"]["F_quade"], "p_quade": c["quade"]["p_quade"]}])
    pruebas.to_csv(os.path.join(comun.CARPETA_SALIDA, "costo_pruebas.csv"), index=False)
    pd.set_option("display.width", 220)
    print(pruebas.to_string(index=False))
    print(resumen.round(4).to_string(index=False))
