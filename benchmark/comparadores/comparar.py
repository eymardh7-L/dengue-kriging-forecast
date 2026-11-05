"""Comparacion final de 12 metodos: los 10 de METODOS_FINALES (resultados_mejoras) mas NB-BYM2 y hhh4
(surveillance) (resultados_comparadores), con las mismas pruebas que la comparacion final del notebook
(tablas_comparacion y comparacion_multiple de dengue_bench) y, ademas, por horizonte. El NB-BYM2 de la
comparacion principal es el reforzado (casos recientes y DLNM, bym2_dlnm_inla.R) si ya esta evaluado; el
basico (bym2_inla.R) queda como sensibilidad.

Escribe en resultados_comparadores/:
  comparacion12_pruebas.csv          Friedman, Quade y W de Kendall por metrica (promedio de los 12 horizontes)
  comparacion12_letras.csv           rango medio y letras de grupo (Conover-Holm y Quade) por metrica
  comparacion12_wis_por_horizonte.csv WIS nacional, WIS relativo a la persistencia, rango y letras por horizonte
  comparadores_vs_ensamble.csv       distancia de BYM2 y hhh4 al ensamble PK-ET + RK-ET dinamico, con pruebas
  sensibilidad_predictiva_nativa.csv los mismos contrastes con la predictiva nativa de los comparadores
  sensibilidad_bym2_basico.csv       la distancia al ensamble con el NB-BYM2 basico en lugar del reforzado
  bym2_reforzado_vs_basico.csv       reforzado contra basico por horizonte (Wilcoxon por estado-anio)
  tablas_comparacion12.md            las tablas anteriores en markdown

Uso: python comparar.py
"""
import os

import numpy as np
import pandas as pd

import comun

db = comun.db
ENS = "Ensamble PK-ET + RK-ET dinamico"
BASE = "Persistencia"
CORTO = {"Persistencia": "Persistencia", "Tendencia GBM-Poisson": "Solo ML (GBM)",
         "Tendencia GBM dinamica": "Solo ML dinámico", "PK-ET (Payares cap. 7)": "PK-ET",
         "PK-ET-ED GBM ATA (extension)": "PK-ET-ED ATA", "RK-ET gaussiano (equipo)": "RK-ET",
         "RK-ET dinamico (equipo + rezagos)": "RK-ET dinámico",
         "RK-ET dinamico (equipo + rezagos) + memoria": "RK-ET dinámico + memoria",
         ENS: "Ensamble", "Ensamble PK-ET + RK-ET dinamico + memoria": "Ensamble + memoria",
         comun.BYM2: "NB-BYM2 básico", comun.HHH4: "hhh4", comun.BYM2_DLNM: "NB-BYM2 reforzado"}


def cargar_bloques():
    leer = lambda c, n: pd.read_csv(os.path.join(c, n), dtype={"bloque": str})
    b = pd.concat([leer(comun.CARPETA_MEJORAS, "parteC_bloques.csv"),
                   leer(comun.CARPETA_SALIDA, "parteC_bloques.csv")], ignore_index=True)
    r = pd.concat([pd.read_csv(os.path.join(comun.CARPETA_MEJORAS, "parteC_resultados.csv")),
                   pd.read_csv(os.path.join(comun.CARPETA_SALIDA, "parteC_resultados.csv"))], ignore_index=True)
    return b, r


def por_horizonte(b, r, metodos):
    """Por horizonte: WIS nacional (promedio de los anios, como la figura de mejoras del notebook), su
    cociente con la persistencia, el WIS relativo por pares (wis_relativo) en los estados-anio con
    casos, Friedman y Quade, y el rango medio y las letras de Conover-Holm de cada metodo."""
    w = r[r["metodo"].isin(metodos)].groupby(["metodo", "h"])["wis"].mean().unstack()
    filas, pruebas = [], []
    for h in sorted(b["h"].unique()):
        M = db.tablas_comparacion(b, metodos, horizontes=[h])["wis"][0]
        c = db.comparacion_multiple(M)
        rel = db.wis_relativo(M, BASE)
        pruebas.append({"h": h, "n_bloques": len(M), "chi2_friedman": c["friedman"]["chi2"],
                        "p_friedman": c["friedman"]["p_friedman"], "W_kendall": c["friedman"]["W_kendall"],
                        "F_quade": c["quade"]["F_quade"], "p_quade": c["quade"]["p_quade"]})
        for m in metodos:
            filas.append({"metodo": m, "h": h, "wis_nacional": w.loc[m, h], "wis_rel_persistencia": w.loc[m, h] / w.loc[BASE, h],
                          "wis_relativo_pares": rel[m], "rango_medio": c["friedman"]["rangos"][m],
                          "letras": c["letras"][m], "letras_quade": c["letras_quade"][m]})
    return pd.DataFrame(filas), pd.DataFrame(pruebas)


def contra_ensamble(b, r, metodos, rivales):
    """Distancia de cada rival al ensamble por horizonte y en el promedio de los 12: cambio del WIS
    nacional, estados-anio que gana el ensamble, Wilcoxon de rangos signados sobre log(WIS) por bloque
    con Holm sobre todos los pares rival-horizonte, y el valor p de Conover-Holm de la comparacion de
    los 12 metodos en ese horizonte."""
    w = r.groupby(["metodo", "h"])["wis"].mean().unstack()
    filas = []
    for h in [*sorted(b["h"].unique()), "todos"]:
        hs = None if h == "todos" else [h]
        M = db.tablas_comparacion(b, metodos, horizontes=hs)["wis"][0]
        P = db.comparacion_multiple(M)["p_pares"]
        par = db.comparaciones_pareadas(M[[ENS] + rivales], control=ENS, bayes=False)
        for _, p in par.iterrows():
            m = p["metodo_b"]
            wm = w.loc[m].mean() if h == "todos" else w.loc[m, h]
            we = w.loc[ENS].mean() if h == "todos" else w.loc[ENS, h]
            filas.append({"rival": m, "h": h, "wis_rival": wm, "wis_ensamble": we,
                          "cambio_pct_vs_ensamble": 100 * (wm / we - 1), "razon_mediana_bloques": 1 / p["razon_mediana"],
                          "bloques_gana_ensamble": int(p["gana_a"]), "n_bloques": int(p["n_bloques"]),
                          "p_wilcoxon": p["p_wilcoxon"], "p_conover_holm": P.loc[ENS, m]})
    out = pd.DataFrame(filas)
    por_h = out["h"] != "todos"
    out["p_wilcoxon_holm"] = np.nan
    out.loc[por_h, "p_wilcoxon_holm"] = db.holm(out.loc[por_h, "p_wilcoxon"].to_numpy())
    out.loc[~por_h, "p_wilcoxon_holm"] = db.holm(out.loc[~por_h, "p_wilcoxon"].to_numpy())
    return out


def tabla_md(df, flotantes="{:.3f}"):
    cab = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join(["---"] * len(df.columns)) + "|"
    fmt = lambda v: flotantes.format(v) if isinstance(v, (float, np.floating)) else str(v)
    return "\n".join([cab, sep] + ["| " + " | ".join(fmt(v) for v in fila) + " |" for fila in df.itertuples(index=False)])


def texto_p(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


if __name__ == "__main__":
    b, r = cargar_bloques()
    presentes = set(b["metodo"])
    bym2 = comun.BYM2_DLNM if comun.BYM2_DLNM in presentes else comun.BYM2
    rivales = [m for m in (bym2, comun.HHH4) if m in presentes]
    metodos = [m for m in db.METODOS_FINALES if m in presentes] + rivales
    print(f"{len(metodos)} métodos: {', '.join(CORTO[m] for m in metodos)}")
    out = comun.CARPETA_SALIDA

    tablas = db.tablas_comparacion(b, metodos)
    comp = {k: db.comparacion_multiple(v[0]) for k, v in tablas.items()}
    pruebas = pd.DataFrame([{"metrica": db.METRICAS_COMPARACION[k][0], "n_bloques": len(tablas[k][0]),
                             "chi2_friedman": c["friedman"]["chi2"], "p_friedman": c["friedman"]["p_friedman"],
                             "W_kendall": c["friedman"]["W_kendall"], "F_quade": c["quade"]["F_quade"],
                             "p_quade": c["quade"]["p_quade"]} for k, c in comp.items()])
    letras = pd.DataFrame([{"metrica": db.METRICAS_COMPARACION[k][0], "metodo": m, "rango_medio": c["friedman"]["rangos"][m],
                            "letras_conover_holm": c["letras"][m], "letras_quade": c["letras_quade"][m]}
                           for k, c in comp.items() for m in c["orden"]])
    ph, ph_pruebas = por_horizonte(b, r, metodos)
    vs = contra_ensamble(b, r, metodos, rivales)
    pruebas.to_csv(os.path.join(out, "comparacion12_pruebas.csv"), index=False)
    letras.to_csv(os.path.join(out, "comparacion12_letras.csv"), index=False)
    ph.merge(ph_pruebas, on="h").to_csv(os.path.join(out, "comparacion12_wis_por_horizonte.csv"), index=False)
    vs.to_csv(os.path.join(out, "comparadores_vs_ensamble.csv"), index=False)

    # Sensibilidad: el NB-BYM2 basico en lugar del reforzado, y el reforzado contra el basico
    basico = None
    if bym2 == comun.BYM2_DLNM and comun.BYM2 in presentes:
        metodos_b = [comun.BYM2 if m == bym2 else m for m in metodos]
        cb_ = db.comparacion_multiple(db.tablas_comparacion(b, metodos_b)["wis"][0])
        basico = contra_ensamble(b, r, metodos_b, [comun.BYM2])
        basico = basico.assign(letras_conover_holm=cb_["letras"][comun.BYM2],
                               rango_medio_12=cb_["friedman"]["rangos"][comun.BYM2])
        basico.to_csv(os.path.join(out, "sensibilidad_bym2_basico.csv"), index=False)
        w = r.groupby(["metodo", "h"])["wis"].mean().unstack()
        filas = []
        for h in [*range(1, 13), "todos"]:
            M = db.tablas_comparacion(b, [bym2, comun.BYM2], horizontes=None if h == "todos" else [h],
                                      base=comun.BYM2)["wis"][0]
            p = db.comparaciones_pareadas(M, bayes=False).iloc[0]
            wr = w.loc[bym2].mean() if h == "todos" else w.loc[bym2, h]
            wb = w.loc[comun.BYM2].mean() if h == "todos" else w.loc[comun.BYM2, h]
            filas.append({"h": h, "wis_reforzado": wr, "wis_basico": wb, "cambio_pct": 100 * (wr / wb - 1),
                          "bloques_gana_reforzado": int(p["gana_a"]), "n_bloques": int(p["n_bloques"]),
                          "p_wilcoxon": p["p_wilcoxon"]})
        rvb = pd.DataFrame(filas)
        por_h = rvb["h"] != "todos"
        rvb.loc[por_h, "p_wilcoxon_holm"] = db.holm(rvb.loc[por_h, "p_wilcoxon"].to_numpy())
        rvb.to_csv(os.path.join(out, "bym2_reforzado_vs_basico.csv"), index=False)

    # Sensibilidad: los comparadores con su predictiva nativa (sin el cono) en lugar de la calibrada
    nativos = [m + comun.NATIVA for m in rivales if m + comun.NATIVA in presentes]
    if nativos:
        bn = b.copy()
        bn = bn[~bn["metodo"].isin(rivales)]
        bn["metodo"] = bn["metodo"].replace({m + comun.NATIVA: m for m in rivales})
        rn = r[~r["metodo"].isin(rivales)].copy()
        rn["metodo"] = rn["metodo"].replace({m + comun.NATIVA: m for m in rivales})
        cn = db.comparacion_multiple(db.tablas_comparacion(bn, metodos)["wis"][0])
        vsn = contra_ensamble(bn, rn, metodos, rivales)
        sens = vsn.assign(letras_conover_holm=vsn["rival"].map(cn["letras"]),
                          rango_medio_12=vsn["rival"].map(cn["friedman"]["rangos"]))
        sens.to_csv(os.path.join(out, "sensibilidad_predictiva_nativa.csv"), index=False)

    # Markdown
    orden = comp["wis"]["orden"]
    rel = ph.pivot(index="metodo", columns="h", values="wis_rel_persistencia").loc[orden]
    let = ph.pivot(index="metodo", columns="h", values="letras").loc[orden]
    t1 = pd.DataFrame({"Método": [CORTO[m] for m in orden]})
    for h in rel.columns:
        t1[f"h={h}"] = [f"{rel.loc[m, h]:.2f} {let.loc[m, h]}" for m in orden]
    t1["Rango (12 h)"] = [f"{comp['wis']['friedman']['rangos'][m]:.2f} {comp['wis']['letras'][m]}" for m in orden]
    absol = ph.pivot(index="metodo", columns="h", values="wis_nacional").loc[orden]
    t0 = pd.DataFrame({"Método": [CORTO[m] for m in orden], **{f"h={h}": absol[h].to_numpy() for h in absol.columns}})
    t2 = pruebas.assign(p_friedman=pruebas["p_friedman"].map(texto_p), p_quade=pruebas["p_quade"].map(texto_p))
    t3 = vs.assign(rival=vs["rival"].map(CORTO), p_wilcoxon_holm=vs["p_wilcoxon_holm"].map(texto_p),
                   p_conover_holm=vs["p_conover_holm"].map(texto_p))[
        ["rival", "h", "wis_rival", "wis_ensamble", "cambio_pct_vs_ensamble", "bloques_gana_ensamble", "n_bloques",
         "p_wilcoxon_holm", "p_conover_holm"]]
    t4 = ph_pruebas.assign(p_friedman=ph_pruebas["p_friedman"].map(texto_p), p_quade=ph_pruebas["p_quade"].map(texto_p))
    partes = [
        "# Comparación de 12 métodos (Parte C, 2022–2025)\n",
        f"Bloques: estado-año con casos ({len(tablas['wis'][0])} en el promedio de los 12 horizontes). "
        "Menor es mejor salvo la cobertura (|cobertura − 0.90|). Letras: grupos de Conover–Holm después de Friedman "
        "(dos métodos con una letra en común no difieren con α = 0.05); 'a' es el grupo del mejor.\n",
        "## WIS relativo a la persistencia por horizonte (nacional) y letras de grupo en ese horizonte\n",
        tabla_md(t1), "\n## WIS nacional por horizonte (casos por municipio-semana)\n", tabla_md(t0, "{:.4f}"),
        "\n## Friedman y Quade por horizonte (WIS)\n", tabla_md(t4),
        "\n## Pruebas globales por métrica (promedio de los 12 horizontes)\n", tabla_md(t2),
        "\n## BYM2 y hhh4 contra el ensamble PK-ET + RK-ET dinámico\n",
        "cambio_pct_vs_ensamble > 0: el rival tiene más WIS que el ensamble. p_wilcoxon_holm: Wilcoxon de rangos "
        "signados sobre log(WIS) por estado-año con Holm sobre los pares rival-horizonte; p_conover_holm: el par "
        "dentro de la comparación de los 12 métodos.\n", tabla_md(t3, "{:.4f}")]
    if nativos:
        t5 = sens.assign(rival=sens["rival"].map(CORTO), p_wilcoxon_holm=sens["p_wilcoxon_holm"].map(texto_p))[
            ["rival", "h", "wis_rival", "wis_ensamble", "cambio_pct_vs_ensamble", "bloques_gana_ensamble", "n_bloques",
             "p_wilcoxon_holm", "letras_conover_holm"]]
        partes += ["\n## Sensibilidad: predictiva nativa de BYM2 y hhh4 (sin el cono calibrado)\n", tabla_md(t5, "{:.4f}")]
    if basico is not None:
        t6 = basico.assign(rival=basico["rival"].map(CORTO), p_wilcoxon_holm=basico["p_wilcoxon_holm"].map(texto_p))[
            ["rival", "h", "wis_rival", "wis_ensamble", "cambio_pct_vs_ensamble", "bloques_gana_ensamble", "n_bloques",
             "p_wilcoxon_holm", "letras_conover_holm"]]
        t7 = rvb.assign(p_wilcoxon_holm=rvb["p_wilcoxon_holm"].map(lambda p: "" if pd.isna(p) else texto_p(p)))
        partes += ["\n## Sensibilidad: NB-BYM2 básico (sin casos recientes ni DLNM) contra el ensamble\n",
                   tabla_md(t6, "{:.4f}"), "\n## NB-BYM2 reforzado contra el básico\n", tabla_md(t7, "{:.4f}")]
    with open(os.path.join(out, "tablas_comparacion12.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(partes) + "\n")
    pd.set_option("display.width", 250)
    print(t1.to_string(index=False))
    print(t2.to_string(index=False))
    print(t3.to_string(index=False))
