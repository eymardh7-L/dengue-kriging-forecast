"""Cifras del texto del articulo calculadas a partir de los resultados guardados, para la version con gradient
boosting (GBM) o con bosques aleatorios (RF) en las tendencias. Con la version GBM reproduce las cifras de
articulo_acta_tropica_gbm/main.tex, lo que sirve de control del calculo.

Uso: DENGUE_TENDENCIA=rf python cifras_articulo.py     (gbm por omision)
Escribe cifras_<version>.json junto a este script e imprime las cifras por seccion del articulo.

Carpetas que lee (S = "" con GBM, "_rf" con RF): resultados_mejoras{S}, resultados_comparadores (salidas de R de
NB-BYM2 y hhh4, que no dependen del aprendiz), resultados_comparadores{S} (comparar.py y comparar_costo.py),
resultados_prueba2026{S}, resultados_comparadores_2026, resultados_robustez{S} y, para GBM contra RF,
resultados_rf (version GBM) o resultados_mejoras_rf (version RF)."""
import json
import os
import sys

RAIZ = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))   # raiz del repositorio (codigo)
B = os.environ.get("DENGUE_BASE") or RAIZ   # datos: el panel y las carpetas resultados_* (DATA.md)
V = os.environ.get("DENGUE_TENDENCIA", "gbm")
S = "" if V == "gbm" else f"_{V}"
os.environ.setdefault("DENGUE_MEJORAS", os.path.join(B, "resultados_mejoras" + S))
os.environ.setdefault("DENGUE_SALIDA", os.path.join(B, "resultados_comparadores" + S))
sys.path[:0] = [os.path.join(RAIZ, "benchmark"), os.path.join(RAIZ, "benchmark", "comparadores")]
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

import comparar  # noqa: E402
import dengue_bench as db  # noqa: E402

AQUI = os.path.dirname(os.path.abspath(__file__))
MEJ, CMPR, CMP = os.environ["DENGUE_MEJORAS"], os.path.join(B, "resultados_comparadores"), os.environ["DENGUE_SALIDA"]
P26, C26, ROB = (os.path.join(B, f"resultados_prueba2026{S}"), os.path.join(B, "resultados_comparadores_2026"),
                 os.path.join(B, f"resultados_robustez{S}"))
RFC = os.path.join(B, "resultados_rf" if V == "gbm" else "resultados_mejoras_rf")
PERS, GBM, DIN = "Persistencia", "Tendencia GBM-Poisson", "Tendencia GBM dinamica"
PK, ATA, RK = "PK-ET (Payares cap. 7)", "PK-ET-ED GBM ATA (extension)", "RK-ET gaussiano (equipo)"
RKD, RKDM = "RK-ET dinamico (equipo + rezagos)", "RK-ET dinamico (equipo + rezagos) + memoria"
ENS, ENSM = "Ensamble PK-ET + RK-ET dinamico", "Ensamble PK-ET + RK-ET dinamico + memoria"
BYM, HHH, BYMB = "NB-BYM2 + casos + DLNM (INLA)", "hhh4 (surveillance)", "NB-BYM2 (INLA)"
SIETE = [ENS, RKD, PK, DIN, RK, HHH, BYM]
H4 = [1, 4, 8, 12]
SEMANAS_CORTAS = {2022: (51, 52), 2023: (51, 52), 2024: (49, 50, 51, 52), 2025: (52,)}
C = {}


def r2(x, n=3):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), n)


def leer(carpeta, nombre):
    return pd.read_csv(os.path.join(carpeta, nombre), dtype={"bloque": str, "cvegeo": str})


def grupo_a(comp, metodos):
    return [m for m in metodos if "a" in comp["letras"][m]]


bm = pd.concat([leer(MEJ, "parteC_bloques.csv"), leer(CMPR, "parteC_bloques.csv")], ignore_index=True)
rm = pd.concat([leer(MEJ, "parteC_resultados.csv"), leer(CMPR, "parteC_resultados.csv")], ignore_index=True)
MF = [m for m in db.METODOS_FINALES + [BYM, HHH] if m in set(bm["metodo"])]
w = rm[rm["metodo"].isin(MF + [BYMB])].groupby(["metodo", "h"])["wis"].mean().unstack()
rel_h = w / w.loc[PERS]

# --- 3.1 Comparacion global (Tabla 2 y figura de rangos) ---------------------------------------------------------
tablas = db.tablas_comparacion(bm, MF)
comp = {k: db.comparacion_multiple(v[0]) for k, v in tablas.items()}
fw, P = comp["wis"]["friedman"], comp["wis"]["p_pares"]
otros = [m for m in MF if m not in (ENS, ENSM)]
bay = db.comparaciones_pareadas(tablas["wis"][0][[ENS, ENSM, RKD, DIN]], bayes=True).set_index(["metodo_a", "metodo_b"])
costo = pd.read_csv(os.path.join(CMP, "costo_resumen.csv")).set_index("metodo")
SEIS = ["wis", "mae", "devianza", "brier", "cobertura_90", "ancho_90"]
R6 = pd.DataFrame({k: comp[k]["friedman"]["rangos"] for k in SEIS}).mean(axis=1)
C["global"] = {
    "chi2": r2(fw["chi2"], 1), "W": r2(fw["W_kendall"], 2), "F_quade": r2(comp["wis"]["quade"]["F_quade"], 1),
    "p_ens_vs_ens_memoria": r2(P.loc[ENS, ENSM]),
    "p_max_ensambles_vs_otros": r2(max(P.loc[e, m] for e in (ENS, ENSM) for m in otros), 4),
    "p_max_ensambles_vs_otros_sin_din": r2(max(P.loc[e, m] for e in (ENS, ENSM) for m in otros if m != DIN), 4),
    "grupo_a_wis": grupo_a(comp["wis"], MF),
    "bayes_equivalentes_ensambles": r2(bay.loc[(ENS, ENSM), "p_bayes_equivalentes"], 2),
    "bayes_ens_mejor_que_rkd": r2(bay.loc[(ENS, RKD), "p_bayes_a_mejor"], 2),
    "bayes_ensm_mejor_que_rkd": r2(bay.loc[(ENSM, RKD), "p_bayes_a_mejor"], 2),
    "bayes_ens_vs_din": {k: r2(bay.loc[(ENS, DIN), k], 2) for k in ("p_bayes_a_mejor", "p_bayes_equivalentes")},
    "memoria_cambio_wis_nacional_pct": r2(100 * (w.loc[ENSM].mean() / w.loc[ENS].mean() - 1), 1),
    "tabla2": [{"metodo": m, "rel_wis": r2(rel_h.loc[m].mean(), 2), "rango_wis": r2(fw["rangos"][m], 2),
                "letras": comp["wis"]["letras"][m], "rango_6": r2(R6[m], 2),
                "costo_s": r2(costo.loc[m, "mediana_s_por_origen"], 4) if m in costo.index else None}
               for m in comp["wis"]["orden"]],
}
mae_rel = tablas["mae"][1]
C["otras_metricas"] = {
    "grupo_a": {k: grupo_a(comp[k], MF) for k in SEIS},
    "letras": {k: {m: comp[k]["letras"][m] for m in MF} for k in SEIS},
    "mae_ens_nacional_rel": r2((rm[rm["metodo"] == ENS].groupby("h")["mae_mediana"].mean()
                                / rm[rm["metodo"] == PERS].groupby("h")["mae_mediana"].mean()).mean()),
    "mae_ens_mediana_bloques_rel": r2(mae_rel[ENS].median()),
    "cobertura_mediana": {m: r2(tablas["cobertura_90"][1][m].median(), 3) for m in (PK, ENS, ENSM, BYM, HHH)},
    "W_cobertura": r2(comp["cobertura_90"]["friedman"]["W_kendall"], 2),
    "ancho_mediana_rel": {m: r2(tablas["ancho_90"][1][m].median(), 4) for m in (HHH, BYM)},
}

# --- 3.2 Por horizonte (figura 3) -------------------------------------------------------------------------------
cajas = {}
for h in H4:
    t, r = db.tablas_comparacion(bm, SIETE + [PERS], horizontes=[h])["wis"]
    c = db.comparacion_multiple(t[SIETE])
    cajas[h] = {"mediana_ens": r2(r[ENS].median(), 2), "letras": {m: c["letras"][m] for m in SIETE},
                "medianas": {m: r2(r[m].median(), 2) for m in SIETE}, "W": r2(c["friedman"]["W_kendall"], 2),
                "p_friedman": r2(c["friedman"]["p_friedman"], 6), "p_quade": r2(c["quade"]["p_quade"], 6)}
pesos = leer(MEJ, "parteC_pesos_ensamble.csv")
pe = pesos[pesos["ensamble"] == ENS]
b_c, r_c = comparar.cargar_bloques()
comp_ens = comparar.contra_ensamble(b_c, r_c, MF, [PK, RKD])
# Ensamble contra la tendencia dinamica sola (aparte, para no cambiar el ajuste de Holm de los componentes)
ens_din = comparar.contra_ensamble(b_c, r_c, MF, [DIN])
ce = comp_ens[comp_ens["h"] != "todos"].assign(h=lambda d: d["h"].astype(int))
exc = ce.pivot(index="h", columns="rival", values="cambio_pct_vs_ensamble")
mejor_comp = 100 * (w.loc[ENS] / w.loc[[PK, RKD]].min() - 1)
mejor_h = w.loc[MF].idxmin()
C["horizonte"] = {
    "rel_ens": {h: r2(rel_h.loc[ENS, h], 2) for h in range(1, 13)},
    "rel_rkd": {h: r2(rel_h.loc[RKD, h], 2) for h in (1, 12)},
    "rel_pk_rango": [r2(rel_h.loc[PK].min(), 2), r2(rel_h.loc[PK].max(), 2), r2(rel_h.loc[PK].mean(), 2)],
    "rel_din_h1": r2(rel_h.loc[DIN, 1], 2), "rel_pk_h1": r2(rel_h.loc[PK, 1], 2),
    "mejor_nacional_por_h": mejor_h.to_dict(),
    "ens_max_pct_sobre_mejor": r2(100 * (w.loc[ENS] / w.loc[MF].min() - 1).max(), 1),
    "cajas": cajas,
    "peso_final_pk": pe[pe["hasta"] == pe["hasta"].max()].set_index("h")[PK].reindex(H4).round(2).to_dict(),
    "exceso_pk": {h: r2(exc.loc[h, PK], 1) for h in (1, 12)}, "exceso_rkd": {h: r2(exc.loc[h, RKD], 1) for h in (1, 12)},
    "cruce_h": int(exc.index[(exc[RKD] < exc[PK])].min()),
    "ens_vs_mejor_componente_pct": {h: r2(mejor_comp[h], 1) for h in range(1, 13)},
    "gana_ens_vs_rkd_10_12": ce[(ce["rival"] == RKD) & ce["h"].between(10, 12)]["bloques_gana_ensamble"].tolist(),
    "p_holm_max_componentes": r2(ce["p_wilcoxon_holm"].max(), 4),
    "ens_vs_din": {str(r["h"]): {"cambio_pct": r2(r["cambio_pct_vs_ensamble"], 1), "gana_ens": int(r["bloques_gana_ensamble"]),
                                 "p_holm": r2(r["p_wilcoxon_holm"], 4)} for _, r in ens_din.iterrows()},
}

# Sin las semanas de fin de anio incompletas: WIS nacional con los bloques por origen (promedio de los anios)
o = bm[(bm["tipo"] == "origen") & bm["metodo"].isin(MF)].copy()
o["semana_obj"] = (o["semana_origen"].astype(int) + o["h"].astype(int) - 1) % 52 + 1
o["corta"] = [s in SEMANAS_CORTAS.get(a, ()) for a, s in zip(o["anio"], o["semana_obj"])]
nac = lambda d: d.groupby(["metodo", "h", "anio"])["wis"].mean().groupby(["metodo", "h"]).mean().unstack()
w_con, w_sin = nac(o), nac(o[~o["corta"]])
fin = {}
for nombre, ww in (("con", w_con), ("sin", w_sin)):
    rk = ww.rank(axis=0)
    fin[nombre] = {h: {"rel_ens": r2(ww.loc[ENS, h] / ww.loc[PERS, h], 2), "rango_ens": int(rk.loc[ENS, h]),
                       # margen = cuanto menos WIS tiene el ensamble que el rival, en % del rival
                       "margen_pk": r2(100 * (1 - ww.loc[ENS, h] / ww.loc[PK, h]), 1),
                       "margen_hhh4": r2(100 * (1 - ww.loc[ENS, h] / ww.loc[HHH, h]), 1),
                       "margen_bym2": r2(100 * (1 - ww.loc[ENS, h] / ww.loc[BYM, h]), 1)} for h in H4}
C["fin_de_anio"] = fin

# --- 3.3 Comparadores --------------------------------------------------------------------------------------------
vs = pd.read_csv(os.path.join(CMP, "comparadores_vs_ensamble.csv"))
nat = pd.read_csv(os.path.join(CMP, "sensibilidad_predictiva_nativa.csv"))
bas = pd.read_csv(os.path.join(CMP, "sensibilidad_bym2_basico.csv"))
vh = vs[vs["h"] != "todos"].assign(h=lambda d: d["h"].astype(int))
f = lambda d, r: d[d["rival"] == r]
MFB = [BYMB if m == BYM else m for m in MF]
cb = db.comparacion_multiple(db.tablas_comparacion(bm, MFB)["wis"][0])
C["comparadores"] = {
    "todos": {r: r2(float(f(vs[vs["h"] == "todos"], r)["cambio_pct_vs_ensamble"].iloc[0]), 1) for r in (HHH, BYM)},
    "hhh4_rango": [r2(f(vh, HHH)["cambio_pct_vs_ensamble"].min(), 1), r2(f(vh, HHH)["cambio_pct_vs_ensamble"].max(), 1)],
    "hhh4_gana_ens": [int(f(vh, HHH)["bloques_gana_ensamble"].min()), int(f(vh, HHH)["bloques_gana_ensamble"].max())],
    "hhh4_h_signif": f(vh, HHH).loc[f(vh, HHH)["p_wilcoxon_holm"] < 0.05, "h"].tolist(),
    "hhh4_conover_10_12": f(vh, HHH).loc[f(vh, HHH)["h"] >= 10, "p_conover_holm"].round(4).tolist(),
    "bym2": {h: r2(f(vh, BYM).set_index("h").loc[h, "cambio_pct_vs_ensamble"], 1) for h in (1, 2, 8, 12)},
    "bym2_p_10_12": f(vh, BYM).loc[f(vh, BYM)["h"] >= 10, "p_wilcoxon_holm"].round(3).tolist(),
    "bym2_h_signif": f(vh, BYM).loc[f(vh, BYM)["p_wilcoxon_holm"] < 0.05, "h"].tolist(),
    "nativa_todos": {r: r2(float(f(nat[nat["h"] == "todos"], r)["cambio_pct_vs_ensamble"].iloc[0]), 1) for r in (HHH, BYM)},
    "basico_puesto": cb["orden"].index(BYMB) + 1, "basico_orden": list(cb["orden"]), "basico_letras_todas": dict(cb["letras"]), "basico_letras": cb["letras"][BYMB], "pers_letras": cb["letras"][PERS],
}

# --- 3.4 Costo ---------------------------------------------------------------------------------------------------
cp = pd.read_csv(os.path.join(CMP, "costo_pruebas.csv")).iloc[0]
med = costo["mediana_s_por_origen"]
puntos = sorted(((med[m], rel_h.loc[m].mean(), m) for m in MF if m in med.index))
frente, mejor = [], np.inf
for x, y, m in puntos:
    if y < mejor:
        frente.append(m)
        mejor = y
C["costo"] = {"chi2": r2(cp["chi2_friedman"], 0), "W": r2(cp["W_kendall"], 2), "F_quade": r2(cp["F_quade"], 0),
              "letras": costo["letras"].to_dict(), "mediana_s": {m: r2(v, 3) for m, v in med.items()},
              "total_h": {m: r2(costo.loc[m, "total_h"], 2) for m in (ENS, BYM, HHH)}, "frente_pareto": frente,
              "veces_ens_vs": {m: r2(med[m] / med[ENS], 1) for m in (BYM, HHH)}}

# --- 3.5 GBM contra RF -------------------------------------------------------------------------------------------
pa = pd.read_csv(os.path.join(RFC, "rf_pares.csv"))
fr = pd.read_csv(os.path.join(RFC, "rf_friedman.csv"))
ph = pd.read_csv(os.path.join(RFC, "rf_por_horizonte.csv"))
todos = pa[pa["h"] == "todos"].set_index("gbm")
C["gbm_vs_rf"] = {
    "pares": {g: {"cambio_pct_rf": r2(t["cambio_pct_rf_vs_gbm"], 1),
                  "cambio_pct_gbm_vs_rf": r2(100 * (t["wis_gbm"] / t["wis_rf"] - 1), 1),
                  "gana_gbm": int(t["bloques_gana_gbm"]), "gana_rf": int(t.get("bloques_gana_rf", -1)),
                  "p_holm": r2(t["p_wilcoxon_holm"], 4)} for g, t in todos.iterrows()},
    "h1": {g: {"gana_gbm": int(t["bloques_gana_gbm"]), "gana_rf": int(t.get("bloques_gana_rf", -1)),
               "p_holm": r2(t["p_wilcoxon_holm"], 4)} for g, t in pa[pa["h"] == "1"].set_index("gbm").iterrows()},
    "friedman_tendencias": fr[fr["metodo"] == fr["metodo"].iloc[0]][["horizontes", "chi2", "W_kendall", "F_quade",
                                                                       "p_friedman"]].round(3).to_dict("records"),
    "letras_tendencias": fr.pivot(index="metodo", columns="horizontes", values="letras").to_dict(),
    "rel": ph.groupby("metodo")["wis_rel_persistencia"].mean().round(3).to_dict(),
}
rf_dir = RFC if V == "gbm" else MEJ
r_rf = leer(os.path.join(B, "resultados_rf") if V == "gbm" else MEJ, "parteC_resultados.csv")
r_gb = leer(os.path.join(B, "resultados_mejoras"), "parteC_resultados.csv")
anual = lambda r, m: r[r["metodo"] == m].groupby("anio")["wis"].mean()
C["gbm_vs_rf"]["cambio_anual_rf_pct"] = {m: (100 * (anual(r_rf, m) / anual(r_gb, m) - 1)).round(1).to_dict()
                                        for m in (DIN, ENS, RKD)}
# Apendice C: cajas GBM contra RF por estado-anio y prueba bayesiana de equivalencia (+/- 2 %); el CSV lo escribe
# figuras/comparar_gbm_rf_cajas.py
cj = pd.read_csv(os.path.join(B, "resultados_mejoras_rf", "gbm_vs_rf_cajas_pruebas.csv"))
C["gbm_vs_rf"]["cajas"] = {m: {g: {"razon_mediana_rf_gbm": r2(t["razon_mediana_rf_gbm"], 3),
                                   "gana_rf": int(t["gana_rf"]), "p_holm": r2(t["p_holm"], 4),
                                   "p_rf": r2(t["p_bayes_rf_mejor"], 3), "p_equiv": r2(t["p_bayes_equivalentes"], 3),
                                   "p_gbm": r2(t["p_bayes_gbm_mejor"], 3), "veredicto": t["veredicto"]}
                               for g, t in d.set_index("grupo").iterrows()} for m, d in cj.groupby("metodo")}

# --- 3.6 Prueba de 2026 ------------------------------------------------------------------------------------------
b26 = pd.concat([leer(P26, "parteC_bloques.csv"), leer(C26, "parteC_bloques.csv")], ignore_index=True)
r26 = pd.concat([leer(P26, "parteC_resultados.csv"), leer(C26, "parteC_resultados.csv")], ignore_index=True)
b26, r26 = b26[b26["anio"] == 2026], r26[r26["anio"] == 2026]
w26 = r26.groupby(["metodo", "h"])["wis"].mean().unstack()
rel26 = w26 / w26.loc[PERS]
gana = {}
for rival in (PK, RKD, HHH, BYM):
    gana[rival] = {}
    for h in H4:
        M = db.matriz_bloques(b26, "wis", h, "entidad", [ENS, rival])
        M = M[M.sum(axis=1) > 0]
        p = db.comparaciones_pareadas(M, bayes=False).iloc[0]
        gana[rival][h] = {"gana_ens": int(p["gana_a"]), "n": int(p["n_bloques"]), "p": r2(p["p_wilcoxon"], 4)}
d = b26[(b26["tipo"] == "entidad") & (b26["metodo"] == ENS) & b26["h"].isin(H4)]
g = d.groupby("h")[["cob90_act", "activo"]].sum()
pe26 = leer(P26, "parteC_pesos_ensamble.csv")
pe26 = pe26[pe26["ensamble"] == ENS]
C["prueba2026"] = {"rel": {m: {h: r2(rel26.loc[m, h], 2) for h in H4} for m in (ENS, PK, RKD, DIN, HHH, BYM)},
                   "gana_ens": gana, "cobertura90_ens": (g["cob90_act"] / g["activo"]).round(3).to_dict(),
                   "peso_pk_ultimo": pe26[pe26["hasta"] == pe26["hasta"].max()].set_index("h")[PK].reindex(H4)
                   .round(2).to_dict()}

# --- 3.7 Ilustracion (figura 6) ----------------------------------------------------------------------------------
e = leer(P26, "parteC_ejemplos.csv")
e = e[e["metodo"] == ENS].copy()
e["fecha"] = [str(db.fecha_semana_epi(a, s))[:10] for a, s in zip(e["anio_obj"], e["semana_obj"])]
t = e[(e["cvegeo"] == "25006") & (e["h"] <= 4)]
t = t[t["origen"].isin(sorted(t["origen"].unique())[0::2])]
fuera95 = t[(t["observado"] < t["q025"]) | (t["observado"] > t["q975"])]
cul_or = []
for T, ft in t.groupby("origen"):
    ft = ft.sort_values("h")
    cul_or.append({"origen": int(T), "fecha_h1": ft["fecha"].iloc[0], "medianas": ft["q50"].round(0).tolist(),
                   "observados": ft["observado"].tolist()})
C["culiacan"] = {"n": len(t), "cob95": r2(((t["observado"] >= t["q025"]) & (t["observado"] <= t["q975"])).mean(), 3),
                 "cob90": r2(((t["observado"] >= t["q05"]) & (t["observado"] <= t["q95"])).mean(), 3),
                 "fuera95": fuera95[["fecha", "h", "observado", "q025", "q50", "q975"]].round(1).to_dict("records"),
                 "tope_eje": r2(2.3 * t["observado"].max(), 0), "q95_max": r2(t["q95"].max(), 0),
                 "q975_max": r2(t["q975"].max(), 0), "origenes": cul_or}
cen = e[(e["cvegeo"] == "27004") & (e["anio"] == 2024)]
C["centro_2024"] = [{"fecha_h1": ft.sort_values("h")["fecha"].iloc[0], "med_min": r2(ft["q50"].min(), 0),
                     "med_max": r2(ft["q50"].max(), 0), "q95_max": r2(ft["q95"].max(), 0),
                     "obs_max": r2(ft["observado"].max(), 0)}
                    for T, ft in cen[cen["origen"] <= cen["origen"].min() + 16].groupby("origen")]
gdl = e[(e["cvegeo"] == "14039") & (e["anio"] == 2024) & (e["h"] <= 12)]
C["guadalajara_2024"] = []
for T in sorted(gdl["origen"].unique())[2::5]:
    ft = gdl[gdl["origen"] == T].sort_values("h")
    pico = ft.loc[ft["observado"].idxmax()]
    C["guadalajara_2024"].append({
        "fecha_h1": ft["fecha"].iloc[0], "frac_sobre_mediana": r2((ft["observado"] > ft["q50"]).mean(), 2),
        "frac_en_50": r2(((ft["observado"] >= ft["q25"]) & (ft["observado"] <= ft["q75"])).mean(), 2),
        "frac_en_90": r2(((ft["observado"] >= ft["q05"]) & (ft["observado"] <= ft["q95"])).mean(), 2),
        "pico_obs": r2(pico["observado"], 0), "pico_en_50": bool(pico["q25"] <= pico["observado"] <= pico["q75"])})

# --- 3.8 Robustez ------------------------------------------------------------------------------------------------
rob = pd.read_csv(os.path.join(ROB, "robustez_resumen.csv"))
ROBM = [PERS, PK, RKD, ENS, GBM, DIN, RK, ATA]
rob = rob[rob["metodo"].isin(ROBM) & rob["h"].isin(H4)]
piv = lambda col, esc: rob[rob["escenario"] == esc].pivot(index="metodo", columns="h", values=col).loc[ROBM]
sub, falt, clim, ret = "subregistro 30 %", "15 % sin reportar", "clima con ruido", "retraso de notificacion"
rel_base = piv("wis_relativo", "base")
C["robustez"] = {
    "subregistro_cambio": [r2(piv("cambio_pct", sub).min().min(), 1), r2(piv("cambio_pct", sub).max().max(), 1)],
    "subregistro_max_dif_rel": (piv("wis_relativo", sub) - rel_base).abs().max(axis=1).round(3).to_dict(),
    "clima_ens_max": r2(piv("cambio_pct", clim).loc[ENS].abs().max(), 1),
    "clima_gbm": piv("cambio_pct", clim).loc[GBM].round(1).to_dict(),
    "clima_max": piv("cambio_pct", clim).abs().max(axis=1).round(1).to_dict(),
    "faltantes_h1": piv("cambio_pct", falt)[1].round(1).to_dict(),
    "faltantes_max_h8_12": r2(piv("cambio_pct", falt)[[8, 12]].abs().max().max(), 1),
    "faltantes_max_h4_12": r2(piv("cambio_pct", falt)[[4, 8, 12]].abs().max().max(), 1),
    "retraso_cambio": piv("cambio_pct", ret).round(1).to_dict(),
    "retraso_wis_h1": piv("wis", ret)[1].round(3).to_dict(),
    "retraso_mejor_por_h": piv("wis", ret).idxmin().to_dict(),
    "retraso_rel_ens": piv("wis_relativo", ret).loc[ENS].round(3).to_dict(),
    "retraso_p": rob[rob["escenario"] == ret].pivot(index="metodo", columns="h", values="p_wilcoxon").round(4).to_dict(),
}
nowc = "retraso con nowcast"
if (rob["escenario"] == nowc).any():
    C["robustez"]["nowcast"] = {
        "cambio": piv("cambio_pct", nowc).round(1).to_dict(), "wis": piv("wis", nowc).round(3).to_dict(),
        "mejor_por_h": piv("wis", nowc).idxmin().to_dict(), "rel_ens": piv("wis_relativo", nowc).loc[ENS].round(3).to_dict(),
        "p": rob[rob["escenario"] == nowc].pivot(index="metodo", columns="h", values="p_wilcoxon").round(4).to_dict(),
        # ensamble contra los demas metodos del equipo bajo nowcast (WIS nacional, %)
        "ens_vs_pct": {m: {h: r2(100 * (piv("wis", nowc).loc[m, h] / piv("wis", nowc).loc[ENS, h] - 1), 1) for h in H4}
                       for m in ROBM if m != ENS},
    }

# Comparadores con el retraso de notificacion (robustez/retraso_comparadores.py), mismo protocolo reducido
ruta_rc = os.path.join(ROB, "robustez_comparadores_resumen.csv")
if os.path.exists(ruta_rc):
    rc = pd.read_csv(ruta_rc)
    rc = rc[rc["h"].isin(H4)]
    rcr = rc[rc["escenario"] == ret]
    bt = pd.read_csv(os.path.join(ROB, "robustez_bloques.csv"))
    bc = pd.read_csv(os.path.join(ROB, "robustez_comparadores_bloques.csv"))
    duelos = {}
    for esc in [e for e in (ret, nowc) if (bc["escenario"] == e).any() and (bt["escenario"] == e).any()]:
        ens_ret = bt[(bt["escenario"] == esc) & (bt["metodo"] == ENS)].set_index(["h", "origen"])["wis"]
        duelo = duelos.setdefault(esc, {})
        for m in (HHH, BYM):
            for h in H4:
                c_ = bc[(bc["escenario"] == esc) & (bc["metodo"] == m) & (bc["h"] == h)].set_index("origen")["wis"]
                e_ = ens_ret.loc[h].reindex(c_.index)
                duelo.setdefault(m, {})[h] = {"gana_ens": int((e_ < c_).sum()), "n": int(len(c_)),
                                              "p_wilcoxon": r2(stats.wilcoxon(np.log(e_ / c_)).pvalue, 4),
                                              "cambio_pct_vs_ens": r2(100 * (c_.mean() / e_.mean() - 1), 1)}
    duelo = duelos[ret]
    C["robustez"]["comparadores_retraso"] = {
        "cambio": {m: rcr[rcr["metodo"] == m].set_index("h")["cambio_pct"].round(1).to_dict() for m in (HHH, BYM)},
        "p_wilcoxon": {m: rcr[rcr["metodo"] == m].set_index("h")["p_wilcoxon"].round(4).to_dict() for m in (HHH, BYM)},
        "wis": {m: rcr[rcr["metodo"] == m].set_index("h")["wis"].round(3).to_dict() for m in (HHH, BYM)},
        "wis_base": {m: rc[(rc["escenario"] == "base") & (rc["metodo"] == m)].set_index("h")["wis"].round(3).to_dict()
                     for m in (HHH, BYM)},
        "ensamble_contra": duelo,
    }
    if nowc in duelos:
        rcn = rc[rc["escenario"] == nowc]
        C["robustez"]["comparadores_nowcast"] = {
            "cambio": {m: rcn[rcn["metodo"] == m].set_index("h")["cambio_pct"].round(1).to_dict() for m in (HHH, BYM)},
            "p_wilcoxon": {m: rcn[rcn["metodo"] == m].set_index("h")["p_wilcoxon"].round(4).to_dict() for m in (HHH, BYM)},
            "wis": {m: rcn[rcn["metodo"] == m].set_index("h")["wis"].round(3).to_dict() for m in (HHH, BYM)},
            "ensamble_contra": duelos[nowc],
        }

# --- Analisis complementarios ------------------------------------------------------------------------------------
# (a) Peso igual por estado-anio: razon de WIS rival / ensamble en cada uno de los 125 bloques de las pruebas
#     (promedio de los 12 horizontes), resumida con la media geometrica y la mediana. El WIS nacional pesa por casos.
tw = tablas["wis"][0]
C["peso_igual"] = {}
for m in (HHH, BYM, PK, RKD, DIN):
    razon = tw[m] / tw[ENS]
    C["peso_igual"][m] = {"geom_pct": r2(100 * (np.exp(np.log(razon).mean()) - 1), 1),
                          # cuanto menos WIS tiene el ensamble, en % del rival (geometrico y nacional)
                          "ens_menor_geom_pct": r2(100 * (1 - np.exp(-np.log(razon).mean())), 1),
                          "ens_menor_nacional_pct": r2(100 * (1 - w.loc[ENS].mean() / w.loc[m].mean()), 1),
                          "mediana_pct": r2(100 * (razon.median() - 1), 1), "gana_ens": int((razon > 1).sum()),
                          "n": int(len(razon)), "nacional_pct": r2(100 * (w.loc[m].mean() / w.loc[ENS].mean() - 1), 1)}

# (b) WIS en escala log (Bosse et al., 2023) y (c) WIS sin las semanas de fin de anio incompletas, con los bloques
#     estado x semana de origen del equipo y de los comparadores (parteC_bloques_entidad_origen.csv.gz). Un bloque
#     estado-anio es la media sobre los origenes de cada horizonte y luego sobre los horizontes, como en las pruebas.
RUTAS_EO = [os.path.join(MEJ, "parteC_bloques_entidad_origen.csv.gz"),
            os.path.join(CMPR, "parteC_bloques_entidad_origen.csv.gz")]
if all(os.path.exists(p) for p in RUTAS_EO):
    eo = pd.concat([pd.read_csv(p, dtype={"bloque": str}) for p in RUTAS_EO], ignore_index=True)
    eo = eo[eo["metodo"].isin(MF)]
    eo["semana_obj"] = (eo["semana_origen"].astype(int) + eo["h"].astype(int) - 1) % 52 + 1
    eo["corta"] = [s in SEMANAS_CORTAS.get(a, ()) for a, s in zip(eo["anio"], eo["semana_obj"])]
    geo_m = pd.read_csv(os.path.join(RAIZ, "benchmark", "municipios_coordenadas.csv"), dtype={"cvegeo": str})
    n_mun = geo_m["cvegeo"].str.zfill(5).str[:2].value_counts()
    OTRAS = ["mae_mediana", "devianza", "brier", "activo", "cob90_act", "ancho90_act"]

    def bloques_eo(d, metrica):
        g = d.groupby(["bloque", "anio", "h", "metodo"])[[metrica] + OTRAS].mean().reset_index()
        return g.rename(columns={metrica: "wis"}).assign(tipo="entidad")

    def nacional_eo(d, metrica):
        s = d.groupby(["bloque", "anio", "h", "metodo"])[metrica].mean().reset_index()
        s["n"] = s["bloque"].map(n_mun).to_numpy()
        s["x"] = s[metrica] * s["n"]
        a = s.groupby(["anio", "metodo", "h"])[["x", "n"]].sum()
        return (a["x"] / a["n"]).groupby(["metodo", "h"]).mean().unstack()

    C["complementos"] = {}
    for clave, (dv, met) in {"control_wis": (eo, "wis"), "wis_log": (eo, "wis_log"),
                             "wis_sin_fin_de_anio": (eo[~eo["corta"]], "wis"),
                             "wis_log_sin_fin_de_anio": (eo[~eo["corta"]], "wis_log")}.items():
        bv = bloques_eo(dv, met)
        tv = db.tablas_comparacion(bv, MF)["wis"][0]
        cv = db.comparacion_multiple(tv)
        wv = nacional_eo(dv, met)
        relv = wv / wv.loc[PERS]
        filas, por_h = [], {}
        for h in range(1, 13):
            Mh = db.tablas_comparacion(bv, MF, horizontes=[h])["wis"][0]
            ch = db.comparacion_multiple(Mh)
            por_h[h] = {"lugar_ens": ch["orden"].index(ENS) + 1, "primero": ch["orden"][0],
                        "letras": {m: ch["letras"][m] for m in (ENS, DIN, PK, RKD, HHH, BYM)},
                        "rel_ens": r2(relv.loc[ENS, h], 3)}
            for _, p in db.comparaciones_pareadas(Mh[[ENS, HHH, BYM]], control=ENS, bayes=False).iterrows():
                filas.append({"rival": p["metodo_b"], "h": h, "p": p["p_wilcoxon"], "gana_ens": int(p["gana_a"]),
                              "n": int(p["n_bloques"]), "cambio_pct": 100 * (wv.loc[p["metodo_b"], h] / wv.loc[ENS, h] - 1)})
        fh = pd.DataFrame(filas)
        fh["p_holm"] = db.holm(fh["p"].to_numpy())
        todos_ = db.comparaciones_pareadas(tv[[ENS, HHH, BYM, DIN]], control=ENS, bayes=False).set_index("metodo_b")
        C["complementos"][clave] = {
            "chi2": r2(cv["friedman"]["chi2"], 1), "W": r2(cv["friedman"]["W_kendall"], 2),
            "p_friedman": r2(cv["friedman"]["p_friedman"], 6), "p_quade": r2(cv["quade"]["p_quade"], 6),
            "orden": list(cv["orden"]), "rangos": {m: r2(cv["friedman"]["rangos"][m], 2) for m in MF},
            "letras": {m: cv["letras"][m] for m in MF}, "rel_medio": {m: r2(relv.loc[m].mean(), 3) for m in MF},
            "nacional_vs_ens_pct": {m: r2(100 * (wv.loc[m].mean() / wv.loc[ENS].mean() - 1), 1) for m in (HHH, BYM, PK, RKD, DIN)},
            "todos": {m: {"gana_ens": int(todos_.loc[m, "gana_a"]), "p_wilcoxon": r2(todos_.loc[m, "p_wilcoxon"], 5),
                          "p_conover_holm": r2(cv["p_pares"].loc[ENS, m], 5)} for m in (HHH, BYM, DIN)},
            "por_h": por_h,
            "vs_comparadores": {m: {int(r_["h"]): {"cambio_pct": r2(r_["cambio_pct"], 1), "gana_ens": r_["gana_ens"],
                                                  "n": r_["n"], "p_holm": r2(r_["p_holm"], 4)}
                                    for _, r_ in fh[fh["rival"] == m].iterrows()} for m in (HHH, BYM)},
        }

ruta = os.path.join(AQUI, f"cifras_{V}.json")
with open(ruta, "w", encoding="utf-8") as fh:
    json.dump(C, fh, ensure_ascii=False, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x))
print(json.dumps(C, ensure_ascii=False, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x)))
print("escrito", ruta)
