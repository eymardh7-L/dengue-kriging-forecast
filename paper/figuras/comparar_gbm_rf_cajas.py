"""GBM contra RF por estado-anio: cajas del WIS relativo a la persistencia con cada aprendiz y prueba de equivalencia.

Lee los bloques de las dos corridas completas (resultados_mejoras con GBM y resultados_mejoras_rf con RF) y compara,
estado-anio por estado-anio, los cinco metodos que usan el aprendiz (las dos tendencias, RK-ET, RK-ET dinamico y el
ensamble) a 1, 4, 8 y 12 semanas y con el promedio de los 12 horizontes. PK-ET no usa el aprendiz: entra como control
de lo que es ruido de Monte Carlo puro entre dos corridas.

Pruebas sobre d = log(WIS_RF / WIS_GBM) por bloque (db.comparaciones_pareadas):
  - Wilcoxon de rangos signados con Holm sobre los 30 pares metodo x horizonte;
  - prueba bayesiana de rangos signados con region de equivalencia de +/- 2 % (la del articulo): P(RF mejor),
    P(equivalentes) y P(GBM mejor). Se declara un resultado cuando su probabilidad es al menos 0.95.

Salidas (aqui): comparacion_gbm_rf_cajas.pdf/.png en espanol (Colab y decision), figC_aprendiz.pdf/.png en ingles
(apendice C del articulo, tambien desde hacer_figuras.py figC) y resultados_mejoras_rf/gbm_vs_rf_cajas_pruebas.csv.
Uso: python comparar_gbm_rf_cajas.py [es] [en]     (sin argumentos, las dos)
"""
import os
import sys

RAIZ = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))   # raiz del repositorio (codigo)
B = os.environ.get("DENGUE_BASE") or RAIZ   # datos: el panel y las carpetas resultados_* (DATA.md)
FIGSTYLE = os.path.dirname(os.path.abspath(__file__))   # figstyle.py del repositorio
sys.path[:0] = [FIGSTYLE, os.path.join(RAIZ, "benchmark")]
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

import dengue_bench as db  # noqa: E402
import figstyle as fs  # noqa: E402

AQUI = os.path.dirname(os.path.abspath(__file__))
ANCHO2, CUERPO = 7.48, 9
METODOS = {  # nombre interno: (etiqueta en espanol, en ingles, color en el panel de cocientes)
    "Ensamble PK-ET + RK-ET dinamico": ("Ensamble", "Ensemble", "#D62728"),
    "RK-ET dinamico (equipo + rezagos)": ("RK-ET dinámico", "Dynamic RK-ST", "#7E2F8E"),
    "Tendencia GBM dinamica": ("Tendencia dinámica", "Dynamic trend", "#EDB120"),
    "RK-ET gaussiano (equipo)": ("RK-ET", "RK-ST", "#4DBEEE"),
    "Tendencia GBM-Poisson": ("Tendencia estática", "Static trend", "#8C510A"),
    "PK-ET (Payares cap. 7)": ("PK-ET (control)", "PK-ST (control)", "0.55"),
}
TEXTO = {
    "es": {"rel": "WIS relativo a la persistencia", "h": "Horizonte (semanas)", "coc": "WIS RF / WIS GBM",
           "g": "(g) Cociente por estado-año: abajo de 1 gana RF, arriba gana GBM", "archivo": "comparacion_gbm_rf_cajas",
           "nota": "Arriba de cada par: $\\approx$ equivalentes ($\\pm$2 %); RF o GBM, ese es mejor; "
                   "?, sin decisión (prueba bayesiana, P $\\geq$ 0.95)"},
    "en": {"rel": "State-year WIS relative to persistence", "h": "Forecast horizon (weeks)", "coc": "WIS ratio RF / GBM",
           "g": "(g) Ratio of the random-forest to the gradient-boosting WIS per state-year", "archivo": "figC_aprendiz",
           "nota": None},
}
COLOR_V = {"GBM": "#0072BD", "RF": "#77AC30"}
GRUPOS = [(1, [1]), (4, [4]), (8, [8]), (12, [12]), ("1–12", None)]
ROPE, UMBRAL = 0.02, 0.95


def cargar():
    partes = []
    for v, s in (("GBM", ""), ("RF", "_rf")):
        t = pd.read_csv(os.path.join(B, "resultados_mejoras" + s, "parteC_bloques.csv"))
        t = t[t["metodo"].isin(list(METODOS) + ["Persistencia"])]
        partes.append(t.assign(metodo=t["metodo"] + f" [{v}]"))
    return pd.concat(partes, ignore_index=True)


def veredicto(f):
    """Lo que dice la prueba bayesiana con probabilidad de al menos UMBRAL; si nada llega, inconcluso."""
    for clave, txt in (("p_bayes_equivalentes", "≈"), ("p_bayes_a_mejor", "RF"), ("p_bayes_b_mejor", "GBM")):
        if f[clave] >= UMBRAL:
            return txt
    return "?"


def calcular(b):
    cols = [f"{m} [{v}]" for m in METODOS for v in ("GBM", "RF")] + ["Persistencia [GBM]", "Persistencia [RF]"]
    cajas, pruebas = [], []
    for g, hs in GRUPOS:
        t, _ = db.tablas_comparacion(b, cols, horizontes=hs, base="Persistencia [GBM]")["wis"]
        for m in METODOS:
            gbm, rf = f"{m} [GBM]", f"{m} [RF]"
            cajas.append(pd.DataFrame({"grupo": str(g), "metodo": m, "rel_gbm": t[gbm] / t["Persistencia [GBM]"],
                                       "rel_rf": t[rf] / t["Persistencia [RF]"], "cociente_rf_gbm": t[rf] / t[gbm]}))
            f = db.comparaciones_pareadas(t[[rf, gbm]], rope=ROPE).iloc[0]
            pruebas.append({"grupo": str(g), "metodo": m, "n_bloques": int(f["n_bloques"]),
                            "mediana_rel_gbm": cajas[-1]["rel_gbm"].median(), "mediana_rel_rf": cajas[-1]["rel_rf"].median(),
                            "razon_mediana_rf_gbm": f["razon_mediana"], "gana_rf": int(f["gana_a"]), "gana_gbm": int(f["gana_b"]),
                            "p_wilcoxon": f["p_wilcoxon"], "p_bayes_rf_mejor": f["p_bayes_a_mejor"],
                            "p_bayes_equivalentes": f["p_bayes_equivalentes"], "p_bayes_gbm_mejor": f["p_bayes_b_mejor"]})
    P = pd.DataFrame(pruebas)
    P.insert(P.columns.get_loc("p_wilcoxon") + 1, "p_holm", db.holm(P["p_wilcoxon"]))
    P["veredicto"] = [veredicto({"p_bayes_equivalentes": r.p_bayes_equivalentes, "p_bayes_a_mejor": r.p_bayes_rf_mejor,
                                 "p_bayes_b_mejor": r.p_bayes_gbm_mejor}) for r in P.itertuples()]
    return pd.concat(cajas, ignore_index=True), P


def caja(ax, v, x, color, ancho):
    bx = ax.boxplot([v], positions=[x], widths=ancho, whis=(5, 95), showfliers=False, patch_artist=True,
                    medianprops={"color": "k", "lw": 0.9}, whiskerprops={"color": color, "lw": 0.8},
                    capprops={"color": color, "lw": 0.8}, boxprops={"edgecolor": color, "lw": 0.8})
    bx["boxes"][0].set_facecolor(color); bx["boxes"][0].set_alpha(0.45)


def figura(cajas, P, idioma="es"):
    T, k_et = TEXTO[idioma], 0 if idioma == "es" else 1
    fs.setup("ml", body_pt=CUERPO, width_in=ANCHO2, aspect=0.97, font="times")
    fig = plt.figure()
    gs = fig.add_gridspec(3, 3, height_ratios=[1.0, 1.0, 1.15], hspace=0.42, wspace=0.08, top=0.935)
    etq = [str(g) for g, _ in GRUPOS]
    paneles = [fig.add_subplot(gs[i // 3, i % 3]) for i in range(6)]
    for i, (ax, m) in enumerate(zip(paneles, METODOS)):
        for j, g in enumerate(etq):
            d = cajas[(cajas["grupo"] == g) & (cajas["metodo"] == m)]
            for v, dx, col in (("GBM", -0.5, "rel_gbm"), ("RF", 0.5, "rel_rf")):
                caja(ax, d[col], 3 * j + dx, COLOR_V[v], 0.8)
                ax.text(3 * j + dx, 0.02, v, transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                        rotation=90, fontsize=CUERPO * 0.62, color=COLOR_V[v])
            ax.text(3 * j, 0.965, P.set_index(["grupo", "metodo"]).loc[(g, m), "veredicto"],
                    transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=CUERPO * 0.75)
        ax.axhline(1, color="0.3", lw=0.8, ls=":")
        ax.set_yscale("log"); ax.set_ylim(0.27, 34)
        ax.set_yticks([0.5, 1, 2, 4, 8, 16]); ax.minorticks_off()
        ax.set_yticklabels(["0.5", "1", "2", "4", "8", "16"] if i % 3 == 0 else [])
        ax.set_xticks([3 * j for j in range(len(etq))]); ax.set_xticklabels(etq)
        ax.tick_params(axis="x", length=0)
        ax.set_xlim(-1.4, 3 * (len(etq) - 1) + 1.4)
        ax.set_title(f"({'abcdef'[i]}) {METODOS[m][k_et]}", loc="left")
        if i % 3 == 0:
            ax.set_ylabel(T["rel"])
        if i >= 3:
            ax.set_xlabel(T["h"])
    fig.legend(handles=[Patch(facecolor=c, edgecolor=c, alpha=0.6, label=v) for v, c in COLOR_V.items()],
               loc="upper left", bbox_to_anchor=(0.06, 0.995), frameon=False, fontsize=CUERPO * 0.9, ncol=2)
    if T["nota"]:
        fig.text(0.30, 0.978, T["nota"], ha="left", va="center", fontsize=CUERPO * 0.8)
    # (g) cociente RF / GBM en cada estado-anio, con la region de equivalencia de +/- 2 %
    ax = fig.add_subplot(gs[2, :])
    k = len(METODOS)
    for j, g in enumerate(etq):
        x0 = j * (k + 1.6)
        for i, (m, (*_, c)) in enumerate(METODOS.items()):
            caja(ax, cajas.loc[(cajas["grupo"] == g) & (cajas["metodo"] == m), "cociente_rf_gbm"], x0 + i, c, 0.72)
    ax.axhspan(1 / (1 + ROPE), 1 + ROPE, color="0.85", lw=0, zorder=0)
    ax.axhline(1, color="0.3", lw=0.8, ls=":")
    ax.set_yscale("log"); ax.set_ylim(0.3, 1.45)
    ax.set_yticks([0.4, 0.6, 0.8, 1, 1.25]); ax.set_yticklabels(["0.4", "0.6", "0.8", "1", "1.25"]); ax.minorticks_off()
    ax.set_xticks([j * (k + 1.6) + (k - 1) / 2 for j in range(len(etq))]); ax.set_xticklabels(etq)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-1, (len(etq) - 1) * (k + 1.6) + k)
    ax.set_xlabel(T["h"])
    ax.set_ylabel(T["coc"])
    ax.set_title(T["g"], loc="left")
    ax.legend(handles=[Patch(facecolor=c, edgecolor=c, alpha=0.6, label=e[k_et]) for *e, c in METODOS.values()],
              loc="upper center", bbox_to_anchor=(0.5, -0.24), frameon=False, ncol=6, fontsize=CUERPO * 0.8,
              handlelength=1.4, columnspacing=1.2)
    fs.finalize(fig, os.path.join(AQUI, T["archivo"]))


if __name__ == "__main__":
    cajas, P = calcular(cargar())
    P.to_csv(os.path.join(B, "resultados_mejoras_rf", "gbm_vs_rf_cajas_pruebas.csv"), index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(P.round(3).to_string())
    for idioma in sys.argv[1:] or ["es", "en"]:
        figura(cajas, P, idioma)
