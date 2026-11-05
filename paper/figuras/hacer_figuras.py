"""Figuras del manuscrito para Acta Tropica (Elsevier: 190 mm a doble columna, 90 mm a una columna).

Uso: python -I hacer_figuras.py [fig1 fig2 ...]   (sin argumentos, todas)
Lee los resultados guardados del benchmark (resultados_*), no vuelve a correr ningun modelo."""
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

import figstyle as fs  # noqa: E402

AQUI = os.path.dirname(os.path.abspath(__file__))
ANCHO2, ANCHO1, CUERPO = 7.48, 3.54, 9
# Version con bosques aleatorios en las tendencias: lee las corridas con sufijo _rf (la version con gradient
# boosting, con S = "", esta en articulo_acta_tropica_gbm/)
S = "_rf"
CMP = os.path.join(B, "resultados_comparadores" + S)
# comparadores/comun.py (que usa _componentes) lee estas carpetas al importarse
os.environ.setdefault("DENGUE_MEJORAS", os.path.join(B, "resultados_mejoras" + S))
os.environ.setdefault("DENGUE_SALIDA", CMP)

NOMBRE = {
    "Persistencia": "Persistence", "Tendencia GBM-Poisson": "RF", "Tendencia GBM dinamica": "Dynamic RF",
    "PK-ET (Payares cap. 7)": "PK-ST", "PK-ET-ED GBM ATA (extension)": "ATA PK-ED", "RK-ET gaussiano (equipo)": "RK-ST",
    "RK-ET dinamico (equipo + rezagos)": "Dynamic RK-ST", "RK-ET dinamico (equipo + rezagos) + memoria": "Dynamic RK-ST + memory",
    "Ensamble PK-ET + RK-ET dinamico": "Ensemble", "Ensamble PK-ET + RK-ET dinamico + memoria": "Ensemble + memory",
    "NB-BYM2 + casos + DLNM (INLA)": "NB-BYM2", "NB-BYM2 (INLA)": "Basic NB-BYM2", "hhh4 (surveillance)": "hhh4",
    "PK-ET-ED GBM (extension)": "PK-ED", "Tendencia GBM dinamica + memoria": "Dynamic RF + memory",
}
ESTILO = {  # color, linea, marcador
    "Ensamble PK-ET + RK-ET dinamico": ("#D62728", "-", "o"),
    "RK-ET dinamico (equipo + rezagos)": ("#7E2F8E", "-", "s"),
    "PK-ET (Payares cap. 7)": ("#0072BD", "-", "^"),
    "Tendencia GBM dinamica": ("#EDB120", "-", "v"),
    "RK-ET gaussiano (equipo)": ("#4DBEEE", "-", "D"),
    "hhh4 (surveillance)": ("#01665E", "--", "P"),
    "NB-BYM2 + casos + DLNM (INLA)": ("#8C510A", "--", "X"),
    "NB-BYM2 (INLA)": ("#C7A364", ":", "X"),
    "Persistencia": ("0.35", ":", None),
}


def fig1():
    """Contexto: incidencia acumulada municipal 2022-2025 y serie nacional semanal."""
    import dengue_bench as db
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import LogNorm
    d = pd.read_csv(os.path.join(B, "Dengue_weekly_municipio_latest_unificado.csv"), dtype={"cvegeo": str},
                    usecols=["cvegeo", "anio", "semana", "casos_confirmados", "poblacion_total"])
    d["cvegeo"] = d["cvegeo"].str.zfill(5)
    v = d[d["anio"].between(2022, 2025)].groupby("cvegeo").agg(y=("casos_confirmados", "sum"),
                                                               n=("poblacion_total", "mean"))
    inc = 1e5 * v["y"] / v["n"]
    geo = pd.read_csv(os.path.join(RAIZ, "benchmark", "municipios_geometria.csv"), dtype={"cvegeo": str})
    geo["cvegeo"] = geo["cvegeo"].str.zfill(5)
    fs.setup("matlab", body_pt=CUERPO, width_in=ANCHO2, aspect=0.40, font="times")
    fig = plt.figure()
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.22)
    ax = fig.add_subplot(gs[0])
    polis, vals = [], []
    for c, txt in zip(geo["cvegeo"], geo["anillos"]):
        for anillo in db._anillos(txt):
            polis.append(anillo)
            vals.append(inc.get(c, np.nan))
    vals = np.array(vals)
    cero = ~(vals > 0)
    ax.add_collection(PolyCollection([p for p, z in zip(polis, cero) if z], facecolor="0.88", edgecolor="0.6",
                                     linewidth=0.05))
    norma = LogNorm(vmin=1, vmax=np.nanpercentile(vals[~cero], 99.5))
    col = PolyCollection([p for p, z in zip(polis, cero) if not z], array=vals[~cero], cmap="YlOrRd", norm=norma,
                         edgecolor="0.5", linewidth=0.05)
    ax.add_collection(col)
    ax.set_xlim(-118.5, -86.5); ax.set_ylim(14.3, 33.0); ax.set_aspect(1.0 / np.cos(np.deg2rad(23.5)))
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(col, ax=ax, orientation="horizontal", fraction=0.05, pad=0.03, aspect=35)
    cb.set_label("Cumulative incidence per 100,000, 2022–2025")
    ax.set_title("(a)", loc="left")
    ax2 = fig.add_subplot(gs[1])
    s = d.groupby(["anio", "semana"])["casos_confirmados"].sum().reset_index()
    s = s[s["anio"] >= 2021]
    s["fecha"] = [pd.Timestamp(db.fecha_semana_epi(a, w)) for a, w in zip(s["anio"], s["semana"])]
    ax2.axvspan(pd.Timestamp(db.fecha_semana_epi(2022, 1)), pd.Timestamp(db.fecha_semana_epi(2026, 1)),
                color="#0072BD", alpha=0.08, lw=0)
    ax2.axvspan(pd.Timestamp(db.fecha_semana_epi(2026, 1)), s["fecha"].max(), color="#D95319", alpha=0.12, lw=0)
    ax2.plot(s["fecha"], s["casos_confirmados"] / 1000, color="k", lw=0.9)
    ax2.set_ylabel("Confirmed cases (thousands)")
    ax2.set_xlabel("Epidemiological week")
    ax2.text(pd.Timestamp("2023-06-01"), 0.93, "Validation", transform=ax2.get_xaxis_transform(), ha="center",
             fontsize=CUERPO * 0.9)
    ax2.text(pd.Timestamp("2026-04-20"), 0.93, "Test", transform=ax2.get_xaxis_transform(), ha="center",
             fontsize=CUERPO * 0.9)
    ax2.set_ylim(0, s["casos_confirmados"].max() / 1000 * 1.12)
    ax2.set_title("(b)", loc="left")
    fig.autofmt_xdate(rotation=0, ha="center")
    fs.finalize(fig, os.path.join(AQUI, "fig1_contexto"))


def _por_horizonte():
    c = pd.read_csv(os.path.join(CMP, "comparacion12_wis_por_horizonte.csv"))
    return c.pivot(index="metodo", columns="h", values="wis_rel_persistencia")


def _componentes():
    """Distancia de PK-ET y del RK-ET dinamico al ensamble por horizonte, con las mismas pruebas que la de los
    comparadores (comparar.contra_ensamble: Wilcoxon por estado-anio con Holm sobre los 24 pares). Se guarda
    en resultados_comparadores/componentes_vs_ensamble.csv y se reutiliza."""
    ruta = os.path.join(CMP, "componentes_vs_ensamble.csv")
    if not os.path.exists(ruta):
        sys.path.insert(0, os.path.join(RAIZ, "benchmark", "comparadores"))
        import comparar
        import comun
        b, r = comparar.cargar_bloques()
        metodos = [m for m in comun.db.METODOS_FINALES if m in set(b["metodo"])] + [comun.BYM2_DLNM, comun.HHH4]
        comparar.contra_ensamble(b, r, metodos, ["PK-ET (Payares cap. 7)", "RK-ET dinamico (equipo + rezagos)"]) \
            .to_csv(ruta, index=False)
    return pd.read_csv(ruta)


def _exceso(ax, series):
    """Exceso de WIS sobre el ensamble por horizonte; marcador lleno si Wilcoxon-Holm p < 0.05."""
    for r, t in series:
        t = t.assign(h=t["h"].astype(int)).sort_values("h")
        c, ls, mk = ESTILO[r]
        ax.plot(t["h"], t["cambio_pct_vs_ensamble"], color=c, ls=ls, lw=1.1, label=NOMBRE[r])
        sig = t["p_wilcoxon_holm"].astype(float) < 0.05
        ax.scatter(t.loc[sig, "h"], t.loc[sig, "cambio_pct_vs_ensamble"], color=c, marker=mk, s=16, zorder=3)
        ax.scatter(t.loc[~sig, "h"], t.loc[~sig, "cambio_pct_vs_ensamble"], facecolor="white", edgecolor=c,
                   marker=mk, s=16, zorder=3, linewidths=0.8)
    ax.axhline(0, color="0.3", lw=0.8, ls=":")
    ax.set_xticks([1, 2, 4, 6, 8, 10, 12])


ORDEN_HORIZONTE = ["Ensamble PK-ET + RK-ET dinamico", "RK-ET dinamico (equipo + rezagos)", "PK-ET (Payares cap. 7)",
                   "Tendencia GBM dinamica", "RK-ET gaussiano (equipo)", "hhh4 (surveillance)",
                   "NB-BYM2 + casos + DLNM (INLA)"]
H_CAJAS = (1, 4, 8, 12)


def _cajas_horizonte():
    """WIS de cada estado-anio relativo a la persistencia a 1, 4, 8 y 12 semanas para los siete metodos de la
    figura 2a, con Friedman (W de Kendall) y letras de Conover-Holm entre esos siete metodos en cada horizonte
    (comparacion_multiple sobre el WIS de cada bloque, como la comparacion final). Se guarda en
    resultados_comparadores/cajas_por_horizonte.csv (una fila por bloque, horizonte y metodo) y
    cajas_por_horizonte_pruebas.csv, y se reutiliza."""
    ruta, ruta_p = (os.path.join(CMP, f"cajas_por_horizonte{s}.csv") for s in ("", "_pruebas"))
    if not (os.path.exists(ruta) and os.path.exists(ruta_p)):
        import dengue_bench as db
        bm = pd.concat([db.cargar_parte_c(os.path.join(B, "resultados_mejoras" + S))["bloques"],
                        db.cargar_parte_c(CMP)["bloques"]], ignore_index=True)
        cajas, pruebas = [], []
        for h in H_CAJAS:
            t, r = db.tablas_comparacion(bm, ORDEN_HORIZONTE + ["Persistencia"], horizontes=[h])["wis"]
            c = db.comparacion_multiple(t[ORDEN_HORIZONTE])
            fr = c["friedman"]
            larga = r[ORDEN_HORIZONTE].stack().rename("wis_rel").reset_index()
            cajas.append(larga.assign(h=h))
            pruebas += [{"h": h, "metodo": m, "rango": fr["rangos"][m], "letras": c["letras"][m],
                         "mediana_rel": r[m].median(), "chi2": fr["chi2"], "W_kendall": fr["W_kendall"],
                         "p_friedman": fr["p_friedman"], "F_quade": c["quade"]["F_quade"], "p_quade": c["quade"]["p_quade"],
                         "n_bloques": len(t)} for m in ORDEN_HORIZONTE]
        pd.concat(cajas, ignore_index=True).to_csv(ruta, index=False)
        pd.DataFrame(pruebas).to_csv(ruta_p, index=False)
    return pd.read_csv(ruta), pd.read_csv(ruta_p)


def fig2():
    """(a) WIS relativo a la persistencia por horizonte; (b) su distribucion entre estados-anio a 1, 4, 8 y 12
    semanas con Friedman y letras de Conover-Holm; (c, d) distancia al ensamble de los comparadores y de sus dos
    componentes."""
    rel = _por_horizonte()
    vs = pd.read_csv(os.path.join(CMP, "comparadores_vs_ensamble.csv"))
    bas = pd.read_csv(os.path.join(CMP, "sensibilidad_bym2_basico.csv"))
    comp = _componentes()
    cajas, pruebas = _cajas_horizonte()
    fs.setup("ml", body_pt=CUERPO, width_in=ANCHO2, aspect=0.80, font="times")
    fig = plt.figure()
    gs = fig.add_gridspec(2, 1, height_ratios=[1.3, 1.0], hspace=0.30)
    arriba = gs[0].subgridspec(1, 2, width_ratios=[1.0, 1.3], wspace=0.22)
    abajo = gs[1].subgridspec(1, 2, wspace=0.22)
    ax1, axb = fig.add_subplot(arriba[0]), fig.add_subplot(arriba[1])
    ax2, ax3 = fig.add_subplot(abajo[0]), fig.add_subplot(abajo[1])
    hs = np.arange(1, 13)
    for m in ORDEN_HORIZONTE:
        c, ls, mk = ESTILO[m]
        ax1.plot(hs, rel.loc[m, hs], color=c, ls=ls, marker=mk, ms=3.0, lw=1.0, label=NOMBRE[m])
    ax1.axhline(1, color="0.3", lw=0.8, ls=":")
    ax1.set_xlabel("Forecast horizon (weeks)")
    ax1.set_ylabel("National WIS relative to persistence")
    ax1.set_xticks([1, 2, 4, 6, 8, 10, 12])
    ax1.legend(fontsize=CUERPO * 0.72, ncol=1, loc="upper right", frameon=False, handlelength=2.2)
    ax1.set_ylim(0.65, 1.95)
    ax1.set_title("(a)", loc="left")
    # (b) una caja por metodo en cada horizonte, bigotes del percentil 5 al 95, eje logaritmico
    k, sep = len(ORDEN_HORIZONTE), 1.6
    centros = []
    for j, h in enumerate(H_CAJAS):
        x0 = j * (k + sep)
        centros.append(x0 + (k - 1) / 2)
        p_h = pruebas[pruebas["h"] == h].set_index("metodo")
        for i, m in enumerate(ORDEN_HORIZONTE):
            c = ESTILO[m][0]
            v = cajas.loc[(cajas["h"] == h) & (cajas["metodo"] == m), "wis_rel"].to_numpy()
            bx = axb.boxplot([v], positions=[x0 + i], widths=0.72, whis=(5, 95), showfliers=False, patch_artist=True,
                             medianprops={"color": "k", "lw": 0.9}, whiskerprops={"color": c, "lw": 0.8},
                             capprops={"color": c, "lw": 0.8}, boxprops={"edgecolor": c, "lw": 0.8})
            bx["boxes"][0].set_facecolor(c); bx["boxes"][0].set_alpha(0.45)
            axb.text(x0 + i, 0.965, p_h.loc[m, "letras"], transform=axb.get_xaxis_transform(), ha="center",
                     va="top", fontsize=CUERPO * 0.6)
        axb.text(centros[-1], 0.035, f"$W$ = {p_h['W_kendall'].iloc[0]:.2f}", transform=axb.get_xaxis_transform(),
                 ha="center", va="bottom", fontsize=CUERPO * 0.7)
    axb.axhline(1, color="0.3", lw=0.8, ls=":")
    axb.set_yscale("log")
    axb.set_ylim(0.3, 14)
    axb.set_yticks([0.5, 1, 2, 4, 8]); axb.set_yticklabels(["0.5", "1", "2", "4", "8"])
    axb.minorticks_off()
    axb.set_xticks(centros); axb.set_xticklabels([str(h) for h in H_CAJAS])
    axb.tick_params(axis="x", length=0)
    axb.set_xlim(-1, centros[-1] + (k + 1) / 2)
    axb.set_xlabel("Forecast horizon (weeks)")
    axb.set_ylabel("State-year WIS relative to persistence")
    axb.set_title("(b)", loc="left")
    series = [(r, vs[(vs["rival"] == r) & (vs["h"] != "todos")]) for r in ("hhh4 (surveillance)", "NB-BYM2 + casos + DLNM (INLA)")]
    series.append(("NB-BYM2 (INLA)", bas[bas["h"] != "todos"]))
    _exceso(ax2, series)
    ax2.set_xlabel("Forecast horizon (weeks)")
    ax2.set_ylabel("Excess WIS over the ensemble (%)")
    ax2.set_ylim(-5, 105)
    ax2.legend(fontsize=CUERPO * 0.72, loc="upper right", frameon=False)
    ax2.set_title("(c)", loc="left")
    _exceso(ax3, [(r, comp[(comp["rival"] == r) & (comp["h"] != "todos")])
                  for r in ("PK-ET (Payares cap. 7)", "RK-ET dinamico (equipo + rezagos)")])
    ax3.set_xlabel("Forecast horizon (weeks)")
    ax3.set_ylabel("Excess WIS over the ensemble (%)")
    ax3.set_ylim(-2, 27)
    ax3.legend(fontsize=CUERPO * 0.72, loc="center right", frameon=False)
    ax3.set_title("(d)", loc="left")
    fig.subplots_adjust(left=0.07, right=0.99, top=0.96, bottom=0.07)
    fs.finalize(fig, os.path.join(AQUI, "fig2_horizonte"))


def _comparacion():
    import dengue_bench as db
    mej = db.cargar_parte_c(os.path.join(B, "resultados_mejoras" + S))
    cmp_c = db.cargar_parte_c(CMP)
    bm = pd.concat([mej["bloques"], cmp_c["bloques"]], ignore_index=True)
    MF = [m for m in db.METODOS_FINALES + ["NB-BYM2 + casos + DLNM (INLA)", "hhh4 (surveillance)"]
          if m in set(bm["metodo"])]
    tablas = db.tablas_comparacion(bm, MF)
    comp = {k: db.comparacion_multiple(v[0]) for k, v in tablas.items()}
    comp["wis_corto"] = db.comparacion_multiple(db.tablas_comparacion(bm, MF, horizontes=range(1, 4))["wis"][0])
    comp["wis_largo"] = db.comparacion_multiple(db.tablas_comparacion(bm, MF, horizontes=range(4, 13))["wis"][0])
    return comp, MF


def fig3():
    """Tablero de rangos medios de Friedman por metrica con letras de Conover-Holm."""
    comp, MF = _comparacion()
    cols = {"wis": "WIS", "mae": "AE of\nmedian", "devianza": "Poisson\ndeviance", "brier": "Brier\nscore",
            "cobertura_90": "90% PI\ncoverage", "ancho_90": "90% PI\nwidth", "wis_corto": "WIS,\n1–3 wk",
            "wis_largo": "WIS,\n4–12 wk"}
    seis = ["wis", "mae", "devianza", "brier", "cobertura_90", "ancho_90"]
    R = pd.DataFrame({k: comp[k]["friedman"]["rangos"] for k in cols})
    R["prom"] = R[seis].mean(axis=1)
    R = R.sort_values("prom")
    fs.setup("ml", body_pt=CUERPO, width_in=ANCHO2, aspect=0.62, font="times")
    fig, ax = plt.subplots()
    k = len(R)
    ax.imshow(R.to_numpy(), cmap="RdYlGn_r", vmin=1, vmax=k, aspect="auto")
    for i, m in enumerate(R.index):
        for j, c in enumerate(R.columns):
            letras = comp[c]["letras"][m] if c in comp else ""
            ax.text(j, i, f"{R.iat[i, j]:.1f}" + (f"\n{letras}" if letras else ""), ha="center", va="center",
                    fontsize=CUERPO * 0.72, linespacing=0.95)
    ax.set_xticks(range(R.shape[1]))
    ax.set_xticklabels(list(cols.values()) + ["Mean\n(6 metrics)"], fontsize=CUERPO * 0.8)
    ax.xaxis.tick_top()
    ax.tick_params(axis="both", length=0)
    ax.set_yticks(range(k)); ax.set_yticklabels([NOMBRE[m] for m in R.index], fontsize=CUERPO * 0.85)
    ax.axvline(5.5, color="k", lw=1.0); ax.axvline(7.5, color="k", lw=1.0)
    ax.minorticks_off()
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    fs.finalize(fig, os.path.join(AQUI, "fig3_rangos"))


def fig4():
    """Costo por fecha de corte y costo contra precision."""
    import dengue_bench as db
    costo = pd.read_csv(os.path.join(CMP, "costo_por_origen.csv"))
    MC = costo.pivot(index="origen", columns="metodo", values="segundos")
    rel = _por_horizonte().mean(axis=1)
    MF = [m for m in db.METODOS_FINALES + ["NB-BYM2 + casos + DLNM (INLA)", "hhh4 (surveillance)"] if m in MC.columns]
    MC = MC[MF].dropna()
    orden = MC.median().sort_values().index.tolist()
    fs.setup("ml", body_pt=CUERPO, width_in=ANCHO2, aspect=0.42, font="times")
    fig, (ax1, ax2) = plt.subplots(1, 2, gridspec_kw={"width_ratios": [1.05, 1]})
    filas = orden[::-1]
    bx = ax1.boxplot([MC[m].to_numpy() for m in filas], vert=False, widths=0.55, patch_artist=True,
                     flierprops={"markersize": 1.5, "alpha": 0.5}, medianprops={"color": "k", "lw": 0.9})
    for caja, m in zip(bx["boxes"], filas):
        caja.set_facecolor(ESTILO.get(m, ("0.7",))[0]); caja.set_alpha(0.55)
    ax1.set_xscale("log")
    ax1.set_yticks(range(1, len(filas) + 1)); ax1.set_yticklabels([NOMBRE[m] for m in filas], fontsize=CUERPO * 0.8)
    ax1.set_xlabel("Seconds per forecast origin")
    ax1.minorticks_off(); ax1.tick_params(axis="y", length=0)
    ax1.set_title("(a)", loc="left")
    med = MC.median()
    puntos = sorted(((med[m], rel[m], m) for m in MF), key=lambda t: t[0])
    frente, mejor = [], np.inf
    for x, y, m in puntos:
        if y < mejor:
            frente.append((x, y)); mejor = y
    ax2.plot(*zip(*frente), color="0.6", lw=0.9, ls="--", zorder=1)
    # (dx, dy en puntos, alineacion horizontal); el grupo de 8 a 12 s se rotula a la derecha, donde no hay datos,
    # escalonado de arriba abajo; la tendencia dinamica (4 s, misma altura que el ensamble) va a la izquierda
    desplaza = {"Tendencia GBM dinamica": (-6, 0, "right"), "RK-ET dinamico (equipo + rezagos)": (6, 5, "left"),
                "RK-ET dinamico (equipo + rezagos) + memoria": (6, -2, "left"),
                "Ensamble PK-ET + RK-ET dinamico": (6, 3, "left"), "Ensamble PK-ET + RK-ET dinamico + memoria": (6, -6, "left"),
                "RK-ET gaussiano (equipo)": (6, 0, "left"), "PK-ET (Payares cap. 7)": (6, 0, "left"),
                "hhh4 (surveillance)": (0, -8, "center"), "NB-BYM2 + casos + DLNM (INLA)": (0, 5, "center"),
                "PK-ET-ED GBM ATA (extension)": (-6, 0, "right"), "Persistencia": (5, 4, "left"),
                "Tendencia GBM-Poisson": (6, 0, "left")}
    for x, y, m in puntos:
        c = ESTILO.get(m, ("0.45",))[0]
        ax2.scatter(x, y, color=c, s=14, zorder=3)
        dx, dy, ha = desplaza.get(m, (5, 3, "left"))
        ax2.annotate(NOMBRE[m], (x, y), textcoords="offset points", xytext=(dx, dy), ha=ha, va="center",
                     fontsize=CUERPO * 0.72)
    ax2.set_xscale("log")
    ax2.axhline(1, color="0.3", lw=0.7, ls=":")
    ax2.set_xlabel("Median seconds per forecast origin")
    ax2.set_ylabel("Mean relative WIS (12 horizons)")
    ax2.set_xlim(2e-4, 3e4)
    ax2.set_ylim(min(rel[m] for m in MF) - 0.035, None)
    ax2.minorticks_off()
    ax2.set_title("(b)", loc="left")
    fig.tight_layout(w_pad=1.2)
    fs.finalize(fig, os.path.join(AQUI, "fig4_costo"))


def fig5():
    """Prueba fuera de muestra 2026: WIS relativo a la persistencia por horizonte."""
    ruta = os.path.join(B, "resultados_comparadores_2026", "parteC_resultados.csv")
    r = pd.read_csv(os.path.join(B, "resultados_prueba2026" + S, "parteC_resultados.csv"))
    if os.path.exists(ruta):
        r = pd.concat([r, pd.read_csv(ruta)], ignore_index=True)
    r = r[r["anio"] == 2026]
    w = r.groupby(["metodo", "h"])["wis"].mean().unstack()
    rel = w / w.loc["Persistencia"]
    fs.setup("ml", body_pt=CUERPO, width_in=ANCHO1, aspect=0.85, font="times")
    fig, ax = plt.subplots()
    hs = np.arange(1, 13)
    lineas = [m for m in ["Ensamble PK-ET + RK-ET dinamico", "PK-ET (Payares cap. 7)", "RK-ET dinamico (equipo + rezagos)",
                          "Tendencia GBM dinamica", "hhh4 (surveillance)", "NB-BYM2 + casos + DLNM (INLA)"]
              if m in rel.index]
    for m in lineas:
        c, ls, mk = ESTILO[m]
        ax.plot(hs, rel.loc[m, hs], color=c, ls=ls, marker=mk, ms=3.0, lw=1.0, label=NOMBRE[m])
    ax.axhline(1, color="0.3", lw=0.8, ls=":")
    ax.set_xlabel("Forecast horizon (weeks)")
    ax.set_ylabel("WIS relative to persistence, 2026")
    ax.set_xticks([1, 2, 4, 6, 8, 10, 12])
    ax.legend(fontsize=CUERPO * 0.72, ncol=2, loc="upper left", frameon=False)
    # techo con espacio para la leyenda sobre la curva mas alta
    ax.set_ylim(0.7, np.ceil((rel.loc[lineas, hs].to_numpy().max() + 0.15) * 20) / 20)
    fig.tight_layout()
    fs.finalize(fig, os.path.join(AQUI, "fig5_prueba2026"))


# Semanas de fin de anio que nunca se completan en los archivos publicados (ultimo corte de cada temporada)
SEMANAS_CORTAS = {2022: (51, 52), 2023: (51, 52), 2024: (49, 50, 51, 52), 2025: (52,)}


def fig6():
    """Abanicos del ensamble a la manera de la figura 2 de Ray et al. (2023): la serie observada con los
    pronosticos de fechas de corte espaciadas. (a) Guadalajara en el brote de 2024: pronosticos a 1-12 semanas
    cada diez semanas, intervalos de 50 y 90 %. (b) Culiacan de 2022 a la prueba de 2026: pronosticos a 1-4
    semanas cada cuatro semanas desde el primer corte, como Ray et al., con intervalos de 50, 90 y 95 %; su eje
    se corta arriba para que se vea la serie, y la leyenda dice hasta donde llegan los intervalos cortados."""
    import matplotlib.dates as mdates
    import dengue_bench as db
    e = pd.read_csv(os.path.join(B, "resultados_prueba2026" + S, "parteC_ejemplos.csv"), dtype={"cvegeo": str})
    e = e[e["metodo"] == "Ensamble PK-ET + RK-ET dinamico"].copy()
    e["fecha"] = [pd.Timestamp(db.fecha_semana_epi(a, w)) for a, w in zip(e["anio_obj"], e["semana_obj"])]
    fs.setup("matlab", body_pt=CUERPO, width_in=ANCHO2, aspect=0.66, font="times")
    fig, (ax1, ax2) = plt.subplots(2, 1, gridspec_kw={"height_ratios": [1, 1.15]})
    # (eje, municipio, anios, horizonte maximo, cada cuantos cortes, primer corte, bandas, titulo)
    bandas2 = [("q05", "q95", 0.15, "90% PI"), ("q25", "q75", 0.32, "50% PI")]
    bandas3 = [("q025", "q975", 0.10, "95% PI")] + bandas2
    paneles = [(ax1, "14039", [2024], 12, 5, 2, bandas2, "(a) Guadalajara, Jalisco, 2024: 1–12 weeks ahead"),
               (ax2, "25006", [2022, 2023, 2024, 2025, 2026], 4, 2, 0, bandas3,
                "(b) Culiacán, Sinaloa, 2022–2026: 1–4 weeks ahead")]
    for ax, cve, anios, hmax, paso, inicio, bandas, titulo in paneles:
        t = e[(e["cvegeo"] == cve) & e["anio"].isin(anios) & (e["h"] <= hmax)]
        obs = e[(e["cvegeo"] == cve) & e["anio"].isin(anios)].groupby(["fecha", "anio_obj", "semana_obj"])["observado"] \
            .first().reset_index().sort_values("fecha")
        for k, T in enumerate(sorted(t["origen"].unique())[inicio::paso]):
            f = t[t["origen"] == T].sort_values("h")
            for inf, sup, alfa, nombre in bandas:
                ax.fill_between(f["fecha"], f[inf], f[sup], color="#D62728", alpha=alfa, lw=0,
                                label=nombre if k == 0 else None)
            ax.plot(f["fecha"], f["q50"], color="#D62728", lw=1.0, label="Median" if k == 0 else None)
        ax.plot(obs["fecha"], obs["observado"], color="k", lw=0.8, label="Observed")
        corta = np.array([w in SEMANAS_CORTAS.get(a, ()) for a, w in zip(obs["anio_obj"], obs["semana_obj"])])
        ax.plot(obs.loc[corta, "fecha"], obs.loc[corta, "observado"], "o", mfc="white", mec="k", ms=3.0, mew=0.7,
                label="Incomplete year-end week")
        ax.set_ylabel("Weekly confirmed cases")
        ax.set_title(titulo, loc="left")
        ax.margins(x=0.01)
        ax.set_ylim(bottom=0)
    ax1.legend(fontsize=CUERPO * 0.75, loc="upper left", frameon=True)
    ax1.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 3, 5, 7, 9, 11)))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax1.set_xlabel("Epidemiological week of 2024")
    # Eje de (b) cortado a 2.3 veces el maximo observado; el pico de las bandas cortadas va en la leyenda
    t2 = e[(e["cvegeo"] == "25006") & (e["h"] <= 4)]
    t2 = t2[t2["origen"].isin(sorted(t2["origen"].unique())[0::2])]
    tope = 2.3 * t2["observado"].max()
    ax2.set_ylim(0, tope)
    cuando = t2.loc[t2["q975"].idxmax(), "fecha"].strftime("%b %Y")
    ax2.plot([], [], " ", label=f"Axis cut at {tope:.0f}; upper limits reach\n{t2['q95'].max():.0f} (90%) and "
                                f"{t2['q975'].max():.0f} (95%) in {cuando}")
    ax2.legend(fontsize=CUERPO * 0.72, loc="upper left", frameon=True, ncol=2)
    inicio_prueba = pd.Timestamp(db.fecha_semana_epi(2026, 1))
    ax2.axvline(inicio_prueba, color="0.3", lw=0.8, ls="--")
    # Solo el rotulo del periodo de prueba: a la izquierda de la linea las bandas de 2025 llegan al borde
    ax2.text(inicio_prueba + pd.Timedelta(days=12), 0.95, "Test", transform=ax2.get_xaxis_transform(),
             ha="left", va="top", fontsize=CUERPO * 0.8)
    ax2.xaxis.set_major_locator(mdates.YearLocator())
    ax2.xaxis.set_minor_locator(mdates.MonthLocator(bymonth=(4, 7, 10)))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax2.set_xlabel("Epidemiological week")
    fig.tight_layout(h_pad=1.0)
    fs.finalize(fig, os.path.join(AQUI, "fig6_abanicos"))


# Estados de cada mapa del retraso: (clave, nombre, posicion de la etiqueta en lon, lat). Las etiquetas que caen
# en el mar (EN_EL_MAR) llevan una linea hasta el centro del estado.
PACIFICO = [("02", "BC", (-115.7, 30.6)), ("03", "BCS", (-114.6, 24.6)), ("26", "Son.", (-110.4, 29.5)),
            ("25", "Sin.", (-106.6, 25.6)), ("18", "Nay.", (-108.7, 21.7)), ("14", "Jal.", (-103.9, 20.6)),
            ("06", "Col.", (-105.9, 17.9)), ("16", "Mich.", (-101.6, 19.2)), ("12", "Gro.", (-100.9, 17.6)),
            ("20", "Oax.", (-96.6, 16.2)), ("07", "Chis.", (-91.5, 16.7))]
GOLFO = [("30", "Ver.", (-94.6, 20.4)), ("27", "Tab.", (-92.8, 18.4)), ("04", "Camp.", (-90.4, 19.0)),
         ("31", "Yuc.", (-89.2, 20.9)), ("23", "Q. Roo", (-87.9, 19.6)), ("07", "Chis.", (-92.5, 16.2)),
         ("20", "Oax.", (-96.7, 16.9)), ("21", "Pue.", (-98.2, 18.6)), ("13", "Hgo.", (-98.8, 20.6))]
EN_EL_MAR = {"03", "18", "06", "30"}


def _mascaras_estatales(geo, ventana, paso=0.025):
    """Rejilla de la ventana con la clave de estado de cada celda (punto en poligono de los municipios), para
    trazar las fronteras estatales sin unir poligonos."""
    from matplotlib.path import Path
    import dengue_bench as db
    x0, x1, y0, y1 = ventana
    xs, ys = np.arange(x0, x1, paso), np.arange(y0, y1, paso)
    X, Y = np.meshgrid(xs, ys)
    clave = np.zeros(X.shape, int)
    for c, txt in zip(geo["cvegeo"], geo["anillos"]):
        for a in db._anillos(txt):
            if a[:, 0].max() < x0 or a[:, 0].min() > x1 or a[:, 1].max() < y0 or a[:, 1].min() > y1:
                continue
            j = (xs >= a[:, 0].min()) & (xs <= a[:, 0].max())
            i = (ys >= a[:, 1].min()) & (ys <= a[:, 1].max())
            if not j.any() or not i.any():
                continue
            sub = np.ix_(i, j)
            dentro = Path(a).contains_points(np.column_stack([X[sub].ravel(), Y[sub].ravel()])).reshape(X[sub].shape)
            bloque = clave[sub]
            bloque[dentro] = int(c[:2])
            clave[sub] = bloque
    # Los poligonos municipales no comparten vertices: las rendijas entre ellos (y los lagos) quedan sin clave y
    # dibujarian puntos. Se rellenan con el estado mas cercano los huecos cerrados y las celdas a una celda de tierra.
    from scipy import ndimage
    huecos, n = ndimage.label(clave == 0)
    borde = set(np.unique(np.concatenate([huecos[0], huecos[-1], huecos[:, 0], huecos[:, -1]])))
    cerrado = np.isin(huecos, [k for k in range(1, n + 1) if k not in borde])
    dist, (iy, ix) = ndimage.distance_transform_edt(clave == 0, return_indices=True)
    rellena = (clave == 0) & (cerrado | (dist <= 1.0))
    clave[rellena] = clave[iy[rellena], ix[rellena]]
    return X, Y, clave


def fig7():
    """Mapas de la completitud por estado a 2, 4 y 7 semanas antes de la entrega: costa del Pacifico (de la
    peninsula de Baja California a Chiapas) y Golfo de Mexico con la peninsula de Yucatan y sus vecinos.
    Columna de 2 semanas con todos los rotulos; en las otras solo se rotulan los estados abajo de 95 %."""
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import TwoSlopeNorm
    import dengue_bench as db
    ent = pd.read_csv(os.path.join(B, "resultados_robustez", "completitud_notificacion_entidad.csv"),
                      dtype={"entidad": str})
    comp = ent.pivot(index="entidad", columns="rezago", values="completitud").clip(upper=1.0)
    valido = ent[ent["rezago"] == 2].set_index("entidad")["finales"] >= 50
    nac = pd.read_csv(os.path.join(B, "resultados_robustez", "completitud_notificacion.csv")).set_index("rezago")
    geo = pd.read_csv(os.path.join(RAIZ, "benchmark", "municipios_geometria.csv"), dtype={"cvegeo": str})
    geo["cvegeo"] = geo["cvegeo"].str.zfill(5)
    coord = pd.read_csv(os.path.join(RAIZ, "benchmark", "municipios_coordenadas.csv"), dtype={"cvegeo": str})
    coord["est"] = coord["cvegeo"].str.zfill(5).str[:2]
    centro = coord.groupby("est")[["lon", "lat"]].mean()  # destino de las lineas de las etiquetas en el mar
    anillos = [(c[:2], a) for c, txt in zip(geo["cvegeo"], geo["anillos"]) for a in db._anillos(txt)]
    norma = TwoSlopeNorm(vmin=0.15, vcenter=float(nac.loc[2, "completitud"]), vmax=1.0)
    cmap = plt.get_cmap("RdYlBu")
    REZAGOS = [2, 4, 7]
    ventanas = [((-118.6, -90.2, 14.3, 33.2), PACIFICO, "Pacific coast"),
                ((-100.6, -86.5, 13.9, 23.6), GOLFO, "Gulf of Mexico and\nYucatán Peninsula")]
    fs.setup("ml", body_pt=CUERPO, width_in=ANCHO2, aspect=0.60, font="times")
    fig, axes = plt.subplots(2, 3)
    for fila, (ventana, estados, region) in enumerate(ventanas):
        foco = {c for c, _, _ in estados}
        X, Y, clave = _mascaras_estatales(geo, ventana)
        for col, rez in enumerate(REZAGOS):
            ax = axes[fila, col]
            colores = []
            for e, a in anillos:
                c = (cmap(norma(comp.loc[e, rez])) if valido.get(e, False) and np.isfinite(comp.loc[e, rez])
                     else (0.85, 0.85, 0.85, 1))
                colores.append(c if e in foco else tuple(0.45 * np.array(c[:3]) + 0.55) + (1,))
            ax.add_collection(PolyCollection([a for _, a in anillos], facecolors=colores, edgecolors=colores,
                                             linewidths=0.1))
            for e in np.unique(clave[clave > 0]):
                en_foco = f"{e:02d}" in foco
                ax.contour(X, Y, (clave == e).astype(float), levels=[0.5], colors="0.25" if en_foco else "0.6",
                           linewidths=0.5 if en_foco else 0.25)
            for c, abrev, (x, y) in estados:
                v = comp.loc[c, rez] if c in comp.index else np.nan
                if col > 0 and not (valido.get(c, False) and v < 0.95):
                    continue
                txt = f"{abrev} {100 * v:.0f}%" if valido.get(c, False) else f"{abrev} (n<50)"
                mar = c in EN_EL_MAR and col == 0
                ax.annotate(txt, (centro.loc[c, "lon"], centro.loc[c, "lat"]) if mar else (x, y), xytext=(x, y),
                            ha="center", va="center", fontsize=CUERPO * 0.58, zorder=5,
                            arrowprops={"arrowstyle": "-", "lw": 0.4, "color": "0.2", "shrinkA": 0, "shrinkB": 1}
                            if mar else None,
                            bbox={"boxstyle": "round,pad=0.08", "fc": "white", "ec": "none", "alpha": 0.75})
            ax.set_xlim(ventana[0], ventana[1]); ax.set_ylim(ventana[2], ventana[3])
            ax.set_aspect(1.0 / np.cos(np.deg2rad(np.mean(ventana[2:]))))
            ax.set_xticks([]); ax.set_yticks([])
            ax.minorticks_off()
            for sp in ax.spines.values():
                sp.set_linewidth(0.5)
            ax.set_title(f"({'abcdef'[3 * fila + col]}) {rez} weeks before release", loc="left",
                         fontsize=CUERPO * 0.85)
            if col == 0:
                ax.set_ylabel(region, fontsize=CUERPO * 0.85)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.95, bottom=0.17, wspace=0.04, hspace=0.18)
    cax = fig.add_axes([0.2, 0.08, 0.6, 0.025])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norma, cmap=cmap), cax=cax, orientation="horizontal")
    cb.set_ticks([0.2, 0.3, 0.4, float(nac.loc[2, "completitud"]), 0.7, 0.8, 0.9, 1.0])
    cb.set_ticklabels(["20", "30", "40", "52", "70", "80", "90", "100"])
    cb.minorticks_off()
    cb.set_label("Confirmed cases of the week already visible in the release (%)", fontsize=CUERPO * 0.85)
    fs.finalize(fig, os.path.join(AQUI, "fig7_mapas_retraso"))


def figC():
    """Apendice C: GBM contra RF por estado-anio, la version en ingles de comparar_gbm_rf_cajas.py."""
    sys.path.insert(0, AQUI)
    import comparar_gbm_rf_cajas as cgr
    cgr.figura(*cgr.calcular(cgr.cargar()), "en")


def figGA():
    """Resumen grafico (Acta Tropica: archivo aparte, >= 1328 px de ancho, legible a 13 cm). Se lee de izquierda
    a derecha: datos, metodo y resultado, con los dos hallazgos principales abajo."""
    import dengue_bench as db
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import LogNorm
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    cuerpo = 8
    d = pd.read_csv(os.path.join(B, "Dengue_weekly_municipio_latest_unificado.csv"), dtype={"cvegeo": str},
                    usecols=["cvegeo", "anio", "casos_confirmados", "poblacion_total"])
    d["cvegeo"] = d["cvegeo"].str.zfill(5)
    v = d[d["anio"].between(2022, 2025)].groupby("cvegeo").agg(y=("casos_confirmados", "sum"),
                                                               n=("poblacion_total", "mean"))
    inc = 1e5 * v["y"] / v["n"]
    geo = pd.read_csv(os.path.join(RAIZ, "benchmark", "municipios_geometria.csv"), dtype={"cvegeo": str})
    geo["cvegeo"] = geo["cvegeo"].str.zfill(5)
    rel = _por_horizonte()
    fs.setup("ml", body_pt=cuerpo, width_in=13 / 2.54, aspect=6.2 / 13, font="times")
    fig = plt.figure()
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.05, 1.15], wspace=0.30, left=0.01, right=0.985, top=0.87,
                          bottom=0.30)
    # (1) datos: mapa de incidencia acumulada
    ax = fig.add_subplot(gs[0])
    polis, vals = [], []
    for c, txt in zip(geo["cvegeo"], geo["anillos"]):
        for anillo in db._anillos(txt):
            polis.append(anillo)
            vals.append(inc.get(c, np.nan))
    vals = np.array(vals)
    cero = ~(vals > 0)
    ax.add_collection(PolyCollection([p for p, z in zip(polis, cero) if z], facecolor="0.88", edgecolor="0.6",
                                     linewidth=0.03))
    norma = LogNorm(vmin=1, vmax=np.nanpercentile(vals[~cero], 99.5))
    ax.add_collection(PolyCollection([p for p, z in zip(polis, cero) if not z], array=vals[~cero], cmap="YlOrRd",
                                     norm=norma, edgecolor="0.5", linewidth=0.03))
    ax.set_xlim(-118.5, -86.5); ax.set_ylim(14.3, 33.0); ax.set_aspect(1.0 / np.cos(np.deg2rad(23.5)))
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.text(0.5, -0.06, "Weekly confirmed dengue cases,\npopulation, and climate, 2020–2026",
            transform=ax.transAxes, ha="center", va="top", fontsize=cuerpo * 0.85)
    # (2) metodo: los dos componentes se suman en el ensamble
    axm = fig.add_subplot(gs[1])
    axm.set_xlim(0, 1); axm.set_ylim(0, 1); axm.axis("off")
    cajas = [((0.5, 0.86), "Space–time Poisson kriging\nof recent incidence", "#0072BD"),
             ((0.5, 0.52), "Random-forest trend with climate\nand recent cases, plus kriging", "#7E2F8E"),
             ((0.5, 0.11), "Ensemble with weights learned\nonline for each horizon", "#D62728")]
    for (x, y), texto, col in cajas:
        axm.add_patch(FancyBboxPatch((x - 0.48, y - 0.11), 0.96, 0.22, boxstyle="round,pad=0.0,rounding_size=0.04",
                                     facecolor=col, alpha=0.13, edgecolor=col, lw=0.9, transform=axm.transAxes))
        axm.text(x, y, texto, ha="center", va="center", fontsize=cuerpo * 0.82, transform=axm.transAxes)
    axm.text(0.5, 0.69, "+", ha="center", va="center", fontsize=cuerpo * 1.3, color="0.3", transform=axm.transAxes)
    axm.add_patch(FancyArrowPatch((0.5, 0.40), (0.5, 0.225), arrowstyle="-|>", mutation_scale=8, color="0.3", lw=0.9,
                                  transform=axm.transAxes))
    # (3) resultado: WIS relativo a la persistencia por horizonte
    axr = fig.add_subplot(gs[2])
    hs = np.arange(1, 13)
    for m, txt in (("Ensamble PK-ET + RK-ET dinamico", "Ensemble"), ("hhh4 (surveillance)", "hhh4"),
                   ("NB-BYM2 + casos + DLNM (INLA)", "NB-BYM2")):
        c, ls, _ = ESTILO[m]
        axr.plot(hs, rel.loc[m, hs], color=c, ls=ls, lw=1.2 if txt == "Ensemble" else 1.0)
    axr.axhline(1, color="0.35", lw=0.8, ls=":")
    axr.text(12.0, 1.02, "Persistence", ha="right", va="bottom", fontsize=cuerpo * 0.8, color="0.3")
    axr.text(3.5, 0.75, "Ensemble", ha="center", va="top", fontsize=cuerpo * 0.85, color=ESTILO["Ensamble PK-ET + RK-ET dinamico"][0])
    axr.text(2.3, 1.56, "NB-BYM2", ha="left", va="center", fontsize=cuerpo * 0.85, color=ESTILO["NB-BYM2 + casos + DLNM (INLA)"][0])
    axr.text(1.6, 1.17, "hhh4", ha="left", va="bottom", fontsize=cuerpo * 0.85, color=ESTILO["hhh4 (surveillance)"][0])
    axr.set_xlim(0.6, 12.4); axr.set_ylim(0.6, 1.8)
    axr.set_xticks([1, 4, 8, 12])
    axr.set_xlabel("Forecast horizon (weeks)", fontsize=cuerpo * 0.85, labelpad=1)
    axr.set_ylabel("WIS relative to persistence", fontsize=cuerpo * 0.85, labelpad=2)
    axr.tick_params(labelsize=cuerpo * 0.8)
    # titulos a la misma altura, centrados sobre cada panel
    fig.canvas.draw()
    for a, titulo in ((ax, "2,191 municipalities of Mexico"), (axm, "Forecasting ensemble"),
                      (axr, "104 forecast dates, 2022–2025")):
        caja = a.get_position()
        fig.text((caja.x0 + caja.x1) / 2, 0.95, titulo, ha="center", va="center", fontsize=cuerpo)
    fig.text(0.5, 0.095, "Ensemble WIS 20–24% lower than hhh4 and NB-BYM2, at 12 s per forecast date against 56–98 s\n"
             "Reporting delay hides 95% of the latest week; a simple nowcast returns the ensemble to first place",
             ha="center", va="center", fontsize=cuerpo * 0.88, linespacing=1.5)
    fs.finalize(fig, os.path.join(AQUI, "resumen_grafico"))


if __name__ == "__main__":
    pedidas = sys.argv[1:] or ["fig1", "fig2", "fig3", "fig4", "fig5", "fig6", "fig7", "figC", "figGA"]
    for nombre in pedidas:
        print("==", nombre, flush=True)
        globals()[nombre]()
