"""NB-BYM2 y hhh4 en el escenario de retraso de notificacion de la robustez (protocolo reducido: origenes cada 4
semanas en 2022-2025, horizontes 1, 4, 8 y 12), para la tabla de robustez del articulo.

Mismo tratamiento que los metodos del equipo en run_robustez.py: los modelos se ajustan con los datos consolidados
(no se reentrenan con datos retrasados) y solo cambia lo que ven en el origen T. Los casos de las semanas T, ..., T - 5
se adelgazan binomialmente con la curva de completitud de resultados_robustez/completitud_notificacion.csv, con el
mismo generador, la misma semilla y el mismo orden de sorteos que benchmark_multihorizonte (_vista_con_retraso), asi
que los comparadores ven exactamente los mismos casos adelgazados que los metodos del equipo. NB-BYM2 recalcula con
ellos la tasa de 4 semanas del municipio y de sus vecinos; hhh4 arranca sus trayectorias en los casos adelgazados de T.
La verdad con que se evalua y la calibracion en linea del cono siguen usando los datos consolidados.

Pasos (con DENGUE_TRABAJO en una carpeta local y DENGUE_PASO=4):
  python ../comparadores/preparar_entradas.py --cada-bym2 8 --cada-hhh4 2
  python ../comparadores/preparar_dlnm.py --cada 8
  python retraso_comparadores.py preparar          # escribe <trabajo>/retraso/Yr_<T>.bin
  Rscript ../comparadores/bym2_dlnm_inla.R "$DENGUE_TRABAJO" 8 200   # con <trabajo>/retraso/ escribe tambien
  Rscript ../comparadores/hhh4_surveillance.R "$DENGUE_TRABAJO" 1000  #   salidas/<modelo>_retraso/
  python retraso_comparadores.py evaluar           # escribe en resultados_robustez_rf/
Nowcast (escenario 'retraso con nowcast'): en otra carpeta de trabajo con las mismas entradas y el archivo vacio
solo_retraso, 'preparar --nowcast' escribe los casos visibles divididos entre la completitud de su semana; los dos
scripts de R escriben entonces solo salidas/<modelo>_retraso/, y 'evaluar' con DENGUE_TRABAJO_NOWCAST=<esa carpeta>
agrega el escenario.
Salidas: robustez_comparadores_bloques.csv (WIS por origen, escenario, metodo y horizonte) y
robustez_comparadores_resumen.csv (como robustez_resumen.csv: WIS, cambio frente al base y Wilcoxon por origen).
"""
import os
import sys

RAIZ = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path[:0] = [os.path.join(RAIZ, "benchmark"), os.path.join(RAIZ, "benchmark", "comparadores")]
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

import comun  # noqa: E402
import evaluar  # noqa: E402

db = comun.db
B = comun.B
HORIZONTES = (1, 4, 8, 12)
REZAGOS = 6
RUTA_CURVA = os.path.join(B, "resultados_robustez", "completitud_notificacion.csv")
SALIDA = os.path.join(B, "resultados_robustez" + os.environ.get("DENGUE_SUFIJO_ROBUSTEZ", "_rf"))
MODELOS = {comun.BYM2_DLNM: "bym2_dlnm", comun.HHH4: "hhh4"}


def curva():
    """Completitud de las semanas T, T - 1, ..., T - 5 (rezagos 1 a 6), redondeada como en run_robustez.py."""
    c = pd.read_csv(RUTA_CURVA).sort_values("rezago")
    return tuple(c.loc[c["rezago"].between(1, REZAGOS), "completitud"].round(3))


def contexto():
    semanal, cfg, ctx, anios, ejemplos = comun.cargar()
    assert cfg.paso_origen == 4, "correr con DENGUE_PASO=4 (protocolo reducido de la robustez)"
    cfg.horizontes = HORIZONTES
    return semanal, cfg, ctx, anios, ejemplos


def preparar():
    _, cfg, ctx, anios, _ = contexto()
    retraso = curva()
    print("completitud de T, T-1, ..., T-5:", retraso)
    carpeta = os.path.join(comun.CARPETA_TRABAJO, "retraso")
    os.makedirs(carpeta, exist_ok=True)
    nm, G = ctx["Ym"].shape
    cero = np.zeros((nm, G))
    rng = np.random.default_rng(cfg.semilla + 7)          # rng_retraso de benchmark_multihorizonte
    d = ctx["d"]
    n = 0
    for anio in anios:                                    # mismo orden de origenes que benchmark_multihorizonte
        g_ini = int(d.loc[d["anio"] == anio, "g"].min())
        g_fin = int(d.loc[d["anio"] == anio, "g"].max())
        for T in range(g_ini - 1, g_fin, cfg.paso_origen):
            Yo, _, _ = db._vista_con_retraso(ctx, cero, cero, None, T, retraso, rng, nowcast="--nowcast" in sys.argv)
            # semanas T - 5, ..., T en orden, (semana, municipio)
            Yo[:, T - REZAGOS + 1:T + 1].T.astype(np.float64).tofile(os.path.join(carpeta, f"Yr_{T}.bin"))
            n += 1
    print(f"{n} origenes -> {carpeta}")


def evaluar_escenarios():
    _, cfg, ctx, anios, _ = contexto()
    filas, res = [], []
    escenarios = [("base", "", comun.CARPETA_TRABAJO), ("retraso de notificacion", "_retraso", comun.CARPETA_TRABAJO)]
    if os.environ.get("DENGUE_TRABAJO_NOWCAST"):
        escenarios.append(("retraso con nowcast", "_retraso", os.environ["DENGUE_TRABAJO_NOWCAST"]))
    for escenario, sufijo, trabajo in escenarios:
        fuentes = {m: evaluar.lector_r(clave + sufijo, os.path.join(trabajo, "salidas", clave + sufijo))
                   for m, clave in MODELOS.items()}
        ev = evaluar.evaluar(ctx, cfg, anios, fuentes, nativa=False, guardar_residuos=())
        b = ev["bloques"]
        filas.append(b[b["tipo"] == "origen"].assign(escenario=escenario))
        res.append(ev["resultados"].assign(escenario=escenario))
    bloques = pd.concat(filas, ignore_index=True)
    r = pd.concat(res, ignore_index=True).groupby(["escenario", "metodo", "h"], as_index=False)["wis"].mean()
    base = r[r["escenario"] == "base"].set_index(["metodo", "h"])["wis"]
    r["cambio_pct"] = 100 * (r["wis"] / base.reindex(pd.MultiIndex.from_frame(r[["metodo", "h"]])).to_numpy() - 1)
    piv = bloques.pivot_table(index=["metodo", "h", "origen"], columns="escenario", values="wis")
    pruebas = []
    for (metodo, h), dd in piv.groupby(level=["metodo", "h"]):
        for esc in [e for e in piv.columns if e != "base"]:
            dif = (dd[esc] - dd["base"]).dropna()
            pruebas.append({"escenario": esc, "metodo": metodo, "h": h, "origenes": len(dif),
                            "frac_origenes_peor": float((dif > 0).mean()), "p_wilcoxon": wilcoxon(dif).pvalue})
    r = r.merge(pd.DataFrame(pruebas), on=["escenario", "metodo", "h"], how="left")
    os.makedirs(SALIDA, exist_ok=True)
    bloques.to_csv(os.path.join(SALIDA, "robustez_comparadores_bloques.csv"), index=False)
    r.to_csv(os.path.join(SALIDA, "robustez_comparadores_resumen.csv"), index=False)
    pd.set_option("display.width", 200)
    print(r.pivot_table(index="metodo", columns=["escenario", "h"], values="wis").round(3).to_string())
    print(r[r["escenario"] != "base"].pivot_table(index="metodo", columns="h", values="cambio_pct").round(1).to_string())


if __name__ == "__main__":
    {"preparar": preparar, "evaluar": evaluar_escenarios}[sys.argv[1]]()
