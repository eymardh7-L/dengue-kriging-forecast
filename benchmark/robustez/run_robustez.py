"""Robustez de la Parte C para el articulo: los cinco escenarios (base, subregistro, municipios sin
reportar, clima con ruido y retraso de notificacion) con los mismos metodos de la comparacion final
(tendencia dinamica, memoria y ensambles), 2022-2025, origen cada 4 semanas, horizontes 1, 4, 8 y 12.

La curva de completitud del escenario de retraso se lee de resultados_robustez/completitud_notificacion.csv
(la escribe estimar_completitud.py con las entregas semanales de la DGE). Si no existe, el escenario se omite.

Uso: python run_robustez.py [--rapido] [--solo ESCENARIO]
  --rapido: solo 2024, horizontes 1 y 4, origen cada 12 semanas.
  --solo ESCENARIO: corre solo ese escenario y reemplaza sus filas en los csv ya guardados (los demas se conservan).
Salida: resultados_robustez/robustez_escenarios.csv (por escenario, anio, metodo y horizonte), robustez_bloques.csv
(por semana de origen) y robustez_resumen.csv (WIS relativo a la persistencia, cambio frente al escenario base y
prueba de Wilcoxon por pares con los origenes como bloques)."""
import os
import sys
import time
import warnings

RAIZ = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))   # raiz del repositorio (codigo)
B = os.environ.get("DENGUE_BASE") or RAIZ   # datos: el panel y las carpetas resultados_* (DATA.md)
sys.path.insert(0, os.path.join(RAIZ, "benchmark"))
import pandas as pd  # noqa: E402

import dengue_bench as db  # noqa: E402

warnings.simplefilter("ignore")
# DENGUE_TENDENCIA=rf corre todo con bosques aleatorios y escribe en la carpeta con sufijo _rf
TENDENCIA = os.environ.get("DENGUE_TENDENCIA", "gbm")
SUFIJO = "" if TENDENCIA == "gbm" else f"_{TENDENCIA}"
CARPETA_SALIDA = os.path.join(B, "resultados_robustez" + SUFIJO)
# La curva de completitud no depende del aprendiz: se lee siempre de resultados_robustez/
RUTA_CURVA = os.path.join(B, "resultados_robustez", "completitud_notificacion.csv")
RAPIDO = "--rapido" in sys.argv
SOLO = sys.argv[sys.argv.index("--solo") + 1] if "--solo" in sys.argv else None
os.makedirs(CARPETA_SALIDA, exist_ok=True)

panel = db.cargar_panel(os.path.join(B, "Dengue_weekly_municipio_latest_unificado.csv"))
geo = pd.read_csv(os.path.join(RAIZ, "benchmark", "municipios_coordenadas.csv"), dtype={"cvegeo": str})
disc = pd.read_csv(os.path.join(RAIZ, "benchmark", "municipios_discretizacion.csv"), dtype={"cvegeo": str})
geo["cvegeo"] = geo["cvegeo"].str.zfill(5)
disc["cvegeo"] = disc["cvegeo"].str.zfill(5)
cfg = db.Config()
cfg.modelo_tendencia = TENDENCIA

escenarios = dict(db.ESCENARIOS_ROBUSTEZ)
if os.path.exists(RUTA_CURVA):
    # En el origen T la ultima semana completa es T, que en la curva es el rezago 1 (el rezago 0 es la semana
    # incompleta del corte de la base). Se toman los rezagos 1 a 6; de ahi en adelante la curva ya es plana.
    curva = pd.read_csv(RUTA_CURVA).sort_values("rezago")
    completitud = tuple(curva.loc[curva["rezago"].between(1, 6), "completitud"].round(3))
    escenarios["retraso de notificacion"] = ("retraso", completitud)
    # Mismo retraso con un nowcast simple: los casos visibles se dividen entre la completitud de su semana
    escenarios["retraso con nowcast"] = ("retraso_nowcast", completitud)
    print("curva de completitud (semanas T, T-1, ..., T-5):", completitud, flush=True)
else:
    print(f"Aviso: no existe {RUTA_CURVA}; el escenario de retraso se omite.", flush=True)

anios, horizontes, paso = ((2024,), (1, 4), 12) if RAPIDO else ((2022, 2023, 2024, 2025), (1, 4, 8, 12), 4)
sufijo = "_rapido" if RAPIDO else ""
ruta_esc = os.path.join(CARPETA_SALIDA, f"robustez_escenarios{sufijo}.csv")
ruta_blo = os.path.join(CARPETA_SALIDA, f"robustez_bloques{sufijo}.csv")
if SOLO:
    escenarios = {SOLO: escenarios[SOLO]}
t0 = time.time()
rob, bloques = db.experimento_robustez(panel, geo, cfg, disc, escenarios=escenarios, anios=anios, horizontes=horizontes,
                                       paso=paso, con_bloques=True, dinamica=True, memoria=True, ensambles=db.ENSAMBLES)
print(f"robustez {'de ' + SOLO if SOLO else 'completa'}: {(time.time() - t0) / 60:.0f} min", flush=True)
if SOLO and os.path.exists(ruta_esc):
    previo = pd.read_csv(ruta_esc)
    rob = pd.concat([previo[previo["escenario"] != SOLO], rob], ignore_index=True)
    previo = pd.read_csv(ruta_blo)
    bloques = pd.concat([previo[previo["escenario"] != SOLO], bloques], ignore_index=True)
rob.to_csv(ruta_esc, index=False)
bloques.to_csv(ruta_blo, index=False)

# Resumen: WIS por escenario, relativo a la persistencia del mismo escenario, cambio frente al base y prueba de
# Wilcoxon por pares (escenario contra base, con las semanas de origen como bloques).
from scipy.stats import wilcoxon  # noqa: E402

r = rob.groupby(["escenario", "metodo", "h"], as_index=False)["wis"].mean()
pers = r[r["metodo"] == "Persistencia"].set_index(["escenario", "h"])["wis"]
r["wis_relativo"] = r["wis"] / pers.reindex(pd.MultiIndex.from_frame(r[["escenario", "h"]])).to_numpy()
base = r[r["escenario"] == "base"].set_index(["metodo", "h"])["wis"]
r["cambio_pct"] = 100 * (r["wis"] / base.reindex(pd.MultiIndex.from_frame(r[["metodo", "h"]])).to_numpy() - 1)
piv = bloques.pivot_table(index=["metodo", "h", "origen"], columns="escenario", values="wis")
pruebas = []
for (metodo, h), d in piv.groupby(level=["metodo", "h"]):
    for esc in piv.columns:
        if esc == "base":
            continue
        dif = (d[esc] - d["base"]).dropna()
        p = wilcoxon(dif).pvalue if len(dif) >= 6 and (dif != 0).any() else float("nan")
        pruebas.append({"escenario": esc, "metodo": metodo, "h": h, "origenes": len(dif),
                        "frac_origenes_peor": float((dif > 0).mean()), "p_wilcoxon": p})
r = r.merge(pd.DataFrame(pruebas), on=["escenario", "metodo", "h"], how="left")
r.to_csv(os.path.join(CARPETA_SALIDA, f"robustez_resumen{sufijo}.csv"), index=False)
pd.set_option("display.width", 230)
for col in ("wis_relativo", "cambio_pct"):
    print("==", col)
    print(r.pivot_table(index="metodo", columns=["escenario", "h"], values=col).round(3).to_string())
