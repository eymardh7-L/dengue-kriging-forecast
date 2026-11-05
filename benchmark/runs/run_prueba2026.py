"""Prueba fuera de muestra: los mismos metodos de run_mejoras.py, sin cambiar nada, en 2022-2026 (paso 2).

2026 (semanas 1-32) no se uso para elegir ningun metodo ni ajuste. La corrida empieza en 2022 para que el
cono calibrado y los pesos del ensamble lleguen a 2026 tal como se habrian reajustado en linea; el tramo
2022-2025 debe reproducir exacto resultados_mejoras/ (control)."""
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
CARPETA_SALIDA = os.path.join(B, "resultados_prueba2026" + SUFIJO)
panel = db.cargar_panel(os.path.join(B, "Dengue_weekly_municipio_latest_unificado.csv"))
geo = pd.read_csv(os.path.join(RAIZ, "benchmark", "municipios_coordenadas.csv"), dtype={"cvegeo": str})
disc = pd.read_csv(os.path.join(RAIZ, "benchmark", "municipios_discretizacion.csv"), dtype={"cvegeo": str})
geo["cvegeo"] = geo["cvegeo"].str.zfill(5)
disc["cvegeo"] = disc["cvegeo"].str.zfill(5)
semanal = db.preparar_semanal(panel, geo)
cfg_c = db.Config()
cfg_c.modelo_tendencia = TENDENCIA
# Los ejemplos se eligen como en run_mejoras.py (con los anios de validacion), para no mirar 2026.
anios_c = [a for a in cfg_c.anios if a - 1 in set(semanal["anio"])]
cfg_c.anios = tuple(cfg_c.anios) + (2026,)
REGIONES = {
    "Zona metropolitana de Guadalajara": ["14039", "14120", "14098", "14101", "14097", "14070"],
    "Costa del Pacífico": ["12001", "06007", "18020", "25006", "26029", "07089"],
    "Tabasco": ["27004", "27013", "27005", "27008", "27006", "27002"],
}
EJEMPLOS = list(dict.fromkeys(
    semanal[semanal["anio"].isin(anios_c)].groupby("cvegeo")["Y"].sum().nlargest(3).index.tolist()
    + [c for v in REGIONES.values() for c in v]))
t0 = time.time()
extra_c = {}
res_c, ej_c, diag_c, bloques_c = db.benchmark_multihorizonte(
    semanal, cfg_c, disc=disc, ejemplos=EJEMPLOS, con_bloques=True, calibrar=True,
    guardar_residuos=(1, 4), extra=extra_c, dinamica=True, memoria=True, ensambles=db.ENSAMBLES)
print(f"validacion {time.time() - t0:.0f} s", flush=True)
calibracion_c, muestras_c = extra_c["calibracion"], extra_c["muestras"]
diagnosticos = [db.diagnostico_residuos(extra_c["residuos"], h) for h in (1, 4)]
acf_c = pd.concat([a for a, _ in diagnosticos], ignore_index=True)
moran_c = pd.concat([m for _, m in diagnosticos], ignore_index=True)
db.guardar_parte_c(CARPETA_SALIDA, resultados=res_c, ejemplos=ej_c, diagnosticos=diag_c, bloques=bloques_c,
                   calibracion=calibracion_c, muestras=muestras_c, acf=acf_c, moran=moran_c,
                   pesos_ensamble=extra_c["pesos_ensamble"])
print(f"listo {time.time() - t0:.0f} s", flush=True)
pd.set_option("display.width", 230)
r26 = res_c[res_c["anio"] == 2026]
for met in ["wis", "cobertura_90"]:
    print("== 2026", met)
    print(r26.groupby(["metodo", "h"])[met].mean().unstack().round(3).iloc[:, [0, 3, 7, 11]].to_string())
