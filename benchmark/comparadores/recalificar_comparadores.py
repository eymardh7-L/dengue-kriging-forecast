"""Recalifica NB-BYM2 y hhh4 desde sus pronosticos guardados (parteC_pronosticos_<modelo>.csv.gz: media, varianza y
P(Y >= 1) por municipio, origen y horizonte), sin volver a correr R, con el mismo protocolo y la misma calibracion en
linea que evaluar_comparadores.py. Sirve para agregar metricas o bloques nuevos a una evaluacion ya hecha: aqui, el WIS
en escala log (puntajes_conteo) y los bloques estado x semana de origen.

Los pronosticos guardados tienen 5 cifras significativas, asi que el WIS recalificado coincide con el original solo
hasta esa precision; el script lo compara con parteC_bloques.csv. La predictiva nativa no se recalifica (los archivos
guardan 9 de sus 25 cuantiles).

Uso: python recalificar_comparadores.py [carpeta_pronosticos] [carpeta_salida]
  (por omision lee y escribe en resultados_comparadores/: parteC_bloques_entidad_origen.csv.gz)
"""
import os
import sys
import time

import numpy as np
import pandas as pd

import comun
import evaluar

db = comun.db
ENTRADA = sys.argv[1] if len(sys.argv) > 1 else os.path.join(comun.B, "resultados_comparadores")
SALIDA = sys.argv[2] if len(sys.argv) > 2 else ENTRADA


def fuente_csv(ruta, munis, horizontes=12):
    """Funcion T -> arreglo (h, municipio, 28) con media, varianza y P(Y >= 1) del csv (cuantiles en cero: no se usan
    con nativa=False). Los horizontes cuya semana objetivo sale del anio del origen quedan en cero y no se evaluan."""
    d = pd.read_csv(ruta, usecols=["origen", "h", "cvegeo", "media", "varianza", "p_al_menos_uno"],
                    dtype={"cvegeo": str})
    pos = pd.Series(np.arange(len(munis)), index=munis)
    d["i"] = pos.reindex(d["cvegeo"]).to_numpy()
    assert d["i"].notna().all()
    datos = {}
    for T, dd in d.groupby("origen"):
        A = np.zeros((horizontes, len(munis), 3))
        A[dd["h"].to_numpy() - 1, dd["i"].to_numpy().astype(int)] = dd[["media", "varianza", "p_al_menos_uno"]].to_numpy()
        datos[int(T)] = A

    def leer(T, nm):
        A = np.zeros((horizontes, nm, evaluar.COLUMNAS))
        A[:, :, :3] = datos[int(T)]
        return A
    return leer


if __name__ == "__main__":
    t0 = time.time()
    semanal, cfg, ctx, anios, ejemplos = comun.cargar()
    munis = np.asarray(ctx["munis"])
    fuentes = {m: fuente_csv(os.path.join(ENTRADA, f"parteC_pronosticos_{clave}.csv.gz"), munis)
               for m, clave in comun.COMPARADORES.items()}
    print(f"pronosticos leidos ({time.time() - t0:.0f} s)", flush=True)
    partes = []
    for grupo in comun.GRUPOS_EVALUACION:      # mismos grupos que evaluar_comparadores.py (generador de la calibracion)
        partes.append(evaluar.evaluar(ctx, cfg, anios, {m: fuentes[m] for m in grupo}, nativa=False,
                                      guardar_residuos=(), bloques_entidad_origen=True)["bloques"])
    b = pd.concat(partes, ignore_index=True)
    print(f"evaluacion ({time.time() - t0:.0f} s)", flush=True)
    # Control: el WIS por estado y anio recalificado contra el guardado
    previo = pd.read_csv(os.path.join(ENTRADA, "parteC_bloques.csv"), dtype={"bloque": str})
    clave = ["tipo", "bloque", "anio", "h", "metodo"]
    m = b[b["tipo"] == "entidad"].merge(previo[previo["tipo"] == "entidad"], on=clave, suffixes=("", "_previo"))
    rel = (m["wis"] - m["wis_previo"]).abs() / m["wis_previo"].clip(lower=1e-9)
    print(f"control, {len(m)} bloques estado-anio: diferencia relativa del WIS mediana {rel.median():.2e}, "
          f"maxima {rel.max():.2e}")
    eo = b[b["tipo"] == "entidad_origen"]
    eo.to_csv(os.path.join(SALIDA, "parteC_bloques_entidad_origen.csv.gz"), index=False)
    print(f"{len(eo)} bloques estado x origen -> {SALIDA} ({time.time() - t0:.0f} s)")
