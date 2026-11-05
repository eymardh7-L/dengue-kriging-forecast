"""Evalua los pronosticos de NB-BYM2 (INLA) y hhh4 (surveillance) con el protocolo de la Parte C y los
guarda en resultados_comparadores/ con el formato de resultados_mejoras/ (guardar_parte_c), mas los
pronosticos completos por municipio-origen-horizonte.

Uso: python evaluar_comparadores.py   (despues de correr los dos scripts de R)
"""
import os
import time

import numpy as np
import pandas as pd

import comun
import evaluar

db = comun.db


def pronosticos_largos(ctx, cal, nombre, clave):
    """Tabla municipio-origen-horizonte con la media, la varianza, P(Y >= 1) y los cuantiles operativos
    de la predictiva nativa (solo semanas objetivo dentro del anio del origen, las que se evaluan)."""
    leer = evaluar.lector_r(clave)
    munis, nm = ctx["munis"], len(ctx["munis"])
    col = [3 + int(np.flatnonzero(np.isclose(comun.NIVELES, t))[0]) for t in db.TAUS_OPERATIVO]
    partes = []
    for T, g_fin in zip(cal["T"], cal["g_fin"]):
        A = leer(T, nm)
        for h in range(1, A.shape[0] + 1):
            if T + h > g_fin:
                break
            B = A[h - 1]
            partes.append(pd.DataFrame({"metodo": nombre, "origen": T, "h": h, "objetivo": T + h, "cvegeo": munis,
                                        "observado": ctx["Ym"][:, T + h], "media": B[:, 0], "varianza": B[:, 1],
                                        "p_al_menos_uno": B[:, 2],
                                        **{q: B[:, c] for q, c in zip(db.NOMBRES_CUANTILES, col)}}))
    return pd.concat(partes, ignore_index=True)


if __name__ == "__main__":
    t0 = time.time()
    semanal, cfg, ctx, anios, ejemplos = comun.cargar()
    cal = comun.calendario(ctx, cfg, anios)
    fuentes = {}
    for nombre, clave in comun.COMPARADORES.items():
        carpeta = os.path.join(comun.CARPETA_TRABAJO, "salidas", clave)
        faltan = [T for T in cal["T"] if not os.path.exists(os.path.join(carpeta, f"pron_{T}.bin"))]
        if faltan:
            print(f"{nombre}: faltan {len(faltan)} de {len(cal)} origenes; no se evalua")
            continue
        fuentes[nombre] = evaluar.lector_r(clave)
    # Cada grupo en su propia llamada (comun.GRUPOS_EVALUACION) y luego se juntan las tablas
    partes = []
    for grupo in comun.GRUPOS_EVALUACION:
        f_g = {m: fuentes[m] for m in grupo if m in fuentes}
        if f_g:
            partes.append(evaluar.evaluar(ctx, cfg, anios, f_g, ejemplos=ejemplos))
    ev = {k: pd.concat([p[k] for p in partes], ignore_index=True) for k in partes[0] if k != "residuos"}
    ev["residuos"] = {k: v for p in partes for k, v in p["residuos"].items()}
    print(f"evaluacion {time.time() - t0:.0f} s", flush=True)

    diagnosticos = []
    for nombre, clave in comun.COMPARADORES.items():
        ruta = os.path.join(comun.CARPETA_TRABAJO, f"diagnosticos_{clave}.csv")
        if nombre in fuentes and os.path.exists(ruta):
            diagnosticos.append(pd.read_csv(ruta).assign(metodo=nombre))
    diag = pd.concat(diagnosticos, ignore_index=True) if diagnosticos else pd.DataFrame()
    if len(diag):
        diag = diag[["anio", "metodo"] + [c for c in diag.columns if c not in ("anio", "metodo")]]
    pares = [db.diagnostico_residuos(ev["residuos"], h) for h in (1, 4)]
    db.guardar_parte_c(comun.CARPETA_SALIDA, resultados=ev["resultados"], ejemplos=ev["ejemplos"],
                       diagnosticos=diag, bloques=ev["bloques"], calibracion=ev["calibracion"],
                       muestras=ev["muestras"], acf=pd.concat([a for a, _ in pares], ignore_index=True),
                       moran=pd.concat([m for _, m in pares], ignore_index=True))
    for nombre, clave in comun.COMPARADORES.items():
        if nombre in fuentes:
            pronosticos_largos(ctx, cal, nombre, clave).to_csv(
                os.path.join(comun.CARPETA_SALIDA, f"parteC_pronosticos_{clave}.csv.gz"), index=False,
                float_format="%.5g")
    print(f"guardado en {comun.CARPETA_SALIDA} ({time.time() - t0:.0f} s)")
    pd.set_option("display.width", 220)
    r = ev["resultados"]
    print(r.groupby(["metodo", "h"])["wis"].mean().unstack().round(3).to_string())
