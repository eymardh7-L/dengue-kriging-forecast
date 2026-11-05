"""Escribe las entradas de los scripts de R (bym2_inla.R, hhh4_surveillance.R) en CARPETA_TRABAJO.

Uso: python preparar_entradas.py [--cada-bym2 8] [--cada-hhh4 2]

Archivos (binarios en orden de renglones, float64 salvo que se indique):
  Y.bin, N.bin       casos y poblacion / 1e5, (semana global g, municipio)
  clima.bin          rezagos climaticos observados y estandarizados, (variable, g, municipio)
  orden.bin          orden de vecindad en el grafo de 8 vecinos, (municipio, municipio), int32
  cov/cov_<T>.bin    covariables de T + 1, ..., T + 12 vistas desde T, (h, municipio, variable), float32
  semanas.csv        g (base 0), anio y semana epidemiologica (53 -> 52)
  municipios.csv     im (base 0), cvegeo, entidad (1-32), lon, lat
  aristas.csv        grafo de vecinos (i < j, base 0)
  origenes.csv       anio, T, g_fin, k y el origen de reajuste de cada modelo
  meta.json          dimensiones, nombres de covariables, niveles de cuantiles y escalas del clima
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd

import comun

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cada-bym2", type=int, default=8, help="semanas entre reajustes del NB-BYM2")
    ap.add_argument("--cada-hhh4", type=int, default=2, help="semanas entre reajustes de hhh4")
    args = ap.parse_args()
    t0 = time.time()
    semanal, cfg, ctx, anios, ejemplos = comun.cargar()
    cal = comun.calendario(ctx, cfg, anios)
    cal["R_bym2"] = comun.reajustes(cal, args.cada_bym2)
    cal["R_hhh4"] = comun.reajustes(cal, args.cada_hhh4)
    out = comun.CARPETA_TRABAJO
    os.makedirs(os.path.join(out, "cov"), exist_ok=True)
    nm, G = len(ctx["munis"]), ctx["G"]

    ctx["Ym"].T.astype(np.float64).tofile(os.path.join(out, "Y.bin"))
    ctx["Nm"].T.astype(np.float64).tofile(os.path.join(out, "N.bin"))
    esc = comun.escalas_clima(ctx, int(cal["T"].min()))
    comun.matrices_clima(ctx, esc).astype(np.float64).tofile(os.path.join(out, "clima.bin"))
    aristas, n_comp, orden = comun.grafo_vecinos(ctx)
    orden.astype(np.int32).tofile(os.path.join(out, "orden.bin"))
    aristas.to_csv(os.path.join(out, "aristas.csv"), index=False)
    sem = ctx["d"].groupby("g")[["anio", "semana"]].first().reindex(np.arange(G)).reset_index()
    sem["semana"] = np.minimum(sem["semana"], 52)
    sem.to_csv(os.path.join(out, "semanas.csv"), index=False)
    mun = ctx["geo_m"].reset_index().rename(columns={"index": "cvegeo"})
    mun.insert(0, "im", np.arange(nm))
    mun["entidad"] = mun["cvegeo"].str[:2].astype(int)
    mun.to_csv(os.path.join(out, "municipios.csv"), index=False)
    cal.to_csv(os.path.join(out, "origenes.csv"), index=False)

    for anio, d in cal.groupby("anio"):
        clim = comun.db._climatologia(ctx, int(d["g_ini"].iloc[0]) - 1)
        for T in d["T"]:
            X = comun.covariables_desde(ctx, clim, esc, int(T), cfg.horizontes)
            X.astype(np.float32).tofile(os.path.join(out, "cov", f"cov_{int(T)}.bin"))

    meta = {"nm": nm, "G": G, "covariables": comun.COVS_R, "horizontes": list(cfg.horizontes),
            "niveles": comun.NIVELES.tolist(), "escalas_clima": esc, "semilla": cfg.semilla,
            "vecinos_grafo": comun.VECINOS_GRAFO, "componentes_grafo": int(n_comp),
            "orden_max": int(orden[np.isfinite(orden)].max()), "aristas": len(aristas),
            "cada_bym2": args.cada_bym2, "cada_hhh4": args.cada_hhh4}
    with open(os.path.join(out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    print(f"{len(cal)} origenes, {nm} municipios, {G} semanas; grafo de {len(aristas)} aristas en {n_comp} "
          f"componente(s), orden maximo {meta['orden_max']}; reajustes BYM2 {cal['R_bym2'].nunique()}, "
          f"hhh4 {cal['R_hhh4'].nunique()} ({time.time() - t0:.0f} s) -> {out}")
