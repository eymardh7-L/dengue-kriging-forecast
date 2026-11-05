"""Entradas del NB-BYM2 reforzado (bym2_dlnm_inla.R): base cruzada DLNM del clima y calendario de reajustes.

Base cruzada (Gasparrini, Armstrong y Kenward, 2010) de temperatura, precipitacion y humedad relativa semanales (NASA POWER) con
rezagos 0-12 semanas:
  - en la variable: para la temperatura, spline cubico natural con 3 grados de libertad (nodos frontera en los
    percentiles 1 y 99 y nodos internos en los terciles); para log(1 + precipitacion) y la humedad, lineal. Con
    spline tambien en la precipitacion, los valores de 2024 fuera del rango de entrenamiento se extrapolaban con
    pendiente grande y el modelo multiplicaba por 25 los casos de algunos municipios de Queretaro;
  - en el rezago, spline cubico natural con 4 grados de libertad e intercepto (nodos en 0, 4, 8 y 12);
  - columna (j, k) en la semana g: sum_l f_j(x_{g-l}) C_k(l). Son 3 x 4 = 12 columnas de temperatura y 4 de cada
    una de las otras dos, 20 en total.
Los nodos, las escalas y la estandarizacion de las columnas usan solo las semanas anteriores al primer origen.
Para las semanas objetivo T + h, los dias del rezago que caerian despues de T toman la climatologia del anio
anterior (la misma de _covs_objetivo), asi que ningun pronostico usa clima futuro.

Los casos recientes (con h semanas de rezago para el horizonte h) los calcula bym2_dlnm_inla.R a partir de
Y.bin y del grafo de vecinos.

Archivos en CARPETA_TRABAJO: cb.bin (g, municipio, columna) float32, NaN si g < 12; cov_dlnm/cb_<T>.bin
(h, municipio, columna) float32; meta_dlnm.json y columnas_dlnm.txt.

Ademas agrega a origenes.csv la columna R_bym2_dlnm: el reforzado se reajusta en el primer origen de cada anio y
luego cada --cada semanas (8 por omision; un ajuste tarda unas 2.5 veces lo del NB-BYM2 basico). Entre reajustes,
cada origen usa el ultimo ajuste (datos <= R <= T) con los casos observados en T.

Uso: python preparar_dlnm.py [--cada 8]   (despues de preparar_entradas.py)
"""
import json
import os
import time

import numpy as np
import pandas as pd

import comun

db = comun.db
VARIABLES = ["temp", "prec", "rh"]
SPLINE_VARIABLE = {"temp": True, "prec": False, "rh": False}   # respuesta no lineal solo en la temperatura
TRANSFORMA = {"prec": np.log1p}                                 # precipitacion muy cargada a la derecha
REZAGO_MAX = 12
NODOS_REZAGO = np.array([0.0, 4.0, 8.0, 12.0])


def spline_natural(x, nodos, intercepto=False):
    """Base de spline cubico natural (Hastie, Tibshirani y Friedman, 2009, ec. 5.4-5.5) con los nodos dados:
    x, d_1 - d_{K-1}, ..., d_{K-2} - d_{K-1}, con d_k = ((x - xi_k)^3_+ - (x - xi_K)^3_+) / (xi_K - xi_k). Lineal
    fuera de los nodos frontera; K - 1 columnas (K con el intercepto)."""
    x = np.asarray(x, float)
    K = len(nodos)
    mas = lambda z: np.maximum(z, 0.0) ** 3
    d = lambda k: (mas(x - nodos[k]) - mas(x - nodos[K - 1])) / (nodos[K - 1] - nodos[k])
    cols = ([np.ones_like(x)] if intercepto else []) + [x] + [d(k) - d(K - 2) for k in range(K - 2)]
    return np.stack(cols, axis=-1)


def base_cruzada(serie, nodos_var, C):
    """serie: (municipio, semanas) con REZAGO_MAX semanas de historia al principio. Devuelve
    (municipio, semanas - REZAGO_MAX, columnas var x rezago). nodos_var = None: respuesta lineal."""
    F = serie[..., None] if nodos_var is None else spline_natural(serie, nodos_var)   # (municipio, semanas, J)
    L = REZAGO_MAX
    n = serie.shape[1] - L
    out = np.zeros((serie.shape[0], n, F.shape[2], C.shape[1]))
    for l in range(L + 1):
        out += F[:, L - l:L - l + n, :, None] * C[l][None, None, None, :]
    return out.reshape(serie.shape[0], n, -1)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--cada", type=int, default=8, help="semanas entre reajustes del NB-BYM2 reforzado")
    args = ap.parse_args()
    t0 = time.time()
    semanal, cfg, ctx, anios, _ = comun.cargar()
    cal = comun.calendario(ctx, cfg, anios)
    out = comun.CARPETA_TRABAJO
    os.makedirs(os.path.join(out, "cov_dlnm"), exist_ok=True)
    Ym, Nm, G, nm = ctx["Ym"], ctx["Nm"], ctx["G"], len(ctx["munis"])
    T0 = int(cal["T"].min())
    previas = np.arange(REZAGO_MAX, T0 + 1)                   # semanas de entrenamiento antes del primer origen

    C = spline_natural(np.arange(REZAGO_MAX + 1), NODOS_REZAGO, intercepto=True)
    escala, nodos, X = {}, {}, {}
    for v in VARIABLES:
        M = TRANSFORMA.get(v, lambda z: z)(ctx["clima"][v])
        m, s = float(np.nanmean(M[:, :T0 + 1])), float(np.nanstd(M[:, :T0 + 1]))
        escala[v] = (m, s)
        X[v] = (M - m) / s
        nodos[v] = np.nanquantile(X[v][:, :T0 + 1], [0.01, 1 / 3, 2 / 3, 0.99]) if SPLINE_VARIABLE[v] else None
    # Base cruzada de entrenamiento: semanas g >= REZAGO_MAX, todo el clima observado
    partes = [base_cruzada(X[v], nodos[v], C) for v in VARIABLES]
    CB = np.concatenate(partes, axis=2)                       # (municipio, G - L, P)
    P = CB.shape[2]
    tr = CB[:, previas - REZAGO_MAX, :].reshape(-1, P)
    mu_c, sd_c = np.nanmean(tr, axis=0), np.nanstd(tr, axis=0)
    cb = np.full((G, nm, P), np.nan, np.float32)
    cb[REZAGO_MAX:] = ((CB - mu_c) / sd_c).transpose(1, 0, 2)
    cb.tofile(os.path.join(out, "cb.bin"))

    # Base cruzada de las semanas objetivo vistas desde cada origen
    for anio, d in cal.groupby("anio"):
        clim = db._climatologia(ctx, int(d["g_ini"].iloc[0]) - 1)
        for T in d["T"].astype(int):
            gs = np.arange(T + 1 - REZAGO_MAX, T + 13)          # historia + 12 semanas objetivo
            partes = []
            for v in VARIABLES:
                serie = np.empty((nm, len(gs)))
                for c, s in enumerate(gs):
                    x = ctx["clima"][v][:, s] if s <= T else clim[v][:, db._semana_del_anio(ctx, T, s)]
                    serie[:, c] = (TRANSFORMA.get(v, lambda z: z)(x) - escala[v][0]) / escala[v][1]
                partes.append(base_cruzada(serie, nodos[v], C))
            Z = (np.concatenate(partes, axis=2) - mu_c) / sd_c   # (municipio, 12, P): semanas T + 1 .. T + 12
            Z.transpose(1, 0, 2).astype(np.float32).tofile(os.path.join(out, "cov_dlnm", f"cb_{T}.bin"))

    nombres = [f"cb_{v}_{j}_{k}" for v in VARIABLES for j in range(3 if SPLINE_VARIABLE[v] else 1)
               for k in range(C.shape[1])]
    meta = {"variables": VARIABLES, "rezago_max": REZAGO_MAX, "nodos_rezago": NODOS_REZAGO.tolist(),
            "nodos_variable": {v: (None if nodos[v] is None else nodos[v].tolist()) for v in VARIABLES},
            "transformacion": {v: "log1p" for v in TRANSFORMA}, "escalas": escala, "columnas": nombres,
            "primera_semana": REZAGO_MAX}
    meta["cada"] = args.cada
    ori = pd.read_csv(os.path.join(out, "origenes.csv"))
    ori["R_bym2_dlnm"] = comun.reajustes(ori, args.cada)
    ori.to_csv(os.path.join(out, "origenes.csv"), index=False)
    with open(os.path.join(out, "meta_dlnm.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    with open(os.path.join(out, "columnas_dlnm.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(nombres) + "\n")
    print(f"base cruzada {P} columnas (temperatura 3 x {C.shape[1]}, precipitacion y humedad 1 x {C.shape[1]}), "
          f"{len(cal)} origenes ({time.time() - t0:.0f} s) -> {out}")
