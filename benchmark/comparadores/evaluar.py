"""Evaluacion de los comparadores con el protocolo de la Parte C (benchmark_multihorizonte).

Cada script de R deja, por origen T, un binario float32 (h, municipio, 28) con la media, la varianza
y P(Y >= 1) de la predictiva posterior de los casos en T + h y sus cuantiles en NIVELES (los 23 de
TAUS y 0.005, 0.995). Cada comparador se evalua de dos formas sobre los mismos pronosticos:

  "<metodo>": el mismo tratamiento que los 10 metodos actuales. Con la media y la varianza de la
      predictiva se arma la Poisson-lognormal con el cono calibrado en linea (ajustar_cono, reajustado
      cada 8 semanas solo con pronosticos ya verificados), y se puntua con puntajes_conteo.
  "<metodo> [predictiva nativa]": los cuantiles de las muestras de la predictiva del propio modelo,
      sin calibrar (analisis de sensibilidad).

Los puntajes por municipio-origen-horizonte se agregan igual que en benchmark_multihorizonte: por
anio y horizonte (parteC_resultados), por bloque origen, entidad-anio y estrato-anio (parteC_bloques).
"""
import os

import numpy as np
import pandas as pd

import comun

db = comun.db
COLUMNAS = 3 + len(comun.NIVELES)      # media, varianza, P(Y >= 1) y los cuantiles


def lector_r(clave, carpeta=None):
    """Funcion T -> arreglo (h, municipio, 28) con los pronosticos que escribio el script de R."""
    carpeta = carpeta or os.path.join(comun.CARPETA_TRABAJO, "salidas", clave)

    def leer(T, nm):
        A = np.fromfile(os.path.join(carpeta, f"pron_{int(T)}.bin"), dtype=np.float32)
        return A.reshape(-1, nm, COLUMNAS).astype(np.float64)
    return leer


def puntajes_cuantiles(Y, Q, p_pos):
    """Los puntajes de puntajes_conteo con cuantiles dados (columnas en el orden de NIVELES) y la
    probabilidad de al menos un caso p_pos: WIS con los 23 cuantiles, coberturas de 50, 90, 95 y 99 %,
    ancho del 90 %, error absoluto de la mediana y Brier."""
    Y = np.asarray(Y, dtype=float)
    t = {round(x, 3): k for k, x in enumerate(db.TAUS)}
    med = Q[:, t[0.5]]
    wis = 0.5 * np.abs(Y - med)
    out = {}
    for a in db.ALFAS:
        l, u = Q[:, t[round(a / 2, 3)]], Q[:, t[round(1 - a / 2, 3)]]
        wis = wis + (a / 2) * ((u - l) + (2 / a) * np.maximum(l - Y, 0) + (2 / a) * np.maximum(Y - u, 0))
        if round(a, 2) in (0.5, 0.1, 0.05):
            out[f"cobertura_{int(round(100 * (1 - a)))}"] = ((Y >= l) & (Y <= u)).astype(float)
        if round(a, 2) == 0.1:
            out["ancho_90"] = u - l
    out["cobertura_99"] = ((Y >= Q[:, -2]) & (Y <= Q[:, -1])).astype(float)
    out["wis"] = wis / (len(db.ALFAS) + 0.5)
    out["mae_mediana"] = np.abs(Y - med)
    out["brier"] = (p_pos - (Y >= 1)) ** 2
    return out


def evaluar(ctx, cfg, anios, fuentes, ejemplos=None, nativa=True, guardar_residuos=(1, 4), semilla_cal=None,
            bloques_entidad_origen=False):
    """Puntua los pronosticos de 'fuentes' ({nombre: funcion T -> arreglo (h, municipio, 28)}) en los
    origenes y horizontes de benchmark_multihorizonte, con la calibracion en linea del cono para la
    version "mismo tratamiento" y, si nativa=True, tambien los cuantiles propios del modelo.
    bloques_entidad_origen=True agrega los bloques 'entidad_origen' (un estado en una semana de origen),
    como benchmark_multihorizonte.
    Devuelve un dict con resultados, ejemplos, bloques, calibracion, muestras y residuos."""
    d, Ym, Nm, munis = ctx["d"], ctx["Ym"], ctx["Nm"], ctx["munis"]
    nm = len(munis)
    sem_de_g = d.groupby("g")[["anio", "semana"]].first()
    ent_cod, ent_idx = np.unique([c[:2] for c in munis], return_inverse=True)
    pob = ctx["estaticas"]["n100k"].to_numpy()
    est_idx = np.digitize(pob, np.quantile(pob, [1 / 3, 2 / 3]))
    pos_ej = [int(np.searchsorted(munis, c)) for c in (ejemplos or []) if c in set(munis)]
    filas, filas_ej, filas_b = [], [], []
    claves = None
    pendientes, muestras, residuos = [], [], {}
    banco, cono, ultimo_ajuste = {}, {}, [-np.inf]
    rng_cal = np.random.default_rng(cfg.semilla + 2 if semilla_cal is None else semilla_cal)

    def liberar(hasta, forzar=False):
        nonlocal pendientes
        listos = [p for p in pendientes if p[0] <= hasta]
        pendientes = [p for p in pendientes if p[0] > hasta]
        for _, m, hh, ys, ms, ps in listos:
            banco.setdefault(m, []).append((ys, ms, ps, np.full(len(ys), hh, np.float32)))
        if banco and (forzar or hasta - ultimo_ajuste[0] >= 8):
            for m, partes in banco.items():
                cono[m] = db.ajustar_cono(*(np.concatenate([p[k] for p in partes]) for k in range(4)))
            ultimo_ajuste[0] = hasta

    for anio in anios:
        g_ini = int(d.loc[d["anio"] == anio, "g"].min())
        g_fin = int(d.loc[d["anio"] == anio, "g"].max())
        sumas, series, sum_ent, sum_est = {}, {}, {}, {}
        for T in range(g_ini - 1, g_fin, cfg.paso_origen):
            liberar(T)
            activo = (Ym[:, T - 3:T + 1].sum(1) >= 1).astype(float)
            pron = {m: f(T, nm) for m, f in fuentes.items()}
            for h in cfg.horizontes:
                g = T + h
                if g > g_fin:
                    break
                y = Ym[:, g]

                def registrar(nombre, p, media):
                    nonlocal claves
                    p = {**p, "devianza": db._devianza_filas(y, media), "activo": activo,
                         "cob50_act": p["cobertura_50"] * activo, "cob90_act": p["cobertura_90"] * activo,
                         "ancho90_act": p["ancho_90"] * activo}
                    claves = claves or list(p)
                    P = np.column_stack([p[k] for k in claves])
                    sumas[(nombre, h)] = sumas.get((nombre, h), 0.0) + P.sum(0)
                    series.setdefault((nombre, h), []).append((y.astype(np.float32), media.astype(np.float32)))
                    filas_b.append({"tipo": "origen", "bloque": str(T), "anio": anio, "origen": T,
                                    "semana_origen": int(sem_de_g.loc[T, "semana"]), "h": h, "metodo": nombre,
                                    **dict(zip(claves, P.mean(0)))})
                    se = sum_ent.setdefault((nombre, h), np.zeros((len(ent_cod), len(claves))))
                    np.add.at(se, ent_idx, P)
                    ss = sum_est.setdefault((nombre, h), np.zeros((3, len(claves))))
                    np.add.at(ss, est_idx, P)
                    if bloques_entidad_origen:
                        so = np.zeros((len(ent_cod), len(claves)))
                        np.add.at(so, ent_idx, P)
                        so /= np.bincount(ent_idx, minlength=len(ent_cod))[:, None]
                        for j, cod in enumerate(ent_cod):
                            filas_b.append({"tipo": "entidad_origen", "bloque": cod, "anio": anio, "origen": T,
                                            "semana_origen": int(sem_de_g.loc[T, "semana"]), "h": h,
                                            "metodo": nombre, **dict(zip(claves, so[j]))})

                def ejemplo(nombre, Q, med_):
                    for j, i in enumerate(pos_ej):
                        q = dict(zip(db.NOMBRES_CUANTILES, Q[j]))
                        filas_ej.append({"anio": anio, "metodo": nombre, "h": h, "origen": T, "objetivo": g,
                                         "anio_obj": int(sem_de_g.loc[g, "anio"]),
                                         "semana_obj": int(sem_de_g.loc[g, "semana"]),
                                         "cvegeo": munis[i], "observado": Ym[i, g], "media": med_[i], **q,
                                         "q5": q["q05"], "q95": q["q95"]})

                for metodo, A in pron.items():
                    med_, var_, p_pos, Q = A[h - 1, :, 0], A[h - 1, :, 1], A[h - 1, :, 2], A[h - 1, :, 3:]
                    var_ = np.maximum(var_, med_)
                    # mismo tratamiento que los demas metodos: Poisson-lognormal con el cono en linea
                    t2 = db.tau2_de(cono.get(metodo), h)
                    phi = np.where(med_ > 0, np.maximum(var_ - med_, 0.0) / np.maximum(med_, 1e-12) ** 2, 0.0)
                    sel = np.flatnonzero((med_ >= 0.3) | (y >= 1))
                    if len(sel) > 300:
                        sel = rng_cal.choice(sel, 300, replace=False)
                    reg = (g, metodo, h, y[sel].astype(np.float32), med_[sel].astype(np.float32),
                           phi[sel].astype(np.float32))
                    pendientes.append(reg)
                    muestras.append(reg)
                    if h in guardar_residuos:
                        r_p = (y - med_) / np.sqrt(np.maximum(var_, 0.25))
                        residuos.setdefault((metodo, h), []).append((T, r_p.astype(np.float32), med_.astype(np.float32)))
                    registrar(metodo, db.puntajes_conteo(y, med_, var_, t2), med_)
                    if pos_ej:
                        ejemplo(metodo, db.cuantiles_predictiva(med_[pos_ej], var_[pos_ej], db.TAUS_OPERATIVO, t2), med_)
                    if nativa:
                        registrar(metodo + comun.NATIVA, puntajes_cuantiles(y, Q, p_pos), med_)
                        if pos_ej:
                            col = [int(np.flatnonzero(np.isclose(comun.NIVELES, tau))[0]) for tau in db.TAUS_OPERATIVO]
                            ejemplo(metodo + comun.NATIVA, Q[pos_ej][:, col], med_)
        for (metodo, h), suma in sumas.items():
            Y = np.concatenate([a for a, _ in series[(metodo, h)]]).astype(float)
            M = np.concatenate([b for _, b in series[(metodo, h)]]).astype(float)
            fila = {"anio": anio, "metodo": metodo, "h": h, "n_pronosticos": len(Y), **dict(zip(claves, suma / len(Y)))}
            fila.update({k: v for k, v in db.metricas_semanales(Y, M).items() if k in ("devianza", "auc_casos")})
            filas.append(fila)
            n_orig = len(series[(metodo, h)])
            cuenta = np.bincount(ent_idx, minlength=len(ent_cod)) * n_orig
            for j, cod in enumerate(ent_cod):
                filas_b.append({"tipo": "entidad", "bloque": cod, "anio": anio, "h": h, "metodo": metodo,
                                **dict(zip(claves, sum_ent[(metodo, h)][j] / cuenta[j]))})
            cuenta = np.bincount(est_idx, minlength=3) * n_orig
            for j, nombre in enumerate(db.ESTRATOS_POBLACION):
                filas_b.append({"tipo": "estrato", "bloque": nombre, "anio": anio, "h": h, "metodo": metodo,
                                **dict(zip(claves, sum_est[(metodo, h)][j] / cuenta[j]))})
    liberar(np.inf, forzar=True)
    calibracion = pd.DataFrame([{"metodo": m, "h": h, "tau2": t2, "piso": np.nan}
                                for m, c in cono.items() for h, t2 in sorted(c.items())])
    tabla_muestras = pd.DataFrame({
        "g": np.concatenate([np.full(len(r[3]), r[0]) for r in muestras]),
        "metodo": np.concatenate([np.full(len(r[3]), r[1], dtype=object) for r in muestras]),
        "h": np.concatenate([np.full(len(r[3]), r[2]) for r in muestras]),
        "y": np.concatenate([r[3] for r in muestras]),
        "mu": np.concatenate([r[4] for r in muestras]),
        "phi": np.concatenate([r[5] for r in muestras])})
    residuos = {k: {"origenes": np.array([t for t, _, _ in v]), "R": np.stack([r for _, r, _ in v]),
                    "M": np.stack([m for _, _, m in v]), "munis": munis, "xyz": ctx["xyz"]}
                for k, v in residuos.items()}
    return {"resultados": pd.DataFrame(filas), "ejemplos": pd.DataFrame(filas_ej), "bloques": pd.DataFrame(filas_b),
            "calibracion": calibracion, "muestras": tabla_muestras, "residuos": residuos}


def fuente_persistencia(ctx):
    """Pronostico de persistencia (media = varianza = n_g Y_T / N_T, Poisson) con el formato de R,
    para comprobar que esta evaluacion reproduce la de benchmark_multihorizonte."""
    from scipy.stats import poisson
    Ym, Nm = ctx["Ym"], ctx["Nm"]

    def leer(T, nm):
        A = np.zeros((12, nm, COLUMNAS))
        for h in range(1, 13):
            g = min(T + h, ctx["G"] - 1)
            m = Nm[:, g] * Ym[:, T] / Nm[:, T]
            A[h - 1, :, 0] = m
            A[h - 1, :, 1] = m
            A[h - 1, :, 2] = 1 - np.exp(-m)
            A[h - 1, :, 3:] = poisson.ppf(comun.NIVELES[None, :], m[:, None])
        return np.nan_to_num(A)
    return leer
