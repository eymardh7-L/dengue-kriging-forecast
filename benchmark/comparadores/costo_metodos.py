"""Mide el costo de computo por origen de los 10 metodos de resultados_mejoras/ con el mismo calendario y
los mismos pasos que benchmark_multihorizonte (dengue_bench.py), sin los puntajes: solo entrenar y
pronosticar. Sirve para comparar el costo de los 12 metodos (con NB-BYM2 y hhh4, cuyos tiempos por origen
estan en diagnosticos_bym2.csv y diagnosticos_hhh4.csv) con las mismas pruebas no parametricas que la
precision.

Cada paso se cronometra por separado y se asigna a los metodos que lo usan:
  - anuales (una vez por anio, como en el motor): tendencia GBM, tendencia dinamica (con y sin memoria),
    semivariogramas de PK-ET, RK-ET y RK-ET dinamico (uno por horizonte), ajuste del PK-ET-ED ATA;
  - globales (una vez): incidencia reciente y memoria anual de la tendencia dinamica;
  - por origen y horizonte: prediccion de las tendencias y krigings.
El costo de un origen es su parte de los pasos anuales (entre los origenes de su anio) y globales (entre
los 104 origenes) mas sus pasos propios. No se cuenta la evaluacion, que es igual para todos.

Uso: python costo_metodos.py   (escribe resultados_comparadores/costo_componentes.csv)
"""
import os
import time
import warnings

import numpy as np
import pandas as pd

import comun

db = comun.db
warnings.simplefilter("ignore")


class Cronometro:
    def __init__(self):
        self.filas = []

    def medir(self, componente, anio, origen, f, *args, **kw):
        t0 = time.perf_counter()
        out = f(*args, **kw)
        self.filas.append({"componente": componente, "anio": anio, "origen": origen,
                           "segundos": time.perf_counter() - t0})
        return out


if __name__ == "__main__":
    t_ini = time.time()
    B, RAIZ = comun.B, comun.RAIZ
    panel = db.cargar_panel(os.path.join(B, "Dengue_weekly_municipio_latest_unificado.csv"))
    geo = pd.read_csv(os.path.join(RAIZ, "benchmark", "municipios_coordenadas.csv"), dtype={"cvegeo": str})
    disc = pd.read_csv(os.path.join(RAIZ, "benchmark", "municipios_discretizacion.csv"), dtype={"cvegeo": str})
    geo["cvegeo"] = geo["cvegeo"].str.zfill(5)
    disc["cvegeo"] = disc["cvegeo"].str.zfill(5)
    semanal = db.preparar_semanal(panel, geo)
    cfg = db.Config()
    cfg.verbose = False
    cfg.modelo_tendencia = os.environ.get("DENGUE_TENDENCIA", "gbm")
    ctx = db._contexto_semanal(semanal, disc, cfg)
    anios = [a for a in cfg.anios if a - 1 in set(semanal["anio"]) and db._anio_previo_completo(ctx["d"], a)]
    d, xyz, Ym, Nm, sop, munis = ctx["d"], ctx["xyz"], ctx["Ym"], ctx["Nm"], ctx["sop"], ctx["munis"]
    nm, L = len(munis), cfg.ventana_pronostico
    cr = Cronometro()

    # Globales: entradas de la tendencia dinamica (como versiones_din en el motor)
    inc = cr.medir("incidencia", None, None, db.incidencia_reciente, ctx)
    mem = cr.medir("memoria", None, None, db.memoria_anual, ctx)
    versiones = [("", inc), (" + memoria", inc + mem)]

    for anio in anios:
        g_ini = int(d.loc[d["anio"] == anio, "g"].min())
        g_fin = int(d.loc[d["anio"] == anio, "g"].max())
        hist = (d["g"] < g_ini).to_numpy()
        prev = np.arange(int(d.loc[d["anio"] == anio - 1, "g"].min()), g_ini)
        mod = cr.medir("tendencia", anio, None, db._modelo_tendencia, ctx, hist, cfg)
        MU, RES = mod["MU"], mod["RES"]
        clim = cr.medir("climatologia", anio, None, db._climatologia, ctx, g_ini - 1)
        R_prev, m_prev = Ym[:, prev] / Nm[:, prev], Ym[:, prev].sum() / Nm[:, prev].sum()
        E_prev = Nm[:, prev] * MU[:, prev]
        F_prev, me_prev = Ym[:, prev] / E_prev, Ym[:, prev].sum() / E_prev.sum()
        vg = lambda R, E, m=None: db.vario_et(xyz, R, E, cfg.dmax_et, cfg.nbins_et, cfg.umax_et, m=m,
                                               max_pares=cfg.max_pares_et, semilla=cfg.semilla)
        pp = cr.medir("vario_pk", anio, None, lambda: db.ajustar_producto_suma(*vg(R_prev, Nm[:, prev], m_prev)))
        pm = cr.medir("vario_rk", anio, None, lambda: db.ajustar_metrico(*vg(np.nan_to_num(RES[:, prev]), None)))
        Cp, Cm = db.covarianza_et(pp), db.covarianza_et(pm)
        dinamicas = []
        for suf, inc_v in versiones:
            din = cr.medir("dinamica" + suf, anio, None, db._modelo_dinamico, ctx, inc_v, clim, g_ini - 1, cfg)

            def variogramas():
                pmd = {}
                for h in cfg.horizontes:
                    semanas = prev[prev - h >= db.REZAGOS_CASOS - 1]
                    pmd[h] = db.ajustar_metrico(*vg(np.nan_to_num(db.residuos_dinamicos(din, ctx, inc_v, clim, h, semanas)), None))
                return pmd
            pmd = cr.medir("vario_din" + suf, anio, None, variogramas)
            dinamicas.append((suf, inc_v, din, pmd, {h: db.covarianza_et(p) for h, p in pmd.items()}))
        pea, Rbar = cr.medir("ata", anio, None, db._pk_et_ata, xyz, sop, np.arange(nm), F_prev, E_prev, me_prev, cfg)
        print(f"{anio}: pasos anuales listos ({time.time() - t_ini:.0f} s)", flush=True)

        for T in range(g_ini - 1, g_fin, cfg.paso_origen):
            ventana = np.arange(T - L + 1, T + 1)
            ii = np.repeat(np.arange(nm), L)
            tt = np.tile(ventana, nm).astype(float)
            ti = tt.astype(int)
            Y_v, N_v = Ym[ii, ti], Nm[ii, ti]
            E_v = N_v * MU[ii, ti]
            for h in cfg.horizontes:
                g = T + h
                if g > g_fin:
                    break
                n_t, t_obj = Nm[:, g], np.full(nm, float(g))
                cr.medir("persistencia", anio, T, lambda: n_t * Ym[:, T] / Nm[:, T])
                mu_t, zt_t = cr.medir("pred_tendencia", anio, T,
                                      lambda: db._predecir_tendencia(mod, db._covs_objetivo(ctx, clim, T, g)))
                r, s2 = cr.medir("krig_pk", anio, T, db.kriging_et, xyz[ii], tt, Y_v / N_v, xyz, t_obj, Cp,
                                 pp["escala_t"], cfg.vecinos_et, ruido=m_prev / N_v, lote=cfg.lote, varianza=True)
                cr.medir("krig_ata", anio, T, db.kriging_et_ata, xyz, ii, tt, Y_v / E_v, np.arange(nm), t_obj, pea,
                         Rbar, sop["q"], cfg.vecinos_et, ruido=me_prev / E_v, lote=cfg.lote, varianza=True)
                cr.medir("krig_rk", anio, T, db.kriging_et, xyz[ii], tt, np.nan_to_num(RES[ii, ti]), xyz, t_obj, Cm,
                         pm["escala_t"], cfg.vecinos_et, lote=cfg.lote, varianza=True)
                medias = {"pk": n_t * np.maximum(r, cfg.piso_riesgo * m_prev)}
                for suf, inc_v, din, pmd, Cmd in dinamicas:
                    mu_d, zt_d = cr.medir("pred_din" + suf, anio, T, lambda: db._predecir_tendencia(
                        din, db._rasgos_dinamicos(ctx, inc_v, clim, T, g)))

                    def krig_din():
                        Rv = db.residuos_dinamicos(din, ctx, inc_v, clim, h, ventana)
                        return db.kriging_et(xyz[ii], tt, np.nan_to_num(Rv[ii, ti - ventana[0]]), xyz, t_obj, Cmd[h],
                                             pmd[h]["escala_t"], cfg.vecinos_et, lote=cfg.lote, varianza=True)
                    e, s2d = cr.medir("krig_din" + suf, anio, T, krig_din)
                    medias["din" + suf] = n_t * np.exp(zt_d + e + s2d / 2)
                # Mezcla del ensamble por momentos (los pesos se reajustan cada 8 semanas; costo despreciable)
                w = np.array([0.5, 0.5])
                cr.medir("ensamble", anio, T, lambda: np.column_stack([medias["pk"], medias["din"]]) @ w)
        print(f"{anio}: pronosticos listos ({time.time() - t_ini:.0f} s)", flush=True)

    out = pd.DataFrame(cr.filas)
    out.to_csv(os.path.join(comun.CARPETA_SALIDA, "costo_componentes.csv"), index=False)
    print(out.groupby("componente")["segundos"].sum().round(1).to_string())
    print(f"listo ({time.time() - t_ini:.0f} s)")
