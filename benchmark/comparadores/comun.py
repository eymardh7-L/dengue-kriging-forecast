"""Piezas comunes de los comparadores NB-BYM2 (R-INLA) y hhh4 (surveillance) de la Parte C.

Replica la carga de datos de runs/run_mejoras.py y el calendario de benchmark_multihorizonte
(dengue_bench.py): origenes T cada cfg.paso_origen semanas desde la ultima semana del anio anterior,
horizontes h = 1, ..., 12 con la semana objetivo dentro del anio del origen, y covariables climaticas
vistas desde el origen (rezagos ya observados del panel; climatologia del anio anterior para los que
caerian despues de T, como _covs_objetivo). No modifica dengue_bench.py: solo lo importa.
"""
import os
import sys

import numpy as np
import pandas as pd

RAIZ = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))   # raiz del repositorio (codigo)
B = os.environ.get("DENGUE_BASE") or RAIZ   # datos: el panel y las carpetas resultados_* (DATA.md)
sys.path.insert(0, os.path.join(RAIZ, "benchmark"))
import dengue_bench as db  # noqa: E402

CARPETA_SALIDA = os.environ.get("DENGUE_SALIDA", os.path.join(B, "resultados_comparadores"))
# Entradas y salidas crudas de R (cientos de MB): conviene una carpeta local fuera de OneDrive,
# con la variable de entorno DENGUE_TRABAJO.
CARPETA_TRABAJO = os.environ.get("DENGUE_TRABAJO", os.path.join(CARPETA_SALIDA, "trabajo"))
# Anios fuera de muestra que se agregan al final de la validacion (prueba de 2026: DENGUE_ANIOS_EXTRA=2026)
ANIOS_EXTRA = tuple(int(a) for a in os.environ.get("DENGUE_ANIOS_EXTRA", "").split(",") if a.strip())
# DENGUE_MEJORAS: corrida de los metodos del equipo contra la que se compara (resultados_mejoras_rf con RF)
CARPETA_MEJORAS = os.environ.get("DENGUE_MEJORAS", os.path.join(B, "resultados_mejoras"))

BYM2 = "NB-BYM2 (INLA)"
HHH4 = "hhh4 (surveillance)"
BYM2_DLNM = "NB-BYM2 + casos + DLNM (INLA)"     # reforzado: casos recientes y clima con rezagos distribuidos
NATIVA = " [predictiva nativa]"
COMPARADORES = {BYM2: "bym2", HHH4: "hhh4", BYM2_DLNM: "bym2_dlnm"}
# Grupos que se evaluan juntos: el cono de cada metodo se calibra con una submuestra que sale de un generador
# compartido dentro de la llamada, asi que el reforzado va aparte para no mover los numeros de los otros dos.
GRUPOS_EVALUACION = [[BYM2, HHH4], [BYM2_DLNM]]

# Rezagos climaticos del equipo (REZAGOS_EQUIPO), en el mismo orden que _covs_objetivo, mas el
# cuadrado de la temperatura estandarizada (respuesta no lineal a la temperatura).
CLIMA = ["prec_l3", "prec_l4", "temp_l2", "rh_l1", "rain_l3"]
COVS_R = CLIMA + ["temp_l2_2"]
# Niveles de los cuantiles que devuelve R, en el orden de puntajes_conteo: TAUS y luego 0.005, 0.995.
NIVELES = np.concatenate([db.TAUS, db.TAUS_99])
VECINOS_GRAFO = db.VECINOS_DINAMICA     # 8 vecinos mas cercanos, como la tendencia dinamica
REGIONES = {
    "Zona metropolitana de Guadalajara": ["14039", "14120", "14098", "14101", "14097", "14070"],
    "Costa del Pacífico": ["12001", "06007", "18020", "25006", "26029", "07089"],
    "Tabasco": ["27004", "27013", "27005", "27008", "27006", "27002"],
}


def cargar():
    """Panel semanal, configuracion y contexto de la Parte C, exactamente como run_mejoras.py (con
    ANIOS_EXTRA, como runs/run_prueba2026.py: los ejemplos se eligen con los anios de validacion)."""
    panel = db.cargar_panel(os.path.join(B, "Dengue_weekly_municipio_latest_unificado.csv"))
    geo = pd.read_csv(os.path.join(RAIZ, "benchmark", "municipios_coordenadas.csv"), dtype={"cvegeo": str})
    geo["cvegeo"] = geo["cvegeo"].str.zfill(5)
    semanal = db.preparar_semanal(panel, geo)
    cfg = db.Config()
    cfg.verbose = False
    # DENGUE_PASO: semanas entre origenes (4 en el protocolo reducido de robustez; 2 por omision)
    cfg.paso_origen = int(os.environ.get("DENGUE_PASO", cfg.paso_origen))
    ctx = db._contexto_semanal(semanal, None, cfg)
    anios_c = [a for a in cfg.anios if a - 1 in set(semanal["anio"])]
    ejemplos = list(dict.fromkeys(
        semanal[semanal["anio"].isin(anios_c)].groupby("cvegeo")["Y"].sum().nlargest(3).index.tolist()
        + [c for v in REGIONES.values() for c in v]))
    cfg.anios = tuple(cfg.anios) + ANIOS_EXTRA
    anios_c = [a for a in cfg.anios if a - 1 in set(semanal["anio"])]
    anios = [a for a in anios_c if db._anio_previo_completo(ctx["d"], a)]
    return semanal, cfg, ctx, anios, ejemplos


def calendario(ctx, cfg, anios):
    """Tabla de origenes: anio, T, g_ini, g_fin del anio del origen y el indice del origen dentro del anio."""
    d = ctx["d"]
    filas = []
    for anio in anios:
        g_ini = int(d.loc[d["anio"] == anio, "g"].min())
        g_fin = int(d.loc[d["anio"] == anio, "g"].max())
        for k, T in enumerate(range(g_ini - 1, g_fin, cfg.paso_origen)):
            filas.append({"anio": anio, "T": T, "g_ini": g_ini, "g_fin": g_fin, "k": k})
    return pd.DataFrame(filas)


def reajustes(cal, cada):
    """Origen de reajuste de cada origen: el modelo se reajusta en el primer origen de cada anio y luego
    cada 'cada' semanas; los origenes intermedios usan el ultimo ajuste (datos hasta ese origen)."""
    paso = int(np.diff(cal["T"].to_numpy()[:2])[0])
    salto = max(cada // paso, 1)
    return cal.groupby("anio")["T"].transform(lambda s: s.iloc[(np.arange(len(s)) // salto) * salto].to_numpy())


def grafo_vecinos(ctx, k=VECINOS_GRAFO):
    """Grafo simetrico de los k vecinos mas cercanos (distancia en la esfera entre los centroides
    poblacionales de municipios_coordenadas.csv): i ~ j si j esta entre los k mas cercanos de i o al
    reves. Devuelve las aristas (i < j, base 0), el numero de componentes conexas y la matriz de orden
    de vecindad (camino mas corto en el grafo), que usa W_powerlaw de hhh4."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components, shortest_path
    from scipy.spatial import cKDTree
    xyz = ctx["xyz"]
    nm = len(xyz)
    _, idx = cKDTree(xyz).query(xyz, k + 1)
    A = csr_matrix((np.ones(nm * k), (np.repeat(np.arange(nm), k), idx[:, 1:].ravel())), shape=(nm, nm))
    A = ((A + A.T) > 0).astype(float)
    n_comp, _ = connected_components(A, directed=False)
    orden = shortest_path(A, unweighted=True, directed=False)
    i, j = A.nonzero()
    aristas = pd.DataFrame({"i": i, "j": j})
    return aristas[aristas["i"] < aristas["j"]].reset_index(drop=True), n_comp, orden


def escalas_clima(ctx, hasta_g):
    """Media y desviacion de cada rezago climatico con las semanas g <= hasta_g (antes del primer
    pronostico), para estandarizar con constantes fijas que no ven el periodo de validacion."""
    d = ctx["d"]
    d = d[d["g"] <= hasta_g]
    return {v: (float(d[v].mean()), float(d[v].std())) for v in CLIMA}


def matrices_clima(ctx, esc):
    """Rezagos climaticos observados estandarizados, (variable, semana, municipio), con el cuadrado
    de la temperatura al final; NaN en las primeras semanas del panel, donde el rezago no existe."""
    d, nm, G = ctx["d"], len(ctx["munis"]), ctx["G"]
    out = []
    for v in CLIMA:
        m, s = esc[v]
        out.append(db._matriz(d, ((d[v] - m) / s).to_numpy(), nm, G).T)
    out.append(out[2] ** 2)
    return np.stack(out)


def covariables_desde(ctx, clim, esc, T, horizontes=range(1, 13)):
    """Covariables climaticas estandarizadas de las semanas objetivo T + h vistas desde el origen T,
    (horizonte, municipio, variable): los rezagos que ya ocurrieron (<= T) del panel y los demas de la
    climatologia del anio anterior, con _covs_objetivo de dengue_bench."""
    out = []
    for h in horizontes:
        X = db._covs_objetivo(ctx, clim, T, T + h)[:, :len(CLIMA)]
        Z = np.column_stack([(X[:, k] - esc[v][0]) / esc[v][1] for k, v in enumerate(CLIMA)])
        out.append(np.column_stack([Z, Z[:, 2] ** 2]))
    return np.stack(out)
