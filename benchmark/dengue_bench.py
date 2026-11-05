# -*- coding: utf-8 -*-
"""
dengue_bench.py

Benchmark de prediccion espacial y espacio-temporal del dengue municipal en Mexico.

Compara la propuesta del equipo (kriging con deriva externa en dos fases: tendencia
climatica con rezagos biologicos + kriging de residuos, incluido el bloque (X, Y, t))
con los metodos de Payares-Garcia (2026), "Poisson cokriging for public health
response", tesis doctoral, Universidad de Twente, doi:10.3990/1.9789036570558:

  - cap. 2: Poisson kriging y Poisson cokriging bivariado (ecs. 2.14, 2.21, 2.25-2.28)
  - cap. 6: Poisson (co)kriging con deriva externa (ecs. 6.4-6.9)
  - cap. 7: Poisson kriging espacio-temporal con covarianza producto-suma (ecs. 7.4-7.10)

El diseno de evaluacion (particiones aleatorias estratificadas y bloques espaciales por
k-means, niveles ordinales de riesgo por cuartiles) sigue a Wences et al., "Continuous
Spatial Prediction of Dengue Risk ... An Ordinal Regression Kriging Approach".

Las tasas se expresan por 100 000 habitantes y las poblaciones en unidades de 100 000,
de modo que Y | R ~ Poisson(n100k * R).
"""
from __future__ import annotations

import concurrent.futures as cf
import time
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from scipy.spatial import cKDTree
from scipy.stats import spearmanr, wilcoxon
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, PoissonRegressor
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, KFold, StratifiedShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

R_TIERRA = 6371.0088
ESCALA = 1e5
# Distancias menores a 1 m se tratan como cero: la identidad |a-b|^2 = 2R^2 - 2a.b deja residuos
# de redondeo del orden de 1e-4 km para un punto consigo mismo, y la pepita debe entrar en la diagonal.
CERO_KM = 1e-3

COLUMNAS = {
    "casos_confirmados": "Y",
    "casos_probables": "P",
    "casos_descartados": "D",
    "poblacion_total": "pop",
    "temperatura_media_c": "temp",
    "precipitacion_mm": "prec",
    "humedad_relativa_pct": "rh",
    "dias_con_lluvia": "rain",
}


# ---------------------------------------------------------------------------
# Configuracion
# ---------------------------------------------------------------------------
@dataclass
class Config:
    anios: tuple = (2021, 2022, 2023, 2024, 2025)
    # anual (Parte A); 50 aleatorias y 10 inicializaciones replican al articulo ORK
    n_aleatorias: int = 20
    n_inits_bloques: int = 4
    n_bloques: int = 5
    frac_prueba: float = 0.20
    vecinos: int = 50
    vecinos_geo: int = 8
    dmax: float = 300.0
    nbins: int = 15
    piso_tendencia: float = 0.10
    modelo_tendencia: str = "gbm"   # "gbm" (HistGradientBoosting) o "rf" (RandomForest)
    horizontes: tuple = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)
    piso_riesgo: float = 0.01      # piso de la media predictiva, como fraccion del riesgo medio (o de la tendencia)
    paso_origen: int = 2
    covs_anuales: tuple = ("temp", "prec", "rh", "rain", "alt", "log_pop", "urb")
    modelos_variograma: tuple = ("exponencial", "esferico")
    residuos_oof: bool = False
    pck_colocalizado: bool = True
    # soporte de area (Payares-Garcia cap. 5): discretizacion por localidades ponderadas
    celda_km: float = 10.0
    puntos_area: int = 12
    vecinos_ata: int = 25
    iter_deconv: int = 10
    pares_clase_deconv: int = 600
    lote_ata: int = 40
    radio_regularizacion: float = 150.0
    cuantil_grandes: float = 0.75
    # espacio-tiempo (Parte B)
    n_aleatorias_et: int = 2
    n_inits_bloques_et: int = 1
    vecinos_et: int = 50
    dmax_et: float = 300.0
    nbins_et: int = 10
    umax_et: int = 20
    max_pares_et: int = 60000
    folds_tendencia: int = 5
    ventana_pronostico: int = 4
    covs_semanales: tuple = ("prec_l3", "prec_l4", "temp_l2", "rh_l1", "rain_l3",
                             "sem_sin", "sem_cos", "alt", "log_pop", "urb")
    semilla: int = 123
    lote: int = 1500
    verbose: bool = True


# ---------------------------------------------------------------------------
# Datos
# ---------------------------------------------------------------------------
def cargar_panel(ruta_csv):
    """Lee el panel semanal municipal y construye los rezagos de la propuesta del equipo."""
    usar = ["cvegeo", "anio", "semana", "entidad_descripcion", "municipio_descripcion"] + list(COLUMNAS)
    df = pd.read_csv(ruta_csv, dtype={"cvegeo": str}, usecols=usar)
    df = df.rename(columns=COLUMNAS)
    df["cvegeo"] = df["cvegeo"].str.zfill(5)
    semanas = (df[["anio", "semana"]].drop_duplicates()
               .sort_values(["anio", "semana"]).reset_index(drop=True))
    semanas["g"] = np.arange(len(semanas))
    df = df.merge(semanas, on=["anio", "semana"], how="left")
    df = df.sort_values(["cvegeo", "g"]).reset_index(drop=True)
    return agregar_rezagos(df)


def agregar_rezagos(df):
    """Rezagos biologicos del marco metodologico (lluvia t-3 y t-4, temperatura t-2, humedad t-1,
    dias con lluvia t-3) y la estacionalidad; df ordenado por municipio y semana."""
    grupo = df.groupby("cvegeo", sort=False)
    df["prec_l3"] = grupo["prec"].shift(3)
    df["prec_l4"] = grupo["prec"].shift(4)
    df["temp_l2"] = grupo["temp"].shift(2)
    df["rh_l1"] = grupo["rh"].shift(1)
    df["rain_l3"] = grupo["rain"].shift(3)
    df["sem_sin"] = np.sin(2 * np.pi * df["semana"] / 52.0)
    df["sem_cos"] = np.cos(2 * np.pi * df["semana"] / 52.0)
    return df


def perturbar_panel(panel, tipo, intensidad, semilla=123):
    """Copia del panel con una perturbacion para el analisis de robustez.

    'subregistro': cada caso confirmado se registra con probabilidad 1 - intensidad (adelgazamiento
    binomial de los conteos, en los datos y en la verdad con que se evalua).
    'clima': ruido gaussiano con desviacion intensidad x (desviacion estandar de cada variable) en
    temperatura, precipitacion, humedad y dias con lluvia, y se recalculan los rezagos.
    """
    rng = np.random.default_rng(semilla)
    d = panel.copy()
    if tipo == "subregistro":
        d["Y"] = rng.binomial(d["Y"].fillna(0).astype(int).to_numpy(), 1.0 - intensidad).astype(float)
    elif tipo == "clima":
        limites = {"prec": (0, None), "rain": (0, 7), "rh": (0, 100), "temp": (None, None)}
        for v, (lo, hi) in limites.items():
            x = d[v].to_numpy(dtype=float)
            d[v] = np.clip(x + rng.normal(0, intensidad * np.nanstd(x), len(x)), lo, hi)
        d = agregar_rezagos(d.sort_values(["cvegeo", "g"]).reset_index(drop=True))
    else:
        raise ValueError(f"perturbacion desconocida: {tipo}")
    return d


def preparar_semanal(panel, geo):
    d = panel.merge(geo[["cvegeo", "lon", "lat", "alt", "urb"]], on="cvegeo", how="inner")
    d = d[d["pop"] > 0].copy()
    d["log_pop"] = np.log(d["pop"])
    d["n100k"] = d["pop"] / ESCALA
    d["tasa"] = d["Y"] / d["n100k"]
    d["z"] = np.log1p(d["tasa"])
    return d.sort_values(["cvegeo", "g"]).reset_index(drop=True)


def lonlat_a_xyz(lon, lat):
    lon = np.radians(np.asarray(lon, dtype=float))
    lat = np.radians(np.asarray(lat, dtype=float))
    return R_TIERRA * np.column_stack([np.cos(lat) * np.cos(lon),
                                       np.cos(lat) * np.sin(lon),
                                       np.sin(lat)])


def xyz_a_lonlat(xyz):
    xyz = np.atleast_2d(xyz)
    r = np.linalg.norm(xyz, axis=1)
    lat = np.degrees(np.arcsin(xyz[:, 2] / r))
    lon = np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0]))
    return lon, lat


URL_LOCALIDADES = "https://gaia.inegi.org.mx/wscatgeo/v2/localidades/{ent}/{mun}"
URL_POLIGONOS = "https://gaia.inegi.org.mx/wscatgeo/v2/geo/mgem/{ent}"


def _get_json(url, intentos=4, timeout=90):
    import requests
    for k in range(intentos):
        try:
            r = requests.get(url, timeout=timeout)
            if r.status_code == 200:
                return r.json()
        except Exception:
            pass
        time.sleep(2 * (k + 1))
    return None


def descargar_localidades(cvegeos, hilos=12, verbose=True):
    """Catalogo de localidades del INEGI (lat, lon, altitud, poblacion) para cada municipio."""
    def una(cv):
        js = _get_json(URL_LOCALIDADES.format(ent=cv[:2], mun=cv[2:]))
        return cv, (js or {}).get("datos")

    filas, faltan = [], []
    with cf.ThreadPoolExecutor(hilos) as ex:
        for k, (cv, datos) in enumerate(ex.map(una, list(cvegeos))):
            if not datos:
                faltan.append(cv)
                continue
            for d in datos:
                filas.append((cv, d.get("cve_loc"), d.get("ambito"), d.get("latitud"),
                              d.get("longitud"), d.get("altitud"), d.get("pob_total")))
            if verbose and (k + 1) % 250 == 0:
                print(f"  {k + 1}/{len(cvegeos)} municipios descargados")
    loc = pd.DataFrame(filas, columns=["cvegeo", "cve_loc", "ambito", "lat", "lon", "alt", "pob"])
    for c in ["lat", "lon", "alt", "pob"]:
        loc[c] = pd.to_numeric(loc[c], errors="coerce")
    return loc, faltan


def resumir_municipios(loc):
    """Centroide y altitud ponderados por poblacion, cabecera y fraccion urbana por municipio."""
    loc = loc.dropna(subset=["lat", "lon"]).copy()
    loc["pob"] = loc["pob"].fillna(0).clip(lower=0)
    loc[["x", "y", "z"]] = lonlat_a_xyz(loc["lon"].to_numpy(), loc["lat"].to_numpy())
    filas = []
    for cv, d in loc.groupby("cvegeo"):
        w = d["pob"].to_numpy(dtype=float)
        if w.sum() <= 0:
            w = np.ones(len(d))
        centro = (d[["x", "y", "z"]].to_numpy() * w[:, None]).sum(0) / w.sum()
        lon_c, lat_c = xyz_a_lonlat(centro)
        alt = d["alt"].to_numpy(dtype=float)
        ok = ~np.isnan(alt)
        alt_w = np.sum(alt[ok] * w[ok]) / w[ok].sum() if w[ok].sum() > 0 else np.nanmean(alt)
        urb = w[(d["ambito"] == "URBANO").to_numpy()].sum() / w.sum()
        cab = d[d["cve_loc"] == "0001"]
        filas.append({
            "cvegeo": cv, "lon": lon_c[0], "lat": lat_c[0], "alt": alt_w, "urb": urb,
            "lon_cab": cab["lon"].iloc[0] if len(cab) else np.nan,
            "lat_cab": cab["lat"].iloc[0] if len(cab) else np.nan,
            "n_localidades": len(d), "pob_localidades": d["pob"].sum(),
        })
    return pd.DataFrame(filas)


def descargar_poligonos(entidades, verbose=True):
    """Poligonos municipales del Marco Geoestadistico del INEGI (opcional, solo para mapas)."""
    import geopandas as gpd
    partes = []
    for ent in entidades:
        js = _get_json(URL_POLIGONOS.format(ent=ent))
        if js and js.get("features"):
            partes.append(gpd.GeoDataFrame.from_features(js["features"], crs="EPSG:4326"))
        elif verbose:
            print("  sin poligonos para la entidad", ent)
    return pd.concat(partes, ignore_index=True)


def discretizar_municipios(loc, celda_km=5.0, max_puntos=16):
    """Puntos de discretizacion de cada municipio a partir de sus localidades (INEGI).

    Las localidades se agregan en celdas de unos celda_km de lado; cada celda queda representada
    por su centroide ponderado por poblacion y por su poblacion total, y se conservan las
    max_puntos celdas mas pobladas. Los pesos son la poblacion de cada punto renormalizada dentro
    del municipio (Payares-Garcia, ecs. 5.7-5.8). 'cobertura' es la fraccion de la poblacion
    municipal que representan los puntos conservados.
    """
    d = loc.dropna(subset=["lat", "lon"]).copy()
    d["pob"] = d["pob"].fillna(0).clip(lower=0)
    sin_pob = d.groupby("cvegeo")["pob"].transform("sum") <= 0
    d.loc[sin_pob, "pob"] = 1.0
    d = d[d["pob"] > 0].copy()
    paso = celda_km / 111.32
    d["ix"] = np.floor(d["lon"] * np.cos(np.radians(23.0)) / paso).astype(int)
    d["iy"] = np.floor(d["lat"] / paso).astype(int)
    xyz = lonlat_a_xyz(d["lon"].to_numpy(), d["lat"].to_numpy())
    for k, c in enumerate("xyz"):
        d["w" + c] = xyz[:, k] * d["pob"].to_numpy()
    g = d.groupby(["cvegeo", "ix", "iy"], as_index=False)[["pob", "wx", "wy", "wz"]].sum()
    g = g.sort_values(["cvegeo", "pob"], ascending=[True, False]).reset_index(drop=True)
    total = g.groupby("cvegeo")["pob"].transform("sum")
    g["rango"] = g.groupby("cvegeo").cumcount()
    g = g[g["rango"] < max_puntos].copy()
    g["cobertura"] = g.groupby("cvegeo")["pob"].transform("sum") / total.loc[g.index]
    lon, lat = xyz_a_lonlat(g[["wx", "wy", "wz"]].to_numpy() / g["pob"].to_numpy()[:, None])
    g["lon"], g["lat"] = lon, lat
    g["peso"] = g["pob"] / g.groupby("cvegeo")["pob"].transform("sum")
    return g[["cvegeo", "lon", "lat", "pob", "peso", "cobertura"]].reset_index(drop=True)


def soporte_areal(disc, cvegeos, max_puntos, xyz_respaldo):
    """Arreglos P (municipio, punto, xyz) y W (municipio, punto) alineados con cvegeos.
    Los huecos tienen peso 0; un municipio sin puntos usa su centroide con peso 1."""
    N, K = len(cvegeos), int(max_puntos)
    P = np.repeat(np.asarray(xyz_respaldo, dtype=float)[:, None, :], K, axis=1)
    W = np.zeros((N, K))
    pos = pd.Series(np.arange(N), index=pd.Index(cvegeos))
    d = disc[disc["cvegeo"].isin(pos.index)].copy()
    d["k"] = d.groupby("cvegeo").cumcount()
    d = d[d["k"] < K]
    i, k = pos.loc[d["cvegeo"]].to_numpy(), d["k"].to_numpy()
    P[i, k] = lonlat_a_xyz(d["lon"].to_numpy(), d["lat"].to_numpy())
    W[i, k] = d["peso"].to_numpy()
    vacios = W.sum(1) <= 0
    W[vacios, 0] = 1.0
    W /= W.sum(1, keepdims=True)
    return P, W


def tabla_anual(panel, anio, geo):
    """Agrega el panel semanal a nivel municipio-anio."""
    d = panel[panel["anio"] == anio]
    a = (d.groupby("cvegeo")
         .agg(Y=("Y", "sum"), P=("P", "sum"), pop=("pop", "mean"), temp=("temp", "mean"),
              prec=("prec", "sum"), rh=("rh", "mean"), rain=("rain", "sum"),
              n_sem=("semana", "nunique"))
         .reset_index())
    a = a.merge(geo, on="cvegeo", how="inner")
    a = a[a["pop"] > 0].reset_index(drop=True)
    a["log_pop"] = np.log(a["pop"])
    a["n100k"] = a["pop"] / ESCALA
    a["tasa"] = a["Y"] / a["n100k"]
    a["tasa_P"] = a["P"] / a["n100k"]
    return a


# ---------------------------------------------------------------------------
# Niveles ordinales de riesgo (articulo ORK)
# ---------------------------------------------------------------------------
def umbrales_drl(tasa):
    pos = np.asarray(tasa)[np.asarray(tasa) > 0]
    return np.quantile(pos, [0.25, 0.50, 0.75])


def drl_observado(Y, tasa, umbrales):
    nivel = 1 + np.searchsorted(umbrales, tasa, side="left")
    return np.where(np.asarray(Y) == 0, 0, nivel)


def drl_predicho(Y_esperado, tasa, umbrales):
    """Nivel 0 si se esperan menos de 0.5 casos; despues, cuartiles de la tasa positiva."""
    nivel = 1 + np.searchsorted(umbrales, tasa, side="left")
    return np.where(np.asarray(Y_esperado) < 0.5, 0, nivel)


# ---------------------------------------------------------------------------
# Semivariogramas espaciales
# ---------------------------------------------------------------------------
def pares_espaciales(xyz, dmax):
    pares = cKDTree(xyz).query_pairs(dmax, output_type="ndarray")
    I, J = pares[:, 0], pares[:, 1]
    return I, J, np.linalg.norm(xyz[I] - xyz[J], axis=1)


def _clases(H, dmax, nbins):
    b = np.floor(H / (dmax / nbins)).astype(int)
    return b, (b >= 0) & (b < nbins)


def vario_clasico(z, I, J, H, dmax, nbins):
    """Estimador de Matheron para variables continuas (residuos gaussianos)."""
    b, ok = _clases(H, dmax, nbins)
    d2 = (z[I] - z[J]) ** 2
    N = np.bincount(b[ok], minlength=nbins).astype(float)
    num = np.bincount(b[ok], d2[ok], minlength=nbins)
    hm = np.bincount(b[ok], H[ok], minlength=nbins)
    with np.errstate(invalid="ignore", divide="ignore"):
        return hm / N, num / (2 * N), N


def vario_poisson(r, n, I, J, H, dmax, nbins, m):
    """Semivariograma del riesgo para conteos (Payares-Garcia, ec. 2.14; Monestiez et al. 2006).

    r: tasas Y/n; n: poblacion (o casos esperados en la version con deriva, ec. 6.5);
    m: media ponderada del riesgo (sum Y / sum n).
    """
    b, ok = _clases(H, dmax, nbins)
    w = n[I] * n[J] / (n[I] + n[J])
    termino = w * (r[I] - r[J]) ** 2 - m
    W = np.bincount(b[ok], w[ok], minlength=nbins)
    N = np.bincount(b[ok], minlength=nbins).astype(float)
    num = np.bincount(b[ok], termino[ok], minlength=nbins)
    hm = np.bincount(b[ok], H[ok], minlength=nbins)
    with np.errstate(invalid="ignore", divide="ignore"):
        return hm / N, num / (2 * W), N


def vario_cruzado_poisson(ra, rb, na, nb, I, J, H, dmax, nbins, m_ab=0.0):
    """Semivariograma cruzado (Payares-Garcia, ec. 2.21), simetrizado sobre el orden del par.

    m_ab es el riesgo conjunto: cero cuando los conteos no comparten casos
    (confirmados y probables son estatus excluyentes del mismo caso notificado).
    """
    b, ok = _clases(H, dmax, nbins)
    prod = (ra[I] - ra[J]) * (rb[I] - rb[J])
    w1 = na[I] * nb[J] / (na[I] + nb[J])
    w2 = na[J] * nb[I] / (na[J] + nb[I])
    termino = (w1 + w2) * prod - 2 * m_ab
    W = np.bincount(b[ok], (w1 + w2)[ok], minlength=nbins)
    N = np.bincount(b[ok], minlength=nbins).astype(float)
    num = np.bincount(b[ok], termino[ok], minlength=nbins)
    hm = np.bincount(b[ok], H[ok], minlength=nbins)
    with np.errstate(invalid="ignore", divide="ignore"):
        return hm / N, num / (2 * W), N


def _rho(modelo, h, a):
    h = np.asarray(h, dtype=float)
    if modelo == "exponencial":
        return np.exp(-3.0 * h / a)
    if modelo == "gaussiano":
        return np.exp(-3.0 * (h / a) ** 2)
    if modelo == "esferico":
        x = np.minimum(h / a, 1.0)
        return 1.0 - 1.5 * x + 0.5 * x ** 3
    raise ValueError(modelo)


def ajustar_variograma(h, g, N, modelos=("exponencial", "esferico"), rangos=None):
    """Minimos cuadrados ponderados por N: malla sobre el rango practico y NNLS para pepita y meseta."""
    ok = np.isfinite(g) & np.isfinite(h) & (N > 0)
    h, g, N = h[ok], np.maximum(g[ok], 0.0), N[ok]
    if len(h) < 3:
        return {"modelo": "exponencial", "c0": max(float(np.nanmean(g)) if len(g) else 0.0, 1e-12), "c": 1e-12, "a": 1.0}
    sw = np.sqrt(N / N.sum())
    if rangos is None:
        rangos = np.geomspace(max(h.min(), 1.0), 2.0 * h.max(), 40)
    mejor = None
    for modelo in modelos:
        for a in rangos:
            X = np.column_stack([np.ones_like(h), 1.0 - _rho(modelo, h, a)])
            coef, _ = nnls(X * sw[:, None], g * sw)
            sse = np.sum((sw * (X @ coef - g)) ** 2)
            if mejor is None or sse < mejor[0]:
                mejor = (sse, modelo, coef[0], coef[1], a)
    _, modelo, c0, c, a = mejor
    if c0 + c <= 0:
        c0 = max(float(np.mean(g)), 1e-12)
    return {"modelo": modelo, "c0": float(c0), "c": float(c), "a": float(a)}


def covarianza(p):
    """Covarianza estacionaria C(h) = (c0 + c) - gamma(h), con pepita solo en h = 0."""
    modelo, c0, c, a = p["modelo"], p["c0"], p["c"], p["a"]

    def C(h):
        h = np.asarray(h)
        return c * _rho(modelo, h, a) + c0 * (h < CERO_KM)
    return C


def ajustar_lmc(h, gaa, gbb, gab, N, rangos=None, rho_max=0.95):
    """Modelo lineal de corregionalizacion: pepitas independientes + exponencial con rango comun.
    La correlacion de la estructura espacial se acota en rho_max para evitar sistemas degenerados."""
    ok = np.isfinite(gaa) & np.isfinite(gbb) & np.isfinite(gab) & (N > 0)
    h, gaa, gbb, gab, N = h[ok], gaa[ok], gbb[ok], gab[ok], N[ok]
    sw = np.sqrt(N / N.sum())
    if rangos is None:
        rangos = np.geomspace(max(h.min(), 1.0), 2.0 * h.max(), 40)
    escalas = [max(np.nanmax(np.abs(v)), 1e-12) for v in (gaa, gbb, gab)]
    mejor = None
    for a in rangos:
        X = np.column_stack([np.ones_like(h), 1.0 - _rho("exponencial", h, a)])
        coefs, sse = [], 0.0
        for k, g in enumerate((gaa, gbb)):
            c, _ = nnls(X * sw[:, None], np.maximum(g, 0) * sw)
            coefs.append(c)
            sse += np.sum((sw * (X @ c - g)) ** 2) / escalas[k] ** 2
        x1 = (1.0 - _rho("exponencial", h, a)) * sw
        cab = float(x1 @ (gab * sw) / (x1 @ x1))
        sse += np.sum((sw * (cab * (1.0 - _rho("exponencial", h, a)) - gab)) ** 2) / escalas[2] ** 2
        coefs.append(cab)
        if mejor is None or sse < mejor[0]:
            mejor = (sse, a, coefs)
    _, a, (caa, cbb, cab) = mejor
    tope = rho_max * np.sqrt(caa[1] * cbb[1])
    cab = float(np.clip(cab, -tope, tope))
    B0 = np.diag([caa[0], cbb[0]])
    B1 = np.array([[caa[1], cab], [cab, cbb[1]]])
    return {"a": float(a), "B0": B0, "B1": B1}


def covarianzas_lmc(p):
    a, B0, B1 = p["a"], p["B0"], p["B1"]

    def hacer(k, l):
        def C(h):
            h = np.asarray(h, dtype=float)
            return B1[k, l] * _rho("exponencial", h, a) + B0[k, l] * (h < CERO_KM)
        return C
    return hacer(0, 0), hacer(1, 1), hacer(0, 1)


# ---------------------------------------------------------------------------
# Kriging local por lotes
# ---------------------------------------------------------------------------
def _resolver(A, b):
    try:
        return np.linalg.solve(A, b[..., None])[..., 0]
    except np.linalg.LinAlgError:
        return np.stack([np.linalg.lstsq(A[k], b[k], rcond=None)[0] for k in range(len(A))])


def _dist(Pa, Pb=None):
    """Distancias de cuerda por lotes entre puntos de la esfera: |a - b|^2 = 2R^2 - 2 a.b."""
    Pb = Pa if Pb is None else Pb
    G = np.matmul(Pa, np.swapaxes(Pb, -1, -2))
    return np.sqrt(np.maximum(2.0 * R_TIERRA ** 2 - 2.0 * G, 0.0))


def _vecinos(coords_tr, coords_te, m):
    m = int(min(m, len(coords_tr)))
    d, idx = cKDTree(coords_tr).query(coords_te, k=m)
    if m == 1:
        d, idx = d[:, None], idx[:, None]
    return idx


def kriging_ordinario(xyz_tr, z_tr, xyz_te, C, m=50, ruido=None, lote=1500):
    """Kriging ordinario local. 'ruido' agrega en la diagonal la varianza de Poisson m*/n_i
    (Poisson kriging, ec. 2.28 con una sola variable); sin ruido es el kriging clasico."""
    idx = _vecinos(xyz_tr, xyz_te, m)
    k = idx.shape[1]
    c00 = float(C(np.zeros(1))[0])
    pred = np.empty(len(xyz_te))
    var = np.empty(len(xyz_te))
    diag = np.arange(k)
    for s in range(0, len(xyz_te), lote):
        ii = idx[s:s + lote]
        P = xyz_tr[ii]
        A = np.zeros((len(ii), k + 1, k + 1))
        A[:, :k, :k] = C(_dist(P))
        A[:, diag, diag] += 1e-9 * max(c00, 1e-12)
        if ruido is not None:
            A[:, diag, diag] += ruido[ii]
        A[:, :k, k] = 1.0
        A[:, k, :k] = 1.0
        b = np.ones((len(ii), k + 1))
        b[:, :k] = C(np.linalg.norm(P - xyz_te[s:s + lote, None, :], axis=-1))
        sol = _resolver(A, b)
        lam, mu = sol[:, :k], sol[:, k]
        pred[s:s + lote] = (lam * z_tr[ii]).sum(1)
        var[s:s + lote] = c00 - (lam * b[:, :k]).sum(1) - mu
    return pred, var


def cokriging_poisson(xyz_a, ra, ruido_a, xyz_b, rb, ruido_b, xyz_te, Caa, Cbb, Cab,
                      ma=30, mb=30, lote=1000, escala_b=None):
    """Poisson cokriging ordinario bivariado (Payares-Garcia, ecs. 2.22-2.28).

    ruido_a = m*_a / n_a y ruido_b = m*_b / n_b en las diagonales; el termino cruzado
    m*_ab / n se omite porque confirmados y probables no comparten casos.
    Restricciones: sum(lambda_a) = 1, sum(lambda_b) = 0.

    Con escala_b = m*_a / m*_b se resuelve la variante estandarizada (Goovaerts, 1997):
    la variable secundaria se reescala a la media de la primaria y una sola restriccion
    sum(lambda_a) + sum(lambda_b) = 1 reemplaza a las dos anteriores.
    """
    if escala_b is not None:
        s = float(escala_b)
        rb, ruido_b = rb * s, ruido_b * s ** 2
        Cbb0, Cab0 = Cbb, Cab
        Cbb = lambda h: s ** 2 * Cbb0(h)
        Cab = lambda h: s * Cab0(h)
    ia = _vecinos(xyz_a, xyz_te, ma)
    ib = _vecinos(xyz_b, xyz_te, mb)
    ka, kb = ia.shape[1], ib.shape[1]
    K = ka + kb + (1 if escala_b is not None else 2)
    c00 = float(Caa(np.zeros(1))[0])
    pred = np.empty(len(xyz_te))
    da, db = np.arange(ka), np.arange(ka, ka + kb)
    for s in range(0, len(xyz_te), lote):
        A_i, B_i = ia[s:s + lote], ib[s:s + lote]
        Pa, Pb, P0 = xyz_a[A_i], xyz_b[B_i], xyz_te[s:s + lote, None, :]
        A = np.zeros((len(A_i), K, K))
        A[:, :ka, :ka] = Caa(_dist(Pa))
        A[:, ka:ka + kb, ka:ka + kb] = Cbb(_dist(Pb))
        cruz = Cab(_dist(Pa, Pb))
        A[:, :ka, ka:ka + kb] = cruz
        A[:, ka:ka + kb, :ka] = np.transpose(cruz, (0, 2, 1))
        A[:, da, da] += ruido_a[A_i] + 1e-9 * max(c00, 1e-12)
        A[:, db, db] += ruido_b[B_i] + 1e-9 * max(c00, 1e-12)
        b = np.zeros((len(A_i), K))
        b[:, :ka] = Caa(np.linalg.norm(Pa - P0, axis=-1))
        b[:, ka:ka + kb] = Cab(np.linalg.norm(Pb - P0, axis=-1))
        if escala_b is not None:
            A[:, :ka + kb, K - 1] = 1.0
            A[:, K - 1, :ka + kb] = 1.0
            b[:, K - 1] = 1.0
        else:
            A[:, :ka, K - 2] = 1.0
            A[:, K - 2, :ka] = 1.0
            A[:, ka:ka + kb, K - 1] = 1.0
            A[:, K - 1, ka:ka + kb] = 1.0
            b[:, K - 2] = 1.0
        sol = _resolver(A, b)
        pred[s:s + lote] = (sol[:, :ka] * ra[A_i]).sum(1) + (sol[:, ka:ka + kb] * rb[B_i]).sum(1)
    return pred


# ---------------------------------------------------------------------------
# Soporte de area: Poisson kriging area-a-area (Payares-Garcia, cap. 5)
# ---------------------------------------------------------------------------
def _dist_local(Pa, Pb):
    """Distancias por lotes en float32, centradas en el primer punto de Pa para conservar la
    precision a escala municipal; las diferencias directas dejan en cero exacto la distancia de
    un punto consigo mismo."""
    c = Pa[..., :1, :]
    A = (Pa - c).astype(np.float32)
    B = (Pb - c).astype(np.float32)
    d = A[..., :, None, :] - B[..., None, :, :]
    return np.sqrt((d * d).sum(-1))


def _promedio_puntos(f, Pa, Wa, Pb, Wb):
    """Promedio ponderado por poblacion de f(|s_u - s_v|) entre los puntos de dos areas
    (ecs. 5.7-5.8); Pa, Pb tienen forma (..., K, 3) y Wa, Wb (..., K)."""
    return np.einsum("...u,...uv,...v->...", Wa.astype(np.float32), f(_dist_local(Pa, Pb)),
                     Wb.astype(np.float32)).astype(float)


def _promedio_pares(f, P, W, I, J, lote=20000):
    out = np.empty(len(I))
    for s in range(0, len(I), lote):
        a, b = I[s:s + lote], J[s:s + lote]
        out[s:s + lote] = _promedio_puntos(f, P[a], W[a], P[b], W[b])
    return out


def distancias_areales(P, W, I, J):
    """Distancia entre areas como promedio ponderado por poblacion de las distancias entre sus
    puntos de discretizacion (Goovaerts, 2008)."""
    return _promedio_pares(lambda D: D, P, W, I, J)


def _gamma_modelo(p, h):
    h = np.asarray(h, dtype=float)
    return p["c0"] * (h > 0) + p["c"] * (1.0 - _rho(p["modelo"], h, p["a"]))


def deconvolucion(h, g, N, P, W, I, J, H, w_par, dmax, nbins, modelos=("exponencial", "esferico"),
                  iteraciones=12, max_pares_clase=1000, semilla=123):
    """Semivariograma de soporte puntual a partir del semivariograma areal (Goovaerts y Gebreab,
    2008; Payares-Garcia, sec. 5.2.3).

    Parte del modelo ajustado al semivariograma areal, lo regulariza sobre los puntos de
    discretizacion (Gamma = (C_ii + C_jj)/2 - C_ij promediado por clase con los pesos de Poisson de
    cada par) y reescala iterativamente los valores puntuales hasta que el modelo regularizado
    reproduce el semivariograma areal empirico.
    """
    rng = np.random.default_rng(semilla)
    b, ok = _clases(H, dmax, nbins)
    sel = []
    for c in range(nbins):
        ids = np.where(ok & (b == c))[0]
        if len(ids) > max_pares_clase:
            ids = rng.choice(ids, max_pares_clase, replace=False)
        sel.append(ids)
    sel = np.concatenate(sel)
    I, J, b, w_par = I[sel], J[sel], b[sel], w_par[sel]
    areas = np.unique(np.concatenate([I, J]))
    valido = np.isfinite(g) & (g > 0) & (N > 0)
    W_clase = np.bincount(b, w_par, minlength=nbins)

    def regularizar(p):
        C = covarianza(p)
        cii = np.zeros(len(P))
        cii[areas] = _promedio_pares(C, P, W, areas, areas)
        gam = 0.5 * (cii[I] + cii[J]) - _promedio_pares(C, P, W, I, J)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.bincount(b, w_par * gam, minlength=nbins) / W_clase

    def discrepancia(Gm):
        return float(np.mean(np.abs(Gm[valido] - g[valido]) / g[valido]))

    p_areal = ajustar_variograma(h, g, N, modelos)
    meseta = max(p_areal["c0"] + p_areal["c"], 1e-12)
    p_opt = p_areal
    G_opt = regularizar(p_opt)
    D0 = D_opt = discrepancia(G_opt)
    peso = np.where(valido, 1.0 + (g - G_opt) / meseta, 1.0)
    it = 0
    for it in range(1, iteraciones + 1):
        objetivo = np.where(valido, _gamma_modelo(p_opt, h) * peso, np.nan)
        p_new = ajustar_variograma(h, objetivo, N, modelos)
        G_new = regularizar(p_new)
        D_new = discrepancia(G_new)
        if D_new < D_opt:
            p_opt, G_opt, D_opt = p_new, G_new, D_new
            peso = np.where(valido, 1.0 + (g - G_new) / (meseta * np.sqrt(it + 1)), 1.0)
        else:
            peso = 1.0 + (peso - 1.0) / 2.0
        if D0 > 0 and D_opt / D0 < 0.01:
            break
    info = {"a_areal": p_areal["a"], "meseta_areal": meseta, "D_inicial": D0, "D_final": D_opt,
            "iteraciones": it}
    return p_opt, info


def kriging_poisson_ata(P, W, xyz, z, ruido, tr, te, C, m=30, lote=40):
    """Poisson kriging area-a-area (Payares-Garcia, ecs. 5.3 y 5.6-5.7; Goovaerts, 2006).

    El sistema es el del Poisson kriging ordinario con las covarianzas entre centroides
    reemplazadas por covarianzas regularizadas entre areas; z son las tasas areales, ruido el
    termino m*/n de la diagonal e indices tr, te globales. Los vecinos se eligen por centroide.
    """
    idx = tr[_vecinos(xyz[tr], xyz[te], m)]
    k = idx.shape[1]
    c00 = float(C(np.zeros(1))[0])
    diag = np.arange(k)
    pred = np.empty(len(te))
    for s in range(0, len(te), lote):
        ii, t0 = idx[s:s + lote], te[s:s + lote]
        Bt, K = len(ii), P.shape[1]
        # todos los puntos de los k vecinos en un solo eje: (B, k*K, 3)
        Pn = P[ii].reshape(Bt, k * K, 3)
        Wn = W[ii].astype(np.float32)
        Cpts = C(_dist_local(Pn, Pn)).reshape(Bt, k, K, k, K)
        Cn = np.einsum("biu,biujv,bjv->bij", Wn, Cpts, Wn).astype(float)
        C0pts = C(_dist_local(P[t0], Pn)).reshape(Bt, K, k, K)
        C0 = np.einsum("bu,bujv,bjv->bj", W[t0].astype(np.float32), C0pts, Wn).astype(float)
        A = np.zeros((len(ii), k + 1, k + 1))
        A[:, :k, :k] = Cn
        A[:, diag, diag] += ruido[ii] + 1e-9 * max(c00, 1e-12)
        A[:, :k, k] = 1.0
        A[:, k, :k] = 1.0
        b = np.ones((len(ii), k + 1))
        b[:, :k] = C0
        sol = _resolver(A, b)
        pred[s:s + lote] = (sol[:, :k] * z[ii]).sum(1)
    return pred


def preparar_soporte(a, disc, cfg):
    """Discretizacion y distancias areales de los municipios de una tabla anual."""
    xyz = a[["x", "y", "z"]].to_numpy()
    P, W = soporte_areal(disc, a["cvegeo"].to_numpy(), cfg.puntos_area, xyz)
    I, J, _ = pares_espaciales(xyz, 1.25 * cfg.dmax)
    return {"P": P, "W": W, "I": I, "J": J, "H": distancias_areales(P, W, I, J),
            "radio": radio_efectivo(P, W, xyz)}


# ---------------------------------------------------------------------------
# Tendencias (fase 1)
# ---------------------------------------------------------------------------
def glm_poisson():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         PoissonRegressor(alpha=1e-4, max_iter=3000))


def gbm(perdida="poisson", semilla=123, iteraciones=300):
    return HistGradientBoostingRegressor(loss=perdida, learning_rate=0.05, max_iter=iteraciones,
                                         max_leaf_nodes=15, min_samples_leaf=20,
                                         l2_regularization=1.0, random_state=semilla)


def lineal():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LinearRegression())


def _ajustar(modelo, X, y, w=None):
    if w is None:
        return modelo.fit(X, y)
    if hasattr(modelo, "steps"):
        return modelo.fit(X, y, **{f"{modelo.steps[-1][0]}__sample_weight": w})
    return modelo.fit(X, y, sample_weight=w)


def oof(fabrica, X, y, w=None, grupos=None, folds=5, semilla=123):
    """Predicciones fuera de pliegue (los residuos de la fase 1 no deben venir del ajuste in-sample)."""
    pred = np.empty(len(y))
    if grupos is not None:
        divisor = GroupKFold(n_splits=folds).split(X, y, grupos)
    else:
        divisor = KFold(folds, shuffle=True, random_state=semilla).split(X)
    for tr, te in divisor:
        m = _ajustar(fabrica(), X[tr], y[tr], None if w is None else w[tr])
        pred[te] = m.predict(X[te])
    return pred


# ---------------------------------------------------------------------------
# Metricas
# ---------------------------------------------------------------------------
def devianza_poisson(Y, mu):
    Y = np.asarray(Y, dtype=float)
    mu = np.maximum(np.asarray(mu, dtype=float), 1e-9)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(Y > 0, Y * np.log(Y / mu), 0.0)
    return float(np.mean(2 * (t - (Y - mu))))


def metricas_anuales(Y, n100k, tasa_pred, umbrales):
    tasa_pred = np.maximum(np.asarray(tasa_pred, dtype=float), 0.0)
    Yhat = tasa_pred * n100k
    tasa = Y / n100k
    yo = drl_observado(Y, tasa, umbrales)
    yp = drl_predicho(Yhat, tasa_pred, umbrales)
    d = yp - yo
    out = {
        "mae_ord": np.mean(np.abs(d)), "mze": np.mean(d != 0), "exactitud": np.mean(d == 0),
        "dentro_1": np.mean(np.abs(d) <= 1), "severo": np.mean(np.abs(d) >= 2),
        "sub": np.mean(d < 0), "sobre": np.mean(d > 0),
        "devianza": devianza_poisson(Y, Yhat),
        "mae_tasa": np.mean(np.abs(tasa_pred - tasa)),
        "rmse_log": np.sqrt(np.mean((np.log1p(tasa_pred) - np.log1p(tasa)) ** 2)),
        "spearman": (spearmanr(tasa_pred, tasa).correlation
                     if np.std(tasa) > 0 and np.std(tasa_pred) > 0 else np.nan),
    }
    pos = Y > 0
    out["auc_casos"] = roc_auc_score(pos, Yhat) if 0 < pos.sum() < len(pos) else np.nan
    return out


def metricas_semanales(Y, Yhat):
    Y = np.asarray(Y, dtype=float)
    Yhat = np.maximum(np.nan_to_num(np.asarray(Yhat, dtype=float)), 0.0)
    pos = Y > 0
    return {
        "devianza": devianza_poisson(Y, Yhat),
        "mae_casos": float(np.mean(np.abs(Yhat - Y))),
        "rmse_casos": float(np.sqrt(np.mean((Yhat - Y) ** 2))),
        "auc_casos": roc_auc_score(pos, Yhat) if 0 < pos.sum() < len(pos) else np.nan,
    }


# ---------------------------------------------------------------------------
# Particiones (articulo ORK, seccion 3.5)
# ---------------------------------------------------------------------------
def particiones(xyz, estratos, n_aleatorias, n_inits, n_bloques=5, frac=0.2):
    for r in range(n_aleatorias):
        sss = StratifiedShuffleSplit(n_splits=1, test_size=frac, random_state=5000 + r)
        tr, te = next(sss.split(xyz, estratos))
        yield "aleatorio", r, tr, te
    for r in range(n_inits):
        etiquetas = KMeans(n_bloques, n_init=1, random_state=7000 + r).fit_predict(xyz)
        for b in range(n_bloques):
            yield "bloques", r * n_bloques + b, np.where(etiquetas != b)[0], np.where(etiquetas == b)[0]


# ---------------------------------------------------------------------------
# Parte A: benchmark anual
# ---------------------------------------------------------------------------
METODOS_ANUALES = [
    "Constante", "Geografico 8-NN", "OK gaussiano",
    "Tendencia GLM-Poisson", "Tendencia GBM-Poisson",
    "RK gaussiano lineal (equipo)", "RK gaussiano GBM (equipo)",
    "PK (Payares cap. 2)", "PCK (Payares cap. 2)", "PCK colocalizado (Payares cap. 2)",
    "PCK colocalizado estandarizado (variante)",
    "PK-ED GLM (Payares cap. 6)", "PCK-ED GLM (Payares cap. 6)", "PK-ED GBM (extension)",
    "PK ATA (Payares cap. 5)", "PK-ED GBM ATA (extension)",
]


def predecir_particion_anual(a, tr, te, cfg, diag=None, soporte=None):
    """Devuelve {metodo: tasa predicha por 100 000} para los municipios de prueba.
    Con 'soporte' (preparar_soporte) agrega los metodos de area-a-area del cap. 5."""
    xyz = a[["x", "y", "z"]].to_numpy()
    X = a[list(cfg.covs_anuales)].to_numpy(dtype=float)
    Y, P, n = a["Y"].to_numpy(float), a["P"].to_numpy(float), a["n100k"].to_numpy(float)
    tasa, tasaP = Y / n, P / n
    xt, xe = xyz[tr], xyz[te]
    I, J, H = pares_espaciales(xt, cfg.dmax)
    vg = lambda v: vario_clasico(v, I, J, H, cfg.dmax, cfg.nbins)
    vp = lambda r, w, m: vario_poisson(r, w, I, J, H, cfg.dmax, cfg.nbins, m)
    ajustar = lambda emp: ajustar_variograma(*emp, modelos=cfg.modelos_variograma)
    out = {}
    diag = {} if diag is None else diag

    def ajuste_tendencia(fabrica, y, w=None):
        """Fase 1: residuos respecto al ajuste (como en el marco del equipo y en Payares cap. 6)
        o fuera de pliegue si cfg.residuos_oof (como en el articulo ORK)."""
        modelo = _ajustar(fabrica(), X[tr], y, w)
        if cfg.residuos_oof:
            en_tr = oof(fabrica, X[tr], y, w, folds=cfg.folds_tendencia, semilla=cfg.semilla)
        else:
            en_tr = modelo.predict(X[tr])
        return en_tr, modelo.predict(X[te])

    m_a = Y[tr].sum() / n[tr].sum()
    m_b = P[tr].sum() / n[tr].sum()
    out["Constante"] = np.full(len(te), m_a)

    idx = _vecinos(xt, xe, cfg.vecinos_geo)
    out["Geografico 8-NN"] = Y[tr][idx].sum(1) / n[tr][idx].sum(1)

    # kriging ordinario clasico de log(1 + tasa)
    z = np.log1p(tasa)
    p = ajustar(vg(z[tr]))
    diag["OK gaussiano"] = p
    zp, _ = kriging_ordinario(xt, z[tr], xe, covarianza(p), cfg.vecinos, lote=cfg.lote)
    out["OK gaussiano"] = np.expm1(zp)

    # tendencias de conteo (fase 1, Poisson con exposicion como peso)
    glm = _ajustar(glm_poisson(), X[tr], tasa[tr], n[tr])
    mu_glm_tr, mu_glm_te = glm.predict(X[tr]), glm.predict(X[te])
    out["Tendencia GLM-Poisson"] = mu_glm_te
    mu_gbm_tr, mu_gbm_te = ajuste_tendencia(lambda: gbm("poisson", cfg.semilla), tasa[tr], n[tr])
    out["Tendencia GBM-Poisson"] = mu_gbm_te

    # propuesta del equipo: tendencia (lineal o ML) + kriging de residuos sobre log(1 + tasa)
    lin = _ajustar(lineal(), X[tr], z[tr])
    e = z[tr] - lin.predict(X[tr])
    p = ajustar(vg(e))
    diag["RK gaussiano lineal (equipo)"] = p
    ep, _ = kriging_ordinario(xt, e, xe, covarianza(p), cfg.vecinos, lote=cfg.lote)
    out["RK gaussiano lineal (equipo)"] = np.expm1(lin.predict(X[te]) + ep)

    z_tr, z_te = ajuste_tendencia(lambda: gbm("squared_error", cfg.semilla), z[tr])
    e = z[tr] - z_tr
    p = ajustar(vg(e))
    diag["RK gaussiano GBM (equipo)"] = p
    ep, _ = kriging_ordinario(xt, e, xe, covarianza(p), cfg.vecinos, lote=cfg.lote)
    out["RK gaussiano GBM (equipo)"] = np.expm1(z_te + ep)

    # Poisson kriging ordinario (cap. 2, una variable)
    p = ajustar(vp(tasa[tr], n[tr], m_a))
    diag["PK (Payares cap. 2)"] = p
    rp, _ = kriging_ordinario(xt, tasa[tr], xe, covarianza(p), cfg.vecinos,
                              ruido=m_a / n[tr], lote=cfg.lote)
    out["PK (Payares cap. 2)"] = rp

    # Poisson cokriging confirmados + probables (cap. 2)
    ha, gaa, N = vp(tasa[tr], n[tr], m_a)
    _, gbb, _ = vp(tasaP[tr], n[tr], m_b)
    _, gab, _ = vario_cruzado_poisson(tasa[tr], tasaP[tr], n[tr], n[tr], I, J, H, cfg.dmax, cfg.nbins)
    lmc = ajustar_lmc(ha, gaa, gbb, gab, N)
    diag["PCK (Payares cap. 2)"] = lmc
    Caa, Cbb, Cab = covarianzas_lmc(lmc)
    half = max(cfg.vecinos // 2, 5)
    out["PCK (Payares cap. 2)"] = cokriging_poisson(
        xt, tasa[tr], m_a / n[tr], xt, tasaP[tr], m_b / n[tr], xe, Caa, Cbb, Cab, half, half)
    if cfg.pck_colocalizado:
        todos = np.concatenate([tr, te])
        args = (xt, tasa[tr], m_a / n[tr], xyz[todos], tasaP[todos], m_b / n[todos], xe,
                Caa, Cbb, Cab, half, half)
        out["PCK colocalizado (Payares cap. 2)"] = cokriging_poisson(*args)
        out["PCK colocalizado estandarizado (variante)"] = cokriging_poisson(*args, escala_b=m_a / m_b)

    # Poisson kriging con deriva externa (cap. 6): phi = Y / (n mu), E[eps] = 1.
    # La tendencia se acota por abajo (piso_tendencia * tasa media) para que municipios con
    # tendencia casi nula no produzcan razones phi extremas.
    piso_a = cfg.piso_tendencia * m_a

    def pk_ed(mu_tr, mu_te, clave):
        e_tr = n[tr] * np.maximum(mu_tr, piso_a)
        phi = Y[tr] / e_tr
        m_e = Y[tr].sum() / e_tr.sum()
        p = ajustar(vp(phi, e_tr, m_e))
        diag[clave] = p
        ep, _ = kriging_ordinario(xt, phi, xe, covarianza(p), cfg.vecinos, ruido=m_e / e_tr, lote=cfg.lote)
        return np.maximum(mu_te, piso_a) * np.maximum(ep, 0)

    out["PK-ED GLM (Payares cap. 6)"] = pk_ed(mu_glm_tr, mu_glm_te, "PK-ED GLM (Payares cap. 6)")
    out["PK-ED GBM (extension)"] = pk_ed(mu_gbm_tr, mu_gbm_te, "PK-ED GBM (extension)")

    # Poisson kriging area-a-area (cap. 5): municipios discretizados por sus localidades
    if soporte is not None:
        Ps, Ws = soporte["P"], soporte["W"]
        en_tr = np.zeros(len(a), bool)
        en_tr[tr] = True
        s = en_tr[soporte["I"]] & en_tr[soporte["J"]]
        Ia, Ja, Ha = soporte["I"][s], soporte["J"][s], soporte["H"][s]

        def pk_ata(z, expo, m_, clave):
            emp = vario_poisson(z, expo, Ia, Ja, Ha, cfg.dmax, cfg.nbins, m_)
            w_par = expo[Ia] * expo[Ja] / (expo[Ia] + expo[Ja])
            p, info = deconvolucion(*emp, Ps, Ws, Ia, Ja, Ha, w_par, cfg.dmax, cfg.nbins,
                                    cfg.modelos_variograma, cfg.iter_deconv, cfg.pares_clase_deconv,
                                    cfg.semilla)
            diag[clave] = {**p, **info}
            return kriging_poisson_ata(Ps, Ws, xyz, z, m_ / expo, tr, te, covarianza(p),
                                       cfg.vecinos_ata, cfg.lote_ata)

        out["PK ATA (Payares cap. 5)"] = pk_ata(tasa, n, m_a, "PK ATA (Payares cap. 5)")
        expo = n.copy()
        expo[tr] = n[tr] * np.maximum(mu_gbm_tr, piso_a)
        phi = np.zeros(len(a))
        phi[tr] = Y[tr] / expo[tr]
        m_e = Y[tr].sum() / expo[tr].sum()
        eps = pk_ata(phi, expo, m_e, "PK-ED GBM ATA (extension)")
        out["PK-ED GBM ATA (extension)"] = np.maximum(mu_gbm_te, piso_a) * np.maximum(eps, 0)

    # Poisson cokriging con deriva externa (cap. 6), confirmados + probables
    glm_b = _ajustar(glm_poisson(), X[tr], tasaP[tr], n[tr])
    ea = n[tr] * np.maximum(mu_glm_tr, piso_a)
    eb = n[tr] * np.maximum(glm_b.predict(X[tr]), cfg.piso_tendencia * m_b)
    fa, fb = Y[tr] / ea, P[tr] / eb
    ma_e, mb_e = Y[tr].sum() / ea.sum(), P[tr].sum() / eb.sum()
    ha, gaa, N = vp(fa, ea, ma_e)
    _, gbb, _ = vp(fb, eb, mb_e)
    _, gab, _ = vario_cruzado_poisson(fa, fb, ea, eb, I, J, H, cfg.dmax, cfg.nbins)
    lmc = ajustar_lmc(ha, gaa, gbb, gab, N)
    diag["PCK-ED GLM (Payares cap. 6)"] = lmc
    Caa, Cbb, Cab = covarianzas_lmc(lmc)
    eps = cokriging_poisson(xt, fa, ma_e / ea, xt, fb, mb_e / eb, xe, Caa, Cbb, Cab, half, half)
    out["PCK-ED GLM (Payares cap. 6)"] = np.maximum(mu_glm_te, piso_a) * np.maximum(eps, 0)

    return {k: np.maximum(np.asarray(v, dtype=float), 0.0) for k, v in out.items()}


def preparar_anual(panel, geo, anio):
    a = tabla_anual(panel, anio, geo)
    a[["x", "y", "z"]] = lonlat_a_xyz(a["lon"].to_numpy(), a["lat"].to_numpy())
    umb = umbrales_drl(a["tasa"].to_numpy())
    a["drl"] = drl_observado(a["Y"].to_numpy(), a["tasa"].to_numpy(), umb)
    return a, umb


def benchmark_anual(panel, geo, cfg, disc=None):
    """Parte A. Con 'disc' (discretizar_municipios) incluye el Poisson kriging area-a-area."""
    filas, diags, umbrales = [], [], {}
    for anio in cfg.anios:
        a, umb = preparar_anual(panel, geo, anio)
        umbrales[anio] = umb
        xyz = a[["x", "y", "z"]].to_numpy()
        t0 = time.time()
        soporte = preparar_soporte(a, disc, cfg) if disc is not None else None
        grandes = (soporte["radio"] >= np.quantile(soporte["radio"], cfg.cuantil_grandes)
                   if soporte is not None else None)
        for esquema, r, tr, te in particiones(xyz, a["drl"].to_numpy(), cfg.n_aleatorias,
                                              cfg.n_inits_bloques, cfg.n_bloques, cfg.frac_prueba):
            d = {}
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                preds = predecir_particion_anual(a, tr, te, cfg, d, soporte)
            Y, n = a["Y"].to_numpy(float)[te], a["n100k"].to_numpy(float)[te]
            for metodo, tp in preds.items():
                fila = {"anio": anio, "esquema": esquema, "particion": r, "metodo": metodo,
                        "n_prueba": len(te), **metricas_anuales(Y, n, tp, umb)}
                if grandes is not None and grandes[te].sum() >= 5:
                    gr = grandes[te]
                    mg = metricas_anuales(Y[gr], n[gr], tp[gr], umb)
                    fila.update({"mae_ord_grandes": mg["mae_ord"], "devianza_grandes": mg["devianza"]})
                filas.append(fila)
            for metodo, p in d.items():
                if "modelo" in p:
                    diags.append({"anio": anio, "esquema": esquema, "particion": r, "metodo": metodo, **p})
                else:
                    diags.append({"anio": anio, "esquema": esquema, "particion": r, "metodo": metodo,
                                  "modelo": "LMC exponencial", "a": p["a"]})
        if cfg.verbose:
            print(f"{anio}: {len(a)} municipios, umbrales DRL = {np.round(umb, 2)}, "
                  f"{time.time() - t0:.0f} s")
    return pd.DataFrame(filas), pd.DataFrame(diags), umbrales


# ---------------------------------------------------------------------------
# Semivariogramas y covarianzas espacio-temporales
# ---------------------------------------------------------------------------
def vario_et(xyz, R, E, dmax, nbins, umax, m=None, max_pares=60000, semilla=123, pares=None):
    """Semivariograma espacio-temporal empirico por clases (h, u).

    Con E y m dados es el estimador de Poisson ponderado por poblacion (Payares-Garcia,
    ec. 7.8); con E = None es el estimador clasico de Matheron (residuos gaussianos).
    La clase espacial 0 contiene los pares del mismo municipio (h = 0).
    """
    rng = np.random.default_rng(semilla)
    if pares is None:
        I, J, H = pares_espaciales(xyz, dmax)
    else:
        # pares (I, J, H) en indices de las filas de R; H puede ser la distancia areal
        I, J, H = pares
        dentro = H < dmax
        I, J, H = I[dentro], J[dentro], H[dentro]
    if len(I) > max_pares:
        s = rng.choice(len(I), max_pares, replace=False)
        I, J, H = I[s], J[s], H[s]
    nm, T = R.shape
    b = 1 + np.minimum((H / (dmax / nbins)).astype(int), nbins - 1)
    I = np.concatenate([np.arange(nm), I])
    J = np.concatenate([np.arange(nm), J])
    H = np.concatenate([np.zeros(nm), H])
    b = np.concatenate([np.zeros(nm, dtype=int), b])
    nb = nbins + 1
    num = np.zeros((nb, umax + 1))
    den = np.zeros((nb, umax + 1))
    cnt = np.zeros((nb, umax + 1))
    hsum = np.zeros((nb, umax + 1))
    for u in range(umax + 1):
        if u >= T:
            break
        for s in range(0, len(I), 20000):
            ii, jj, bb, hh = I[s:s + 20000], J[s:s + 20000], b[s:s + 20000], H[s:s + 20000]
            if u == 0:
                keep = hh > 0
                ii, jj, bb, hh = ii[keep], jj[keep], bb[keep], hh[keep]
                ordenes = [(ii, jj)]
            else:
                ordenes = [(ii, jj), (jj, ii)]
            for p, q in ordenes:
                A, B = R[p, :T - u], R[q, u:]
                if E is None:
                    t = ((A - B) ** 2).sum(1)
                    w = np.full(len(p), float(T - u))
                else:
                    Ea, Eb = E[p, :T - u], E[q, u:]
                    wm = Ea * Eb / np.maximum(Ea + Eb, 1e-12)
                    t = (wm * (A - B) ** 2).sum(1) - m * (T - u)
                    w = wm.sum(1)
                num[:, u] += np.bincount(bb, t, minlength=nb)
                den[:, u] += np.bincount(bb, w, minlength=nb)
                cnt[:, u] += np.bincount(bb, minlength=nb) * (T - u)
                hsum[:, u] += np.bincount(bb, hh, minlength=nb) * (T - u)
    with np.errstate(invalid="ignore", divide="ignore"):
        g = num / (2 * den)
        h = hsum / cnt
    uu = np.broadcast_to(np.arange(umax + 1), g.shape)
    ok = np.isfinite(g) & (cnt > 0) & ~((h == 0) & (uu == 0))
    return h[ok], uu[ok].astype(float), g[ok], cnt[ok]


def ajustar_producto_suma(h, u, g, N, rangos_s=None, rangos_t=None, interaccion_min=0.1):
    """Covarianza producto-suma (Payares-Garcia, ec. 7.10) con marginales exponenciales:
    C(h,u) = N0*1[h=u=0] + A rho_s + B rho_t + G rho_s rho_t, donde G = k * A * B >= 0.

    Con G = 0 el modelo se reduce a la suma (zonal), cuya matriz de kriging es singular sobre
    una malla completa municipio x semana (Myers y Journel, 1990); por eso se impone
    G >= interaccion_min * (A + B)."""
    g = np.maximum(g, 0.0)
    sw = np.sqrt(N / N.sum())
    hs = h[h > 0]
    if rangos_s is None:
        rangos_s = np.geomspace(max(hs.min() if len(hs) else 10.0, 10.0), 3 * max(h.max(), 10.0), 20)
    if rangos_t is None:
        rangos_t = np.geomspace(0.5, 260.0, 24)
    d = interaccion_min
    mejor = None
    for a_s in rangos_s:
        rs = _rho("exponencial", h, a_s)
        for a_t in rangos_t:
            rt = np.exp(-3.0 * u / a_t)
            X = np.column_stack([np.ones_like(h), (1 - rs) + d * (1 - rs * rt),
                                 (1 - rt) + d * (1 - rs * rt), 1 - rs * rt])
            coef, _ = nnls(X * sw[:, None], g * sw)
            sse = np.sum((sw * (X @ coef - g)) ** 2)
            if mejor is None or sse < mejor[0]:
                mejor = (sse, a_s, a_t, coef)
    _, a_s, a_t, (N0, A, B, G2) = mejor
    G = G2 + d * (A + B)
    if A + B + G <= 0:
        A = max(float(np.mean(g)), 1e-12)
    return {"tipo": "producto-suma", "a_s": float(a_s), "a_t": float(a_t), "pepita": float(N0),
            "A": float(A), "B": float(B), "G": float(G),
            "k": float(G / (A * B)) if A * B > 0 else np.nan, "escala_t": float(a_s / a_t)}


def ajustar_metrico(h, u, g, N, rangos=None, kappas=None):
    """Modelo metrico exponencial sobre el bloque (X, Y, kappa*t): la estructura del
    kriging 3D (OrdinaryKriging3D de PyKrige) que describe la propuesta del equipo."""
    g = np.maximum(g, 0.0)
    sw = np.sqrt(N / N.sum())
    if rangos is None:
        rangos = np.geomspace(20.0, 3 * max(h.max(), 20.0), 25)
    if kappas is None:
        kappas = np.geomspace(0.05, 500.0, 33)
    mejor = None
    for kap in kappas:
        d = np.sqrt(h ** 2 + (kap * u) ** 2)
        for a in rangos:
            X = np.column_stack([np.ones_like(h), 1 - np.exp(-3 * d / a)])
            coef, _ = nnls(X * sw[:, None], g * sw)
            sse = np.sum((sw * (X @ coef - g)) ** 2)
            if mejor is None or sse < mejor[0]:
                mejor = (sse, kap, a, coef)
    _, kap, a, (c0, c) = mejor
    if c0 + c <= 0:
        c0 = max(float(np.mean(g)), 1e-12)
    return {"tipo": "metrico", "a": float(a), "kappa": float(kap), "pepita": float(c0),
            "c": float(c), "escala_t": float(kap)}


def covarianza_et(p):
    if p["tipo"] == "producto-suma":
        A, B, G, N0, a_s, a_t = p["A"], p["B"], p["G"], p["pepita"], p["a_s"], p["a_t"]
        tabla_t = np.exp(-3.0 * np.arange(1000) / a_t)  # los rezagos temporales son semanas enteras

        def C(H, U):
            rs = np.exp(-3.0 * H / a_s)
            rt = tabla_t[np.minimum(np.rint(U).astype(np.int64), 999)]
            return rs * (A + G * rt) + B * rt + N0 * ((H < CERO_KM) & (U < 0.5))
        return C
    c0, c, a, kap = p["pepita"], p["c"], p["a"], p["kappa"]

    def C(H, U):
        d = np.sqrt(H ** 2 + (kap * U) ** 2)
        return c * np.exp(-3.0 * d / a) + c0 * ((H < CERO_KM) & (U < 0.5))
    return C


def kriging_et(xyz_tr, t_tr, z_tr, xyz_te, t_te, C, escala_t, m=60, ruido=None, lote=1500,
               varianza=False):
    """Kriging ordinario espacio-temporal local (ec. 7.4-7.6); vecinos en (x, y, z, escala_t * t).
    Con varianza=True devuelve tambien la varianza de kriging C(0,0) - lambda'c - mu."""
    c4_tr = np.column_stack([xyz_tr, escala_t * t_tr])
    c4_te = np.column_stack([xyz_te, escala_t * t_te])
    idx = _vecinos(c4_tr, c4_te, m)
    k = idx.shape[1]
    c00 = float(C(np.zeros(1), np.zeros(1))[0])
    pred = np.empty(len(xyz_te))
    var = np.empty(len(xyz_te))
    diag = np.arange(k)
    for s in range(0, len(xyz_te), lote):
        ii = idx[s:s + lote]
        P, T = xyz_tr[ii], t_tr[ii]
        A = np.zeros((len(ii), k + 1, k + 1))
        A[:, :k, :k] = C(_dist(P), np.abs(T[:, :, None] - T[:, None, :]))
        A[:, diag, diag] += 1e-9 * max(c00, 1e-12)
        if ruido is not None:
            A[:, diag, diag] += ruido[ii]
        A[:, :k, k] = 1.0
        A[:, k, :k] = 1.0
        b = np.ones((len(ii), k + 1))
        b[:, :k] = C(np.linalg.norm(P - xyz_te[s:s + lote, None, :], axis=-1),
                     np.abs(T - t_te[s:s + lote, None]))
        sol = _resolver(A, b)
        pred[s:s + lote] = (sol[:, :k] * z_tr[ii]).sum(1)
        var[s:s + lote] = c00 - (sol[:, :k] * b[:, :k]).sum(1) - sol[:, k]
    return (pred, np.maximum(var, 0.0)) if varianza else pred


# ---------------------------------------------------------------------------
# Espacio-tiempo con soporte de area (caps. 5 y 7 combinados; extension propuesta)
#
# Al regularizar el producto-suma sobre los puntos de discretizacion solo cambia la parte
# espacial:  C((v_i,t),(v_j,t')) = A r_ij + B rho_t(u) + G r_ij rho_t(u) + N0 q_i 1[i=j, u=0],
# con r_ij el promedio ponderado por poblacion de rho_s entre los puntos de v_i y v_j y
# q_i = sum_u w_u^2 la fraccion de la pepita puntual que sobrevive al promedio.
# ---------------------------------------------------------------------------
def soporte_semanal(geo_m, disc, cfg, dmax):
    """Discretizacion, distancias areales y pares de los municipios del panel semanal
    (geo_m indexado por cvegeo con columnas lon y lat)."""
    xyz = lonlat_a_xyz(geo_m["lon"].to_numpy(), geo_m["lat"].to_numpy())
    P, W = soporte_areal(disc, geo_m.index.to_numpy(), cfg.puntos_area, xyz)
    I, J, _ = pares_espaciales(xyz, 1.25 * dmax)
    return {"P": P, "W": W, "I": I, "J": J, "H": distancias_areales(P, W, I, J),
            "q": (W ** 2).sum(1), "Dc": _dist(xyz[None])[0], "radio": radio_efectivo(P, W, xyz),
            "radio_reg": cfg.radio_regularizacion}


def radio_efectivo(P, W, xyz):
    """Distancia media, ponderada por poblacion, de los puntos de un municipio a su centroide."""
    return (W * np.linalg.norm(P - xyz[:, None, :], axis=-1)).sum(1)


def correlacion_regularizada(a_s, sop):
    """Matriz r_ij de correlacion espacial regularizada para el rango a_s. Mas alla de
    sop['radio_reg'] km se usa la distancia entre centroides, porque el promedio sobre los
    puntos ya no cambia la correlacion."""
    f = lambda D: np.exp(-3.0 * D / a_s)
    R = f(sop["Dc"])
    cerca = sop["H"] < sop.get("radio_reg", np.inf)
    I, J = sop["I"][cerca], sop["J"][cerca]
    v = _promedio_pares(f, sop["P"], sop["W"], I, J)
    R[I, J] = v
    R[J, I] = v
    i = np.arange(len(R))
    R[i, i] = _promedio_pares(f, sop["P"], sop["W"], i, i)
    return R


def ajustar_producto_suma_ata(h, u, g, N, sop, I, J, H, filas, dmax, nbins, rangos_s=None,
                              rangos_t=None, interaccion_min=0.1, max_pares_clase=600, semilla=123):
    """Producto-suma de soporte puntual ajustado a traves del operador de regularizacion.

    Para un rango espacial fijo, el semivariograma areal regularizado
        Gamma_ij(u) = A[(r_ii + r_jj)/2 - r_ij] + B[1 - rho_t(u)]
                      + G[(r_ii + r_jj)/2 - r_ij rho_t(u)] + N0 (q_i + q_j)/2
    es lineal en (N0, A, B, G); promediado por clase de distancia areal se ajusta por NNLS al
    semivariograma espacio-temporal empirico de las areas. Asi se deconvoluciona el modelo puntual
    sin iterar (la deconvolucion iterativa de Goovaerts y Gebreab, 2008, persigue el mismo objetivo).
    h, u, g, N salen de vario_et con distancias areales; I, J, H son pares globales de entrenamiento
    y 'filas' los municipios de entrenamiento (clase h = 0).
    """
    rng = np.random.default_rng(semilla)
    g = np.maximum(g, 0.0)
    clase = np.where(h == 0, 0, 1 + np.minimum((h / (dmax / nbins)).astype(int), nbins - 1))
    b = 1 + np.minimum((H / (dmax / nbins)).astype(int), nbins - 1)
    sel = []
    for c in range(1, nbins + 1):
        ids = np.where((b == c) & (H < dmax))[0]
        if len(ids) > max_pares_clase:
            ids = rng.choice(ids, max_pares_clase, replace=False)
        sel.append(ids)
    sel = np.concatenate(sel)
    Is, Js, bs = I[sel], J[sel], b[sel]
    con_datos = np.zeros(nbins + 1, bool)
    con_datos[0] = True
    con_datos[np.unique(bs)] = True
    ok = con_datos[clase]
    u, g, N, clase = u[ok], g[ok], N[ok], clase[ok]
    sw = np.sqrt(N / N.sum())
    q = sop["q"]
    areas = np.unique(np.concatenate([filas, Is, Js]))
    hs = h[h > 0]
    if rangos_s is None:
        rangos_s = np.geomspace(max(hs.min() if len(hs) else 10.0, 10.0), 3 * max(h.max(), 10.0), 20)
    if rangos_t is None:
        rangos_t = np.geomspace(0.5, 260.0, 24)
    d = interaccion_min
    mejor = None
    for a_s in rangos_s:
        f = lambda D, a=a_s: np.exp(-3.0 * D / a)
        rii = np.zeros(len(q))
        rii[areas] = _promedio_pares(f, sop["P"], sop["W"], areas, areas)
        rij = _promedio_pares(f, sop["P"], sop["W"], Is, Js)
        mi = 0.5 * (rii[Is] + rii[Js])
        cnt = np.maximum(np.bincount(bs, minlength=nbins + 1), 1)
        X1 = np.bincount(bs, mi - rij, minlength=nbins + 1) / cnt
        X2 = np.bincount(bs, mi, minlength=nbins + 1) / cnt
        X3 = np.bincount(bs, rij, minlength=nbins + 1) / cnt
        X4 = np.bincount(bs, 0.5 * (q[Is] + q[Js]), minlength=nbins + 1) / cnt
        X1[0], X2[0], X3[0], X4[0] = 0.0, rii[filas].mean(), rii[filas].mean(), q[filas].mean()
        x1, x2, x3, x4 = X1[clase], X2[clase], X3[clase], X4[clase]
        for a_t in rangos_t:
            rt = np.exp(-3.0 * u / a_t)
            colG = x2 - x3 * rt
            X = np.column_stack([x4, x1 + d * colG, (1 - rt) + d * colG, colG])
            coef, _ = nnls(X * sw[:, None], g * sw)
            sse = np.sum((sw * (X @ coef - g)) ** 2)
            if mejor is None or sse < mejor[0]:
                mejor = (sse, a_s, a_t, coef)
    _, a_s, a_t, (N0, A, B, G2) = mejor
    G = G2 + d * (A + B)
    if A + B + G <= 0:
        A = max(float(np.mean(g)), 1e-12)
    return {"tipo": "producto-suma", "soporte": "puntual (deconvolucionado)", "a_s": float(a_s),
            "a_t": float(a_t), "pepita": float(N0), "A": float(A), "B": float(B), "G": float(G),
            "k": float(G / (A * B)) if A * B > 0 else np.nan, "escala_t": float(a_s / a_t)}


def kriging_et_ata(xyz, im_tr, t_tr, z_tr, im_te, t_te, p, Rbar, q, m=50, ruido=None, lote=1500,
                   varianza=False):
    """Poisson kriging espacio-temporal area-a-area: el sistema del cap. 7 con las covarianzas
    regularizadas sobre la discretizacion de cada municipio (cap. 5). im_* son indices de municipio
    (filas de Rbar), t_* semanas y z_tr las tasas o razones observadas. Con varianza=True devuelve
    tambien la varianza de kriging del riesgo areal (ec. 5.9 con el producto-suma regularizado)."""
    A_, B_, G_, N0, a_t, esc = p["A"], p["B"], p["G"], p["pepita"], p["a_t"], p["escala_t"]
    tabla_t = np.exp(-3.0 * np.arange(1000) / a_t)
    rho_t = lambda U: tabla_t[np.minimum(np.rint(np.abs(U)).astype(np.int64), 999)]
    idx = _vecinos(np.column_stack([xyz[im_tr], esc * t_tr]), np.column_stack([xyz[im_te], esc * t_te]), m)
    k = idx.shape[1]
    c00 = A_ + B_ + G_ + N0
    diag = np.arange(k)
    pred = np.empty(len(im_te))
    var = np.empty(len(im_te))
    for s in range(0, len(im_te), lote):
        ii = idx[s:s + lote]
        ma, ta = im_tr[ii], t_tr[ii]
        m0, t0 = im_te[s:s + lote], t_te[s:s + lote]
        Rs = Rbar[ma[:, :, None], ma[:, None, :]]
        rt = rho_t(ta[:, :, None] - ta[:, None, :])
        A = np.zeros((len(ii), k + 1, k + 1))
        A[:, :k, :k] = Rs * (A_ + G_ * rt) + B_ * rt
        A[:, diag, diag] += N0 * q[ma] + 1e-9 * max(c00, 1e-12)
        if ruido is not None:
            A[:, diag, diag] += ruido[ii]
        A[:, :k, k] = 1.0
        A[:, k, :k] = 1.0
        b = np.ones((len(ii), k + 1))
        rt0 = rho_t(ta - t0[:, None])
        mismo = (ma == m0[:, None]) & (np.abs(ta - t0[:, None]) < 0.5)
        b[:, :k] = Rbar[m0[:, None], ma] * (A_ + G_ * rt0) + B_ * rt0 + N0 * q[ma] * mismo
        sol = _resolver(A, b)
        pred[s:s + lote] = (sol[:, :k] * z_tr[ii]).sum(1)
        r00 = Rbar[m0, m0]
        var[s:s + lote] = (r00 * (A_ + G_) + B_ + N0 * q[m0]) - (sol[:, :k] * b[:, :k]).sum(1) - sol[:, k]
    return (pred, np.maximum(var, 0.0)) if varianza else pred


# ---------------------------------------------------------------------------
# Parte B: datos semanales
# ---------------------------------------------------------------------------
def _matrices(d, munis, semanas, col):
    piv = d.pivot_table(index="cvegeo", columns="g", values=col, aggfunc="first")
    return piv.reindex(index=munis, columns=semanas).to_numpy(dtype=float)


def _pk_et_ata(xyz, sop, trm, Rmat, Emat, m_, cfg):
    """Producto-suma puntual ajustado con distancias areales entre los municipios de entrenamiento
    trm (Rmat, Emat con todas las filas) y su matriz de correlacion espacial regularizada."""
    en = np.zeros(len(xyz), bool)
    en[trm] = True
    s = en[sop["I"]] & en[sop["J"]]
    pos = np.full(len(xyz), -1)
    pos[trm] = np.arange(len(trm))
    I, J, H = sop["I"][s], sop["J"][s], sop["H"][s]
    emp = vario_et(xyz[trm], Rmat[trm], Emat[trm], cfg.dmax_et, cfg.nbins_et, cfg.umax_et, m=m_,
                   max_pares=cfg.max_pares_et, semilla=cfg.semilla, pares=(pos[I], pos[J], H))
    p = ajustar_producto_suma_ata(*emp, sop, I, J, H, trm, cfg.dmax_et, cfg.nbins_et,
                                  max_pares_clase=cfg.pares_clase_deconv, semilla=cfg.semilla)
    Rbar = correlacion_regularizada(p["a_s"], sop)
    return p, Rbar


def benchmark_et_imputacion(semanal, cfg, anios=None, disc=None):
    """Parte B1: municipios retenidos durante todo el anio (imputacion del 'silencio epidemiologico').
    Con 'disc' agrega el Poisson kriging espacio-temporal area-a-area (con y sin deriva)."""
    anios = cfg.anios if anios is None else anios
    covs = list(cfg.covs_semanales)
    filas, diags = [], []
    for anio in anios:
        t0 = time.time()
        d = semanal[semanal["anio"] == anio].reset_index(drop=True)
        munis = np.sort(d["cvegeo"].unique())
        semanas = np.sort(d["g"].unique())
        geo_m = d.groupby("cvegeo")[["lon", "lat"]].first().reindex(munis)
        xyz = lonlat_a_xyz(geo_m["lon"].to_numpy(), geo_m["lat"].to_numpy())
        sop = soporte_semanal(geo_m, disc, cfg, cfg.dmax_et) if disc is not None else None
        grandes = sop["radio"] >= np.quantile(sop["radio"], cfg.cuantil_grandes) if sop is not None else None
        Ym = _matrices(d, munis, semanas, "Y")
        n_m = d.groupby("cvegeo")["n100k"].first().reindex(munis).to_numpy()
        ya = Ym.sum(1)
        ta = ya / n_m
        umb = umbrales_drl(ta)
        estr = drl_observado(ya, ta, umb)
        pos_m = {c: i for i, c in enumerate(munis)}
        d["im"] = d["cvegeo"].map(pos_m).to_numpy()
        d["it"] = np.searchsorted(semanas, d["g"].to_numpy())
        X = d[covs].to_numpy(dtype=float)
        for esquema, r, trm, tem in particiones(xyz, estr, cfg.n_aleatorias_et, cfg.n_inits_bloques_et,
                                                cfg.n_bloques, cfg.frac_prueba):
            es_tr = np.isin(d["im"].to_numpy(), trm)
            dtr, dte = d[es_tr], d[~es_tr]
            Xtr, Xte = X[es_tr], X[~es_tr]
            itr, ite = dtr["im"].to_numpy(), dte["im"].to_numpy()
            ttr, tte = dtr["it"].to_numpy().astype(float), dte["it"].to_numpy().astype(float)
            Ytr, Yte = dtr["Y"].to_numpy(float), dte["Y"].to_numpy(float)
            ntr, nte = dtr["n100k"].to_numpy(float), dte["n100k"].to_numpy(float)
            preds = {}
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                # referencias
                sem_tr = dtr.groupby("it")[["Y", "n100k"]].sum()
                tasa_sem = (sem_tr["Y"] / sem_tr["n100k"]).reindex(np.arange(len(semanas))).fillna(0).to_numpy()
                preds["Constante semanal"] = tasa_sem[dte["it"].to_numpy()]
                idx = _vecinos(xyz[trm], xyz[tem], cfg.vecinos_geo)
                vec = trm[idx]
                tasa_vec = Ym[vec].sum(1) / n_m[vec].sum(1)[:, None]
                fila_te = {m: k for k, m in enumerate(tem)}
                preds["Geografico 8-NN semanal"] = tasa_vec[[fila_te[m] for m in ite], dte["it"].to_numpy()]
                # fase 1 con los rezagos del equipo
                grupos = dtr["im"].to_numpy()
                fab_p = lambda: gbm("poisson", cfg.semilla, 200)
                fab_l2 = lambda: gbm("squared_error", cfg.semilla, 200)
                mp = _ajustar(fab_p(), Xtr, dtr["tasa"].to_numpy(), ntr)
                ml2 = _ajustar(fab_l2(), Xtr, dtr["z"].to_numpy())
                mu_te, z_te = mp.predict(Xte), ml2.predict(Xte)
                if cfg.residuos_oof:
                    mu_tr = oof(fab_p, Xtr, dtr["tasa"].to_numpy(), ntr, grupos, cfg.folds_tendencia)
                    z_tr = oof(fab_l2, Xtr, dtr["z"].to_numpy(), None, grupos, cfg.folds_tendencia)
                else:
                    mu_tr, z_tr = mp.predict(Xtr), ml2.predict(Xtr)
                preds["Tendencia GBM-Poisson"] = mu_te
                res_tr = dtr["z"].to_numpy() - z_tr
                xyz_tr, xyz_te = xyz[itr], xyz[ite]
                # equipo: kriging 3D (X, Y, t) de residuos gaussianos
                Rm = np.full(Ym.shape, np.nan)
                Rm[itr, ttr.astype(int)] = res_tr
                h, u, g, N = vario_et(xyz[trm], Rm[trm], None, cfg.dmax_et, cfg.nbins_et, cfg.umax_et,
                                      max_pares=cfg.max_pares_et, semilla=cfg.semilla)
                pm = ajustar_metrico(h, u, g, N)
                diags.append({"anio": anio, "esquema": esquema, "particion": r,
                              "metodo": "RK-ET gaussiano (equipo)", **pm})
                e_te = kriging_et(xyz_tr, ttr, res_tr, xyz_te, tte, covarianza_et(pm), pm["escala_t"],
                                  cfg.vecinos_et, lote=cfg.lote)
                preds["RK-ET gaussiano (equipo)"] = np.expm1(z_te + e_te)
                # Payares cap. 7: Poisson kriging espacio-temporal ordinario
                m_st = Ytr.sum() / (ntr.sum())
                Rm = Ym / n_m[:, None]
                Em = np.repeat(n_m[:, None], len(semanas), 1)
                h, u, g, N = vario_et(xyz[trm], Rm[trm], Em[trm], cfg.dmax_et, cfg.nbins_et, cfg.umax_et,
                                      m=m_st, max_pares=cfg.max_pares_et, semilla=cfg.semilla)
                pp = ajustar_producto_suma(h, u, g, N)
                diags.append({"anio": anio, "esquema": esquema, "particion": r,
                              "metodo": "PK-ET (Payares cap. 7)", **pp})
                preds["PK-ET (Payares cap. 7)"] = kriging_et(
                    xyz_tr, ttr, Ytr / ntr, xyz_te, tte, covarianza_et(pp), pp["escala_t"],
                    cfg.vecinos_et, ruido=m_st / ntr, lote=cfg.lote)
                # extension: deriva externa (cap. 6) dentro del kriging espacio-temporal (cap. 7)
                piso = cfg.piso_tendencia * m_st
                mu_tr, mu_te = np.maximum(mu_tr, piso), np.maximum(mu_te, piso)
                e_tr = ntr * mu_tr
                phi = Ytr / e_tr
                m_e = Ytr.sum() / e_tr.sum()
                Fm = np.full(Ym.shape, np.nan)
                Fm[itr, ttr.astype(int)] = phi
                Em = np.full(Ym.shape, np.nan)
                Em[itr, ttr.astype(int)] = e_tr
                h, u, g, N = vario_et(xyz[trm], np.nan_to_num(Fm[trm]), np.nan_to_num(Em[trm], nan=1e-12),
                                      cfg.dmax_et, cfg.nbins_et, cfg.umax_et, m=m_e,
                                      max_pares=cfg.max_pares_et, semilla=cfg.semilla)
                pe = ajustar_producto_suma(h, u, g, N)
                diags.append({"anio": anio, "esquema": esquema, "particion": r,
                              "metodo": "PK-ET-ED GBM (extension)", **pe})
                eps = kriging_et(xyz_tr, ttr, phi, xyz_te, tte, covarianza_et(pe), pe["escala_t"],
                                 cfg.vecinos_et, ruido=m_e / e_tr, lote=cfg.lote)
                preds["PK-ET-ED GBM (extension)"] = mu_te * np.maximum(eps, 0)
                # extension: soporte de area (cap. 5) en el kriging espacio-temporal, con y sin deriva
                if sop is not None:
                    E_pob = np.repeat(n_m[:, None], len(semanas), 1)
                    p, Rbar = _pk_et_ata(xyz, sop, trm, Ym / n_m[:, None], E_pob, m_st, cfg)
                    diags.append({"anio": anio, "esquema": esquema, "particion": r,
                                  "metodo": "PK-ET ATA (caps. 5 y 7)", **p})
                    preds["PK-ET ATA (caps. 5 y 7)"] = kriging_et_ata(
                        xyz, itr, ttr, Ytr / ntr, ite, tte, p, Rbar, sop["q"], cfg.vecinos_et,
                        ruido=m_st / ntr, lote=cfg.lote)
                    p, Rbar = _pk_et_ata(xyz, sop, trm, np.nan_to_num(Fm), np.nan_to_num(Em, nan=1e-12),
                                         m_e, cfg)
                    diags.append({"anio": anio, "esquema": esquema, "particion": r,
                                  "metodo": "PK-ET-ED GBM ATA (extension)", **p})
                    eps = kriging_et_ata(xyz, itr, ttr, phi, ite, tte, p, Rbar, sop["q"], cfg.vecinos_et,
                                         ruido=m_e / e_tr, lote=cfg.lote)
                    preds["PK-ET-ED GBM ATA (extension)"] = mu_te * np.maximum(eps, 0)
            for metodo, tp in preds.items():
                tp = np.maximum(np.asarray(tp, dtype=float), 0)
                Yhat = tp * nte
                sem = metricas_semanales(Yte, Yhat)
                agg = pd.DataFrame({"im": ite, "Y": Yte, "Yhat": Yhat}).groupby("im").sum()
                n_agg = n_m[agg.index.to_numpy()]
                anual = metricas_anuales(agg["Y"].to_numpy(), n_agg, agg["Yhat"].to_numpy() / n_agg, umb)
                fila = {"anio": anio, "esquema": esquema, "particion": r, "metodo": metodo,
                        **sem, "mae_ord_anual": anual["mae_ord"], "devianza_anual": anual["devianza"],
                        "spearman_anual": anual["spearman"]}
                if grandes is not None and grandes[agg.index.to_numpy()].sum() >= 5:
                    gr = grandes[agg.index.to_numpy()]
                    fila["devianza_grandes"] = metricas_semanales(Yte[grandes[ite]], Yhat[grandes[ite]])["devianza"]
                    fila["mae_ord_anual_grandes"] = metricas_anuales(
                        agg["Y"].to_numpy()[gr], n_agg[gr], agg["Yhat"].to_numpy()[gr] / n_agg[gr], umb)["mae_ord"]
                filas.append(fila)
        if cfg.verbose:
            print(f"{anio}: imputacion espacio-temporal lista ({time.time() - t0:.0f} s)")
    return pd.DataFrame(filas), pd.DataFrame(diags)


def _anio_previo_completo(d, anio, semanas_min=40):
    """El pronostico de un anio entrena la tendencia y los semivariogramas con el anio anterior, que
    debe estar casi completo (2020 solo tiene 5 semanas en el panel)."""
    return d.loc[d["anio"] == anio - 1, "semana"].nunique() >= semanas_min


def benchmark_et_pronostico(semanal, cfg, anios=None, disc=None):
    """Parte B2: pronostico a una semana de todos los municipios con datos hasta t-1.
    La tendencia se entrena con los anios previos y los variogramas con el anio anterior.
    Con 'disc' agrega el Poisson kriging espacio-temporal area-a-area (con y sin deriva)."""
    anios = [a for a in (cfg.anios if anios is None else anios) if _anio_previo_completo(semanal, a)]
    covs = list(cfg.covs_semanales)
    filas, diags = [], []
    d = semanal.reset_index(drop=True)
    munis = np.sort(d["cvegeo"].unique())
    pos_m = {c: i for i, c in enumerate(munis)}
    d["im"] = d["cvegeo"].map(pos_m).to_numpy()
    geo_m = d.groupby("cvegeo")[["lon", "lat"]].first().reindex(munis)
    xyz = lonlat_a_xyz(geo_m["lon"].to_numpy(), geo_m["lat"].to_numpy())
    sop = soporte_semanal(geo_m, disc, cfg, cfg.dmax_et) if disc is not None else None
    grandes = sop["radio"] >= np.quantile(sop["radio"], cfg.cuantil_grandes) if sop is not None else None
    n_m = d.groupby("cvegeo")["n100k"].mean().reindex(munis).to_numpy()
    X = d[covs].to_numpy(dtype=float)
    G = int(d["g"].max()) + 1
    Ym = np.zeros((len(munis), G))
    Nm = np.repeat(n_m[:, None], G, 1)
    Ym[d["im"].to_numpy(), d["g"].to_numpy()] = d["Y"].to_numpy()
    Nm[d["im"].to_numpy(), d["g"].to_numpy()] = d["n100k"].to_numpy()
    L = cfg.ventana_pronostico
    for anio in anios:
        t0 = time.time()
        g_ini = int(d.loc[d["anio"] == anio, "g"].min())
        g_fin = int(d.loc[d["anio"] == anio, "g"].max())
        hist = (d["g"] < g_ini).to_numpy()
        actual = (d["anio"] == anio).to_numpy()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fab_p = lambda: gbm("poisson", cfg.semilla, 200)
            fab_l2 = lambda: gbm("squared_error", cfg.semilla, 200)
            grupos = d.loc[hist, "im"].to_numpy()
            mu = np.empty(len(d))
            zt = np.empty(len(d))
            mp = _ajustar(fab_p(), X[hist], d.loc[hist, "tasa"].to_numpy(), d.loc[hist, "n100k"].to_numpy())
            ml2 = _ajustar(fab_l2(), X[hist], d.loc[hist, "z"].to_numpy())
            mu[~hist] = mp.predict(X[~hist])
            zt[~hist] = ml2.predict(X[~hist])
            if cfg.residuos_oof:
                mu[hist] = oof(fab_p, X[hist], d.loc[hist, "tasa"].to_numpy(), d.loc[hist, "n100k"].to_numpy(),
                               grupos, cfg.folds_tendencia)
                zt[hist] = oof(fab_l2, X[hist], d.loc[hist, "z"].to_numpy(), None, grupos, cfg.folds_tendencia)
            else:
                mu[hist], zt[hist] = mp.predict(X[hist]), ml2.predict(X[hist])
        piso = cfg.piso_tendencia * d.loc[hist, "Y"].sum() / d.loc[hist, "n100k"].sum()
        MU = np.full((len(munis), G), np.nan)
        MU[d["im"].to_numpy(), d["g"].to_numpy()] = np.maximum(mu, piso)
        RES = np.full((len(munis), G), np.nan)
        RES[d["im"].to_numpy(), d["g"].to_numpy()] = d["z"].to_numpy() - zt
        # variogramas con el anio anterior completo
        prev = np.arange(int(d.loc[d["anio"] == anio - 1, "g"].min()), g_ini)
        R_prev = Ym[:, prev] / Nm[:, prev]
        m_prev = Ym[:, prev].sum() / Nm[:, prev].sum()
        h, u, g, N = vario_et(xyz, R_prev, Nm[:, prev], cfg.dmax_et, cfg.nbins_et, cfg.umax_et,
                              m=m_prev, max_pares=cfg.max_pares_et, semilla=cfg.semilla)
        pp = ajustar_producto_suma(h, u, g, N)
        E_prev = Nm[:, prev] * MU[:, prev]
        F_prev = Ym[:, prev] / E_prev
        me_prev = Ym[:, prev].sum() / E_prev.sum()
        h, u, g, N = vario_et(xyz, F_prev, E_prev, cfg.dmax_et, cfg.nbins_et, cfg.umax_et,
                              m=me_prev, max_pares=cfg.max_pares_et, semilla=cfg.semilla)
        pe = ajustar_producto_suma(h, u, g, N)
        h, u, g, N = vario_et(xyz, np.nan_to_num(RES[:, prev]), None, cfg.dmax_et, cfg.nbins_et,
                              cfg.umax_et, max_pares=cfg.max_pares_et, semilla=cfg.semilla)
        pm = ajustar_metrico(h, u, g, N)
        for nombre, p in [("PK-ET (Payares cap. 7)", pp), ("PK-ET-ED GBM (extension)", pe),
                          ("RK-ET gaussiano (equipo)", pm)]:
            diags.append({"anio": anio, "metodo": nombre, **p})
        Cp, Ce, Cm = covarianza_et(pp), covarianza_et(pe), covarianza_et(pm)
        nm = len(munis)
        if sop is not None:
            todos = np.arange(nm)
            pa, Rbar_a = _pk_et_ata(xyz, sop, todos, R_prev, Nm[:, prev], m_prev, cfg)
            pea, Rbar_ea = _pk_et_ata(xyz, sop, todos, F_prev, E_prev, me_prev, cfg)
            for nombre, p in [("PK-ET ATA (caps. 5 y 7)", pa), ("PK-ET-ED GBM ATA (extension)", pea)]:
                diags.append({"anio": anio, "metodo": nombre, **p})
        acumulado = {k: [] for k in ["Persistencia", "Media movil 4 semanas", "Tendencia GBM-Poisson",
                                     "RK-ET gaussiano (equipo)", "PK-ET (Payares cap. 7)",
                                     "PK-ET-ED GBM (extension)"]
                     + (["PK-ET ATA (caps. 5 y 7)", "PK-ET-ED GBM ATA (extension)"] if sop is not None else [])}
        Yobs = []
        for gt in range(g_ini, g_fin + 1):
            ventana = np.arange(max(gt - L, 0), gt)
            ii = np.repeat(np.arange(nm), len(ventana))
            tt = np.tile(ventana, nm).astype(float)
            xyz_tr = xyz[ii]
            xyz_te = xyz
            t_te = np.full(nm, float(gt))
            Y_v, N_v = Ym[ii, tt.astype(int)], Nm[ii, tt.astype(int)]
            n_t = Nm[:, gt]
            acumulado["Persistencia"].append(Ym[:, gt - 1] / Nm[:, gt - 1] * n_t)
            acumulado["Media movil 4 semanas"].append(Ym[:, ventana].mean(1) / Nm[:, ventana].mean(1) * n_t)
            acumulado["Tendencia GBM-Poisson"].append(MU[:, gt] * n_t)
            r_k = kriging_et(xyz_tr, tt, Y_v / N_v, xyz_te, t_te, Cp, pp["escala_t"], cfg.vecinos_et,
                             ruido=m_prev / N_v, lote=cfg.lote)
            acumulado["PK-ET (Payares cap. 7)"].append(np.maximum(r_k, 0) * n_t)
            E_v = N_v * MU[ii, tt.astype(int)]
            eps = kriging_et(xyz_tr, tt, Y_v / E_v, xyz_te, t_te, Ce, pe["escala_t"], cfg.vecinos_et,
                             ruido=me_prev / E_v, lote=cfg.lote)
            acumulado["PK-ET-ED GBM (extension)"].append(MU[:, gt] * np.maximum(eps, 0) * n_t)
            if sop is not None:
                todos = np.arange(nm)
                r_a = kriging_et_ata(xyz, ii, tt, Y_v / N_v, todos, t_te, pa, Rbar_a, sop["q"],
                                     cfg.vecinos_et, ruido=m_prev / N_v, lote=cfg.lote)
                acumulado["PK-ET ATA (caps. 5 y 7)"].append(np.maximum(r_a, 0) * n_t)
                eps_a = kriging_et_ata(xyz, ii, tt, Y_v / E_v, todos, t_te, pea, Rbar_ea, sop["q"],
                                       cfg.vecinos_et, ruido=me_prev / E_v, lote=cfg.lote)
                acumulado["PK-ET-ED GBM ATA (extension)"].append(MU[:, gt] * np.maximum(eps_a, 0) * n_t)
            e_k = kriging_et(xyz_tr, tt, np.nan_to_num(RES[ii, tt.astype(int)]), xyz_te, t_te, Cm,
                             pm["escala_t"], cfg.vecinos_et, lote=cfg.lote)
            zt_g = np.full(nm, np.nan)
            sel = actual & (d["g"].to_numpy() == gt)
            zt_g[d.loc[sel, "im"].to_numpy()] = zt[sel]
            acumulado["RK-ET gaussiano (equipo)"].append(np.maximum(np.expm1(zt_g + e_k), 0) * n_t)
            Yobs.append(Ym[:, gt])
        semanas_anio = len(Yobs)
        Yobs = np.concatenate(Yobs)
        gr = np.tile(grandes, semanas_anio) if grandes is not None else None
        for metodo, v in acumulado.items():
            fila = {"anio": anio, "metodo": metodo, **metricas_semanales(Yobs, np.concatenate(v))}
            if gr is not None:
                mg = metricas_semanales(Yobs[gr], np.concatenate(v)[gr])
                fila.update({"devianza_grandes": mg["devianza"], "auc_casos_grandes": mg["auc_casos"]})
            filas.append(fila)
        if cfg.verbose:
            print(f"{anio}: pronostico a una semana listo ({time.time() - t0:.0f} s)")
    return pd.DataFrame(filas), pd.DataFrame(diags)


# ---------------------------------------------------------------------------
# Parte C: pronostico a 1-12 semanas con intervalos de prediccion
# ---------------------------------------------------------------------------
TAUS = np.array([0.01, 0.025, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5,
                 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.975, 0.99])
ALFAS = np.array([0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
VARS_CLIMA = ("prec", "temp", "rh", "rain")


def cuantiles_conteo(media, var, taus=TAUS):
    """Cuantiles de la distribucion predictiva de los casos: binomial negativa con la media y la
    varianza dadas (Poisson-Gamma), o Poisson si no hay sobredispersion."""
    from scipy.stats import nbinom, poisson
    media = np.maximum(np.nan_to_num(np.asarray(media, dtype=float)), 0.0)
    var = np.maximum(np.nan_to_num(np.asarray(var, dtype=float)), media)
    Q = np.zeros((len(media), len(taus)))
    sobre = (var > media * (1 + 1e-9)) & (media > 0)
    pois = (~sobre) & (media > 0)
    if pois.any():
        Q[pois] = poisson.ppf(taus[None, :], media[pois][:, None])
    if sobre.any():
        p = media[sobre] / var[sobre]
        r = media[sobre] ** 2 / (var[sobre] - media[sobre])
        Q[sobre] = nbinom.ppf(taus[None, :], r[:, None], p[:, None])
    return Q


Z_PLN = np.linspace(-5.0, 5.0, 61)
W_PLN = np.exp(-Z_PLN ** 2 / 2) / np.exp(-Z_PLN ** 2 / 2).sum()
Y_DENSO = 60


def parametros_pln(media, var, t2=0.0):
    """Parametros (m, s) de la Poisson-lognormal: Y | lam ~ Poisson(lam), log lam ~ N(m, s^2). Con
    t2 = 0 tiene la media y la varianza del metodo: s0^2 = log(1 + phi), phi = (var - media) / media^2
    y m = log(media) - s0^2 / 2. La calibracion suma t2 a la varianza del logaritmo sin mover m (la
    mediana de lam): el intervalo se abre sin cambiar el centro del pronostico."""
    media = np.maximum(np.nan_to_num(np.asarray(media, dtype=float)), 0.0)
    var = np.maximum(np.nan_to_num(np.asarray(var, dtype=float)), media)
    phi = np.where(media > 0, (var - media) / np.maximum(media, 1e-12) ** 2, 0.0)
    s02 = np.log1p(phi)
    return np.log(np.maximum(media, 1e-300)) - s02 / 2, np.sqrt(s02 + t2)


def cdf_pln(y, m, s, b=0.0):
    """P(Y <= y) de la Poisson-lognormal (un y por renglon), con b casos de fondo: Y | lam ~ Poisson(lam + b).
    Hasta Y_DENSO, cuadratura sobre la normal de log lam; mas arriba, la aproximacion normal de log G,
    G ~ Gamma(y + 1), pues P(Y <= y) = P(lam < G) (b es pequeno frente a esos conteos)."""
    from scipy.special import digamma, pdtr, polygamma
    from scipy.stats import norm
    y = np.asarray(y, dtype=float)
    b = np.broadcast_to(np.asarray(b, dtype=float), y.shape)
    F = np.zeros(len(y))
    chico = (y >= 0) & (y <= Y_DENSO)
    if chico.any():
        lam = np.exp(m[chico, None] + s[chico, None] * Z_PLN[None, :]) + b[chico, None]
        F[chico] = pdtr(y[chico, None], lam) @ W_PLN
    grande = y > Y_DENSO
    if grande.any():
        yy = y[grande] + 1
        F[grande] = norm.cdf((digamma(yy) - m[grande]) / np.sqrt(s[grande] ** 2 + polygamma(1, yy)))
    return F


def cuantiles_pln(m, s, taus=TAUS, b=0.0):
    """Cuantiles de la Poisson-lognormal (m, s) con b casos de fondo: hasta Y_DENSO, de la funcion de
    distribucion por cuadratura; por encima, invirtiendo la aproximacion normal de log Gamma."""
    from scipy.stats import norm
    taus = np.asarray(taus, dtype=float)
    Q = np.zeros((len(m), len(taus)))
    b = np.broadcast_to(np.asarray(b, dtype=float), np.shape(m))
    lam = np.exp(m[:, None] + s[:, None] * Z_PLN[None, :]) + b[:, None]
    act = np.exp(-lam) @ W_PLN < taus.max()
    if not act.any():
        return Q
    lam = lam[act]
    p = np.exp(-lam)
    acum = p.copy()
    F = np.empty((len(lam), Y_DENSO + 1))
    F[:, 0] = acum @ W_PLN
    for k in range(1, Y_DENSO + 1):
        p = p * lam / k
        acum += p
        F[:, k] = acum @ W_PLN
    Qa = (F[:, :, None] < taus[None, None, :]).sum(1).astype(float)
    r, c = np.nonzero(Qa > Y_DENSO)
    if len(r):
        ma, sa, z = m[act][r], s[act][r], norm.ppf(taus[c])
        u = np.maximum(ma + z * sa, np.log(Y_DENSO + 0.5))
        for _ in range(10):
            u = ma + z * np.sqrt(sa ** 2 + np.exp(-u))
        Qa[r, c] = np.maximum(np.ceil(np.exp(u) - 0.5), Y_DENSO + 1)
    Q[act] = Qa
    return Q


def cuantiles_predictiva(media, var, taus=TAUS, t2=None, pln=None):
    """Cuantiles de la predictiva: binomial negativa de momentos si t2 es None (sin calibrar) o
    Poisson-lognormal con la varianza adicional del logaritmo t2 (calibrada). pln = (m, s, b) da
    directamente los parametros de la Poisson-lognormal (por ejemplo con el cono monotono o el piso)."""
    if pln is not None:
        return cuantiles_pln(pln[0], pln[1], taus, pln[2])
    if t2 is None:
        return cuantiles_conteo(media, var, taus)
    return cuantiles_pln(*parametros_pln(media, var, t2), taus)


TAUS_99 = np.array([0.005, 0.995])


def puntajes_conteo(Y, media, var, t2=None, pln=None):
    """Puntajes de cada pronostico (un valor por municipio-semana): WIS con 23 cuantiles (Bracher et
    al., 2021), si el observado cae en los intervalos de 50, 90, 95 y 99 %, ancho del intervalo de
    90 %, error absoluto de la mediana y puntaje de Brier de P(Y >= 1). t2: ver cuantiles_predictiva."""
    Y = np.asarray(Y, dtype=float)
    Q = cuantiles_predictiva(media, var, np.concatenate([TAUS, TAUS_99]), t2, pln)
    t = {round(x, 3): k for k, x in enumerate(TAUS)}
    med = Q[:, t[0.5]]
    wis = 0.5 * np.abs(Y - med)
    out = {}
    for a in ALFAS:
        l, u = Q[:, t[round(a / 2, 3)]], Q[:, t[round(1 - a / 2, 3)]]
        wis = wis + (a / 2) * ((u - l) + (2 / a) * np.maximum(l - Y, 0) + (2 / a) * np.maximum(Y - u, 0))
        if round(a, 2) in (0.5, 0.1, 0.05):
            out[f"cobertura_{int(round(100 * (1 - a)))}"] = ((Y >= l) & (Y <= u)).astype(float)
        if round(a, 2) == 0.1:
            out["ancho_90"] = u - l
    out["cobertura_99"] = ((Y >= Q[:, -2]) & (Y <= Q[:, -1])).astype(float)
    out["wis"] = wis / (len(ALFAS) + 0.5)
    out["mae_mediana"] = np.abs(Y - med)
    out["brier"] = (prob_al_menos_un_caso(media, var, t2, pln) - (Y >= 1)) ** 2
    # WIS en escala log (Bosse et al., 2023): el mismo puntaje sobre log(1 + Y), con los cuantiles transformados
    # (el logaritmo es monotono, asi que los cuantiles de log(1 + Y) son log(1 + q)); mide errores relativos.
    Yl, Ql = np.log1p(Y), np.log1p(np.maximum(Q, 0.0))
    med_l = Ql[:, t[0.5]]
    wis_l = 0.5 * np.abs(Yl - med_l)
    for a in ALFAS:
        l, u = Ql[:, t[round(a / 2, 3)]], Ql[:, t[round(1 - a / 2, 3)]]
        wis_l = wis_l + (a / 2) * ((u - l) + (2 / a) * np.maximum(l - Yl, 0) + (2 / a) * np.maximum(Yl - u, 0))
    out["wis_log"] = wis_l / (len(ALFAS) + 0.5)
    return out


def metricas_probabilisticas(Y, media, var):
    """Promedios de puntajes_conteo mas la devianza de Poisson de la media y el AUC."""
    out = {k: float(np.mean(v)) for k, v in puntajes_conteo(Y, media, var).items()}
    out.update({k: v for k, v in metricas_semanales(Y, media).items() if k in ("devianza", "auc_casos")})
    return out


REZAGOS_EQUIPO = (("prec", 3), ("prec", 4), ("temp", 2), ("rh", 1), ("rain", 3))
COVS_PRONOSTICO = ["prec_l3", "prec_l4", "temp_l2", "rh_l1", "rain_l3", "sem_sin", "sem_cos", "alt", "log_pop", "urb"]


def fabrica_tendencia(cfg, perdida):
    """Aprendiz de la fase 1. 'gbm' es HistGradientBoosting; 'rf' es un bosque aleatorio con criterio
    de Poisson o cuadratico (el regression_model de PyKrige RegressionKriging cumple este papel)."""
    if cfg.modelo_tendencia == "rf":
        from sklearn.ensemble import RandomForestRegressor
        criterio = "poisson" if perdida == "poisson" else "squared_error"
        return lambda: RandomForestRegressor(n_estimators=150, criterion=criterio, min_samples_leaf=30,
                                             max_features=0.6, max_samples=0.5, n_jobs=-1,
                                             random_state=cfg.semilla)
    return lambda: gbm(perdida, cfg.semilla, 200)


def _matriz(d, valores, nm, G):
    M = np.full((nm, G), np.nan)
    M[d["im"].to_numpy(), d["g"].to_numpy()] = valores
    return M


def _contexto_semanal(semanal, disc, cfg):
    d = semanal.sort_values(["cvegeo", "g"]).reset_index(drop=True).copy()
    munis = np.sort(d["cvegeo"].unique())
    nm = len(munis)
    d["im"] = d["cvegeo"].map({c: i for i, c in enumerate(munis)}).to_numpy()
    geo_m = d.groupby("cvegeo")[["lon", "lat"]].first().reindex(munis)
    xyz = lonlat_a_xyz(geo_m["lon"].to_numpy(), geo_m["lat"].to_numpy())
    n_m = d.groupby("cvegeo")["n100k"].mean().reindex(munis).to_numpy()
    G = int(d["g"].max()) + 1
    Ym = np.zeros((nm, G))
    Nm = np.repeat(n_m[:, None], G, 1)
    Ym[d["im"].to_numpy(), d["g"].to_numpy()] = d["Y"].to_numpy()
    Nm[d["im"].to_numpy(), d["g"].to_numpy()] = d["n100k"].to_numpy()
    return {"d": d, "munis": munis, "geo_m": geo_m, "xyz": xyz, "Ym": Ym, "Nm": Nm, "G": G,
            "clima": {v: _matriz(d, d[v].to_numpy(), nm, G) for v in VARS_CLIMA},
            "semana": d.groupby("g")["semana"].first().reindex(np.arange(G)).to_numpy(),
            "estaticas": d.groupby("im")[["alt", "log_pop", "urb", "n100k"]].last().reindex(np.arange(nm)),
            "sop": soporte_semanal(geo_m, disc, cfg, cfg.dmax_et) if disc is not None else None}


def _climatologia(ctx, hasta_g, ventana=5):
    """Media de cada variable climatica por municipio y semana del anio, con los datos de las semanas
    globales 0, ..., hasta_g, suavizada con una media movil circular de 'ventana' semanas (con pocos
    anios por semana, el promedio de una sola semana es ruidoso)."""
    sem = ctx["semana"][:hasta_g + 1]
    out = {}
    for v in VARS_CLIMA:
        M = ctx["clima"][v][:, :hasta_g + 1]
        C = np.full((M.shape[0], 52), np.nan)
        for w in range(1, 53):
            cols = np.where(np.minimum(sem, 52) == w)[0]
            if len(cols):
                C[:, w - 1] = np.nanmean(M[:, cols], axis=1)
        C = np.where(np.isnan(C), np.nanmean(M, axis=1)[:, None], C)
        r = ventana // 2
        C = np.mean([np.roll(C, k, axis=1) for k in range(-r, r + 1)], axis=0)
        out[v] = np.concatenate([C[:, -1:], C, C[:, -1:]], axis=1)  # indice = semana (1..53); 53 -> 52
    return out


def _semana_del_anio(ctx, T, g):
    if g < ctx["G"]:
        return int(ctx["semana"][g])
    return int((ctx["semana"][T] + (g - T) - 1) % 52 + 1)


def _covs_objetivo(ctx, clim, T, g):
    """Covariables de la fase 1 para la semana objetivo g vistas desde el origen T. Los rezagos
    biologicos del equipo que caen en semanas ya observadas (<= T) se toman del panel; los que caerian
    despues de T se reemplazan por la climatologia de esa semana del anio, de modo que ningun
    pronostico usa clima futuro."""
    nm = len(ctx["munis"])
    cols = []
    for v, l in REZAGOS_EQUIPO:
        s = g - l
        cols.append(ctx["clima"][v][:, s] if s <= T else clim[v][:, _semana_del_anio(ctx, T, s)])
    w = _semana_del_anio(ctx, T, g)
    est = ctx["estaticas"]
    cols += [np.full(nm, np.sin(2 * np.pi * w / 52.0)), np.full(nm, np.cos(2 * np.pi * w / 52.0)),
             est["alt"].to_numpy(), est["log_pop"].to_numpy(), est["urb"].to_numpy()]
    return np.column_stack(cols)


def _modelo_tendencia(ctx, entrenar, cfg):
    """Fase 1 entrenada con las filas 'entrenar': modelos de Poisson (tasa) y cuadratico
    (log(1 + tasa)), sus predicciones en todas las filas observadas (MU, ZT, RES) y la sobredispersion
    1/k de la tendencia sola."""
    d, nm, G = ctx["d"], len(ctx["munis"]), ctx["G"]
    X = d[COVS_PRONOSTICO].to_numpy(dtype=float)
    tasa, n100k, z = d["tasa"].to_numpy(), d["n100k"].to_numpy(), d["z"].to_numpy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mp = _ajustar(fabrica_tendencia(cfg, "poisson")(), X[entrenar], tasa[entrenar], n100k[entrenar])
        ml2 = _ajustar(fabrica_tendencia(cfg, "squared_error")(), X[entrenar], z[entrenar])
        mu, zt = mp.predict(X), ml2.predict(X)
    piso = cfg.piso_tendencia * d.loc[entrenar, "Y"].sum() / n100k[entrenar].sum()
    mu = np.maximum(mu, piso)
    esp = n100k[entrenar] * mu[entrenar]
    y = d.loc[entrenar, "Y"].to_numpy()
    return {"mp": mp, "ml2": ml2, "piso": piso, "MU": _matriz(d, mu, nm, G), "ZT": _matriz(d, zt, nm, G),
            "RES": _matriz(d, z - zt, nm, G),
            "inv_k": max(np.sum((y - esp) ** 2 - esp) / np.sum(esp ** 2), 0.0)}


def _predecir_tendencia(mod, Xf):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.maximum(mod["mp"].predict(Xf), mod["piso"]), mod["ml2"].predict(Xf)


REZAGOS_CASOS = 4      # semanas de incidencia propia que ve la tendencia dinamica (T, T-1, T-2, T-3)
HOJA_MIN_DINAMICA = 500  # observaciones minimas por hoja del GBM dinamico
VECINOS_DINAMICA = 8   # vecinos mas cercanos para la incidencia del entorno


def incidencia_reciente(ctx, k=VECINOS_DINAMICA):
    """Matrices (municipio, semana) de log(1 + tasa) propia y de los k municipios mas cercanos
    (tasa conjunta: casos de los vecinos entre su poblacion), que usa la tendencia dinamica."""
    from scipy.sparse import csr_matrix
    Ym, Nm, xyz = ctx["Ym"], ctx["Nm"], ctx["xyz"]
    nm = len(xyz)
    _, idx = cKDTree(xyz).query(xyz, k + 1)
    W = csr_matrix((np.ones(nm * k), (np.repeat(np.arange(nm), k), idx[:, 1:].ravel())), shape=(nm, nm))
    return np.log1p(Ym / Nm), np.log1p((W @ Ym) / np.maximum(W @ Nm, 1e-9))


SEMANAS_MEMORIA = 52  # ventana de la memoria de la temporada anterior


def memoria_anual(ctx, k=VECINOS_DINAMICA):
    """Memoria de la temporada anterior para la tendencia dinamica, matrices (municipio, semana):
    log(1 + tasa media semanal) de las ultimas 52 semanas hasta la columna (inclusive), propia y de
    los k vecinos (cuanta transmision hubo en el ultimo anio: un brote grande deja menos susceptibles),
    y log(1 + tasa) de las 3 semanas centradas en la columna, propia y de los vecinos (para leerla en
    la misma semana del anio anterior). NaN donde la ventana no cabe en el panel; el gradient boosting
    los trata como faltantes."""
    from scipy.sparse import csr_matrix
    Ym, Nm, xyz = ctx["Ym"], ctx["Nm"], ctx["xyz"]
    nm, G = Ym.shape
    _, idx = cKDTree(xyz).query(xyz, k + 1)
    W = csr_matrix((np.ones(nm * k), (np.repeat(np.arange(nm), k), idx[:, 1:].ravel())), shape=(nm, nm))

    def movil(Y, N, desde, hasta):
        cy = np.pad(np.cumsum(Y, 1), ((0, 0), (1, 0)))
        cn = np.pad(np.cumsum(N, 1), ((0, 0), (1, 0)))
        out = np.full((nm, G), np.nan)
        t = np.arange(max(-desde, 0), G - max(hasta, 0))
        out[:, t] = np.log1p((cy[:, t + hasta + 1] - cy[:, t + desde]) / np.maximum(cn[:, t + hasta + 1] - cn[:, t + desde], 1e-9))
        return out

    YV, NV = np.asarray(W @ Ym), np.asarray(W @ Nm)
    return (movil(Ym, Nm, -(SEMANAS_MEMORIA - 1), 0), movil(YV, NV, -(SEMANAS_MEMORIA - 1), 0),
            movil(Ym, Nm, -1, 1), movil(YV, NV, -1, 1))


def _rasgos_dinamicos(ctx, inc, clim, T, g):
    """Covariables de la tendencia dinamica para la semana objetivo g vista desde el origen T: las del
    equipo (_covs_objetivo, con climatologia para el clima futuro), el horizonte h = g - T, la
    incidencia propia en T, ..., T - 3 y la de los vecinos en T y T - 1. Si 'inc' trae ademas la
    memoria_anual, se agregan la tasa media de las 52 semanas hasta T (propia y de vecinos) y la de la
    misma semana del anio anterior, g - 52 (propia y de vecinos), que ya ocurrio para h <= 50."""
    Z, ZV = inc[:2]
    propios = [Z[:, T - k] for k in range(REZAGOS_CASOS)]
    cols = [_covs_objetivo(ctx, clim, T, g), np.full(len(Z), float(g - T))] + propios + [ZV[:, T], ZV[:, T - 1]]
    if len(inc) > 2:
        A, AV, S, SV = inc[2:]
        s = g - 52
        cols += [A[:, T], AV[:, T]] + [M[:, s] if s >= 0 else np.full(len(Z), np.nan) for M in (S, SV)]
    return np.column_stack(cols)


def _modelo_dinamico(ctx, inc, clim, g_fin, cfg, horizontes=None, filas_max=1_500_000):
    """Tendencia dinamica entrenada con las semanas objetivo g <= g_fin y origenes T = g - h, para
    todos los horizontes a la vez (un solo modelo directo con h como covariable, para que las
    trayectorias no salten de un horizonte a otro). Como la tendencia estatica, son dos gradient
    boosting: Poisson sobre la tasa (pesos = poblacion) y cuadratico sobre log(1 + tasa), aqui con
    hojas de al menos HOJA_MIN_DINAMICA observaciones. Si hay mas de 'filas_max' pares
    municipio-semana-horizonte se toma una muestra aleatoria."""
    Ym, Nm = ctx["Ym"], ctx["Nm"]
    nm = len(ctx["munis"])
    horizontes = horizontes or cfg.horizontes
    pares = [(g - h, g) for h in horizontes for g in range(REZAGOS_CASOS - 1 + h, g_fin + 1)]
    frac = min(1.0, filas_max / max(len(pares) * nm, 1))
    rng = np.random.default_rng(cfg.semilla)
    X, tasa, peso, z = [], [], [], []
    for T, g in pares:
        sel = rng.random(nm) < frac
        X.append(_rasgos_dinamicos(ctx, inc, clim, T, g)[sel].astype(np.float32))
        tasa.append(Ym[sel, g] / Nm[sel, g])
        peso.append(Nm[sel, g])
        z.append(inc[0][sel, g])
    X, tasa, peso, z = (np.concatenate(v) for v in (X, tasa, peso, z))
    # Hojas grandes: con la incidencia rezagada como covariable, una hoja ajustada con pocos municipios
    # pequenos de tasa extrema multiplica despues la poblacion de un municipio grande; con hojas de 20
    # observaciones el GBM de Poisson se detenia en 10 iteraciones con medias de millones (2023).
    # cfg.modelo_tendencia = "rf" cambia los dos GBM por bosques aleatorios con las mismas hojas minimas.
    if cfg.modelo_tendencia == "rf":
        from sklearn.ensemble import RandomForestRegressor
        fabrica = lambda perdida: RandomForestRegressor(
            n_estimators=150, criterion="poisson" if perdida == "poisson" else "squared_error",
            min_samples_leaf=HOJA_MIN_DINAMICA, max_features=0.6, max_samples=0.5, n_jobs=-1,
            random_state=cfg.semilla)
    else:
        fabrica = lambda perdida: HistGradientBoostingRegressor(
            loss=perdida, learning_rate=0.05, max_iter=200, max_leaf_nodes=15, min_samples_leaf=HOJA_MIN_DINAMICA,
            l2_regularization=1.0, random_state=cfg.semilla)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mp = fabrica("poisson").fit(X, tasa, sample_weight=peso)
        ml2 = fabrica("squared_error").fit(X, z)
        mu = mp.predict(X)
    piso = cfg.piso_tendencia * np.sum(tasa * peso) / np.sum(peso)
    esp = peso * np.maximum(mu, piso)
    y = tasa * peso
    return {"mp": mp, "ml2": ml2, "piso": piso, "filas": len(z),
            "inv_k": max(np.sum((y - esp) ** 2 - esp) / np.sum(esp ** 2), 0.0)}


def pronosticos_dinamicos(din, ctx, inc, clim, h, semanas):
    """Pronosticos a h semanas de la tendencia dinamica para cada semana t de 'semanas', emitidos
    desde t - h: (tasa, log(1 + tasa)), cada uno municipios x semanas."""
    X = np.vstack([_rasgos_dinamicos(ctx, inc, clim, t - h, t) for t in semanas])
    mu, zt = _predecir_tendencia(din, X)
    return mu.reshape(len(semanas), -1).T, zt.reshape(len(semanas), -1).T


def residuos_dinamicos(din, ctx, inc, clim, h, semanas):
    """Error de los pronosticos a h semanas de la tendencia dinamica, log(1 + tasa) observado menos
    pronosticado desde t - h, para cada semana t de 'semanas' (municipios x semanas)."""
    return inc[0][:, semanas] - pronosticos_dinamicos(din, ctx, inc, clim, h, semanas)[1]


ESTRATOS_POBLACION = np.array(["pequeños", "medianos", "grandes"])


def _isotonica(valores, pesos):
    """Regresion isotonica no decreciente (pool adjacent violators)."""
    bloques = []
    for v, w in zip(valores, pesos):
        bloques.append([v * w, w, 1])
        while len(bloques) > 1 and bloques[-2][0] / bloques[-2][1] > bloques[-1][0] / bloques[-1][1]:
            sv, sw, n = bloques.pop()
            bloques[-1][0] += sv
            bloques[-1][1] += sw
            bloques[-1][2] += n
    return np.concatenate([np.full(n, sv / sw) for sv, sw, n in bloques])


def ajustar_cono(y, mu, phi, h, nivel=0.90, mu_min=2.0, tope=20.0, maximo=1500, semilla=1):
    """Cono de la Poisson-lognormal calibrada por cobertura. Para cada horizonte h, tau2_h >= 0 es la
    menor varianza adicional del logaritmo de la intensidad (parametros_pln) con la que el intervalo
    central de 'nivel' contiene al menos esa fraccion de los observados, entre los pronosticos ya
    verificados con mu >= mu_min (municipios con casos esperados). Si el metodo ya cubre, tau2_h = 0:
    la calibracion solo abre intervalos que se quedan cortos. Al final tau2_h se hace no decreciente
    en h (regresion isotonica). El ancho del intervalo en escala logaritmica es proporcional a
    sqrt(s0^2 + tau2_h): crece con el horizonte como un cono parabolico. Devuelve {h: tau2_h}."""
    y, mu, phi, h = (np.asarray(v, dtype=float) for v in (y, mu, phi, h))
    a = (1 - nivel) / 2
    rng = np.random.default_rng(semilla)
    hs, vals, pesos = [], [], []
    for hh in np.unique(h):
        sel = np.flatnonzero((h == hh) & (mu >= mu_min))
        if len(sel) < 30:
            continue
        pesos.append(float(len(sel)))
        if len(sel) > maximo:
            sel = rng.choice(sel, maximo, replace=False)
        yy = y[sel]
        m, s0 = parametros_pln(mu[sel], mu[sel] + mu[sel] ** 2 * phi[sel])

        def cobertura(t2):
            s_ = np.sqrt(s0 ** 2 + t2)
            return float(np.mean((cdf_pln(yy, m, s_) >= a) & (cdf_pln(yy - 1, m, s_) < 1 - a)))

        if cobertura(0.0) >= nivel:
            t = 0.0
        else:
            lo, hi = 1e-3, tope
            if cobertura(lo) >= nivel:
                hi = lo
            for _ in range(12):
                if hi <= lo:
                    break
                mid = np.sqrt(lo * hi)
                lo, hi = (lo, mid) if cobertura(mid) >= nivel else (mid, hi)
            t = hi
        hs.append(int(hh))
        vals.append(t)
    if not hs:
        return {}
    return dict(zip(hs, _isotonica(vals, pesos)))


def ajustar_piso(h, observados, esperados, poblacion):
    """Piso de casos de fondo por horizonte: beta_h >= 0 casos por 100 000 habitantes y semana tal que,
    entre los pronosticos ya verificados con media < 0.5 casos, la frecuencia observada de semanas con
    al menos un caso coincida con la pronosticada (a primer orden, P(Y >= 1) ~ P0 + beta_h n). Se hace
    no decreciente en h (regresion isotonica). Devuelve {h: beta_h}."""
    d = pd.DataFrame({"h": h, "o": observados, "e": esperados, "n": poblacion}).groupby("h").sum()
    d = d[d["n"] > 0]
    if d.empty:
        return {}
    beta = np.maximum((d["o"] - d["e"]) / d["n"], 0.0).to_numpy()
    return dict(zip(d.index.astype(int), _isotonica(beta, d["n"].to_numpy())))


def _simplex(k, paso):
    """Rejilla de pesos no negativos que suman 1 para k componentes, con incrementos de 'paso'."""
    from itertools import product
    n = int(round(1 / paso))
    return np.array([c for c in product(range(n + 1), repeat=k) if sum(c) == n], float) / n


def pesos_ensamble(y, MU, paso=0.05):
    """Pesos de un ensamble de pronosticos (Wolpert, 1992; Ray et al., 2023): los del simplex (rejilla
    de 'paso') que minimizan la devianza de Poisson media de la media mezclada MU @ w sobre los
    pronosticos ya verificados. MU: filas x componentes."""
    Wg = _simplex(MU.shape[1], paso)
    M = np.maximum(np.asarray(MU, float) @ Wg.T, 1e-9)
    y = np.asarray(y, float)[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(y > 0, y * np.log(np.maximum(y, 1e-12) / M), 0.0)
    return Wg[int(np.argmin((2 * (t - (y - M))).mean(0)))]


def _devianza_filas(Y, mu):
    """Devianza de Poisson de cada pronostico (media mu, observado Y)."""
    mu = np.maximum(np.asarray(mu, float), 1e-9)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(Y > 0, Y * np.log(np.maximum(Y, 1e-12) / mu), 0.0)
    return 2 * (t - (Y - mu))


def calibracion_hasta(muestras, T):
    """Cono {h: tau2} de cada metodo con los pronosticos cuya semana objetivo es <= T (ya verificables).
    'muestras' es extra["muestras"] de benchmark_multihorizonte."""
    m = muestras[muestras["g"] <= T]
    return {met: ajustar_cono(d["y"], d["mu"], d["phi"], d["h"]) for met, d in m.groupby("metodo")}


def tau2_de(cono, h):
    """tau2 del cono {h: tau2} en el horizonte h (el del horizonte calibrado mas cercano por debajo)."""
    previos = [k for k in (cono or {}) if k <= h]
    return float(cono[max(previos)]) if previos else 0.0


def _vista_con_retraso(ctx, ZT, RES, dinamicas, T, retraso, rng, nowcast=False):
    """Lo que se veia en el origen T con retraso de notificacion: los casos de la semana T - j
    adelgazados binomialmente con probabilidad retraso[j] (la fraccion ya notificada j semanas despues
    de la semana de inicio de sintomas), los residuos de la tendencia de fase 1 recalculados en esas
    semanas y las versiones de la tendencia dinamica (incidencia reciente y memoria) recalculadas con
    esos casos. Las semanas anteriores a T - len(retraso) + 1 se consideran completas.
    nowcast=True divide los casos visibles de la semana T - j entre retraso[j] (nowcast por el inverso de la
    completitud, insesgado para el total de la semana); los sorteos son los mismos que sin nowcast."""
    Ym, Nm = ctx["Ym"], ctx["Nm"]
    Yo, RESo = Ym.copy(), RES.copy()
    for j, p in enumerate(retraso):
        s = T - j
        if s < 0 or p >= 1.0:
            continue
        Yo[:, s] = rng.binomial(np.nan_to_num(Ym[:, s]).astype(int), p)
        if nowcast:
            Yo[:, s] = Yo[:, s] / p
        RESo[:, s] = np.log1p(Yo[:, s] / Nm[:, s]) - ZT[:, s]
    if not dinamicas:
        return Yo, RESo, dinamicas
    ctx_o = {**ctx, "Ym": Yo}
    inc_o = incidencia_reciente(ctx_o)
    mem_o = memoria_anual(ctx_o) if any(len(inc_v) > 2 for _, inc_v, *_ in dinamicas) else None
    return Yo, RESo, [(sufijo, inc_o + mem_o if len(inc_v) > 2 else inc_o, din, pmd, Cmd)
                      for sufijo, inc_v, din, pmd, Cmd in dinamicas]


def benchmark_multihorizonte(semanal, cfg, anios=None, disc=None, ejemplos=None, con_bloques=False,
                             faltantes=0.0, calibrar=True, guardar_residuos=(), extra=None, dinamica=False,
                             variantes=(), memoria=False, ensambles=None, retraso=None, bloques_entidad_origen=False, nowcast=False):
    """Parte C: pronostico de los casos semanales a h = 1, ..., 12 semanas con intervalos.

    En cada semana de origen T (cada cfg.paso_origen semanas) se predicen todos los municipios en
    T + h con los datos de las semanas T - L + 1, ..., T. Una sola tendencia de fase 1 (los rezagos
    biologicos del equipo) se entrena con los anios previos; para la semana objetivo usa el clima ya
    observado en T y la climatologia en lugar del clima que aun no ocurre. Los semivariogramas se
    ajustan con el anio anterior. La distribucion predictiva de los casos es binomial negativa con
    media n*R y varianza n*R + n^2*Var(R), donde Var(R) es la varianza de kriging del riesgo, que
    crece con h. Un riesgo krigeado negativo o nulo se lleva a cfg.piso_riesgo veces el riesgo medio
    (o la tendencia): con media cero la binomial negativa degenera en una masa puntual en cero aunque
    la varianza de kriging sea positiva. 'ejemplos' es una lista de cvegeo cuyos pronosticos se
    guardan para graficar.

    con_bloques=True devuelve ademas los puntajes promediados por bloque, para las pruebas de
    comparacion: 'origen' (todos los municipios en una semana de origen), 'entidad' (un estado en un
    anio) y 'estrato' (municipios pequenos, medianos o grandes por tercil de poblacion en un anio).
    bloques_entidad_origen=True agrega 'entidad_origen' (un estado en una semana de origen), con el que
    los bloques por estado y anio se pueden rehacer quitando semanas objetivo (p. ej., las de fin de anio).
    faltantes > 0 quita, en cada anio, esa fraccion de municipios de los datos que condicionan el
    kriging (municipios que no reportan); se siguen pronosticando y evaluando.

    calibrar=True cambia la binomial negativa por la Poisson-lognormal calibrada por cobertura y
    horizonte (ajustar_cono, parametros_pln): con la varianza alta que piden los horizontes largos, la
    Gamma de la binomial negativa toma forma de J y su mediana cae a cero, mientras que la lognormal
    abre el intervalo hacia ambos lados sin mover la mediana. El cono se reajusta cada 8 semanas solo
    con los pronosticos anteriores cuya semana objetivo ya ocurrio (<= T), asi que no hay fuga de
    informacion. guardar_residuos=(1, 4) guarda los residuos de
    Pearson por origen y municipio de esos horizontes. Si se pasa un dict en 'extra', se llena con
    "calibracion" (cono final por metodo y horizonte), "muestras" (pronosticos verificados, para
    calibracion_hasta) y "residuos".

    dinamica=True agrega dos metodos con la tendencia dinamica (_modelo_dinamico), que ademas del clima
    ve la incidencia reciente del municipio y de sus vecinos: "Tendencia GBM dinamica" (solo machine
    learning) y "RK-ET dinamico (equipo + rezagos)" (el modelo del equipo con esa tendencia y kriging
    espacio-temporal de sus errores a h semanas en la ventana; un semivariograma por horizonte, con el
    anio anterior).

    variantes: metodos cuyo intervalo se evalua tambien con dos cambios a la Poisson-lognormal, sobre los
    mismos pronosticos (se reportan como "<metodo> [variante]"): "cono monotono" (la desviacion del
    logaritmo de cada municipio no baja de un horizonte al siguiente), "piso" (casos de fondo beta_h n,
    ajustar_piso, calibrados en linea como el cono) y "monotono + piso". Se probo tambien el Poisson kriging de la razon observado / esperado con la deriva
    dinamica y se descarto: la razon krigeada se dispara a horizontes largos (WIS de 8 a 12 semanas en
    2024, contra 0.8 de la tendencia dinamica sola).

    memoria=True (con dinamica=True) agrega la misma pareja de metodos con la memoria_anual en la
    tendencia dinamica ("... + memoria"). ensambles = {nombre: [metodos]} combina los pronosticos de
    esos metodos con pesos por horizonte (pesos_ensamble), reajustados en linea como el cono con los
    pronosticos ya verificados (pesos iguales al inicio); la predictiva es la de la mezcla por
    momentos, media sum w_k mu_k y varianza sum w_k (var_k + mu_k^2) - media^2, que incluye el
    desacuerdo entre los componentes, y luego tiene su propio cono calibrado. Los metodos nuevos
    sortean sus muestras de calibracion con otro generador, asi que los demas no cambian.

    Los puntajes por bloque traen ademas la devianza de Poisson de la media y, para evaluar los
    intervalos donde hay transmision, 'activo' (el municipio tuvo casos en T - 3, ..., T) y la
    cobertura de 50 y 90 % y el ancho del 90 % multiplicados por 'activo' (cob50_act, cob90_act,
    ancho90_act; su cociente con 'activo' es el valor entre los municipios activos).

    retraso=(p_0, p_1, ...) simula el retraso de notificacion (_vista_con_retraso): en cada origen T
    los metodos ven los casos de la semana T - j adelgazados con probabilidad p_j, la fraccion ya
    notificada j semanas despues de la semana de inicio, y con ellos se recalculan la incidencia
    reciente, la memoria y los residuos que se krigean. La verdad con que se evalua, la calibracion
    y 'activo' siguen usando los datos consolidados. None deja los datos como estan.
    """
    ctx = _contexto_semanal(semanal, disc, cfg)
    inc = incidencia_reciente(ctx) if dinamica else None
    versiones_din = ([("", inc)] + ([(" + memoria", inc + memoria_anual(ctx))] if memoria else [])) if dinamica else []
    ensambles = ensambles or {}
    nuevos = {f"{b}{s}" for s, _ in versiones_din[1:] for b in ("Tendencia GBM dinamica", "RK-ET dinamico (equipo + rezagos)")}
    nuevos |= set(ensambles)
    d, xyz, Ym, Nm, sop, munis = ctx["d"], ctx["xyz"], ctx["Ym"], ctx["Nm"], ctx["sop"], ctx["munis"]
    nm, L = len(munis), cfg.ventana_pronostico
    anios = [a for a in (cfg.anios if anios is None else anios) if _anio_previo_completo(d, a)]
    pos_ej = [int(np.searchsorted(munis, c)) for c in (ejemplos or []) if c in set(munis)]
    sem_de_g = d.groupby("g")[["anio", "semana"]].first()
    ent_cod, ent_idx = np.unique([c[:2] for c in munis], return_inverse=True)
    pob = ctx["estaticas"]["n100k"].to_numpy()
    est_idx = np.digitize(pob, np.quantile(pob, [1 / 3, 2 / 3]))
    filas, filas_ej, diags, filas_b = [], [], [], []
    claves = None
    pendientes, muestras, residuos = [], [], {}
    banco, cono, ultimo_ajuste = {}, {}, [-np.inf]
    pend_piso, muestras_piso, banco_piso, piso = [], [], {}, {}
    pend_ens, banco_ens, pesos_ens, hist_pesos = [], {}, {}, []
    rng_cal = np.random.default_rng(cfg.semilla)
    rng_nuevos = np.random.default_rng(cfg.semilla + 1)
    rng_retraso = np.random.default_rng(cfg.semilla + 7)

    def liberar(hasta, forzar=False):
        nonlocal pendientes, pend_piso, pend_ens
        listos = [p for p in pendientes if p[0] <= hasta]
        pendientes = [p for p in pendientes if p[0] > hasta]
        for _, m, hh, ys, ms, ps in listos:
            banco.setdefault(m, []).append((ys, ms, ps, np.full(len(ys), hh, np.float32)))
        for _, m, hh, o, e, n in [p for p in pend_piso if p[0] <= hasta]:
            banco_piso.setdefault(m, []).append((hh, o, e, n))
        pend_piso = [p for p in pend_piso if p[0] > hasta]
        for _, m, hh, ys, M in [p for p in pend_ens if p[0] <= hasta]:
            banco_ens.setdefault((m, hh), []).append((ys, M))
        pend_ens = [p for p in pend_ens if p[0] > hasta]
        if banco and (forzar or hasta - ultimo_ajuste[0] >= 8):
            for m, partes in banco.items():
                cono[m] = ajustar_cono(*(np.concatenate([p[k] for p in partes]) for k in range(4)))
            for m, partes in banco_piso.items():
                piso[m] = ajustar_piso(*np.array(partes).T)
            for (m, hh), partes in banco_ens.items():
                pesos_ens[(m, hh)] = pesos_ensamble(np.concatenate([p[0] for p in partes]),
                                                    np.vstack([p[1] for p in partes]))
                hist_pesos.append({"hasta": hasta, "ensamble": m, "h": hh,
                                   **{c: w for c, w in zip(ensambles[m], pesos_ens[(m, hh)])}})
            ultimo_ajuste[0] = hasta

    for anio in anios:
        t0 = time.time()
        g_ini = int(d.loc[d["anio"] == anio, "g"].min())
        g_fin = int(d.loc[d["anio"] == anio, "g"].max())
        hist = (d["g"] < g_ini).to_numpy()
        prev = np.arange(int(d.loc[d["anio"] == anio - 1, "g"].min()), g_ini)
        mod = _modelo_tendencia(ctx, hist, cfg)
        MU, RES, ZT = mod["MU"], mod["RES"], mod["ZT"]
        clim = _climatologia(ctx, g_ini - 1)
        R_prev, m_prev = Ym[:, prev] / Nm[:, prev], Ym[:, prev].sum() / Nm[:, prev].sum()
        E_prev = Nm[:, prev] * MU[:, prev]
        F_prev, me_prev = Ym[:, prev] / E_prev, Ym[:, prev].sum() / E_prev.sum()
        vg = lambda R, E, m=None: vario_et(xyz, R, E, cfg.dmax_et, cfg.nbins_et, cfg.umax_et, m=m,
                                            max_pares=cfg.max_pares_et, semilla=cfg.semilla)
        pp = ajustar_producto_suma(*vg(R_prev, Nm[:, prev], m_prev))
        pe = ajustar_producto_suma(*vg(F_prev, E_prev, me_prev))
        pm = ajustar_metrico(*vg(np.nan_to_num(RES[:, prev]), None))
        Cp, Ce, Cm = covarianza_et(pp), covarianza_et(pe), covarianza_et(pm)
        modelos = [("PK-ET (Payares cap. 7)", pp), ("PK-ET-ED GBM (extension)", pe), ("RK-ET gaussiano (equipo)", pm)]
        dinamicas = []
        for sufijo, inc_v in versiones_din:
            t_din = time.time()
            din = _modelo_dinamico(ctx, inc_v, clim, g_ini - 1, cfg)
            pmd = {}
            for h in cfg.horizontes:
                semanas = prev[prev - h >= REZAGOS_CASOS - 1]
                pmd[h] = ajustar_metrico(*vg(np.nan_to_num(residuos_dinamicos(din, ctx, inc_v, clim, h, semanas)), None))
            Cmd = {h: covarianza_et(p) for h, p in pmd.items()}
            modelos += [(f"RK-ET dinamico (equipo + rezagos){sufijo}, h = {h}", p) for h, p in pmd.items()]
            dinamicas.append((sufijo, inc_v, din, pmd, Cmd))
            if cfg.verbose:
                print(f"{anio}: tendencia dinamica{sufijo} con {din['filas']} filas y {len(pmd)} semivariogramas "
                      f"({time.time() - t_din:.0f} s)", flush=True)
        if sop is not None:
            pea, Rbar = _pk_et_ata(xyz, sop, np.arange(nm), F_prev, E_prev, me_prev, cfg)
            modelos.append(("PK-ET-ED GBM ATA (extension)", pea))
        for nombre, p in modelos:
            diags.append({"anio": anio, "metodo": nombre, **p})
        reporta = np.ones(nm, bool)
        if faltantes > 0:
            rng = np.random.default_rng(cfg.semilla + anio)
            reporta[rng.choice(nm, int(round(faltantes * nm)), replace=False)] = False
        con_datos = np.flatnonzero(reporta)
        sumas, series, sum_ent, sum_est = {}, {}, {}, {}
        for T in range(g_ini - 1, g_fin, cfg.paso_origen):
            if calibrar:
                liberar(T)
            # Lo que los metodos ven en T: los datos consolidados, o adelgazados si se simula el retraso.
            Yo, RESo, dinamicas_o = Ym, RES, dinamicas
            if retraso:
                Yo, RESo, dinamicas_o = _vista_con_retraso(ctx, ZT, RES, dinamicas, T, retraso, rng_retraso, nowcast)
            ventana = np.arange(T - L + 1, T + 1)
            ii = np.repeat(con_datos, L)
            tt = np.tile(ventana, len(con_datos)).astype(float)
            ti = tt.astype(int)
            Y_v, N_v = Yo[ii, ti], Nm[ii, ti]
            E_v = N_v * MU[ii, ti]
            activo = (Ym[:, T - 3:T + 1].sum(1) >= 1).astype(float)
            s_previa = {}
            for h in cfg.horizontes:
                g = T + h
                if g > g_fin:
                    break
                mu_t, zt_t = _predecir_tendencia(mod, _covs_objetivo(ctx, clim, T, g))
                n_t, t_obj = Nm[:, g], np.full(nm, float(g))
                pred = {}
                m_ = n_t * np.where(reporta, Yo[:, T] / Nm[:, T], 0.0)
                pred["Persistencia"] = (m_, m_)
                m_ = n_t * mu_t
                pred["Tendencia GBM-Poisson"] = (m_, m_ + mod["inv_k"] * m_ ** 2)
                r, s2 = kriging_et(xyz[ii], tt, Y_v / N_v, xyz, t_obj, Cp, pp["escala_t"], cfg.vecinos_et,
                                   ruido=m_prev / N_v, lote=cfg.lote, varianza=True)
                m_ = n_t * np.maximum(r, cfg.piso_riesgo * m_prev)
                pred["PK-ET (Payares cap. 7)"] = (m_, m_ + n_t ** 2 * s2)
                eps, s2 = kriging_et(xyz[ii], tt, Y_v / E_v, xyz, t_obj, Ce, pe["escala_t"], cfg.vecinos_et,
                                     ruido=me_prev / E_v, lote=cfg.lote, varianza=True)
                m_ = n_t * mu_t * np.maximum(eps, cfg.piso_riesgo)
                pred["PK-ET-ED GBM (extension)"] = (m_, m_ + (n_t * mu_t) ** 2 * s2)
                if sop is not None:
                    eps, s2 = kriging_et_ata(xyz, ii, tt, Y_v / E_v, np.arange(nm), t_obj, pea, Rbar, sop["q"],
                                             cfg.vecinos_et, ruido=me_prev / E_v, lote=cfg.lote, varianza=True)
                    m_ = n_t * mu_t * np.maximum(eps, cfg.piso_riesgo)
                    pred["PK-ET-ED GBM ATA (extension)"] = (m_, m_ + (n_t * mu_t) ** 2 * s2)
                e, s2 = kriging_et(xyz[ii], tt, np.nan_to_num(RESo[ii, ti]), xyz, t_obj, Cm, pm["escala_t"],
                                   cfg.vecinos_et, lote=cfg.lote, varianza=True)
                z0 = zt_t + e
                m_ = n_t * np.maximum(np.exp(z0 + s2 / 2) - 1, cfg.piso_riesgo * m_prev)
                pred["RK-ET gaussiano (equipo)"] = (m_, m_ + n_t ** 2 * (np.exp(s2) - 1) * np.exp(2 * z0 + s2))
                for sufijo, inc_v, din, pmd, Cmd in dinamicas_o:
                    mu_d, zt_d = _predecir_tendencia(din, _rasgos_dinamicos(ctx, inc_v, clim, T, g))
                    m_ = n_t * mu_d
                    pred["Tendencia GBM dinamica" + sufijo] = (m_, m_ + din["inv_k"] * m_ ** 2)
                    Rv = residuos_dinamicos(din, ctx, inc_v, clim, h, ventana)
                    e, s2 = kriging_et(xyz[ii], tt, np.nan_to_num(Rv[ii, ti - ventana[0]]), xyz, t_obj, Cmd[h],
                                       pmd[h]["escala_t"], cfg.vecinos_et, lote=cfg.lote, varianza=True)
                    z0 = zt_d + e
                    m_ = n_t * np.maximum(np.exp(z0 + s2 / 2) - 1, cfg.piso_riesgo * m_prev)
                    pred["RK-ET dinamico (equipo + rezagos)" + sufijo] = (m_, m_ + n_t ** 2 * (np.exp(s2) - 1) * np.exp(2 * z0 + s2))
                y = Ym[:, g]
                for nombre_e, comps in ensambles.items():
                    if not all(c in pred for c in comps):
                        continue
                    w = pesos_ens.get((nombre_e, h), np.full(len(comps), 1.0 / len(comps)))
                    MUk = np.column_stack([pred[c][0] for c in comps])
                    m_ = MUk @ w
                    v_ = (np.column_stack([pred[c][1] for c in comps]) + MUk ** 2) @ w - m_ ** 2
                    pred[nombre_e] = (m_, np.maximum(v_, m_))
                    if calibrar:
                        sel = np.flatnonzero((MUk.max(1) >= 0.3) | (y >= 1))
                        if len(sel) > 600:
                            sel = rng_nuevos.choice(sel, 600, replace=False)
                        pend_ens.append((g, nombre_e, h, y[sel].astype(np.float32), MUk[sel].astype(np.float32)))
                for metodo, (med_, var_) in pred.items():
                    t2 = tau2_de(cono.get(metodo), h) if calibrar else None
                    if calibrar:
                        phi = np.where(med_ > 0, np.maximum(var_ - med_, 0.0) / np.maximum(med_, 1e-12) ** 2, 0.0)
                        sel = np.flatnonzero((med_ >= 0.3) | (y >= 1))
                        if len(sel) > 300:
                            sel = (rng_nuevos if metodo in nuevos else rng_cal).choice(sel, 300, replace=False)
                        reg = (g, metodo, h, y[sel].astype(np.float32), med_[sel].astype(np.float32),
                               phi[sel].astype(np.float32))
                        pendientes.append(reg)
                        muestras.append(reg)
                    if h in guardar_residuos:
                        r_p = (y - med_) / np.sqrt(np.maximum(var_, 0.25))
                        residuos.setdefault((metodo, h), []).append((T, r_p.astype(np.float32), med_.astype(np.float32)))
                    def registrar(nombre, p, media):
                        nonlocal claves
                        p = {**p, "devianza": _devianza_filas(y, media), "activo": activo,
                             "cob50_act": p["cobertura_50"] * activo, "cob90_act": p["cobertura_90"] * activo,
                             "ancho90_act": p["ancho_90"] * activo}
                        claves = claves or list(p)
                        P = np.column_stack([p[k] for k in claves])
                        sumas[(nombre, h)] = sumas.get((nombre, h), 0.0) + P.sum(0)
                        series.setdefault((nombre, h), []).append((y.astype(np.float32), media.astype(np.float32)))
                        if con_bloques:
                            filas_b.append({"tipo": "origen", "bloque": str(T), "anio": anio, "origen": T,
                                            "semana_origen": int(sem_de_g.loc[T, "semana"]), "h": h, "metodo": nombre,
                                            **dict(zip(claves, P.mean(0)))})
                            se = sum_ent.setdefault((nombre, h), np.zeros((len(ent_cod), len(claves))))
                            np.add.at(se, ent_idx, P)
                            ss = sum_est.setdefault((nombre, h), np.zeros((3, len(claves))))
                            np.add.at(ss, est_idx, P)
                            if bloques_entidad_origen:   # un estado en una semana de origen (permite excluir semanas)
                                so = np.zeros((len(ent_cod), len(claves)))
                                np.add.at(so, ent_idx, P)
                                so /= np.bincount(ent_idx, minlength=len(ent_cod))[:, None]
                                for j, cod in enumerate(ent_cod):
                                    filas_b.append({"tipo": "entidad_origen", "bloque": cod, "anio": anio, "origen": T,
                                                    "semana_origen": int(sem_de_g.loc[T, "semana"]), "h": h,
                                                    "metodo": nombre, **dict(zip(claves, so[j]))})

                    registrar(metodo, puntajes_conteo(y, med_, var_, t2), med_)
                    if calibrar and metodo in variantes:
                        m_pl, s_pl = parametros_pln(med_, var_, t2)
                        s_mono = np.maximum(s_pl, s_previa.get(metodo, 0.0))
                        s_previa[metodo] = s_mono
                        bajos = med_ < 0.5
                        p0 = prob_al_menos_un_caso(med_, var_, t2)
                        reg_p = (g, metodo, h, float((y[bajos] >= 1).sum()), float(p0[bajos].sum()), float(n_t[bajos].sum()))
                        pend_piso.append(reg_p)
                        muestras_piso.append(reg_p)
                        b = tau2_de(piso.get(metodo), h) * n_t
                        for etiqueta, s_v, b_v in (("cono monotono", s_mono, 0.0), ("piso", s_pl, b),
                                                    ("monotono + piso", s_mono, b)):
                            registrar(f"{metodo} [{etiqueta}]", puntajes_conteo(y, med_, var_, pln=(m_pl, s_v, b_v)),
                                      med_ + b_v)
                    if pos_ej:
                        Q = cuantiles_predictiva(med_[pos_ej], var_[pos_ej], TAUS_OPERATIVO, t2)
                        for j, i in enumerate(pos_ej):
                            q = dict(zip(NOMBRES_CUANTILES, Q[j]))
                            filas_ej.append({"anio": anio, "metodo": metodo, "h": h, "origen": T, "objetivo": g,
                                             "anio_obj": int(sem_de_g.loc[g, "anio"]),
                                             "semana_obj": int(sem_de_g.loc[g, "semana"]),
                                             "cvegeo": munis[i], "observado": Ym[i, g], "media": med_[i], **q,
                                             "q5": q["q05"], "q95": q["q95"]})
        for (metodo, h), suma in sumas.items():
            Y = np.concatenate([a for a, _ in series[(metodo, h)]]).astype(float)
            M = np.concatenate([b for _, b in series[(metodo, h)]]).astype(float)
            fila = {"anio": anio, "metodo": metodo, "h": h, "n_pronosticos": len(Y), **dict(zip(claves, suma / len(Y)))}
            fila.update({k: v for k, v in metricas_semanales(Y, M).items() if k in ("devianza", "auc_casos")})
            filas.append(fila)
            if con_bloques:
                n_orig = len(series[(metodo, h)])
                cuenta = np.bincount(ent_idx, minlength=len(ent_cod)) * n_orig
                for j, cod in enumerate(ent_cod):
                    filas_b.append({"tipo": "entidad", "bloque": cod, "anio": anio, "h": h, "metodo": metodo,
                                    **dict(zip(claves, sum_ent[(metodo, h)][j] / cuenta[j]))})
                cuenta = np.bincount(est_idx, minlength=3) * n_orig
                for j, nombre in enumerate(ESTRATOS_POBLACION):
                    filas_b.append({"tipo": "estrato", "bloque": nombre, "anio": anio, "h": h, "metodo": metodo,
                                    **dict(zip(claves, sum_est[(metodo, h)][j] / cuenta[j]))})
        if cfg.verbose:
            print(f"{anio}: pronostico a {min(cfg.horizontes)}-{max(cfg.horizontes)} semanas listo "
                  f"({time.time() - t0:.0f} s)", flush=True)
    if calibrar:
        liberar(np.inf, forzar=True)
    if extra is not None:
        extra["calibracion"] = pd.DataFrame([{"metodo": m, "h": h, "tau2": t2, "piso": piso.get(m, {}).get(h, np.nan)}
                                             for m, c in cono.items() for h, t2 in sorted(c.items())])
        extra["muestras_piso"] = pd.DataFrame(muestras_piso, columns=["g", "metodo", "h", "observados", "esperados",
                                                                      "poblacion"])
        extra["pesos_ensamble"] = pd.DataFrame(hist_pesos)
        extra["muestras"] = pd.DataFrame({
            "g": np.concatenate([np.full(len(r[3]), r[0]) for r in muestras]) if muestras else [],
            "metodo": np.concatenate([np.full(len(r[3]), r[1], dtype=object) for r in muestras]) if muestras else [],
            "h": np.concatenate([np.full(len(r[3]), r[2]) for r in muestras]) if muestras else [],
            "y": np.concatenate([r[3] for r in muestras]) if muestras else [],
            "mu": np.concatenate([r[4] for r in muestras]) if muestras else [],
            "phi": np.concatenate([r[5] for r in muestras]) if muestras else []})
        extra["residuos"] = {k: {"origenes": np.array([t for t, _, _ in v]), "R": np.stack([r for _, r, _ in v]),
                                 "M": np.stack([m for _, _, m in v]), "munis": munis, "xyz": xyz}
                             for k, v in residuos.items()}
    salida = (pd.DataFrame(filas), pd.DataFrame(filas_ej), pd.DataFrame(diags))
    return salida + (pd.DataFrame(filas_b),) if con_bloques else salida


# ---------------------------------------------------------------------------
# Parte D: riesgo por localidad (Poisson kriging area-a-punto, Payares-Garcia cap. 5)
# ---------------------------------------------------------------------------
def _resolver_multiple(A, B):
    try:
        return np.linalg.solve(A, B)
    except np.linalg.LinAlgError:
        return np.stack([np.linalg.lstsq(A[k], B[k], rcond=None)[0] for k in range(len(A))])


def kriging_poisson_atp(P, W, xyz, z, ruido, tr, C, m=25, lote=40, objetivos=None):
    """Poisson kriging area-a-punto (Payares-Garcia, ecs. 5.10-5.11; Goovaerts, 2006): riesgo en los
    puntos de discretizacion de los municipios 'objetivos' a partir de las tasas areales de los
    municipios tr. Los puntos de un municipio comparten vecinos (los m municipios de tr mas cercanos
    a su centroide), asi que cada sistema se resuelve una vez con un lado derecho por punto.
    Devuelve una matriz (municipio objetivo, punto)."""
    objetivos = np.arange(len(P)) if objetivos is None else np.asarray(objetivos)
    idx = tr[_vecinos(xyz[tr], xyz[objetivos], m)]
    k, K = idx.shape[1], P.shape[1]
    c00 = float(C(np.zeros(1))[0])
    diag = np.arange(k)
    out = np.empty((len(objetivos), K))
    for s in range(0, len(objetivos), lote):
        ii, t0 = idx[s:s + lote], objetivos[s:s + lote]
        Bt = len(ii)
        Pn = P[ii].reshape(Bt, k * K, 3)
        Wn = W[ii].astype(np.float32)
        Cn = np.einsum("biu,biujv,bjv->bij", Wn, C(_dist_local(Pn, Pn)).reshape(Bt, k, K, k, K), Wn)
        A = np.zeros((Bt, k + 1, k + 1))
        A[:, :k, :k] = Cn
        A[:, diag, diag] += ruido[ii] + 1e-9 * max(c00, 1e-12)
        A[:, :k, k] = 1.0
        A[:, k, :k] = 1.0
        C0 = np.einsum("bujv,bjv->bju", C(_dist_local(P[t0], Pn)).reshape(Bt, K, k, K), Wn)
        b = np.ones((Bt, k + 1, K))
        b[:, :k, :] = C0
        sol = _resolver_multiple(A, b)
        out[s:s + lote] = np.einsum("bju,bj->bu", sol[:, :k, :], z[ii])
    return out


def _tabla_puntos(disc, cvegeos, valores):
    """Pasa una matriz (municipio, punto) a las filas de la discretizacion."""
    d = disc[disc["cvegeo"].isin(set(cvegeos))].copy()
    d["k"] = d.groupby("cvegeo").cumcount()
    pos = pd.Series(np.arange(len(cvegeos)), index=pd.Index(cvegeos))
    i, k = pos.loc[d["cvegeo"]].to_numpy(), d["k"].to_numpy()
    for nombre, M in valores.items():
        d[nombre] = M[i, k]
    return d.drop(columns="k").reset_index(drop=True)


def riesgo_localidad_anual(panel, geo, disc, anio, cfg):
    """Riesgo anual por 100 000 habitantes en los puntos de discretizacion (localidades agregadas):
    Poisson kriging area-a-punto ordinario y con deriva externa GBM (riesgo = mu_municipio * eps(s)).
    Se ajusta con todos los municipios del anio; el promedio ponderado de los puntos de un municipio
    reproduce aproximadamente su riesgo areal suavizado."""
    a, _ = preparar_anual(panel, geo, anio)
    sop = preparar_soporte(a, disc, cfg)
    xyz = a[["x", "y", "z"]].to_numpy()
    X = a[list(cfg.covs_anuales)].to_numpy(dtype=float)
    Y, n = a["Y"].to_numpy(float), a["n100k"].to_numpy(float)
    tasa, todos = Y / n, np.arange(len(a))
    m = Y.sum() / n.sum()
    I, J, H = sop["I"], sop["J"], sop["H"]

    def atp(z, expo, m_):
        emp = vario_poisson(z, expo, I, J, H, cfg.dmax, cfg.nbins, m_)
        p, _ = deconvolucion(*emp, sop["P"], sop["W"], I, J, H, expo[I] * expo[J] / (expo[I] + expo[J]),
                             cfg.dmax, cfg.nbins, cfg.modelos_variograma, cfg.iter_deconv,
                             cfg.pares_clase_deconv, cfg.semilla)
        return kriging_poisson_atp(sop["P"], sop["W"], xyz, z, m_ / expo, todos, covarianza(p), cfg.vecinos_ata)

    r_pk = np.maximum(atp(tasa, n, m), 0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mu = np.maximum(_ajustar(gbm("poisson", cfg.semilla), X, tasa, n).predict(X), cfg.piso_tendencia * m)
    e = n * mu
    eps = np.maximum(atp(Y / e, e, Y.sum() / e.sum()), 0)
    puntos = _tabla_puntos(disc, a["cvegeo"].to_numpy(), {"riesgo_atp": r_pk, "riesgo_atp_ed": mu[:, None] * eps})
    return puntos.merge(a[["cvegeo", "tasa", "Y", "pop"]].rename(columns={"tasa": "tasa_municipal",
                                                                           "Y": "casos_municipio",
                                                                           "pop": "pob_municipio"}),
                        on="cvegeo", how="left")


def kriging_et_atp(xyz, P, W, im_tr, t_tr, z_tr, objetivos, t0, p, Rbar, q, m=50, ruido=None, lote=60):
    """Poisson kriging espacio-temporal area-a-punto: riesgo en los puntos de discretizacion de los
    municipios 'objetivos' en la semana t0. Las covarianzas punto-area usan
    r(s, v_j) = sum_v w_v rho_s(|s - s_v|) en el producto-suma; los puntos de un municipio comparten
    los vecinos espacio-temporales de su centroide."""
    A_, B_, G_, N0, a_s, a_t, esc = (p["A"], p["B"], p["G"], p["pepita"], p["a_s"], p["a_t"], p["escala_t"])
    tabla_t = np.exp(-3.0 * np.arange(1000) / a_t)
    rho_t = lambda U: tabla_t[np.minimum(np.rint(np.abs(U)).astype(np.int64), 999)]
    objetivos = np.asarray(objetivos)
    idx = _vecinos(np.column_stack([xyz[im_tr], esc * t_tr]),
                   np.column_stack([xyz[objetivos], np.full(len(objetivos), esc * t0)]), m)
    k, K = idx.shape[1], P.shape[1]
    diag = np.arange(k)
    out = np.empty((len(objetivos), K))
    for s in range(0, len(objetivos), lote):
        ii, mo = idx[s:s + lote], objetivos[s:s + lote]
        ma, ta = im_tr[ii], t_tr[ii]
        Bt = len(ii)
        rt = rho_t(ta[:, :, None] - ta[:, None, :])
        A = np.zeros((Bt, k + 1, k + 1))
        A[:, :k, :k] = Rbar[ma[:, :, None], ma[:, None, :]] * (A_ + G_ * rt) + B_ * rt
        A[:, diag, diag] += N0 * q[ma] + 1e-9
        if ruido is not None:
            A[:, diag, diag] += ruido[ii]
        A[:, :k, k] = 1.0
        A[:, k, :k] = 1.0
        D = _dist_local(P[mo], P[ma].reshape(Bt, k * K, 3)).reshape(Bt, K, k, K)
        r0 = np.einsum("bujv,bjv->bju", np.exp(-3.0 * D / a_s), W[ma].astype(np.float32))
        rt0 = rho_t(ta - t0)[:, :, None]
        b = np.ones((Bt, k + 1, K))
        b[:, :k, :] = r0 * (A_ + G_ * rt0) + B_ * rt0
        sol = _resolver_multiple(A, b)
        out[s:s + lote] = np.einsum("bju,bj->bu", sol[:, :k, :], z_tr[ii])
    return out


TAUS_OPERATIVO = np.array([0.005, 0.025, 0.05, 0.25, 0.5, 0.75, 0.95, 0.975, 0.995])
NOMBRES_CUANTILES = ["q005", "q025", "q05", "q25", "q50", "q75", "q95", "q975", "q995"]
METODOS_OPERATIVOS = {
    "ata_ed": "Kriging ET área-a-área con ML exógeno (extensión)",
    "pk_et": "Poisson kriging ET (Payares cap. 7)",
    "rk_et": "Kriging ET de residuos (equipo)",
    "rk_din": "Kriging ET de residuos con tendencia dinámica (equipo + rezagos)",
    "din": "Tendencia dinámica (ML con casos recientes)",
    "ens": "Ensamble PK-ET + RK-ET dinámico (pesos por horizonte)",
}


def prob_al_menos_un_caso(media, var, t2=None, pln=None):
    """P(Y >= 1) bajo la distribucion predictiva: binomial negativa o Poisson si t2 es None,
    Poisson-lognormal calibrada si no (ver cuantiles_predictiva)."""
    if pln is not None:
        m, s_, b = pln
        b = np.broadcast_to(np.asarray(b, dtype=float), np.shape(m))
        return 1.0 - np.exp(-np.exp(m[:, None] + s_[:, None] * Z_PLN[None, :]) - b[:, None]) @ W_PLN
    if t2 is not None:
        m, s_ = parametros_pln(media, var, t2)
        return 1.0 - np.exp(-np.exp(m[:, None] + s_[:, None] * Z_PLN[None, :])) @ W_PLN
    media = np.maximum(np.nan_to_num(np.asarray(media, dtype=float)), 0.0)
    var = np.maximum(np.nan_to_num(np.asarray(var, dtype=float)), media)
    p0 = np.exp(-media)
    sobre = (var > media * (1 + 1e-9)) & (media > 0)
    r = media[sobre] ** 2 / (var[sobre] - media[sobre])
    p0[sobre] = (media[sobre] / var[sobre]) ** r
    return 1.0 - p0


def pesos_vigentes(tabla, T=np.inf, ensamble="Ensamble PK-ET + RK-ET dinamico"):
    """Pesos del ensamble vigentes en la semana T, {h: pesos de ENSAMBLES[ensamble]}: los del ultimo
    reajuste con hasta <= T en la tabla extra["pesos_ensamble"] de benchmark_multihorizonte (el
    reajuste final, hasta = inf, usa todos los pronosticos verificados). Vacio si no hay ninguno."""
    t = tabla[(tabla["ensamble"] == ensamble) & (tabla["hasta"] <= T)]
    if t.empty:
        return {}
    ult = t.sort_values("hasta").groupby("h").last()
    return {int(h): ult.loc[h, ENSAMBLES[ensamble]].to_numpy(float) for h in ult.index}


def pronostico_operativo(semanal, cfg, disc, horizontes_mapa=(1, 4), metodos=("ata_ed", "pk_et", "rk_et"),
                         calibracion=None, pesos=None):
    """Pronostico desde la ultima semana del panel (origen T) a cada h de cfg.horizontes.

    metodos: "ata_ed" (Poisson kriging espacio-temporal area-a-area con deriva GBM de variables
    exogenas; requiere disc), "pk_et" (Poisson kriging espacio-temporal, Payares cap. 7) y "rk_et"
    (kriging espacio-temporal de residuos del equipo) y "rk_din" (el del equipo con la tendencia
    dinamica, que ve la incidencia reciente; ver benchmark_multihorizonte), "din" (la tendencia
    dinamica sola) y "ens" (el ensamble de pk_et y rk_din: mezcla por momentos con los pesos por
    horizonte de 'pesos', {h: (w_pk_et, w_rk_din)} o la tabla extra["pesos_ensamble"], de la que se
    toman los finales; sin pesos para un h, mitad y mitad). Como en la validacion, la tendencia se entrena
    con los anios completos anteriores al del origen y los semivariogramas con el anio anterior; la
    climatologia usa todo hasta T. Asi, un pronostico emitido en una fecha pasada coincide con el de
    la validacion retrospectiva en esa misma fecha. Devuelve (municipal, puntos):
    por municipio, metodo y horizonte, la media de casos, los cuantiles de los intervalos de 50, 90,
    95 y 99 % y la probabilidad de al menos un caso; y, con "ata_ed", el riesgo semanal por 100 000
    habitantes en los puntos de discretizacion para horizontes_mapa (area-a-punto).

    calibracion: cono de cada metodo, como dict {metodo: {h: tau2}} (de calibracion_hasta) o como la
    tabla extra["calibracion"] de benchmark_multihorizonte; los nombres largos de la Parte C se
    traducen a las claves de aqui. Con calibracion, los cuantiles y P(Y >= 1) salen de la
    Poisson-lognormal calibrada y casos_media es el pronostico puntual del metodo; sin ella, de la
    binomial negativa con la varianza propia del metodo.
    """
    conos = {}
    if isinstance(calibracion, pd.DataFrame):
        calibracion = {m: dict(zip(d["h"].astype(int), d["tau2"].astype(float))) for m, d in calibracion.groupby("metodo")}
    for m, c in (calibracion or {}).items():
        conos[CLAVES_PARTE_C.get(m, m)] = c
    if isinstance(pesos, pd.DataFrame):
        pesos = pesos_vigentes(pesos)
    ctx = _contexto_semanal(semanal, disc, cfg)
    d, xyz, Ym, Nm, sop, munis, G = ctx["d"], ctx["xyz"], ctx["Ym"], ctx["Nm"], ctx["sop"], ctx["munis"], ctx["G"]
    metodos = [m for m in metodos if m != "ata_ed" or sop is not None]
    # El ensamble necesita sus dos componentes aunque no se pidan.
    calcular = set(metodos) | ({"pk_et", "rk_din"} if "ens" in metodos else set())
    nm, L, T = len(munis), cfg.ventana_pronostico, G - 1
    anio_T, sem_T = int(d.loc[d["g"] == T, "anio"].iloc[0]), int(ctx["semana"][T])
    # Como en la validacion: la tendencia se entrena con los anios completos anteriores al del origen,
    # para que las razones y residuos de las semanas recientes sean fuera de muestra. Entrenarla con
    # todo hasta T hace que el GBM memorice las semanas recientes y el kriging subestime los brotes.
    entrenar = (d["anio"] < anio_T).to_numpy()
    if d.loc[entrenar, "g"].nunique() < 40:
        # Al inicio del panel no hay un anio previo completo: se dejan fuera las ultimas 12 semanas
        # para que las razones recientes sigan siendo fuera de muestra.
        entrenar = (d["g"] <= T - 12).to_numpy()
        if d.loc[entrenar, "g"].nunique() < 20:
            entrenar = np.ones(len(d), bool)
    mod = _modelo_tendencia(ctx, entrenar, cfg)
    MU, RES = mod["MU"], mod["RES"]
    clim = _climatologia(ctx, T)
    previo = np.unique(d.loc[d["anio"] == anio_T - 1, "g"])
    ultimas = previo if len(previo) >= 40 else np.arange(max(T - 51, 0), T + 1)
    vg = lambda R, E, m=None: vario_et(xyz, R, E, cfg.dmax_et, cfg.nbins_et, cfg.umax_et, m=m,
                                        max_pares=cfg.max_pares_et, semilla=cfg.semilla)
    E_u = Nm[:, ultimas] * MU[:, ultimas]
    F_u, me_u = Ym[:, ultimas] / E_u, Ym[:, ultimas].sum() / E_u.sum()
    m_u = Ym[:, ultimas].sum() / Nm[:, ultimas].sum()
    if "ata_ed" in metodos:
        pa, Rbar = _pk_et_ata(xyz, sop, np.arange(nm), F_u, E_u, me_u, cfg)
    if "pk_et" in calcular:
        pp = ajustar_producto_suma(*vg(Ym[:, ultimas] / Nm[:, ultimas], Nm[:, ultimas], m_u))
    if "rk_et" in metodos:
        pm = ajustar_metrico(*vg(np.nan_to_num(RES[:, ultimas]), None))
    dinamicos = {"rk_din", "din"} & calcular
    if dinamicos:
        inc = incidencia_reciente(ctx)
        din = _modelo_dinamico(ctx, inc, clim, int(d.loc[entrenar, "g"].max()), cfg)
    if "rk_din" in calcular:
        pmd = {h: ajustar_metrico(*vg(np.nan_to_num(residuos_dinamicos(
            din, ctx, inc, clim, h, ultimas[ultimas - h >= REZAGOS_CASOS - 1])), None)) for h in cfg.horizontes}
    ii = np.repeat(np.arange(nm), L)
    tt = np.tile(np.arange(T - L + 1, T + 1), nm).astype(float)
    ti = tt.astype(int)
    Y_v, N_v = Ym[ii, ti], Nm[ii, ti]
    E_v = N_v * MU[ii, ti]
    n_t = ctx["estaticas"]["n100k"].to_numpy()
    filas_m, tablas_p = [], []
    for h in cfg.horizontes:
        g = T + h
        t_obj = np.full(nm, float(g))
        mu_f, zt_f = _predecir_tendencia(mod, _covs_objetivo(ctx, clim, T, g))
        semana_obj = _semana_del_anio(ctx, T, g)
        anio_obj = anio_T + (sem_T + h - 1) // 52
        preds = {}
        if "ata_ed" in metodos:
            eps, s2 = kriging_et_ata(xyz, ii, tt, Y_v / E_v, np.arange(nm), t_obj, pa, Rbar, sop["q"],
                                     cfg.vecinos_et, ruido=me_u / E_v, lote=cfg.lote, varianza=True)
            media = n_t * mu_f * np.maximum(eps, cfg.piso_riesgo)
            preds["ata_ed"] = (media, media + (n_t * mu_f) ** 2 * s2)
            if h in horizontes_mapa:
                eps_p = kriging_et_atp(xyz, sop["P"], sop["W"], ii, tt, Y_v / E_v, np.arange(nm), float(g), pa,
                                       Rbar, sop["q"], cfg.vecinos_et, ruido=me_u / E_v)
                tablas_p.append(_tabla_puntos(disc, munis, {"riesgo_100k": mu_f[:, None] * np.maximum(eps_p, 0)})
                                .assign(h=h, anio_obj=anio_obj, semana_obj=semana_obj))
        if "pk_et" in calcular:
            r, s2 = kriging_et(xyz[ii], tt, Y_v / N_v, xyz, t_obj, covarianza_et(pp), pp["escala_t"], cfg.vecinos_et,
                               ruido=m_u / N_v, lote=cfg.lote, varianza=True)
            media = n_t * np.maximum(r, cfg.piso_riesgo * m_u)
            preds["pk_et"] = (media, media + n_t ** 2 * s2)
        if "rk_et" in metodos:
            e, s2 = kriging_et(xyz[ii], tt, np.nan_to_num(RES[ii, ti]), xyz, t_obj, covarianza_et(pm), pm["escala_t"],
                               cfg.vecinos_et, lote=cfg.lote, varianza=True)
            z0 = zt_f + e
            media = n_t * np.maximum(np.exp(z0 + s2 / 2) - 1, cfg.piso_riesgo * m_u)
            preds["rk_et"] = (media, media + n_t ** 2 * (np.exp(s2) - 1) * np.exp(2 * z0 + s2))
        if dinamicos:
            mu_d, zt_d = _predecir_tendencia(din, _rasgos_dinamicos(ctx, inc, clim, T, g))
        if "din" in metodos:
            media = n_t * mu_d
            preds["din"] = (media, media + din["inv_k"] * media ** 2)
        if "rk_din" in calcular:
            ventana = np.arange(T - L + 1, T + 1)
            Rv = residuos_dinamicos(din, ctx, inc, clim, h, ventana)
            e, s2 = kriging_et(xyz[ii], tt, np.nan_to_num(Rv[ii, ti - ventana[0]]), xyz, t_obj, covarianza_et(pmd[h]),
                               pmd[h]["escala_t"], cfg.vecinos_et, lote=cfg.lote, varianza=True)
            z0 = zt_d + e
            media = n_t * np.maximum(np.exp(z0 + s2 / 2) - 1, cfg.piso_riesgo * m_u)
            preds["rk_din"] = (media, media + n_t ** 2 * (np.exp(s2) - 1) * np.exp(2 * z0 + s2))
        if "ens" in metodos:
            # Mezcla por momentos, como en la validacion: la varianza incluye el desacuerdo entre los dos.
            w = np.asarray((pesos or {}).get(h, (0.5, 0.5)), float)
            MUk = np.column_stack([preds["pk_et"][0], preds["rk_din"][0]])
            media = MUk @ w
            var = (np.column_stack([preds["pk_et"][1], preds["rk_din"][1]]) + MUk ** 2) @ w - media ** 2
            preds["ens"] = (media, np.maximum(var, media))
        for clave in metodos:
            media, var = preds[clave]
            t2 = tau2_de(conos[clave], h) if clave in conos else None
            Q = cuantiles_predictiva(media, var, TAUS_OPERATIVO, t2)
            tabla = pd.DataFrame({"metodo": clave, "cvegeo": munis, "h": h, "anio_obj": anio_obj,
                                  "semana_obj": semana_obj, "casos_media": media})
            for k, nombre in enumerate(NOMBRES_CUANTILES):
                tabla[nombre] = Q[:, k]
            tabla["p_al_menos_un_caso"] = prob_al_menos_un_caso(media, var, t2)
            tabla["riesgo_100k"] = media / n_t
            filas_m.append(tabla)
    municipal = pd.concat(filas_m, ignore_index=True)
    municipal.attrs["origen"] = (anio_T, sem_T)
    return municipal, (pd.concat(tablas_p, ignore_index=True) if tablas_p else pd.DataFrame())


def fecha_semana_epi(anio, semana):
    """Domingo de inicio de la semana epidemiologica (la semana 1 termina el primer sabado de enero
    que deja al menos cuatro dias del anio nuevo)."""
    import datetime as dt
    d = dt.date(int(anio), 1, 1)
    sab = d + dt.timedelta((5 - d.weekday()) % 7)
    if sab.day < 4:
        sab += dt.timedelta(7)
    return sab - dt.timedelta(6) + dt.timedelta(7 * (int(semana) - 1))


def pronostico_desde(semanal, cfg, disc, anio, semana, muestras=None, calibracion=None,
                     metodos=("ata_ed", "pk_et", "rk_et"), horizontes_mapa=(), pesos=None):
    """Pronostico emitido en la semana (anio, semana) con solo los datos hasta esa semana, como lo
    habria hecho el sistema operativo en esa fecha, y su comparacion con lo que paso despues.
    Si se pasan las 'muestras' de la validacion (extra["muestras"]), el cono se calibra solo con los
    pronosticos verificables en esa fecha; si en esa fecha aun no hay ninguno (antes de la validacion)
    se usa 'calibracion' (por ejemplo el cono final), y attrs["calibracion"] dice cual se uso. Con la
    tabla de 'pesos' del ensamble (extra["pesos_ensamble"]) se usan los vigentes en esa fecha, o los
    finales si es posterior a la validacion o anterior al primer reajuste (attrs["pesos"]). Agrega
    'observado' (casos reales en la semana objetivo, NaN si aun no ocurre) y 'fecha_obj' (domingo de
    inicio de la semana objetivo)."""
    sel = semanal[(semanal["anio"] == anio) & (semanal["semana"] == semana)]
    if sel.empty:
        raise ValueError(f"la semana {semana} de {anio} no esta en el panel")
    T = int(sel["g"].iloc[0])
    fuente = "sin calibrar" if calibracion is None else "cono dado"
    if muestras is not None:
        propia = {m: c for m, c in calibracion_hasta(muestras, T).items() if c}
        if propia:
            calibracion, fuente = propia, "pronosticos verificados hasta el origen"
    fuente_p = None
    if pesos is not None:
        fin = muestras["g"].max() if muestras is not None else np.inf
        vigentes = pesos_vigentes(pesos, np.inf if T >= fin else T)
        fuente_p = "vigentes en el origen"
        if not vigentes:
            vigentes, fuente_p = pesos_vigentes(pesos), "finales de la validacion"
        pesos = vigentes
    mun, loc = pronostico_operativo(semanal[semanal["g"] <= T], cfg, disc, horizontes_mapa, metodos, calibracion, pesos)
    real = semanal[(semanal["g"] > T)][["cvegeo", "g", "Y"]].assign(h=lambda t: t["g"] - T)
    mun = mun.merge(real[["cvegeo", "h", "Y"]].rename(columns={"Y": "observado"}), on=["cvegeo", "h"], how="left")
    mun["fecha_obj"] = [fecha_semana_epi(a, w) for a, w in zip(mun["anio_obj"], mun["semana_obj"])]
    # Pesos como listas de float: pandas compara los attrs al concatenar y con arreglos falla.
    mun.attrs.update({"origen": (int(anio), int(semana)), "origen_g": T, "calibracion": fuente, "pesos": fuente_p,
                      "pesos_ensamble": {int(h): [float(x) for x in w] for h, w in (pesos or {}).items()}})
    return mun, loc


# ---------------------------------------------------------------------------
# Parte E: visualizacion semanal y datos del dashboard
# ---------------------------------------------------------------------------
def _douglas_peucker(pts, tol):
    """Simplificacion de Douglas-Peucker de una polilinea (n, 2)."""
    n = len(pts)
    if n < 5:
        return pts
    conservar = np.zeros(n, bool)
    conservar[[0, n - 1]] = True
    pila = [(0, n - 1)]
    while pila:
        i, j = pila.pop()
        if j <= i + 1:
            continue
        seg = pts[j] - pts[i]
        rel = pts[i + 1:j] - pts[i]
        largo = np.hypot(*seg)
        dist = (np.abs(seg[0] * rel[:, 1] - seg[1] * rel[:, 0]) / largo if largo > 0
                else np.hypot(rel[:, 0], rel[:, 1]))
        k = int(np.argmax(dist))
        if dist[k] > tol:
            conservar[i + 1 + k] = True
            pila += [(i, i + 1 + k), (i + 1 + k, j)]
    return pts[conservar]


def geometria_municipal(entidades=None, tolerancia=0.01, decimales=3, verbose=True):
    """Poligonos municipales del Marco Geoestadistico del INEGI (wscatgeo/v2/geo/mgem), simplificados con
    Douglas-Peucker (tolerancia en grados) y codificados como texto: puntos 'lon lat' separados por ';'
    y anillos separados por '|'. Incluye los municipios sin datos de dengue."""
    entidades = entidades or [f"{i:02d}" for i in range(1, 33)]
    filas = []
    for ent in entidades:
        js = _get_json(URL_POLIGONOS.format(ent=ent), timeout=240) or {}
        for f in js.get("features", []):
            pr, geom = f["properties"], f["geometry"]
            poligonos = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
            anillos = []
            for poligono in poligonos:
                for k, anillo in enumerate(poligono):
                    pts = np.asarray(anillo, dtype=float)[:, :2]
                    s = _douglas_peucker(pts, tolerancia)
                    if len(s) < 4:
                        s = _douglas_peucker(pts, tolerancia / 10)
                    if len(s) < 4 or (k > 0 and np.ptp(s[:, 0]) * np.ptp(s[:, 1]) < tolerancia ** 2):
                        continue
                    anillos.append(";".join(f"{x:.{decimales}f} {y:.{decimales}f}" for x, y in s))
            filas.append({"cvegeo": pr["cvegeo"], "municipio_inegi": pr.get("nomgeo", ""), "anillos": "|".join(anillos)})
        if verbose:
            print(f"  entidad {ent}: {len(js.get('features', []))} municipios")
    return pd.DataFrame(filas)


def _anillos(texto):
    return [np.array([[float(v) for v in p.split()] for p in a.split(";")]) for a in str(texto).split("|") if a]


def animar_semanas(panel, geo, archivo, g_ini=None, g_fin=None, geometria=None, fps=4, dpi=70):
    """GIF (o MP4 si el archivo termina en .mp4) con un cuadro por semana: incidencia de casos
    confirmados y probables por 100 000, poblacion, temperatura, precipitacion y la curva nacional
    con la semana marcada. Son datos observados, sin suavizar. Con 'geometria' (geometria_municipal)
    dibuja poligonos; si no, centroides. Gris: municipio sin casos esa semana; blanco: sin datos."""
    import matplotlib.pyplot as plt
    from matplotlib import colors as mcolors
    from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
    from matplotlib.collections import PolyCollection
    d = panel.copy()
    semanas = d[["g", "anio", "semana"]].drop_duplicates().sort_values("g").set_index("g")
    g_ini = int(semanas.index.min()) if g_ini is None else g_ini
    g_fin = int(semanas.index.max()) if g_fin is None else g_fin
    munis = np.sort(d["cvegeo"].unique())
    pos = {c: i for i, c in enumerate(munis)}
    d["im"] = d["cvegeo"].map(pos)
    G = int(semanas.index.max()) + 1
    M = {}
    for col in ["Y", "P", "temp", "prec", "pop"]:
        A = np.full((len(munis), G), np.nan)
        A[d["im"].to_numpy(), d["g"].to_numpy()] = d[col].to_numpy(dtype=float)
        M[col] = A
    inc_c = 1e5 * M["Y"] / M["pop"]
    inc_p = 1e5 * M["P"] / M["pop"]
    nacional = d.groupby("g")[["Y", "P"]].sum()
    tope = lambda A: max(float(np.nanpercentile(A[A > 0], 99)), 1.0)
    # (titulo, matriz, rampa, normalizacion, si el cero lleva su propio color)
    paneles = [("Incidencia de confirmados (por 100 000)", inc_c, "YlOrBr", mcolors.PowerNorm(0.4, 0, tope(inc_c)), True),
               ("Incidencia de probables (por 100 000)", inc_p, "RdPu", mcolors.PowerNorm(0.4, 0, tope(inc_p)), True),
               ("Población", M["pop"], "viridis_r", mcolors.LogNorm(1e3, np.nanmax(M["pop"])), False),
               ("Temperatura media semanal (°C)", M["temp"], "RdYlBu_r", mcolors.Normalize(5, 35), False),
               ("Precipitación semanal (mm)", M["prec"], "Blues", mcolors.PowerNorm(0.5, 0, 150), False)]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8.4), dpi=dpi)
    ejes = axes.ravel()
    colecciones = []
    cos0 = np.cos(np.radians(23.0))
    if geometria is not None:
        polis, dueno = [], []
        for cv, texto in zip(geometria["cvegeo"], geometria["anillos"]):
            for anillo in _anillos(texto):
                polis.append(np.column_stack([anillo[:, 0] * cos0, anillo[:, 1]]))
                dueno.append(pos.get(cv, -1))
        dueno = np.array(dueno)
    for ax, (titulo, A, rampa, norm, cero) in zip(ejes, paneles):
        cmap = plt.get_cmap(rampa)
        if geometria is not None:
            col = PolyCollection(polis, linewidths=0.05, edgecolors="0.75")
            ax.add_collection(col)
            ax.autoscale_view()
        else:
            g2 = geo.set_index("cvegeo").reindex(munis)
            col = ax.scatter(g2["lon"] * cos0, g2["lat"], s=4, linewidths=0)
        ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(titulo, fontsize=10)
        fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, shrink=0.7)
        colecciones.append((col, A, cmap, norm, cero))
    axc = ejes[5]
    rango = nacional.loc[g_ini:g_fin]
    axc.plot(rango.index, rango["P"], color="#c51b8a", lw=1.2, label="Probables")
    axc.plot(rango.index, rango["Y"], color="#cc4c02", lw=1.4, label="Confirmados")
    marca = axc.axvline(g_ini, color="0.3", lw=1.0, ls=":")
    sem_r = semanas.loc[g_ini:g_fin]
    if len(sem_r) >= 40:
        marcas = sem_r[sem_r["anio"].ne(sem_r["anio"].shift())]
        axc.set_xticks(marcas.index, [str(a) for a in marcas["anio"]])
    else:
        marcas = sem_r.iloc[::max(1, len(sem_r) // 6)]
        axc.set_xticks(marcas.index, [f"SE {s}/{a % 100:02d}" for a, s in zip(marcas["anio"], marcas["semana"])])
    axc.set_title("Casos nacionales por semana", fontsize=10)
    axc.legend(frameon=False, fontsize=8)
    fig.text(0.01, 0.01, "Datos observados. Gris: sin casos en la semana; blanco: municipio sin datos.", fontsize=8, color="0.35")
    titulo = fig.suptitle("", fontsize=13)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    blanco, gris = np.array([1.0, 1.0, 1.0, 1.0]), np.array([0.88, 0.88, 0.88, 1.0])

    def cuadro(g):
        for col, A, cmap, norm, cero in colecciones:
            v = A[:, g]
            if geometria is not None:
                v = np.where(dueno >= 0, v[np.maximum(dueno, 0)], np.nan)
            rgba = cmap(norm(np.nan_to_num(v, nan=1.0)))
            if cero:
                rgba[v == 0] = gris
            rgba[np.isnan(v)] = blanco
            col.set_facecolor(rgba)
        marca.set_xdata([g, g])
        titulo.set_text(f"Dengue en México — semana epidemiológica {int(semanas.loc[g, 'semana'])} de {int(semanas.loc[g, 'anio'])}")
        return []

    anim = FuncAnimation(fig, cuadro, frames=range(g_ini, g_fin + 1), blit=False)
    escritor = FFMpegWriter(fps=fps) if str(archivo).endswith(".mp4") else PillowWriter(fps=fps)
    anim.save(archivo, writer=escritor, dpi=dpi)
    plt.close(fig)
    return archivo


CLAVES_PARTE_C = {"PK-ET-ED GBM ATA (extension)": "ata_ed", "PK-ET (Payares cap. 7)": "pk_et",
                  "RK-ET gaussiano (equipo)": "rk_et", "RK-ET dinamico (equipo + rezagos)": "rk_din",
                  "Tendencia GBM dinamica": "din", "Ensamble PK-ET + RK-ET dinamico": "ens"}


def _serie(valores, decimales=0):
    v = np.nan_to_num(np.asarray(valores, dtype=float))
    return ";".join((f"{x:.{decimales}f}" if decimales else str(int(round(x)))) for x in v)


def exportar_dashboard(carpeta, panel, geo, pron_mun=None, pron_loc=None, res_c=None, geometria=None,
                       estadistica=None):
    """Escribe en 'carpeta' los archivos del dashboard: municipios, semanas, series semanales de casos,
    temperatura, precipitacion y humedad (texto separado por ';', una entrada por semana global g),
    pronostico, riesgo por localidad, desempeno por horizonte, ranking estadistico por horizonte
    (resumen_estadistico), geometria y la fecha de actualizacion. Devuelve {archivo: MB}."""
    import os
    from datetime import datetime, timezone
    os.makedirs(carpeta, exist_ok=True)
    d = panel.sort_values(["cvegeo", "g"])
    semanas = d[["g", "anio", "semana"]].drop_duplicates().sort_values("g")
    G = int(semanas["g"].max()) + 1
    munis = np.sort(d["cvegeo"].unique())
    pos = {c: i for i, c in enumerate(munis)}
    im, g = d["cvegeo"].map(pos).to_numpy(), d["g"].to_numpy()

    def matriz(col):
        A = np.zeros((len(munis), G))
        A[im, g] = d[col].to_numpy(dtype=float)
        return A

    nombres = d.groupby("cvegeo")[["municipio_descripcion", "entidad_descripcion"]].first().reindex(munis)
    pob = d.groupby(["cvegeo", "anio"])["pop"].first().unstack().reindex(munis)
    mun = pd.DataFrame({"cvegeo": munis, "municipio": nombres["municipio_descripcion"].to_numpy(),
                        "entidad": nombres["entidad_descripcion"].to_numpy()})
    mun = mun.merge(geo[["cvegeo", "lon", "lat", "alt", "urb"]].round({"lon": 4, "lat": 4, "alt": 0, "urb": 3}),
                    on="cvegeo", how="left")
    for a in pob.columns:
        mun[f"pob_{a}"] = pob[a].to_numpy()
    Y, P = matriz("Y"), matriz("P")
    mun["confirmados_total"] = Y.sum(1).astype(int)
    archivos = {
        "municipios.csv": mun,
        "semanas.csv": semanas,
        "casos.csv": pd.DataFrame({"cvegeo": munis, "confirmados": [_serie(r) for r in Y],
                                   "probables": [_serie(r) for r in P]}),
        "temperatura.csv": pd.DataFrame({"cvegeo": munis, "serie": [_serie(r, 1) for r in matriz("temp")]}),
        "precipitacion.csv": pd.DataFrame({"cvegeo": munis, "serie": [_serie(r) for r in matriz("prec")]}),
        "humedad.csv": pd.DataFrame({"cvegeo": munis, "serie": [_serie(r) for r in matriz("rh")]}),
    }
    if pron_mun is not None:
        p = pron_mun.copy()
        p[NOMBRES_CUANTILES] = p[NOMBRES_CUANTILES].round().astype(int)
        archivos["pronostico.csv"] = p.round({"casos_media": 2, "p_al_menos_un_caso": 4, "riesgo_100k": 3})
    if pron_loc is not None and len(pron_loc):
        archivos["localidades.csv"] = pron_loc[["cvegeo", "lon", "lat", "pob", "h", "semana_obj", "riesgo_100k"]].round(
            {"lon": 3, "lat": 3, "pob": 0, "riesgo_100k": 3})
    if res_c is not None:
        cols = [c for c in ["wis", "cobertura_50", "cobertura_90", "cobertura_95", "cobertura_99", "ancho_90",
                            "brier", "mae_mediana"] if c in res_c.columns]
        des = res_c.groupby(["metodo", "h"])[cols].mean().reset_index().round(4)
        des["clave"] = des["metodo"].map(CLAVES_PARTE_C)
        des["anios"] = f"{res_c['anio'].min()}-{res_c['anio'].max()}"
        archivos["desempeno.csv"] = des
    if estadistica is not None and len(estadistica):
        cols = ["h", "metodo", "rango_medio", "wis_relativo", "p_holm_vs_mejor", "en_mcs", "p_mcs", "mejor",
                "p_friedman", "p_iman_davenport", "W_kendall", "cd_nemenyi", "n_bloques"]
        archivos["estadistica.csv"] = estadistica[[c for c in cols if c in estadistica.columns]].round(4)
    if geometria is not None:
        archivos["geometria.csv"] = geometria
    ultima = semanas.iloc[-1]
    anio0, sem0 = pron_mun.attrs.get("origen", (ultima["anio"], ultima["semana"])) if pron_mun is not None else (
        ultima["anio"], ultima["semana"])
    archivos["actualizacion.csv"] = pd.DataFrame([{
        "generado": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ"), "anio_origen": int(anio0),
        "semana_origen": int(sem0), "municipios": len(munis), "semanas": G}])
    tamanos = {}
    for nombre, tabla in archivos.items():
        ruta = os.path.join(carpeta, nombre)
        tabla.to_csv(ruta, index=False)
        tamanos[nombre] = round(os.path.getsize(ruta) / 1e6, 2)
    return tamanos


def actualizar_dashboard(ruta_csv, geo, disc, carpeta, cfg, geometria=None, res_c=None, estadistica=None):
    """Actualizacion semanal del dashboard: lee el panel mas reciente, rehace el pronostico operativo a
    1-12 semanas con los tres metodos desde la ultima semana disponible y reescribe los archivos en
    'carpeta'. La validacion retrospectiva (res_c, estadistica) no cambia de una semana a otra, asi que
    se pasa la ultima disponible. Devuelve (pronostico municipal, puntos, tamanos de los archivos)."""
    panel = cargar_panel(ruta_csv)
    semanal = preparar_semanal(panel, geo)
    mun, loc = pronostico_operativo(semanal, cfg, disc, horizontes_mapa=(1, 4, 8, 12))
    return mun, loc, exportar_dashboard(carpeta, panel, geo, mun, loc, res_c, geometria, estadistica)


# ---------------------------------------------------------------------------
# Comparacion estadistica de metodos
#
# Los puntajes por bloque (un estado en un anio, o una semana de origen) no son normales ni de la
# misma escala entre bloques, asi que la comparacion se hace con rangos dentro de cada bloque
# (Friedman), con pares sobre el logaritmo del cociente de puntajes (Wilcoxon con correccion de
# Holm, y su version bayesiana con region de equivalencia practica) y, para la serie temporal de
# semanas de origen, con pruebas que admiten dependencia serial (Diebold-Mariano y el conjunto de
# confianza de modelos de Hansen, Lunde y Nason).
# ---------------------------------------------------------------------------
METODOS_PRINCIPALES = ["Persistencia", "Tendencia GBM-Poisson", "PK-ET (Payares cap. 7)",
                       "PK-ET-ED GBM (extension)", "PK-ET-ED GBM ATA (extension)", "RK-ET gaussiano (equipo)",
                       "Tendencia GBM dinamica", "RK-ET dinamico (equipo + rezagos)"]


ENSAMBLES = {"Ensamble PK-ET + RK-ET dinamico": ["PK-ET (Payares cap. 7)", "RK-ET dinamico (equipo + rezagos)"],
             "Ensamble PK-ET + RK-ET dinamico + memoria": ["PK-ET (Payares cap. 7)",
                                                           "RK-ET dinamico (equipo + rezagos) + memoria"]}
METODOS_FINALES = ["Persistencia", "Tendencia GBM-Poisson", "Tendencia GBM dinamica", "PK-ET (Payares cap. 7)",
                   "PK-ET-ED GBM ATA (extension)", "RK-ET gaussiano (equipo)", "RK-ET dinamico (equipo + rezagos)",
                   "RK-ET dinamico (equipo + rezagos) + memoria", *ENSAMBLES]


def matriz_bloques(bloques, metrica="wis", h=1, tipo="entidad", metodos=None):
    """Tabla bloques x metodos con la metrica del horizonte h; descarta bloques incompletos. Los
    bloques 'origen' quedan en orden cronologico, como lo requieren Diebold-Mariano y el MCS."""
    d = bloques[(bloques["tipo"] == tipo) & (bloques["h"] == h)]
    indice = ["anio", "origen"] if tipo == "origen" else ["anio", "bloque"]
    M = d.pivot_table(index=indice, columns="metodo", values=metrica, aggfunc="first")
    if metodos is not None:
        M = M[[m for m in metodos if m in M.columns]]
    return M.dropna()


def prueba_friedman(M, menor_es_mejor=True, alfa=0.05):
    """Friedman (con correccion por empates), su version F de Iman y Davenport, la W de Kendall como
    tamano del efecto, los rangos medios y la diferencia critica de Nemenyi."""
    from scipy.stats import f as dist_f
    from scipy.stats import friedmanchisquare, rankdata, studentized_range
    X = M.to_numpy(dtype=float)
    n, k = X.shape
    R = np.apply_along_axis(rankdata, 1, X if menor_es_mejor else -X)
    chi2, p = friedmanchisquare(*X.T)
    F = (n - 1) * chi2 / max(n * (k - 1) - chi2, 1e-12)
    q = studentized_range.ppf(1 - alfa, k, np.inf) / np.sqrt(2)
    return {"n_bloques": n, "k_metodos": k, "chi2": float(chi2), "p_friedman": float(p),
            "F_iman_davenport": float(F), "p_iman_davenport": float(dist_f.sf(F, k - 1, (k - 1) * (n - 1))),
            "W_kendall": float(chi2 / (n * (k - 1))), "cd_nemenyi": float(q * np.sqrt(k * (k + 1) / (6 * n))),
            "rangos": pd.Series(R.mean(0), index=M.columns).sort_values()}


def _matriz_holm(T, gl, metodos):
    """Matriz simetrica de valores p bilaterales (t de Student con gl grados) de los estadisticos T por
    pares, ajustados por Holm sobre los k(k - 1)/2 pares."""
    from scipy.stats import t as dist_t
    k = len(metodos)
    iu = np.triu_indices(k, 1)
    P = np.ones((k, k))
    P[iu] = holm(2 * dist_t.sf(np.abs(T[iu]), gl))
    P[(iu[1], iu[0])] = P[iu]
    return pd.DataFrame(P, index=metodos, columns=metodos)


def posthoc_friedman(M, menor_es_mejor=True):
    """Comparaciones por pares despues de Friedman (Conover, 1999, sec. 5.8): con R_j la suma de rangos
    del metodo j y A = suma de los rangos al cuadrado, |R_i - R_j| / sqrt(2 (n A - sum R_j^2) /
    ((n - 1)(k - 1))) sigue una t con (n - 1)(k - 1) grados. Mas potente que Nemenyi. Devuelve la
    matriz de valores p ajustados por Holm y la de signos (-1 si el metodo de la fila es mejor)."""
    from scipy.stats import rankdata
    X = M.to_numpy(dtype=float)
    n, k = X.shape
    R = rankdata(X if menor_es_mejor else -X, axis=1)
    Rj = R.sum(0)
    se = np.sqrt(max(2 * (n * (R ** 2).sum() - (Rj ** 2).sum()) / ((n - 1) * (k - 1)), 1e-12))
    D = Rj[:, None] - Rj[None, :]
    return _matriz_holm(D / se, (n - 1) * (k - 1), M.columns), pd.DataFrame(np.sign(D), index=M.columns, columns=M.columns)


def prueba_quade(M, menor_es_mejor=True):
    """Prueba de Quade (1979; Conover, 1999, sec. 5.9). Como Friedman, ordena los metodos dentro de cada
    bloque, pero pondera cada bloque por el rango Q_i de su amplitud (maximo - minimo entre metodos):
    los bloques donde los metodos difieren mas pesan mas. Con S_ij = Q_i (r_ij - (k + 1)/2),
    A = sum S_ij^2 y B = sum_j (sum_i S_ij)^2 / n, F = (n - 1) B / (A - B) ~ F(k - 1, (n - 1)(k - 1)).
    Pares: |S_i - S_j| / sqrt(2 n (A - B) / ((n - 1)(k - 1))) ~ t, con Holm. Devuelve F, p, el rango
    medio ponderado de cada metodo (1 = mejor) y las matrices de valores p y de signos."""
    from scipy.stats import f as dist_f
    from scipy.stats import rankdata
    X = M.to_numpy(dtype=float)
    n, k = X.shape
    R = rankdata(X if menor_es_mejor else -X, axis=1)
    Q = rankdata(X.max(1) - X.min(1))
    S = Q[:, None] * (R - (k + 1) / 2)
    A, Sj = (S ** 2).sum(), S.sum(0)
    B = (Sj ** 2).sum() / n
    gl = (n - 1) * (k - 1)
    F = (n - 1) * B / max(A - B, 1e-12)
    D = Sj[:, None] - Sj[None, :]
    return {"F_quade": float(F), "p_quade": float(dist_f.sf(F, k - 1, gl)),
            "rangos": pd.Series((Q[:, None] * R).sum(0) / Q.sum(), index=M.columns).sort_values(),
            "p_pares": _matriz_holm(D / np.sqrt(max(2 * n * (A - B) / gl, 1e-12)), gl, M.columns),
            "signos": pd.DataFrame(np.sign(D), index=M.columns, columns=M.columns)}


def letras_grupos(P, orden, alfa=0.05):
    """Letras de grupo (compact letter display; Piepho, 2004, insertar y absorber): dos metodos
    comparten letra si su diferencia no es significativa (valor p >= alfa en P). 'orden' es la lista
    de metodos del mejor al peor; la letra 'a' corresponde al grupo del mejor. Devuelve {metodo: letras}."""
    grupos = [set(orden)]
    for i, a in enumerate(orden):
        for b in orden[i + 1:]:
            if P.loc[a, b] >= alfa:
                continue
            nuevos = []
            for g in grupos:
                if a in g and b in g:
                    nuevos += [g - {a}, g - {b}]
                else:
                    nuevos.append(g)
            grupos = [g for g in nuevos if not any(g < h for h in nuevos)]
            grupos = [g for j, g in enumerate(grupos) if g and g not in grupos[:j]]
    pos = {m: i for i, m in enumerate(orden)}
    grupos.sort(key=lambda g: (min(pos[m] for m in g), sorted(pos[m] for m in g)))
    letras = "abcdefghijklmnopqrstuvwxyz"
    return {m: "".join(letras[j] for j, g in enumerate(grupos) if m in g) for m in orden}


METRICAS_COMPARACION = {
    "wis": ("WIS", "relativo a la persistencia · menor es mejor"),
    "mae": ("Error absoluto de la mediana", "relativo a la persistencia · menor es mejor"),
    "devianza": ("Devianza de Poisson de la media", "relativa a la persistencia · menor es mejor"),
    "brier": ("Brier de P(al menos un caso)", "relativo a la persistencia · menor es mejor"),
    "cobertura_90": ("Cobertura del intervalo de 90 %", "con casos recientes · mejor cerca de 0.90"),
    "ancho_90": ("Ancho del intervalo de 90 %", "relativo a la persistencia · menor si cubre"),
}


def tablas_comparacion(bloques, metodos, horizontes=None, base="Persistencia", tipo="entidad"):
    """Comparacion final: para cada metrica de METRICAS_COMPARACION, dos tablas bloques x metodos con
    el promedio sobre 'horizontes' (todos por omision) en cada bloque estado-anio con casos: la que
    entra a las pruebas (menor es mejor: la metrica, o |cobertura - 0.90|) y la que se grafica (el
    cociente con 'base' en el mismo bloque, o la cobertura). La cobertura y el ancho son entre los
    municipios activos (con casos en las 4 semanas previas al origen). Los bloques sin ningun
    municipio activo (estados sin casos en el anio) se descartan: ahi no hay nada que pronosticar.
    Devuelve {clave: (tabla para la prueba, tabla para la figura)}."""
    d = bloques[(bloques["tipo"] == tipo) & bloques["metodo"].isin(metodos)]
    if horizontes is not None:
        d = d[d["h"].isin(list(horizontes))]
    cols = ["wis", "mae_mediana", "devianza", "brier", "activo", "cob90_act", "ancho90_act"]
    g = d.groupby(["anio", "bloque", "metodo"])[cols].mean()
    t = {c: g[c].unstack("metodo")[list(metodos)].dropna() for c in cols}
    con_casos = t["activo"].min(axis=1) > 0
    t = {c: v[con_casos] for c, v in t.items()}
    rel = lambda v: v.div(v[base], axis=0)
    cob, ancho = t["cob90_act"] / t["activo"], t["ancho90_act"] / t["activo"]
    return {"wis": (t["wis"], rel(t["wis"])), "mae": (t["mae_mediana"], rel(t["mae_mediana"])),
            "devianza": (t["devianza"], rel(t["devianza"])), "brier": (t["brier"], rel(t["brier"])),
            "cobertura_90": ((cob - 0.90).abs(), cob), "ancho_90": (ancho, rel(ancho))}


def comparacion_multiple(M, alfa=0.05):
    """Friedman (prueba_friedman) y Quade (prueba_quade) sobre la tabla bloques x metodos M (menor es
    mejor), comparaciones por pares de Conover con Holm despues de Friedman y letras de grupo en el
    orden de los rangos medios de Friedman (y las de Quade en el suyo)."""
    fr, qu = prueba_friedman(M, alfa=alfa), prueba_quade(M)
    P, signos = posthoc_friedman(M)
    orden = list(fr["rangos"].index)
    return {"friedman": fr, "quade": qu, "p_pares": P, "signos": signos, "orden": orden,
            "letras": letras_grupos(P, orden, alfa), "letras_quade": letras_grupos(qu["p_pares"], list(qu["rangos"].index), alfa)}


def holm(p):
    """Valores p ajustados por el procedimiento escalonado de Holm (1979)."""
    p = np.asarray(p, dtype=float)
    m = len(p)
    ajustado = np.empty(m)
    acumulado = 0.0
    for r, i in enumerate(np.argsort(p)):
        acumulado = max(acumulado, (m - r) * p[i])
        ajustado[i] = min(acumulado, 1.0)
    return ajustado


def bayes_rangos_signados(d, rope, muestras=20000, prior=1.0, semilla=1):
    """Prueba bayesiana de rangos signados (Benavoli et al., 2017): proceso de Dirichlet sobre las
    diferencias d con una pseudo-observacion en cero. Devuelve las probabilidades posteriores de que
    la diferencia este a la izquierda de la region de equivalencia practica [-rope, rope], dentro de
    ella o a la derecha."""
    d = np.asarray(d, dtype=float)
    z = np.concatenate([[0.0], d])
    S = z[:, None] + z[None, :]
    izq, der = (S < -2 * rope).astype(float), (S > 2 * rope).astype(float)
    W = np.random.default_rng(semilla).dirichlet(np.r_[prior, np.ones(len(d))], muestras)
    tri = np.stack([np.einsum("si,ij,sj->s", W, A, W) for A in (izq, 1.0 - izq - der, der)], axis=1)
    gana = np.bincount(tri.argmax(1), minlength=3) / muestras
    return tuple(float(x) for x in gana)


def comparaciones_pareadas(M, control=None, rope=0.02, bayes=True, muestras=20000, semilla=1):
    """Pares de metodos (todos contra todos, o cada uno contra 'control') sobre d = log(a / b) por
    bloque, que no depende de la escala de cada estado. Wilcoxon de rangos signados (Pratt) con Holm,
    correlacion biserial de rangos (positiva si 'a' tiene menor puntaje), victorias, empates y
    derrotas, razon mediana y, con bayes=True, P(a mejor), P(equivalentes) y P(b mejor) con una
    region de equivalencia de +/- rope (2 % por omision) en el cociente."""
    from itertools import combinations
    from scipy.stats import rankdata
    metodos = list(M.columns)
    pares = [(control, m) for m in metodos if m != control] if control else list(combinations(metodos, 2))
    filas = []
    for a, b in pares:
        dl = np.log(np.maximum(M[a].to_numpy(float), 1e-12)) - np.log(np.maximum(M[b].to_numpy(float), 1e-12))
        nz = dl[dl != 0]
        rk = rankdata(np.abs(nz))
        total = rk.sum()
        fila = {"metodo_a": a, "metodo_b": b, "n_bloques": len(dl), "razon_mediana": float(np.exp(np.median(dl))),
                "gana_a": int((dl < 0).sum()), "empates": int((dl == 0).sum()), "gana_b": int((dl > 0).sum()),
                "r_biserial": float((rk[nz < 0].sum() - rk[nz > 0].sum()) / total) if total > 0 else 0.0,
                "p_wilcoxon": float(wilcoxon(dl, zero_method="pratt").pvalue) if len(nz) else 1.0}
        if bayes:
            pa, pe, pb = bayes_rangos_signados(dl, np.log1p(rope), muestras, semilla=semilla)
            fila.update({"p_bayes_a_mejor": pa, "p_bayes_equivalentes": pe, "p_bayes_b_mejor": pb})
        filas.append(fila)
    out = pd.DataFrame(filas)
    out.insert(out.columns.get_loc("p_wilcoxon") + 1, "p_holm", holm(out["p_wilcoxon"]))
    return out


def wis_relativo(M, base="Persistencia"):
    """WIS relativo por comparaciones pareadas (Cramer et al., 2022): media geometrica de los
    cocientes de puntaje medio contra cada otro metodo, dividida entre la del metodo base."""
    medias = M.mean(0)
    log_theta = np.log(medias.to_numpy()[:, None] / medias.to_numpy()[None, :]).mean(1)
    theta = pd.Series(np.exp(log_theta), index=M.columns)
    return theta / theta[base] if base in theta else theta


def diebold_mariano(l1, l2, rezago=1):
    """Diebold-Mariano con varianza de Newey-West hasta 'rezago' y la correccion de muestra pequena
    de Harvey, Leybourne y Newbold (1997); t de Student con n - 1 grados de libertad. Estadistico
    negativo: el primer metodo tiene menor perdida."""
    from scipy.stats import t as dist_t
    dd = np.asarray(l1, float) - np.asarray(l2, float)
    n = len(dd)
    dbar = dd.mean()
    gam = [np.sum((dd[k:] - dbar) * (dd[:n - k] - dbar)) / n for k in range(rezago + 1)]
    var = (gam[0] + 2 * sum((1 - k / (rezago + 1)) * gam[k] for k in range(1, rezago + 1))) / n
    var = var if var > 0 else gam[0] / n
    h = rezago + 1
    est = dbar / np.sqrt(var) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return float(est), float(2 * dist_t.sf(abs(est), n - 1))


def conjunto_confianza(L, alfa=0.10, B=2000, bloque=4, semilla=1):
    """Conjunto de confianza de modelos (Hansen, Lunde y Nason, 2011) con el estadistico T_max y
    bootstrap de bloques moviles. L: tabla periodos x metodos de perdidas. Devuelve el valor p MCS
    de cada metodo; los de valor p >= alfa forman el conjunto de mejores metodos."""
    X = L.to_numpy(dtype=float)
    n, k = X.shape
    rng = np.random.default_rng(semilla)
    inicios = rng.integers(0, max(n - bloque, 0) + 1, (B, int(np.ceil(n / bloque))))
    idx = (inicios[:, :, None] + np.arange(bloque)).reshape(B, -1)[:, :n]
    vivos, pvals, p_acum = list(range(k)), {}, 0.0
    while len(vivos) > 1:
        dm = X[:, vivos] - X[:, vivos].mean(1, keepdims=True)
        dbar = dm.mean(0)
        db = dm[idx].mean(1)
        sd = np.sqrt(np.maximum(((db - dbar) ** 2).mean(0), 1e-300))
        t = dbar / sd
        p_acum = max(p_acum, float((((db - dbar) / sd).max(1) >= t.max()).mean()))
        peor = vivos[int(np.argmax(t))]
        pvals[peor] = p_acum
        vivos.remove(peor)
    pvals[vivos[0]] = 1.0
    out = pd.DataFrame({"metodo": L.columns, "p_mcs": [pvals[i] for i in range(k)]})
    out["en_mcs"] = out["p_mcs"] >= alfa
    return out.sort_values("p_mcs", ascending=False).reset_index(drop=True)


def resumen_estadistico(bloques, metrica="wis", tipo="entidad", metodos=None, alfa=0.05, alfa_mcs=0.10,
                        paso_origen=2, base="Persistencia"):
    """Por horizonte: Friedman e Iman-Davenport sobre los bloques 'tipo', W de Kendall, diferencia
    critica de Nemenyi, y por metodo su rango medio, WIS relativo (Cramer et al.), el valor p de Holm
    del Wilcoxon contra el mejor rango y su pertenencia al conjunto de confianza de modelos calculado
    con la serie de semanas de origen."""
    metodos = metodos or [m for m in METODOS_PRINCIPALES if m in set(bloques["metodo"])]
    filas = []
    for h in sorted(bloques["h"].unique()):
        M = matriz_bloques(bloques, metrica, h, tipo, metodos)
        if len(M) < 5:
            continue
        fr = prueba_friedman(M, alfa=alfa)
        mejor = fr["rangos"].index[0]
        pares = comparaciones_pareadas(M, control=mejor, bayes=False).set_index("metodo_b")
        rel = wis_relativo(M, base)
        L = matriz_bloques(bloques, metrica, h, "origen", metodos)
        mcs = conjunto_confianza(L, alfa=alfa_mcs).set_index("metodo") if len(L) >= 10 else None
        for m in M.columns:
            filas.append({"h": h, "metodo": m, "rango_medio": fr["rangos"][m], "wis_relativo": rel[m],
                          "p_holm_vs_mejor": np.nan if m == mejor else pares.loc[m, "p_holm"],
                          "mejor": mejor, "en_mcs": bool(mcs.loc[m, "en_mcs"]) if mcs is not None else np.nan,
                          "p_mcs": float(mcs.loc[m, "p_mcs"]) if mcs is not None else np.nan,
                          **{k: v for k, v in fr.items() if k != "rangos"}})
    return pd.DataFrame(filas)


def diagrama_cd(rangos, cd, ax=None, titulo=""):
    """Diagrama de diferencia critica (Demsar, 2006): rangos medios sobre un eje (1 = mejor, a la
    izquierda) y barras gruesas que unen los metodos cuya diferencia de rango es menor que la
    diferencia critica de Nemenyi."""
    import matplotlib.pyplot as plt
    r = rangos.sort_values()
    k = len(r)
    mitad = (k + 1) // 2
    ax = ax or plt.gca()
    paso = 0.32
    ax.set_xlim(0.8, k + 0.2)
    ax.set_ylim(-0.65 - paso * (mitad - 1), 0.8)
    ax.axis("off")
    ax.plot([1, k], [0, 0], color="0.2", lw=1)
    for i in range(1, k + 1):
        ax.plot([i, i], [0, 0.08], color="0.2", lw=1)
        ax.text(i, 0.12, str(i), ha="center", va="bottom", fontsize=8)
    ax.plot([1, 1 + cd], [0.6, 0.6], color="0.2", lw=1.5)
    ax.text(1 + cd / 2, 0.64, f"CD = {cd:.2f}", ha="center", va="bottom", fontsize=8)
    for j, (m, v) in enumerate(r.items()):
        izquierda = j < mitad
        yl = -0.45 - paso * (j if izquierda else k - 1 - j)
        xl = 0.8 if izquierda else k + 0.2
        ax.plot([v, v, xl], [0, yl, yl], color="0.4", lw=0.8)
        ax.text(xl - 0.05 if izquierda else xl + 0.05, yl, f"{m} ({v:.2f})", ha="right" if izquierda else "left",
                va="center", fontsize=8)
    vals, grupos = r.to_numpy(), []
    for i in range(k):
        j = max(jj for jj in range(i, k) if vals[jj] - vals[i] < cd)
        if j > i and not any(a <= i and j <= b for a, b in grupos):
            grupos.append((i, j))
    for n_g, (i, j) in enumerate(grupos):
        ax.plot([vals[i] - 0.04, vals[j] + 0.04], [-0.12 - 0.08 * n_g] * 2, color="0.1", lw=3, solid_capstyle="round")
    if titulo:
        ax.set_title(titulo, fontsize=9)
    return ax


# ---------------------------------------------------------------------------
# Figuras para la exposicion
# ---------------------------------------------------------------------------
LETRA = {"font.size": 12, "axes.titlesize": 12, "axes.labelsize": 12, "xtick.labelsize": 11,
         "ytick.labelsize": 11, "legend.fontsize": 11}
PALETA_SERIES = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e", "#a6761d"]
MARCAS_SERIES = ["o", "s", "^", "D", "v", "P"]


def pie_figura(fig, texto, tam=11):
    """Explicacion breve debajo de la figura, del ancho de la figura, por debajo de todo lo que ya tiene
    (ejes, etiquetas y leyendas de abajo). Pone savefig.bbox = 'tight' para que el pie salga tambien en
    los archivos guardados."""
    import re
    import textwrap
    import matplotlib.pyplot as plt
    plt.rcParams["savefig.bbox"] = "tight"
    texto = re.sub(r"(\d) (\d{3})", "\\1\u00a0\\2", texto)  # "100 000" no se parte entre renglones
    fig.canvas.draw()
    caja = fig.get_tightbbox(fig.canvas.get_renderer())   # en pulgadas
    ancho, alto = fig.get_size_inches()
    x0, x1 = max(caja.x0, 0.0), max(caja.x1, ancho)
    largo = max(int((x1 - x0) * 160 / tam), 50)            # caracteres por renglon (~0.45 tam pt por caracter)
    fig.text(x0 / ancho, (caja.y0 - 0.15) / alto, textwrap.fill(texto, largo), ha="left", va="top",
             fontsize=tam, color="0.15")


def grafica_tablas(tablas, ref=None, log=(), columnas=2, ancho=12.0, alto_fila=0.34, nombre_series=None, colores=None):
    """Grafica de puntos de una o varias tablas: las filas de cada tabla en el eje vertical y un punto por
    columna (anio, horizonte, poblacion...), con un color y un marcador por columna; una linea gris une el
    menor y el mayor de cada fila. tablas = {titulo del panel: DataFrame}; ref = {titulo: valor de
    referencia}; log = titulos con eje logaritmico; colores = {columna: color} (por ejemplo, el de cada metodo).
    Devuelve la figura (sin mostrarla)."""
    import matplotlib.pyplot as plt
    ref = ref or {}
    n = len(tablas)
    columnas = min(columnas, n)
    filas = -(-n // columnas)
    max_filas = max(len(t) for t in tablas.values())
    with plt.rc_context(LETRA):
        fig, axes = plt.subplots(filas, columnas, figsize=(ancho, filas * (alto_fila * max_filas + 1.3)), squeeze=False)
        for ax, (titulo, t) in zip(axes.ravel(), tablas.items()):
            v = t.to_numpy(float)
            y = np.arange(len(t))[::-1]
            con_datos = np.isfinite(v).any(1)
            ax.hlines(y[con_datos], np.nanmin(v[con_datos], 1), np.nanmax(v[con_datos], 1), color="0.8", lw=1.2, zorder=0)
            for k, col in enumerate(t.columns):
                etiqueta = " · ".join(map(str, col)) if isinstance(col, tuple) else str(col)
                ax.plot(v[:, k], y, MARCAS_SERIES[k % 6], color=(colores or {}).get(col, PALETA_SERIES[k % 6]), ms=7, alpha=0.9,
                        label=(nombre_series or {}).get(col, etiqueta))
            ax.set_yticks(y)
            ax.set_yticklabels([" · ".join(map(str, i)) if isinstance(i, tuple) else str(i) for i in t.index])
            if titulo in ref:
                ax.axvline(ref[titulo], color="0.3", lw=1.1, ls="--")
            if titulo in log:
                # Escala logaritmica con marcas en numeros normales (0.5, 1, 2...), sin potencias de 10.
                from matplotlib import ticker
                ax.set_xscale("log")
                lo, hi = ax.get_xlim()
                ax.xaxis.set_major_locator(ticker.FixedLocator(
                    [m for m in (0.1, 0.2, 0.3, 0.5, 0.7, 1, 1.5, 2, 3, 5, 7, 10, 20, 30, 50, 100, 200, 500, 1000)
                     if lo <= m <= hi]))
                ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{x:g}"))
                ax.xaxis.set_minor_locator(ticker.NullLocator())
            ax.set_title(titulo)
            ax.grid(axis="x", color="0.92", lw=0.8)
            ax.set_ylim(-0.7, len(t) - 0.3)
        for ax in axes.ravel()[n:]:
            ax.axis("off")
        fig.tight_layout()
        h, l = axes[0, 0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=min(len(l), 6), frameon=False)
    return fig


# ---------------------------------------------------------------------------
# Robustez
# ---------------------------------------------------------------------------
def fase_epidemica(semanal, umbral=1.25, semanas=4):
    """Fase nacional de cada semana: 'ascenso' si los casos confirmados (media movil de 3 semanas)
    crecen mas de 'umbral' veces en 'semanas' semanas, 'descenso' si caen en la misma proporcion y
    'estable' en otro caso; 'nivel' alto o bajo segun la mediana del periodo."""
    nac = semanal.groupby("g")["Y"].sum().sort_index()
    suav = nac.rolling(3, min_periods=1).mean()
    razon = suav / suav.shift(semanas)
    fase = np.where(razon > umbral, "ascenso", np.where(razon < 1 / umbral, "descenso", "estable"))
    return pd.DataFrame({"origen": nac.index, "casos_nacionales": nac.to_numpy(), "fase": fase,
                         "nivel": np.where(suav > suav.median(), "alto", "bajo")})


def concordancia(tabla, por, metrica="wis", menor_es_mejor=True):
    """W de Kendall de la concordancia de los rankings de metodos entre los niveles de 'por' (anios,
    estratos, fases): 1 indica que todos los niveles ordenan igual a los metodos."""
    from scipy.stats import rankdata
    M = tabla.pivot_table(index=por, columns="metodo", values=metrica).dropna(axis=1)
    R = np.apply_along_axis(rankdata, 1, M.to_numpy() if menor_es_mejor else -M.to_numpy())
    n, k = R.shape
    W = 12 * np.sum((R.sum(0) - n * (k + 1) / 2) ** 2) / (n ** 2 * (k ** 3 - k))
    return float(W), pd.DataFrame(R, index=M.index, columns=M.columns)


def acf_residuos(R, rezagos=6, activos=None):
    """Autocorrelacion temporal de los residuos de Pearson R (origenes x municipios): para cada
    municipio, la ACF de su serie de residuos en origenes consecutivos y la prueba de Ljung-Box hasta
    'rezagos'. 'activos' (mascara de municipios) limita el calculo, por ejemplo a los que tuvieron
    casos. Devuelve la ACF media, mediana y su rango intercuartil por rezago, y la fraccion de
    municipios cuya serie rechaza la ausencia de autocorrelacion al 5 %."""
    from scipy.stats import chi2
    X = np.asarray(R, dtype=float)
    if activos is not None:
        X = X[:, np.asarray(activos)]
    X = X - X.mean(0)
    n = X.shape[0]
    den = (X ** 2).sum(0)
    ok = den > 0
    X, den = X[:, ok], den[ok]
    acf = np.array([(X[k:] * X[:n - k]).sum(0) / den for k in range(1, rezagos + 1)])
    q = n * (n + 2) * ((acf ** 2) / (n - np.arange(1, rezagos + 1))[:, None]).sum(0)
    p = chi2.sf(q, rezagos)
    tabla = pd.DataFrame({"rezago": np.arange(1, rezagos + 1), "acf_media": acf.mean(1),
                          "acf_mediana": np.median(acf, 1), "acf_p25": np.percentile(acf, 25, 1),
                          "acf_p75": np.percentile(acf, 75, 1)})
    tabla.attrs.update({"frac_ljung_box_p05": float((p < 0.05).mean()), "municipios": int(ok.sum()),
                        "banda_95": 1.96 / np.sqrt(n)})
    return tabla


def moran_residuos(R, xyz, k=8):
    """I de Moran de los residuos R (origenes x municipios) en cada origen, con pesos de los k
    vecinos mas cercanos estandarizados por renglon; z y valor p bajo normalidad. I > 0: los
    municipios vecinos se equivocan en la misma direccion (dependencia espacial no capturada)."""
    from scipy.sparse import csr_matrix
    from scipy.stats import norm
    n = xyz.shape[0]
    _, idx = cKDTree(xyz).query(xyz, k + 1)
    filas = np.repeat(np.arange(n), k)
    W = csr_matrix((np.full(n * k, 1.0 / k), (filas, idx[:, 1:].ravel())), shape=(n, n))
    S0 = float(W.sum())
    S1 = 0.5 * float(((W + W.T).multiply(W + W.T)).sum())
    S2 = float(((np.asarray(W.sum(1)).ravel() + np.asarray(W.sum(0)).ravel()) ** 2).sum())
    e = -1.0 / (n - 1)
    var = (n ** 2 * S1 - n * S2 + 3 * S0 ** 2) / (S0 ** 2 * (n ** 2 - 1)) - e ** 2
    filas_out = []
    for t, r in enumerate(np.asarray(R, dtype=float)):
        z = r - r.mean()
        den = (z ** 2).sum()
        if den <= 0:
            continue
        I = n / S0 * float(z @ (W @ z)) / den
        zs = (I - e) / np.sqrt(var)
        filas_out.append({"origen": t, "I": I, "z": zs, "p": float(2 * norm.sf(abs(zs)))})
    return pd.DataFrame(filas_out)


def diagnostico_residuos(residuos, h=1, rezagos=6, k=8, minimo=0.5):
    """ACF con Ljung-Box (acf_residuos) e I de Moran (moran_residuos) de los residuos de Pearson de
    cada metodo a horizonte h; la ACF usa los municipios con al menos 'minimo' casos esperados por
    semana en promedio. 'residuos' es extra["residuos"] de benchmark_multihorizonte. El rezago k de
    la ACF equivale a k * cfg.paso_origen semanas. Devuelve (tabla de ACF, tabla de Moran por origen)."""
    filas_acf, filas_moran = [], []
    for (metodo, hh), r in residuos.items():
        if hh != h:
            continue
        a = acf_residuos(r["R"], rezagos, r["M"].mean(0) >= minimo)
        filas_acf.append(a.assign(metodo=metodo, h=hh, frac_ljung_box_p05=a.attrs["frac_ljung_box_p05"],
                                  municipios=a.attrs["municipios"], banda_95=a.attrs["banda_95"]))
        filas_moran.append(moran_residuos(r["R"], r["xyz"], k).assign(metodo=metodo, h=hh))
    return pd.concat(filas_acf, ignore_index=True), pd.concat(filas_moran, ignore_index=True)


ARCHIVOS_PARTE_C = ("resultados", "ejemplos", "diagnosticos", "bloques", "calibracion", "muestras", "acf", "moran")


def guardar_parte_c(carpeta, **tablas):
    """Guarda las tablas de la Parte C (nombres de ARCHIVOS_PARTE_C) como parteC_<nombre>.csv; las
    muestras de calibracion, comprimidas."""
    import os
    os.makedirs(carpeta, exist_ok=True)
    for nombre, t in tablas.items():
        ext = ".csv.gz" if nombre == "muestras" else ".csv"
        t.to_csv(os.path.join(carpeta, f"parteC_{nombre}{ext}"), index=False)


def cargar_parte_c(carpeta):
    """Lee lo que guardo guardar_parte_c; None si falta algun archivo."""
    import os
    salida = {}
    for nombre in ARCHIVOS_PARTE_C:
        ruta = os.path.join(carpeta, f"parteC_{nombre}" + (".csv.gz" if nombre == "muestras" else ".csv"))
        if not os.path.exists(ruta):
            return None
        salida[nombre] = pd.read_csv(ruta, dtype={"cvegeo": str})
    for nombre in ("muestras_piso",):   # opcionales (corridas con variantes del intervalo)
        ruta = os.path.join(carpeta, f"parteC_{nombre}.csv")
        if os.path.exists(ruta):
            salida[nombre] = pd.read_csv(ruta)
    return salida


ESCENARIOS_ROBUSTEZ = {"base": (None, 0.0), "subregistro 30 %": ("subregistro", 0.30),
                       "15 % sin reportar": ("faltantes", 0.15), "clima con ruido": ("clima", 0.5)}


def experimento_robustez(panel, geo, cfg, disc=None, escenarios=None, anios=(2023, 2024), horizontes=(1, 4, 8, 12),
                         paso=4, con_bloques=False, **kwargs):
    """Repite la Parte C con datos perturbados (ESCENARIOS_ROBUSTEZ) y devuelve los resultados por
    escenario, anio, metodo y horizonte. 'subregistro' adelgaza los casos (datos y verdad), 'faltantes'
    quita municipios de los datos que condicionan el kriging, 'clima' agrega ruido a las variables
    climaticas de la tendencia y 'retraso' simula el retraso de notificacion: la intensidad es la curva
    de completitud (fraccion de los casos de la semana T - j ya notificada en el origen T, j = 0, 1, ...),
    que adelgaza las ultimas semanas que ven los metodos en cada origen, no la verdad con que se evalua.
    con_bloques=True devuelve ademas los puntajes por semana de origen de cada escenario (para comparar
    los escenarios por pares, origen por origen). 'kwargs' pasa a benchmark_multihorizonte (por ejemplo
    dinamica=True, ensambles=ENSAMBLES)."""
    escenarios = escenarios or ESCENARIOS_ROBUSTEZ
    cfg_r = Config(**{**cfg.__dict__, "horizontes": tuple(horizontes), "paso_origen": paso, "verbose": False})
    partes, bloques = [], []
    for nombre, (tipo, intensidad) in escenarios.items():
        t0 = time.time()
        con_retraso = tipo in ("retraso", "retraso_nowcast")
        p = panel if tipo in (None, "faltantes") or con_retraso else perturbar_panel(panel, tipo, intensidad, cfg.semilla)
        salida = benchmark_multihorizonte(preparar_semanal(p, geo), cfg_r, anios=list(anios), disc=disc,
                                          faltantes=intensidad if tipo == "faltantes" else 0.0,
                                          retraso=tuple(intensidad) if con_retraso else None,
                                          nowcast=tipo == "retraso_nowcast",
                                          con_bloques=con_bloques, **kwargs)
        partes.append(salida[0].assign(escenario=nombre))
        if con_bloques:
            bloques.append(salida[3][salida[3]["tipo"] == "origen"].assign(escenario=nombre))
        if cfg.verbose:
            print(f"robustez, {nombre}: {time.time() - t0:.0f} s", flush=True)
    res = pd.concat(partes, ignore_index=True)
    return (res, pd.concat(bloques, ignore_index=True)) if con_bloques else res


# ---------------------------------------------------------------------------
# Resumenes y comparaciones
# ---------------------------------------------------------------------------
def resumen(res, metricas, por=("anio", "esquema", "metodo")):
    g = res.groupby(list(por))[list(metricas)]
    m, s = g.mean(), g.std()
    out = m.copy().astype(object)
    for c in metricas:
        out[c] = [f"{a:.4f} ± {b:.4f}" if np.isfinite(b) else f"{a:.4f}" for a, b in zip(m[c], s[c])]
    return out


def comparar(res, referencia, metrica="mae_ord", menor_es_mejor=True):
    """Diferencias pareadas por particion frente a un metodo de referencia (Wilcoxon, Pratt)."""
    filas = []
    for (anio, esquema), d in res.groupby(["anio", "esquema"]):
        piv = d.pivot_table(index="particion", columns="metodo", values=metrica)
        if referencia not in piv:
            continue
        for metodo in piv.columns:
            if metodo == referencia:
                continue
            dif = (piv[metodo] - piv[referencia]).dropna()
            if not menor_es_mejor:
                dif = -dif
            if (dif != 0).any():
                p = wilcoxon(dif, zero_method="pratt", alternative="less").pvalue
            else:
                p = np.nan
            filas.append({"anio": anio, "esquema": esquema, "metodo": metodo,
                          "delta_medio": float(dif.mean()) * (1 if menor_es_mejor else -1),
                          "mejora_%": 100 * float((dif < 0).mean()), "p_wilcoxon": p})
    return pd.DataFrame(filas)


# ---------------------------------------------------------------------------
# Verificacion por simulacion (cap. 2 y 7 de Payares-Garcia)
# ---------------------------------------------------------------------------
def simulacion_ata(n_areas=350, K=12, semilla=1, rango=150.0, sill=0.5, tasa_media=40.0,
                   radio_mediano=15.0, dmax=400.0, nbins=15):
    """Campo log-gaussiano en soporte puntual agregado a areas de tamano muy heterogeneo, con
    conteos de Poisson por area. Compara Poisson kriging con centroides contra Poisson kriging
    area-a-area con deconvolucion al reconstruir el riesgo areal de areas retenidas."""
    rng = np.random.default_rng(semilla)
    lon0, lat0 = rng.uniform(-105, -95, n_areas), rng.uniform(16, 24, n_areas)
    radio = np.exp(rng.normal(np.log(radio_mediano), 0.9, n_areas))
    ang = rng.uniform(0, 2 * np.pi, (n_areas, K))
    r = radio[:, None] * np.sqrt(rng.uniform(0, 1, (n_areas, K)))
    lat = lat0[:, None] + r * np.sin(ang) / 111.32
    lon = lon0[:, None] + r * np.cos(ang) / (111.32 * np.cos(np.radians(lat0[:, None])))
    pts = lonlat_a_xyz(lon.ravel(), lat.ravel())
    D = np.linalg.norm(pts[:, None] - pts[None], axis=-1)
    z = np.linalg.cholesky(sill * np.exp(-3 * D / rango) + 1e-8 * np.eye(len(pts))) @ rng.standard_normal(len(pts))
    del D
    R_pt = (tasa_media * np.exp(z - sill / 2)).reshape(n_areas, K)
    pob = np.exp(rng.normal(np.log(2000), 1.3, (n_areas, K)))
    W = pob / pob.sum(1, keepdims=True)
    R_area = (W * R_pt).sum(1)
    n100k = pob.sum(1) / ESCALA
    Y = rng.poisson(n100k * R_area).astype(float)
    tasa = Y / n100k
    P = pts.reshape(n_areas, K, 3)
    lon_c, lat_c = xyz_a_lonlat((P * W[..., None]).sum(1))
    xyz = lonlat_a_xyz(lon_c, lat_c)
    te = rng.choice(n_areas, n_areas // 5, replace=False)
    tr = np.setdiff1d(np.arange(n_areas), te)
    m = Y[tr].sum() / n100k[tr].sum()
    I, J, H = pares_espaciales(xyz[tr], dmax)
    p_c = ajustar_variograma(*vario_poisson(tasa[tr], n100k[tr], I, J, H, dmax, nbins, m))
    r_c, _ = kriging_ordinario(xyz[tr], tasa[tr], xyz[te], covarianza(p_c), 30, ruido=m / n100k[tr])
    I, J, _ = pares_espaciales(xyz, 1.25 * dmax)
    en = np.zeros(n_areas, bool)
    en[tr] = True
    s = en[I] & en[J]
    I, J = I[s], J[s]
    H = distancias_areales(P, W, I, J)
    emp = vario_poisson(tasa, n100k, I, J, H, dmax, nbins, m)
    w_par = n100k[I] * n100k[J] / (n100k[I] + n100k[J])
    p_pt, info = deconvolucion(*emp, P, W, I, J, H, w_par, dmax, nbins)
    r_a = kriging_poisson_ata(P, W, xyz, tasa, m / n100k, tr, te, covarianza(p_pt), 30)
    verdad = R_area[te]
    return pd.DataFrame({
        "metodo": ["Poisson kriging con centroides", "Poisson kriging area-a-area"],
        "mae_riesgo_areal": [np.mean(np.abs(np.maximum(r_c, 0) - verdad)),
                             np.mean(np.abs(np.maximum(r_a, 0) - verdad))],
        "rango_ajustado_km": [p_c["a"], p_pt["a"]],
        "rango_puntual_verdadero_km": [rango, rango],
        "D_final/D_inicial": [np.nan, info["D_final"] / info["D_inicial"] if info["D_inicial"] > 0 else np.nan],
    })


def simulacion_et_ata(n_areas=300, K=12, T=20, semilla=1, rango=150.0, sill=0.5, phi=0.7,
                      tasa_media=8.0, radio_mediano=30.0, dmax=300.0, nbins=10, umax=8, vecinos=50):
    """Campo log-gaussiano espacio-temporal en soporte puntual (exponencial en el espacio, AR(1)
    semanal) agregado a areas de tamano heterogeneo, con conteos de Poisson por area y semana.
    Se retiene el 20 % de las areas durante todas las semanas y se compara el Poisson kriging
    espacio-temporal con centroides (cap. 7) contra su version area-a-area (caps. 5 y 7)."""
    rng = np.random.default_rng(semilla)
    lon0, lat0 = rng.uniform(-104, -96, n_areas), rng.uniform(17, 23, n_areas)
    radio = np.exp(rng.normal(np.log(radio_mediano), 0.9, n_areas))
    ang = rng.uniform(0, 2 * np.pi, (n_areas, K))
    r = radio[:, None] * np.sqrt(rng.uniform(0, 1, (n_areas, K)))
    lat = lat0[:, None] + r * np.sin(ang) / 111.32
    lon = lon0[:, None] + r * np.cos(ang) / (111.32 * np.cos(np.radians(lat0[:, None])))
    pts = lonlat_a_xyz(lon.ravel(), lat.ravel())
    L = np.linalg.cholesky(sill * np.exp(-3 * np.linalg.norm(pts[:, None] - pts[None], axis=-1) / rango)
                           + 1e-8 * np.eye(len(pts)))
    z = np.empty((len(pts), T))
    z[:, 0] = L @ rng.standard_normal(len(pts))
    for t in range(1, T):
        z[:, t] = phi * z[:, t - 1] + np.sqrt(1 - phi ** 2) * (L @ rng.standard_normal(len(pts)))
    del L
    pob = np.exp(rng.normal(np.log(2000), 1.3, (n_areas, K)))
    W = pob / pob.sum(1, keepdims=True)
    R_area = np.einsum("ak,akt->at", W, (tasa_media * np.exp(z - sill / 2)).reshape(n_areas, K, T))
    n100k = pob.sum(1) / ESCALA
    Y = rng.poisson(n100k[:, None] * R_area).astype(float)
    P = pts.reshape(n_areas, K, 3)
    lon_c, lat_c = xyz_a_lonlat((P * W[..., None]).sum(1))
    xyz = lonlat_a_xyz(lon_c, lat_c)
    te = rng.choice(n_areas, n_areas // 5, replace=False)
    trm = np.setdiff1d(np.arange(n_areas), te)
    Rm, Em = Y / n100k[:, None], np.repeat(n100k[:, None], T, 1)
    m = Y[trm].sum() / Em[trm].sum()
    itr, ttr = np.repeat(trm, T), np.tile(np.arange(T), len(trm)).astype(float)
    ite, tte = np.repeat(te, T), np.tile(np.arange(T), len(te)).astype(float)
    z_tr, ruido = Rm[itr, ttr.astype(int)], m / n100k[itr]
    # centroides (cap. 7)
    p_c = ajustar_producto_suma(*vario_et(xyz[trm], Rm[trm], Em[trm], dmax, nbins, umax, m=m))
    r_c = kriging_et(xyz[itr], ttr, z_tr, xyz[ite], tte, covarianza_et(p_c), p_c["escala_t"], vecinos, ruido=ruido)
    # area-a-area (caps. 5 y 7)
    I, J, _ = pares_espaciales(xyz, 1.25 * dmax)
    sop = {"P": P, "W": W, "I": I, "J": J, "H": distancias_areales(P, W, I, J), "q": (W ** 2).sum(1),
           "Dc": _dist(xyz[None])[0]}
    en = np.zeros(n_areas, bool)
    en[trm] = True
    s = en[I] & en[J]
    pos = np.full(n_areas, -1)
    pos[trm] = np.arange(len(trm))
    emp = vario_et(xyz[trm], Rm[trm], Em[trm], dmax, nbins, umax, m=m,
                   pares=(pos[I[s]], pos[J[s]], sop["H"][s]))
    p_a = ajustar_producto_suma_ata(*emp, sop, I[s], J[s], sop["H"][s], trm, dmax, nbins)
    r_a = kriging_et_ata(xyz, itr, ttr, z_tr, ite, tte, p_a, correlacion_regularizada(p_a["a_s"], sop),
                         sop["q"], vecinos, ruido=ruido)
    verdad = R_area[ite, tte.astype(int)]
    return pd.DataFrame({
        "metodo": ["PK espacio-temporal con centroides", "PK espacio-temporal area-a-area"],
        "mae_riesgo_areal": [np.mean(np.abs(np.maximum(r_c, 0) - verdad)),
                             np.mean(np.abs(np.maximum(r_a, 0) - verdad))],
        "rango_espacial_km": [p_c["a_s"], p_a["a_s"]],
        "rango_temporal_sem": [p_c["a_t"], p_a["a_t"]],
        "rango_puntual_verdadero_km": [rango, rango],
    })


def simulacion_pk(n=700, semilla=1, rango=300.0, sill=0.6, tasa_media=40.0, pob_mediana=0.2):
    """Campo log-gaussiano de riesgo + conteos de Poisson. Compara el estimador clasico y el de
    Poisson del semivariograma contra el semivariograma del riesgo latente, y el kriging clasico
    de tasas contra el Poisson kriging al reconstruir el riesgo en municipios retenidos."""
    rng = np.random.default_rng(semilla)
    lon = rng.uniform(-105, -95, n)
    lat = rng.uniform(16, 24, n)
    xyz = lonlat_a_xyz(lon, lat)
    D = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1)
    K = sill * np.exp(-3 * D / rango) + 1e-8 * np.eye(n)
    z = np.linalg.cholesky(K) @ rng.standard_normal(n)
    R = tasa_media * np.exp(z - sill / 2)
    n100k = np.exp(rng.normal(np.log(pob_mediana), 1.2, n))
    Y = rng.poisson(n100k * R).astype(float)
    tasa = Y / n100k
    te = rng.choice(n, n // 5, replace=False)
    tr = np.setdiff1d(np.arange(n), te)
    I, J, H = pares_espaciales(xyz[tr], 1000.0)
    m = Y[tr].sum() / n100k[tr].sum()
    _, g_verdad, _ = vario_clasico(R[tr], I, J, H, 1000.0, 15)
    vc = vario_clasico(tasa[tr], I, J, H, 1000.0, 15)
    vp = vario_poisson(tasa[tr], n100k[tr], I, J, H, 1000.0, 15, m)
    rc, _ = kriging_ordinario(xyz[tr], tasa[tr], xyz[te], covarianza(ajustar_variograma(*vc)), 50)
    rp, _ = kriging_ordinario(xyz[tr], tasa[tr], xyz[te], covarianza(ajustar_variograma(*vp)), 50,
                              ruido=m / n100k[tr])
    verdad = R[te]
    return pd.DataFrame({
        "metodo": ["Kriging clasico de tasas", "Poisson kriging"],
        "mae_riesgo": [np.mean(np.abs(rc - verdad)), np.mean(np.abs(np.maximum(rp, 0) - verdad))],
        "sesgo_relativo_semivariograma": [np.nanmean(vc[1] / g_verdad - 1), np.nanmean(vp[1] / g_verdad - 1)],
    })
