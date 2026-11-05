"""Curva de completitud de la notificacion a partir de las entregas semanales de datos abiertos de la DGE.

Cada entrega (zip con la base de lineas, un csv con FECHA_ACTUALIZACION, FECHA_SIGN_SINTOMAS, ENTIDAD_RES,
ESTATUS_CASO, ...) es una foto de lo notificado hasta su fecha. Para una entrega de la semana s y una
semana de inicio de sintomas w, la completitud al rezago j = s - w es el numero de casos confirmados con
inicio en w que ya aparecian en esa entrega, entre los que aparecen en la entrega final de la temporada.
Solo se usan entregas al menos REZAGO_MAX semanas anteriores a la final, para que la final ya este
completa en las semanas comparadas. Se suma sobre entregas y temporadas (ponderacion por casos).

Uso:
  python estimar_completitud.py descargar CARPETA_ZIPS   (baja las entregas de ENTREGAS que falten)
  python estimar_completitud.py validar   CARPETA_ZIPS   (compara la entrega final con el panel)
  python estimar_completitud.py estimar   CARPETA_ZIPS   (escribe resultados_robustez/completitud_notificacion.csv)
Los zips son datos descargados: van en su propia carpeta, separada de este script."""
import os
import sys
import urllib.request
import zipfile

import numpy as np
import pandas as pd

RAIZ = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))   # raiz del repositorio (codigo)
B = os.environ.get("DENGUE_BASE") or RAIZ   # datos: el panel y las carpetas resultados_* (DATA.md)
SALIDA = os.path.join(B, "resultados_robustez", "completitud_notificacion.csv")
PANEL = os.path.join(B, "Dengue_weekly_municipio_latest_unificado.csv")
URL = "https://datosabiertos.salud.gob.mx/gobmx/salud/datos_abiertos/etv/historicos/{anio}/datos_abiertos_dengue_{fecha}.zip"
# Temporada -> (entregas durante la temporada, entrega final). Fechas DDMMAA; la carpeta es el anio de la entrega.
ENTREGAS = {
    2023: (["150623", "130723", "160823", "130923", "121023", "081123", "061223"], "030124"),
    2025: (["050625", "140825", "110925", "091025", "061125", "041225"], "080126"),
}
# Se descarto datos_abiertos_dengue_100725.zip: toda su FECHA_ACTUALIZACION es 2025-08-07, posterior a su
# publicacion, y sus conteos por semana no son consistentes con ninguna fecha de corte.
REZAGO_MAX = 12
REZAGO_ENTIDAD = 8   # rezagos que se guardan por entidad (los mapas del articulo usan 2, 4 y 7)
CONFIRMADO = 2   # ESTATUS_CASO: 1 probable, 2 confirmado, 3 descartado (se valida contra el panel con 'validar')


def fecha_entrega(ddmmaa):
    return pd.Timestamp(year=2000 + int(ddmmaa[4:]), month=int(ddmmaa[2:4]), day=int(ddmmaa[:2]))


def descargar(carpeta):
    os.makedirs(carpeta, exist_ok=True)
    for temporada, (durante, final) in ENTREGAS.items():
        for f in durante + [final]:
            destino = os.path.join(carpeta, f"datos_abiertos_dengue_{f}.zip")
            if os.path.exists(destino):
                continue
            url = URL.format(anio=fecha_entrega(f).year, fecha=f)
            print("descargando", url, flush=True)
            urllib.request.urlretrieve(url, destino)


SEMANA = "iso"   # "iso" (lunes a domingo; es la que usa el panel) o "cdc" (domingo a sabado)


def semana_epi(fechas):
    """Semana del anio como (anio, semana, primer dia de la semana). Con SEMANA = "iso", la semana ISO 8601
    (de lunes a domingo; la semana 1 contiene el 4 de enero), que es la del panel; con "cdc", la semana
    epidemiologica de domingo a sabado con la misma regla del 4 de enero."""
    f = pd.to_datetime(pd.Series(fechas).reset_index(drop=True), errors="coerce")
    if SEMANA == "iso":
        iso = f.dt.isocalendar()
        return iso["year"], iso["week"], f - pd.to_timedelta(f.dt.weekday, unit="D")
    d = (f.dt.weekday + 1) % 7                      # 0 = domingo
    domingo = f - pd.to_timedelta(d, unit="D")
    miercoles = domingo + pd.Timedelta(days=3)      # su anio decide el anio epidemiologico
    anio = miercoles.dt.year
    cuatro = pd.to_datetime(anio.astype("Int64").astype(str) + "-01-04", errors="coerce")
    inicio = cuatro - pd.to_timedelta((cuatro.dt.weekday + 1) % 7, unit="D")
    semana = (domingo - inicio).dt.days // 7 + 1
    return anio, semana, domingo


def leer_entrega(ruta):
    """Casos confirmados por entidad de residencia y semana de inicio de sintomas. En .attrs["corte"] va la
    fecha de actualizacion de la base (FECHA_ACTUALIZACION), que es hasta cuando estan los datos; suele
    ser varios dias anterior a la fecha de publicacion del archivo."""
    with zipfile.ZipFile(ruta) as z:
        nombre = [n for n in z.namelist() if n.lower().endswith(".csv")][0]
        with z.open(nombre) as fh:
            df = pd.read_csv(fh, encoding="latin-1", low_memory=False,
                             usecols=["FECHA_ACTUALIZACION", "FECHA_SIGN_SINTOMAS", "ENTIDAD_RES", "ESTATUS_CASO"])
    conf = df if CONFIRMADO is None else df[df["ESTATUS_CASO"] == CONFIRMADO]   # None: todos los notificados
    anio, semana, domingo = semana_epi(conf["FECHA_SIGN_SINTOMAS"])
    t = pd.DataFrame({"entidad": conf["ENTIDAD_RES"].astype(int).astype(str).str.zfill(2).to_numpy(),
                      "anio": anio.to_numpy(), "semana": semana.to_numpy(), "domingo": domingo.to_numpy()})
    t = t.dropna().groupby(["entidad", "anio", "semana", "domingo"]).size().rename("casos").reset_index()
    # La moda, no el maximo: alguna entrega trae filas con una fecha de actualizacion posterior a su publicacion.
    t.attrs["corte"] = pd.to_datetime(df["FECHA_ACTUALIZACION"], errors="coerce").mode().iloc[0]
    return t


def validar(carpeta):
    """La entrega final de cada temporada contra el panel semanal (casos_confirmados por entidad y semana):
    confirma la codificacion de ESTATUS_CASO y la semana epidemiologica."""
    panel = pd.read_csv(PANEL, usecols=["cvegeo", "anio", "semana", "casos_confirmados", "casos_dengue",
                                        "casos_probables", "casos_descartados"], dtype={"cvegeo": str})
    panel["entidad"] = panel["cvegeo"].str[:2]
    p = panel.groupby(["entidad", "anio", "semana"])[["casos_confirmados", "casos_dengue"]].sum()
    for temporada, (_, final) in ENTREGAS.items():
        ruta = os.path.join(carpeta, f"datos_abiertos_dengue_{final}.zip")
        with zipfile.ZipFile(ruta) as z:
            with z.open([n for n in z.namelist() if n.lower().endswith(".csv")][0]) as fh:
                est = pd.read_csv(fh, encoding="latin-1", usecols=["FECHA_SIGN_SINTOMAS", "ESTATUS_CASO"])
        est = est[pd.to_datetime(est["FECHA_SIGN_SINTOMAS"], errors="coerce").dt.year == temporada]
        print(f"{temporada}: ESTATUS_CASO en la entrega final {est['ESTATUS_CASO'].value_counts().sort_index().to_dict()}; "
              f"panel probables/confirmados/descartados "
              f"{panel.loc[panel['anio'] == temporada, ['casos_probables', 'casos_confirmados', 'casos_descartados']].sum().astype(int).tolist()}")
        e = leer_entrega(ruta)
        e = e[e["anio"] == temporada].groupby(["entidad", "anio", "semana"])["casos"].sum()
        c = pd.concat([e.rename("entrega"), p.reindex(e.index)], axis=1).fillna(0)
        iguales = (c["entrega"] == c["casos_confirmados"]).mean()
        print(f"{temporada}: entrega final {final}; celdas entidad-semana {len(c)}; total entrega "
              f"{c['entrega'].sum():.0f} vs panel confirmados {c['casos_confirmados'].sum():.0f} "
              f"(casos_dengue {c['casos_dengue'].sum():.0f}); celdas iguales {iguales:.3f}; "
              f"correlacion {c['entrega'].corr(c['casos_confirmados']):.4f}")
        nac = c.groupby("semana")[["entrega", "casos_confirmados"]].sum()
        print(nac.loc[[1, 2, 26, 40, 50, 51, 52]].T.to_string())


def estimar(carpeta):
    os.makedirs(os.path.dirname(SALIDA), exist_ok=True)
    filas, por_entidad = [], []
    for temporada, (durante, final) in ENTREGAS.items():
        fin = leer_entrega(os.path.join(carpeta, f"datos_abiertos_dengue_{final}.zip"))
        _, _, dom_final = semana_epi([fin.attrs["corte"]])
        dom_final = dom_final.iloc[0]
        fin = fin[fin["anio"] == temporada].set_index(["entidad", "domingo"])["casos"]
        for f in durante:
            e = leer_entrega(os.path.join(carpeta, f"datos_abiertos_dengue_{f}.zip"))
            # El rezago se mide desde la fecha de corte de la base, no desde la publicacion del archivo:
            # rezago 0 es la semana (incompleta) del corte y rezago 1 la ultima semana completa.
            corte = e.attrs["corte"]
            _, s_f, dom_f = semana_epi([corte])
            dom_f, s_f = dom_f.iloc[0], int(s_f.iloc[0])
            if (dom_final - dom_f).days // 7 < REZAGO_MAX:
                print(f"{f}: corte {corte.date()}, a menos de {REZAGO_MAX} semanas de la entrega final, se omite", flush=True)
                continue
            print(f"{f}: corte {corte.date()} (semana {s_f})", flush=True)
            e = e[e["anio"] == temporada].set_index(["entidad", "domingo"])["casos"]
            for j in range(0, REZAGO_MAX + 1):
                w = dom_f - pd.Timedelta(weeks=j)
                tot = fin.xs(w, level="domingo") if w in fin.index.get_level_values("domingo") else pd.Series(dtype=float)
                vis = e.xs(w, level="domingo") if w in e.index.get_level_values("domingo") else pd.Series(dtype=float)
                if tot.sum() <= 0:
                    continue
                filas.append({"temporada": temporada, "entrega": f, "semana_entrega": s_f, "rezago": j,
                              "visibles": float(vis.sum()), "finales": float(tot.sum())})
                if j <= REZAGO_ENTIDAD:
                    d = pd.concat([vis.rename("visibles"), tot.rename("finales")], axis=1).fillna(0)
                    por_entidad.append(d.assign(temporada=temporada, entrega=f, rezago=j).reset_index())
    t = pd.DataFrame(filas)
    t["completitud"] = t["visibles"] / t["finales"]
    t.sort_values(["temporada", "entrega", "rezago"]).to_csv(SALIDA.replace(".csv", "_detalle.csv"), index=False)
    pe = pd.concat(por_entidad, ignore_index=True)
    pe = pe.groupby(["entidad", "rezago"])[["visibles", "finales"]].sum()
    pe["completitud"] = pe["visibles"] / pe["finales"]
    pe.reset_index().to_csv(SALIDA.replace(".csv", "_entidad.csv"), index=False)
    curva = t.groupby("rezago")[["visibles", "finales"]].sum().reset_index()
    curva["completitud"] = curva["visibles"] / curva["finales"]
    # Completitud no decreciente en el rezago y acotada a 1.
    curva["completitud"] = np.minimum(np.maximum.accumulate(curva["completitud"].to_numpy()), 1.0)
    curva.to_csv(SALIDA, index=False)
    pd.set_option("display.width", 200)
    print("== curva nacional (ponderada por casos, 2023 y 2025)")
    print(curva.round(3).to_string(index=False))
    print("== por entrega, rezagos 0 a 6")
    print(t[t["rezago"] <= 6].pivot_table(index=["temporada", "entrega", "semana_entrega"], columns="rezago",
                                          values="completitud").round(3).to_string())
    print("== por entidad, rezagos 0 a 2 (entidades con mas casos)")
    top = pe.reset_index().groupby("entidad")["finales"].max().nlargest(12).index
    print(pe.reset_index().query("entidad in @top and rezago <= 2")
          .pivot_table(index="entidad", columns="rezago", values="completitud").round(2).to_string())


if __name__ == "__main__":
    accion, carpeta = sys.argv[1], sys.argv[2]
    {"descargar": descargar, "validar": validar, "estimar": estimar}[accion](carpeta)
