"""Control: la evaluacion de evaluar.py aplicada a la persistencia reproduce lo que reporto
benchmark_multihorizonte en resultados_mejoras (la unica diferencia esperada viene de la submuestra
aleatoria con que se ajusta el cono de calibracion)."""
import os
import time

import pandas as pd

import comun
import evaluar

if __name__ == "__main__":
    t0 = time.time()
    semanal, cfg, ctx, anios, ejemplos = comun.cargar()
    ev = evaluar.evaluar(ctx, cfg, anios, {"Persistencia": evaluar.fuente_persistencia(ctx)}, nativa=True,
                         guardar_residuos=())
    print(f"evaluacion {time.time() - t0:.0f} s")
    ref = pd.read_csv(os.path.join(comun.CARPETA_MEJORAS, "parteC_resultados.csv"))
    ref = ref[ref["metodo"] == "Persistencia"].set_index(["anio", "h"])
    nuevo = ev["resultados"]
    pd.set_option("display.width", 200)
    for nombre in ["Persistencia", "Persistencia" + comun.NATIVA]:
        n = nuevo[nuevo["metodo"] == nombre].set_index(["anio", "h"])
        print(f"== {nombre}: cociente contra resultados_mejoras (1 = identico)")
        for met in ["n_pronosticos", "wis", "cobertura_90", "cobertura_50", "brier", "devianza", "mae_mediana"]:
            r = (n[met] / ref[met])
            print(f"  {met:14s} min {r.min():.4f}  mediana {r.median():.4f}  max {r.max():.4f}")
    bref = pd.read_csv(os.path.join(comun.CARPETA_MEJORAS, "parteC_bloques.csv"), dtype={"bloque": str})
    bref = bref[(bref["metodo"] == "Persistencia") & (bref["tipo"] == "entidad")].set_index(["anio", "bloque", "h"])
    b = ev["bloques"]
    b = b[(b["metodo"] == "Persistencia") & (b["tipo"] == "entidad")].set_index(["anio", "bloque", "h"])
    r = (b["wis"] / bref["wis"]).dropna()
    print(f"bloques entidad-anio: {len(r)} de {len(bref)}; cociente del WIS min {r.min():.4f} max {r.max():.4f}")
    r = (b["activo"] - bref["activo"]).abs().max()
    print(f"diferencia maxima en 'activo' por bloque: {r:.2e}")
