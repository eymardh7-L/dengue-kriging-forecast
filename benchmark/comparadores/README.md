# Comparadores NB-BYM2 (R-INLA) y hhh4 (surveillance) — Parte C

Agregan al benchmark de pronóstico semanal (2022–2025, orígenes cada 2 semanas, horizontes 1–12) los dos modelos
que un revisor esperaría ver: un modelo bayesiano areal NB-BYM2 y un modelo endémico-epidémico hhh4. Se evalúan
con el mismo protocolo que los 10 métodos de `resultados_mejoras/` y no modifican `dengue_bench.py`.

## Cómo se corre

Conviene una carpeta de trabajo local fuera de OneDrive (las salidas crudas de R ocupan ~600 MB):

```bash
export DENGUE_TRABAJO=/ruta/local/trabajo_comparadores
python preparar_entradas.py --cada-bym2 2 --cada-hhh4 2
Rscript bym2_inla.R "$DENGUE_TRABAJO" 16 200
Rscript hhh4_surveillance.R "$DENGUE_TRABAJO" 1000
python preparar_dlnm.py --cada 8
Rscript bym2_dlnm_inla.R "$DENGUE_TRABAJO" 8 200
python evaluar_comparadores.py
python comparar.py
python costo_metodos.py      # ~40 min: tiempos de los 10 métodos del equipo
python comparar_costo.py     # costo de los 12 métodos con Friedman/Quade y Conover–Holm
```

**Prueba fuera de muestra en 2026** (semanas 1–32, mismas especificaciones, nada de 2026 se usa para elegir). Con
`DENGUE_ANIOS_EXTRA=2026` el calendario agrega los 16 orígenes de 2026 después de 2022–2025, y con `DENGUE_SALIDA` la
evaluación escribe en otra carpeta. Las entradas de 2022–2025 salen idénticas byte por byte a las de la corrida
original. Por eso basta copiar sus `salidas/*/pron_*.bin` y `diagnosticos_*.csv` a la carpeta nueva: R solo ajusta
2026, y hhh4 toma los valores iniciales del último reajuste de 2025.

```bash
export DENGUE_TRABAJO=/ruta/local/trabajo2026 DENGUE_ANIOS_EXTRA=2026
python preparar_entradas.py --cada-bym2 2 --cada-hhh4 2
python preparar_dlnm.py --cada 8
# copiar salidas/ y diagnosticos_*.csv de la corrida 2022-2025
Rscript hhh4_surveillance.R "$DENGUE_TRABAJO" 1000
Rscript bym2_dlnm_inla.R "$DENGUE_TRABAJO" 8 200
Rscript bym2_inla.R "$DENGUE_TRABAJO" 12 200
DENGUE_SALIDA=../../resultados_comparadores_2026 python evaluar_comparadores.py
```

La evaluación recorre los años en orden con el mismo generador, así que el tramo 2022–2025 de
`resultados_comparadores_2026/` reproduce exacto `resultados_comparadores/` (control).

Los scripts de R retoman donde se quedaron: si ya existe `pron_<T>.bin` de todos los orígenes de un reajuste, lo saltan.
El tercer argumento opcional de ambos (lista de orígenes de reajuste, p. ej. `"56,58,60"`) permite repartir la corrida
en varios procesos.
`validar_evaluacion.py` es un control: aplica la evaluación de `evaluar.py` a la persistencia y la compara con
`resultados_mejoras/` (el WIS coincide dentro de ±0.6 %; la diferencia viene de la submuestra aleatoria con que se
ajusta el cono).

## Archivos

| Archivo | Qué hace |
|---|---|
| `comun.py` | Carga igual que `run_mejoras.py`, calendario de orígenes, grafo de vecinos y covariables vistas desde cada origen |
| `preparar_entradas.py` | Escribe las entradas binarias de R en `DENGUE_TRABAJO` |
| `bym2_inla.R` | Ajusta el NB-BYM2 y escribe la predictiva posterior de cada origen |
| `hhh4_surveillance.R` | Ajusta hhh4 y simula trayectorias de 1 a 12 semanas desde cada origen |
| `evaluar.py` | Replica la evaluación de `benchmark_multihorizonte` (cono en línea, puntajes, bloques) |
| `evaluar_comparadores.py` | Evalúa y guarda `resultados_comparadores/parteC_*` |
| `comparar.py` | Comparación de 12 métodos (Friedman/Quade, Conover–Holm, letras, WIS relativo por horizonte) |
| `preparar_dlnm.py` | Base cruzada DLNM del clima y calendario de reajustes del NB-BYM2 reforzado |
| `bym2_dlnm_inla.R` | NB-BYM2 reforzado: casos recientes (directo por horizonte) y clima DLNM |
| `costo_metodos.py` | Cronometra cada paso de los 10 métodos del equipo con el calendario de `benchmark_multihorizonte` |
| `comparar_costo.py` | Costo por origen de los 12 métodos y su comparación con las mismas pruebas no paramétricas |

## Decisiones de protocolo

- **Información disponible en el origen.** Cada ajuste usa solo las semanas `g <= R`, con `R` el origen de reajuste
  (`R <= T`). El clima de las semanas objetivo es el visto desde `T`: rezagos ya observados del panel y, para los
  que caerían después de `T`, la climatología del año anterior (`_covs_objetivo` de `dengue_bench`). hhh4 no ve casos
  posteriores a `T` (se borran del objeto antes de simular).
- **Vecindad.** Grafo simétrico de los 8 vecinos más cercanos entre centroides poblacionales (el mismo `k` que la
  tendencia dinámica). Se eligió en lugar de la contigüidad porque `municipios_geometria.csv` está simplificado
  (Douglas–Peucker, 3 decimales) y las fronteras compartidas ya no coinciden; además evita islas sin vecinos. El
  grafo es conexo (10,650 aristas, orden máximo 49).
- **Dos versiones de cada comparador.** La principal recibe el mismo tratamiento que los 10 métodos: con la media y
  la varianza de su predictiva se arma la Poisson–lognormal con el cono calibrado en línea. La versión
  `[predictiva nativa]` usa los cuantiles de las muestras del propio modelo, sin calibrar (sensibilidad).
- **Cuantiles de las muestras.** Inversa de la función de distribución empírica (`ceiling(τ·S)`-ésimo valor
  ordenado), los mismos 23 niveles del WIS más 0.005 y 0.995 para la cobertura del 99 %.
- **Reajuste en cada origen.** NB-BYM2 básico y hhh4 se reajustan cada 2 semanas, en cada origen, con la misma
  información que los demás métodos. El NB-BYM2 reforzado se reajusta cada 8 semanas (28 reajustes). Entre
  reajustes, cada origen usa el último ajuste y los casos observados en ese origen. Aun así se actualiza más seguido
  que los métodos del equipo, que entrenan una vez por año.
- **NB-BYM2 reforzado** (`preparar_dlnm.py`, `bym2_dlnm_inla.R`). Agrega al NB-BYM2 los casos recientes y el clima
  con rezagos distribuidos, lo que un revisor esperaría de un comparador bayesiano areal:
  - **Clima DLNM:** base cruzada con rezagos de 0 a 12 semanas. En el rezago, spline natural de 4 grados de libertad.
    En la variable, spline natural de 3 grados de libertad para la temperatura y respuesta lineal para
    log(1 + precipitación) y la humedad.
  - **Casos recientes:** tasa de 4 semanas del municipio y tasa conjunta de sus vecinos.
  - **Sin efectos de año:** el nivel de la temporada lo dan los casos recientes.
  - **Diseño directo por horizonte:** para pronosticar a h semanas, los casos recientes entran con h semanas de
    rezago. Cada fila de entrenamiento se asigna a un horizonte que rota entre municipios y semanas, y así un solo
    ajuste estima los 12 coeficientes.
  - **Versiones que se descartaron en las pruebas**, documentadas en el encabezado de los scripts:
    - recursiva, con un rezago de 1 semana: los coeficientes de casos propios y vecinos suman más de 1, y las
      trayectorias explotan;
    - con conteos en lugar de tasas: la población entra dos veces;
    - con efectos de año compartidos por los horizontes: el nivel del brote se cuenta dos veces;
    - con spline también en la precipitación: los valores fuera del rango de entrenamiento se extrapolan.
- **hhh4 sin interceptos aleatorios.** Con 2,191 municipios, `ri()` hace que cada iteración invierta matrices densas
  de 2,201 × 2,201 para la varianza: el primer reajuste tardó 106 min y no convergió (con d → ∞). La heterogeneidad
  municipal entra como covariable, el log de la incidencia basal con las semanas de entrenamiento, en las
  componentes endémica y autorregresiva (donde Meyer y Held ponen `ri()`). Así el ajuste converge en 20–130 s y su
  log-verosimilitud en el primer reajuste es mayor que la del modelo con `ri()` sin converger.
- **Simulación de hhh4 vectorizada.** `simulate.hhh4` calcula la suma de vecinos con un producto denso por
  trayectoria (212 s por origen con 1,000 trayectorias); `simular()` usa las mismas componentes ajustadas de
  surveillance y avanza las 1,000 trayectorias juntas (40 s). Con una trayectoria reproduce `simulate.hhh4` número por
  número.
