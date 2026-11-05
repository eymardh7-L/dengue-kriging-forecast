# Robustez de la Parte C con retraso de notificación

Agrega al experimento de robustez (`dengue_bench.experimento_robustez`) el escenario **retraso de
notificación**: en cada fecha de corte, los métodos ven las últimas semanas incompletas, como pasa en
tiempo real, y se evalúan contra los datos consolidados. Los otros cuatro escenarios (base, subregistro
de 30 %, 15 % de municipios sin reportar y clima con ruido) son los de siempre.

## Cómo funciona el retraso

`benchmark_multihorizonte(..., retraso=(p_0, p_1, p_2, ...))`: en el origen `T`, los casos de la semana
`T - j` se adelgazan binomialmente con probabilidad `p_j`, la fracción de los casos de esa semana que ya
estaba notificada `j` semanas después del inicio de síntomas. Con esos casos se recalculan la incidencia
reciente y la memoria de la tendencia dinámica y los residuos que se krigean. La verdad con que se
califica, la calibración del cono y la máscara de municipios activos siguen usando los datos
consolidados. Con `retraso=None` (el valor por defecto) nada cambia.

## La curva de completitud

Se estima con las entregas semanales de datos abiertos de la DGE, que son fotos de lo notificado hasta
cada fecha (`estimar_completitud.py`): para cada entrega y cada semana de inicio de síntomas, cuántos
casos confirmados (`ESTATUS_CASO` = 2) ya aparecían, entre los que aparecen en la entrega final de la
temporada. La semana es la ISO (lunes a domingo), que es la del panel: con ella la entrega final
reproduce el 99 % de las celdas entidad-semana del panel. El rezago se mide desde la fecha de corte de
la base (`FECHA_ACTUALIZACION`, casi siempre un lunes o martes), no desde la publicación del archivo: el
rezago 0 es la semana incompleta del corte y el rezago 1 la última semana completa, que es la semana `T`
del benchmark. Solo entran las entregas al menos 12 semanas anteriores a la
final. Temporadas 2023 y 2025 (9 entregas consistentes); 2024 no se usa porque la última entrega con casos
de 2024 que conoce el panel es la del 19 de diciembre de 2024, todavía incompleta.

```bash
python benchmark/robustez/estimar_completitud.py descargar CARPETA_ZIPS
python benchmark/robustez/estimar_completitud.py validar CARPETA_ZIPS     # codificación y semana epidemiológica contra el panel
python benchmark/robustez/estimar_completitud.py estimar CARPETA_ZIPS
```

Escribe `resultados_robustez/completitud_notificacion.csv` (rezago, completitud), el detalle por entrega
y por entidad. Resultado (2023 y 2025, ponderado por casos): de la última semana completa solo está
notificado el 4.6 % de sus casos confirmados finales; de la anterior, el 52 %; a 3 semanas, el 92 %; a
4, el 98 %; de 5 en adelante, el 99 %. `run_robustez.py` usa los rezagos 1 a 6.

## La corrida

```bash
python benchmark/robustez/run_robustez.py            # 2022-2025, origen cada 4 semanas, h = 1, 4, 8, 12
python benchmark/robustez/run_robustez.py --rapido   # 2024, h = 1 y 4, origen cada 12 semanas
```

Escribe `resultados_robustez/robustez_escenarios.csv` y `robustez_resumen.csv` (WIS relativo a la
persistencia del mismo escenario y cambio porcentual frente al escenario base).
