# Repositorio — Preprocesamiento y selección de características: Ventas por sucursal (Rent4you)

Este repositorio contiene el conjunto de datos preprocesado correspondiente al esquema
de ventas (FACT_ALQUILERES) del Data Warehouse diseñado en el Caso de Estudio 2 (Rent4you),
el proceso de limpieza de datos (DE) y el proceso de selección de características mediante
modelos estadísticos (AU), incluyendo scripts y evidencia (capturas) de cada proceso.

## Contenido

### Limpieza de datos (DE)
| Archivo | Descripción |
|---|---|
| `generar_dataset.py` | Script que genera el dataset crudo sintético (con errores típicos de captura) |
| `ventas_sucursal_raw.csv` | Dataset crudo (337 registros), sin procesar |
| `limpieza.py` | Script de limpieza de datos en Python/pandas (7 pasos documentados) |
| `ventas_sucursal_clean.csv` | Dataset preprocesado/limpio (283 registros), listo para análisis |
| `captura_paso1.png` … `captura_paso7.png` | Evidencia paso a paso del proceso de limpieza |

### Selección de características (AU)
| Archivo | Descripción |
|---|---|
| `seleccion_caracteristicas.py` | Script de selección de características mediante modelos estadísticos (Pearson, ANOVA F, información mutua, ANOVA de un factor) |
| `ranking_caracteristicas.csv` | Ranking de relevancia estadística de todas las variables candidatas |
| `ventas_sucursal_features_seleccionadas.csv` | Dataset final con las características seleccionadas + variable objetivo (utilidad) |
| `au_captura_paso1.png` … `au_captura_paso7.png` | Evidencia paso a paso del proceso de selección de características |

## Herramienta utilizada

Python 3, librerías `pandas`, `numpy`, `scipy` y `scikit-learn`.

## Cómo reproducir

```bash
python3 generar_dataset.py               # genera ventas_sucursal_raw.csv
python3 limpieza.py                      # genera ventas_sucursal_clean.csv
python3 seleccion_caracteristicas.py     # genera ranking_caracteristicas.csv y el dataset final
```

## Técnicas de limpieza aplicadas (DE)

1. Eliminación de filas totalmente vacías y de duplicados exactos.
2. Estandarización de texto (espacios, mayúsculas/minúsculas, catálogo maestro de sucursales).
3. Normalización de formatos de fecha heterogéneos a formato ISO (AAAA-MM-DD).
4. Detección y tratamiento de valores atípicos (outliers) mediante rango intercuartílico (IQR).
5. Corrección de valores inválidos (montos y días negativos, gastos inconsistentes).
6. Imputación de valores nulos (mediana por sucursal, valores categóricos "No especificado").
7. Creación de variable derivada (`utilidad`) y de-duplicación final por combinación de campos.

## Técnicas de selección de características aplicadas (AU)

1. Correlación de Pearson entre variables numéricas y la variable objetivo (`utilidad`).
2. Prueba F de ANOVA (`f_regression`) vía `SelectKBest` sobre variables numéricas.
3. Información mutua (`mutual_info_regression`) entre variables numéricas y la variable objetivo.
4. ANOVA de un factor (`one-way`) para evaluar variables categóricas frente a la variable objetivo.
5. Consolidación de resultados en un ranking único y selección con umbral de significancia p < 0.05.

