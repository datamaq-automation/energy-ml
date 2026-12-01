# Conclusión: a quién llamar en la campaña de depósito a plazo

> **Issue [#3](https://github.com/datamaq-automation/energy-ml/issues/3)** · Tareas A, B y C ·
> Reproducir todo con: `python -m src.infrastructure.cli.analizar_marketing`
> (lee `datos/marketing/bank-full.csv` o el zip de UCI; si no está, lo descarga).
> Dataset: Bank Marketing, UCI #222, licencia CC BY 4.0.

**Supuestos económicos.** Cada llamada cuesta C = 5 u.m., se acepte o no, y cada aceptación deja B = 60 u.m. Son supuestos de clase, no datos del banco. Para medir el riesgo de que estén mal, repetimos la simulación con B = 30 y B = 120. Todos los resultados son sobre el conjunto de test: 9.043 clientes y 1.058 aceptaciones, una tasa base de 11,7 %.

## Qué modelo usar

La línea base ("nadie acepta") tiene 88 % de accuracy pero encuentra 0 aceptaciones. Por eso la accuracy no sirve para elegir.

La **regresión logística** (`class_weight="balanced"`) es el mejor modelo para ordenar clientes. Su PR-AUC es 0,41 contra 0,12 de la línea base y 0,35 del árbol (profundidad 6, elegida por validación cruzada). Con umbral 0,5 detecta el 63 % de las aceptaciones (recall). El árbol tiene mejor F1 (0,42 contra 0,38) pero ordena peor. Por eso, para decidir a quién llamar, miramos PR-AUC y beneficio, no F1.

Las probabilidades de la logística están **infladas** por el balanceo de clases: cuando dice 0,6, la tasa real es cerca de 0,18. Recalibrarla con `CalibratedClassifierCV` baja el Brier de 0,18 a 0,085 sin cambiar el orden de los clientes. Hay que usar la versión calibrada si se quiere decidir por umbral ("llamar si p × B > C", es decir, p > 0,083).

## A quién llamar

| Estrategia (B = 60) | Llamadas | Aceptaciones | % del total | Beneficio |
|---|---:|---:|---:|---:|
| Llamar al 20 % con mayor probabilidad | 1.809 | 596 | 56 % | 26.715 |
| **Llamar al 40 % con mayor probabilidad** | **3.618** | **779** | **74 %** | **28.650** |
| Llamar a todos | 9.043 | 1.058 | 100 % | 18.265 |
| Llamar al 40 % al azar | 3.618 | 422 | 40 % | 7.230 |

**Recomendación:** llamar al 40 % de clientes con mayor probabilidad. Ese porcentaje se eligió con predicciones fuera de muestra sobre train, no mirando test. Frente a llamar a todos, se ahorran 5.425 llamadas (27.125 u.m.) y se pierden 279 aceptaciones, el 26 % del total (16.740 u.m.). El resultado neto es +10.385 u.m. Frente a llamar a la misma cantidad de gente al azar, el modelo consigue 357 aceptaciones más.

**A quién no llamar:** al 60 % con menor probabilidad. Ahí todavía hay 279 personas que habrían aceptado, pero para encontrarlas habría que hacer 5.146 llamadas sin éxito.

## Riesgos de cada decisión

- **Costo de llamar a quien no acepta.** Incluso en el 40 % elegido, 2.839 de cada 3.618 llamadas (78 %) terminan en "no". Eso son 14.195 u.m. y clientes molestos. La campaña sigue siendo rentable porque cada aceptación compensa doce llamadas fallidas.
- **Sensibilidad al beneficio supuesto.** Si B = 30, conviene llamar solo al 15 %. Llamar a todos daría pérdida (−13.500). Si B = 120, conviene llamar al 80 %. Antes de ejecutar la campaña hay que validar B con finanzas.
- **La curva es plana entre 30 % y 50 %** (28.600 a 28.700 u.m.). Elegir cualquier punto de ese tramo cuesta casi lo mismo. Conviene decidir por capacidad del call center.
- **Dependencia del mes y de la campaña anterior.** Las variables que más pesan son "éxito en la campaña anterior" y el mes de contacto. El mes puede reflejar cómo se hizo la campaña histórica y no tanto el interés del cliente. Si la próxima campaña se hace en otros meses, el modelo puede rendir peor.
- **Variables excluidas.** Se usaron solo las variables permitidas por el issue. `duration` quedó fuera porque es fuga de datos. `default` y `previous` también quedaron fuera porque no están en la lista.

## Segmentos para el mensaje

K-means con edad, saldo, empleo y educación dio k = 3 (silueta 0,24, una separación débil):

| Segmento | Perfil | Tamaño | Tasa de aceptación (IC 95 %) |
|---|---|---:|---|
| 0 | Jóvenes (mediana 34 años), saldo bajo, educación secundaria | 27.104 (60 %) | 11,6 % (11,2 a 12,0) |
| 1 | Saldo alto (mediana 10.861), gerentes y profesionales con educación terciaria | 1.397 (3 %) | **14,7 % (13,0 a 16,7)** |
| 2 | Mayores (mediana 51 años), saldo bajo, educación secundaria | 16.710 (37 %) | 11,6 % (11,1 a 12,1) |

Solo el segmento 1 acepta claramente más que el promedio, porque su intervalo no incluye el 11,7 %. Es chico, pero merece un mensaje propio orientado a rentabilidad e inversión. Los segmentos 0 y 2 no se diferencian en aceptación, así que sirven para adaptar el tono del mensaje, no para decidir a quién llamar. Esa decisión la toma el modelo.

## Gráficos

![Aceptaciones acumuladas y beneficio por % llamado](imagenes/campana_aceptaciones_beneficio.png)

| Codo y silueta | Matriz de confusión | Calibración |
|---|---|---|
| ![](imagenes/kmeans_codo_silueta.png) | ![](imagenes/matriz_confusion.png) | ![](imagenes/calibracion.png) |
