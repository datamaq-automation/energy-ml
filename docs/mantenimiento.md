# Predicción de fallas con AI4I 2020

El [dataset 601 de UCI](https://doi.org/10.24432/C5HS5C) contiene 10.000 registros sintéticos de telemetría industrial y se distribuye bajo [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Desde la raíz del repositorio, descargá el archivo y ejecutá el análisis con el entorno virtual del proyecto.

```bash
curl -fL 'https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip' -o /tmp/ai4i2020.zip
python -m zipfile -e /tmp/ai4i2020.zip datos/mantenimiento
python -m src.infrastructure.cli.analizar_mantenimiento --graficos
```

La opción `--graficos` guarda las curvas de codo y silueta en `datos/mantenimiento/resultados/`, una carpeta ignorada por Git.

## Cómo leer el reporte

- **A. Grupos.** El análisis lleva las cinco medidas numéricas a una escala comparable y crea un indicador para cada categoría de `Type`. La inercia mide cuánto se alejan las filas de sus respectivos centros. El codo es el punto de mayor distancia por debajo de la recta entre los extremos de la curva de inercia. La silueta mide qué tan bien encaja cada fila en su grupo frente a los otros grupos. El reporte describe los grupos de la opción con mayor silueta mediante medias en las unidades originales y proporciones por tipo. La proporción de fallas se calcula después de formar los grupos.
- **B. Predicción de falla.** Se aparta el 20 % de prueba antes de ajustar transformaciones. La precisión indica qué fracción de las alarmas corresponde a fallas. El recall indica qué fracción de las fallas se detecta. F1 combina esas dos medidas. La matriz muestra cuántos casos hay en cada combinación de resultado real y predicción. La línea base siempre responde «sin falla», así que su precisión, recall y F1 se registran como cero.
- **C. Costo.** Una falla omitida cuesta 10 unidades y una falsa alarma cuesta 1. Son valores hipotéticos. Cada modelo entrenado elige su umbral con cinco particiones de validación dentro del 80 %. Cada fila de validación recibe un puntaje de un modelo que entrenó sin ella. Luego se entrena con todo el 80 % y se mide el costo en el 20 % reservado. La línea base tiene una decisión fija y un solo costo. El umbral de 0,5 es una regla por defecto. El umbral de menor costo depende de los puntajes del modelo y de cuántas fallas y falsas alarmas produce cada corte. Puede quedar por encima o por debajo de 0,5.

La tarea B usa la división aleatoria estratificada pedida en el ejercicio. El conjunto es sintético y la prueba mide el rendimiento sobre filas reservadas. Para saber cómo se comportaría con lecturas futuras haría falta una validación temporal.
