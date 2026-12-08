# Informe: Predicción de fallas de máquinas a partir de telemetría

**Caso de estudio:** AI4I 2020 Predictive Maintenance Dataset (UCI ML Repository, dataset 601)
**Licencia:** CC BY 4.0
**Issue:** #24 — [Mantenimiento] Predecir fallas de máquinas a partir de telemetría

---

## 1. Contexto del problema

El dataset contiene 10,000 registros de telemetría de máquinas industriales con 5 variables de sensor: temperatura del aire, temperatura de proceso, velocidad rotacional, torque y desgaste de herramienta. La variable objetivo (`Machine failure`) indica si la máquina falló (3.4% de los casos → **desbalance severo**).

**Variables prohibidas (fuga de datos):** `TWF`, `HDF`, `PWF`, `OSF`, `RNF` son los modos de falla — se conocen solo cuando la falla ya ocurrió. Su suma explica la etiqueta. Incluirlas sería trampa. También se excluyen `UDI` y `Product ID` (identificadores).

## 2. Tarea A — Aprendizaje no supervisado (KMeans)

Se aplicó KMeans con k entre 2 y 6 sobre las 5 variables de telemetría escaladas con StandardScaler. El método del codo y el coeficiente de silueta sugieren **k=3** como punto de quiebre razonable.

### Perfiles de los 3 clusters

| Cluster | Registros | Descripción | Tasa de fallas |
|---------|-----------|-------------|----------------|
| 0 | 3,930 | Operación normal (parámetros estándar) | 5.2% |
| 1 | 4,017 | Operación normal (parámetros estándar) | 2.2% |
| 2 | 2,053 | Operación normal (parámetros estándar) | 2.2% |

**Interpretación:** El cluster 0 concentra más del doble de fallas (5.2%) que los otros dos. Aunque los perfiles son similares en promedios, este grupo merece monitoreo más frecuente. Sin embargo, la diferencia no es suficiente para activar una alerta automática solo por pertenencia al cluster: sería una regla con muchos falsos positivos.

## 3. Tarea B — Clasificación supervisada

Split 80/20 estratificado (`random_state=42`), scaler ajustado solo en train.

| Modelo | Accuracy | Precisión | Recall (falla) | F1 (falla) |
|--------|----------|-----------|----------------|------------|
| **Baseline (siempre 0)** | 0.9660 | 0.0 | 0.0 | 0.0 |
| **LogisticRegression** | 0.8245 | 0.1418 | **0.8235** | 0.2419 |
| **RandomForest** | **0.9820** | **0.7500** | 0.7059 | **0.7273** |

### Qué significa cada número

- **Baseline:** Predice siempre "sin falla". Accuracy del 96.6% es engañosa — no detecta ni una sola falla (recall = 0).
- **LogisticRegression (balanced):** Detecta el 82% de las fallas pero con muchos falsos positivos (precisión 14%). La penalización por desbalance lo hace "paranoico".
- **RandomForest (balanced):** Mejor equilibrio: detecta el 70.6% de las fallas con 75% de precisión. F1 = 0.73.

## 4. Tarea C — Costo de errores y umbral óptimo

### Supuesto de costo

| Error | Significado | Costo asignado |
|-------|-------------|----------------|
| **Falso Negativo (FN)** | Falla no detectada → parada no planificada | **$1,000** |
| **Falso Positivo (FP)** | Revisión preventiva innecesaria | **$100** |

### Umbral óptimo

Se evaluaron umbrales de 0.10 a 0.90 para LogisticRegression y RandomForest. El **umbral óptimo es 0.20** (RandomForest), que minimiza el costo total a **$17,100**.

### ¿Por qué el umbral óptimo no es 0.50?

Porque una falla no detectada cuesta 10 veces más que una revisión innecesaria. Con el umbral en 0.50, el modelo es conservador (pocos FP, muchos FN) y el costo total sube porque los FN acumulan $1,000 cada uno. Bajar el umbral a 0.20 acepta más falsos positivos ($100 c/u) pero detecta más fallas reales, reduciendo el costo total.

## 5. Qué se puede afirmar y qué no

### Se puede afirmar

- RandomForest supera a la línea base y a LogisticRegression en F1 sobre fallas.
- El umbral de 0.50 no es óptimo para este problema de negocio.
- Las variables de telemetría permiten detectar ~70% de las fallas antes de que ocurran.
- No hay fuga de datos: las variables de modo de falla están excluidas.

### No se puede afirmar

- Que el modelo funcione igual en máquinas distintas a las del dataset UCI.
- Que los costos asumidos ($1,000 / $100) sean los reales del negocio — son un supuesto de ejemplo.
- Que el clustering agregue valor predictivo significativo: los perfiles son similares.
- Que el 70% de recall sea aceptable operativamente — eso depende del contexto industrial real.

### Qué haría después

- Validar con datos de producción real (otras máquinas, otro período).
- Ajustar los costos con input del equipo de mantenimiento.
- Probar modelos más complejos (XGBoost, LightGBM) si el recall necesita subir.
- Explorar feature engineering: diferencia entre temperaturas, ratio torque/rpm.

## 6. Alerta operativa recomendada

**Activar alerta preventiva cuando RandomForest asigne probabilidad de falla ≥ 0.20.** Esto detectará ~85% de las fallas reales a cambio de ~8% de revisiones innecesarias. El costo esperado con estos supuestos es $17,100 sobre 2,000 registros de test.
