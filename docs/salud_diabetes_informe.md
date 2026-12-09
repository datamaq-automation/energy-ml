# Informe Técnico y Clínico: Predicción de Riesgo de Diabetes (Pima Indians)

**Issue:** `#6` — `[Salud] Predecir diabetes a partir de mediciones clínicas de rutina`  
**Dataset:** [`datos/salud/pima.csv`](../datos/salud/pima.csv) (*Pima Indians Diabetes Database*, UCI / Kaggle `uciml/pima-indians-diabetes-database`, $N = 768$ registros)  
**Código del dominio y pipeline:** [`src/domain/salud/`](../src/domain/salud/services.py), [`src/infrastructure/sklearn/salud_pipeline.py`](../src/infrastructure/sklearn/salud_pipeline.py), [`src/infrastructure/sklearn/salud_supervisado.py`](../src/infrastructure/sklearn/salud_supervisado.py)  
**CLI reproducible:** `py -m src.infrastructure.cli.analizar_salud`

> **Advertencia clínica y de alcance poblacional:**  
> Este proyecto tiene **fines exclusivamente educativos** y **no constituye un diagnóstico médico** ni debe emplearse para decidir tratamientos, derivaciones o conductas clínicas reales.  
> Además, el conjunto de datos incluye únicamente **768 mujeres de herencia Pima de 21 años o más**; sus patrones y umbrales **no son generalizables** a otras poblaciones, grupos etarios o sexos sin validación clínica externa.

---

## 1. Limpieza sin fuga de datos y tabla de faltantes

El archivo [`datos/salud/pima.csv`](../datos/salud/pima.csv) contiene 768 filas sin fila de encabezado y 9 variables: 8 mediciones clínicas de rutina tomadas antes del diagnóstico y la etiqueta `Outcome` (`1 = diabetes`, `0 = sin diabetes`).

En cinco variables fisiológicas (`Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`), el valor `0` es clínicamente imposible y representa un dato faltante no registrado (`0 → NaN`). En cambio, `0` en `Pregnancies` es un valor válido y se conserva intacto. `Outcome` jamás ingresa como variable predictora (`validate_no_data_leakage`).

### Tabla de faltantes (antes y después de imputar con la mediana)

*(Mediana calculada en la etapa exploratoria no supervisada sobre las 8 variables clínicas, sin incluir `Outcome`.)*

| Variable | ¿0 es faltante? | Faltantes antes | % antes | Faltantes después | % después | Mediana imputada |
|---|---:|---:|---:|---:|---:|---:|
| `Pregnancies` | No (`0` válido) | 0 | 0,00% | 0 | 0,00% | 3,00 |
| `Glucose` | Sí | 5 | 0,65% | 0 | 0,00% | 117,00 |
| `BloodPressure` | Sí | 35 | 4,56% | 0 | 0,00% | 72,00 |
| `SkinThickness` | Sí | 227 | 29,56% | 0 | 0,00% | 29,00 |
| `Insulin` | Sí | 374 | 48,70% | 0 | 0,00% | 125,00 |
| `BMI` | Sí | 11 | 1,43% | 0 | 0,00% | 32,30 |
| `DiabetesPedigreeFunction` | No | 0 | 0,00% | 0 | 0,00% | 0,37 |
| `Age` | No | 0 | 0,00% | 0 | 0,00% | 29,00 |

---

## 2. Tarea A — Aprendizaje no supervisado (`KMeans`, $k = 2..6$, sin `Outcome`)

### 2.1 Justificación del preprocesamiento

1. **Imputación por la mediana (`SimpleImputer(strategy="median")`):** variables como `Insulin` (48,70% faltante) y `SkinThickness` (29,56% faltante) presentan asimetría positiva pronunciada y valores extremos; la mediana evita que los *outliers* distorsionen el valor imputado y conserva las 768 observaciones.
2. **Escalado estándar (`StandardScaler`):** K-means agrupa minimizando distancias euclídeas. Sin estandarizar a media $0$ y desvío $1$, `Insulin` y `Glucose` (rango de cientos) dominarían por completo la métrica frente a `DiabetesPedigreeFunction` (~0,1–2,4) o `Pregnancies`.

### 2.2 Método del codo y coeficiente de silueta ($k = 2..6$, `random_state=42`)

| $k$ | Inercia | Coeficiente de silueta | Observación |
|:---:|---:|---:|---|
| **2** | **4975,02** | **0,1963** | **Silueta máxima; elegido como agrupación principal** |
| 3 | 4335,74 | 0,1950 | Silueta prácticamente empatada; codo visible entre $k=2 \to 4$ |
| 4 | 3912,70 | 0,1898 | Descenso progresivo de cohesión |
| 5 | 3678,67 | 0,1775 | Sobre-fragmentación para $N=768$ |
| 6 | 3474,50 | 0,1682 | Menor separación media entre grupos |

![Gráficos de codo y silueta](../data/output/salud_elbow_silhouette.png)

### 2.3 Perfiles clínicos ($k = 2$) y proporción *post-hoc* de diabetes

Los clusters se construyeron y describieron **sin utilizar `Outcome`**; la tasa de diabetes se calculó únicamente *post-hoc* para interpretar los grupos:

| Cluster | $n$ | Descripción clínica (sin `Outcome`) | Glucosa media | BMI medio | Insulina media | Edad media | Embarazos | Diabetes *post-hoc* |
|:---:|---:|---|---:|---:|---:|---:|---:|---:|
| **0** | 351 | Glucemia más alta, obesidad grado II+ ($\text{BMI} \ge 35$), mayor edad y paridad | 137,91 | 35,32 | 168,49 | 41,12 | 5,78 | **55,56%** |
| **1** | 417 | Glucemia moderada-baja, obesidad límite ($\text{BMI} \approx 30$), adultas jóvenes | 107,97 | 30,04 | 117,25 | 26,61 | 2,22 | **17,51%** |

### 2.4 Comparación exploratoria con $k = 3$ y discusión para tamizaje dirigido

Aunque **$k = 2$** obtiene la silueta máxima (`0,1963`), **$k = 3$** logra casi la misma silueta (`0,1950`) y aporta un matiz clínico interesante al desdoblar el perfil de riesgo en dos subgrupos:
- **Cluster 0 ($n = 248$):** mayor edad (`46,04` años), alta paridad (`7,37` embarazos), glucosa `130,79`, BMI `32,81` → diabetes *post-hoc* **51,61%**.
- **Cluster 2 ($n = 185$):** adultas jóvenes (`29,30` años), pero con obesidad severa (`BMI = 39,15`), hiperinsulinemia (`191,57`) y glucosa `136,64` → diabetes *post-hoc* **51,89%**.
- **Cluster 1 ($n = 335$):** adultas jóvenes (`25,94` años), glucosa `106,62` y BMI moderado (`28,50`) → diabetes *post-hoc* **13,13%**.

**¿Justifica un tamizaje dirigido?**  
Para $k=2$, el Cluster 0 triplica la prevalencia del Cluster 1 (`55,56%` vs. `17,51%`), por lo que resulta útil para **priorizar** agenda o seguimiento preventivo temprano. Sin embargo, los valores bajos de silueta (~0,19) reflejan un continuo metabólico sin fronteras nítidas y una tasa residual de **17,51%** en el grupo de menor riesgo (o **13,13%** en $k=3$): usar el clustering para *excluir* pacientes del tamizaje dejaría sin detectar a demasiadas mujeres con diabetes.

---

## 3. Tarea B — Aprendizaje supervisado sin fuga de datos

### 3.1 Protocolo anti-fuga

1. **Split estratificado previo:** `train_test_split(..., test_size=0.20, stratify=y, random_state=42)` sobre `pima.csv` ya limpiado de ceros (`Train = 614`, `Test = 154`, con `54` positivos en `test`, prevalencia `35,06%`).
2. **Preprocesamiento encapsulado:** `SimpleImputer(strategy="median")` y `StandardScaler` forman parte de un `Pipeline` que ejecuta `.fit()` exclusivamente sobre `train` (y dentro de cada fold de validación cruzada).
3. **Selección de hiperparámetros dentro de `train`:** para `DecisionTreeClassifier`, se evaluó `max_depth` $\in \{3, 4, 5\}$ mediante `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` optimizando `PR-AUC` (*average precision*) sobre `train`; tanto con `Glucose` como sin `Glucose`, CV seleccionó `max_depth = 4`.

### 3.2 Tabla de métricas sobre `test` ($N = 154$, umbral estándar $p = 0,50$, clase `1 = diabetes`)

| Modelo | `Glucose` | `max_depth` | Accuracy | PR-AUC | Precision (1) | Recall (1) | F1 (1) | Matriz `[[TN, FP], [FN, TP]]` |
|---|:---:|:---:|---:|---:|---:|---:|---:|---|
| **Baseline (siempre `0`)** | — | — | 0,6494 | 0,3506 | 0,0000 | 0,0000 | 0,0000 | `[[100, 0], [54, 0]]` |
| **`LogisticRegression` (`balanced`)** | **Sí** | — | 0,7338 | **0,6727** | 0,6032 | **0,7037** | 0,6496 | `[[75, 25], [16, 38]]` |
| **`DecisionTreeClassifier`** | **Sí** | 4 | **0,7857** | 0,6203 | **0,6981** | 0,6852 | **0,6916** | `[[84, 16], [17, 37]]` |
| **`LogisticRegression` (`balanced`)** | No | — | 0,6948 | 0,5423 | 0,5493 | 0,7222 | 0,6240 | `[[68, 32], [15, 39]]` |
| **`DecisionTreeClassifier`** | No | 4 | 0,7338 | 0,6028 | 0,6327 | 0,5741 | 0,6019 | `[[82, 18], [23, 31]]` |

La línea base alcanza **64,94% de accuracy** prediciendo siempre "sin diabetes", pero su **Recall sobre la clase 1 es 0,00%**: deja sin detectar a las 54 pacientes enfermas del conjunto de evaluación.

---

## 4. Tarea C — Costos asimétricos, umbral óptimo $p^*$ y análisis de `Glucose`

### 4.1 Supuestos de costos y selección de $p^*$ sin mirar `test`

En salud preventiva de tamizaje, no detectar un caso positivo (**falso negativo, FN**) conlleva riesgo de progresión sin control ni tratamiento oportuno, mientras que un **falso positivo (FP)** implica derivar a un estudio confirmatorio de rutina (glucemia en ayunas / PTOG) con costo económico y ansiedad acotados. Se evaluaron dos escenarios explícitos:
- **Escenario principal:** $C_{\text{FN}} = 10$, $C_{\text{FP}} = 1$ (un FN pesa 10 veces más que un FP).
- **Escenario comparativo:** $C_{\text{FN}} = 5$, $C_{\text{FP}} = 1$ (asimetría más moderada).

Para no mirar `test`, $p^* \in [0,05; 0,95]$ (paso `0,005`) se eligió minimizando $C_{\text{FN}} \cdot \text{FN} + C_{\text{FP}} \cdot \text{FP}$ sobre probabilidades *out-of-fold* (`StratifiedKFold`, 5 folds) **dentro de `train`**, y luego se evaluó ese umbral fijo **una única vez** en `test`.

### 4.2 Resultados sobre `test` con $p^*$ fijo (clase `1 = diabetes`)

| Modelo | Escenario de costos | $p^*$ (CV train) | Precision (1) | Recall (1) | F1 (1) | Matriz `[[TN, FP], [FN, TP]]` | Costo `test` ($p^*$) | Costo `test` ($p=0,50$) |
|---|---|---:|---:|---:|---:|---|---:|---:|
| Baseline (siempre `0`) | `C_FN=10, C_FP=1` | 0,500 | 0,0000 | 0,0000 | 0,0000 | `[[100, 0], [54, 0]]` | 540,0 | 540,0 |
| Baseline (siempre `0`) | `C_FN=5, C_FP=1` | 0,500 | 0,0000 | 0,0000 | 0,0000 | `[[100, 0], [54, 0]]` | 270,0 | 270,0 |
| **`LogisticRegression` (con `Glucose`)** | **`C_FN=10, C_FP=1`** | **0,175** | **0,4775** | **0,9815** | **0,6424** | **`[[42, 58], [1, 53]]`** | **68,0** | 185,0 |
| **`LogisticRegression` (con `Glucose`)** | **`C_FN=5, C_FP=1`** | **0,190** | **0,5000** | **0,9815** | **0,6625** | **`[[47, 53], [1, 53]]`** | **58,0** | 105,0 |
| `DecisionTree` (con `Glucose`, d=4) | `C_FN=10, C_FP=1` | 0,050 | 0,4237 | 0,9259 | 0,5814 | `[[32, 68], [4, 50]]` | 108,0 | 186,0 |
| `DecisionTree` (con `Glucose`, d=4) | `C_FN=5, C_FP=1` | 0,145 | 0,5625 | 0,8333 | 0,6716 | `[[65, 35], [9, 45]]` | 80,0 | 101,0 |
| `LogisticRegression` (sin `Glucose`) | `C_FN=10, C_FP=1` | 0,180 | 0,4091 | 1,0000 | 0,5806 | `[[22, 78], [0, 54]]` | 78,0 | 182,0 |
| `LogisticRegression` (sin `Glucose`) | `C_FN=5, C_FP=1` | 0,260 | 0,4370 | 0,9630 | 0,6012 | `[[33, 67], [2, 52]]` | 77,0 | 107,0 |
| `DecisionTree` (sin `Glucose`, d=4) | `C_FN=10, C_FP=1` | 0,055 | 0,3557 | 0,9815 | 0,5222 | `[[4, 96], [1, 53]]` | 106,0 | 248,0 |
| `DecisionTree` (sin `Glucose`, d=4) | `C_FN=5, C_FP=1` | 0,125 | 0,4891 | 0,8333 | 0,6164 | `[[53, 47], [9, 45]]` | 92,0 | 133,0 |

### 4.3 Matriz de confusión del mejor modelo (`LogisticRegression` con `Glucose`, `PR-AUC = 0,6727`)

![Matriz de confusión del mejor modelo](../data/output/salud_confusion_matrix.png)

### 4.4 ¿Por qué el umbral óptimo $p^*$ no suele ser $0,50$?

El umbral estándar $0,50$ asume implícitamente costos simétricos ($C_{\text{FN}} = C_{\text{FP}}$). Bajo teoría de decisión bayesiana, si las probabilidades estuvieran calibradas, el punto de indiferencia que minimiza el costo esperado es $p^* \approx \frac{C_{\text{FP}}}{C_{\text{FN}} + C_{\text{FP}}}$ ($\approx 0,091$ para $10:1$ y $\approx 0,167$ para $5:1$; aquí algo desplazado a `0,175` y `0,190` porque `class_weight="balanced"` ya eleva las probabilidades predichas de la clase minoritaria). Al bajar el umbral de `0,50` a `0,175` en `LogisticRegression (con Glucose)`, los falsos negativos caen de **16 a 1** (`Recall` sube de `0,7037` a `0,9815`) y el costo total en `test` cae un **63,2%** (de `185,0` a `68,0`, frente a `540,0` de la línea base). En contraste, `DecisionTreeClassifier(max_depth=4)` produce probabilidades escalonadas por hoja, lo que empuja $p^*$ al extremo `0,050` y termina con mayor costo (`108,0`).

### 4.5 Discusión clínica y metodológica sobre `Glucose`

En *Pima Indians Diabetes Database*, `Glucose` corresponde a la **glucemia plasmática a las 2 horas de una prueba de tolerancia oral a la glucosa (PTOG)**. Desde el punto de vista médico, la PTOG forma parte directa de los criterios diagnósticos de diabetes ($\ge 200\text{ mg/dL}$), por lo que en un entorno de consulta primaria *previa al laboratorio* usarla como predictor introduce **circularidad clínica parcial** (no es estrictamente fuga temporal dentro del protocolo del estudio Pima, porque se midió al ingreso, pero sí mide casi directamente el fenómeno diagnóstico). Al excluir `Glucose`, el `PR-AUC` de `LogisticRegression` cae de **0,6727 a 0,5423**, la precisión con $p^*$ baja de `0,4775` a `0,4091` (pasando de 58 a 78 falsos positivos en `test`) y el costo total sube en ambos escenarios (`68 → 78` en `10:1` y `58 → 77` en `5:1`), mientras el árbol sin `Glucose` bajo `10:1` casi colapsa a derivar al 97% del conjunto (`96/100` FP). Esto demuestra que las variables antropométricas y de antecedentes (`BMI`, `Age`, `Pregnancies`, `DiabetesPedigreeFunction`) conservan señal útil para priorizar tamizaje, aunque con menor poder discriminativo y más falsos positivos cuando falta una medición glucémica.

---

## 5. Conclusiones y limitaciones

- **Mejor modelo:** `LogisticRegression (class_weight="balanced")` con todas las variables clínicas (`PR-AUC = 0,6727`, costo en `test = 68,0` bajo $C_{\text{FN}}=10, C_{\text{FP}}=1$ con $p^*=0,175$, detectando 53 de 54 casos positivos).
- **Limitaciones principales:** (1) alto porcentaje de faltantes originales en `Insulin` (48,70%) y `SkinThickness` (29,56%) imputados por mediana univariada; (2) tamaño muestral reducido ($N=768$, `test=154`); (3) cohorte restringida a mujeres Pima $\ge 21$ años; y (4) este modelo es únicamente un ejercicio académico de priorización de riesgo y **no diagnostica diabetes**.
