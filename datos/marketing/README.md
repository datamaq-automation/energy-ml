# Caso de Estudio: Marketing Bancario (Issue #3)

## Pregunta de negocio
Un banco realiza campañas telefónicas para ofrecer un producto de depósito a plazo. Llamar a todos los clientes tiene un costo operativo alto y genera rechazo en quienes no tienen interés.

- **Objetivo:** Identificar qué clientes tienen mayor probabilidad de suscribir el depósito a plazo (`y = yes`) y agruparlos por perfil para diseñar mensajes de campaña diferenciados.
- **Métrica de negocio:** Tasa de aceptación por segmento y cantidad de aceptaciones capturadas al contactar solo al 20 %, 40 % y 100 % de los clientes ordenados por probabilidad predicha.

## Fuente y licencia de los datos
- **Dataset:** Bank Marketing (UCI Machine Learning Repository, Dataset ID: 222).
- **Autores:** Sérgio Moro, Paulo Cortez y Paulo Rita (2014). A Data-Driven Approach to Predict the Success of Bank Telemarketing. Decision Support Systems, Elsevier, 62:22-31.
- **DOI:** 10.24432/C5K306
- **URL oficial:** https://archive.ics.uci.edu/dataset/222/bank+marketing
- **Licencia:** Creative Commons Attribution 4.0 International (CC BY 4.0), que permite uso, adaptación y distribución con atribución correspondiente.

## Archivo local esperado
- **Ruta local:** `datos/marketing/bank-full.csv` (separador `;`, 45.211 registros, 16 variables de entrada + variable objetivo `y`).
- **Política de versionado:** El archivo CSV crudo no se versiona en Git; se descarga/regenera localmente mediante el script del proyecto en `src/`.

## Variables y control de fuga de datos (data leakage)
- **Variable objetivo (target):** `y` (`yes` / `no`).
- **Variables prohibidas como entrada:**
  - `duration`: duración de la última llamada en segundos. Solo se conoce una vez terminada la llamada, por lo que introduce fuga del futuro y no existe al momento de decidir a quién llamar.
  - `y`: etiqueta objetivo.
- **Variables permitidas:**
  - Perfil del cliente: `age`, `job`, `marital`, `education`, `default`, `balance`, `housing`, `loan`.
  - Contexto de campaña conocido antes de llamar: `contact`, `day`, `month`, `campaign`, `pdays`, `previous`, `poutcome`.

> **Nota:** Para la Tarea A (segmentación no supervisada) se utilizan únicamente variables de perfil: `age`, `balance`, `job` y `education`.
