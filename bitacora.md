# Bitácora P2 — Laboratorio experimental e innovación

Proyecto: predicción temprana del riesgo de reprobación (datos sintéticos).
Versión de la PoC: 2.0 · Entrada: P1 v1.0 · Fecha de cierre de P2: 19/12/2026

> Completar las columnas «Responsable» y «Rol» con los nombres reales del equipo. Cada integrante debe aparecer en los tres roles (Investigación, Ingeniería, Validación) a lo largo del seminario.

## 1. Retroalimentación incorporada desde P1

| ID | Hallazgo de la revisión de P1 v1.0 | Acción en P2 |
|---|---|---|
| R-01 | Los resultados de P1 provenían de una sola semilla; no se conocía la variabilidad. | Cinco semillas por condición (CP-01). |
| R-02 | El script de P1 v1.0 (`ejemplo1_aprobacion_mlp.py`) imprimía métricas del conjunto de prueba durante el desarrollo. | Se retiró toda evaluación en prueba; el código separa la prueba y la descarta (CP-02). Ver desviación D-01. |
| R-03 | No se controlaba el presupuesto de cómputo al comparar modelos. | Mismo presupuesto de parámetros (769) y de entrenamiento para las redes (CP-03, CP-04). |
| R-04 | P1 sugería ajustar el umbral de decisión en validación. | Se pospone a P3: ajustar y evaluar el umbral con el mismo conjunto de validación daría una estimación optimista (CP-06). |
| R-05 | Faltaba registrar tiempos y entorno. | Se registran tiempo de entrenamiento, épocas, latencia y versiones (`resultados/entorno.json`). |

*Si el docente entregó retroalimentación escrita sobre P1, añadirla aquí como R-06 en adelante.*

## 2. Registro de cambios de protocolo (antes de experimentar)

| ID | Fecha | Cambio | Justificación | Responsable / rol |
|---|---|---|---|---|
| CP-01 | 15/12/2026 | Semillas de modelo: de 1 a 5 (1–5). Datos y particiones siguen con semilla 42. | Medir la variabilidad debida a la inicialización y al orden de los lotes. | [Integrante] / Validación |
| CP-02 | 15/12/2026 | El código v2.0 no evalúa el conjunto de prueba. | Cumplir la regla de no usar la prueba final hasta P3. | [Integrante] / Ingeniería |
| CP-03 | 15/12/2026 | Nuevas condiciones C3 (RBF de centros fijos) y C4 (RBF adaptativa) con 96 centros. | Intervención seleccionada; 96 centros dan 769 parámetros, igual que la MLP. | [Integrante] / Investigación |
| CP-04 | 15/12/2026 | Presupuesto común para C2–C4: Adam, tasa 10⁻³, weight decay 10⁻⁴, lote 64, máximo 200 épocas, paciencia 15; PyTorch con 1 hilo. | Comparación justa y tiempos comparables. | [Integrante] / Ingeniería |
| CP-05 | 15/12/2026 | Se conserva la pregunta de P1. Se añade la sub-hipótesis H1-P2 (RBF frente a MLP). | La pregunta ya habla de «una red no lineal»; la RBF es otra forma de no linealidad. | [Integrante] / Investigación |
| CP-06 | 15/12/2026 | El umbral de decisión se mantiene en 0.5; su ajuste pasa a P3. | Evitar sesgo optimista en validación. | [Integrante] / Validación |
| CP-07 | 15/12/2026 | Métrica de variabilidad: media ± DE entre semillas y diferencia pareada por semilla frente a C2 con IC 95 % (t de Student, n = 5). | Las semillas son el factor aleatorio del experimento. | [Integrante] / Validación |

## 3. Ejecuciones

| ID | Fecha | Descripción | Resultado | Responsable / rol |
|---|---|---|---|---|
| E-01 | 16/12/2026 | Primera corrida completa: 4 condiciones × 5 semillas = 20 entrenamientos. | Sin fallos numéricos. Tiempo total ≈ 82 s en CPU. | [Integrante] / Ingeniería |
| E-02 | 16/12/2026 | Segunda corrida idéntica para comprobar la reproducibilidad. | Todas las métricas de clasificación coinciden exactamente; solo varían los tiempos (±0.3 s por modelo). | [Integrante] / Validación |
| E-03 | 16/12/2026 | Corrección de la figura 2 (la leyenda tapaba las curvas). | Solo cambia la figura; no los resultados. | [Integrante] / Ingeniería |
| E-04 | 17/12/2026 | Ejecución del notebook v2.0 de principio a fin. | Reproduce los mismos CSV y figuras. | [Integrante] / Validación |

## 4. Fallos, desviaciones y observaciones

| ID | Tipo | Descripción | Tratamiento |
|---|---|---|---|
| D-01 | Desviación de P1 | El script de P1 v1.0 calculó métricas de prueba (exactitud 0.76) durante el desarrollo de los ejemplos. Ese valor no se usó para ninguna decisión ni se reporta en P1 ni en P2. | Se declara aquí. La prueba se usará una sola vez en P3. |
| D-02 | Presupuesto agotado | La RBF agotó las 200 épocas sin activar la parada temprana en 9 de 10 corridas (C3: 5/5; C4: 4/5). Su pérdida de validación seguía bajando lentamente. | Se reporta como resultado bajo presupuesto igual. No se amplió el presupuesto para no favorecer a una condición. Queda como prueba pendiente (sección 6 del documento). |
| D-03 | Observación | La regresión logística es determinista: sus 5 «semillas» dan el mismo resultado (DE = 0). | Se conserva en las tablas para completar el diseño; su variabilidad es nula por construcción. |
| D-04 | Observación | En C4, 4 de 5 semillas obtienen el mismo F1 macro (0.7400): k-means converge a centros muy parecidos. | Se interpreta como baja sensibilidad a la inicialización. |
| D-05 | Límite de datos | Solo el 1.1 % de los estudiantes de entrenamiento duerme más de 9 h. Ningún modelo reproduce la caída de P(aprueba) en ese extremo. | Se discute como límite de extrapolación (figura 2). |
