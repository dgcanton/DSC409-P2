# Bitácora P3 — Artefacto reproducible y defensa científica

Continúa `bitacora.md` de P2. Roles en P3 (semana 3): Investigación — Daniel G. Cantón-Puerto; Ingeniería — Agustín Armando Galindo Ozuna; Validación y auditoría — Eduardo Mendez Villuendas.

## Congelamiento y evaluación

| ID | Fecha (UTC) | Registro | Responsable / rol |
|---|---|---|---|
| F-01 | 19/12/2026 16:44 | `config_v3.json` congelado (SHA-256 `9056f87a…2a795`). `poc_v2.py` idéntico a P2 (`4a744a49…41b089`). | Agustín Armando Galindo Ozuna / Ingeniería |
| F-02 | 19/12/2026 | Protocolo de prueba preregistrado: F1 macro (u = 0.5) primaria; bootstrap pareado 2000; regla confirmada/refutada/inconclusa. | Daniel G. Cantón-Puerto / Investigación |
| T-01 | 19/12/2026 | Umbrales por CV dentro del entrenamiento: C1 0.52, C2 0.51, C3 0.49, C4 0.54. | Eduardo Mendez Villuendas / Validación |
| T-02 | 19/12/2026 | **Primera y única evaluación en prueba** (sello en `prueba_evaluada.lock`). H1 y H1-P2 inconclusas. | Eduardo Mendez Villuendas / Validación |
| L-01 | 19/12/2026 | Análisis de límites ejecutados después de T-02; no modifican decisiones. | Daniel G. Cantón-Puerto / Investigación |
| R-01 | 19/12/2026 | Verificación técnica en entorno limpio (venv nuevo, `requirements.txt` exacto): ver `reproduccion/registro_reproduccion.md`. | Verificación automatizada |
| R-02 | [fecha] | **Auditoría del integrante distinto del autor principal** en su propia máquina. | Eduardo Mendez Villuendas / Validación |

## Desviaciones y observaciones

| ID | Descripción | Tratamiento |
|---|---|---|
| D3-01 | Después de T-02 se cambiaron solo las **etiquetas de texto** «tipo» de `comparaciones_prueba.csv` (p. ej. «primaria (H1 P1)» → «primaria: H1 de P1») en el CSV y en `evaluar_prueba.py`. No cambia ningún número; las huellas excluyen esa columna. | Declarado. |
| D3-02 | El análisis de AUC-ROC con bootstrap y la precisión con capacidad limitada son **post hoc** (no preregistrados). | Se reportan como exploratorios. |
| D3-03 | El orden de F1 se invirtió entre validación y prueba. | Se discute como variabilidad de muestreo (DE bootstrap ≈ 0.020). |
| D3-04 | La exportación PDF del póster de Canva no pudo descargarse desde el entorno de trabajo (red restringida). | Descargar desde Canva: Compartir → Descargar → PDF. |
| D3-05 | Comparaciones exploratorias sin corrección por multiplicidad. | Declarado como amenaza de conclusión estadística. |
