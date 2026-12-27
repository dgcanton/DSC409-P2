# P2 · PoC v2.0 — Predicción temprana del riesgo de reprobación (RBF frente a MLP)

> La entrega **P3** (artefacto v3.0, prueba reservada, artículo y presentación) está en la carpeta `P3/`.

Laboratorio experimental de DSC409 a partir de P1 v1.0. **Todos los datos son sintéticos**; no hay datos personales.

## Contenido

| Ruta | Qué es |
|---|---|
| `PoC_v2_aprobacion_RBF.ipynb` | Notebook v2.0 ejecutado de principio a fin |
| `codigo/poc_v2.py` | Datos, particiones, modelos (LR, MLP, RBF fija, RBF adaptativa), entrenamiento y métricas |
| `codigo/run_experimentos.py` | Ejecuta 4 condiciones × 5 semillas y escribe los CSV y las figuras |
| `resultados/resultados_validacion.csv` | Una fila por condición y semilla (métricas, épocas, tiempos, parámetros) |
| `resultados/resumen_validacion.csv` | Media, DE, mínimo y máximo por condición |
| `resultados/diferencias_pareadas.csv` | Diferencias por semilla frente a la MLP, con IC 95 % |
| `resultados/curvas_validacion.csv`, `curva_sueno.csv` | Datos de las figuras 2 y 3 |
| `resultados/entorno.json` | Versiones, semillas, presupuesto y tiempo total |
| `figuras/` | Figuras del documento |
| `matriz/matriz_RNA.xlsx` (y `.csv`) | Matriz comparativa de 9 paradigmas y criterios de selección |
| `bitacora.md` | Retroalimentación, cambios de protocolo, ejecuciones y desviaciones |

## Reproducir

```bash
pip install -r requirements.txt
python codigo/run_experimentos.py          # ~1–2 min en CPU, sin GPU
# o bien: abrir y ejecutar PoC_v2_aprobacion_RBF.ipynb
```

* Datos y particiones: semilla 42 (iguales a P1). Semillas de modelo: 1–5.
* Las métricas de clasificación se reproducen exactamente; los tiempos varían según la máquina.
* **El conjunto de prueba no se evalúa en P2**: `poc_v2.particionar()` lo separa y lo descarta. Se usará una sola vez en P3.

## Condiciones

| ID | Modelo | Parámetros entrenables |
|---|---|---|
| C1 | Regresión logística | 7 |
| C2 | MLP 6–32–16–1 (P1) | 769 |
| C3 | RBF con 96 centros fijos (k-means) | 97 |
| C4 | RBF adaptativa con 96 centros | 769 |

Presupuesto de las redes: Adam (tasa 10⁻³, weight decay 10⁻⁴), lote 64, máximo 200 épocas, paciencia 15, umbral 0.5, PyTorch con 1 hilo.

## Resultados de validación (media ± DE, 5 semillas)

| Condición | F1 macro | AUC-ROC | PR-AUC «reprueba» | Épocas |
|---|---|---|---|---|
| C1 Regresión logística | 0.753 ± 0.000 | 0.817 | 0.808 | 6 iteraciones |
| C2 MLP | 0.745 ± 0.006 | 0.832 | 0.830 | 60 |
| C3 RBF fija | 0.739 ± 0.003 | 0.819 | 0.805 | 200 (tope) |
| C4 RBF adaptativa | 0.741 ± 0.002 | 0.827 | 0.819 | 199 |

## Autoría y uso de IA

El código, la documentación y los borradores se elaboraron con apoyo de IA generativa (Claude, de Anthropic) y fueron revisados, ejecutados y validados por el equipo. Licencia de datos y código: CC BY 4.0.
