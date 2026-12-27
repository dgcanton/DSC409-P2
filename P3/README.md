# Artefacto v3.0 — P3. Alerta temprana de reprobación: RBF frente a MLP (datos sintéticos)

Seminario de Redes Neuronales DSC409 · Doctorado en Sistemas Computacionales · Universidad del Sur.
Continuación de P1 v1.0 (pregunta, datos y línea base) y P2 v2.0 (PoC RBF). **Todos los datos son sintéticos**; no hay datos personales.

## Reproducir desde cero (entorno limpio)

```bash
python3.13 -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt                          # versiones exactas; solo CPU
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=1800 \
        --output Artefacto_v3_reproducido.ipynb Artefacto_v3_aprobacion.ipynb
python codigo/huella.py                                  # debe decir COINCIDE en los 3 archivos
```

Tiempo aproximado: 10–15 min en una CPU de 2 núcleos. Las métricas se reproducen exactamente; los tiempos de ejecución dependen de la máquina.

## Orden de los scripts (lo que ejecuta el notebook)

| Paso | Script | Qué hace |
|---|---|---|
| 01 | `codigo/congelar_config.py` | Crea `config_v3.json` y su hash (**ya ejecutado**; no lo repitan) |
| — | `codigo/run_experimentos.py` | Re-ejecuta la validación de P2 (4 condiciones × 5 semillas) |
| 02 | `codigo/evaluar_prueba.py` | Verifica el congelamiento, elige umbrales por CV en entrenamiento, entrena modelos finales y evalúa la prueba |
| 03 | `codigo/limites.py` | Curva de aprendizaje, ablación del sueño, presupuesto RBF, perturbación, cómputo y AUC bootstrap |
| — | `codigo/capacidad_tutorias.py` | Precisión con capacidad de tutoría limitada (post hoc) |
| — | `codigo/figuras_p3.py` | Figuras del artículo |
| 04 | `codigo/huella.py` | Huella de reproducibilidad frente a `reproduccion/referencia_huellas.json` |
| 06 | `codigo/demo_prediccion.py` | Demostración de la defensa |

## Carpetas

* `config_v3.json`, `registro_congelamiento.txt`, `prueba_evaluada.lock`: congelamiento y sello de la primera evaluación en prueba.
* `resultados/`: CSV de validación, prueba, comparaciones, fallos, límites, cómputo y capacidad.
* `modelos/`: 20 modelos congelados (4 condiciones × 5 semillas).
* `figuras/`: figuras de P2 y P3.
* `reproduccion/`: referencia de huellas, `pip freeze` del entorno limpio y registro de reproducción.
* `documento/`: fuente LaTeX del artículo.
* `presentacion/`: presentación de PowerPoint y guion del video de 4 minutos.

## Resultado en una línea

En la prueba reservada, la MLP supera a la regresión logística en F1 macro en 5 de 5 semillas (+0.018), pero el IC 95 % incluye el cero (**H1 inconclusa**); la RBF adaptativa empata con la MLP (**H1-P2 inconclusa**). La ventaja de las redes aparece en el ordenamiento por riesgo (AUC +0.032, post hoc) y proviene del efecto no lineal del sueño.

## Autoría y uso de IA

Código, análisis y borradores elaborados con apoyo de IA generativa (Claude, de Anthropic); el equipo revisó, ejecutó y verificó todo. Licencia: CC BY 4.0.
