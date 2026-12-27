# Guion de defensa P3 — 20 minutos (15 de presentación y demostración + 5 de preguntas)

**Integrantes:** Agustín Armando Galindo Ozuna (A), Daniel G. Cantón-Puerto (D), Eduardo Mendez Villuendas (E) · **Entrega:** 28 de diciembre de 2026
**Material:** póster en Canva, notebook `Artefacto_v3_aprobacion.ipynb` ya ejecutado y terminal abierta en la carpeta del artefacto.

> Ajusten qué integrante presenta cada bloque. La rúbrica pide que **los tres** respondan sobre fundamentos, método, resultados y limitaciones; cada uno debe poder explicar cualquier cifra del póster.

## Presentación (15 min)

| Min. | Quién | Bloque | Mensaje clave (una frase) |
|---|---|---|---|
| 0:00–1:30 | A | Problema y pregunta | La reprobación se detecta tarde; queremos saber si una red ordena mejor el riesgo que un modelo lineal. |
| 1:30–3:30 | D | Fundamentos | La MLP usa unidades globales (semiplanos) y la RBF, unidades locales (gaussianas); ambas son aproximadores universales, pero eso no garantiza que rindan mejor. |
| 3:30–6:00 | E | Método | Datos sintéticos con una función conocida y techo de Bayes; presupuesto igual (769 parámetros); 5 semillas; configuración congelada por hash; prueba usada una sola vez. |
| 6:00–9:00 | A | Resultados | En F1, la MLP gana en 5 de 5 semillas, pero el IC incluye el cero: la hipótesis queda inconclusa. En AUC la ventaja es clara (+0.032). La RBF empata con la MLP. |
| 9:00–11:00 | D | Límites | La ventaja viene del sueño (ablación); el 85 % de los errores son irreducibles; con ruido de 1 DE la ventaja desaparece. |
| 11:00–13:30 | E | **Demostración** | Ver la sección siguiente. |
| 13:30–15:00 | A | Contribución y trabajo futuro | Lo que aporta el estudio es metodológico. La recomendación práctica es ordenar a los estudiantes por riesgo según la capacidad de tutorías, sin un umbral fijo. Siguiente paso: secuencias semanales y datos reales con aprobación ética. |

## Demostración (2.5 min)

```bash
# 1. Estudiante con riesgo evidente: todos los modelos coinciden
python codigo/demo_prediccion.py --sueno 5 --asistencia 65 --tareas 50
# 2. Fallo del modelo: 9.9 h de sueño, una zona sin datos (extrapolación)
python codigo/demo_prediccion.py --fallo modelo
# 3. Fallo irreducible: perfil excelente que reprobó
python codigo/demo_prediccion.py --fallo irreducible
# 4. (Opcional) Huella de reproducibilidad
python codigo/huella.py
```

Qué decir: «La probabilidad verdadera solo la conocemos porque los datos son sintéticos; nos permite separar los errores del modelo de los errores que ningún modelo podría evitar».

## Preguntas probables y respuestas cortas

**Fundamentos**
1. *¿Por qué RBF y no LVQ o SOM?* Necesitábamos un modelo supervisado que entregara una probabilidad y que fuera comparable con la MLP con el mismo presupuesto. LVQ y SOM no dan P(aprueba).
2. *¿Qué significa «unidades locales»?* Cada gaussiana responde solo cerca de su centro; lejos de los centros la salida tiende al sesgo. Por eso extrapola con más prudencia (caso de 9.9 h de sueño).
3. *Si la MLP es un aproximador universal, ¿por qué no alcanza el techo de Bayes?* La aproximación universal garantiza que la función puede representarse, no que se aprenda con 2 100 datos ruidosos; además, el 21 % de los casos es ruido irreducible.

**Método**
4. *¿Cómo garantizan que no miraron la prueba?* Con el congelamiento por hash, el script que se niega a correr si algo cambió, el archivo `.lock` con la fecha de la primera evaluación y umbrales elegidos con CV dentro del entrenamiento.
5. *¿Por qué datos sintéticos?* Para conocer la verdad y calcular el techo de Bayes, y para no usar datos personales. El costo es la validez externa.
6. *¿Por qué 5 semillas?* Para medir la variabilidad de la inicialización. Resultó menor que la variabilidad del muestreo de la prueba.

**Resultados**
7. *¿Por qué se invirtió el orden entre validación y prueba?* Porque con 450 casos el F1 con umbral fijo tiene una DE de muestreo de ≈0.02, mayor que las diferencias entre modelos.
8. *Entonces, ¿la red sirve o no?* Ordena mejor por riesgo (AUC +0.032, con IC que excluye el cero), pero ese análisis fue post hoc. En F1, la métrica preregistrada, el resultado es inconcluso.
9. *¿Cuál es el impacto práctico?* Con capacidad para el 20 %, la MLP identifica unos 2 estudiantes en riesgo más que la regresión logística por cada 90 atendidos.

**Limitaciones**
10. *¿Qué no se puede concluir?* Que la MLP clasifique mejor en F1, que la RBF sea mejor o peor que la MLP, y cualquier conclusión sobre estudiantes reales.
11. *¿Qué pasaría con datos reales?* Ruido y sesgo en variables autorreportadas: con ruido de 1 DE la ventaja se pierde. Habría que validar con aprobación ética y analizar equidad.
12. *¿Cómo usaron la IA generativa?* Para código, análisis y borradores. Lo declaramos, verificamos cifras y referencias, y un integrante distinto auditó la reproducción.

## Lista de verificación previa
- [ ] Notebook ejecutado y figuras visibles por si falla la terminal.
- [ ] Enlace del póster de Canva con permiso de visualización.
- [ ] Repositorio: https://github.com/dgcanton/DSC409-P2/tree/entrega-p2/P3
- [ ] Registro de reproducción firmado por el auditor (anexo B del artículo).
- [ ] Ensayo y foro individuales entregados por separado.
