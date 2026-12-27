# Guion del video P3 (4 minutos)

Presentación: `DSC409_P3_presentacion_video.pptx` (la narración también está en las notas del orador).
Integrantes: Agustín Armando Galindo Ozuna, Daniel G. Cantón-Puerto, Eduardo Mendez Villuendas · Entrega: 28 de diciembre de 2026.

## Diapositiva 1 · Portada 0:00–0:15 · Agustín

Hola. Somos Agustín Galindo, Daniel Cantón y Eduardo Mendez, del Doctorado en Sistemas Computacionales de la Universidad del Sur. Les presentamos nuestro proyecto final del Seminario de Redes Neuronales: alerta temprana de reprobación con redes neuronales.

## Diapositiva 2 · Problema y pregunta 0:15–0:50 · Agustín

La reprobación suele detectarse cuando ya es tarde para intervenir. Durante el curso existen indicadores que la anticipan, como la asistencia, las tareas o el promedio previo, pero su relación con el resultado no es lineal: dormir muy poco o demasiado, por ejemplo, se asocia con un peor desempeño. Nuestra pregunta fue si una red neuronal predice la aprobación mejor que una regresión logística, y si las unidades locales de una red RBF superan a las unidades globales de un perceptrón multicapa.

## Diapositiva 3 · Método 0:50–1:30 · Daniel

Para responder con rigor usamos tres mil estudiantes sintéticos, generados con una función conocida. Eso nos da algo que con datos reales no existe: el techo de Bayes, es decir, el mejor desempeño posible. Comparamos cuatro modelos: una regresión logística, un perceptrón multicapa y dos redes RBF, todas las redes con exactamente setecientos sesenta y nueve parámetros. Entrenamos con cinco semillas y, antes de abrir la prueba, congelamos la configuración con un hash. La prueba, de cuatrocientos cincuenta casos, se usó una sola vez.

## Diapositiva 4 · Resultados en prueba 1:30–2:15 · Daniel

Estos son los resultados en la prueba reservada. Las tres redes superan a la regresión logística: el perceptrón multicapa alcanza un F1 macro de 0.760, frente a 0.742, y un AUC de 0.864, frente a 0.832. Las dos redes RBF quedan prácticamente empatadas con el perceptrón. Todas las redes se quedan a unas dos centésimas del techo de Bayes, que es 0.787 en F1: recuperan casi toda la señal que permiten los datos. Un detalle importante: el orden de los modelos cambió respecto de la validación, lo que ya anticipa que las diferencias son pequeñas.

## Diapositiva 5 · Hipótesis 2:15–2:50 · Eduardo

¿Se confirman las hipótesis? Aplicamos la regla que fijamos de antemano: un intervalo de confianza al noventa y cinco por ciento por bootstrap. El perceptrón gana a la regresión logística en las cinco semillas, con 1.8 puntos más de F1, pero el intervalo va de menos 0.005 a más 0.041 e incluye el cero. Por eso la hipótesis principal queda inconclusa, igual que la comparación de la RBF contra el perceptrón. Donde sí hay una ventaja clara es en ordenar a los estudiantes por riesgo: 3.2 puntos más de AUC, aunque ese análisis fue posterior.

## Diapositiva 6 · Límites 2:50–3:25 · Eduardo

También analizamos los límites. El ochenta y cinco por ciento de los errores del perceptrón coinciden con errores del clasificador de Bayes: son ruido que ningún modelo puede evitar. Si quitamos la variable sueño, la ventaja de la red casi desaparece, así que la no linealidad está ahí. Y si añadimos ruido a las variables autorreportadas, todos los modelos convergen. Por eso no podemos generalizar estos resultados a estudiantes reales.

## Diapositiva 7 · Contribución y cierre 3:25–4:00 · Los tres

Agustín: Nuestra contribución es un protocolo reproducible y auditado, con presupuesto igualado y una prueba de un solo uso.

Daniel: Para una coordinación académica, la recomendación es usar la probabilidad para ordenar a los estudiantes según la capacidad de tutoría: con capacidad para el veinte por ciento, el perceptrón detecta unos dos estudiantes en riesgo más por cada noventa atendidos.

Eduardo: Como trabajo futuro proponemos secuencias semanales con redes recurrentes y una validación con datos reales bajo aprobación ética. El código y los datos están en nuestro repositorio. Gracias.

## Grabación

1. PowerPoint → Grabar → Grabar presentación; cada integrante graba sus diapositivas.
2. Ensayen con cronómetro; si una parte se pasa más de 5 s, recorten frases.
3. Archivo → Exportar → Crear un video (1080p); duración objetivo 3:50–4:00.