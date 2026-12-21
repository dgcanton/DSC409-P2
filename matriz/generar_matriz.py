"""Genera la matriz comparativa de paradigmas de RNA (CSV y XLSX)."""
import pandas as pd
cols = ["Paradigma", "Principio", "Aprendizaje", "Aplicación típica", "Ventaja", "Restricción", "Vínculo con el reto", "Decisión P2"]
M = [
 ["Perceptrón / MLP", "Unidades con suma ponderada y activación no lineal, organizadas en capas sin ciclos.",
  "Supervisado; retropropagación del error y descenso de gradiente.", "Clasificación y regresión con datos tabulares.",
  "Aproximador universal; inferencia rápida; amplio soporte en PyTorch.", "Muchos hiperparámetros; poca interpretabilidad; sensible a la escala de las entradas.",
  "Es el modelo de P1 (C2): estima P(aprueba) a partir de los 6 indicadores.", "Se conserva como referencia neuronal (C2)."],
 ["Recurrente (RNN, LSTM, GRU)", "Estado oculto que se realimenta y resume la historia de una secuencia.",
  "Supervisado; retropropagación a través del tiempo (BPTT).", "Series temporales, texto, actividad semanal en una plataforma educativa.",
  "Modela dependencias temporales y secuencias de longitud variable.", "Gradientes que se desvanecen o explotan; entrenamiento secuencial más lento.",
  "Bajo con el vector estático actual; alto si se registraran los indicadores semana a semana.", "No se implementa; se analiza en el ensayo individual."],
 ["Hopfield", "Red recurrente totalmente conectada con pesos simétricos; su dinámica desciende una función de energía hasta un atractor.",
  "Regla de Hebb (no supervisado, en una pasada).", "Memoria asociativa; recuperación de patrones con ruido; optimización combinatoria.",
  "Recupera patrones completos a partir de entradas parciales.", "Capacidad limitada (≈0.14N patrones en la versión clásica); estados espurios; no es un clasificador discriminativo.",
  "Bajo: podría completar perfiles con datos faltantes, pero no estima riesgo.", "Descartado."],
 ["Kohonen (SOM)", "Mapa de neuronas con topología; la neurona ganadora y sus vecinas se acercan a cada entrada.",
  "No supervisado competitivo.", "Agrupamiento y visualización de perfiles.", "Preserva la topología; mapas interpretables.",
  "No produce probabilidades de clase; hay que elegir el tamaño del mapa y el esquema de vecindad.",
  "Medio: segmentar perfiles de estudiantes para diseñar tutorías.", "Descartado para P2 (uso exploratorio futuro)."],
 ["Boltzmann (RBM)", "Red estocástica de unidades binarias definida por una función de energía y la distribución de Boltzmann.",
  "No supervisado generativo; divergencia contrastiva.", "Modelado de distribuciones, preentrenamiento, filtrado colaborativo.",
  "Modela la distribución conjunta y puede generar muestras.", "Entrenamiento aproximado y costoso (muestreo MCMC); difícil de evaluar.",
  "Bajo: el reto ya dispone de un generador sintético explícito.", "Descartado."],
 ["Contrapropagación", "Capa competitiva de Kohonen seguida de una capa de Grossberg que asocia a cada ganadora un valor de salida.",
  "Híbrido: competitivo no supervisado + ajuste supervisado de la salida.", "Aproximación de funciones tipo tabla de consulta; clasificación rápida.",
  "Entrenamiento muy rápido.", "Salida escalonada; la resolución depende del número de neuronas.",
  "Medio: equivale a una RBF con respuesta «dura»; su salida discontinua no da probabilidades suaves.", "Descartado frente a RBF."],
 ["ART (teoría de resonancia adaptativa)", "Resonancia entre capas de comparación y reconocimiento controlada por un parámetro de vigilancia.",
  "Incremental; no supervisado (ART1, ART2) o supervisado (ARTMAP).", "Agrupamiento en línea; flujos de datos.",
  "Resuelve el dilema estabilidad-plasticidad: aprende sin olvidar lo previo.", "Sensible a la vigilancia y al orden de presentación; implementaciones poco estandarizadas.",
  "Medio-bajo: útil si cada periodo llegan cohortes nuevas (aprendizaje continuo).", "Descartado para P2."],
 ["Cuantización vectorial (LVQ)", "Prototipos etiquetados; cada caso recibe la clase del prototipo más cercano.",
  "Supervisado competitivo: el prototipo ganador se acerca si acierta y se aleja si falla.", "Clasificación con prototipos interpretables.",
  "Interpretable (prototipos = perfiles típicos); ligero.", "Fronteras lineales por partes; sensible a la inicialización; no da probabilidades calibradas.",
  "Alto: prototipos de estudiantes en riesgo; pero no estima P(aprueba).", "Alternativa considerada; no seleccionada."],
 ["Funciones de base radial (RBF)", "Capa oculta de gaussianas centradas en prototipos; salida lineal de sus activaciones.",
  "Dos etapas (centros por k-means y pesos de salida) o ajuste conjunto por gradiente.", "Aproximación de funciones, clasificación, control.",
  "Respuesta local: capta efectos no monótonos como el sueño en U; entrenamiento rápido en dos etapas.",
  "El número de centros crece con la dimensión; hay que elegir los anchos.",
  "Alto: compara unidades locales (RBF) contra unidades globales (MLP) con el mismo presupuesto.", "SELECCIONADO (C3 y C4)."],
]
df = pd.DataFrame(M, columns=cols)
df.to_csv("matriz_RNA.csv", index=False, encoding="utf-8-sig")
crit = pd.DataFrame([
 ["Supervisado y con salida probabilística", "MLP, RBF", "LVQ, contrapropagación (salida no probabilística)"],
 ["Aplicable a un vector tabular estático de 6 variables", "MLP, RBF, LVQ, SOM", "Recurrente (requiere secuencias)"],
 ["Puede representar el efecto no monótono del sueño", "MLP, RBF", "Regresión logística (lineal)"],
 ["Implementable en PyTorch con CPU ordinaria y el mismo presupuesto", "MLP, RBF, LVQ", "RBM, ART (más costosos o poco estandarizados)"],
 ["Contraste conceptual con la MLP de P1", "RBF (unidades locales frente a globales)", "—"],
], columns=["Criterio", "Cumplen", "No cumplen o lo hacen parcialmente"])
crit.to_csv("criterios_seleccion.csv", index=False, encoding="utf-8-sig")
with pd.ExcelWriter("matriz_RNA.xlsx", engine="openpyxl") as w:
    df.to_excel(w, "Matriz", index=False)
    crit.to_excel(w, "Criterios", index=False)
    for ws in w.book.worksheets:
        from openpyxl.styles import Alignment, Font, PatternFill
        for c in ws[1]:
            c.font = Font(bold=True, color="FFFFFF"); c.fill = PatternFill("solid", fgColor="1F4E5F")
        for row in ws.iter_rows(min_row=2):
            for c in row: c.alignment = Alignment(wrap_text=True, vertical="top")
        for col in ws.columns:
            ws.column_dimensions[col[0].column_letter].width = 22 if col[0].column_letter == "A" else 34
        ws.freeze_panes = "B2"
print("ok")
