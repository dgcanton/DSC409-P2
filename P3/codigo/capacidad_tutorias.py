"""Análisis post hoc (prueba): si tutorías atiende solo al k % de estudiantes con menor
P(aprueba), ¿cuántos de ellos realmente reprueban? No modifica ninguna decisión."""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import poc_v2 as poc
from evaluar_prueba import datos_completos
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
d = datos_completos(); y = d["y_pru"].astype(int)
P = np.load(os.path.join(RAIZ, "resultados", "probabilidades_prueba.npy")).reshape(4, 5, -1)
p_true = 1 / (1 + np.exp(-poc.prob_latente_z(*[d["X_pru"][:, i].astype(np.float64) for i in range(6)])))
filas = []
for k in [0.10, 0.20, 0.30]:
    n = int(round(k * len(y)))
    for i, c in enumerate(poc.CONDICIONES + ["Bayes"]):
        if c == "Bayes":
            vals = [(y[np.argsort(p_true)[:n]] == 0).mean()]
        else:
            vals = [(y[np.argsort(P[i, s])[:n]] == 0).mean() for s in range(5)]
        filas.append(dict(capacidad=f"{int(k*100)} %", n_atendidos=n, condicion=c, precision_media=np.mean(vals), de=np.std(vals, ddof=1) if len(vals) > 1 else 0,
                          reprobados_atendidos=np.mean(vals) * n, cobertura_reprobados=np.mean(vals) * n / (y == 0).sum()))
df = pd.DataFrame(filas); df.to_csv(os.path.join(RAIZ, "resultados", "capacidad_tutorias.csv"), index=False, float_format="%.4f")
print(df.round(3).to_string()); print("reprobados en prueba:", (y == 0).sum())
