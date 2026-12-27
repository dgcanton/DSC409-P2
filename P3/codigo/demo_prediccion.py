"""
Demostración para la defensa: probabilidad de aprobar de un estudiante con los
modelos congelados de P3 (promedio de las 5 semillas).

Ejemplos:
  python demo_prediccion.py                       # perfil típico
  python demo_prediccion.py --sueno 4.5 --asistencia 65
  python demo_prediccion.py --fallo modelo        # caso de fallo del modelo (sueño extremo)
  python demo_prediccion.py --fallo irreducible   # caso de error irreducible
"""
import argparse, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import poc_v2 as poc
from evaluar_prueba import datos_completos
from limites import cargar

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOMBRES = {"C1_LR": "Regresión logística", "C2_MLP": "MLP (P1)", "C3_RBF_fijo": "RBF fija", "C4_RBF_adapt": "RBF adaptativa (P2)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--estudio", type=float, default=9, help="horas de estudio por semana")
    ap.add_argument("--asistencia", type=float, default=80, help="porcentaje")
    ap.add_argument("--promedio", type=float, default=7.5, help="promedio previo (4-10)")
    ap.add_argument("--tareas", type=float, default=75, help="porcentaje de tareas entregadas")
    ap.add_argument("--participacion", type=float, default=2, help="participaciones por semana")
    ap.add_argument("--sueno", type=float, default=7, help="horas de sueño por noche")
    ap.add_argument("--fallo", choices=["irreducible", "modelo"], help="cargar un ejemplo de fallo de la prueba")
    a = ap.parse_args()

    if a.fallo:
        f = pd.read_csv(os.path.join(RAIZ, "resultados", "ejemplos_fallo.csv"))
        r = f[f.tipo.str.startswith(a.fallo if a.fallo == "irreducible" else "error")].iloc[0]
        x = np.array([[r[v] for v in poc.VARIABLES]], dtype=np.float32)
        print(f"Ejemplo de fallo ({r.tipo}); resultado real: {r.clase_real}")
    else:
        x = np.array([[a.estudio, a.asistencia, a.promedio, a.tareas, a.participacion, a.sueno]], dtype=np.float32)

    d = datos_completos()
    xs = d["esc"].transform(x).astype(np.float32)
    p_true = 1 / (1 + np.exp(-poc.prob_latente_z(*[x[:, i].astype(np.float64) for i in range(6)])))[0]
    print("\nPerfil:", {v: round(float(x[0, i]), 1) for i, v in enumerate(poc.VARIABLES)})
    print(f"\n{'Modelo':24s} P(aprueba)   Alerta (P < 0.5)")
    for c in poc.CONDICIONES:
        p = np.mean([cargar(c, s)(xs)[0] for s in poc.SEMILLAS_MODELO])
        print(f"{NOMBRES[c]:24s} {p:8.1%}     {'SÍ - priorizar tutoría' if p < 0.5 else 'no'}")
    print(f"{'Generador (verdad)':24s} {p_true:8.1%}     (solo existe porque los datos son sintéticos)")
    if not (4 <= x[0, 5] <= 9):
        print("\nAviso: horas de sueño fuera del rango con datos suficientes (4-9 h); la predicción extrapola.")


if __name__ == "__main__":
    main()
