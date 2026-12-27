"""Huella de reproducibilidad: SHA-256 de las métricas de clasificación (sin tiempos).
Uso: python huella.py            -> imprime y compara con reproduccion/referencia_huellas.json
     python huella.py --guardar  -> guarda la referencia (solo el autor principal)"""
import hashlib, json, os, sys
import pandas as pd
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARCH = {
    "resultados_validacion.csv": ["condicion", "semilla", "f1_macro", "exactitud", "precision_reprueba", "recall_reprueba",
                                  "auc_roc", "pr_auc_reprueba", "falsas_alarmas", "riesgo_no_detectado", "epocas"],
    "resultados_prueba.csv": ["condicion", "semilla", "f1_macro", "exactitud", "precision_reprueba", "recall_reprueba",
                              "auc_roc", "pr_auc_reprueba", "brier", "falsas_alarmas", "riesgo_no_detectado", "umbral_cv", "f1_macro_umbral_cv"],
    "comparaciones_prueba.csv": ["comparacion", "dif_f1_macro", "ic95_inf", "ic95_sup", "decision"],
}
def huellas():
    out = {}
    for f, cols in ARCH.items():
        df = pd.read_csv(os.path.join(RAIZ, "resultados", f))[cols]
        out[f] = hashlib.sha256(df.round(4).to_csv(index=False).encode()).hexdigest()
    return out
if __name__ == "__main__":
    h = huellas(); ref = os.path.join(RAIZ, "reproduccion", "referencia_huellas.json")
    if "--guardar" in sys.argv:
        json.dump(h, open(ref, "w"), indent=2); print("Referencia guardada.")
    r = json.load(open(ref)) if os.path.exists(ref) else {}
    for f, v in h.items():
        print(f"{f:28s} {v[:16]}…  {'COINCIDE' if r.get(f) == v else 'DIFIERE'}")
