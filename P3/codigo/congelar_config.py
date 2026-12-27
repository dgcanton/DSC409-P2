"""
Paso 01 de P3: congelar la configuración ANTES de evaluar el conjunto de prueba.

Escribe config_v3.json (versiones, hiperparámetros, semillas, hashes de código y
datos, protocolo de prueba y regla de decisión) y registra su SHA-256 en
registro_congelamiento.txt. evaluar_prueba.py se niega a correr si el archivo
de configuración cambió después de congelarlo.
Uso:  python congelar_config.py
"""
import hashlib, json, os, platform, sys
from datetime import datetime, timezone
import numpy as np, torch, sklearn, scipy, pandas
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import poc_v2 as poc

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = os.path.join(RAIZ, "config_v3.json")
REG = os.path.join(RAIZ, "registro_congelamiento.txt")


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def sha_array(*arrs):
    h = hashlib.sha256()
    for a in arrs:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def main():
    X, y = poc.generar_datos()
    X_ent, X_tmp, y_ent, y_tmp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=poc.SEMILLA_DATOS)
    X_val, X_pru, y_val, y_pru = train_test_split(X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=poc.SEMILLA_DATOS)
    cfg = {
        "version_artefacto": "3.0",
        "fecha_congelamiento_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "entorno": {"python": platform.python_version(), "torch": torch.__version__, "sklearn": sklearn.__version__,
                    "numpy": np.__version__, "scipy": scipy.__version__, "pandas": pandas.__version__,
                    "sistema": platform.platform(), "hilos_torch": 1, "gpu": False},
        "codigo": {"poc_v2.py_sha256": sha(os.path.join(RAIZ, "codigo", "poc_v2.py"))},
        "datos": {"generador": "poc_v2.generar_datos (Ec. 1)", "n": int(len(y)), "semilla_datos": poc.SEMILLA_DATOS,
                  "particion": "70/15/15 estratificada (random_state=42)",
                  "n_entrenamiento": int(len(y_ent)), "n_validacion": int(len(y_val)), "n_prueba": int(len(y_pru)),
                  "sha256_entrenamiento": sha_array(X_ent, y_ent), "sha256_validacion": sha_array(X_val, y_val),
                  "sha256_prueba": sha_array(X_pru, y_pru)},
        "condiciones": {
            "C1_LR": "LogisticRegression(L2, C=1, lbfgs, max_iter=1000) - base lineal",
            "C2_MLP": "MLP 6-32-16-1, ReLU, dropout 0.2 (769 parámetros) - propuesta de P1",
            "C3_RBF_fijo": "RBF 96 centros k-means fijos (97 entrenables) - ablación de C4",
            "C4_RBF_adapt": "RBF 96 centros adaptativos (769 entrenables) - propuesta de P2"},
        "hiperparametros_redes": poc.PRESUPUESTO, "k_centros": poc.K_CENTROS,
        "semillas_modelo": poc.SEMILLAS_MODELO,
        "entrenamiento_final": "Solo con entrenamiento (2100); parada temprana con validación (450). Sin reentrenar con validación.",
        "umbral": {"primario": 0.5,
                   "secundario": "Por condición: umbral que maximiza el F1 macro en predicciones fuera de pliegue "
                                 "de una validación cruzada estratificada de 5 pliegues SOBRE EL ENTRENAMIENTO "
                                 "(semilla 1; parada temprana con el conjunto de validación). Rejilla 0.30-0.70, paso 0.01."},
        "protocolo_prueba": {
            "uso": "Una sola evaluación de los modelos congelados; ningún resultado de prueba modifica modelos ni umbrales.",
            "metrica_principal": "F1 macro con umbral 0.5",
            "metricas_secundarias": ["exactitud", "precision/recall 'reprueba'", "AUC-ROC", "PR-AUC 'reprueba'",
                                     "Brier", "F1 macro con umbral de CV", "falsas alarmas", "riesgo no detectado"],
            "comparacion_primaria": "C2_MLP - C1_LR (H1 de P1)",
            "comparacion_secundaria": "C4_RBF_adapt - C2_MLP (H1-P2)",
            "dispersion": "media y DE de 5 semillas",
            "inferencia": "IC 95 % bootstrap pareado sobre los estudiantes de prueba (2000 réplicas, semilla 2026) "
                          "de la diferencia del F1 macro promedio de las 5 semillas",
            "regla_decision": "confirmada si el IC 95 % queda por encima de 0; refutada si queda por debajo de 0; "
                              "inconclusa si incluye el 0",
            "referencia": "Techo de Bayes: clasificar con la probabilidad verdadera del generador (umbral 0.5)",
            "fallos": "Se reportan al menos dos ejemplos: un error irreducible (ruido Bernoulli) y un error del modelo."},
        "analisis_de_limites": {
            "validacion": ["curva de aprendizaje (25/50/100 % del entrenamiento)", "ablación de horas_sueno",
                           "sensibilidad del presupuesto de la RBF (600 épocas, tasa 3e-3)"],
            "prueba_post_hoc": ["perturbación gaussiana de variables autorreportadas (estudio, sueño, participación)"],
            "nota": "Los análisis post hoc en prueba son descriptivos y no modifican ninguna decisión."},
    }
    if os.path.exists(CFG):
        print("config_v3.json ya existe; no se sobrescribe. Bórrelo a mano solo si quiere volver a congelar.")
    else:
        json.dump(cfg, open(CFG, "w"), indent=2, ensure_ascii=False)
        with open(REG, "w") as f:
            f.write(f"config_v3.json congelado el {cfg['fecha_congelamiento_utc']}\n")
            f.write(f"SHA-256 config_v3.json: {sha(CFG)}\n")
            f.write(f"SHA-256 poc_v2.py:      {cfg['codigo']['poc_v2.py_sha256']}\n")
            f.write(f"SHA-256 datos de prueba: {cfg['datos']['sha256_prueba']}\n")
        print(open(REG).read())


if __name__ == "__main__":
    main()
