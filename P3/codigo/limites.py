"""
Paso 03 de P3: evaluar límites (después de la evaluación en prueba; ninguna de estas
pruebas cambia modelos, umbrales ni conclusiones primarias).

  a) Curva de aprendizaje (validación): 25 %, 50 % y 100 % del entrenamiento.
  b) Ablación de horas_sueno (validación): C1 y C2 sin la variable no lineal.
  c) Sensibilidad del presupuesto de la RBF adaptativa (validación): 600 épocas, tasa 3e-3.
  d) Perturbación controlada (prueba, post hoc): ruido gaussiano en las variables
     autorreportadas (estudio, sueño, participación) de los modelos congelados.
  e) Restricciones de cómputo: parámetros, tamaño en disco y latencia.
  f) IC bootstrap de diferencias de AUC-ROC en prueba (post hoc, exploratorio).
Uso:  python limites.py
"""
import os, sys, time, json
import numpy as np, pandas as pd, torch, joblib
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import poc_v2 as poc
from evaluar_prueba import datos_completos, ajustar, T

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES, MOD = os.path.join(RAIZ, "resultados"), os.path.join(RAIZ, "modelos")
SEM = poc.SEMILLAS_MODELO


def evaluar_val(pred, X, y):
    m = poc.metricas(y, pred(X))
    return m["f1_macro"], m["auc_roc"]


def curva_aprendizaje(d):
    filas = []
    rng = np.random.default_rng(7)
    for frac in [0.25, 0.5, 1.0]:
        for s in SEM:
            if frac < 1:
                idx = np.sort(rng.permutation(len(d["y_ent"]))[: int(frac * len(d["y_ent"]))])
            else:
                idx = np.arange(len(d["y_ent"]))
            esc = StandardScaler().fit(d["X_ent"][idx])
            Xtr, Xva = esc.transform(d["X_ent"][idx]).astype(np.float32), esc.transform(d["X_val"]).astype(np.float32)
            for cond in ["C1_LR", "C2_MLP", "C4_RBF_adapt"]:
                _, pred = ajustar(cond, s, Xtr, d["y_ent"][idx], Xva, d["y_val"])
                f1, auc = evaluar_val(pred, Xva, d["y_val"])
                filas.append(dict(analisis="curva_aprendizaje", condicion=cond, nivel=frac, n_entrenamiento=len(idx), semilla=s, f1_macro=f1, auc_roc=auc))
    return filas


def ablacion_sueno(d):
    filas = []
    cols = [i for i, v in enumerate(poc.VARIABLES) if v != "horas_sueno"]
    for etiqueta, cc in [("con_sueno", list(range(6))), ("sin_sueno", cols)]:
        esc = StandardScaler().fit(d["X_ent"][:, cc])
        Xtr, Xva = esc.transform(d["X_ent"][:, cc]).astype(np.float32), esc.transform(d["X_val"][:, cc]).astype(np.float32)
        for cond in ["C1_LR", "C2_MLP"]:
            for s in SEM:
                if cond == "C2_MLP":
                    torch.manual_seed(s); m = poc.MLP(n_entradas=len(cc))
                    poc.entrenar_red(m, T(Xtr), T(d["y_ent"]), T(Xva), T(d["y_val"]), s)
                    pred = lambda X, m=m: torch.sigmoid(m(T(X))).detach().numpy()
                else:
                    from sklearn.linear_model import LogisticRegression
                    lr = LogisticRegression(max_iter=1000).fit(Xtr, d["y_ent"])
                    pred = lambda X, lr=lr: lr.predict_proba(X)[:, 1]
                f1, auc = evaluar_val(pred, Xva, d["y_val"])
                filas.append(dict(analisis="ablacion_sueno", condicion=cond, nivel=etiqueta, semilla=s, f1_macro=f1, auc_roc=auc))
    return filas


def presupuesto_rbf(d):
    filas = []
    esc = d["esc"]
    Xtr, Xva = esc.transform(d["X_ent"]).astype(np.float32), esc.transform(d["X_val"]).astype(np.float32)
    for nombre, pres in [("P2 (200 ép., 1e-3)", poc.PRESUPUESTO),
                         ("ampliado (600 ép., 3e-3)", dict(poc.PRESUPUESTO, epocas_max=600, lr=3e-3))]:
        for s in SEM:
            c, sg = poc.iniciar_rbf(Xtr, s); torch.manual_seed(s)
            m = poc.RBF(c, sg, adaptativa=True)
            t0 = time.perf_counter()
            info = poc.entrenar_red(m, T(Xtr), T(d["y_ent"]), T(Xva), T(d["y_val"]), s, presupuesto=pres)
            f1, auc = evaluar_val(lambda X: torch.sigmoid(m(T(X))).detach().numpy(), Xva, d["y_val"])
            filas.append(dict(analisis="presupuesto_rbf", condicion="C4_RBF_adapt", nivel=nombre, semilla=s, f1_macro=f1,
                              auc_roc=auc, epocas=info["epocas"], t_s=time.perf_counter() - t0))
    return filas


def cargar(cond, s):
    if cond == "C1_LR":
        m = joblib.load(os.path.join(MOD, f"{cond}_s{s}.joblib"))
        return lambda X: m.predict_proba(X)[:, 1]
    sd = torch.load(os.path.join(MOD, f"{cond}_s{s}.pt"))
    if cond == "C2_MLP":
        m = poc.MLP()
    else:
        m = poc.RBF(sd["centros"].numpy(), np.exp(sd["log_sigma"].numpy()), adaptativa=(cond == "C4_RBF_adapt"))
    m.load_state_dict(sd); m.eval()
    return lambda X: torch.sigmoid(m(T(X))).detach().numpy()


def perturbacion(d):
    filas = []
    Xp = d["esc"].transform(d["X_pru"]).astype(np.float32)
    yp = d["y_pru"].astype(int)
    cols = [poc.VARIABLES.index(v) for v in ["horas_estudio", "horas_sueno", "participacion"]]
    modelos = {(c, s): cargar(c, s) for c in poc.CONDICIONES for s in SEM}
    for sigma in [0.0, 0.25, 0.5, 1.0]:
        for r in range(10 if sigma > 0 else 1):
            rng = np.random.default_rng(1000 + r)
            Xr = Xp.copy()
            Xr[:, cols] += rng.normal(0, sigma, (len(Xr), len(cols))).astype(np.float32)
            for c in poc.CONDICIONES:
                f1s, aucs = [], []
                for s in SEM:
                    m = poc.metricas(yp, modelos[(c, s)](Xr))
                    f1s.append(m["f1_macro"]); aucs.append(m["auc_roc"])
                filas.append(dict(analisis="perturbacion_prueba", condicion=c, nivel=sigma, semilla=r, f1_macro=np.mean(f1s), auc_roc=np.mean(aucs)))
    return filas, modelos


def computo(modelos, d):
    Xp = d["esc"].transform(d["X_pru"]).astype(np.float32)
    filas = []
    for c in poc.CONDICIONES:
        ext = "joblib" if c == "C1_LR" else "pt"
        tam = os.path.getsize(os.path.join(MOD, f"{c}_s1.{ext}")) / 1024
        lat = poc.latencia_ms(modelos[(c, 1)], Xp[:1])
        t0 = time.perf_counter(); modelos[(c, 1)](Xp); lote = (time.perf_counter() - t0) * 1e3
        filas.append(dict(condicion=c, tamano_kb=tam, latencia_1_estudiante_ms=lat, latencia_450_estudiantes_ms=lote))
    return filas


def auc_bootstrap(d):
    yp = d["y_pru"].astype(int)
    P = np.load(os.path.join(RES, "probabilidades_prueba.npy")).reshape(len(poc.CONDICIONES), len(SEM), -1).mean(1)
    pm = {c: P[i] for i, c in enumerate(poc.CONDICIONES)}
    rng = np.random.default_rng(2026); filas = []
    for a, b in [("C2_MLP", "C1_LR"), ("C4_RBF_adapt", "C2_MLP")]:
        obs = roc_auc_score(yp, pm[a]) - roc_auc_score(yp, pm[b])
        boot = []
        for _ in range(2000):
            ii = rng.integers(0, len(yp), len(yp))
            boot.append(roc_auc_score(yp[ii], pm[a][ii]) - roc_auc_score(yp[ii], pm[b][ii]))
        lo, hi = np.percentile(boot, [2.5, 97.5])
        filas.append(dict(comparacion=f"{a} - {b}", metrica="AUC-ROC (prob. promedio de 5 semillas)", dif=obs, ic95_inf=lo, ic95_sup=hi))
    return filas


def main():
    t0 = time.perf_counter()
    d = datos_completos()
    filas = []
    for nombre, fn in [("curva", curva_aprendizaje), ("ablación", ablacion_sueno), ("presupuesto RBF", presupuesto_rbf)]:
        t = time.perf_counter(); filas += fn(d); print(f"{nombre}: {time.perf_counter() - t:.0f} s")
    f_pert, modelos = perturbacion(d); filas += f_pert
    df = pd.DataFrame(filas)
    df.to_csv(os.path.join(RES, "limites_detalle.csv"), index=False, float_format="%.4f")
    res = df.groupby(["analisis", "condicion", "nivel"], sort=False)[["f1_macro", "auc_roc"]].agg(["mean", "std"])
    res.columns = [f"{a}_{b}" for a, b in res.columns]
    if "epocas" in df:
        res = res.join(df.groupby(["analisis", "condicion", "nivel"], sort=False)[["epocas", "t_s"]].mean())
    res.to_csv(os.path.join(RES, "limites_resumen.csv"), float_format="%.4f")
    pd.DataFrame(computo(modelos, d)).to_csv(os.path.join(RES, "computo.csv"), index=False, float_format="%.4f")
    pd.DataFrame(auc_bootstrap(d)).to_csv(os.path.join(RES, "auc_bootstrap_prueba.csv"), index=False, float_format="%.4f")
    print(res.round(4).to_string())
    print(pd.read_csv(os.path.join(RES, "computo.csv")).round(3).to_string())
    print(pd.read_csv(os.path.join(RES, "auc_bootstrap_prueba.csv")).to_string())
    print(f"Tiempo total: {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
