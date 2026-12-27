"""
Pasos 02 de P3: evaluación ÚNICA de los modelos congelados en la prueba reservada.

1. Verifica que config_v3.json no cambió desde su congelamiento.
2. Elige el umbral secundario de cada condición con validación cruzada (5 pliegues)
   DENTRO del entrenamiento (nunca con la prueba).
3. Entrena los modelos finales (semillas 1-5) exactamente como en P2 y los guarda.
4. Evalúa en prueba: métricas por semilla, dispersión, IC bootstrap pareado,
   techo de Bayes y ejemplos de fallo.
Uso:  python evaluar_prueba.py
"""
import hashlib, json, os, sys, time
from datetime import datetime, timezone
import numpy as np, pandas as pd, torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import poc_v2 as poc

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES, MOD = os.path.join(RAIZ, "resultados"), os.path.join(RAIZ, "modelos")
os.makedirs(RES, exist_ok=True); os.makedirs(MOD, exist_ok=True)
T = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)
REJILLA = np.round(np.arange(0.30, 0.701, 0.01), 2)


def verificar_congelamiento():
    cfg_path = os.path.join(RAIZ, "config_v3.json")
    reg = open(os.path.join(RAIZ, "registro_congelamiento.txt")).read()
    h = hashlib.sha256(open(cfg_path, "rb").read()).hexdigest()
    if h not in reg:
        raise SystemExit("config_v3.json cambió después de congelarse. Evaluación cancelada.")
    cfg = json.load(open(cfg_path))
    if hashlib.sha256(open(os.path.join(RAIZ, "codigo", "poc_v2.py"), "rb").read()).hexdigest() != cfg["codigo"]["poc_v2.py_sha256"]:
        raise SystemExit("poc_v2.py cambió después de congelarse. Evaluación cancelada.")
    return cfg


def datos_completos():
    X, y = poc.generar_datos()
    X_ent, X_tmp, y_ent, y_tmp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=poc.SEMILLA_DATOS)
    X_val, X_pru, y_val, y_pru = train_test_split(X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=poc.SEMILLA_DATOS)
    esc = StandardScaler().fit(X_ent)
    return dict(X_ent=X_ent, y_ent=y_ent, X_val=X_val, y_val=y_val, X_pru=X_pru, y_pru=y_pru, esc=esc)


def ajustar(cond, semilla, X_tr, y_tr, X_va, y_va):
    """Entrena una condición con el mismo procedimiento de P2. Devuelve una función predictora."""
    if cond == "C1_LR":
        m = LogisticRegression(max_iter=1000, random_state=semilla).fit(X_tr, y_tr)
        return m, (lambda X: m.predict_proba(X)[:, 1])
    torch.manual_seed(semilla)
    if cond == "C2_MLP":
        m = poc.MLP()
    else:
        c, s = poc.iniciar_rbf(X_tr, semilla)
        torch.manual_seed(semilla)
        m = poc.RBF(c, s, adaptativa=(cond == "C4_RBF_adapt"))
    poc.entrenar_red(m, T(X_tr), T(y_tr), T(X_va), T(y_va), semilla)

    def pred(X):
        with torch.no_grad():
            return torch.sigmoid(m(T(X))).numpy()
    return m, pred


def umbral_cv(cond, d):
    """Umbral que maximiza F1 macro en predicciones fuera de pliegue (solo entrenamiento)."""
    oof = np.zeros(len(d["y_ent"]))
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=1)
    for tr, te in skf.split(d["X_ent"], d["y_ent"]):
        esc = StandardScaler().fit(d["X_ent"][tr])
        Xtr, Xte = esc.transform(d["X_ent"][tr]).astype(np.float32), esc.transform(d["X_ent"][te]).astype(np.float32)
        Xva = esc.transform(d["X_val"]).astype(np.float32)
        _, pred = ajustar(cond, 1, Xtr, d["y_ent"][tr], Xva, d["y_val"])
        oof[te] = pred(Xte)
    f1s = [f1_score(d["y_ent"], (oof >= u).astype(int), average="macro") for u in REJILLA]
    return float(REJILLA[int(np.argmax(f1s))]), float(max(f1s))


def main():
    t0 = time.perf_counter()
    cfg = verificar_congelamiento()
    d = datos_completos()
    Xe, Xv, Xp = (d["esc"].transform(d[k]).astype(np.float32) for k in ("X_ent", "X_val", "X_pru"))
    yp = d["y_pru"].astype(int)

    # 1) Umbrales secundarios por CV dentro del entrenamiento
    umbrales = {}
    for cond in poc.CONDICIONES:
        umbrales[cond] = umbral_cv(cond, d)
        print(f"umbral CV {cond}: {umbrales[cond][0]:.2f} (F1 OOF {umbrales[cond][1]:.4f})")
    json.dump({k: {"umbral": v[0], "f1_macro_oof": v[1]} for k, v in umbrales.items()},
              open(os.path.join(RES, "umbrales_cv.json"), "w"), indent=2)

    # 2) Modelos finales y predicciones en prueba
    lock = os.path.join(RAIZ, "prueba_evaluada.lock")
    primera = not os.path.exists(lock)
    if primera:
        open(lock, "w").write(f"Primera evaluación en prueba: {datetime.now(timezone.utc).isoformat(timespec='seconds')}\n")
    filas, probs = [], {}
    for cond in poc.CONDICIONES:
        for s in poc.SEMILLAS_MODELO:
            m, pred = ajustar(cond, s, Xe, d["y_ent"], Xv, d["y_val"])
            p = pred(Xp)
            probs[(cond, s)] = p
            if cond == "C1_LR":
                import joblib; joblib.dump(m, os.path.join(MOD, f"{cond}_s{s}.joblib"))
            else:
                torch.save(m.state_dict(), os.path.join(MOD, f"{cond}_s{s}.pt"))
            fila = dict(condicion=cond, semilla=s, **poc.metricas(yp, p))
            fila["brier"] = brier_score_loss(yp, p)
            u = umbrales[cond][0]
            fila["umbral_cv"] = u
            fila["f1_macro_umbral_cv"] = f1_score(yp, (p >= u).astype(int), average="macro")
            filas.append(fila)
            print(f"  {cond:13s} s{s}: F1 = {fila['f1_macro']:.4f}  AUC = {fila['auc_roc']:.4f}  F1(u={u:.2f}) = {fila['f1_macro_umbral_cv']:.4f}")
    df = pd.DataFrame(filas)
    df.to_csv(os.path.join(RES, "resultados_prueba.csv"), index=False, float_format="%.4f")

    # Techo de Bayes (probabilidad verdadera del generador)
    p_true = 1 / (1 + np.exp(-poc.prob_latente_z(*[d["X_pru"][:, i].astype(np.float64) for i in range(6)])))
    bayes = dict(condicion="Bayes", semilla=0, **poc.metricas(yp, p_true))
    bayes["brier"] = brier_score_loss(yp, p_true)

    met = ["f1_macro", "exactitud", "precision_reprueba", "recall_reprueba", "auc_roc", "pr_auc_reprueba",
           "brier", "f1_macro_umbral_cv", "falsas_alarmas", "riesgo_no_detectado"]
    res = df.groupby("condicion")[met].agg(["mean", "std"]).reindex(poc.CONDICIONES)
    res.columns = [f"{a}_{b}" for a, b in res.columns]
    res["umbral_cv"] = [umbrales[c][0] for c in res.index]
    res.loc["Bayes"] = {f"{k}_mean": v for k, v in bayes.items() if k in met}
    res.to_csv(os.path.join(RES, "resumen_prueba.csv"), float_format="%.4f")

    # 3) IC bootstrap pareado (estudiantes de prueba) de la diferencia del F1 macro medio
    rng = np.random.default_rng(2026)
    idx = [rng.integers(0, len(yp), len(yp)) for _ in range(2000)]
    def f1_medio(cond, ii, umbral=0.5):
        return np.mean([f1_score(yp[ii], (probs[(cond, s)][ii] >= umbral).astype(int), average="macro") for s in poc.SEMILLAS_MODELO])
    comps = [("C2_MLP", "C1_LR", "primaria: H1 de P1"), ("C4_RBF_adapt", "C2_MLP", "secundaria: H1-P2"),
             ("C3_RBF_fijo", "C2_MLP", "exploratoria"), ("C4_RBF_adapt", "C1_LR", "exploratoria")]
    todos = np.arange(len(yp))
    filas_c = []
    for a, b, tipo in comps:
        obs = f1_medio(a, todos) - f1_medio(b, todos)
        boot = np.array([f1_medio(a, ii) - f1_medio(b, ii) for ii in idx])
        lo, hi = np.percentile(boot, [2.5, 97.5])
        dec = "confirmada" if lo > 0 else ("refutada" if hi < 0 else "inconclusa")
        por_semilla = [f1_score(yp, (probs[(a, s)] >= .5).astype(int), average="macro") -
                       f1_score(yp, (probs[(b, s)] >= .5).astype(int), average="macro") for s in poc.SEMILLAS_MODELO]
        filas_c.append(dict(comparacion=f"{a} - {b}", tipo=tipo, dif_f1_macro=obs, ic95_inf=lo, ic95_sup=hi,
                            de_entre_semillas=np.std(por_semilla, ddof=1), semillas_a_favor=int(np.sum(np.array(por_semilla) > 0)),
                            decision=dec))
        print(f"{a} - {b}: {obs:+.4f} [{lo:+.4f}, {hi:+.4f}] -> {dec}")
    pd.DataFrame(filas_c).to_csv(os.path.join(RES, "comparaciones_prueba.csv"), index=False, float_format="%.4f")

    # 4) Ejemplos de fallo
    p_mlp = np.mean([probs[("C2_MLP", s)] for s in poc.SEMILLAS_MODELO], axis=0)
    medias = {c: np.mean([probs[(c, s)] for s in poc.SEMILLAS_MODELO], axis=0) for c in poc.CONDICIONES}
    pred_mlp = (p_mlp >= .5).astype(int)
    # (a) error irreducible: la probabilidad verdadera es alta y el estudiante reprobó, todos fallan
    cand_a = np.where((yp == 0) & (p_true > 0.5) & np.all([medias[c] >= .5 for c in poc.CONDICIONES], axis=0))[0]
    a = cand_a[np.argmax(p_true[cand_a])]
    # (b) error del modelo: el clasificador de Bayes acierta y la MLP falla con la mayor discrepancia
    cand_b = np.where(((p_true >= .5).astype(int) == yp) & (pred_mlp != yp))[0]
    b = cand_b[np.argmax(np.abs(p_mlp[cand_b] - p_true[cand_b]))]
    fallos = []
    for tipo, i in [("irreducible (ruido del generador)", a), ("error del modelo", b)]:
        r = dict(tipo=tipo, indice_prueba=int(i), clase_real="aprueba" if yp[i] else "reprueba", p_verdadera=p_true[i])
        r.update({v: float(d["X_pru"][i, j]) for j, v in enumerate(poc.VARIABLES)})
        r.update({f"p_{c}": float(medias[c][i]) for c in poc.CONDICIONES})
        fallos.append(r)
    pd.DataFrame(fallos).to_csv(os.path.join(RES, "ejemplos_fallo.csv"), index=False, float_format="%.3f")
    resumen_fallos = dict(errores_irreducibles_bayes=int(((p_true >= .5).astype(int) != yp).sum()),
                          errores_mlp_semilla_promedio=int((pred_mlp != yp).sum()),
                          errores_mlp_donde_bayes_acierta=int(len(cand_b)), n_prueba=int(len(yp)))
    json.dump(resumen_fallos, open(os.path.join(RES, "resumen_fallos.json"), "w"), indent=2)
    np.save(os.path.join(RES, "probabilidades_prueba.npy"),
            np.stack([probs[(c, s)] for c in poc.CONDICIONES for s in poc.SEMILLAS_MODELO]))
    print(res[["f1_macro_mean", "f1_macro_std", "auc_roc_mean", "brier_mean", "f1_macro_umbral_cv_mean", "umbral_cv"]].round(4))
    print(resumen_fallos)
    print(f"Tiempo: {time.perf_counter() - t0:.1f} s   (primera evaluación: {primera})")


if __name__ == "__main__":
    main()
