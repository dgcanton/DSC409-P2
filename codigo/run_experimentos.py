"""
Ejecuta las 4 condiciones x 5 semillas de la PoC v2.0 y guarda:
    resultados/resultados_validacion.csv   una fila por condición y semilla
    resultados/resumen_validacion.csv      media, desviación estándar, mín. y máx.
    resultados/diferencias_pareadas.csv    diferencias por semilla frente a C2_MLP
    resultados/curvas_validacion.csv       pérdida de validación por época
    resultados/curva_sueno.csv             respuesta P(aprueba) vs horas de sueño
    figuras/*.png
Uso:  python run_experimentos.py
Solo usa entrenamiento y validación; el conjunto de prueba no se evalúa.
"""
import os, platform, sys, json, time
import numpy as np
import pandas as pd
import torch, sklearn
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import poc_v2 as poc

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES, FIG = os.path.join(RAIZ, "resultados"), os.path.join(RAIZ, "figuras")
os.makedirs(RES, exist_ok=True); os.makedirs(FIG, exist_ok=True)

COLORES = {"C1_LR": "#257de0", "C2_MLP": "#f47230", "C3_RBF_fijo": "#00b894", "C4_RBF_adapt": "#f2a600"}
ETIQ = {"C1_LR": "C1 Regresión\nlogística", "C2_MLP": "C2 MLP\n(P1)", "C3_RBF_fijo": "C3 RBF\ncentros fijos", "C4_RBF_adapt": "C4 RBF\nadaptativa"}
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"


def main():
    t_total = time.perf_counter()
    d = poc.preparar()
    print(f"Entrenamiento: {len(d['y_ent'])}  Validación: {len(d['y_val'])}  (prueba reservada)")
    filas, curvas, sueno = [], [], []
    for cond in poc.CONDICIONES:
        for s in poc.SEMILLAS_MODELO:
            fila, prob, modelo, curva = poc.ejecutar_condicion(cond, s, d)
            if prob is not None:
                fila.update(poc.metricas(d["y_val"], prob))
                S, p, verdad = poc.curva_respuesta_sueno(modelo, cond, d)
                sueno += [dict(condicion=cond, semilla=s, horas_sueno=a, p_aprueba=b, p_verdadera=c) for a, b, c in zip(S, p, verdad)]
            if curva:
                curvas += [dict(condicion=cond, semilla=s, epoca=i + 1, perdida_val=v) for i, v in enumerate(curva)]
            filas.append(fila)
            print(f"  {cond:13s} semilla {s}: F1 macro = {fila.get('f1_macro', float('nan')):.4f}  "
                  f"épocas = {fila.get('epocas')}  t = {fila.get('t_entrenamiento_s', 0):.1f} s  [{fila['estado']}]")

    df = pd.DataFrame(filas)
    cols = ["condicion", "semilla", "estado", "f1_macro", "exactitud", "precision_reprueba", "recall_reprueba",
            "auc_roc", "pr_auc_reprueba", "falsas_alarmas", "riesgo_no_detectado", "epocas", "mejor_epoca",
            "t_entrenamiento_s", "latencia_ms", "parametros_entrenables", "parametros_totales", "nota"]
    df = df[cols]
    df.to_csv(os.path.join(RES, "resultados_validacion.csv"), index=False, float_format="%.4f")
    pd.DataFrame(curvas).to_csv(os.path.join(RES, "curvas_validacion.csv"), index=False, float_format="%.5f")
    pd.DataFrame(sueno).to_csv(os.path.join(RES, "curva_sueno.csv"), index=False, float_format="%.4f")

    ok = df[df.estado == "ok"]
    met = ["f1_macro", "exactitud", "recall_reprueba", "auc_roc", "pr_auc_reprueba", "falsas_alarmas",
           "riesgo_no_detectado", "epocas", "t_entrenamiento_s", "latencia_ms"]
    res = ok.groupby("condicion")[met].agg(["mean", "std", "min", "max"])
    res.columns = [f"{a}_{b}" for a, b in res.columns]
    res.insert(0, "fallos", df.groupby("condicion").estado.apply(lambda x: int((x != "ok").sum())))
    res.insert(1, "parametros_entrenables", ok.groupby("condicion").parametros_entrenables.first())
    res = res.reindex(poc.CONDICIONES)
    res.to_csv(os.path.join(RES, "resumen_validacion.csv"), float_format="%.4f")

    # Diferencias pareadas por semilla frente a la MLP de P1
    base = ok[ok.condicion == "C2_MLP"].set_index("semilla")
    dif = []
    for cond in ["C1_LR", "C3_RBF_fijo", "C4_RBF_adapt"]:
        o = ok[ok.condicion == cond].set_index("semilla")
        for m in ["f1_macro", "auc_roc", "pr_auc_reprueba"]:
            dd = (o[m] - base[m]).dropna()
            n = len(dd); media, de = dd.mean(), dd.std(ddof=1)
            ic = stats.t.ppf(0.975, n - 1) * de / np.sqrt(n)
            dif.append(dict(comparacion=f"{cond} - C2_MLP", metrica=m, n_semillas=n, media=media, de=de,
                            ic95_inf=media - ic, ic95_sup=media + ic, semillas_a_favor=int((dd > 0).sum())))
    pd.DataFrame(dif).to_csv(os.path.join(RES, "diferencias_pareadas.csv"), index=False, float_format="%.4f")

    entorno = dict(python=platform.python_version(), torch=torch.__version__, sklearn=sklearn.__version__,
                   numpy=np.__version__, sistema=platform.platform(), cpu_hilos_torch=torch.get_num_threads(),
                   procesador=platform.processor() or platform.machine(), semilla_datos=poc.SEMILLA_DATOS,
                   semillas_modelo=poc.SEMILLAS_MODELO, presupuesto=poc.PRESUPUESTO, k_centros=poc.K_CENTROS,
                   tiempo_total_s=round(time.perf_counter() - t_total, 1))
    json.dump(entorno, open(os.path.join(RES, "entorno.json"), "w"), indent=2, ensure_ascii=False)
    figuras(ok, pd.DataFrame(curvas), pd.DataFrame(sueno))
    print(res[["f1_macro_mean", "f1_macro_std", "auc_roc_mean", "t_entrenamiento_s_mean"]].round(4))
    print(f"Tiempo total: {entorno['tiempo_total_s']} s")


def estilo(ax):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=TXT2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)


def figuras(ok, curvas, sueno):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    conds = poc.CONDICIONES

    # Figura 1: F1 macro por condición (puntos = semillas, barra = media ± DE)
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, m, tit in [(axs[0], "f1_macro", "F1-score macro (principal)"), (axs[1], "auc_roc", "AUC-ROC")]:
        for i, c in enumerate(conds):
            v = ok[ok.condicion == c][m].values
            ax.errorbar(i, v.mean(), yerr=v.std(ddof=1) if len(v) > 1 else 0, fmt="o", ms=9, color=COLORES[c],
                        mec="white", mew=2, capsize=5, lw=2, zorder=3)
            ax.scatter(np.full(len(v), i) + np.linspace(-0.18, 0.18, len(v)), v, s=22, color=COLORES[c], alpha=0.45, lw=0, zorder=2)
            ax.annotate(f"{v.mean():.3f}", (i + 0.27, v.mean()), color=TXT, fontsize=9, va="center")
        ax.set_xticks(range(len(conds))); ax.set_xticklabels([ETIQ[c] for c in conds], color=TXT)
        ax.set_title(tit, color=TXT, fontsize=10, loc="left"); ax.set_xlim(-0.5, len(conds) - 0.2)
        estilo(ax)
    fig.text(0.01, 0.01, "Validación, n = 450. Punto grande: media ± DE de 5 semillas; puntos pequeños: cada semilla.", color=TXT2, fontsize=8)
    fig.tight_layout(rect=(0, 0.05, 1, 1)); fig.savefig(os.path.join(FIG, "fig1_metricas_por_condicion.png"), dpi=200); plt.close(fig)

    # Figura 2: curva de respuesta a las horas de sueño
    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    sv = sueno[sueno.semilla == 1]
    v = sv[sv.condicion == "C1_LR"]
    ax.plot(v.horas_sueno, v.p_verdadera, color="#191919", lw=2, ls="--", label="Función verdadera (Ec. 1)")
    for c in conds:
        g = sueno[sueno.condicion == c].groupby("horas_sueno").p_aprueba.mean()
        ax.plot(g.index, g.values, color=COLORES[c], lw=2, label=ETIQ[c].replace("\n", " "))
    ax.set_xlabel("Horas de sueño (demás variables en su media)", color=TXT2)
    ax.set_ylabel("P(aprueba)", color=TXT2); ax.set_ylim(0, 1)
    estilo(ax); ax.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig2_respuesta_sueno.png"), dpi=200); plt.close(fig)

    # Figura 3: curvas de pérdida de validación (semilla 1)
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    for c in conds[1:]:
        g = curvas[(curvas.condicion == c) & (curvas.semilla == 1)]
        ax.plot(g.epoca, g.perdida_val, color=COLORES[c], lw=2)
        ax.annotate(ETIQ[c].replace("\n", " "), (g.epoca.iloc[-1], g.perdida_val.iloc[-1]), xytext=(4, 0),
                    textcoords="offset points", color=TXT, fontsize=8, va="center")
    ax.set_xlabel("Época", color=TXT2); ax.set_ylabel("Pérdida BCE en validación", color=TXT2)
    ax.set_xlim(0, curvas.epoca.max() * 1.35)
    estilo(ax); fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig3_curvas_validacion.png"), dpi=200); plt.close(fig)


if __name__ == "__main__":
    main()
