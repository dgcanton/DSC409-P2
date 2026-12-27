"""Figuras de P3 a partir de los CSV de resultados.  Uso: python figuras_p3.py"""
import os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES, FIG = os.path.join(RAIZ, "resultados"), os.path.join(RAIZ, "figuras")
os.makedirs(FIG, exist_ok=True)
CONDS = ["C1_LR", "C2_MLP", "C3_RBF_fijo", "C4_RBF_adapt"]
COL = {"C1_LR": "#257de0", "C2_MLP": "#f47230", "C3_RBF_fijo": "#00b894", "C4_RBF_adapt": "#f2a600"}
ETQ = {"C1_LR": "C1 Regresión\nlogística", "C2_MLP": "C2 MLP", "C3_RBF_fijo": "C3 RBF\nfija", "C4_RBF_adapt": "C4 RBF\nadaptativa"}
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})


def estilo(ax, ygrid=True):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=TXT2, labelsize=8.5)
    if ygrid:
        ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def fig_prueba():
    pr = pd.read_csv(os.path.join(RES, "resultados_prueba.csv"))
    rp = pd.read_csv(os.path.join(RES, "resumen_prueba.csv"), index_col=0)
    va = pd.read_csv(os.path.join(RAIZ, "resultados", "resultados_validacion.csv"))
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, m, tit in [(axs[0], "f1_macro", "F1-score macro (umbral 0.5)"), (axs[1], "auc_roc", "AUC-ROC")]:
        for i, c in enumerate(CONDS):
            vv = va[va.condicion == c][m].mean()
            ax.scatter(i - 0.22, vv, marker="D", s=30, facecolor="white", edgecolor=COL[c], lw=1.5, zorder=3)
            v = pr[pr.condicion == c][m].values
            ax.errorbar(i + 0.12, v.mean(), yerr=v.std(ddof=1), fmt="o", ms=8, color=COL[c], mec="white", mew=1.5, capsize=4, lw=1.8, zorder=4)
            ax.scatter(np.full(len(v), i + 0.12), v, s=14, color=COL[c], alpha=.45, lw=0, zorder=3)
            ax.annotate(f"{v.mean():.3f}", (i + 0.3, v.mean()), fontsize=8, color=TXT, va="center")
        b = rp.loc["Bayes", f"{m}_mean"]
        ax.axhline(b, color=TXT, ls="--", lw=1)
        ax.annotate(f"Techo de Bayes {b:.3f}", (-0.45, b), xytext=(0, 3), textcoords="offset points", fontsize=8, color=TXT)
        ax.set_xticks(range(4)); ax.set_xticklabels([ETQ[c] for c in CONDS], color=TXT)
        ax.set_xlim(-0.6, 3.75); ax.set_title(tit, loc="left", fontsize=10, color=TXT); estilo(ax)
    fig.text(0.01, 0.01, "Círculo: prueba (n = 450), media ± DE de 5 semillas. Rombo vacío: media en validación (P2).", fontsize=8, color=TXT2)
    fig.tight_layout(rect=(0, 0.05, 1, 1)); fig.savefig(os.path.join(FIG, "p3_fig1_prueba.png"), dpi=200); plt.close(fig)


def fig_comparaciones():
    cp = pd.read_csv(os.path.join(RES, "comparaciones_prueba.csv"))
    ab = pd.read_csv(os.path.join(RES, "auc_bootstrap_prueba.csv"))
    nombres = {"C2_MLP - C1_LR": "C2 MLP − C1 Logística", "C4_RBF_adapt - C2_MLP": "C4 RBF adapt. − C2 MLP",
               "C3_RBF_fijo - C2_MLP": "C3 RBF fija − C2 MLP", "C4_RBF_adapt - C1_LR": "C4 RBF adapt. − C1 Logística"}
    filas = [(nombres[r.comparacion] + f"\n{r.tipo}", "ΔF1 macro", r.dif_f1_macro, r.ic95_inf, r.ic95_sup) for r in cp.itertuples()]
    filas += [(nombres[r.comparacion] + "\n(post hoc)", "ΔAUC-ROC", r.dif, r.ic95_inf, r.ic95_sup) for r in ab.itertuples()]
    fig, ax = plt.subplots(figsize=(7.4, 3.4))
    for k, (n, met, d, lo, hi) in enumerate(filas[::-1]):
        col = "#191919" if met == "ΔF1 macro" else "#666666"
        ax.plot([lo, hi], [k, k], color=col, lw=2)
        ax.plot(d, k, "o" if met == "ΔF1 macro" else "s", color=col, ms=7, mec="white", mew=1.5)
        ax.annotate(f"{met} {d:+.3f} [{lo:+.3f}, {hi:+.3f}]", (max(hi, 0.05) + 0.004, k), va="center", fontsize=8, color=TXT)
    ax.axvline(0, color="#bbbbbb", lw=1)
    ax.set_yticks(range(len(filas))); ax.set_yticklabels([f[0] for f in filas[::-1]], fontsize=8, color=TXT)
    ax.set_xlim(-0.03, 0.12); ax.set_xlabel("Diferencia en prueba con IC 95 % bootstrap", color=TXT2)
    estilo(ax, ygrid=False); ax.xaxis.grid(True, color=GRID, lw=0.8)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "p3_fig2_comparaciones.png"), dpi=200); plt.close(fig)


def fig_limites():
    lr = pd.read_csv(os.path.join(RES, "limites_detalle.csv"))
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.2))
    # (a) perturbación
    p = lr[lr.analisis == "perturbacion_prueba"].groupby(["condicion", "nivel"]).auc_roc.mean().unstack(0)
    for c in CONDS:
        axs[0].plot(p.index, p[c], marker="o", ms=4, color=COL[c], lw=2, label=ETQ[c].replace("\n", " "))
    axs[0].set_xlabel("Ruido añadido (DE estandarizadas)", color=TXT2); axs[0].set_ylabel("AUC-ROC en prueba", color=TXT2)
    axs[0].set_title("a) Perturbación de variables autorreportadas", loc="left", fontsize=9, color=TXT)
    axs[0].legend(frameon=False, fontsize=7.5, loc="lower left")
    # (b) curva de aprendizaje
    c_ = lr[lr.analisis == "curva_aprendizaje"].groupby(["condicion", "n_entrenamiento"]).auc_roc.mean().unstack(0)
    for c in ["C1_LR", "C2_MLP", "C4_RBF_adapt"]:
        axs[1].plot(c_.index, c_[c], marker="o", ms=4, color=COL[c], lw=2)
        axs[1].annotate(ETQ[c].replace("\n", " "), (c_.index[-1], c_[c].iloc[-1]), xytext=(4, 0), textcoords="offset points", fontsize=7.5, va="center", color=TXT)
    axs[1].set_xlim(400, 3100); axs[1].set_xlabel("Estudiantes de entrenamiento", color=TXT2); axs[1].set_ylabel("AUC-ROC en validación", color=TXT2)
    axs[1].set_title("b) Curva de aprendizaje", loc="left", fontsize=9, color=TXT)
    # (c) ablación del sueño (gráfica de pendiente)
    a = lr[lr.analisis == "ablacion_sueno"].groupby(["condicion", "nivel"]).auc_roc.mean().unstack(1)
    for c in ["C1_LR", "C2_MLP"]:
        v = [a.loc[c, "con_sueno"], a.loc[c, "sin_sueno"]]
        axs[2].plot([0, 1], v, marker="o", ms=6, color=COL[c], lw=2)
        axs[2].annotate(f"{v[0]:.3f}", (0, v[0]), xytext=(-6, 0), textcoords="offset points", ha="right", va="center", fontsize=8)
        axs[2].annotate(f"{v[1]:.3f}  " + ETQ[c].replace("\n", " "), (1, v[1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8)
    axs[2].set_xticks([0, 1]); axs[2].set_xticklabels(["Con sueño", "Sin sueño"], color=TXT); axs[2].set_xlim(-0.4, 2.0)
    axs[2].set_ylabel("AUC-ROC en validación", color=TXT2)
    axs[2].set_title("c) Ablación de horas de sueño", loc="left", fontsize=9, color=TXT)
    for ax in axs: estilo(ax)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "p3_fig3_limites.png"), dpi=200); plt.close(fig)


if __name__ == "__main__":
    fig_prueba(); fig_comparaciones(); fig_limites(); print("figuras ok")
