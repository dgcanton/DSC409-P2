"""
PoC v2.0 - P2. Laboratorio experimental e innovación
=====================================================
Predicción temprana de la aprobación de un curso con datos sintéticos.

Compara cuatro condiciones con los MISMOS datos, particiones, preprocesamiento,
métricas y presupuesto de entrenamiento:

    C1  LR        Regresión logística (línea base lineal de P1)
    C2  MLP       MLP 6-32-16-1 de P1 (769 parámetros)
    C3  RBF-fijo  Red de funciones de base radial con 96 centros fijos (k-means);
                  solo se entrena la capa de salida (97 parámetros entrenables)
    C4  RBF-adapt Red RBF con 96 centros y anchos ajustables, inicializados por
                  k-means (769 parámetros entrenables, igual que la MLP)

IMPORTANTE: este módulo NUNCA evalúa el conjunto de prueba. La prueba se separa
con la misma semilla que en P1 y queda reservada para P3.
"""
from __future__ import annotations

import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

SEMILLA_DATOS = 42          # fija: datos y particiones idénticos a P1
SEMILLAS_MODELO = [1, 2, 3, 4, 5]
VARIABLES = ["horas_estudio", "asistencia", "promedio_previo",
             "tareas_entregadas", "participacion", "horas_sueno"]
K_CENTROS = 96              # 6*96 + 96 + 96 + 1 = 769 parámetros = MLP de P1

# Presupuesto común de entrenamiento para las redes (C2-C4)
PRESUPUESTO = dict(epocas_max=200, paciencia=15, lote=64, lr=1e-3, weight_decay=1e-4)
torch.set_num_threads(1)    # tiempos comparables entre condiciones


# ---------------------------------------------------------------------------
# Datos (idénticos a P1 v1.0)
# ---------------------------------------------------------------------------
def generar_datos(n=3000, semilla=SEMILLA_DATOS):
    rng = np.random.default_rng(semilla)
    E = np.clip(rng.gamma(3.0, 3.0, n), 0, 25)
    A = np.clip(rng.normal(80, 12, n), 20, 100)
    P = np.clip(rng.normal(7.5, 1.2, n), 4, 10)
    T = np.clip(rng.beta(5, 1.8, n) * 100, 0, 100)
    C = rng.poisson(2.0, n).astype(float)
    S = np.clip(rng.normal(6.8, 1.0, n), 3.5, 10)
    z = prob_latente_z(E, A, P, T, C, S)
    y = rng.binomial(1, 1 / (1 + np.exp(-z)))
    X = np.column_stack([E, A, P, T, C, S]).astype(np.float32)
    return X, y.astype(np.float32)


def prob_latente_z(E, A, P, T, C, S):
    """Predictor latente 'verdadero' (Ec. 1 del protocolo)."""
    return (0.18 * (E - 9) + 0.05 * (A - 80) + 0.90 * (P - 7.5) + 0.03 * (T - 70)
            + 0.15 * (C - 2) - 0.45 * (S - 7.5) ** 2 + 0.004 * (E - 9) * (A - 80) + 0.6)


def particionar(X, y):
    """70/15/15 estratificado. Devuelve entrenamiento y validación; la prueba
    se descarta aquí a propósito (reservada para P3)."""
    X_ent, X_tmp, y_ent, y_tmp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=SEMILLA_DATOS)
    X_val, _X_pru, y_val, _y_pru = train_test_split(X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=SEMILLA_DATOS)
    del _X_pru, _y_pru
    return X_ent, y_ent, X_val, y_val


# ---------------------------------------------------------------------------
# Modelos
# ---------------------------------------------------------------------------
class MLP(nn.Module):
    def __init__(self, n_entradas=6, ocultas=(32, 16), p=0.2):
        super().__init__()
        capas, prev = [], n_entradas
        for h in ocultas:
            capas += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(p)]
            prev = h
        capas.append(nn.Linear(prev, 1))
        self.red = nn.Sequential(*capas)

    def forward(self, x):
        return self.red(x).squeeze(-1)


class RBF(nn.Module):
    """Red de funciones de base radial gaussianas.
    phi_k(x) = exp(-||x - c_k||^2 / (2 sigma_k^2));  salida = w^T phi + b
    """
    def __init__(self, centros: np.ndarray, sigmas: np.ndarray, adaptativa: bool):
        super().__init__()
        c = torch.tensor(centros, dtype=torch.float32)
        ls = torch.log(torch.tensor(sigmas, dtype=torch.float32))
        if adaptativa:
            self.centros = nn.Parameter(c)
            self.log_sigma = nn.Parameter(ls)
        else:
            self.register_buffer("centros", c)
            self.register_buffer("log_sigma", ls)
        self.salida = nn.Linear(len(centros), 1)

    def activaciones(self, x):
        d2 = torch.cdist(x, self.centros).pow(2)
        return torch.exp(-d2 / (2 * torch.exp(self.log_sigma).pow(2)))

    def forward(self, x):
        return self.salida(self.activaciones(x)).squeeze(-1)


def iniciar_rbf(X_ent_s, semilla, k=K_CENTROS):
    """Centros por k-means; ancho de cada centro = distancia media a sus 2
    centros más cercanos (heurística de vecinos, Moody y Darken, 1989)."""
    km = KMeans(n_clusters=k, n_init=4, random_state=semilla).fit(X_ent_s)
    c = km.cluster_centers_
    d = np.sqrt(((c[:, None, :] - c[None, :, :]) ** 2).sum(-1))
    np.fill_diagonal(d, np.inf)
    sig = np.sort(d, axis=1)[:, :2].mean(1)
    return c, sig


def n_parametros(modelo, solo_entrenables=True):
    return sum(p.numel() for p in modelo.parameters() if (p.requires_grad or not solo_entrenables))


# ---------------------------------------------------------------------------
# Entrenamiento común (mismo bucle, optimizador y presupuesto para C2-C4)
# ---------------------------------------------------------------------------
def entrenar_red(modelo, X_ent, y_ent, X_val, y_val, semilla, presupuesto=PRESUPUESTO):
    torch.manual_seed(semilla)
    gen = torch.Generator().manual_seed(semilla)
    cargador = DataLoader(TensorDataset(X_ent, y_ent), batch_size=presupuesto["lote"], shuffle=True, generator=gen)
    crit = nn.BCEWithLogitsLoss()
    opt = torch.optim.Adam([p for p in modelo.parameters() if p.requires_grad],
                           lr=presupuesto["lr"], weight_decay=presupuesto["weight_decay"])
    mejor, estado, sin_mejora, curva = float("inf"), None, 0, []
    t0 = time.perf_counter()
    for epoca in range(1, presupuesto["epocas_max"] + 1):
        modelo.train()
        for xb, yb in cargador:
            opt.zero_grad()
            perdida = crit(modelo(xb), yb)
            perdida.backward()
            opt.step()
        modelo.eval()
        with torch.no_grad():
            pv = crit(modelo(X_val), y_val).item()
        curva.append(pv)
        if not np.isfinite(pv):
            raise FloatingPointError(f"pérdida no finita en la época {epoca}")
        if pv < mejor - 1e-4:
            mejor, sin_mejora, mejor_epoca = pv, 0, epoca
            estado = {k: v.clone() for k, v in modelo.state_dict().items()}
        else:
            sin_mejora += 1
        if sin_mejora >= presupuesto["paciencia"]:
            break
    t_ent = time.perf_counter() - t0
    modelo.load_state_dict(estado)
    modelo.eval()
    return dict(epocas=epoca, mejor_epoca=mejor_epoca, perdida_val=mejor, t_entrenamiento_s=t_ent, curva=curva)


def metricas(y, prob, umbral=0.5):
    pred = (prob >= umbral).astype(int)
    return dict(
        f1_macro=f1_score(y, pred, average="macro"),
        exactitud=accuracy_score(y, pred),
        precision_reprueba=precision_score(y, pred, pos_label=0, zero_division=0),
        recall_reprueba=recall_score(y, pred, pos_label=0),
        auc_roc=roc_auc_score(y, prob),
        pr_auc_reprueba=average_precision_score(1 - y, 1 - prob),
        falsas_alarmas=int(((pred == 0) & (y == 1)).sum()),
        riesgo_no_detectado=int(((pred == 1) & (y == 0)).sum()),
    )


def latencia_ms(fn, x1, repeticiones=2000):
    for _ in range(50):
        fn(x1)
    t0 = time.perf_counter()
    for _ in range(repeticiones):
        fn(x1)
    return (time.perf_counter() - t0) / repeticiones * 1e3


# ---------------------------------------------------------------------------
# Experimento completo
# ---------------------------------------------------------------------------
CONDICIONES = ["C1_LR", "C2_MLP", "C3_RBF_fijo", "C4_RBF_adapt"]


def preparar():
    X, y = generar_datos()
    X_ent, y_ent, X_val, y_val = particionar(X, y)
    esc = StandardScaler().fit(X_ent)            # ajustado solo con entrenamiento
    return dict(X_ent=X_ent, y_ent=y_ent, X_val=X_val, y_val=y_val, esc=esc,
                X_ent_s=esc.transform(X_ent).astype(np.float32),
                X_val_s=esc.transform(X_val).astype(np.float32))


def ejecutar_condicion(cond, semilla, d):
    t = lambda a: torch.tensor(a, dtype=torch.float32)
    X_ent, X_val = t(d["X_ent_s"]), t(d["X_val_s"])
    y_ent, y_val = t(d["y_ent"]), t(d["y_val"])
    fila = dict(condicion=cond, semilla=semilla, estado="ok", nota="")
    t_init = 0.0
    if cond == "C1_LR":
        t0 = time.perf_counter()
        m = LogisticRegression(max_iter=1000, random_state=semilla).fit(d["X_ent_s"], d["y_ent"])
        fila.update(t_entrenamiento_s=time.perf_counter() - t0, epocas=int(m.n_iter_[0]), mejor_epoca=np.nan,
                    parametros_entrenables=7, parametros_totales=7)
        prob = m.predict_proba(d["X_val_s"])[:, 1]
        fila["latencia_ms"] = latencia_ms(lambda x: m.predict_proba(x), d["X_val_s"][:1])
        return fila, prob, m, None
    if cond == "C2_MLP":
        torch.manual_seed(semilla)
        m = MLP()
    else:
        t0 = time.perf_counter()
        c, s = iniciar_rbf(d["X_ent_s"], semilla)
        t_init = time.perf_counter() - t0
        torch.manual_seed(semilla)
        m = RBF(c, s, adaptativa=(cond == "C4_RBF_adapt"))
    try:
        info = entrenar_red(m, X_ent, y_ent, X_val, y_val, semilla)
    except FloatingPointError as e:
        fila.update(estado="fallo", nota=str(e))
        return fila, None, m, None
    with torch.no_grad():
        prob = torch.sigmoid(m(X_val)).numpy()
        lat = latencia_ms(lambda x: m(x), X_val[:1])
    fila.update(t_entrenamiento_s=info["t_entrenamiento_s"] + t_init, epocas=info["epocas"],
                mejor_epoca=info["mejor_epoca"], parametros_entrenables=n_parametros(m),
                parametros_totales=n_parametros(m, False) + sum(b.numel() for b in m.buffers()),
                latencia_ms=lat)
    if t_init:
        fila["nota"] = f"k-means {t_init:.2f} s incluido en el tiempo"
    return fila, prob, m, info["curva"]


def curva_respuesta_sueno(modelo, cond, d, puntos=60):
    """P(aprueba) al variar las horas de sueño, con las demás variables en su
    media de entrenamiento (dependencia parcial simple)."""
    base = d["X_ent"].mean(0)
    S = np.linspace(4, 10, puntos)
    Xg = np.tile(base, (puntos, 1)).astype(np.float32)
    Xg[:, 5] = S
    Xs = d["esc"].transform(Xg).astype(np.float32)
    if cond == "C1_LR":
        p = modelo.predict_proba(Xs)[:, 1]
    else:
        with torch.no_grad():
            p = torch.sigmoid(modelo(torch.tensor(Xs))).numpy()
    verdad = 1 / (1 + np.exp(-prob_latente_z(*[Xg[:, i] for i in range(6)])))
    return S, p, verdad
