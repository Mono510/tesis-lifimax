"""Fase 5, objetivos específicos 6 y 7. Compara estrategias con un protocolo común.

Cada estrategia resuelve la regresión de la subida y su clasificación respecto de los
50 Mbit/s de referencia, con las mismas particiones, entradas y semillas. Toda partición
respeta la unidad experimental, y el modelo físico-empírico se recalibra en cada pliegue
sin las mediciones retenidas, de modo que estas no intervienen en ninguna etapa previa.

Cuatro esquemas miden la generalización: pliegues agrupados por unidad, retención de altura,
de posición y de anillo. Los hiperparámetros se eligen con un ciclo interno que nunca ve el
pliegue externo. Hay solo 11 casos positivos, así que los intervalos remuestrean las unidades
experimentales y son los que deciden si una diferencia es real.
"""
import time
import zlib

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import rankdata
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, matthews_corrcoef,
                             roc_auc_score)
from sklearn.model_selection import GroupKFold, KFold, StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .modelo_fisico import ALTURAS, calibrar, metricas
from .rutas import REFERENCIA_SUBIDA, SEMILLA
from .sintetico import N_FILAS, pesos_importancia, posiciones_continuas, simular

LINEA_BASE, BOSQUE, PERCEPTRON = "línea base", "bosque aleatorio", "perceptrón multicapa"
MODELOS = (LINEA_BASE, BOSQUE, PERCEPTRON)
MODELO_SELECCIONADO = BOSQUE
GEOMETRIA = ["radial_cm", "altura_cm", "d_cm", "phi_grados"]
SIN_COORDENADAS, REFERENCIA = "sin coordenadas", "referencia"
CONFIGURACIONES = {
    "solo iluminancia": ["lux"],
    "solo latencia": ["latencia_ms"],
    "iluminancia y latencia": ["lux", "latencia_ms"],
    SIN_COORDENADAS: ["lux", "latencia_ms", "usuarios"],
    REFERENCIA: ["lux", "latencia_ms", "usuarios"] + GEOMETRIA,
}
SINTETICOS, MEDICIONES = "sintéticos ponderados", "solo mediciones"
SIN_PONDERAR = "sintéticos sin ponderar"
UNIDAD, ALTURA, POSICION, ANILLO = "unidad", "altura", "posición", "anillo"
ESQUEMAS = (UNIDAD, ALTURA, POSICION, ANILLO)
REPETICIONES = 5
REPETICIONES_IMPORTANCIA = 3
BOOTSTRAP = 2000
PERMUTACIONES = 20
PLIEGUES = 5
PLIEGUES_INTERNOS = 3
ARBOLES, ARBOLES_INTERNOS = 300, 60
FILAS_CICLO_INTERNO = 800
GRILLAS = {
    LINEA_BASE: [{}],
    # Hoja mínima como fracción: 20, 50 y 100 filas con 4.000 sintéticos.
    BOSQUE: [{"min_samples_leaf": h} for h in (0.005, 0.0125, 0.025)],
    PERCEPTRON: [{"hidden_layer_sizes": c, "alpha": a} for c in ((8,), (16,)) for a in (0.01, 0.1, 1.0)],
}
INTERPRETABILIDAD = {
    LINEA_BASE: "Alta: cada coeficiente se lee directamente.",
    BOSQUE: "Media: permite medir la importancia de cada variable.",
    PERCEPTRON: "Baja: solo se interpreta con técnicas externas.",
}
METRICAS = ("R2", "MAE", "AUC_PR", "MCC")


def tubo(estimador, escalar: bool = True) -> Pipeline:
    pasos = [("escala", StandardScaler())] if escalar else []
    return Pipeline(pasos + [("modelo", estimador)])


def construir(modelo: str, n: int, semilla: int, hiper: dict, arboles: int = ARBOLES) -> tuple:
    if modelo == LINEA_BASE:
        return tubo(LinearRegression()), tubo(LogisticRegression(max_iter=2000))
    if modelo == BOSQUE:
        comunes = dict(n_estimators=arboles, random_state=semilla, n_jobs=-1, **hiper)
        return (tubo(RandomForestRegressor(**comunes), escalar=False),
                tubo(RandomForestClassifier(**comunes), escalar=False))
    # La detención temprana separa un 10 %, que con pocas mediciones serían cinco filas.
    grande = n >= 500
    comunes = dict(early_stopping=grande, solver="adam" if grande else "lbfgs",
                   max_iter=400 if grande else 2000, random_state=semilla, **hiper)
    return tubo(MLPRegressor(**comunes)), tubo(MLPClassifier(**comunes))


def peso_de_clase(clase: np.ndarray) -> np.ndarray:
    positivos = max(clase.mean(), 1e-9)
    return np.where(clase, 0.5 / positivos, 0.5 / max(1 - positivos, 1e-9))


def entrenar(modelo: str, columnas, base: pd.DataFrame, pesos, semilla: int, hiper: dict) -> tuple:
    regresor, clasificador = construir(modelo, len(base), semilla, hiper)
    y = base["subida_mbps"].values
    clase = y >= REFERENCIA_SUBIDA
    regresor.fit(base[columnas], y, modelo__sample_weight=pesos)
    if clase.min() == clase.max():
        return regresor, float(clase[0])
    clasificador.fit(base[columnas], clase, modelo__sample_weight=pesos * peso_de_clase(clase))
    return regresor, clasificador


def predecir(regresor, clasificador, prueba: pd.DataFrame, columnas) -> tuple:
    pred = regresor.predict(prueba[columnas])
    if isinstance(clasificador, float):
        return pred, np.full(len(prueba), clasificador)
    return pred, clasificador.predict_proba(prueba[columnas])[:, 1]


def elegir_hiper(modelo: str, columnas, base: pd.DataFrame, pesos, semilla: int, grupos=None) -> dict:
    """Ciclo interno de la validación anidada: minimiza el error absoluto en la regresión."""
    grilla = GRILLAS[modelo]
    if len(grilla) == 1:
        return grilla[0]
    if len(base) > FILAS_CICLO_INTERNO:
        indice = np.random.default_rng(semilla).choice(len(base), FILAS_CICLO_INTERNO, replace=False)
        base, pesos = base.iloc[indice], pesos[indice]
    divisor = GroupKFold(PLIEGUES_INTERNOS) if grupos is not None else KFold(
        PLIEGUES_INTERNOS, shuffle=True, random_state=semilla)
    pliegues = list(divisor.split(base, groups=grupos[:len(base)] if grupos is not None else None))
    y = base["subida_mbps"].values

    def error(hiper) -> float:
        total = 0.0
        for tr, va in pliegues:
            regresor, _ = construir(modelo, len(tr), semilla, hiper, arboles=ARBOLES_INTERNOS)
            regresor.fit(base.iloc[tr][columnas], y[tr], modelo__sample_weight=pesos[tr])
            total += np.average(np.abs(y[va] - regresor.predict(base.iloc[va][columnas])),
                                weights=pesos[va])
        # Con pocas filas varias opciones dan el mismo modelo: redondear resuelve el empate.
        return round(total, 6)

    return min(grilla, key=error)


def particiones(reales: pd.DataFrame, esquema: str) -> list:
    if esquema == UNIDAD:
        clase = reales["subida_mbps"].values >= REFERENCIA_SUBIDA
        divisor = StratifiedGroupKFold(PLIEGUES, shuffle=True, random_state=SEMILLA)
        return [(f"pliegue {i}", np.isin(np.arange(len(reales)), te))
                for i, (_, te) in enumerate(divisor.split(reales, clase, reales["unidad"]))]
    columna = {ALTURA: "altura_cm", POSICION: "punto", ANILLO: "zona"}[esquema]
    return [(str(v), (reales[columna] == v).values) for v in sorted(reales[columna].unique())]


def evaluar_pliegue(reales, esquema, pliegue, fuera, repeticiones, configuraciones) -> tuple:
    tr, te = reales[~fuera], reales[fuera]
    semilla = SEMILLA + zlib.crc32(f"{esquema}{pliegue}".encode()) % 100_000
    filas, elegidos = [], []

    def evaluar(regimen, configuracion, modelo, repeticion, base, pesos, hiper):
        columnas = CONFIGURACIONES[configuracion]
        ajustados = entrenar(modelo, columnas, base, pesos, semilla + repeticion, hiper)
        pred, puntaje = predecir(*ajustados, te, columnas)
        filas.append(pd.DataFrame({
            "esquema": esquema, "regimen": regimen, "configuracion": configuracion, "modelo": modelo,
            "repeticion": repeticion, "registro": te["registro"].values, "pred": pred,
            "puntaje": puntaje}))

    unos = np.ones(len(tr))
    for configuracion in configuraciones:
        for modelo in MODELOS:
            hiper = elegir_hiper(modelo, CONFIGURACIONES[configuracion], tr, unos, semilla,
                                 grupos=tr["unidad"].values)
            evaluar(MEDICIONES, configuracion, modelo, 0, tr, unos, hiper)
            elegidos.append({"regimen": MEDICIONES, "modelo": modelo, "hiper": str(hiper)})

    sim = calibrar(tr)
    hiper_sintetico = {}
    for repeticion in range(repeticiones):
        rng = np.random.default_rng(semilla + repeticion)
        sint = simular(sim, posiciones_continuas(N_FILAS, rng), rng)
        pesos = pesos_importancia(sint, reales)
        for configuracion in configuraciones:
            for modelo in MODELOS:
                clave = (configuracion, modelo)
                if clave not in hiper_sintetico:
                    hiper_sintetico[clave] = elegir_hiper(modelo, CONFIGURACIONES[configuracion], sint,
                                                          pesos, semilla)
                    elegidos.append({"regimen": SINTETICOS, "modelo": modelo,
                                     "hiper": str(hiper_sintetico[clave])})
                evaluar(SINTETICOS, configuracion, modelo, repeticion, sint, pesos, hiper_sintetico[clave])
                if esquema == ALTURA and modelo == MODELO_SELECCIONADO and configuracion in (SIN_COORDENADAS, REFERENCIA):
                    evaluar(SIN_PONDERAR, configuracion, modelo, repeticion, sint, np.ones(len(sint)),
                            hiper_sintetico[clave])
    return pd.concat(filas, ignore_index=True), elegidos


def predicciones(reales: pd.DataFrame, repeticiones: int, esquemas, configuraciones) -> tuple:
    tareas = [(e, p, f) for e in esquemas for p, f in particiones(reales, e)]
    partes = Parallel(n_jobs=-1)(delayed(evaluar_pliegue)(reales, e, p, f, repeticiones, configuraciones)
                                 for e, p, f in tareas)
    elegidos = pd.DataFrame([f for _, lista in partes for f in lista])
    tabla = (elegidos.groupby(["regimen", "modelo", "hiper"]).size().reset_index(name="veces")
             .sort_values(["regimen", "modelo", "veces"], ascending=[True, True, False]))
    return pd.concat([t for t, _ in partes], ignore_index=True), tabla


def fila_metricas(y, pred, puntaje) -> dict:
    cierto = y >= REFERENCIA_SUBIDA
    clase = puntaje >= 0.5
    return {**metricas(y, pred), "AUC_PR": average_precision_score(cierto, puntaje),
            "exactitud_balanceada": balanced_accuracy_score(cierto, clase),
            "MCC": matthews_corrcoef(cierto, clase), "AUC": roc_auc_score(cierto, puntaje)}


def resumen(reales: pd.DataFrame, t: pd.DataFrame) -> pd.DataFrame:
    """Métricas por repetición, promediadas. La desviación refleja el sorteo sintético."""
    y = reales.set_index("registro")["subida_mbps"]
    llave = ["esquema", "regimen", "configuracion", "modelo"]
    filas = []
    for clave, g in t.groupby(llave + ["repeticion"]):
        filas.append(dict(zip(llave + ["repeticion"], clave),
                          **fila_metricas(y.loc[g["registro"]].values, g["pred"].values,
                                          g["puntaje"].values)))
    r = pd.DataFrame(filas)
    media = r.groupby(llave, as_index=False).mean(numeric_only=True).drop(columns="repeticion")
    desv = r.groupby(llave, as_index=False)[["MAE", "AUC_PR"]].std()
    return media.assign(MAE_desv=desv["MAE"], AUC_PR_desv=desv["AUC_PR"])


def auc_pr_rapido(cierto, s) -> float:
    if cierto.sum() == 0:
        return np.nan
    c = cierto[np.argsort(-s, kind="mergesort")]
    precision = np.cumsum(c) / np.arange(1, len(c) + 1)
    return (precision * c).sum() / c.sum()


def mcc_rapido(cierto, clase) -> float:
    vp, vn = (cierto & clase).sum(), (~cierto & ~clase).sum()
    fp, fn = (~cierto & clase).sum(), (cierto & ~clase).sum()
    d = float(vp + fp) * (vp + fn) * (vn + fp) * (vn + fn)
    return (vp * vn - fp * fn) / np.sqrt(d) if d > 0 else 0.0


def metricas_rapidas(y, p, cierto, s) -> tuple:
    return (1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum(), np.abs(y - p).mean(),
            auc_pr_rapido(cierto, s), mcc_rapido(cierto, s >= 0.5))


def remuestreos(reales: pd.DataFrame, n: int) -> list:
    """Remuestrea unidades experimentales: los dos PC de un punto van siempre juntos."""
    rng = np.random.default_rng(SEMILLA)
    grupos = [np.where(reales["unidad"].values == u)[0] for u in reales["unidad"].unique()]
    return [np.concatenate([grupos[i] for i in rng.integers(0, len(grupos), len(grupos))])
            for _ in range(n)]


def intervalos(reales: pd.DataFrame, t: pd.DataFrame, n: int = BOOTSTRAP) -> dict:
    """Intervalos al 95 % del promedio de predicciones de cada combinación, y sus diferencias."""
    y = reales["subida_mbps"].values
    cierto = y >= REFERENCIA_SUBIDA
    indices = remuestreos(reales, n)
    muestras, filas = {}, []
    for clave, g in t.groupby(["esquema", "regimen", "configuracion", "modelo"]):
        m = g.groupby("registro")[["pred", "puntaje"]].mean().reindex(reales["registro"])
        p, s = m["pred"].values, m["puntaje"].values
        muestras[clave] = np.array([metricas_rapidas(y[i], p[i], cierto[i], s[i]) for i in indices])
        bajo, alto = np.nanpercentile(muestras[clave], [2.5, 97.5], axis=0)
        punto = metricas_rapidas(y, p, cierto, s)
        fila = dict(zip(("esquema", "regimen", "configuracion", "modelo"), clave))
        for i, nombre in enumerate(METRICAS):
            fila.update({nombre: punto[i], f"{nombre}_bajo": bajo[i], f"{nombre}_alto": alto[i]})
        filas.append(fila)

    def diferencia(a, b) -> dict:
        d = muestras[a] - muestras[b]
        bajo, alto = np.nanpercentile(d, [2.5, 97.5], axis=0)
        fila = {}
        for i, nombre in enumerate(METRICAS):
            fila.update({f"dif_{nombre}": np.nanmean(d[:, i]), f"{nombre}_bajo": bajo[i],
                         f"{nombre}_alto": alto[i], f"{nombre}_excluye_0": bool(bajo[i] > 0 or alto[i] < 0)})
        return fila

    esquemas = sorted({c[0] for c in muestras})
    entre, penalizacion, aporte, ponderacion = [], [], [], []
    for esquema in esquemas:
        for regimen in (SINTETICOS, MEDICIONES):
            for configuracion in (SIN_COORDENADAS, REFERENCIA):
                for otro in (LINEA_BASE, PERCEPTRON):
                    entre.append({"esquema": esquema, "regimen": regimen, "configuracion": configuracion,
                                  "frente_a": otro,
                                  **diferencia((esquema, regimen, configuracion, BOSQUE),
                                               (esquema, regimen, configuracion, otro))})
            for modelo in MODELOS:
                penalizacion.append({"esquema": esquema, "regimen": regimen, "modelo": modelo,
                                     **diferencia((esquema, regimen, REFERENCIA, modelo),
                                                  (esquema, regimen, SIN_COORDENADAS, modelo))})
        for configuracion in (SIN_COORDENADAS, REFERENCIA):
            for modelo in MODELOS:
                aporte.append({"esquema": esquema, "configuracion": configuracion, "modelo": modelo,
                               **diferencia((esquema, SINTETICOS, configuracion, modelo),
                                            (esquema, MEDICIONES, configuracion, modelo))})
            clave = (esquema, SIN_PONDERAR, configuracion, MODELO_SELECCIONADO)
            if clave in muestras:
                ponderacion.append({"esquema": esquema, "configuracion": configuracion,
                                    **diferencia((esquema, SINTETICOS, configuracion, MODELO_SELECCIONADO),
                                                 clave)})
    return {"intervalos": pd.DataFrame(filas), "entre_modelos": pd.DataFrame(entre),
            "penalizacion": pd.DataFrame(penalizacion), "aporte_sinteticos": pd.DataFrame(aporte),
            "ponderacion": pd.DataFrame(ponderacion)}


def desglose(reales: pd.DataFrame, t: pd.DataFrame) -> pd.DataFrame:
    """Desempeño por carga y altura en mediciones retenidas, promediando sorteos."""
    m = (t[(t["esquema"] == ALTURA) & (t["regimen"] == SINTETICOS)]
         .groupby(["configuracion", "modelo", "registro"], as_index=False)[["pred", "puntaje"]].mean()
         .merge(reales[["registro", "usuarios", "altura_cm", "subida_mbps"]], on="registro"))
    filas = []
    for corte, columna in (("usuarios", "usuarios"), ("altura", "altura_cm")):
        for clave, g in m.groupby(["configuracion", "modelo", columna]):
            y = g["subida_mbps"].values
            cierto = y >= REFERENCIA_SUBIDA
            filas.append({"corte": corte, "valor": clave[2], "configuracion": clave[0], "modelo": clave[1],
                          "registros": len(g), "sobre_50": int(cierto.sum()), **metricas(y, g["pred"]),
                          "AUC_PR": auc_pr_rapido(cierto, g["puntaje"].values)})
    return pd.DataFrame(filas).sort_values(["corte", "valor", "configuracion", "modelo"])


def importancia_repeticion(reales, sim_parcial, repeticion, configuraciones) -> list:
    """Cambio de error y de AUC-PR al permutar cada variable en la altura retenida."""
    bases, pesos = {}, {}
    rng = np.random.default_rng(SEMILLA + 300 + repeticion)
    for h, s in sim_parcial.items():
        bases[h] = simular(s, posiciones_continuas(N_FILAS, rng), rng)
        pesos[h] = pesos_importancia(bases[h], reales)
    y = np.concatenate([reales.loc[reales["altura_cm"] == h, "subida_mbps"].values for h in bases])
    cierto = y >= REFERENCIA_SUBIDA
    filas = []
    # El bosque va primero para que sus permutaciones no cambien al sumar los otros modelos.
    for modelo in (MODELO_SELECCIONADO, *[m for m in MODELOS if m != MODELO_SELECCIONADO]):
        hiper = GRILLAS[modelo][min(1, len(GRILLAS[modelo]) - 1)]
        for configuracion in configuraciones:
            columnas = CONFIGURACIONES[configuracion]
            ajustados = {h: entrenar(modelo, columnas, b, pesos[h], SEMILLA + repeticion, hiper)
                         for h, b in bases.items()}

            def puntuar(cambiar=None) -> tuple:
                p, s = [], []
                for h, (regresor, clasificador) in ajustados.items():
                    te = reales[reales["altura_cm"] == h].copy()
                    if cambiar is not None:
                        te[cambiar] = rng.permutation(te[cambiar].values)
                    pred, puntaje = predecir(regresor, clasificador, te, columnas)
                    p.append(pred)
                    s.append(puntaje)
                return np.abs(y - np.concatenate(p)).mean(), auc_pr_rapido(cierto, np.concatenate(s))

            mae_base, auc_base = puntuar()
            for columna in columnas:
                valores = np.array([puntuar(columna) for _ in range(PERMUTACIONES)])
                filas.append({"modelo": modelo, "configuracion": configuracion, "variable": columna,
                              "aumento_MAE": valores[:, 0].mean() - mae_base,
                              "caida_AUC_PR": auc_base - valores[:, 1].mean()})
    return filas


def importancia(reales: pd.DataFrame, repeticiones: int = REPETICIONES_IMPORTANCIA) -> pd.DataFrame:
    sim_parcial = {h: calibrar(reales[reales["altura_cm"] != h]) for h in ALTURAS}
    partes = Parallel(n_jobs=-1)(delayed(importancia_repeticion)(reales, sim_parcial, r,
                                                                 (SIN_COORDENADAS, REFERENCIA))
                                 for r in range(repeticiones))
    t = pd.DataFrame([f for parte in partes for f in parte])
    return (t.groupby(["modelo", "configuracion", "variable"], as_index=False).mean()
            .sort_values(["modelo", "configuracion", "aumento_MAE"], ascending=[True, True, False]))


def confusion(reales: pd.DataFrame, t: pd.DataFrame) -> pd.DataFrame:
    """Matriz de confusión respecto de la referencia en retención de altura, con el puntaje promedio."""
    m = (t[(t["esquema"] == ALTURA) & (t["regimen"] == SINTETICOS)]
         .groupby(["configuracion", "modelo", "registro"], as_index=False)["puntaje"].mean()
         .merge(reales[["registro", "subida_mbps"]], on="registro"))
    filas = []
    for (configuracion, modelo), g in m.groupby(["configuracion", "modelo"]):
        cierto, clase = g["subida_mbps"].values >= REFERENCIA_SUBIDA, g["puntaje"].values >= 0.5
        filas.append({"configuracion": configuracion, "modelo": modelo, "VP": int((cierto & clase).sum()),
                      "FN": int((cierto & ~clase).sum()), "FP": int((~cierto & clase).sum()),
                      "VN": int((~cierto & ~clase).sum())})
    return pd.DataFrame(filas)


def costo(reales: pd.DataFrame) -> pd.DataFrame:
    """Tiempos sobre 4.000 filas sintéticas, con la configuración de referencia."""
    rng = np.random.default_rng(SEMILLA)
    base = simular(calibrar(reales), posiciones_continuas(N_FILAS, rng), rng)
    pesos = pesos_importancia(base, reales)
    columnas = CONFIGURACIONES[REFERENCIA]
    filas = []
    for modelo in MODELOS:
        hiper = GRILLAS[modelo][min(1, len(GRILLAS[modelo]) - 1)]
        inicio = time.perf_counter()
        ajustados = entrenar(modelo, columnas, base, pesos, SEMILLA, hiper)
        entrenamiento = time.perf_counter() - inicio
        inicio = time.perf_counter()
        predecir(*ajustados, base, columnas)
        filas.append({"modelo": modelo, "entrenamiento_s": entrenamiento,
                      "prediccion_ms_por_1000": 1e6 * (time.perf_counter() - inicio) / len(base),
                      "interpretabilidad": INTERPRETABILIDAD[modelo]})
    return pd.DataFrame(filas)


def comparar(reales: pd.DataFrame, repeticiones: int = REPETICIONES, esquemas=ESQUEMAS,
             configuraciones=tuple(CONFIGURACIONES),
             repeticiones_importancia: int = REPETICIONES_IMPORTANCIA) -> dict:
    t, hiper = predicciones(reales, repeticiones, esquemas, configuraciones)
    return {"resumen": resumen(reales, t), **intervalos(reales, t), "desglose": desglose(reales, t),
            "hiperparametros": hiper, "costo": costo(reales),
            "importancia": importancia(reales, repeticiones_importancia),
            "confusion": confusion(reales, t), "predicciones": t}
