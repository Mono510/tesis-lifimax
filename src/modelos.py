"""Fase 5, objetivos O6, O7 y O8. Compara tres estrategias con un protocolo común.

Cada estrategia resuelve la regresión de la subida y la clasificación de conformidad con
50 Mbit/s, con las mismas particiones, características y semillas. La evaluación se hace
siempre en una altura medida que no participó del entrenamiento: ni en el modelo ni en la
calibración del simulador.

Los hiperparámetros se eligieron con validación cruzada interna sobre datos sintéticos,
sin usar mediciones. Hay solo 11 casos positivos, de modo que los intervalos remuestrean
las unidades experimentales y son los que deciden si una diferencia es real.
"""
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import rankdata
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .modelo_fisico import ALTURAS, calibrar, metricas
from .rutas import SEMILLA, UMBRAL_SUBIDA
from .sintetico import (CON_GEOMETRIA, N_FILAS, REPETICIONES, SIN_POSICION, bosques,
                        posiciones_continuas, simular)

LINEA_BASE, BOSQUE, PERCEPTRON = "línea base", "bosque aleatorio", "perceptrón multicapa"
MODELOS = (LINEA_BASE, BOSQUE, PERCEPTRON)
CONFIGURACIONES = {"sin posición": SIN_POSICION, "geometría": CON_GEOMETRIA,
                   "completa": CON_GEOMETRIA + SIN_POSICION}
LIMPIO, MEDIDO = "sintéticos, altura retenida", "solo mediciones, altura retenida"
CAPAS = (64, 32)
BOOTSTRAP = 2000
PERMUTACIONES = 20
REPETICIONES_IMPORTANCIA = 3
INTERPRETABILIDAD = {
    LINEA_BASE: "Alta: cada coeficiente se lee directamente.",
    BOSQUE: "Media: permite medir la importancia de cada característica.",
    PERCEPTRON: "Baja: solo se interpreta con técnicas externas.",
}


def construir(modelo: str, n: int, semilla: int) -> tuple:
    """Regresor y clasificador. La línea base clasifica cortando su predicción en 50 Mbit/s."""
    if modelo == LINEA_BASE:
        return make_pipeline(StandardScaler(), LinearRegression()), None
    if modelo == BOSQUE:
        return bosques(semilla)
    # La detención temprana separa un 10 %, que con pocas mediciones serían cinco filas.
    grande = n >= 500
    comunes = dict(hidden_layer_sizes=CAPAS, alpha=1e-3, early_stopping=grande,
                   max_iter=400 if grande else 3000, random_state=semilla)
    return (make_pipeline(StandardScaler(), MLPRegressor(**comunes)),
            make_pipeline(StandardScaler(), MLPClassifier(**comunes)))


def entrenar(modelo: str, columnas, base: pd.DataFrame, semilla: int) -> tuple:
    regresor, clasificador = construir(modelo, len(base), semilla)
    y = base["subida_mbps"].values
    regresor.fit(base[columnas], y)
    if clasificador is not None:
        clasificador.fit(base[columnas], y >= UMBRAL_SUBIDA)
    return regresor, clasificador


def predecir(regresor, clasificador, prueba: pd.DataFrame, columnas) -> tuple:
    """Tasa, puntaje de conformidad y clase. El puntaje de la línea base es la tasa."""
    pred = regresor.predict(prueba[columnas])
    if clasificador is None:
        return pred, pred, pred >= UMBRAL_SUBIDA
    puntaje = clasificador.predict_proba(prueba[columnas])[:, 1]
    return pred, puntaje, puntaje >= 0.5


def evaluar_protocolo(reales, bases: dict, protocolo: str, repeticion: int) -> list:
    """Entrena cada modelo y configuración por altura retenida, y guarda sus predicciones."""
    filas = []
    for altura, base in bases.items():
        te = reales[reales["altura_cm"] == altura]
        for configuracion, columnas in CONFIGURACIONES.items():
            for modelo in MODELOS:
                ajustados = entrenar(modelo, columnas, base, SEMILLA + repeticion)
                pred, puntaje, clase = predecir(*ajustados, te, columnas)
                filas.append(pd.DataFrame({
                    "protocolo": protocolo, "configuracion": configuracion, "modelo": modelo,
                    "repeticion": repeticion, "registro": te["registro"].values,
                    "pred": pred, "puntaje": puntaje, "clase": clase}))
    return filas


def sinteticos_por_altura(sim_parcial: dict, repeticion: int) -> dict:
    rng = np.random.default_rng(SEMILLA + 200 + repeticion)
    return {h: simular(s, posiciones_continuas(N_FILAS, rng), rng) for h, s in sim_parcial.items()}


def predicciones(reales: pd.DataFrame, repeticiones: int = REPETICIONES) -> pd.DataFrame:
    sim_parcial = {h: calibrar(reales[reales["altura_cm"] != h]) for h in ALTURAS}
    medidos = {h: reales[reales["altura_cm"] != h] for h in ALTURAS}

    def repetir(r):
        return evaluar_protocolo(reales, sinteticos_por_altura(sim_parcial, r), LIMPIO, r)

    partes = Parallel(n_jobs=-1)(delayed(repetir)(r) for r in range(repeticiones))
    filas = [f for parte in partes for f in parte]
    filas += evaluar_protocolo(reales, medidos, MEDIDO, 0)
    return pd.concat(filas, ignore_index=True)


def fila_metricas(y, pred, puntaje, clase) -> dict:
    cierto = y >= UMBRAL_SUBIDA
    return {**metricas(y, pred), "exactitud": accuracy_score(cierto, clase),
            "precision": precision_score(cierto, clase, zero_division=0),
            "exhaustividad": recall_score(cierto, clase, zero_division=0),
            "F1": f1_score(cierto, clase, zero_division=0),
            "AUC": roc_auc_score(cierto, puntaje),
            "AUC_PR": average_precision_score(cierto, puntaje)}


def resumen(reales: pd.DataFrame, t: pd.DataFrame) -> pd.DataFrame:
    """Métricas por repetición, promediadas. La desviación refleja el sorteo sintético."""
    y = reales.set_index("registro")["subida_mbps"]
    filas = []
    for clave, g in t.groupby(["protocolo", "configuracion", "modelo", "repeticion"]):
        filas.append(dict(zip(("protocolo", "configuracion", "modelo", "repeticion"), clave),
                          **fila_metricas(y.loc[g["registro"]].values, g["pred"].values,
                                          g["puntaje"].values, g["clase"].values)))
    r = pd.DataFrame(filas)
    llave = ["protocolo", "configuracion", "modelo"]
    media = r.groupby(llave, as_index=False).mean(numeric_only=True).drop(columns="repeticion")
    desv = r.groupby(llave, as_index=False)[["R2", "AUC"]].std()
    media.insert(4, "R2_desv", desv["R2"])
    media.insert(12, "AUC_desv", desv["AUC"])
    return media


def r2_rapido(y, p) -> float:
    return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def auc_rapido(cierto, s) -> float:
    pos, neg = cierto.sum(), (~cierto).sum()
    if pos == 0 or neg == 0:
        return np.nan
    return (rankdata(s)[cierto].sum() - pos * (pos + 1) / 2) / (pos * neg)


def remuestreos(reales: pd.DataFrame, n: int) -> list:
    """Remuestrea unidades experimentales: los dos PC de un punto van siempre juntos."""
    rng = np.random.default_rng(SEMILLA)
    grupos = [np.where(reales["unidad"].values == u)[0] for u in reales["unidad"].unique()]
    return [np.concatenate([grupos[i] for i in rng.integers(0, len(grupos), len(grupos))])
            for _ in range(n)]


def intervalos(reales: pd.DataFrame, t: pd.DataFrame, n: int = BOOTSTRAP) -> dict:
    """Intervalos al 95 % del promedio de predicciones de cada combinación, y sus diferencias."""
    y = reales["subida_mbps"].values
    cierto = y >= UMBRAL_SUBIDA
    indices = remuestreos(reales, n)
    muestras, filas = {}, []
    for clave, g in t.groupby(["protocolo", "configuracion", "modelo"]):
        m = g.groupby("registro")[["pred", "puntaje"]].mean().reindex(reales["registro"])
        p, s = m["pred"].values, m["puntaje"].values
        muestras[clave] = np.array([(r2_rapido(y[i], p[i]), auc_rapido(cierto[i], s[i]))
                                    for i in indices])
        bajo, alto = np.nanpercentile(muestras[clave], [2.5, 97.5], axis=0)
        filas.append({"protocolo": clave[0], "configuracion": clave[1], "modelo": clave[2],
                      "R2": r2_rapido(y, p), "R2_ic_bajo": bajo[0], "R2_ic_alto": alto[0],
                      "AUC": auc_rapido(cierto, s), "AUC_ic_bajo": bajo[1], "AUC_ic_alto": alto[1]})

    def diferencia(a, b) -> dict:
        d = muestras[a] - muestras[b]
        bajo, alto = np.nanpercentile(d, [2.5, 97.5], axis=0)
        return {"dif_R2": np.nanmean(d[:, 0]), "dif_R2_ic_bajo": bajo[0], "dif_R2_ic_alto": alto[0],
                "significativa_R2": bool(bajo[0] > 0 or alto[0] < 0),
                "dif_AUC": np.nanmean(d[:, 1]), "dif_AUC_ic_bajo": bajo[1],
                "dif_AUC_ic_alto": alto[1],
                "significativa_AUC": bool(bajo[1] > 0 or alto[1] < 0)}

    entre_modelos, posicion = [], []
    for protocolo in (LIMPIO, MEDIDO):
        for configuracion in CONFIGURACIONES:
            for modelo in (LINEA_BASE, PERCEPTRON):
                entre_modelos.append({"protocolo": protocolo, "configuracion": configuracion,
                                      "comparacion": f"{BOSQUE} menos {modelo}",
                                      **diferencia((protocolo, configuracion, BOSQUE),
                                                   (protocolo, configuracion, modelo))})
        for modelo in MODELOS:
            posicion.append({"protocolo": protocolo, "modelo": modelo,
                             "comparacion": "completa menos sin posición",
                             **diferencia((protocolo, "completa", modelo),
                                          (protocolo, "sin posición", modelo))})
    return {"intervalos": pd.DataFrame(filas), "entre_modelos": pd.DataFrame(entre_modelos),
            "costo_posicion": pd.DataFrame(posicion)}


def fila_desglose(g: pd.DataFrame) -> dict:
    cierto = g["subida_mbps"].values >= UMBRAL_SUBIDA
    return {"registros": len(g), "positivos": int(cierto.sum()),
            **metricas(g["subida_mbps"], g["pred"]),
            "AUC": auc_rapido(cierto, g["puntaje"].values)}


def desglose(reales: pd.DataFrame, t: pd.DataFrame) -> pd.DataFrame:
    """Transferibilidad por carga y altura en mediciones no usadas, promediando sorteos."""
    m = (t[t["protocolo"] == LIMPIO].groupby(["configuracion", "modelo", "registro"], as_index=False)
         [["pred", "puntaje"]].mean()
         .merge(reales[["registro", "usuarios", "altura_cm", "subida_mbps"]], on="registro"))
    filas = []
    for corte, columna in (("usuarios", "usuarios"), ("altura", "altura_cm")):
        for clave, g in m.groupby(["configuracion", "modelo", columna]):
            filas.append({"corte": corte, "valor": clave[2], "configuracion": clave[0],
                          "modelo": clave[1], **fila_desglose(g)})
    return pd.DataFrame(filas).sort_values(["corte", "valor", "configuracion", "modelo"])


def importancia_repeticion(reales, sim_parcial, repeticion) -> list:
    """Caída de R² y AUC al permutar cada característica en la altura retenida."""
    bases = sinteticos_por_altura(sim_parcial, repeticion)
    rng = np.random.default_rng(SEMILLA + 300 + repeticion)
    y = np.concatenate([reales.loc[reales["altura_cm"] == h, "subida_mbps"].values for h in bases])
    cierto = y >= UMBRAL_SUBIDA
    filas = []
    for configuracion in ("sin posición", "completa"):
        columnas = CONFIGURACIONES[configuracion]
        ajustados = {h: entrenar(BOSQUE, columnas, b, SEMILLA + repeticion)
                     for h, b in bases.items()}

        def puntuar(cambiar=None) -> tuple:
            p, s = [], []
            for h, (regresor, clasificador) in ajustados.items():
                te = reales[reales["altura_cm"] == h].copy()
                if cambiar is not None:
                    te[cambiar] = rng.permutation(te[cambiar].values)
                pred, puntaje, _ = predecir(regresor, clasificador, te, columnas)
                p.append(pred)
                s.append(puntaje)
            return r2_rapido(y, np.concatenate(p)), auc_rapido(cierto, np.concatenate(s))

        r2_base, auc_base = puntuar()
        for columna in columnas:
            valores = np.array([puntuar(columna) for _ in range(PERMUTACIONES)])
            filas.append({"configuracion": configuracion, "caracteristica": columna,
                          "caida_R2": r2_base - valores[:, 0].mean(),
                          "caida_AUC": auc_base - valores[:, 1].mean()})
    return filas


def importancia(reales: pd.DataFrame, repeticiones: int = REPETICIONES_IMPORTANCIA) -> pd.DataFrame:
    sim_parcial = {h: calibrar(reales[reales["altura_cm"] != h]) for h in ALTURAS}
    partes = Parallel(n_jobs=-1)(delayed(importancia_repeticion)(reales, sim_parcial, r)
                                 for r in range(repeticiones))
    t = pd.DataFrame([f for parte in partes for f in parte])
    return (t.groupby(["configuracion", "caracteristica"], as_index=False).mean()
            .sort_values(["configuracion", "caida_R2"], ascending=[True, False]))


def costo(reales: pd.DataFrame) -> pd.DataFrame:
    """Tiempos en un núcleo sobre 4.000 filas sintéticas, con la configuración completa."""
    rng = np.random.default_rng(SEMILLA)
    base = simular(calibrar(reales), posiciones_continuas(N_FILAS, rng), rng)
    columnas = CONFIGURACIONES["completa"]
    filas = []
    for modelo in MODELOS:
        inicio = time.perf_counter()
        regresor, clasificador = entrenar(modelo, columnas, base, SEMILLA)
        entrenamiento = time.perf_counter() - inicio
        for m in (regresor, clasificador):
            if hasattr(m, "n_jobs"):
                m.n_jobs = 1
        inicio = time.perf_counter()
        predecir(regresor, clasificador, base, columnas)
        filas.append({"modelo": modelo, "entrenamiento_s": entrenamiento,
                      "prediccion_ms_por_1000": 1000 * (time.perf_counter() - inicio) / len(base) * 1000,
                      "interpretabilidad": INTERPRETABILIDAD[modelo]})
    return pd.DataFrame(filas)


def comparar(reales: pd.DataFrame, repeticiones: int = REPETICIONES,
             repeticiones_importancia: int = REPETICIONES_IMPORTANCIA) -> dict:
    t = predicciones(reales, repeticiones)
    return {"resumen": resumen(reales, t), **intervalos(reales, t),
            "desglose": desglose(reales, t), "costo": costo(reales),
            "importancia": importancia(reales, repeticiones_importancia)}
