"""Fase 6, objetivo específico 8. Mapas de la tasa de subida frente a la referencia.

Los mapas usan el modelo Hill con techo libre calibrado con las 81 mediciones, que conoce la
posición. No se dibuja un mapa del predictor sin coordenadas: necesitaría campos observados de
iluminancia y latencia en todo el plano, y con campos simulados solo reproduciría el generador.

Todo se limita al cuadrado medido de 150 por 150 cm. La fracción de área sobre un umbral se
integra con la regla del punto medio sobre una cuadrícula uniforme, a cada altura y carga, y
su incertidumbre sale de remuestrear unidades experimentales y recalibrar.
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .geometria import agregar_geometria
from .modelo_fisico import (ALTURAS, ajustar_hill, ajustar_hill_ficha, hill, predecir, remuestrear_unidades)
from .rutas import REFERENCIA_SUBIDA, SEMILLA

LADO = 150.0
CELDAS = 60  # celdas de 2,5 cm por lado
UMBRALES_MAPA = (40.0, REFERENCIA_SUBIDA, 60.0)
REMUESTREOS_MAPA = 300
ALTURAS_CONTINUAS = np.arange(0, 146, 5)


def cuadricula(altura: float, usuarios: int, celdas: int = CELDAS) -> pd.DataFrame:
    """Centros de celdas uniformes en el cuadrado medido, a una altura y carga."""
    centros = (np.arange(celdas) + 0.5) * LADO / celdas
    x, y = np.meshgrid(centros, centros)
    return agregar_geometria(pd.DataFrame({"x_cm": x.ravel(), "y_cm": y.ravel(), "altura_cm": float(altura),
                                           "usuarios": usuarios}))


def parametros_remuestreados(df: pd.DataFrame, n: int = REMUESTREOS_MAPA) -> np.ndarray:
    def uno(i):
        return ajustar_hill(remuestrear_unidades(df, np.random.default_rng(SEMILLA + 500 + i)), "subida_mbps")
    return np.array(Parallel(n_jobs=-1)(delayed(uno)(i) for i in range(n)))


def campos(df: pd.DataFrame, p: np.ndarray, remuestreos: np.ndarray) -> pd.DataFrame:
    """Predicción, banda al 95 % y proporción de remuestreos sobre la referencia, por celda."""
    partes = []
    for altura in ALTURAS:
        for usuarios in (1, 2):
            g = cuadricula(altura, usuarios)
            muestras = np.array([predecir(hill, q, g) for q in remuestreos])
            g["pred"] = predecir(hill, p, g)
            g["bajo"], g["alto"] = np.percentile(muestras, [2.5, 97.5], axis=0)
            g["prob_sobre"] = (muestras >= REFERENCIA_SUBIDA).mean(axis=0)
            partes.append(g)
    return pd.concat(partes, ignore_index=True)


def fracciones(p_central, remuestreos, p_ficha, alturas=ALTURAS) -> pd.DataFrame:
    """Fracción del área del cuadrado con subida predicha sobre cada umbral."""
    filas = []
    for altura in alturas:
        for usuarios in (1, 2):
            g = cuadricula(altura, usuarios)
            central = predecir(hill, p_central, g)
            muestras = np.array([predecir(hill, q, g) for q in remuestreos])
            ficha = predecir(hill, p_ficha, g)
            for umbral in UMBRALES_MAPA:
                f = (muestras >= umbral).mean(axis=1)
                filas.append({"altura_cm": altura, "usuarios": usuarios, "umbral": umbral,
                              "fraccion": float((central >= umbral).mean()),
                              "ic_bajo": float(np.percentile(f, 2.5)), "ic_alto": float(np.percentile(f, 97.5)),
                              "fraccion_ficha": float((ficha >= umbral).mean())})
    return pd.DataFrame(filas)


def mapas(df: pd.DataFrame, n: int = REMUESTREOS_MAPA) -> dict:
    p = ajustar_hill(df, "subida_mbps")
    remuestreos = parametros_remuestreados(df, n)
    p_ficha = ajustar_hill_ficha(df, "subida_mbps")
    return {"parametros": p, "campos": campos(df, p, remuestreos),
            "area": fracciones(p, remuestreos, p_ficha),
            "area_continua": fracciones(p, remuestreos, p_ficha, ALTURAS_CONTINUAS),
            "filas_sobre": float((df["subida_mbps"] >= REFERENCIA_SUBIDA).mean())}
