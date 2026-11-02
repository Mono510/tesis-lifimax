"""Fase 2, objetivo específico 2. Caracterización espacial del enlace e inequidad.

Entrega correlaciones, ANOVA, índice de Jain y la posición de cada variable frente a su
valor de referencia. Jain se controla contra los valores publicados en LATINCOM.
"""
import numpy as np
import pandas as pd
from scipy import stats

from .rutas import REFERENCIA_BAJADA, REFERENCIA_SUBIDA

ALTURAS = [0, 72, 145]
PUBLICADO_JAIN = {"bajada_mbps": {0: 0.838, 72: 0.712, 145: 0.604},
                  "subida_mbps": {0: 0.74, 145: 0.585}}


def jain(x) -> float:
    x = np.asarray(x, float)
    return float(x.sum() ** 2 / (len(x) * (x ** 2).sum()))


def correlaciones(df: pd.DataFrame) -> pd.DataFrame:
    filas = []
    for usuarios in (1, 2):
        t = df[df["usuarios"] == usuarios]
        for x in ("radial_cm", "altura_cm", "d_cm", "phi_grados", "lux", "latencia_ms"):
            for y in ("subida_mbps", "bajada_mbps"):
                r, p = stats.pearsonr(t[x], t[y])
                filas.append({"usuarios": usuarios, "descriptor": x, "variable": y,
                              "pearson_r": r, "valor_p": p})
    return pd.DataFrame(filas)


def anova(df: pd.DataFrame) -> pd.DataFrame:
    filas = []
    for variable in ("subida_mbps", "bajada_mbps", "latencia_ms"):
        for factor in ("altura_cm", "usuarios", "zona"):
            grupos = [g[variable].values for _, g in df.groupby(factor)]
            f, p = stats.f_oneway(*grupos)
            filas.append({"variable": variable, "factor": factor, "F": f, "valor_p": p})
    return pd.DataFrame(filas)


def equidad(df: pd.DataFrame) -> pd.DataFrame:
    """Jain sobre la malla por altura, y Jain punto a punto entre los dos PC."""
    filas = []
    for usuarios in (1, 2):
        for altura in ALTURAS:
            t = df[(df["usuarios"] == usuarios) & (df["altura_cm"] == altura)]
            for variable in ("subida_mbps", "bajada_mbps"):
                publicado = PUBLICADO_JAIN[variable].get(altura) if usuarios == 2 else None
                entre_pc = np.nan
                if usuarios == 2:
                    entre_pc = t.groupby("punto")[variable].apply(jain).mean()
                filas.append({"usuarios": usuarios, "altura_cm": altura, "variable": variable,
                              "jain_malla": jain(t[variable]), "jain_entre_pc_medio": entre_pc,
                              "publicado": publicado})
    return pd.DataFrame(filas)


def referencia(df: pd.DataFrame) -> pd.DataFrame:
    """Cuántos registros superan cada valor de referencia. La latencia no se contrasta."""
    filas = []
    for variable, valor in (("subida_mbps", REFERENCIA_SUBIDA), ("bajada_mbps", REFERENCIA_BAJADA)):
        supera = df[variable] >= valor
        filas.append({"variable": variable, "referencia": valor,
                      "registros_que_superan": int(supera.sum()), "registros": len(df),
                      "porcentaje": 100 * supera.mean(), "media": df[variable].mean(),
                      "desviacion": df[variable].std(),
                      "coef_variacion": df[variable].std() / df[variable].mean()})
    return pd.DataFrame(filas)


def cobertura(df: pd.DataFrame) -> pd.DataFrame:
    """Subida medida dentro y fuera del cono declarado por el fabricante."""
    return (df.groupby("dentro_cobertura", as_index=False)
            .agg(registros=("subida_mbps", "size"), subida_media=("subida_mbps", "mean"),
                 subida_min=("subida_mbps", "min"), subida_max=("subida_mbps", "max")))


def por_zona(df: pd.DataFrame) -> pd.DataFrame:
    return (df.groupby(["usuarios", "altura_cm", "zona"], as_index=False)
            .agg(subida_mbps=("subida_mbps", "mean"), bajada_mbps=("bajada_mbps", "mean"),
                 latencia_ms=("latencia_ms", "mean"), lux=("lux", "mean")))


def caracterizar(df: pd.DataFrame) -> dict:
    return {"correlaciones": correlaciones(df), "anova": anova(df), "equidad": equidad(df),
            "referencia": referencia(df), "cobertura": cobertura(df), "por_zona": por_zona(df)}
