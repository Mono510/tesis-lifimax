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


def diseno(t: pd.DataFrame, efectos: tuple) -> np.ndarray:
    """Matriz con intercepto y variables indicadoras; la referencia es el centro, 0 cm y un usuario."""
    zona = {z: (t["zona"] == z).values.astype(float) for z in ("borde", "esquina")}
    altura = {h: (t["altura_cm"] == h).values.astype(float) for h in (72, 145)}
    columnas = [np.ones(len(t))]
    if "zona" in efectos:
        columnas += list(zona.values())
    if "altura" in efectos:
        columnas += list(altura.values())
    if "carga" in efectos:
        columnas.append((t["usuarios"] == 2).values.astype(float))
    if "zona:altura" in efectos:
        columnas += [z * h for z in zona.values() for h in altura.values()]
    return np.column_stack(columnas)


def suma_residual(t: pd.DataFrame, y: np.ndarray, efectos: tuple) -> tuple:
    X = diseno(t, efectos)
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    residuo = y - X @ beta
    return float(residuo @ residuo), X.shape[1], residuo


def anova_factorial(df: pd.DataFrame, variable: str = "subida_mbps") -> dict:
    """ANOVA de zona, altura, carga e interacción zona-altura, con suma de cuadrados de tipo II.

    Se ajusta sobre las 54 unidades experimentales: las dos filas de una medición con dos
    usuarios se promedian, porque no son observaciones independientes. El diseño no es
    balanceado (un centro, cuatro bordes y cuatro esquinas), de ahí el tipo II.
    """
    t = df.groupby(["punto", "altura_cm", "usuarios", "zona"], as_index=False)[variable].mean()
    y = t[variable].values
    completo = ("zona", "altura", "carga", "zona:altura")
    rss, p, residuo = suma_residual(t, y, completo)
    gl_residual = len(t) - p
    comparaciones = {
        "zona": (("altura", "carga"), ("zona", "altura", "carga"), 2),
        "altura": (("zona", "carga"), ("zona", "altura", "carga"), 2),
        "carga": (("zona", "altura", "zona:altura"), completo, 1),
        "zona:altura": (("zona", "altura", "carga"), completo, 4),
    }
    filas = []
    for efecto, (sin, con, gl) in comparaciones.items():
        ss = suma_residual(t, y, sin)[0] - suma_residual(t, y, con)[0]
        f = (ss / gl) / (rss / gl_residual)
        filas.append({"efecto": efecto, "gl": gl, "gl_residual": gl_residual, "suma_cuadrados": ss, "F": f,
                      "valor_p": float(stats.f.sf(f, gl, gl_residual)), "eta2_parcial": ss / (ss + rss)})
    celdas = [g[variable].values for _, g in t.groupby(["zona", "altura_cm"])]
    supuestos = {"shapiro_p": float(stats.shapiro(residuo).pvalue),
                 "levene_p": float(stats.levene(*celdas).pvalue), "unidades": len(t)}
    return {"tabla": pd.DataFrame(filas), "supuestos": supuestos}


def equidad(df: pd.DataFrame) -> pd.DataFrame:
    """Jain sobre la malla por altura, y Jain punto a punto entre los dos PC."""
    filas = []
    for usuarios in (1, 2):
        for altura in ALTURAS:
            t = df[(df["usuarios"] == usuarios) & (df["altura_cm"] == altura)]
            for variable in ("subida_mbps", "bajada_mbps"):
                publicado = PUBLICADO_JAIN[variable].get(altura) if usuarios == 2 else None
                entre_pc = minimo_pc = np.nan
                if usuarios == 2:
                    por_punto = t.groupby("punto")[variable].apply(jain)
                    entre_pc, minimo_pc = por_punto.mean(), por_punto.min()
                filas.append({"usuarios": usuarios, "altura_cm": altura, "variable": variable,
                              "jain_malla": jain(t[variable]), "jain_entre_pc_medio": entre_pc, "jain_entre_pc_minimo": minimo_pc,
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
    return {"correlaciones": correlaciones(df), "anova": anova(df), "anova_factorial": anova_factorial(df),
            "equidad": equidad(df),
            "referencia": referencia(df), "cobertura": cobertura(df), "por_zona": por_zona(df)}
