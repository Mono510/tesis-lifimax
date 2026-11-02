"""Fase 2, objetivo específico 2. Base de análisis con descriptores geométricos.

Parte del conjunto consolidado, que conserva los valores de la planilla, y agrega los
descriptores del enlace. No corrige ninguna medición.
"""
import numpy as np
import pandas as pd

from .rutas import (ALTURA_EMISOR, CENTRO, DATASET, DATASET_V2, RADIO_COBERTURA, REFERENCIA_SUBIDA,
                    SEPARACION_COBERTURA)


def descriptores(x, y, altura) -> dict:
    """Geometría del enlace. Emisor y receptor son paralelos al piso, así que psi = phi."""
    x, y, altura = np.asarray(x, float), np.asarray(y, float), np.asarray(altura, float)
    radial = np.hypot(x - CENTRO[0], y - CENTRO[1])
    vertical = ALTURA_EMISOR - altura
    d = np.hypot(radial, vertical)
    phi = np.degrees(np.arctan2(radial, vertical))
    return {"radial_cm": radial, "d_cm": d, "phi_grados": phi, "psi_grados": phi,
            "cos_phi": vertical / d}


def zona(radial) -> np.ndarray:
    """Centro, borde o esquina, cortando a mitad de camino entre los radios de la malla."""
    return np.select([np.asarray(radial) < 37.5, np.asarray(radial) < 90.5],
                     ["centro", "borde"], "esquina")


def dentro_de_cobertura(radial, altura) -> np.ndarray:
    """Indica si el punto cae dentro del cono de cobertura que declara el fabricante."""
    separacion = ALTURA_EMISOR - np.asarray(altura, float)
    return np.asarray(radial) <= np.interp(separacion, SEPARACION_COBERTURA, RADIO_COBERTURA)


def agregar_geometria(t: pd.DataFrame) -> pd.DataFrame:
    t = t.copy()
    for nombre, valores in descriptores(t["x_cm"], t["y_cm"], t["altura_cm"]).items():
        t[nombre] = valores
    t["zona"] = zona(t["radial_cm"])
    t["dentro_cobertura"] = dentro_de_cobertura(t["radial_cm"], t["altura_cm"])
    return t


def construir_base() -> pd.DataFrame:
    base = agregar_geometria(pd.read_csv(DATASET))
    base["supera_50mbps"] = base["subida_mbps"] >= REFERENCIA_SUBIDA
    base.to_csv(DATASET_V2, index=False)
    return base


if __name__ == "__main__":
    b = construir_base()
    print(f"{len(b)} registros con descriptores -> {DATASET_V2}")
