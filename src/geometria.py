"""Fase 2, objetivo O2. Base de análisis con descriptores geométricos.

Parte del conjunto consolidado y toma latencia, subida y bajada de las matrices
de la campaña (Datos Lifimax.txt, idénticas al notebook Practica1.ipynb). La
única diferencia con lifimax_v1.csv es la subida de E y H a 72 cm con un PC.
"""
import numpy as np
import pandas as pd

from .rutas import ALTURA_EMISOR, CENTRO, DATASET, DATASET_V2
from .verificar import leer_txt

LLAVE = ["altura_cm", "usuarios", "punto", "pc"]
VARIABLES = ["latencia_ms", "subida_mbps", "bajada_mbps"]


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


def construir_base() -> pd.DataFrame:
    v1 = pd.read_csv(DATASET)
    txt = leer_txt()
    base = v1.drop(columns=VARIABLES).merge(txt, on=LLAVE, how="left", validate="1:1")
    assert base[VARIABLES].notna().all().all(), "Hay mediciones sin valor en las matrices"
    for nombre, valores in descriptores(base["x_cm"], base["y_cm"], base["altura_cm"]).items():
        base[nombre] = valores
    base["zona"] = zona(base["radial_cm"])
    base["cumple_50mbps"] = base["subida_mbps"] >= 50.0
    base.to_csv(DATASET_V2, index=False)
    return base


if __name__ == "__main__":
    b = construir_base()
    print(f"{len(b)} registros con descriptores -> {DATASET_V2}")
