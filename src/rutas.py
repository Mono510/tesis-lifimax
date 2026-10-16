"""Rutas del repositorio y convenciones de la malla de medición."""
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
RAW = RAIZ / "data" / "raw"
PROCESSED = RAIZ / "data" / "processed"
RESULTS = RAIZ / "results"
FIGURES = RAIZ / "figures"

EXCEL = RAW / "Datos_LiFiMAX_organizados.xlsx"
TXT = RAW / "Datos Lifimax.txt"
CAPTURAS = RAW / "capturas"
DATASET = PROCESSED / "lifimax_v1.csv"

# Malla de 3x3 puntos separados 75 cm. Fila 1 = A, B, C (y=0), Fila 2 = D, E, F,
# Fila 3 = G, H, I. Columna 1 en x=0. El emisor está sobre el punto central E.
PUNTOS = "ABCDEFGHI"


def punto_desde_celda(fila: int, col: int) -> str:
    """Convierte la nomenclatura F#C# de capturas y mapas de calor al punto A-I."""
    return PUNTOS[(fila - 1) * 3 + (col - 1)]
