"""Rutas del repositorio y convenciones de la malla de medición."""
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
RAW = RAIZ / "data" / "raw"
PROCESSED = RAIZ / "data" / "processed"
RESULTS = RAIZ / "results"
MEMORIA = RAIZ / "memoria"
FIGURES = MEMORIA / "figuras"
TABLAS = MEMORIA / "tablas"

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


# Fases 2 a 4. La base de análisis usa los valores del notebook de la campaña.
NOTEBOOK = RAW / "Practica1.ipynb"
DATASET_V2 = PROCESSED / "lifimax_v2.csv"
SINTETICO = PROCESSED / "lifimax_sintetico_v1.csv"
SALIDA_SINTETICO = RESULTS / "sintetico"
EXCEL_SINTETICO = SALIDA_SINTETICO / "lifimax_sintetico_v1.xlsx"

ALTURA_EMISOR = 230.0  # cm sobre el piso, sobre el punto E
CENTRO = (75.0, 75.0)  # posición del punto E en la malla, en cm
UMBRAL_SUBIDA = 50.0  # Mbit/s, tasa experimentada en subida, ITU-R M.2410
UMBRAL_BAJADA = 100.0  # Mbit/s, tasa experimentada en bajada, ITU-R M.2410
UMBRAL_LATENCIA = 4.0  # ms, latencia de plano de usuario eMBB, ITU-R M.2410
SEMILLA = 2026
