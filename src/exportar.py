"""Exporta a Excel los datos sintéticos, las mediciones y su validación.

El libro es una salida de run_all.py: cada cifra sale de los módulos anteriores y no se
edita a mano. Los textos de las hojas Léeme, Modelos y Notas se definen aquí.
"""
import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from sklearn.metrics import r2_score

from .modelo_fisico import ajustar_potencia, predecir_potencia, tabla_parametros
from .modelos import BOSQUE, LIMPIO
from .rutas import EXCEL_SINTETICO, SALIDA_SINTETICO, SEMILLA, UMBRAL_LATENCIA
from .sintetico import sesgo_formula3

FUENTE = "Arial"
ENCABEZADO = PatternFill("solid", fgColor="1F3864")
COLUMNAS_DATOS = ["id", "x_cm", "y_cm", "altura_cm", "usuarios", "radial_cm", "d_cm", "phi_grados",
                  "psi_grados", "zona", "lux", "latencia_ms", "subida_mbps", "bajada_mbps",
                  "cumple_50mbps", "cumple_4ms", "origen"]

LEEME = [
    "Datos sintéticos LiFiMAX, versión 1",
    "",
    "Son observaciones simuladas, no mediciones ni personas. Cada fila representa a un usuario "
    "hipotético en una posición del recinto. La hoja Datos_reales contiene las 81 mediciones "
    "de la campaña. Nunca deben mezclarse sin conservar la columna origen.",
    "",
    "Este conjunto no recupera el que se perdió con el robo del notebook: es uno nuevo, "
    "generado con el mismo propósito del anteproyecto.",
    "",
    f"Se reproduce exactamente con: python run_all.py (semilla {SEMILLA}).",
    "",
    "Hojas",
    "Datos_sinteticos: las 4.000 observaciones simuladas.",
    "Datos_reales: las 81 mediciones con los mismos descriptores.",
    "Caracterizacion: correlaciones, ANOVA, equidad y conformidad de las mediciones.",
    "Parametros: valores calibrados del simulador y de la fórmula (3).",
    "Validacion: retención de altura y transferencia simulación a realidad.",
    "Real_vs_sintetico: comparación de distribuciones y sesgo.",
    "Anteproyecto_vs_recalculo: cada cifra preliminar frente a la recalculada.",
    "Modelos: para qué y por qué se usa cada modelo.",
    "Comparacion_modelos: desempeño de los tres modelos, intervalos y costo computacional.",
    "Costo_posicion: qué se pierde al no conocer la posición e importancia de características.",
    "Multiusuario: desempeño por carga y por altura en mediciones no usadas.",
    "Notas: puntos a considerar al redactar la memoria.",
    "",
    "Columnas de datos",
    "x_cm, y_cm: posición en la malla de 150 x 150 cm. El emisor está sobre (75, 75).",
    "altura_cm: altura del receptor sobre el piso. El emisor está a 230 cm.",
    "radial_cm, d_cm: distancia horizontal al eje del emisor y distancia al emisor.",
    "phi_grados, psi_grados: ángulos de irradiación e incidencia.",
    "cumple_50mbps, cumple_4ms: umbrales IMT-2020 de subida y latencia (ITU-R M.2410).",
]

MODELOS = [
    ("Fórmula (3), ley de potencia", "Canal físico-empírico",
     "Traducir la geometría a una tasa esperada con pocos parámetros.",
     "El equipo no entrega métricas de capa física, así que la geometría es lo único que conecta "
     "el canal con la tasa. Es la propuesta original del anteproyecto y sirve de referencia.",
     "No tiene tope: cerca del emisor predice tasas que el sistema no alcanza.",
     "Calculada, solo como comparación"),
    ("Simulador con saturación", "Canal físico-empírico",
     "Generar los datos sintéticos.",
     "Agrega el tope de tasa del equipo a la ley de potencia. Con 81 mediciones no se puede "
     "entrenar un modelo que generalice, y este permite ampliar la muestra respetando la física.",
     "Es radialmente simétrico y no explica las asimetrías reales de la sala. Debe validarse el "
     "cambio frente a la fórmula (3) con el profesor guía.",
     "Calculado y validado"),
    ("Regresión lineal y clasificador por umbral", "Línea base",
     "Fijar el desempeño mínimo que un modelo más complejo debe superar.",
     "Sin línea base no se puede afirmar que el aprendizaje automático aporta algo. Es rápida e "
     "interpretable y no puede memorizar los datos.",
     "No captura la caída no lineal con el ángulo ni la saturación.",
     "Comparada, Fase 5"),
    ("Bosque aleatorio", "Ensamble de árboles",
     "Predecir la tasa de subida y clasificar si cumple 50 Mbit/s.",
     "Es el candidato principal: captura no linealidades y umbrales sin escalar variables, funciona "
     "con pocos datos y permite medir la importancia de cada característica.",
     "No extrapola fuera del rango de entrenamiento.",
     "Comparado y seleccionado, Fase 5"),
    ("Perceptrón multicapa", "Red neuronal",
     "Comprobar si un modelo de mayor capacidad mejora el resultado.",
     "Responde la pregunta de investigación: si más capacidad no mejora la generalización, se "
     "justifica el modelo más simple con evidencia.",
     "Requiere más datos y ajuste, y es menos interpretable.",
     "Comparado, Fase 5"),
    ("Configuración sin posición (lux y latencia)", "Conjunto de características",
     "Predecir sin conocer dónde está el usuario.",
     "Es el aporte central de la tesis: el terminal mide lux y latencia sin saber su ubicación. "
     "Comparada con la configuración con geometría, cuantifica el costo de prescindir de la "
     "posición.",
     "La latencia depende de la contención de acceso, no solo del canal.",
     "Comparada, Fase 5"),
]

NOTAS = [
    ("Subida de E y H a 72 cm con un PC",
     "Se usan los valores del notebook: E=60,90 y H=55,21 Mbit/s. Las capturas de Speedtest "
     "registran E=55,21 y H=60,90."),
    ("Herramienta de medición del throughput",
     "El anteproyecto declara iperf3 UDP. Las 18 capturas disponibles son de Speedtest y coinciden "
     "con los datos. Confirmar qué se declara en la memoria."),
    ("Réplicas",
     "El anteproyecto declara cinco réplicas por punto en §1 y §3.2, y reconoce su ausencia en §4.9. "
     "Los datos traen un valor por configuración, así que el ruido del simulador incluye error de "
     "modelo."),
    ("Umbral de bajada IMT-2020",
     "ITU-R M.2410 fija 100 Mbit/s de tasa experimentada en bajada. Ningún registro lo alcanza, "
     "mientras 11 de 81 cumplen en subida. El argumento de que la subida tiene la mayor brecha no "
     "se sostiene contra ese umbral: conviene apoyar la selección en los otros criterios."),
    ("Índices de Jain publicados",
     "Los valores 0,838, 0,712 y 0,604 se reproducen exactos, pero corresponden a la bajada con dos "
     "usuarios, no a todo el conjunto."),
    ("Cambio de modelo",
     "El simulador agrega un tope de saturación que no está en la ecuación (3) del anteproyecto. "
     "Conversarlo con el profesor guía antes de incluirlo en la memoria."),
    ("Tope común",
     "Se probó un tope separado por carga y no mejoró la retención de altura. Se usa un tope común "
     "con factor de reparto. La variante se eligió con la misma retención, así que su R² es "
     "levemente optimista."),
    ("Latencia",
     "El simulador no predice la latencia en alturas retenidas (R² negativo). Coincide con el "
     "anteproyecto: se debe sobre todo a la contención de acceso. Por eso el sintético subestima "
     "los picos de latencia."),
    ("Selección del modelo",
     "El bosque aleatorio supera con claridad a la línea base, pero sus intervalos frente al "
     "perceptrón incluyen el cero en R² y AUC con sintéticos: no se puede afirmar que sea mejor. "
     "Se selecciona por interpretabilidad y mejor F1 con el mismo desempeño. El perceptrón no usa "
     "pesos de clase, así que su F1 parte en desventaja."),
    ("Hiperparámetros",
     "Se fijaron con validación cruzada interna sobre sintéticos, sin usar mediciones. Regularizar "
     "el bosque cambió las cifras de transferencia respecto de la versión anterior del Excel."),
    ("Estabilidad de la validación",
     "Hay solo 11 mediciones sobre 50 Mbit/s, así que R² y AUC cambian bastante según el sorteo. "
     "Por eso se reporta media y desviación: una corrida aislada puede dar una cifra mucho mejor o "
     "peor. El F1 depende además del corte de probabilidad de 0,5."),
    ("Malla y volumen",
     "El porcentaje sobre 50 Mbit/s del volumen continuo no es comparable directamente con el 14 %: "
     "la malla real tiene 4 de 9 puntos en esquinas, y estas pesan mucho menos en el área. "
     "La comparación justa es la fila remuestreada en la malla, que queda por debajo del valor "
     "real porque el simulador es simétrico y no alcanza los bordes medidos sobre 50 Mbit/s."),
]


def estilizar(celda, negrita=False, ajustar=False):
    celda.font = Font(name=FUENTE, size=10, bold=negrita)
    if ajustar:
        celda.alignment = Alignment(wrap_text=True, vertical="top")


def escribir_tabla(hoja, df: pd.DataFrame, fila: int) -> int:
    for j, nombre in enumerate(df.columns, start=1):
        c = hoja.cell(fila, j, nombre)
        c.font = Font(name=FUENTE, size=10, bold=True, color="FFFFFF")
        c.fill = ENCABEZADO
    for i, registro in enumerate(df.itertuples(index=False), start=fila + 1):
        for j, valor in enumerate(registro, start=1):
            if isinstance(valor, (bool, np.bool_)):
                valor = "sí" if valor else "no"
            elif isinstance(valor, np.generic):
                valor = valor.item()
            if isinstance(valor, float) and np.isnan(valor):
                valor = None
            estilizar(hoja.cell(i, j, valor))
    return fila + len(df) + 1


def anchos(hoja, df: pd.DataFrame):
    for j, nombre in enumerate(df.columns, start=1):
        muestra = df[nombre].head(50).astype(str).str.len().max()
        columna = hoja.column_dimensions[get_column_letter(j)]
        columna.width = max(columna.width or 0, min(max(len(str(nombre)), muestra) + 3, 60))


def hoja_datos(libro, nombre: str, df: pd.DataFrame):
    hoja = libro.create_sheet(nombre)
    escribir_tabla(hoja, df, 1)
    hoja.freeze_panes = "A2"
    hoja.auto_filter.ref = f"A1:{get_column_letter(df.shape[1])}{len(df) + 1}"
    anchos(hoja, df)


def hoja_tablas(libro, nombre: str, tablas: list):
    hoja = libro.create_sheet(nombre)
    fila = 1
    for titulo, df in tablas:
        df = df.round(3)
        estilizar(hoja.cell(fila, 1, titulo), negrita=True)
        fila = escribir_tabla(hoja, df, fila + 1) + 1
        anchos(hoja, df)


def hoja_texto(libro, nombre: str, encabezados: list, filas: list, ancho: list):
    hoja = libro.create_sheet(nombre)
    df = pd.DataFrame(filas, columns=encabezados)
    escribir_tabla(hoja, df, 1)
    hoja.freeze_panes = "A2"
    for j, w in enumerate(ancho, start=1):
        hoja.column_dimensions[get_column_letter(j)].width = w
        for i in range(2, len(df) + 2):
            estilizar(hoja.cell(i, j), ajustar=True)


def hoja_leeme(libro):
    hoja = libro.active
    hoja.title = "Léeme"
    hoja.column_dimensions["A"].width = 110
    titulos = {"Hojas", "Columnas de datos"}
    for i, texto in enumerate(LEEME, start=1):
        c = hoja.cell(i, 1, texto)
        estilizar(c, negrita=i == 1 or texto in titulos, ajustar=True)
    hoja["A1"].font = Font(name=FUENTE, size=13, bold=True)


def contraste(reales, carac, distribuciones, transferencia_t, resumen) -> pd.DataFrame:
    """Cada cifra preliminar del anteproyecto frente a su recálculo."""
    uno = reales[reales["usuarios"] == 1]
    equidad = carac["equidad"]
    def j(variable, altura):
        t = equidad[(equidad["usuarios"] == 2) & (equidad["variable"] == variable)]
        return t.loc[t["altura_cm"] == altura, "jain_malla"].iloc[0]
    def tr(protocolo, caracteristicas, columna):
        t = transferencia_t[(transferencia_t["protocolo"].str.contains(protocolo))
                            & (transferencia_t["caracteristicas"] == caracteristicas)]
        return t[columna].iloc[0]
    def limpio(configuracion, columna):
        t = resumen[(resumen["protocolo"] == LIMPIO) & (resumen["modelo"] == BOSQUE)
                    & (resumen["configuracion"] == configuracion)]
        return t[columna].iloc[0]
    def r(usuarios):
        t = reales[reales["usuarios"] == usuarios]
        return t["radial_cm"].corr(t["subida_mbps"])
    p = ajustar_potencia(uno)
    pred = predecir_potencia(p, uno)
    todos = predecir_potencia(ajustar_potencia(reales), reales)
    t1, t2 = uno[uno["altura_cm"] < 145], uno[uno["altura_cm"] == 145]
    ret = predecir_potencia(ajustar_potencia(t1), t2)
    zona = uno.groupby("zona")["subida_mbps"].mean()
    sesgo = sesgo_formula3(reales)
    optimista = "optimista"
    filas = [
        ("Registros sobre 50 Mbit/s (%)", 14, 100 * (reales["subida_mbps"] >= 50).mean(),
         "Sobre las 81 mediciones."),
        ("Subida media en el centro (Mbit/s)", 66, zona["centro"], "Un usuario."),
        ("Subida media en bordes (Mbit/s)", 39, zona["borde"], "Un usuario."),
        ("Subida media en esquinas (Mbit/s)", 13.5, zona["esquina"], "Un usuario."),
        ("Pearson radial y subida, 1 usuario", -0.74, r(1), ""),
        ("Pearson radial y subida, 2 usuarios", -0.82, r(2), ""),
        ("Jain a 0 cm", 0.838, j("bajada_mbps", 0), "Corresponde a bajada con 2 usuarios."),
        ("Jain a 72 cm", 0.712, j("bajada_mbps", 72), "Corresponde a bajada con 2 usuarios."),
        ("Jain a 145 cm", 0.604, j("bajada_mbps", 145), "Corresponde a bajada con 2 usuarios."),
        ("Jain de subida a 0 cm", 0.74, j("subida_mbps", 0), "Corresponde a 2 usuarios."),
        ("Jain de subida a 145 cm", 0.585, j("subida_mbps", 145), "Corresponde a 2 usuarios."),
        ("Fórmula (3): alfa", 8.45, p[1], "Ajuste en log, 1 usuario."),
        ("Fórmula (3): beta", 0.75, p[2], "Ajuste en log, 1 usuario."),
        ("Fórmula (3): R² sobre el conjunto", 0.80,
         r2_score(np.log(reales["subida_mbps"]), np.log(todos)), "En log con los 81 registros."),
        ("Fórmula (3): R² sobre el conjunto, en Mbit/s", 0.80,
         r2_score(uno["subida_mbps"], pred), "En Mbit/s, 1 usuario: el ajuste log castiga el centro."),
        ("Retención de 145 cm: R²", 0.97,
         r2_score(np.log(t2["subida_mbps"]), np.log(ret)), "En log, 1 usuario."),
        ("Retención de 145 cm: R² en Mbit/s", 0.97, r2_score(t2["subida_mbps"], ret),
         "En Mbit/s, 1 usuario: sobreestima el centro al no tener tope."),
        ("Sintético sobre 50 Mbit/s (%), fórmula (3)", 47, sesgo["pct_sobre_50"],
         f"Muestreo uniforme sin tope; llega a {sesgo['maximo']:.0f} Mbit/s."),
        ("Sintético sobre 50 Mbit/s (%), este conjunto", 47,
         distribuciones.loc[1, "pct_sobre_50"], "Baja al incluir el tope y el ruido."),
        ("Simulación a realidad: R²", 0.84, limpio("geometría", "R2"),
         "Protocolo limpio, simulador sin la altura evaluada."),
        ("Simulación a realidad: R², versión optimista", 0.84, tr(optimista, "con geometría", "R2"),
         "El simulador ya vio las mediciones evaluadas."),
        ("Simulación a realidad: AUC", 0.96, limpio("geometría", "AUC"), "Protocolo limpio."),
        ("Clasificación sin posición: AUC", 0.99, limpio("sin posición", "AUC"),
         "Protocolo limpio."),
        ("Clasificación sin posición: AUC, versión optimista", 0.99,
         tr(optimista, "sin posición", "AUC"), "El simulador ya vio las mediciones evaluadas."),
    ]
    t = pd.DataFrame(filas, columns=["cifra", "anteproyecto", "recalculado", "lectura"])
    diferencia = (t["recalculado"] - t["anteproyecto"]).abs() / t["anteproyecto"].abs()
    t.insert(3, "estado", np.select([diferencia <= 0.02, diferencia <= 0.05],
                                    ["Reproducido", "Cercano"], "No reproducido"))
    t.loc[t["cifra"].str.contains("este conjunto"), "estado"] = "Cambio buscado"
    return t


def exportar(reales, sinteticos, sim, carac, retencion, distribuciones, transferencia_t,
             comparacion: dict, destino=EXCEL_SINTETICO) -> pd.DataFrame:
    medidos = reales.rename(columns={"registro": "id"}).assign(
        origen="medido", cumple_4ms=reales["latencia_ms"] <= UMBRAL_LATENCIA)
    for columna in ("radial_cm", "d_cm", "phi_grados", "psi_grados"):
        medidos[columna] = medidos[columna].round(2)
    tabla_contraste = contraste(reales, carac, distribuciones, transferencia_t,
                                comparacion["resumen"])

    libro = Workbook()
    hoja_leeme(libro)
    hoja_datos(libro, "Datos_sinteticos", sinteticos[COLUMNAS_DATOS])
    hoja_datos(libro, "Datos_reales", medidos[COLUMNAS_DATOS])
    hoja_tablas(libro, "Caracterizacion", [
        ("Conformidad con IMT-2020", carac["conformidad"]),
        ("Equidad de Jain", carac["equidad"]),
        ("Promedios por zona", carac["por_zona"]),
        ("ANOVA", carac["anova"]),
        ("Correlaciones de Pearson", carac["correlaciones"]),
    ])
    hoja_tablas(libro, "Parametros", [("Parámetros calibrados", tabla_parametros(sim, reales))])
    hoja_tablas(libro, "Validacion", [
        ("Transferencia simulación a realidad, bosque aleatorio evaluado en las 81 mediciones. "
         "Medias de repeticiones con distinto sorteo", transferencia_t),
        ("Retención de altura, en las unidades de cada variable", retencion),
    ])
    hoja_tablas(libro, "Real_vs_sintetico", [("Distribuciones", distribuciones)])
    hoja_tablas(libro, "Anteproyecto_vs_recalculo", [("Cifras preliminares", tabla_contraste)])
    hoja_texto(libro, "Modelos",
               ["modelo", "tipo", "para_que", "por_que_se_usa", "limitacion", "estado"],
               MODELOS, [30, 22, 40, 60, 45, 24])
    hoja_tablas(libro, "Comparacion_modelos", [
        ("Métricas en mediciones no usadas, media de repeticiones", comparacion["resumen"]),
        ("Intervalos al 95 % del promedio de predicciones, remuestreando unidades experimentales",
         comparacion["intervalos"]),
        ("Diferencias entre modelos, significativas si su intervalo excluye el cero",
         comparacion["entre_modelos"]),
        ("Costo computacional e interpretabilidad", comparacion["costo"]),
    ])
    hoja_tablas(libro, "Costo_posicion", [
        ("Costo de prescindir de la posición", comparacion["costo_posicion"]),
        ("Importancia por permutación del bosque aleatorio en la altura retenida",
         comparacion["importancia"]),
    ])
    hoja_tablas(libro, "Multiusuario", [("Desempeño por carga y altura", comparacion["desglose"])])
    hoja_texto(libro, "Notas", ["tema", "detalle"], NOTAS, [32, 110])
    SALIDA_SINTETICO.mkdir(parents=True, exist_ok=True)
    libro.save(destino)
    return tabla_contraste
