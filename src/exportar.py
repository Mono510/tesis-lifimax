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

from .modelo_fisico import (ALTURA_RETENIDA, ajustar_potencia_log, predecir_potencia_log,
                            tabla_parametros)
from .modelos import ALTURA, BOSQUE, REFERENCIA, SIN_COORDENADAS, SINTETICOS
from .rutas import EXCEL_SINTETICO, SALIDA_SINTETICO, SEMILLA
from .sintetico import sesgo_potencia

FUENTE = "Arial"
ENCABEZADO = PatternFill("solid", fgColor="1F3864")
COLUMNAS_DATOS = ["id", "x_cm", "y_cm", "altura_cm", "usuarios", "radial_cm", "d_cm", "phi_grados",
                  "psi_grados", "zona", "dentro_cobertura", "lux", "latencia_ms", "subida_mbps",
                  "bajada_mbps", "supera_50mbps", "origen"]

LEEME = [
    "Datos sintéticos LiFiMAX, versión 1",
    "",
    "Son observaciones simuladas, no mediciones ni personas. Es aumentación basada en modelo y "
    "no evidencia nueva: la información física disponible sigue siendo la de las 81 mediciones "
    "de la hoja Datos_reales. Nunca deben mezclarse sin conservar la columna origen.",
    "",
    "El modelo que las genera se calibró solo con las mediciones a 0 y 72 cm, que es la "
    "partición de referencia de la memoria.",
    "",
    "Los 50 Mbit/s son una referencia de comparación tomada de ITU-R M.2410 y no un criterio de "
    "cumplimiento punto a punto. La latencia se reporta de forma descriptiva.",
    "",
    f"Se reproduce exactamente con: python run_all.py (semilla {SEMILLA}).",
    "",
    "Hojas",
    "Datos_sinteticos: las 4.000 observaciones simuladas.",
    "Datos_reales: las 81 mediciones con los mismos descriptores.",
    "Caracterizacion: correlaciones, ANOVA, equidad y posición frente a la referencia.",
    "Parametros: valores calibrados, con sus intervalos.",
    "Validacion_modelo: retención de altura de cada forma del modelo físico-empírico.",
    "Real_vs_sintetico: distribuciones, ponderación y aporte de los datos sintéticos.",
    "Comparacion_modelos: desempeño de las tres estrategias, intervalos y costo computacional.",
    "Penalizacion: qué se pierde sin coordenadas, importancia de variables y cortes.",
    "Anteproyecto_vs_recalculo: cada cifra preliminar frente a la recalculada.",
    "Modelos: para qué y por qué se usa cada modelo.",
    "Notas: puntos a considerar al redactar la memoria.",
    "",
    "Columnas de datos",
    "x_cm, y_cm: posición en la malla de 150 x 150 cm. El emisor está sobre (75, 75).",
    "altura_cm: altura del receptor sobre el piso. El emisor está a 230 cm.",
    "radial_cm, d_cm: distancia horizontal al eje del emisor y distancia al emisor.",
    "phi_grados, psi_grados: ángulos de irradiación e incidencia.",
    "dentro_cobertura: si el punto cae dentro del cono que declara el fabricante.",
    "supera_50mbps: si la subida alcanza el valor de referencia.",
]

MODELOS = [
    ("Ley de potencia, ecuación (5.1)", "Modelo físico-empírico",
     "Traducir la geometría a una tasa esperada con pocos parámetros.",
     "El equipo no entrega métricas de capa física, así que la geometría es lo que conecta el "
     "canal con la tasa.",
     "No está acotada: cerca del emisor predice tasas que el sistema no alcanza.",
     "Comparada, no seleccionada"),
    ("Hill, ecuación (5.2)", "Modelo físico-empírico",
     "Generar los datos sintéticos.",
     "Agrega el techo de tasa del enlace sobre la potencia de la ecuación (2.1). Con 81 mediciones "
     "no se puede entrenar un modelo que generalice, y este amplía la muestra de forma controlada.",
     "Es radialmente simétrico y no explica las asimetrías reales de la sala.",
     "Seleccionado, con techo libre"),
    ("Regresión lineal y logística", "Línea base",
     "Fijar el desempeño mínimo que un modelo más complejo debe superar.",
     "Sin línea base no se puede afirmar que el aprendizaje automático aporta algo. Es rápida e "
     "interpretable.",
     "No captura la caída no lineal con el ángulo ni la saturación.",
     "Comparada, Fase 5"),
    ("Bosque aleatorio", "Ensamble de árboles",
     "Estimar la tasa de subida y clasificarla respecto de la referencia.",
     "Captura no linealidades sin escalar variables, funciona con pocos datos y permite medir la "
     "importancia de cada variable.",
     "No extrapola fuera del rango de entrenamiento.",
     "Comparado, Fase 5"),
    ("Perceptrón multicapa", "Red neuronal pequeña y regularizada",
     "Comprobar si un modelo de mayor capacidad mejora el resultado.",
     "Es parte de lo que la comparación determina: si más capacidad no mejora la generalización, "
     "se justifica el modelo más simple con evidencia.",
     "Tiende a sobreajustar con pocos datos y es menos interpretable.",
     "Comparado, Fase 5"),
    ("Proceso gaussiano", "Método de núcleo (kriging)",
     "Comparar con el método de referencia para interpolar en el espacio y construir mapas de radio.",
     "Funciona con pocos datos, entrega la incertidumbre de cada predicción y es el estándar en "
     "mapas de radio y posicionamiento por luz visible.",
     "Lejos de los datos vuelve a la media, y su costo crece con el cubo de las filas: con "
     "sintéticos entrena con una submuestra de 1.000.",
     "Comparado, Fase 5"),
    ("Configuración sin coordenadas", "Conjunto de entradas",
     "Estimar sin conocer la posición del receptor.",
     "Es la pregunta de investigación: usa iluminancia, latencia y carga. Comparada con la "
     "configuración con geometría, cuantifica la penalización de prescindir de las coordenadas.",
     "La latencia depende de la contención de acceso, no solo del canal.",
     "Comparada, Fase 5"),
]

NOTAS = [
    ("Base de datos",
     "Se usan los valores de la planilla, como declara la memoria: E=55,21 y H=60,90 Mbit/s a 72 cm "
     "con un usuario. Las matrices y el notebook los traen intercambiados, y la captura de H tiene "
     "fecha y servidor distintos. Queda pendiente el contraste con las capturas originales. Los "
     "resultados casi no cambian con una u otra base."),
    ("Techo de tasa",
     "La ecuación (5.2) fija Smáx en 150 Mbit/s, el valor de la ficha, y con ese valor el modelo falla "
     "en la altura retenida. Se adopta un techo libre: la tasa medida satura mucho antes, porque la "
     "prueba cruza un servidor externo y el medio es semidúplex. Es un cambio a lo escrito en la "
     "Sección 5.3 y conviene conversarlo con el profesor guía."),
    ("Cono de cobertura",
     "La Sección 5.1 anula la potencia fuera del campo de visión, pero las mediciones fuera del cono "
     "declarado no son cero. El modelo no impone esa anulación. Conviene ajustar la redacción."),
    ("Valor de referencia",
     "Los 50 Mbit/s son un percentil sobre muchos usuarios, por lo que se habla de superar la "
     "referencia y no de cumplirla. La latencia no se contrasta con los 4 ms."),
    ("Afirmación de la Sección 1.2",
     "Dice que la subida es la variable más lejos de su referencia. Ninguna bajada alcanza los "
     "100 Mbit/s de ITU-R M.2410, mientras 11 subidas superan 50 Mbit/s. Conviene apoyar la elección "
     "en la exigencia de las aplicaciones y en la limitación por diseño."),
    ("Jain en la Sección 3.1",
     "La memoria cita 0,586 y el recálculo sobre los registros da 0,585, como el anteproyecto."),
    ("Ponderación por importancia",
     "Usa solo posiciones, nunca tasas, pero incluye la geometría de las mediciones retenidas: es un "
     "supuesto transductivo. Por eso el régimen principal entrena sin ponderar y la ponderación se "
     "evalúa como variante. Los pesos se recortan en el percentil 99."),
    ("Validación anidada",
     "El ciclo interno usa hasta 800 filas sintéticas, o las mediciones del pliegue agrupadas por "
     "punto-altura, y elige por error absoluto. Los mismos hiperparámetros se usan en regresión y "
     "clasificación. El umbral de clasificación se elige en el mismo ciclo, maximizando la exactitud "
     "balanceada."),
    ("Estimador",
     "Todas las métricas, diferencias e intervalos usan la predicción promedio de los sorteos "
     "sintéticos. La desviación del MAE entre sorteos se informa aparte."),
    ("Latencia",
     "El modelo no predice la latencia en alturas retenidas: depende sobre todo de la contención de "
     "acceso al medio. Por eso el conjunto sintético subestima sus picos."),
    ("Sin réplicas",
     "Hay un valor por configuración, así que el ruido del modelo incluye error de modelo."),
    ("Malla y volumen",
     "El porcentaje sobre 50 Mbit/s del volumen continuo no es comparable con el de la malla, que "
     "concentra puntos en las esquinas. La comparación justa es la fila ponderada o la remuestreada."),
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


def contraste(reales, carac, distribuciones, resumen) -> pd.DataFrame:
    """Cada cifra preliminar del anteproyecto frente a su recálculo."""
    uno = reales[reales["usuarios"] == 1]
    equidad = carac["equidad"]

    def j(variable, altura):
        t = equidad[(equidad["usuarios"] == 2) & (equidad["variable"] == variable)]
        return t.loc[t["altura_cm"] == altura, "jain_malla"].iloc[0]

    def evaluado(configuracion, columna):
        t = resumen[(resumen["esquema"] == ALTURA) & (resumen["regimen"] == SINTETICOS)
                    & (resumen["modelo"] == BOSQUE) & (resumen["configuracion"] == configuracion)]
        return t[columna].iloc[0]

    def r(usuarios):
        t = reales[reales["usuarios"] == usuarios]
        return t["radial_cm"].corr(t["subida_mbps"])

    p = ajustar_potencia_log(uno)
    pred = predecir_potencia_log(p, uno)
    todos = predecir_potencia_log(ajustar_potencia_log(reales), reales)
    t1, t2 = uno[uno["altura_cm"] < ALTURA_RETENIDA], uno[uno["altura_cm"] == ALTURA_RETENIDA]
    ret = predecir_potencia_log(ajustar_potencia_log(t1), t2)
    zona = uno.groupby("zona")["subida_mbps"].mean()
    sesgo = sesgo_potencia(reales)
    filas = [
        ("Registros sobre 50 Mbit/s (%)", 14, 100 * (reales["subida_mbps"] >= 50).mean(),
         "Sobre las 81 mediciones."),
        ("Subida media en el centro (Mbit/s)", 66, zona["centro"], "Un usuario, valores de planilla."),
        ("Subida media en bordes (Mbit/s)", 39, zona["borde"], "Un usuario, valores de planilla."),
        ("Subida media en esquinas (Mbit/s)", 13.5, zona["esquina"], "Un usuario."),
        ("Pearson radial y subida, 1 usuario", -0.74, r(1), ""),
        ("Pearson radial y subida, 2 usuarios", -0.82, r(2), ""),
        ("Jain a 0 cm", 0.838, j("bajada_mbps", 0), "Corresponde a bajada con 2 usuarios."),
        ("Jain a 72 cm", 0.712, j("bajada_mbps", 72), "Corresponde a bajada con 2 usuarios."),
        ("Jain a 145 cm", 0.604, j("bajada_mbps", 145), "Corresponde a bajada con 2 usuarios."),
        ("Jain de subida a 0 cm", 0.74, j("subida_mbps", 0), "Corresponde a 2 usuarios."),
        ("Jain de subida a 145 cm", 0.585, j("subida_mbps", 145), "Corresponde a 2 usuarios."),
        ("Ley de potencia: alfa", 8.45, p[1], "Ajuste en log, 1 usuario, valores de planilla."),
        ("Ley de potencia: beta", 0.75, p[2], "Ajuste en log, 1 usuario, valores de planilla."),
        ("Ley de potencia: R² sobre el conjunto", 0.80,
         r2_score(np.log(reales["subida_mbps"]), np.log(todos)), "En log con los 81 registros."),
        ("Ley de potencia: R² en Mbit/s", 0.80, r2_score(uno["subida_mbps"], pred),
         "En Mbit/s, 1 usuario: el ajuste log castiga el centro."),
        ("Retención de 145 cm: R²", 0.97, r2_score(np.log(t2["subida_mbps"]), np.log(ret)),
         "En log, 1 usuario."),
        ("Retención de 145 cm: R² en Mbit/s", 0.97, r2_score(t2["subida_mbps"], ret),
         "En Mbit/s, 1 usuario: sobreestima el centro al no tener techo."),
        ("Sintético sobre 50 Mbit/s (%), ley de potencia", 47, sesgo["pct_sobre_50"],
         f"Muestreo uniforme sin techo; llega a {sesgo['maximo']:.0f} Mbit/s."),
        ("Sintético sobre 50 Mbit/s (%), este conjunto", 47, distribuciones.loc[1, "pct_sobre_50"],
         "Baja al incluir el techo."),
        ("Simulación a realidad: R²", 0.84, evaluado(REFERENCIA, "R2"),
         "Modelo físico recalibrado sin la altura evaluada."),
        ("Simulación a realidad: AUC", 0.96, evaluado(REFERENCIA, "AUC"), "Mismo protocolo."),
        ("Clasificación sin coordenadas: AUC", 0.99, evaluado(SIN_COORDENADAS, "AUC"),
         "Mismo protocolo; incluye la carga como entrada."),
    ]
    t = pd.DataFrame(filas, columns=["cifra", "anteproyecto", "recalculado", "lectura"])
    diferencia = (t["recalculado"] - t["anteproyecto"]).abs() / t["anteproyecto"].abs()
    t.insert(3, "estado", np.select([diferencia <= 0.02, diferencia <= 0.05],
                                    ["Reproducido", "Cercano"], "No reproducido"))
    t.loc[t["cifra"].str.contains("este conjunto"), "estado"] = "Cambio buscado"
    return t


def exportar(reales, sinteticos, sim, carac, retencion, incerteza, distribuciones, comparacion: dict,
             destino=EXCEL_SINTETICO, mapas: dict = None) -> pd.DataFrame:
    medidos = reales.rename(columns={"registro": "id"}).assign(origen="medido")
    for columna in ("radial_cm", "d_cm", "phi_grados", "psi_grados"):
        medidos[columna] = medidos[columna].round(2)
    tabla_contraste = contraste(reales, carac, distribuciones, comparacion["resumen"])
    calibracion = reales[reales["altura_cm"] < ALTURA_RETENIDA]

    libro = Workbook()
    hoja_leeme(libro)
    hoja_datos(libro, "Datos_sinteticos", sinteticos[COLUMNAS_DATOS])
    hoja_datos(libro, "Datos_reales", medidos[COLUMNAS_DATOS])
    hoja_tablas(libro, "Caracterizacion", [
        ("Posición frente a los valores de referencia", carac["referencia"]),
        ("Subida dentro y fuera del cono de cobertura declarado", carac["cobertura"]),
        ("Equidad de Jain", carac["equidad"]),
        ("Promedios por zona", carac["por_zona"]),
        ("ANOVA de un factor sobre las 81 filas", carac["anova"]),
        ("ANOVA factorial de tipo II sobre las 54 unidades", carac["anova_factorial"]["tabla"]),
        ("Correlaciones de Pearson", carac["correlaciones"]),
    ])
    hoja_tablas(libro, "Parametros", [
        ("Hill con techo libre, calibrado en 0 y 72 cm, con intervalos por remuestreo de unidades",
         incerteza["parametros"]),
        ("Modelo usado para generar los datos sintéticos", tabla_parametros(sim, calibracion)),
    ])
    validacion = [("Retención de altura, en las unidades de cada variable", retencion)]
    if "techo" in incerteza:
        validacion.append(("Sensibilidad del techo de Hill por altura retenida", incerteza["techo"]))
    if "formas_pareadas" in incerteza:
        validacion.append(("MAE de Hill con techo libre menos ley de potencia, con IC por punto y altura",
                           incerteza["formas_pareadas"]))
    validacion.append(("Correlación de los parámetros de Hill entre remuestreos", incerteza["correlacion"].reset_index()))
    hoja_tablas(libro, "Validacion_modelo", validacion)
    hoja_tablas(libro, "Real_vs_sintetico", [
        ("Distribuciones", distribuciones),
        ("Sintéticos ponderados menos sin ponderar", comparacion["ponderacion"]),
        ("Sintéticos menos solo mediciones", comparacion["aporte_sinteticos"]),
    ])
    hoja_tablas(libro, "Comparacion_modelos", [
        ("Métricas en mediciones retenidas, con la predicción promedio de los sorteos", comparacion["resumen"]),
        ("Intervalos al 95 % de la predicción promedio, remuestreando grupos punto-altura",
         comparacion["intervalos"]),
        ("Bosque aleatorio menos cada modelo", comparacion["entre_modelos"]),
        ("Bosque aleatorio menos los predictores sin aprendizaje", comparacion["frente_bases"]),
        ("Perceptrón menos línea base", comparacion["perceptron_base"]),
        ("Proceso gaussiano menos línea base", comparacion["gaussiano_base"]),
        ("Hiperparámetros elegidos por el ciclo interno", comparacion["hiperparametros"]),
        ("Costo computacional e interpretabilidad", comparacion["costo"]),
    ])
    hoja_tablas(libro, "Penalizacion", [
        ("Configuración de referencia menos sin coordenadas", comparacion["penalizacion"]),
        ("Importancia por permutación en la altura retenida", comparacion["importancia"]),
        ("Desempeño por carga y altura", comparacion["desglose"]),
    ])
    hoja_tablas(libro, "Anteproyecto_vs_recalculo", [("Cifras preliminares", tabla_contraste)])
    if mapas is not None:
        hoja_tablas(libro, "Mapas", [
            ("Fracción del cuadrado medido sobre cada umbral, por altura y carga", mapas["area"]),
            ("Fracción según la altura, cada 5 cm", mapas["area_continua"]),
        ])
    hoja_texto(libro, "Modelos",
               ["modelo", "tipo", "para_que", "por_que_se_usa", "limitacion", "estado"],
               MODELOS, [30, 22, 40, 60, 45, 24])
    hoja_texto(libro, "Notas", ["tema", "detalle"], NOTAS, [32, 110])
    SALIDA_SINTETICO.mkdir(parents=True, exist_ok=True)
    libro.save(destino)
    return tabla_contraste
