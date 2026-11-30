"""Tablas LaTeX de la memoria, para usar con \\input. No editar a mano las salidas."""
import numpy as np
import pandas as pd

from .modelo_fisico import ALTURA_RETENIDA, ALTURAS, HILL, HILL_FICHA, POTENCIA
from .modelos import (ALTURA, ANILLO, BOSQUE, CONFIGURACIONES, ESQUEMAS, HILL_DIRECTO, LINEA_BASE, MEDIANA,
                      MEDICIONES, MODELO_SELECCIONADO, MODELOS, PERCEPTRON, POSICION, PROCESO_GAUSSIANO, PUNTO_ALTURA, REFERENCIA,
                      SIN_COORDENADAS, SIN_ENTRADAS, SINTETICOS)
from .rutas import SMAX_FICHA, TABLAS

ARCHIVO_APRENDIZAJE = {LINEA_BASE: "aprendizaje_linea_base", BOSQUE: "aprendizaje_bosque",
                       PERCEPTRON: "aprendizaje_perceptron", PROCESO_GAUSSIANO: "aprendizaje_proceso_gaussiano"}

AVISO = "% Generado por src/tablas.py. No editar a mano."
NOMBRE_ESQUEMA = {PUNTO_ALTURA: "Punto-altura", ALTURA: "Altura", POSICION: "Posición", ANILLO: "Anillo"}
ORDEN_ESQUEMAS = {e: i for i, e in enumerate(ESQUEMAS)}
NOMBRE_VARIABLE = {"radial_cm": "Distancia radial", "altura_cm": "Altura", "d_cm": "Distancia al emisor",
                   "phi_grados": "Ángulo de irradiación", "usuarios": "Carga", "lux": "Iluminancia",
                   "latencia_ms": "Latencia"}


def num(x, decimales: int = 2) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    texto = f"{abs(x):.{decimales}f}".replace(".", ",")
    return f"$-${texto}" if x < 0 and float(f"{x:.{decimales}f}") != 0 else texto


def intervalo(bajo, alto, decimales: int = 2) -> str:
    return f"[{num(bajo, decimales)}; {num(alto, decimales)}]"


def tabular_bloques(columnas: str, encabezado: list, bloques: list) -> str:
    """Tabla con una regla entre cada bloque de filas."""
    cuerpo = []
    for i, filas in enumerate(bloques):
        if i:
            cuerpo.append("\\midrule")
        cuerpo += [" & ".join(f) + " \\\\" for f in filas]
    return "\n".join([AVISO, f"\\begin{{tabular}}{{{columnas}}}", "\\toprule",
                      " & ".join(encabezado) + " \\\\", "\\midrule", *cuerpo,
                      "\\bottomrule", "\\end{tabular}", ""])


def tabular(columnas: str, encabezado: list, filas: list) -> str:
    return tabular_bloques(columnas, encabezado, [filas])


def escribir(nombre: str, contenido: str):
    TABLAS.mkdir(parents=True, exist_ok=True)
    (TABLAS / f"{nombre}.tex").write_text(contenido, encoding="utf-8")


def tabla_referencia(c: pd.DataFrame) -> str:
    nombres = {"subida_mbps": "Subida", "bajada_mbps": "Bajada"}
    filas = [[nombres[r.variable], f"{num(r.referencia, 0)} Mbit/s",
              f"{r.registros_que_superan} de {r.registros}", f"{num(r.porcentaje, 1)} \\%",
              num(r.media, 1), num(r.coef_variacion)] for r in c.itertuples()]
    return tabular("lccccc", ["Variable", "Referencia", "La alcanzan", "Porcentaje", "Media",
                              "Coef.~de variación"], filas)


def tabla_zonas(z: pd.DataFrame) -> str:
    filas = []
    for zona in ("centro", "borde", "esquina"):
        fila = [zona.capitalize()]
        for usuarios in (1, 2):
            for altura in ALTURAS:
                t = z[(z["usuarios"] == usuarios) & (z["altura_cm"] == altura) & (z["zona"] == zona)]
                fila.append(num(t["subida_mbps"].iloc[0], 1))
        filas.append(fila)
    return tabular("lcccccc", ["Zona", "1 usuario, 0 cm", "72 cm", "145 cm", "2 usuarios, 0 cm",
                               "72 cm", "145 cm"], filas)


NOMBRE_EFECTO = {"zona": "Zona", "altura": "Altura", "carga": "Carga", "zona:altura": "Zona por altura"}


def tabla_anova(a: dict) -> str:
    """ANOVA factorial sobre las 54 unidades experimentales."""
    filas = [[NOMBRE_EFECTO[r.efecto], f"{r.gl} y {r.gl_residual}", num(r.F, 1),
              "$<0{,}001$" if r.valor_p < 0.001 else num(r.valor_p, 3), num(r.eta2_parcial)]
             for r in a["tabla"].itertuples()]
    return tabular("lcccc", ["Efecto", "Grados de libertad", "F", "Valor p", r"$\eta^2$ parcial"], filas)


def tabla_equidad(e: pd.DataFrame) -> str:
    filas = []
    dos = e[e["usuarios"] == 2]
    for altura in ALTURAS:
        s = dos[(dos["altura_cm"] == altura) & (dos["variable"] == "subida_mbps")].iloc[0]
        b = dos[(dos["altura_cm"] == altura) & (dos["variable"] == "bajada_mbps")].iloc[0]
        filas.append([f"{altura} cm", num(s["jain_malla"], 3), num(s["jain_entre_pc_medio"], 3),
                      num(s["jain_entre_pc_minimo"], 3), num(b["jain_malla"], 3),
                      num(b["jain_entre_pc_medio"], 3), num(b["jain_entre_pc_minimo"], 3)])
    return tabular("lcccccc", ["Altura", "Subida, malla", "Subida, equipos (media)", "Subida, equipos (mín.)",
                               "Bajada, malla", "Bajada, equipos (media)", "Bajada, equipos (mín.)"], filas)


def tabla_cobertura(c: pd.DataFrame) -> str:
    filas = [["Dentro del cono" if r.dentro_cobertura else "Fuera del cono", str(r.registros),
              num(r.subida_media, 1), num(r.subida_min, 1), num(r.subida_max, 1)] for r in c.itertuples()]
    return tabular("lcccc", ["Región", "Registros", "Subida media", "Mínima", "Máxima"], filas)


def tabla_formas(r: pd.DataFrame) -> str:
    filas = []
    for variable, etiqueta in (("subida_mbps", "subida"), ("bajada_mbps", "bajada")):
        for forma in (POTENCIA, HILL_FICHA, HILL):
            t = r[(r["modelo"] == forma) & (r["variable"] == variable)].set_index("altura_retenida")
            filas.append([f"{forma[0].upper()}{forma[1:]}, {etiqueta}",
                          *[num(t.loc[h, "R2"]) for h in (0, 72, 145, "todas")],
                          num(t.loc[ALTURA_RETENIDA, "MAE"], 1), num(t.loc[ALTURA_RETENIDA, "RMSE"], 1)])
    for variable, etiqueta in (("lux", "Modelo empírico, iluminancia"), ("latencia_ms", "Modelo empírico, latencia")):
        t = r[r["variable"] == variable].set_index("altura_retenida")
        filas.append([etiqueta, *[num(t.loc[h, "R2"]) for h in (0, 72, 145, "todas")],
                      num(t.loc[ALTURA_RETENIDA, "MAE"], 1), num(t.loc[ALTURA_RETENIDA, "RMSE"], 1)])
    return tabular("lcccccc", ["Modelo y variable", "R² 0 cm", "R² 72 cm", "R² 145 cm", "R² conjunto",
                               "MAE 145 cm", "RMSE 145 cm"], filas)


NOMBRES_HILL = {"m": "Orden lambertiano efectivo $m$", "ln_x0": "$\\ln x_0$", "gamma": "Pendiente $\\gamma$",
                "techo_mbps": "Techo $S_{\\max}$ (Mbit/s)", "reparto_2u": "Factor de reparto con dos usuarios"}
NOMBRES_POTENCIA = ["Constante $k$ (Mbit/s)", "Exponente del ángulo $\\alpha$", "Exponente de la distancia $\\beta$",
                    "Factor de reparto con dos usuarios"]
NOMBRES_LUX = ["Valor máximo (lx)", "Ancho a nivel del piso (cm)", "Aumento del ancho por cm de altura",
               "Forma de la caída"]
NOMBRES_LATENCIA = ["Constante, en log ms", "Coeficiente del log de la subida", "Cambio con dos usuarios",
                    "Cambio de pendiente con dos usuarios"]
PRUEBAS = [("$R^2$ con 0 cm retenida", 0, "R2"), ("$R^2$ con 72 cm retenida", 72, "R2"),
           ("$R^2$ con 145 cm retenida", 145, "R2"), ("$R^2$ de las tres alturas", "todas", "R2"),
           ("MAE con 145 cm retenida", 145, "MAE"), ("RMSE con 145 cm retenida", 145, "RMSE")]


def tabla_techo(t: pd.DataFrame) -> str:
    """Hill con techo libre, acotado por el plan y fijo en la ficha, en cada altura retenida."""
    filas = [[r.variante.capitalize(), f"{r.altura_retenida} cm", num(r.techo_mbps, 1), num(r.m, 1),
              num(r.R2), num(r.MAE, 1)] for r in t.itertuples()]
    return tabular("llcccc", ["Techo", "Altura retenida", "Techo estimado", "$m$ efectivo", "R²", "MAE"], filas)


def tabla_parametros_hill(p: pd.DataFrame) -> str:
    filas = [[NOMBRES_HILL[r.parametro], num(r.valor), intervalo(r.ic_bajo, r.ic_alto)] for r in p.itertuples()]
    return tabular("lcc", ["Parámetro", "Valor", "IC 95 \\%"], filas)


def filas_pruebas(r: pd.DataFrame, modelo: str, variables: tuple, unidad: str) -> list:
    filas = []
    for etiqueta, altura, metrica in PRUEBAS:
        valores = [r[(r["modelo"] == modelo) & (r["variable"] == v) & (r["altura_retenida"] == altura)][metrica].iloc[0]
                   for v in variables]
        sufijo = "" if metrica == "R2" else f" ({unidad})"
        filas.append([etiqueta + sufijo, *[num(x, 2 if metrica == "R2" else 1) for x in valores]])
    return filas


def tabla_modelo(r: pd.DataFrame, parametros: dict, forma: str) -> str:
    """Parámetros calibrados con 0 y 72 cm y pruebas de retención de una forma de la tasa."""
    tasas = ("subida_mbps", "bajada_mbps")
    if forma == POTENCIA:
        nombres = NOMBRES_POTENCIA
        valores = [[np.exp(p[0]), *p[1:]] for p in (parametros[(forma, v)] for v in tasas)]
    else:
        nombres = list(NOMBRES_HILL.values())
        valores = [parametros[(forma, v)] for v in tasas]
    filas = [[n, *[num(v[i]) for v in valores]] for i, n in enumerate(nombres)]
    if forma == HILL_FICHA:
        filas[3] = [nombres[3], *[f"{num(SMAX_FICHA, 0)} (fijo)"] * 2]
    return tabular_bloques("lcc", ["Parámetro o prueba", "Subida", "Bajada"],
                           [filas, filas_pruebas(r, forma, tasas, "Mbit/s")])


def tabla_empirico(r: pd.DataFrame, sim: dict, variable: str) -> str:
    """Parámetros calibrados con 0 y 72 cm y pruebas de retención de un modelo empírico."""
    nombres, clave, unidad = (NOMBRES_LUX, "lux", "lx") if variable == "lux" else (NOMBRES_LATENCIA, "latencia", "ms")
    filas = [[n, num(v)] for n, v in zip(nombres, sim[clave])]
    return tabular_bloques("lc", ["Parámetro o prueba", "Valor"],
                           [filas, filas_pruebas(r, "modelo empírico", (variable,), unidad)])


def tabla_variables(v: pd.DataFrame) -> str:
    nombres = {"subida_mbps": "Subida (Mbit/s)", "bajada_mbps": "Bajada (Mbit/s)", "lux": "Iluminancia (lx)",
               "latencia_ms": "Latencia (ms)"}
    filas = [[nombres[r.variable], num(r.media_medida, 1), num(r.media_ponderada, 1), num(r.media_sin_ponderar, 1),
              num(r.ks_ponderada), num(r.ks_sin_ponderar)] for r in v.itertuples()]
    return tabular("lccccc", ["Variable", "Media medida", "Media ponderada", "Media sin ponderar",
                              "KS ponderada", "KS sin ponderar"], filas)


def tabla_distribuciones(d: pd.DataFrame) -> str:
    nombres = ["Medido", "Sintético, volumen continuo", "Sintético, ponderado", "Sintético, malla"]
    filas = [[n, str(round(r.filas_efectivas)), num(r.subida_media, 1), num(r.subida_p95, 1), num(r.pct_sobre_50, 1),
              num(r.pct_sobre_50_1u, 1), num(r.pct_sobre_50_2u, 1), num(r.bajada_media, 1),
              num(r.latencia_media, 1), num(r.latencia_p95, 1)]
             for n, r in zip(nombres, d.itertuples())]
    return tabular("lccccccccc", ["Conjunto", "Filas efectivas", "Subida media", "Subida p95",
                                  "\\% $\\geq$ 50", "\\% $\\geq$ 50, 1 usuario", "\\% $\\geq$ 50, 2 usuarios",
                                  "Bajada media", "Latencia media", "Latencia p95"], filas)


def elegir(t: pd.DataFrame, **filtros) -> pd.Series:
    for columna, valor in filtros.items():
        t = t[t[columna] == valor]
    return t.iloc[0]


def tabla_modelos(resumen, ic, esquema: str = ALTURA) -> str:
    filas = []
    for configuracion in (SIN_COORDENADAS, REFERENCIA):
        for modelo in MODELOS:
            clave = dict(esquema=esquema, regimen=SINTETICOS, configuracion=configuracion, modelo=modelo)
            s, i = elegir(resumen, **clave), elegir(ic, **clave)
            filas.append([configuracion.capitalize(), modelo.capitalize(), num(s["MAE"], 1),
                          intervalo(i["MAE_bajo"], i["MAE_alto"], 1), num(s["RMSE"], 1), num(s["R2"]),
                          num(s["AUC_PR"]), intervalo(i["AUC_PR_bajo"], i["AUC_PR_alto"]),
                          num(s["exactitud_balanceada"]), num(s["MCC"])])
    return tabular("llcccccccc", ["Configuración", "Modelo", "MAE", "IC 95 \\%", "RMSE", "R²", "AUC-PR",
                                  "IC 95 \\%", "Exact. bal.", "MCC"], filas)


def tabla_generalizacion(resumen) -> str:
    filas = []
    for esquema in ESQUEMAS:
        for regimen in (SINTETICOS, MEDICIONES):
            fila = [NOMBRE_ESQUEMA[esquema], regimen.capitalize()]
            for configuracion in (SIN_COORDENADAS, REFERENCIA):
                s = elegir(resumen, esquema=esquema, regimen=regimen, configuracion=configuracion,
                           modelo=MODELO_SELECCIONADO)
                fila += [num(s["MAE"], 1), num(s["R2"]), num(s["AUC_PR"]), num(s["MCC"])]
            filas.append(fila)
    return tabular("llcccccccc", ["Partición", "Entrenamiento", "MAE s/c", "R² s/c", "AUC-PR s/c", "MCC s/c",
                                  "MAE geom.", "R² geom.", "AUC-PR geom.", "MCC geom."], filas)


def tabla_entradas(resumen) -> str:
    filas = []
    for configuracion in CONFIGURACIONES:
        fila = [configuracion.capitalize()]
        for esquema in (ALTURA, PUNTO_ALTURA):
            s = elegir(resumen, esquema=esquema, regimen=SINTETICOS, configuracion=configuracion,
                       modelo=MODELO_SELECCIONADO)
            fila += [num(s["MAE"], 1), num(s["AUC_PR"]), num(s["MCC"])]
        filas.append(fila)
    return tabular("lcccccc", ["Entradas", "MAE altura", "AUC-PR altura", "MCC altura", "MAE punto-altura",
                               "AUC-PR punto-altura", "MCC punto-altura"], filas)


def filas_diferencia(t: pd.DataFrame, etiqueta) -> list:
    filas = []
    for _, r in t.iterrows():
        filas.append([etiqueta(r), num(r["dif_MAE"], 1), intervalo(r["MAE_bajo"], r["MAE_alto"], 1),
                      num(r["dif_AUC_PR"]), intervalo(r["AUC_PR_bajo"], r["AUC_PR_alto"]),
                      num(r["dif_MCC"]), intervalo(r["MCC_bajo"], r["MCC_alto"])])
    return filas


ENCABEZADO_DIF = ["$\\Delta$MAE", "IC 95 \\%", "$\\Delta$AUC-PR", "IC 95 \\%", "$\\Delta$MCC", "IC 95 \\%"]


def por_esquema(t: pd.DataFrame) -> pd.DataFrame:
    return t.assign(_o=t["esquema"].map(ORDEN_ESQUEMAS)).sort_values("_o", kind="stable")


def tabla_penalizacion(t: pd.DataFrame) -> str:
    s = por_esquema(t[(t["modelo"] == MODELO_SELECCIONADO) & (t["regimen"] == SINTETICOS)])
    return tabular("lcccccc", ["Partición"] + ENCABEZADO_DIF,
                   filas_diferencia(s, lambda r: NOMBRE_ESQUEMA[r["esquema"]]))


def tabla_entre_modelos(t: pd.DataFrame) -> str:
    s = por_esquema(t[t["regimen"] == SINTETICOS])
    return tabular("lcccccc", ["Partición, configuración y modelo"] + ENCABEZADO_DIF, filas_diferencia(
        s, lambda r: f"{NOMBRE_ESQUEMA[r['esquema']]}, {r['configuracion']}, frente a {r['frente_a']}"))


def tabla_aporte(t: pd.DataFrame, modelo: str = MODELO_SELECCIONADO) -> str:
    s = por_esquema(t[t["modelo"] == modelo])
    return tabular("lcccccc", ["Partición y configuración"] + ENCABEZADO_DIF, filas_diferencia(
        s, lambda r: f"{NOMBRE_ESQUEMA[r['esquema']]}, {r['configuracion']}"))


def tabla_ponderacion(t: pd.DataFrame) -> str:
    return tabular("lcccccc", ["Partición y configuración"] + ENCABEZADO_DIF, filas_diferencia(
        por_esquema(t), lambda r: f"{NOMBRE_ESQUEMA[r['esquema']]}, {r['configuracion']}"))


def tabla_bases(ic: pd.DataFrame) -> str:
    """Referencias sin aprendizaje: la mediana del entrenamiento y Hill calibrado en el pliegue."""
    filas = []
    for esquema in ESQUEMAS:
        m = elegir(ic, esquema=esquema, regimen=MEDICIONES, configuracion=SIN_ENTRADAS, modelo=MEDIANA)
        h = elegir(ic, esquema=esquema, regimen=MEDICIONES, configuracion=REFERENCIA, modelo=HILL_DIRECTO)
        filas.append([NOMBRE_ESQUEMA[esquema], num(m["MAE"], 1), num(m["AUC_PR"]), num(h["MAE"], 1),
                      num(h["R2"]), num(h["AUC_PR"]), num(h["MCC"])])
    return tabular("lcccccc", ["Partición", "MAE mediana", "AUC-PR prevalencia", "MAE Hill", "R² Hill",
                               "AUC-PR Hill", "MCC Hill"], filas)


def tabla_frente_bases(t: pd.DataFrame) -> str:
    return tabular("lcccccc", ["Partición, configuración y predictor"] + ENCABEZADO_DIF, filas_diferencia(
        por_esquema(t), lambda r: f"{NOMBRE_ESQUEMA[r['esquema']]}, {r['configuracion']}, frente a {r['frente_a']}"))


def tabla_perceptron_base(t: pd.DataFrame) -> str:
    """Perceptrón (o proceso gaussiano) menos línea base, entrenando con sintéticos, para la hipótesis H4."""
    s = por_esquema(t[t["regimen"] == SINTETICOS])
    return tabular("lcccccc", ["Partición y configuración"] + ENCABEZADO_DIF, filas_diferencia(
        s, lambda r: f"{NOMBRE_ESQUEMA[r['esquema']]}, {r['configuracion']}"))


def tabla_particiones_modelo(resumen: pd.DataFrame, modelo: str) -> str:
    """Desempeño de un modelo en las cuatro particiones, entrenando con sintéticos sin ponderar."""
    filas = []
    for esquema in ESQUEMAS:
        for configuracion in (SIN_COORDENADAS, REFERENCIA):
            s = elegir(resumen, esquema=esquema, regimen=SINTETICOS, configuracion=configuracion, modelo=modelo)
            filas.append([NOMBRE_ESQUEMA[esquema], configuracion.capitalize(), num(s["MAE"], 1),
                          num(s["sesgo"], 1), num(s["R2"]),
                          num(s["AUC_PR"]), num(s["exactitud_balanceada"]), num(s["MCC"])])
    return tabular("llcccccc", ["Partición", "Configuración", "MAE", "Sesgo", "R²", "AUC-PR", "Exact. bal.",
                                "MCC"], filas)


def tabla_confusion_modelo(c: pd.DataFrame, modelo: str) -> str:
    """Aciertos y errores respecto de los 50 Mbit/s en retención de altura."""
    nombres = {"VP": "Supera y se predice que supera", "FN": "Supera y se predice que no",
               "FP": "No supera y se predice que supera", "VN": "No supera y se predice que no"}
    filas = [[nombre, *[str(int(elegir(c, configuracion=cf, modelo=modelo)[clave]))
                        for cf in (SIN_COORDENADAS, REFERENCIA)]] for clave, nombre in nombres.items()]

    def umbral(cf):
        f = elegir(c, configuracion=cf, modelo=modelo)
        return num(f["umbral_min"]) if f["umbral_min"] == f["umbral_max"] else             f"{num(f['umbral_min'])} a {num(f['umbral_max'])}"

    filas.append(["Umbral elegido en el ciclo interno", *[umbral(cf) for cf in (SIN_COORDENADAS, REFERENCIA)]])
    return tabular("lcc", ["Registro medido y predicción", "Sin coordenadas", "Con geometría"], filas)


def tabla_importancia(t: pd.DataFrame) -> str:
    orden = t[t["modelo"] == MODELO_SELECCIONADO].sort_values(["configuracion", "aumento_MAE"], ascending=[False, False])
    filas = [[r.configuracion.capitalize(), NOMBRE_VARIABLE[r.variable], num(r.aumento_MAE),
              num(r.caida_AUC_PR)] for r in orden.itertuples()]
    return tabular("llcc", ["Configuración", "Variable", "Aumento de MAE", "Caída de AUC-PR"], filas)


def tabla_desglose(d: pd.DataFrame) -> str:
    t = d[(d["modelo"] == MODELO_SELECCIONADO) & d["configuracion"].isin([REFERENCIA, SIN_COORDENADAS])]
    filas = []
    for (corte, valor), g in t.groupby(["corte", "valor"], sort=False):
        c = g.set_index("configuracion")
        etiqueta = (("1 usuario" if valor == 1 else "2 usuarios") if corte == "usuarios" else f"{valor} cm")
        filas.append([etiqueta, str(c.loc[REFERENCIA, "registros"]), str(c.loc[REFERENCIA, "sobre_50"]),
                      num(c.loc[REFERENCIA, "MAE"], 1), num(c.loc[REFERENCIA, "R2"]),
                      num(c.loc[SIN_COORDENADAS, "MAE"], 1), num(c.loc[SIN_COORDENADAS, "R2"])])
    return tabular("lcccccc", ["Corte", "Registros", "Sobre 50", "MAE con geometría", "R² con geometría",
                               "MAE sin coord.", "R² sin coord."], filas)


def tabla_costo(c: pd.DataFrame) -> str:
    filas = [[r.modelo.capitalize(), num(r.entrenamiento_s), num(r.prediccion_ms_por_1000, 1),
              r.interpretabilidad] for r in c.itertuples()]
    return tabular("lccl", ["Modelo", "Entrenamiento (s)", "Predicción (ms por 1.000)", "Interpretabilidad"], filas)


def tabla_contraste(c: pd.DataFrame) -> str:
    def valor(x):
        return num(x, 1) if abs(x) >= 10 else num(x)
    filas = [[r.cifra.replace("%", "\\%"), valor(r.anteproyecto), valor(r.recalculado), r.estado]
             for r in c.itertuples()]
    return tabular("lccl", ["Cifra", "Anteproyecto", "Recalculado", "Estado"], filas)


def tabla_area(a: pd.DataFrame) -> str:
    """Porcentaje del cuadrado medido sobre cada umbral, por altura y carga."""
    filas = []
    for (altura, usuarios), g in a.groupby(["altura_cm", "usuarios"]):
        f = g.set_index("umbral")
        r = f.loc[50.0]
        filas.append([f"{altura} cm", "1 usuario" if usuarios == 1 else "2 usuarios",
                      num(100 * f.loc[40.0, "fraccion"], 0), num(100 * r["fraccion"], 0),
                      intervalo(100 * r["ic_bajo"], 100 * r["ic_alto"], 0), num(100 * f.loc[60.0, "fraccion"], 0),
                      num(100 * r["fraccion_ficha"], 0)])
    return tabular("llccccc", ["Altura", "Carga", "$\\geq$ 40", "$\\geq$ 50", "IC 95 \\%", "$\\geq$ 60",
                               "$\\geq$ 50, techo de ficha"], filas)


def generar_tablas(carac: dict, retencion, incerteza: dict, distribuciones, comparacion: dict, contraste,
                   parametros: dict, sim: dict, variables, mapas: dict = None):
    escribir("referencia", tabla_referencia(carac["referencia"]))
    escribir("zonas", tabla_zonas(carac["por_zona"]))
    escribir("equidad", tabla_equidad(carac["equidad"]))
    escribir("anova", tabla_anova(carac["anova_factorial"]))
    escribir("cobertura", tabla_cobertura(carac["cobertura"]))
    escribir("formas", tabla_formas(retencion))
    for forma, archivo in ((POTENCIA, "modelo_potencia"), (HILL_FICHA, "modelo_hill_ficha"), (HILL, "modelo_hill_libre")):
        escribir(archivo, tabla_modelo(retencion, parametros, forma))
    escribir("modelo_iluminancia", tabla_empirico(retencion, sim, "lux"))
    escribir("modelo_latencia", tabla_empirico(retencion, sim, "latencia_ms"))
    escribir("parametros", tabla_parametros_hill(incerteza["parametros"]))
    escribir("techo", tabla_techo(incerteza["techo"]))
    escribir("distribuciones", tabla_distribuciones(distribuciones))
    escribir("variables", tabla_variables(variables))
    escribir("modelos", tabla_modelos(comparacion["resumen"], comparacion["intervalos"]))
    escribir("generalizacion", tabla_generalizacion(comparacion["resumen"]))
    escribir("entradas", tabla_entradas(comparacion["resumen"]))
    escribir("penalizacion", tabla_penalizacion(comparacion["penalizacion"]))
    escribir("entre_modelos", tabla_entre_modelos(comparacion["entre_modelos"]))
    escribir("aporte", tabla_aporte(comparacion["aporte_sinteticos"]))
    escribir("aporte_gaussiano", tabla_aporte(comparacion["aporte_sinteticos"], PROCESO_GAUSSIANO))
    escribir("ponderacion", tabla_ponderacion(comparacion["ponderacion"]))
    escribir("bases", tabla_bases(comparacion["intervalos"]))
    escribir("frente_bases", tabla_frente_bases(comparacion["frente_bases"]))
    escribir("perceptron_base", tabla_perceptron_base(comparacion["perceptron_base"]))
    escribir("gaussiano_base", tabla_perceptron_base(comparacion["gaussiano_base"]))
    escribir("importancia", tabla_importancia(comparacion["importancia"]))
    for modelo, archivo in ARCHIVO_APRENDIZAJE.items():
        escribir(f"{archivo}_particiones", tabla_particiones_modelo(comparacion["resumen"], modelo))
        escribir(f"{archivo}_clasificacion", tabla_confusion_modelo(comparacion["confusion"], modelo))
    escribir("desglose", tabla_desglose(comparacion["desglose"]))
    escribir("costo", tabla_costo(comparacion["costo"]))
    escribir("contraste", tabla_contraste(contraste))
    if mapas is not None:
        escribir("area", tabla_area(mapas["area"]))
