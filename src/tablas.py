"""Tablas LaTeX de la memoria, para usar con \\input. No editar a mano las salidas."""
import numpy as np
import pandas as pd

from .modelos import BOSQUE, CONFIGURACIONES, LIMPIO, MEDIDO, MODELOS
from .rutas import TABLAS

AVISO = "% Generado por src/tablas.py. No editar a mano."
NOMBRE_ZONA = {"sin posición": "Sin posición", "geometría": "Geometría", "completa": "Completa"}
NOMBRE_VARIABLE = {"subida_mbps": "Subida (Mbit/s)", "bajada_mbps": "Bajada (Mbit/s)",
                   "latencia_ms": "Latencia (ms)", "lux": "Iluminancia (lux)"}


def num(x, decimales: int = 2) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    texto = f"{abs(x):.{decimales}f}".replace(".", ",")
    return f"$-${texto}" if x < 0 and float(f"{x:.{decimales}f}") != 0 else texto


def intervalo(bajo, alto) -> str:
    return f"[{num(bajo)}; {num(alto)}]"


def tabular(columnas: str, encabezado: list, filas: list) -> str:
    return "\n".join([AVISO, f"\\begin{{tabular}}{{{columnas}}}", "\\toprule",
                      " & ".join(encabezado) + " \\\\", "\\midrule",
                      *[" & ".join(f) + " \\\\" for f in filas], "\\bottomrule", "\\end{tabular}", ""])


def escribir(nombre: str, contenido: str):
    TABLAS.mkdir(parents=True, exist_ok=True)
    (TABLAS / f"{nombre}.tex").write_text(contenido, encoding="utf-8")


def tabla_conformidad(c: pd.DataFrame) -> str:
    nombres = {"subida_mbps": "Subida", "bajada_mbps": "Bajada", "latencia_ms": "Latencia"}
    unidades = {"subida_mbps": "Mbit/s", "bajada_mbps": "Mbit/s", "latencia_ms": "ms"}
    filas = [[nombres[r.variable], f"{num(r.umbral_imt2020, 0)} {unidades[r.variable]}",
              f"{r.registros_que_cumplen} de {r.registros}", f"{num(r.porcentaje, 1)} \\%",
              num(r.media, 1), num(r.coef_variacion)] for r in c.itertuples()]
    return tabular("lcccccc"[:6], ["Variable", "Umbral", "Cumplen", "Porcentaje", "Media",
                                   "Coef.~de variación"], filas)


def tabla_retencion(r: pd.DataFrame) -> str:
    filas = []
    orden = [("simulador saturado", "subida_mbps", "Simulador con saturación, subida"),
             ("simulador saturado", "bajada_mbps", "Simulador con saturación, bajada"),
             ("simulador saturado", "lux", "Modelo empírico, iluminancia"),
             ("simulador saturado", "latencia_ms", "Modelo empírico, latencia"),
             ("fórmula (3), todos", "subida_mbps", "Fórmula (3), subida, todos los registros"),
             ("fórmula (3), 1 usuario", "subida_mbps", "Fórmula (3), subida, 1 usuario")]
    for modelo, variable, etiqueta in orden:
        t = r[(r["modelo"] == modelo) & (r["variable"] == variable)].set_index("altura_retenida")
        filas.append([etiqueta, *[num(t.loc[h, "R2"]) for h in (0, 72, 145, "todas")],
                      num(t.loc["todas", "RMSE"], 1)])
    return tabular("lccccc", ["Modelo y variable", "0 cm", "72 cm", "145 cm", "Conjunto", "RMSE"], filas)


def tabla_distribuciones(d: pd.DataFrame) -> str:
    nombres = ["Medido", "Sintético, volumen continuo", "Sintético, malla"]
    filas = [[n, num(r.subida_media, 1), num(r.subida_mediana, 1), num(r.pct_sobre_50, 1),
              num(r.pct_sobre_50_1u, 1), num(r.pct_sobre_50_2u, 1), num(r.latencia_mediana, 0)]
             for n, r in zip(nombres, d.itertuples())]
    return tabular("lcccccc", ["Conjunto", "Media", "Mediana", "\\% $\\geq$ 50", "1 usuario",
                               "2 usuarios", "Latencia"], filas)


def tabla_modelos(resumen: pd.DataFrame, ic: pd.DataFrame) -> str:
    filas = []
    for configuracion in CONFIGURACIONES:
        for modelo in MODELOS:
            def elegir(t, protocolo):
                return t[(t["protocolo"] == protocolo) & (t["configuracion"] == configuracion)
                         & (t["modelo"] == modelo)].iloc[0]
            s, m = elegir(resumen, LIMPIO), elegir(resumen, MEDIDO)
            i = elegir(ic, LIMPIO)
            filas.append([NOMBRE_ZONA[configuracion], modelo.capitalize(), num(s["R2"]),
                          intervalo(i["R2_ic_bajo"], i["R2_ic_alto"]), num(s["MAE"], 1), num(s["AUC"]),
                          intervalo(i["AUC_ic_bajo"], i["AUC_ic_alto"]), num(s["AUC_PR"]), num(s["F1"]),
                          num(m["R2"]), num(m["AUC"])])
    return tabular("llccccccccc", ["Config.", "Modelo", "R²", "IC 95 \\%", "MAE", "AUC", "IC 95 \\%",
                                   "AUC-PR", "F1", "R² med.", "AUC med."], filas)


def tabla_diferencias(t: pd.DataFrame, primera: str) -> str:
    filas = []
    for r in t[t["protocolo"] == LIMPIO].to_dict("records"):
        filas.append([str(r[primera]).capitalize(), num(r["dif_R2"]),
                      intervalo(r["dif_R2_ic_bajo"], r["dif_R2_ic_alto"]),
                      "sí" if r["significativa_R2"] else "no", num(r["dif_AUC"]),
                      intervalo(r["dif_AUC_ic_bajo"], r["dif_AUC_ic_alto"]),
                      "sí" if r["significativa_AUC"] else "no"])
    return filas


def tabla_entre_modelos(t: pd.DataFrame) -> str:
    t = t.assign(par=t["configuracion"].str.capitalize() + ", frente a "
                 + t["comparacion"].str.replace(f"{BOSQUE} menos ", "", regex=False))
    return tabular("lcccccc", ["Configuración y modelo", "$\\Delta$R²", "IC 95 \\%", "Excluye 0",
                               "$\\Delta$AUC", "IC 95 \\%", "Excluye 0"], tabla_diferencias(t, "par"))


def tabla_costo_posicion(t: pd.DataFrame) -> str:
    return tabular("lcccccc", ["Modelo", "$\\Delta$R²", "IC 95 \\%", "Excluye 0", "$\\Delta$AUC",
                               "IC 95 \\%", "Excluye 0"], tabla_diferencias(t, "modelo"))


def tabla_importancia(t: pd.DataFrame) -> str:
    nombres = {"radial_cm": "Distancia radial", "altura_cm": "Altura", "d_cm": "Distancia al emisor",
               "phi_grados": "Ángulo de irradiación", "usuarios": "Usuarios", "lux": "Iluminancia",
               "latencia_ms": "Latencia"}
    filas = [[NOMBRE_ZONA[r.configuracion], nombres[r.caracteristica], num(r.caida_R2), num(r.caida_AUC)]
             for r in t.sort_values(["configuracion", "caida_R2"], ascending=[False, False]).itertuples()]
    return tabular("llcc", ["Configuración", "Característica", "Caída de R²", "Caída de AUC"], filas)


def tabla_desglose(d: pd.DataFrame) -> str:
    t = d[(d["modelo"] == BOSQUE) & d["configuracion"].isin(["completa", "sin posición"])]
    filas = []
    for (corte, valor), g in t.groupby(["corte", "valor"], sort=False):
        c = g.set_index("configuracion")
        etiqueta = f"{valor} usuario(s)" if corte == "usuarios" else f"{valor} cm"
        filas.append([etiqueta, str(c.loc["completa", "registros"]), str(c.loc["completa", "positivos"]),
                      num(c.loc["completa", "R2"]), num(c.loc["completa", "AUC"]),
                      num(c.loc["sin posición", "R2"]), num(c.loc["sin posición", "AUC"])])
    return tabular("lcccccc", ["Corte", "Registros", "Positivos", "R² completa", "AUC completa",
                               "R² sin posición", "AUC sin posición"], filas)


def tabla_contraste(c: pd.DataFrame) -> str:
    def valor(x):
        return num(x, 1) if abs(x) >= 10 else num(x)
    filas = [[r.cifra.replace("%", "\\%").replace("R²", "R\\textsuperscript{2}"), valor(r.anteproyecto),
              valor(r.recalculado), r.estado] for r in c.itertuples()]
    return tabular("lccl", ["Cifra", "Anteproyecto", "Recalculado", "Estado"], filas)


def generar_tablas(carac: dict, retencion, distribuciones, comparacion: dict, contraste):
    escribir("conformidad", tabla_conformidad(carac["conformidad"]))
    escribir("retencion", tabla_retencion(retencion))
    escribir("distribuciones", tabla_distribuciones(distribuciones))
    escribir("modelos", tabla_modelos(comparacion["resumen"], comparacion["intervalos"]))
    escribir("entre_modelos", tabla_entre_modelos(comparacion["entre_modelos"]))
    escribir("costo_posicion", tabla_costo_posicion(comparacion["costo_posicion"]))
    escribir("importancia", tabla_importancia(comparacion["importancia"]))
    escribir("desglose", tabla_desglose(comparacion["desglose"]))
    escribir("contraste", tabla_contraste(contraste))
