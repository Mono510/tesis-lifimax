"""Figuras de la memoria. Se regeneran con run_all.py y no se editan a mano."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter
from sklearn.metrics import precision_recall_curve

from .modelo_fisico import ALTURAS, HILL, HILL_FICHA, POTENCIA, ajustar_medias, formas, medias, metricas
from .modelos import (ALTURA, CONFIGURACIONES, LINEA_BASE, MODELOS, BOSQUE, PERCEPTRON, REFERENCIA,
                      SIN_COORDENADAS, SINTETICOS)
from .rutas import FIGURES, REFERENCIA_SUBIDA, SEMILLA
from .sintetico import pesos_importancia, posiciones_malla, simular
from .tablas import ARCHIVO_APRENDIZAJE, NOMBRE_VARIABLE

SERIES = {0: "#2a78d6", 72: "#eb6834", 145: "#1baf7a"}
COLOR_MODELO = {LINEA_BASE: "#eb6834", BOSQUE: "#2a78d6", PERCEPTRON: "#1baf7a"}
MARCA_MODELO = {LINEA_BASE: "s", BOSQUE: "o", PERCEPTRON: "^"}
TINTA, TINTA_SUAVE, REJILLA = "#0b0b0b", "#52514e", "#e4e3df"
EMPIRICO = "modelo empírico"
ARCHIVO_MODELO = {POTENCIA: "modelo_potencia", HILL_FICHA: "modelo_hill_ficha", HILL: "modelo_hill_libre"}
# Separa en el eje de la distancia radial los puntos de cada altura, que comparten radio.
DESPLAZAMIENTO = {0: -4, 72: 0, 145: 4}
TASAS = (("subida_mbps", "Subida"), ("bajada_mbps", "Bajada"))
EMPIRICOS = (("lux", "Iluminancia", "lx", "modelo_iluminancia"), ("latencia_ms", "Latencia", "ms", "modelo_latencia"))
# Las configuraciones van en tinta, para no confundirse con los colores de altura.
ESTILO_CONFIG = {SIN_COORDENADAS: (TINTA, "-"), REFERENCIA: ("#9a9993", "--")}


def estilo():
    plt.rcParams.update({
        "font.size": 9, "axes.edgecolor": TINTA_SUAVE, "axes.labelcolor": TINTA_SUAVE,
        "xtick.color": TINTA_SUAVE, "ytick.color": TINTA_SUAVE, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": REJILLA,
        "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
    })


def decimal_con_coma(eje):
    eje.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}".replace(".", ",")))


def guardar(figura, nombre: str):
    FIGURES.mkdir(parents=True, exist_ok=True)
    figura.savefig(FIGURES / f"{nombre}.pdf", bbox_inches="tight")
    figura.savefig(FIGURES / f"{nombre}.png", dpi=200, bbox_inches="tight")
    plt.close(figura)


def predicciones_retenidas(base: pd.DataFrame) -> pd.DataFrame:
    """Cada altura se predice con ajustes que no la vieron: las tres formas y los modelos empíricos."""
    partes = []
    for altura in ALTURAS:
        fuera = base["altura_cm"] == altura
        tr, te = base[~fuera], base[fuera]
        comun = {"altura": altura, "radial": te["radial_cm"].values + DESPLAZAMIENTO[altura]}
        for variable, _ in TASAS:
            partes.append(pd.DataFrame({**comun, "variable": variable, "medido": te[variable].values,
                                        **formas(tr, te, variable)}))
        empiricos = medias(ajustar_medias(tr), te)
        for variable, *_ in EMPIRICOS:
            partes.append(pd.DataFrame({**comun, "variable": variable, "medido": te[variable].values,
                                        EMPIRICO: empiricos[variable].values}))
    return pd.concat(partes, ignore_index=True)


def predicho_vs_medido(p: pd.DataFrame):
    """Resumen de las tres formas para la subida."""
    t = p[p["variable"] == "subida_mbps"]
    figura, ejes = plt.subplots(1, 3, figsize=(7.4, 2.9), sharex=True, sharey=True)
    limite = 160
    for eje, forma in zip(ejes, (POTENCIA, HILL_FICHA, HILL)):
        eje.plot([0, limite], [0, limite], color=TINTA_SUAVE, lw=1, ls="--", label="Predicción perfecta")
        for altura, g in t.groupby("altura"):
            eje.scatter(g["medido"], g[forma].clip(upper=limite), s=20, color=SERIES[altura],
                        edgecolor="white", linewidth=0.5, label=f"Retenida: {altura} cm")
        r2 = metricas(t["medido"], t[forma])["R2"]
        eje.set_title(f"{forma[0].upper()}{forma[1:]}\nR² = {r2:.2f}".replace(".", ","), fontsize=8.5, color=TINTA, loc="left")
        eje.set_xlim(0, 80)
        eje.set_ylim(0, limite)
        eje.set_xlabel("Subida medida (Mbit/s)")
    ejes[0].set_ylabel("Subida predicha (Mbit/s)")
    ejes[2].legend(loc="upper left", fontsize=7)
    guardar(figura, "predicho_vs_medido")


def dispersion(eje, t: pd.DataFrame, columna: str, limite: float, nombre: str, unidad: str):
    """Predicho frente a medido, coloreado por la altura retenida."""
    eje.plot([0, limite], [0, limite], color=TINTA_SUAVE, lw=1, ls="--", label="Predicción perfecta")
    for altura, g in t.groupby("altura"):
        eje.scatter(g["medido"], g[columna].clip(0, limite), s=18, color=SERIES[altura],
                    edgecolor="white", linewidth=0.5, label=f"Retenida: {altura} cm")
    r2 = metricas(t["medido"], t[columna])["R2"]
    eje.set_title(f"{nombre}\nR² = {r2:.2f}".replace(".", ","), fontsize=8.5, color=TINTA, loc="left")
    eje.set_xlim(0, limite)
    eje.set_ylim(0, limite)
    eje.set_xlabel(f"{nombre} medida ({unidad})")
    eje.set_ylabel(f"{nombre} predicha ({unidad})")


def error_radial(eje, t: pd.DataFrame, columna: str, unidad: str, tope: float):
    """Medido menos predicho según la distancia al eje del emisor."""
    eje.axhline(0, color=TINTA_SUAVE, lw=1, ls="--")
    for altura, g in t.groupby("altura"):
        eje.scatter(g["radial"], (g["medido"] - g[columna]).clip(-tope, tope), s=18, color=SERIES[altura],
                    edgecolor="white", linewidth=0.5)
    eje.set_ylim(-tope * 1.05, tope * 1.05)
    eje.set_xticks([0, 75, 106])
    eje.set_title("Error según la posición", fontsize=8.5, color=TINTA, loc="left")
    eje.set_xlabel("Distancia radial (cm)")
    eje.set_ylabel(f"Medido − predicho ({unidad})")
    decimal_con_coma(eje.yaxis)


def por_modelo(p: pd.DataFrame):
    """Una figura por forma de la tasa: subida, bajada y el error de la subida según el radio."""
    for forma, archivo in ARCHIVO_MODELO.items():
        figura, ejes = plt.subplots(1, 3, figsize=(7.6, 2.7))
        for eje, (variable, nombre) in zip(ejes, TASAS):
            dispersion(eje, p[p["variable"] == variable], forma, 160, nombre, "Mbit/s")
        error_radial(ejes[2], p[p["variable"] == "subida_mbps"], forma, "Mbit/s", 80)
        ejes[0].legend(loc="upper left", fontsize=6.5)
        figura.tight_layout()
        guardar(figura, archivo)
    for variable, nombre, unidad, archivo in EMPIRICOS:
        t = p[p["variable"] == variable]
        limite = float(np.ceil(1.05 * max(t["medido"].max(), t[EMPIRICO].max()) / 10) * 10)
        figura, ejes = plt.subplots(1, 2, figsize=(5.6, 2.7))
        dispersion(ejes[0], t, EMPIRICO, limite, nombre, unidad)
        error_radial(ejes[1], t, EMPIRICO, unidad, float(np.abs(t["medido"] - t[EMPIRICO]).max()))
        ejes[0].legend(loc="upper left", fontsize=6.5)
        figura.tight_layout()
        guardar(figura, archivo)


def acumulada(x, pesos=None) -> tuple:
    orden = np.argsort(x)
    w = np.ones(len(x)) if pesos is None else pesos
    return x[orden], np.cumsum(w[orden]) / w.sum()


def distribuciones(base: pd.DataFrame, sinteticos: pd.DataFrame, sim: dict):
    malla = simular(sim, posiciones_malla(base, 50), np.random.default_rng(SEMILLA + 1))
    pesos = pesos_importancia(sinteticos, base)
    figura, eje = plt.subplots(figsize=(7, 3))
    curvas = (("Medido (81 registros)", base["subida_mbps"].values, None, TINTA, 2.2, "-"),
              ("Sintético ponderado por importancia", sinteticos["subida_mbps"].values, pesos, "#2a78d6", 1.6, "-"),
              ("Sintético remuestreado en la malla", malla["subida_mbps"].values, None, "#1baf7a", 1.4, "--"),
              ("Sintético en volumen continuo", sinteticos["subida_mbps"].values, None, "#eb6834", 1.6, "-"))
    for nombre, x, w, color, ancho, linea in curvas:
        xs, ys = acumulada(x, w)
        eje.step(xs, ys, where="post", color=color, lw=ancho, ls=linea, label=nombre)
    eje.axvline(REFERENCIA_SUBIDA, color=TINTA_SUAVE, lw=1, ls="--")
    eje.text(REFERENCIA_SUBIDA + 1, 0.05, "Referencia: 50 Mbit/s", fontsize=8, color=TINTA_SUAVE)
    eje.set_xlabel("Subida (Mbit/s)")
    eje.set_ylabel("Proporción acumulada")
    eje.set_xlim(0, 75)
    eje.set_ylim(0, 1.02)
    decimal_con_coma(eje.yaxis)
    eje.legend(loc="upper left", fontsize=8)
    guardar(figura, "distribuciones")


def distribuciones_variables(base: pd.DataFrame, sinteticos: pd.DataFrame):
    """Distribución acumulada de cada variable generada frente a la medida."""
    pesos = pesos_importancia(sinteticos, base)
    variables = (("subida_mbps", "Subida (Mbit/s)"), ("bajada_mbps", "Bajada (Mbit/s)"),
                 ("lux", "Iluminancia (lx)"), ("latencia_ms", "Latencia (ms)"))
    figura, ejes = plt.subplots(2, 2, figsize=(7, 4.8), sharey=True)
    for eje, (variable, nombre) in zip(ejes.flat, variables):
        curvas = (("Medido (81 registros)", base[variable].values, None, TINTA, 2, "-"),
                  ("Sintético ponderado", sinteticos[variable].values, pesos, "#2a78d6", 1.5, "-"),
                  ("Sintético sin ponderar", sinteticos[variable].values, None, "#eb6834", 1.5, "--"))
        for etiqueta, x, w, color, ancho, linea in curvas:
            xs, ys = acumulada(x.astype(float), w)
            eje.step(xs, ys, where="post", color=color, lw=ancho, ls=linea, label=etiqueta)
        eje.set_title(nombre.split(" (")[0], fontsize=9, color=TINTA, loc="left")
        eje.set_xlabel(nombre)
        eje.set_ylim(0, 1.02)
        decimal_con_coma(eje.yaxis)
    for eje in ejes[:, 0]:
        eje.set_ylabel("Proporción acumulada")
    ejes[0, 0].legend(loc="lower right", fontsize=7)
    figura.tight_layout()
    guardar(figura, "distribuciones_variables")


def comparacion_modelos(intervalos: pd.DataFrame):
    """MAE y AUC-PR en dos paneles con su propio eje, con intervalos al 95 %."""
    t = intervalos[(intervalos["esquema"] == ALTURA) & (intervalos["regimen"] == SINTETICOS)]
    configuraciones = [SIN_COORDENADAS, REFERENCIA]
    figura, ejes = plt.subplots(1, 2, figsize=(7, 2.5), sharey=True)
    for eje, (metrica, titulo) in zip(ejes, (("MAE", "Error absoluto medio (Mbit/s)"), ("AUC_PR", "AUC-PR"))):
        for k, modelo in enumerate(MODELOS):
            for i, configuracion in enumerate(configuraciones):
                f = t[(t["modelo"] == modelo) & (t["configuracion"] == configuracion)].iloc[0]
                y = i + (k - 1) * 0.22
                eje.plot([f[f"{metrica}_bajo"], f[f"{metrica}_alto"]], [y, y], color=COLOR_MODELO[modelo],
                         lw=1.6, solid_capstyle="round")
                eje.scatter(f[metrica], y, s=30, marker=MARCA_MODELO[modelo], color=COLOR_MODELO[modelo],
                            edgecolor="white", linewidth=0.6, zorder=3,
                            label=modelo.capitalize() if i == 0 else None)
        eje.set_title(titulo, fontsize=9, color=TINTA, loc="left")
        eje.grid(axis="y", visible=False)
        decimal_con_coma(eje.xaxis)
    ejes[0].set_yticks(range(len(configuraciones)))
    ejes[0].set_yticklabels([c.capitalize() for c in configuraciones])
    ejes[0].invert_yaxis()
    manejadores, etiquetas = ejes[0].get_legend_handles_labels()
    figura.legend(manejadores, etiquetas, loc="upper center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, 1.1))
    guardar(figura, "comparacion_modelos")


def aprendizaje_por_modelo(base: pd.DataFrame, comparacion: dict):
    """Una figura por modelo de aprendizaje, en retención de altura y con sintéticos sin ponderar."""
    t = comparacion["predicciones"]
    configuraciones = (SIN_COORDENADAS, REFERENCIA)
    m = (t[(t["esquema"] == ALTURA) & (t["regimen"] == SINTETICOS) & t["configuracion"].isin(configuraciones)]
         .groupby(["configuracion", "modelo", "registro"], as_index=False)[["pred", "puntaje"]].mean()
         .merge(base[["registro", "subida_mbps", "altura_cm"]], on="registro")
         .rename(columns={"subida_mbps": "medido", "altura_cm": "altura"}))
    importancia = comparacion["importancia"]
    variables = CONFIGURACIONES[REFERENCIA]
    for modelo, archivo in ARCHIVO_APRENDIZAJE.items():
        figura, ejes = plt.subplots(2, 2, figsize=(7.2, 6.2))
        for eje, configuracion in zip(ejes[0], configuraciones):
            g = m[(m["modelo"] == modelo) & (m["configuracion"] == configuracion)]
            dispersion(eje, g, "pred", 100, "Subida", "Mbit/s")
            r2 = metricas(g["medido"], g["pred"])["R2"]
            eje.set_title(f"{configuracion.capitalize()}\nR² = {r2:.2f}".replace(".", ","), fontsize=8.5,
                          color=TINTA, loc="left")
        ejes[0, 0].legend(loc="upper left", fontsize=6.5)

        eje = ejes[1, 0]
        for configuracion in configuraciones:
            g = m[(m["modelo"] == modelo) & (m["configuracion"] == configuracion)]
            precision, exhaustividad, _ = precision_recall_curve(g["medido"] >= REFERENCIA_SUBIDA, g["puntaje"])
            color, linea = ESTILO_CONFIG[configuracion]
            eje.step(exhaustividad, precision, where="post", color=color, ls=linea, lw=1.6,
                     label=configuracion.capitalize())
        prevalencia = (base["subida_mbps"] >= REFERENCIA_SUBIDA).mean()
        eje.axhline(prevalencia, color=TINTA_SUAVE, lw=0.8, ls=":", label="Sin información")
        eje.set_xlim(0, 1.02)
        eje.set_ylim(0, 1.05)
        eje.set_title("Clasificación respecto de 50 Mbit/s", fontsize=8.5, color=TINTA, loc="left")
        eje.set_xlabel("Exhaustividad")
        eje.set_ylabel("Precisión")
        decimal_con_coma(eje.xaxis)
        decimal_con_coma(eje.yaxis)
        eje.legend(loc="lower left", fontsize=6.5)

        eje = ejes[1, 1]
        y = np.arange(len(variables))
        for k, configuracion in enumerate(configuraciones):
            i = importancia[(importancia["modelo"] == modelo) & (importancia["configuracion"] == configuracion)]
            valores = i.set_index("variable")["aumento_MAE"].reindex(variables).values
            eje.barh(y + (k - 0.5) * 0.38, valores, height=0.36, color=ESTILO_CONFIG[configuracion][0],
                     label=configuracion.capitalize())
        eje.axvline(0, color=TINTA_SUAVE, lw=0.8)
        eje.set_yticks(y)
        eje.set_yticklabels([NOMBRE_VARIABLE[v] for v in variables], fontsize=7.5)
        eje.invert_yaxis()
        eje.grid(axis="y", visible=False)
        eje.set_title("Importancia por permutación", fontsize=8.5, color=TINTA, loc="left")
        eje.set_xlabel("Aumento del MAE (Mbit/s)")
        decimal_con_coma(eje.xaxis)
        eje.legend(loc="lower right", fontsize=6.5)
        figura.tight_layout()
        guardar(figura, archivo)


def generar_figuras(base, sinteticos, sim, comparacion: dict):
    estilo()
    p = predicciones_retenidas(base)
    predicho_vs_medido(p)
    por_modelo(p)
    distribuciones(base, sinteticos, sim)
    distribuciones_variables(base, sinteticos)
    comparacion_modelos(comparacion["intervalos"])
    aprendizaje_por_modelo(base, comparacion)
