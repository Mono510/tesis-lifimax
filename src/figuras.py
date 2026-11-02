"""Figuras de la memoria. Se regeneran con run_all.py y no se editan a mano."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

from .modelo_fisico import ALTURAS, HILL, HILL_FICHA, POTENCIA, formas, metricas
from .modelos import ALTURA, LINEA_BASE, MODELOS, BOSQUE, PERCEPTRON, REFERENCIA, SIN_COORDENADAS, SINTETICOS
from .rutas import FIGURES, REFERENCIA_SUBIDA, SEMILLA
from .sintetico import pesos_importancia, posiciones_malla, simular

SERIES = {0: "#2a78d6", 72: "#eb6834", 145: "#1baf7a"}
COLOR_MODELO = {LINEA_BASE: "#eb6834", BOSQUE: "#2a78d6", PERCEPTRON: "#1baf7a"}
MARCA_MODELO = {LINEA_BASE: "s", BOSQUE: "o", PERCEPTRON: "^"}
TINTA, TINTA_SUAVE, REJILLA = "#0b0b0b", "#52514e", "#e4e3df"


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


def predicho_vs_medido(base: pd.DataFrame):
    """Cada altura se predice con un ajuste que no la vio."""
    partes = []
    for altura in ALTURAS:
        fuera = base["altura_cm"] == altura
        pred = formas(base[~fuera], base[fuera], "subida_mbps")
        partes.append(pd.DataFrame({"altura": altura, "medido": base.loc[fuera, "subida_mbps"].values, **pred}))
    t = pd.concat(partes)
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


def generar_figuras(base, sinteticos, sim, comparacion: dict):
    estilo()
    predicho_vs_medido(base)
    distribuciones(base, sinteticos, sim)
    comparacion_modelos(comparacion["intervalos"])
