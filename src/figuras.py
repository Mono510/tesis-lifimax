"""Figuras de la memoria. Se regeneran con run_all.py y no se editan a mano."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

from .modelo_fisico import (ALTURAS, ajustar_medias, ajustar_potencia, medias, metricas,
                            predecir_potencia)
from .modelos import BOSQUE, CONFIGURACIONES, LIMPIO, LINEA_BASE, MODELOS, PERCEPTRON
from .rutas import FIGURES, SEMILLA, UMBRAL_SUBIDA
from .sintetico import posiciones_malla, simular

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
    filas = []
    for altura in ALTURAS:
        fuera = base["altura_cm"] == altura
        tr, te = base[~fuera], base[fuera]
        filas.append(pd.DataFrame({
            "altura": altura, "medido": te["subida_mbps"].values,
            "formula": predecir_potencia(ajustar_potencia(tr), te),
            "saturado": medias(ajustar_medias(tr), te)["subida_mbps"].values}))
    t = pd.concat(filas)
    figura, ejes = plt.subplots(1, 2, figsize=(7, 3.2), sharex=True, sharey=True)
    limite = 160
    paneles = (("formula", "Fórmula (3), sin tope"), ("saturado", "Simulador con saturación"))
    for eje, (columna, titulo) in zip(ejes, paneles):
        eje.plot([0, limite], [0, limite], color=TINTA_SUAVE, lw=1, ls="--", label="Predicción perfecta")
        for altura, g in t.groupby("altura"):
            eje.scatter(g["medido"], g[columna].clip(upper=limite), s=26, color=SERIES[altura],
                        edgecolor="white", linewidth=0.6, label=f"Altura retenida: {altura} cm")
        r2 = metricas(t["medido"], t[columna])["R2"]
        eje.set_title(f"{titulo}\nR² = {r2:.2f}".replace(".", ","), fontsize=9, color=TINTA, loc="left")
        eje.set_xlim(0, 80)
        eje.set_ylim(0, limite)
        eje.set_xlabel("Subida medida (Mbit/s)")
    ejes[0].set_ylabel("Subida predicha (Mbit/s)")
    ejes[1].legend(loc="upper left", fontsize=8)
    guardar(figura, "predicho_vs_medido")


def distribuciones(base: pd.DataFrame, sinteticos: pd.DataFrame, sim: dict):
    malla = simular(sim, posiciones_malla(base, 50), np.random.default_rng(SEMILLA + 1))
    figura, eje = plt.subplots(figsize=(7, 3))
    curvas = (("Medido (81 registros)", base, TINTA, 2.2),
              ("Sintético remuestreado en la malla", malla, "#2a78d6", 1.6),
              ("Sintético en volumen continuo", sinteticos, "#eb6834", 1.6))
    for nombre, t, color, ancho in curvas:
        x = np.sort(t["subida_mbps"].values)
        eje.step(x, np.arange(1, len(x) + 1) / len(x), where="post", color=color, lw=ancho, label=nombre)
    eje.axvline(UMBRAL_SUBIDA, color=TINTA_SUAVE, lw=1, ls="--")
    eje.text(UMBRAL_SUBIDA + 1, 0.05, "Umbral IMT-2020: 50 Mbit/s", fontsize=8, color=TINTA_SUAVE)
    eje.set_xlabel("Subida (Mbit/s)")
    eje.set_ylabel("Proporción acumulada")
    eje.set_xlim(0, 75)
    eje.set_ylim(0, 1.02)
    decimal_con_coma(eje.yaxis)
    eje.legend(loc="upper left", fontsize=8)
    guardar(figura, "distribuciones")


def comparacion_modelos(intervalos: pd.DataFrame):
    """R² y AUC en dos paneles con su propio eje, con intervalos al 95 %."""
    t = intervalos[intervalos["protocolo"] == LIMPIO]
    configuraciones = list(CONFIGURACIONES)
    figura, ejes = plt.subplots(1, 2, figsize=(7, 3), sharey=True)
    paneles = (("R2", "R²", (-0.6, 1)), ("AUC", "AUC", (0.75, 1.005)))
    for eje, (metrica, titulo, limites) in zip(ejes, paneles):
        for k, modelo in enumerate(MODELOS):
            for i, configuracion in enumerate(configuraciones):
                f = t[(t["modelo"] == modelo) & (t["configuracion"] == configuracion)].iloc[0]
                y = i + (k - 1) * 0.24
                bajo, alto = max(f[f"{metrica}_ic_bajo"], limites[0]), f[f"{metrica}_ic_alto"]
                eje.plot([bajo, alto], [y, y], color=COLOR_MODELO[modelo], lw=1.6, solid_capstyle="round")
                x = f[metrica]
                if x < limites[0]:
                    eje.annotate(f"{x:.1f}".replace(".", ","), (limites[0], y), xytext=(4, 3),
                                 textcoords="offset points", fontsize=7, color=TINTA_SUAVE)
                    x = limites[0]
                eje.scatter(x, y, s=30, marker=MARCA_MODELO[modelo], color=COLOR_MODELO[modelo],
                            edgecolor="white", linewidth=0.6, zorder=3,
                            label=modelo.capitalize() if i == 0 else None)
        eje.set_xlim(*limites)
        eje.set_title(titulo, fontsize=9, color=TINTA, loc="left")
        eje.set_xlabel("Mediciones en altura retenida")
        eje.grid(axis="y", visible=False)
    ejes[0].set_yticks(range(len(configuraciones)))
    ejes[0].set_yticklabels([c.capitalize() for c in configuraciones])
    ejes[0].invert_yaxis()
    for eje in ejes:
        decimal_con_coma(eje.xaxis)
    manejadores, etiquetas = ejes[0].get_legend_handles_labels()
    figura.legend(manejadores, etiquetas, loc="upper center", ncol=3, fontsize=8,
                  bbox_to_anchor=(0.5, 1.06))
    guardar(figura, "comparacion_modelos")


def generar_figuras(base, sinteticos, sim, comparacion: dict):
    estilo()
    predicho_vs_medido(base)
    distribuciones(base, sinteticos, sim)
    comparacion_modelos(comparacion["intervalos"])
