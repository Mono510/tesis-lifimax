"""Figuras de la memoria. Se regeneran con run_all.py y no se editan a mano."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter
from sklearn.metrics import precision_recall_curve

from .modelo_fisico import ALTURAS, HILL, HILL_FICHA, POTENCIA, ajustar_medias, formas, medias, metricas
from .modelos import (ALTURA, CONFIGURACIONES, LINEA_BASE, MODELOS, BOSQUE, PERCEPTRON, PROCESO_GAUSSIANO,
                      REFERENCIA,
                      SIN_COORDENADAS, SINTETICOS)
from .rutas import FIGURES, REFERENCIA_SUBIDA, SEMILLA
from .sintetico import pesos_importancia, posiciones_malla, simular
from .tablas import ARCHIVO_APRENDIZAJE, NOMBRE_VARIABLE

SERIES = {0: "#2a78d6", 72: "#eb6834", 145: "#1baf7a"}
# Además del color, cada altura tiene su forma; la carga se marca con relleno.
MARCA_ALTURA = {0: "o", 72: "s", 145: "D"}
COLOR_MODELO = {LINEA_BASE: "#eb6834", BOSQUE: "#2a78d6", PERCEPTRON: "#1baf7a", PROCESO_GAUSSIANO: "#8a5cd1"}
MARCA_MODELO = {LINEA_BASE: "s", BOSQUE: "o", PERCEPTRON: "^", PROCESO_GAUSSIANO: "D"}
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
        "font.size": 11.5, "legend.fontsize": 10, "pdf.fonttype": 42, "axes.edgecolor": TINTA_SUAVE, "axes.labelcolor": TINTA_SUAVE,
        "xtick.color": TINTA_SUAVE, "ytick.color": TINTA_SUAVE, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": REJILLA,
        "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
    })


def decimal_con_coma(eje):
    eje.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}".replace(".", ",")))


def guardar(figura, nombre: str):
    FIGURES.mkdir(parents=True, exist_ok=True)
    figura.savefig(FIGURES / f"{nombre}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    figura.savefig(FIGURES / f"{nombre}.png", dpi=200, bbox_inches="tight")
    plt.close(figura)


def predicciones_retenidas(base: pd.DataFrame) -> pd.DataFrame:
    """Cada altura se predice con ajustes que no la vieron: las tres formas y los modelos empíricos."""
    partes = []
    for altura in ALTURAS:
        fuera = base["altura_cm"] == altura
        tr, te = base[~fuera], base[fuera]
        comun = {"altura": altura, "radial": te["radial_cm"].values + DESPLAZAMIENTO[altura],
                 "usuarios": te["usuarios"].values}
        for variable, _ in TASAS:
            partes.append(pd.DataFrame({**comun, "variable": variable, "medido": te[variable].values,
                                        **formas(tr, te, variable)}))
        empiricos = medias(ajustar_medias(tr), te)
        for variable, *_ in EMPIRICOS:
            partes.append(pd.DataFrame({**comun, "variable": variable, "medido": te[variable].values,
                                        EMPIRICO: empiricos[variable].values}))
    return pd.concat(partes, ignore_index=True)


def puntos(eje, x, y, altura: int, usuarios, bajo: float, alto: float):
    """Dibuja por carga, y marca con triángulos los valores que quedan fuera de [bajo, alto]."""
    x, y, usuarios = np.asarray(x, float), np.asarray(y, float), np.asarray(usuarios)
    color = SERIES[altura]
    for carga in (1, 2):
        dentro = (usuarios == carga) & (y >= bajo) & (y <= alto)
        eje.scatter(x[dentro], y[dentro], s=28, marker=MARCA_ALTURA[altura], linewidth=1.0,
                    facecolor=color if carga == 1 else "white", edgecolor=color, zorder=3)
    arriba, abajo = y > alto, y < bajo
    eje.scatter(x[arriba], np.full(arriba.sum(), alto), s=40, marker="^", color=color, zorder=4, clip_on=False)
    eje.scatter(x[abajo], np.full(abajo.sum(), bajo), s=40, marker="v", color=color, zorder=4, clip_on=False)


def leyenda_marcas(figura, ncol: int = 4):
    """Leyenda de alturas, carga y valores fuera de escala, bajo los paneles para no tapar datos."""
    from matplotlib.lines import Line2D
    manejadores = [Line2D([], [], ls="--", color=TINTA_SUAVE, label="Predicción perfecta")]
    manejadores += [Line2D([], [], ls="", marker=MARCA_ALTURA[h], color=SERIES[h], label=f"Retenida: {h} cm")
                    for h in ALTURAS]
    manejadores += [Line2D([], [], ls="", marker="o", color=TINTA_SUAVE, label="1 usuario"),
                    Line2D([], [], ls="", marker="o", markerfacecolor="white", color=TINTA_SUAVE,
                           label="2 usuarios"),
                    Line2D([], [], ls="", marker="^", color=TINTA_SUAVE, label="Fuera de escala")]
    figura.legend(handles=manejadores, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=ncol)


def predicho_vs_medido(p: pd.DataFrame):
    """Resumen de las tres formas para la subida."""
    t = p[p["variable"] == "subida_mbps"]
    figura, ejes = plt.subplots(1, 3, figsize=(6.6, 3.0), sharex=True, sharey=True)
    limite = 160
    for eje, forma in zip(ejes, (POTENCIA, HILL_FICHA, HILL)):
        eje.plot([0, limite], [0, limite], color=TINTA_SUAVE, lw=1, ls="--", label="Predicción perfecta")
        for altura, g in t.groupby("altura"):
            puntos(eje, g["medido"], g[forma], altura, g["usuarios"], 0, limite)
        r2 = metricas(t["medido"], t[forma])["R2"]
        eje.set_title(f"{forma[0].upper()}{forma[1:]}\nR² = {r2:.2f}".replace(".", ","), fontsize=11, color=TINTA, loc="left")
        eje.set_xlim(0, 80)
        eje.set_ylim(0, limite)
        eje.set_xlabel("Subida medida (Mbit/s)")
    ejes[0].set_ylabel("Subida predicha (Mbit/s)")
    figura.tight_layout()
    leyenda_marcas(figura)
    guardar(figura, "predicho_vs_medido")


def dispersion(eje, t: pd.DataFrame, columna: str, limite: float, nombre: str, unidad: str):
    """Predicho frente a medido, coloreado por la altura retenida."""
    eje.plot([0, limite], [0, limite], color=TINTA_SUAVE, lw=1, ls="--", label="Predicción perfecta")
    for altura, g in t.groupby("altura"):
        puntos(eje, g["medido"], g[columna], altura, g["usuarios"], 0, limite)
    r2 = metricas(t["medido"], t[columna])["R2"]
    eje.set_title(f"{nombre}\nR² = {r2:.2f}".replace(".", ","), fontsize=11, color=TINTA, loc="left")
    eje.set_xlim(0, limite)
    eje.set_ylim(0, limite)
    eje.set_xlabel(f"{nombre} medida ({unidad})")
    eje.set_ylabel(f"{nombre} predicha ({unidad})")


def error_radial(eje, t: pd.DataFrame, columna: str, unidad: str, tope: float):
    """Medido menos predicho según la distancia al eje del emisor."""
    eje.axhline(0, color=TINTA_SUAVE, lw=1, ls="--")
    for altura, g in t.groupby("altura"):
        puntos(eje, g["radial"], g["medido"] - g[columna], altura, g["usuarios"], -tope, tope)
    eje.set_ylim(-tope * 1.1, tope * 1.1)
    eje.set_xticks([0, 75, 106])
    eje.set_title("Error según la posición", fontsize=11, color=TINTA, loc="left")
    eje.set_xlabel("Distancia radial (cm)")
    eje.set_ylabel(f"Medido − predicho ({unidad})")
    decimal_con_coma(eje.yaxis)


def por_modelo(p: pd.DataFrame):
    """Una figura por forma de la tasa: subida, bajada y el error de la subida según el radio."""
    for forma, archivo in ARCHIVO_MODELO.items():
        figura, ejes = plt.subplots(1, 3, figsize=(6.8, 2.9))
        for eje, (variable, nombre) in zip(ejes, TASAS):
            dispersion(eje, p[p["variable"] == variable], forma, 160, nombre, "Mbit/s")
        error_radial(ejes[2], p[p["variable"] == "subida_mbps"], forma, "Mbit/s", 80)
        figura.tight_layout()
        leyenda_marcas(figura)
        guardar(figura, archivo)
    for variable, nombre, unidad, archivo in EMPIRICOS:
        t = p[p["variable"] == variable]
        limite = float(np.ceil(1.05 * max(t["medido"].max(), t[EMPIRICO].max()) / 10) * 10)
        figura, ejes = plt.subplots(1, 2, figsize=(5.4, 2.8))
        dispersion(ejes[0], t, EMPIRICO, limite, nombre, unidad)
        error_radial(ejes[1], t, EMPIRICO, unidad, float(np.abs(t["medido"] - t[EMPIRICO]).max()))
        figura.tight_layout()
        leyenda_marcas(figura, ncol=3)
        guardar(figura, archivo)


def acumulada(x, pesos=None) -> tuple:
    orden = np.argsort(x)
    w = np.ones(len(x)) if pesos is None else pesos
    return x[orden], np.cumsum(w[orden]) / w.sum()


def distribuciones(base: pd.DataFrame, sinteticos: pd.DataFrame, sim: dict):
    malla = simular(sim, posiciones_malla(base, 50), np.random.default_rng(SEMILLA + 1))
    pesos = pesos_importancia(sinteticos, base)
    figura, eje = plt.subplots(figsize=(6.4, 3.0))
    curvas = (("Medido (81 registros)", base["subida_mbps"].values, None, TINTA, 2.2, "-"),
              ("Sintético ponderado por importancia", sinteticos["subida_mbps"].values, pesos, "#2a78d6", 1.6, "-"),
              ("Sintético remuestreado en la malla", malla["subida_mbps"].values, None, "#1baf7a", 1.4, "--"),
              ("Sintético en volumen continuo", sinteticos["subida_mbps"].values, None, "#eb6834", 1.6, "-"))
    for nombre, x, w, color, ancho, linea in curvas:
        xs, ys = acumulada(x, w)
        eje.step(xs, ys, where="post", color=color, lw=ancho, ls=linea, label=nombre)
    eje.axvline(REFERENCIA_SUBIDA, color=TINTA_SUAVE, lw=1, ls="--")
    eje.text(REFERENCIA_SUBIDA + 1, 0.05, "Referencia: 50 Mbit/s", fontsize=9.5, color=TINTA_SUAVE)
    eje.set_xlabel("Subida (Mbit/s)")
    eje.set_ylabel("Proporción acumulada")
    eje.set_xlim(0, 75)
    eje.set_ylim(0, 1.02)
    decimal_con_coma(eje.yaxis)
    eje.legend(loc="upper left", fontsize=9.5)
    guardar(figura, "distribuciones")


def distribuciones_variables(base: pd.DataFrame, sinteticos: pd.DataFrame):
    """Distribución acumulada de cada variable generada frente a la medida."""
    pesos = pesos_importancia(sinteticos, base)
    variables = (("subida_mbps", "Subida (Mbit/s)"), ("bajada_mbps", "Bajada (Mbit/s)"),
                 ("lux", "Iluminancia (lx)"), ("latencia_ms", "Latencia (ms)"))
    figura, ejes = plt.subplots(2, 2, figsize=(6.4, 4.8), sharey=True)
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
    ejes[0, 0].legend(loc="lower right", fontsize=9.5)
    figura.tight_layout()
    guardar(figura, "distribuciones_variables")


def comparacion_modelos(intervalos: pd.DataFrame):
    """MAE y AUC-PR en dos paneles con su propio eje, con intervalos al 95 %."""
    t = intervalos[(intervalos["esquema"] == ALTURA) & (intervalos["regimen"] == SINTETICOS)]
    configuraciones = [SIN_COORDENADAS, REFERENCIA]
    figura, ejes = plt.subplots(1, 2, figsize=(6.4, 3.0), sharey=True)
    for eje, (metrica, titulo) in zip(ejes, (("MAE", "Error absoluto medio (Mbit/s)"), ("AUC_PR", "AUC-PR"))):
        for k, modelo in enumerate(MODELOS):
            for i, configuracion in enumerate(configuraciones):
                f = t[(t["modelo"] == modelo) & (t["configuracion"] == configuracion)].iloc[0]
                y = i + (k - (len(MODELOS) - 1) / 2) * 0.18
                eje.plot([f[f"{metrica}_bajo"], f[f"{metrica}_alto"]], [y, y], color=COLOR_MODELO[modelo],
                         lw=1.6, solid_capstyle="round")
                eje.scatter(f[metrica], y, s=48, marker=MARCA_MODELO[modelo], color=COLOR_MODELO[modelo],
                            edgecolor="white", linewidth=0.6, zorder=3,
                            label=modelo.capitalize() if i == 0 else None)
        eje.set_title(titulo, fontsize=9, color=TINTA, loc="left")
        eje.grid(axis="y", visible=False)
        decimal_con_coma(eje.xaxis)
    ejes[0].set_yticks(range(len(configuraciones)))
    ejes[0].set_yticklabels([c.capitalize() for c in configuraciones])
    ejes[0].invert_yaxis()
    manejadores, etiquetas = ejes[0].get_legend_handles_labels()
    figura.legend(manejadores, etiquetas, loc="upper center", ncol=2, fontsize=9.5, bbox_to_anchor=(0.5, 1.16))
    guardar(figura, "comparacion_modelos")


def aprendizaje_por_modelo(base: pd.DataFrame, comparacion: dict):
    """Una figura por modelo de aprendizaje, en retención de altura y con sintéticos sin ponderar."""
    t = comparacion["predicciones"]
    configuraciones = (SIN_COORDENADAS, REFERENCIA)
    m = (t[(t["esquema"] == ALTURA) & (t["regimen"] == SINTETICOS) & t["configuracion"].isin(configuraciones)]
         .groupby(["configuracion", "modelo", "registro"], as_index=False)[["pred", "puntaje"]].mean()
         .merge(base[["registro", "subida_mbps", "altura_cm", "usuarios"]], on="registro")
         .rename(columns={"subida_mbps": "medido", "altura_cm": "altura"}))
    importancia = comparacion["importancia"]
    variables = CONFIGURACIONES[REFERENCIA]
    for modelo, archivo in ARCHIVO_APRENDIZAJE.items():
        figura, ejes = plt.subplots(2, 2, figsize=(6.4, 6.2))
        for eje, configuracion in zip(ejes[0], configuraciones):
            g = m[(m["modelo"] == modelo) & (m["configuracion"] == configuracion)]
            dispersion(eje, g, "pred", 100, "Subida", "Mbit/s")
            r2 = metricas(g["medido"], g["pred"])["R2"]
            eje.set_title(f"{configuracion.capitalize()}\nR² = {r2:.2f}".replace(".", ","), fontsize=11,
                          color=TINTA, loc="left")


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
        eje.set_title("Clasificación respecto de 50 Mbit/s", fontsize=11, color=TINTA, loc="left")
        eje.set_xlabel("Exhaustividad")
        eje.set_ylabel("Precisión")
        decimal_con_coma(eje.xaxis)
        decimal_con_coma(eje.yaxis)
        eje.legend(loc="lower left", fontsize=9.5)

        eje = ejes[1, 1]
        y = np.arange(len(variables))
        for k, configuracion in enumerate(configuraciones):
            i = importancia[(importancia["modelo"] == modelo) & (importancia["configuracion"] == configuracion)]
            valores = i.set_index("variable")["aumento_MAE"].reindex(variables).values
            eje.barh(y + (k - 0.5) * 0.38, valores, height=0.36, color=ESTILO_CONFIG[configuracion][0],
                     label=configuracion.capitalize())
        eje.axvline(0, color=TINTA_SUAVE, lw=0.8)
        eje.set_yticks(y)
        eje.set_yticklabels([NOMBRE_VARIABLE[v] for v in variables], fontsize=9.5)
        eje.invert_yaxis()
        eje.grid(axis="y", visible=False)
        eje.set_title("Importancia por permutación", fontsize=11, color=TINTA, loc="left")
        eje.set_xlabel("Aumento del MAE (Mbit/s)")
        decimal_con_coma(eje.xaxis)
        eje.legend(loc="lower right", fontsize=9.5)
        figura.tight_layout()
        leyenda_marcas(figura)
        guardar(figura, archivo)


def fondo_mapa(eje, g: pd.DataFrame, columna: str):
    lado = int(np.sqrt(len(g)))
    return (g["x_cm"].values.reshape(lado, lado), g["y_cm"].values.reshape(lado, lado),
            g[columna].values.reshape(lado, lado))


def mapas_cobertura(base: pd.DataFrame, m: dict):
    """Seis mapas, por altura y carga, con una sola escala de color."""
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    escala = LinearSegmentedColormap.from_list("subida", ["#f4f8fd", "#2a78d6", "#0b2f5e"])
    tope = float(np.ceil(m["campos"]["pred"].max() / 10) * 10)
    figura, ejes = plt.subplots(2, 3, figsize=(6.6, 5.4), sharex=True, sharey=True)
    medido = base.groupby(["altura_cm", "usuarios", "x_cm", "y_cm"], as_index=False)["subida_mbps"].mean()
    for fila, usuarios in enumerate((1, 2)):
        for col, altura in enumerate(ALTURAS):
            eje = ejes[fila, col]
            g = m["campos"][(m["campos"]["altura_cm"] == altura) & (m["campos"]["usuarios"] == usuarios)]
            x, y, z = fondo_mapa(eje, g, "pred")
            imagen = eje.pcolormesh(x, y, z, cmap=escala, vmin=0, vmax=tope, shading="nearest", rasterized=True)
            _, _, bajo = fondo_mapa(eje, g, "bajo")
            _, _, alto = fondo_mapa(eje, g, "alto")
            duda = ((bajo < REFERENCIA_SUBIDA) & (alto >= REFERENCIA_SUBIDA)).astype(float)
            eje.contourf(x, y, duda, levels=[0.5, 1.5], colors="none", hatches=["////"])
            if z.max() >= REFERENCIA_SUBIDA:
                eje.contour(x, y, z, levels=[REFERENCIA_SUBIDA], colors=TINTA, linewidths=1.6)
            puntos_m = medido[(medido["altura_cm"] == altura) & (medido["usuarios"] == usuarios)]
            sobre = puntos_m["subida_mbps"] >= REFERENCIA_SUBIDA
            eje.scatter([75], [75], marker="o", s=190, facecolor="none", edgecolor="#eb6834", linewidth=1.8, zorder=4)
            eje.scatter(puntos_m["x_cm"], puntos_m["y_cm"], s=30, facecolor=np.where(sobre, TINTA, "white"),
                        edgecolor=TINTA, linewidth=0.9, zorder=5, clip_on=False)
            eje.set_aspect("equal")
            eje.set_xlim(-5, 155)
            eje.set_ylim(155, -5)
            eje.set_xticks([0, 75, 150])
            eje.set_yticks([0, 75, 150])
            eje.grid(False)
            eje.set_title(f"{altura} cm, {usuarios} usuario{'s' if usuarios == 2 else ''}", fontsize=11,
                          color=TINTA, loc="left")
    for eje in ejes[1]:
        eje.set_xlabel("x (cm)")
    for eje in ejes[:, 0]:
        eje.set_ylabel("y (cm)")
    barra = figura.colorbar(imagen, ax=ejes, shrink=0.85, pad=0.02)
    barra.set_label("Subida predicha (Mbit/s)")
    manejadores = [Line2D([], [], color=TINTA, lw=1.6, label="Contorno de 50 Mbit/s"),
                   Patch(facecolor="white", edgecolor=TINTA_SUAVE, hatch="////", label="El IC 95 % cruza 50"),
                   Line2D([], [], ls="", marker="o", color=TINTA, label="Medido ≥ 50 Mbit/s"),
                   Line2D([], [], ls="", marker="o", markerfacecolor="white", color=TINTA, label="Medido < 50 Mbit/s"),
                   Line2D([], [], ls="", marker="o", markerfacecolor="none", color="#eb6834", markersize=10,
                          label="AP sobre E")]
    figura.legend(handles=manejadores, loc="lower center", ncol=3, fontsize=9.5, bbox_to_anchor=(0.45, -0.06))
    guardar(figura, "mapas_cobertura")


def fraccion_area(m: dict):
    """Fracción del cuadrado medido sobre cada umbral, según la altura y la carga."""
    c = m["area_continua"]
    figura, ejes = plt.subplots(1, 2, figsize=(6.4, 2.9), sharey=True)
    estilos = {40.0: ("#9a9993", "--"), REFERENCIA_SUBIDA: (TINTA, "-"), 60.0: ("#9a9993", ":")}
    for eje, usuarios in zip(ejes, (1, 2)):
        for umbral, (color, linea) in estilos.items():
            g = c[(c["usuarios"] == usuarios) & (c["umbral"] == umbral)]
            if umbral == REFERENCIA_SUBIDA:
                eje.fill_between(g["altura_cm"], 100 * g["ic_bajo"], 100 * g["ic_alto"], color="#2a78d6",
                                 alpha=0.18, linewidth=0, label="IC 95 % para 50 Mbit/s")
            eje.plot(g["altura_cm"], 100 * g["fraccion"], color=color, ls=linea, lw=1.8,
                     label=f"Sobre {umbral:.0f} Mbit/s")
        eje.set_title(f"{usuarios} usuario{'s' if usuarios == 2 else ''}", fontsize=11, color=TINTA, loc="left")
        eje.set_xlabel("Altura del receptor (cm)")
        eje.set_xticks([0, 72, 145])
        eje.set_ylim(0, 100)
    ejes[0].set_ylabel("Área del cuadrado (%)")
    ejes[1].legend(loc="upper left", fontsize=9.5)
    figura.tight_layout()
    guardar(figura, "fraccion_area")


def cdf_area(base: pd.DataFrame, m: dict):
    """Distribución de la subida predicha sobre el área, frente a las filas medidas."""
    figura, ejes = plt.subplots(1, 2, figsize=(6.4, 2.9), sharey=True)
    lineas = {0: "-", 72: "--", 145: ":"}
    for eje, usuarios in zip(ejes, (1, 2)):
        for altura in ALTURAS:
            g = m["campos"][(m["campos"]["altura_cm"] == altura) & (m["campos"]["usuarios"] == usuarios)]
            xs, ys = acumulada(g["pred"].values)
            eje.plot(xs, ys, color=SERIES[altura], ls=lineas[altura], lw=1.8, label=f"Área a {altura} cm")
        medidas = base.loc[base["usuarios"] == usuarios, "subida_mbps"].values
        xs, ys = acumulada(medidas)
        eje.step(xs, ys, where="post", color=TINTA, lw=1.4, label="Filas medidas")
        eje.axvline(REFERENCIA_SUBIDA, color=TINTA_SUAVE, lw=1, ls="--")
        eje.set_title(f"{usuarios} usuario{'s' if usuarios == 2 else ''}", fontsize=11, color=TINTA, loc="left")
        eje.set_xlabel("Subida (Mbit/s)")
        eje.set_xlim(0, 85)
        decimal_con_coma(eje.yaxis)
    ejes[0].set_ylabel("Proporción acumulada")
    ejes[0].legend(loc="lower right", fontsize=9.5)
    figura.tight_layout()
    guardar(figura, "cdf_area")


def generar_figuras(base, sinteticos, sim, comparacion: dict, mapas: dict = None):
    estilo()
    p = predicciones_retenidas(base)
    predicho_vs_medido(p)
    por_modelo(p)
    distribuciones(base, sinteticos, sim)
    distribuciones_variables(base, sinteticos)
    comparacion_modelos(comparacion["intervalos"])
    aprendizaje_por_modelo(base, comparacion)
    if mapas is not None:
        mapas_cobertura(base, mapas)
        fraccion_area(mapas)
        cdf_area(base, mapas)
