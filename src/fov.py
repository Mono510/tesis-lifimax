"""Figura del ángulo de incidencia de cada posición frente al campo de visión del receptor."""
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ALTURA_AP = 230.0
ALTURAS = (0, 72, 145)
RADIOS = {"centro (E)": 0.0, "borde (B, D, F, H)": 75.0, "esquina (A, C, G, I)": 106.1}
SEMIANGULOS = {"80°": 40.0, "83°": 41.5, "90°": 45.0}


def angulo(radio, altura):
    return np.degrees(np.arctan2(radio, ALTURA_AP - altura))


def figura(destino):
    plt.rcParams.update({"font.size": 9.5, "pdf.fonttype": 42})
    fig, (izq, der) = plt.subplots(1, 2, figsize=(7.4, 3.6), gridspec_kw={"width_ratios": [1.25, 1]})

    # Vista lateral: el receptor mira hacia arriba y su cono se abre desde el plano de recepción.
    izq.axhline(ALTURA_AP, color="0.6", lw=0.8)
    izq.plot(0, ALTURA_AP, marker="v", ms=11, color="black")
    izq.annotate("AP", (0, ALTURA_AP), xytext=(6, 4), textcoords="offset points")
    colores = {0: "#1f77b4", 72: "#ff7f0e", 145: "#2ca02c"}
    for h in ALTURAS:
        for r in (75.0, 106.1):
            th = angulo(r, h)
            dentro = th <= 45.0
            izq.plot([r, 0], [h, ALTURA_AP], color=colores[h], lw=1.2, ls="-" if dentro else "--")
            izq.plot(r, h, "o", color=colores[h], ms=6)
        # Cono de 90° (semiángulo de 45°) del receptor en la esquina, como referencia.
        r = 106.1
        for s in (-45, 45):
            dx = np.tan(np.radians(s)) * (ALTURA_AP - h)
            izq.plot([r, r + dx], [h, ALTURA_AP], color=colores[h], lw=0.6, alpha=0.35)
        izq.text(125, h + 4, f"{h} cm", color=colores[h])
    izq.set_xlim(-30, 260)
    izq.set_ylim(-10, 250)
    izq.set_xlabel("Distancia horizontal al eje del AP (cm)")
    izq.set_ylabel("Altura (cm)")
    izq.set_title("Vista lateral", fontsize=11)

    # Ángulo de incidencia por altura frente a los semiángulos candidatos.
    x = np.arange(len(ALTURAS))
    ancho = 0.26
    for i, (nombre, r) in enumerate(RADIOS.items()):
        valores = [angulo(r, h) for h in ALTURAS]
        barras = der.bar(x + (i - 1) * ancho, valores, ancho, label=nombre)
        for b, v in zip(barras, valores):
            der.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.0f}°", ha="center", fontsize=8)
    for (nombre, s), ls in zip(SEMIANGULOS.items(), (":", "-.", "--")):
        der.axhline(s, color="black", lw=1, ls=ls)
        der.text(-0.42, s + 0.4, f"FOV {nombre}", fontsize=8.5, ha="left", va="bottom" if s > 41 else "top")
    der.set_xticks(x, [f"{h} cm" for h in ALTURAS])
    der.set_ylabel("Ángulo de incidencia (°)")
    der.set_ylim(0, 62)
    der.set_title("Incidencia y campo de visión", fontsize=11)
    der.legend(loc="upper left", fontsize=9, frameon=False, ncol=1, bbox_to_anchor=(0, 1.0))

    fig.tight_layout()
    fig.savefig(destino, dpi=200, metadata={"CreationDate": None} if destino.endswith(".pdf") else None)


if __name__ == "__main__":
    for h in ALTURAS:
        print(h, {n: round(angulo(r, h), 1) for n, r in RADIOS.items()})
    figura(sys.argv[1])
