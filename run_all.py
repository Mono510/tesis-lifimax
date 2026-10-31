"""Reproduce todo el análisis de la memoria desde data/raw.

Uso:  python run_all.py
"""
import sys

from src.caracterizacion import caracterizar
from src.consolidar import consolidar
from src.exportar import exportar
from src.geometria import construir_base
from src.modelo_fisico import calibrar, retencion_altura
from src.rutas import EXCEL_SINTETICO
from src.sintetico import comparar_distribuciones, generar, transferencia
from src.verificar import verificar


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    print("== Fase 1. Consolidación (O1) ==")
    df = consolidar()
    print(f"{len(df)} registros, {df['unidad'].nunique()} unidades experimentales\n")
    print("== Fase 1. Verificación (O1) ==")
    verificar()

    print("== Fase 2. Geometría y caracterización (O2) ==")
    base = construir_base()
    carac = caracterizar(base)
    print(carac["conformidad"].round(2).to_string(index=False), "\n")

    print("== Fase 3. Simulador calibrado (O3 y O4) ==")
    sim = calibrar(base)
    retencion = retencion_altura(base)
    print(retencion[retencion["altura_retenida"] == "todas"].round(3).to_string(index=False), "\n")

    print("== Fase 4. Datos sintéticos y transferencia (O5) ==")
    sinteticos = generar(sim)
    distribuciones = comparar_distribuciones(base, sinteticos, sim)
    trans = transferencia(base)
    print(distribuciones.round(2).T.to_string(header=False), "\n")
    print(trans.round(3).to_string(index=False), "\n")

    contraste = exportar(base, sinteticos, sim, carac, retencion, distribuciones, trans)
    print(contraste.drop(columns="lectura").round(3).to_string(index=False), "\n")
    print(f"Excel: {EXCEL_SINTETICO}")


if __name__ == "__main__":
    main()
