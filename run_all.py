"""Reproduce todo el análisis de la memoria desde data/raw.

Uso:  python run_all.py
"""
import sys

from src.caracterizacion import caracterizar
from src.consolidar import consolidar
from src.exportar import exportar
from src.figuras import generar_figuras
from src.geometria import construir_base
from src.mapas import mapas as calcular_mapas
from src.modelo_fisico import (ALTURA_RETENIDA, calibrar, diferencia_formas, incertidumbre, parametros_formas,
                               retencion_altura, sensibilidad_techo)
from src.modelos import comparar
from src.rutas import EXCEL_SINTETICO
from src.sintetico import comparar_distribuciones, comparar_variables, generar
from src.tablas import generar_tablas
from src.verificar import verificar


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    print("== Fase 1. Consolidación (objetivo 1) ==")
    df = consolidar()
    print(f"{len(df)} registros, {df['unidad'].nunique()} unidades experimentales\n")
    print("== Fase 1. Verificación (objetivo 1) ==")
    verificar()

    print("== Fase 2. Geometría y caracterización (objetivo 2) ==")
    base = construir_base()
    carac = caracterizar(base)
    print(carac["referencia"].round(2).to_string(index=False), "\n")

    print("== Fase 3. Modelo físico-empírico (objetivos 3 y 4) ==")
    retencion = retencion_altura(base)
    print(retencion[retencion["variable"] == "subida_mbps"].round(3).to_string(index=False), "\n")
    incerteza = incertidumbre(base)
    print(incerteza["parametros"].round(3).to_string(index=False), "\n")
    parametros = parametros_formas(base)
    incerteza["techo"] = sensibilidad_techo(base)
    print(incerteza["techo"].round(3).to_string(index=False), "\n")
    incerteza["formas_pareadas"] = diferencia_formas(base)
    print(incerteza["formas_pareadas"].round(2).to_string(index=False), "\n")

    print("== Fase 4. Datos sintéticos (objetivo 5) ==")
    # La partición de referencia de la memoria calibra solo con 0 y 72 cm.
    sim = calibrar(base[base["altura_cm"] < ALTURA_RETENIDA])
    sinteticos = generar(sim)
    distribuciones = comparar_distribuciones(base, sinteticos, sim)
    print(distribuciones.round(2).T.to_string(header=False), "\n")
    variables = comparar_variables(base, sinteticos)
    print(variables.round(3).to_string(index=False), "\n")

    print("== Fase 5. Comparación de estrategias (objetivos 6 y 7) ==")
    comparacion = comparar(base)
    print(comparacion["resumen"].round(3).to_string(index=False), "\n")
    print(comparacion["penalizacion"].round(3).to_string(index=False), "\n")

    print("== Fase 6. Mapas frente a la referencia (objetivo 8) ==")
    mapas = calcular_mapas(base)
    area = mapas["area"]
    print(area[area["umbral"] == 50].round(3).to_string(index=False), "\n")

    contraste = exportar(base, sinteticos, sim, carac, retencion, incerteza, distribuciones, comparacion,
                         mapas=mapas)
    print(contraste.drop(columns="lectura").round(3).to_string(index=False), "\n")
    generar_tablas(carac, retencion, incerteza, distribuciones, comparacion, contraste, parametros, sim, variables,
                   mapas=mapas)
    generar_figuras(base, sinteticos, sim, comparacion, mapas=mapas)
    print(f"Excel: {EXCEL_SINTETICO}")


if __name__ == "__main__":
    main()
