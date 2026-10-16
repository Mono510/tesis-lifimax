"""Reproduce todo el análisis de la memoria desde data/raw.

Uso:  python run_all.py
"""
import sys

from src.consolidar import consolidar
from src.verificar import verificar


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    print("== Fase 1. Consolidación (O1) ==")
    df = consolidar()
    print(f"{len(df)} registros, {df['unidad'].nunique()} unidades experimentales\n")
    print("== Fase 1. Verificación (O1) ==")
    verificar()


if __name__ == "__main__":
    main()
