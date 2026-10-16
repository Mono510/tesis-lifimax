"""Pruebas de la Fase 1. Ejecutar con:  python -m pytest"""
import pandas as pd

from src.consolidar import consolidar
from src.rutas import punto_desde_celda
from src.verificar import leer_capturas, leer_txt, verificar


def test_malla():
    assert punto_desde_celda(1, 1) == "A"
    assert punto_desde_celda(2, 2) == "E"  # punto central, bajo el emisor
    assert punto_desde_celda(3, 3) == "I"


def test_consolidacion():
    df = consolidar()
    assert len(df) == 81
    assert df["unidad"].nunique() == 54
    # Las dos filas de un punto con dos usuarios comparten unidad experimental.
    dos = df[df["usuarios"] == 2].groupby("unidad").size()
    assert (dos == 2).all()


def test_txt_completo():
    txt = leer_txt()
    assert len(txt) == 81
    assert txt[["latencia_ms", "subida_mbps", "bajada_mbps"]].notna().all().all()


def test_capturas_coinciden():
    consolidar()
    v = verificar()
    con = v[v["tiene_captura"]]
    assert len(leer_capturas()) == 18
    assert len(con) == 18
    assert bool(con["ok_captura"].all())
