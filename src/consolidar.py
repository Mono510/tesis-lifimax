"""Fase 1, objetivo O1. Consolida las 81 mediciones en un único CSV versionado.

Fuente: hoja "Datos (formato largo)" de la planilla organizada. El script no
corrige valores, solo renombra columnas, agrega identificadores y valida la
forma del conjunto. Cualquier corrección se documenta en verificar.py.
"""
import pandas as pd

from .rutas import EXCEL, DATASET, PROCESSED

COLUMNAS = {
    "Escenario": "escenario",
    "Altura (cm)": "altura_cm",
    "Punto": "punto",
    "PC": "pc",
    "X (cm)": "x_cm",
    "Y (cm)": "y_cm",
    "Radial (cm)": "radial_cm",
    "Latencia (ms)": "latencia_ms",
    "Subida (Mbps)": "subida_mbps",
    "Bajada (Mbps)": "bajada_mbps",
    "Lux": "lux",
}


def cargar_excel() -> pd.DataFrame:
    df = pd.read_excel(EXCEL, sheet_name="Datos (formato largo)")
    faltantes = set(COLUMNAS) - set(df.columns)
    if faltantes:
        raise ValueError(f"Columnas ausentes en la planilla: {sorted(faltantes)}")
    return df[list(COLUMNAS)].rename(columns=COLUMNAS)


def consolidar() -> pd.DataFrame:
    df = cargar_excel()
    df["usuarios"] = df["escenario"].str.extract(r"(\d)")[0].astype(int)
    df["altura_cm"] = df["altura_cm"].astype(int)
    df["pc"] = df["pc"].astype(int)
    # Unidad experimental: punto, altura y carga. Gobierna toda partición posterior.
    df["unidad"] = (
        df["punto"] + "-" + df["altura_cm"].astype(str) + "cm-" + df["usuarios"].astype(str) + "u"
    )
    df["registro"] = df["unidad"] + "-pc" + df["pc"].astype(str)
    df = df.sort_values(["usuarios", "altura_cm", "punto", "pc"]).reset_index(drop=True)
    validar(df)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATASET, index=False)
    return df


def validar(df: pd.DataFrame) -> None:
    assert len(df) == 81, f"Se esperaban 81 registros y hay {len(df)}"
    clave = ["latencia_ms", "subida_mbps", "bajada_mbps", "lux", "x_cm", "y_cm"]
    nulos = df[clave].isna().sum()
    assert nulos.sum() == 0, f"Hay valores nulos:\n{nulos[nulos > 0]}"
    assert set(df["altura_cm"]) == {0, 72, 145}, set(df["altura_cm"])
    assert set(df["usuarios"]) == {1, 2}, set(df["usuarios"])
    assert set(df["punto"]) == set("ABCDEFGHI"), set(df["punto"])
    assert (df["usuarios"] == 1).sum() == 27 and (df["usuarios"] == 2).sum() == 54
    assert df["registro"].is_unique, "Hay registros duplicados"
    # 27 unidades experimentales con 1 usuario y 27 con 2 usuarios (dos filas cada una)
    por_unidad = df.groupby("unidad").size()
    assert por_unidad.nunique() <= 2 and len(por_unidad) == 54


if __name__ == "__main__":
    d = consolidar()
    print(f"{len(d)} registros, {d['unidad'].nunique()} unidades experimentales -> {DATASET}")
