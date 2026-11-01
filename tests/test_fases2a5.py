"""Pruebas de las fases 2 a 5. Ejecutar con:  python -m pytest"""
import pandas as pd
import pytest
from openpyxl import load_workbook

from src.caracterizacion import PUBLICADO_JAIN, caracterizar
from src.consolidar import consolidar
from src.exportar import exportar
from src.geometria import construir_base
from src.modelo_fisico import ajustar_potencia, calibrar, retencion_altura
from src.modelos import CONFIGURACIONES, MODELOS, comparar, remuestreos
from src.rutas import DATASET
from src.sintetico import comparar_distribuciones, generar, transferencia
from src.tablas import num


@pytest.fixture(scope="module")
def base():
    consolidar()
    return construir_base()


@pytest.fixture(scope="module")
def sim(base):
    return calibrar(base)


@pytest.fixture(scope="module")
def sinteticos(sim):
    return generar(sim)


@pytest.fixture(scope="module")
def comparacion(base):
    return comparar(base, repeticiones=1, repeticiones_importancia=1)


def test_base_difiere_solo_en_e_y_h(base):
    v1 = pd.read_csv(DATASET)
    cambios = base[(base["subida_mbps"] - v1["subida_mbps"]).abs() > 0.005]
    assert sorted(cambios["registro"]) == ["E-72cm-1u-pc1", "H-72cm-1u-pc1"]
    assert (base["bajada_mbps"] - v1["bajada_mbps"]).abs().max() < 0.005
    assert (base["latencia_ms"] - v1["latencia_ms"]).abs().max() < 0.005


def test_geometria(base):
    e = base[(base["punto"] == "E") & (base["altura_cm"] == 145)].iloc[0]
    assert e["radial_cm"] == 0 and e["d_cm"] == 85 and e["phi_grados"] == 0


def test_jain_publicado(base):
    equidad = caracterizar(base)["equidad"]
    dos = equidad[equidad["usuarios"] == 2]
    for variable, valores in PUBLICADO_JAIN.items():
        for altura, publicado in valores.items():
            t = dos[(dos["variable"] == variable) & (dos["altura_cm"] == altura)]
            assert t["jain_malla"].iloc[0] == pytest.approx(publicado, abs=0.005)


def test_formula3_reproduce_anteproyecto(base):
    _, alfa, beta = ajustar_potencia(base[base["usuarios"] == 1])
    assert alfa == pytest.approx(8.45, abs=0.01)
    assert beta == pytest.approx(0.75, abs=0.01)


def test_simulador_generaliza_mejor_que_formula3(base):
    r = retencion_altura(base)
    todas = r[(r["altura_retenida"] == "todas") & (r["variable"] == "subida_mbps")].set_index("modelo")
    assert todas.loc["simulador saturado", "R2"] > 0.75
    assert todas.loc["simulador saturado", "R2"] > todas.loc["fórmula (3), 1 usuario", "R2"]


def test_sinteticos_forma_y_rangos(base, sinteticos):
    assert len(sinteticos) == 4000
    assert (sinteticos["origen"] == "sintetico").all()
    assert sinteticos["id"].is_unique
    assert (sinteticos["usuarios"] == 2).mean() == pytest.approx(2 / 3, abs=0.001)
    for variable in ("subida_mbps", "bajada_mbps", "latencia_ms", "lux"):
        assert sinteticos[variable].between(base[variable].min(), base[variable].max()).all()
    assert sinteticos["x_cm"].between(0, 150).all() and sinteticos["altura_cm"].between(0, 145).all()


def test_sinteticos_no_copian_mediciones(base, sinteticos):
    columnas = ["x_cm", "y_cm", "altura_cm", "subida_mbps"]
    assert len(sinteticos[columnas].merge(base[columnas].astype(float), on=columnas)) == 0


def test_generacion_reproducible(sim, sinteticos):
    pd.testing.assert_frame_equal(generar(sim), sinteticos)


def test_comparacion_de_modelos(comparacion):
    r = comparacion["resumen"]
    assert set(r["modelo"]) == set(MODELOS)
    assert set(r["configuracion"]) == set(CONFIGURACIONES)
    assert len(r) == len(MODELOS) * len(CONFIGURACIONES) * 2
    assert r["AUC"].between(0, 1).all()
    i = comparacion["intervalos"]
    assert (i["AUC_ic_bajo"] <= i["AUC_ic_alto"]).all()
    assert set(comparacion["importancia"]["caracteristica"]) == set(CONFIGURACIONES["completa"])


def test_remuestreo_mantiene_unidades(base):
    idx = remuestreos(base, 5)[0]
    por_unidad = base.iloc[idx].groupby("unidad").size()
    tamano = base.groupby("unidad").size()
    assert (por_unidad % tamano[por_unidad.index] == 0).all()


def test_tablas_usan_coma_decimal():
    assert num(1.234) == "1,23"
    assert num(-0.5) == "$-$0,50"
    assert num(float("nan")) == "--"


def test_excel(base, sim, sinteticos, comparacion, tmp_path):
    distribuciones = comparar_distribuciones(base, sinteticos, sim)
    exportar(base, sinteticos, sim, caracterizar(base), retencion_altura(base), distribuciones,
             transferencia(base, repeticiones=2), comparacion, destino=tmp_path / "prueba.xlsx")
    libro = load_workbook(tmp_path / "prueba.xlsx", read_only=True)
    assert libro.sheetnames == ["Léeme", "Datos_sinteticos", "Datos_reales", "Caracterizacion",
                                "Parametros", "Validacion", "Real_vs_sintetico",
                                "Anteproyecto_vs_recalculo", "Modelos", "Comparacion_modelos",
                                "Costo_posicion", "Multiusuario", "Notas"]
    sint = pd.read_excel(tmp_path / "prueba.xlsx", sheet_name="Datos_sinteticos")
    reales = pd.read_excel(tmp_path / "prueba.xlsx", sheet_name="Datos_reales")
    assert len(sint) == 4000 and set(sint["origen"]) == {"sintetico"}
    assert len(reales) == 81 and set(reales["origen"]) == {"medido"}
