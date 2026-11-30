"""Pruebas de las fases 2 a 5. Ejecutar con:  python -m pytest"""
import numpy as np
import pandas as pd
import pytest
from openpyxl import load_workbook

from src.caracterizacion import PUBLICADO_JAIN, caracterizar
from src.consolidar import consolidar
from src.exportar import exportar
from src.geometria import construir_base, dentro_de_cobertura
from src.modelo_fisico import (ALTURA_RETENIDA, HILL, HILL_FICHA, POTENCIA, TASA_MINIMA, ajustar_hill_ficha,
                               ajustar_potencia_log, calibrar, incertidumbre, retencion_altura)
from sklearn.metrics import average_precision_score

from src.modelos import (ALTURA, ANILLO, BASES, BOSQUE, HILL_DIRECTO, METRICAS, MODELOS, PONDERADOS, POSICION,
                         PROCESO_GAUSSIANO, PUNTO_ALTURA, REFERENCIA, entrenar, predecir_modelo, SIN_COORDENADAS, SINTETICOS, UMBRALES, comparar,
                         grupos_punto_altura, particiones, precision_promedio, remuestreos)
from src.rutas import DATASET, SMAX_FICHA
from src.sintetico import comparar_distribuciones, generar, pesos_importancia
from src.tablas import num


@pytest.fixture(scope="module")
def base():
    consolidar()
    return construir_base()


@pytest.fixture(scope="module")
def sim(base):
    return calibrar(base[base["altura_cm"] < ALTURA_RETENIDA])


@pytest.fixture(scope="module")
def sinteticos(sim):
    return generar(sim)


@pytest.fixture(scope="module")
def retencion(base):
    return retencion_altura(base)


@pytest.fixture(scope="module")
def comparacion(base):
    return comparar(base, repeticiones=1, esquemas=(ALTURA,),
                    configuraciones=(SIN_COORDENADAS, REFERENCIA), repeticiones_importancia=1)


def test_base_conserva_la_planilla(base):
    v1 = pd.read_csv(DATASET)
    assert (base["subida_mbps"] == v1["subida_mbps"]).all()
    e = base[(base["registro"] == "E-72cm-1u-pc1")]["subida_mbps"].iloc[0]
    assert e == pytest.approx(55.21)


def test_geometria(base):
    e = base[(base["punto"] == "E") & (base["altura_cm"] == 145)].iloc[0]
    assert e["radial_cm"] == 0 and e["d_cm"] == 85 and e["phi_grados"] == 0


def test_cobertura_declarada():
    assert dentro_de_cobertura(0, 145) and dentro_de_cobertura(106.07, 0)
    assert not dentro_de_cobertura(106.07, 145)


def test_jain_publicado(base):
    equidad = caracterizar(base)["equidad"]
    dos = equidad[equidad["usuarios"] == 2]
    for variable, valores in PUBLICADO_JAIN.items():
        for altura, publicado in valores.items():
            t = dos[(dos["variable"] == variable) & (dos["altura_cm"] == altura)]
            assert t["jain_malla"].iloc[0] == pytest.approx(publicado, abs=0.005)


def test_ley_de_potencia_del_anteproyecto(base):
    _, alfa, beta = ajustar_potencia_log(base[base["usuarios"] == 1])
    assert alfa == pytest.approx(8.42, abs=0.02)
    assert beta == pytest.approx(0.74, abs=0.02)


def test_ficha_fija_el_techo(base):
    assert ajustar_hill_ficha(base, "subida_mbps")[3] == SMAX_FICHA


def test_regla_de_seleccion_de_forma(retencion):
    """La memoria elige la forma de menor error bajo retención de altura."""
    t = retencion[(retencion["altura_retenida"] == ALTURA_RETENIDA)
                  & (retencion["variable"] == "subida_mbps")].set_index("modelo")
    assert t["MAE"].idxmin() == HILL
    assert t.loc[HILL, "R2"] > t.loc[HILL_FICHA, "R2"] > t.loc[POTENCIA, "R2"]


def test_incertidumbre_acota_parametros(base):
    u = incertidumbre(base, n=8)["parametros"]
    assert (u["ic_bajo"] <= u["ic_alto"]).all()


def test_sinteticos_forma_y_rangos(base, sinteticos):
    calibracion = base[base["altura_cm"] < ALTURA_RETENIDA]
    assert len(sinteticos) == 4000
    assert (sinteticos["origen"] == "sintetico").all()
    assert sinteticos["id"].is_unique
    assert (sinteticos["usuarios"] == 2).mean() == pytest.approx(2 / 3, abs=0.001)
    for variable in ("subida_mbps", "bajada_mbps"):
        assert sinteticos[variable].between(TASA_MINIMA, calibracion[variable].max()).all()
    # Las esquinas a 145 cm no se midieron al calibrar, pero el modelo debe seguir bajando ahí.
    assert sinteticos["subida_mbps"].min() < calibracion["subida_mbps"].min()
    for variable in ("latencia_ms", "lux"):
        assert sinteticos[variable].between(calibracion[variable].min(), calibracion[variable].max()).all()
    assert sinteticos["x_cm"].between(0, 150).all() and sinteticos["altura_cm"].between(0, 145).all()


def test_sinteticos_no_copian_mediciones(base, sinteticos):
    columnas = ["x_cm", "y_cm", "altura_cm", "subida_mbps"]
    assert len(sinteticos[columnas].merge(base[columnas].astype(float), on=columnas)) == 0


def test_generacion_reproducible(sim, sinteticos):
    pd.testing.assert_frame_equal(generar(sim), sinteticos)


def test_ponderacion_acerca_a_la_malla(base, sinteticos):
    w = pesos_importancia(sinteticos, base)
    assert w.mean() == pytest.approx(1)
    assert (w > 0).all()
    ponderado = np.average(sinteticos["subida_mbps"], weights=w)
    assert abs(ponderado - base["subida_mbps"].mean()) < abs(sinteticos["subida_mbps"].mean() - base["subida_mbps"].mean())


def test_particiones_respetan_punto_altura(base):
    """Las dos cargas de un punto y altura comparten iluminancia: nunca quedan separadas."""
    grupos = grupos_punto_altura(base)
    for esquema in (PUNTO_ALTURA, ALTURA, POSICION, ANILLO):
        total = np.zeros(len(base), bool)
        for _, fuera in particiones(base, esquema):
            assert not total[fuera].any()
            total |= fuera
            assert not set(grupos[fuera]) & set(grupos[~fuera])
        assert total.all()


def test_comparacion_de_modelos(comparacion):
    r = comparacion["resumen"]
    assert set(r["modelo"]) == set(MODELOS) | set(BASES)
    assert {"AUC_PR", "exactitud_balanceada", "MCC", "MAE", "RMSE", "R2"} <= set(r.columns)
    assert r["AUC_PR"].between(0, 1).all()
    i = comparacion["intervalos"]
    assert (i["AUC_PR_bajo"] <= i["AUC_PR_alto"]).all()
    assert "usuarios" in set(comparacion["importancia"]["variable"])


def test_remuestreo_mantiene_punto_altura(base):
    idx = remuestreos(base, 5)[0]
    grupos = pd.Series(grupos_punto_altura(base))
    por_grupo = grupos.iloc[idx].value_counts()
    tamano = grupos.value_counts()
    assert (por_grupo % tamano[por_grupo.index] == 0).all()


def test_estimador_comun(comparacion):
    """El resumen y los intervalos parten de la misma predicción promedio."""
    llave = ["esquema", "regimen", "configuracion", "modelo"]
    r = comparacion["resumen"].set_index(llave)
    i = comparacion["intervalos"].set_index(llave).loc[r.index]
    for metrica in METRICAS:
        assert np.allclose(r[metrica], i[metrica], equal_nan=True)


def test_diferencia_puntual(comparacion):
    i = comparacion["intervalos"].set_index(["regimen", "configuracion", "modelo"])
    fila = comparacion["penalizacion"].query("regimen == @SINTETICOS and modelo == @BOSQUE").iloc[0]
    esperado = i.loc[(SINTETICOS, REFERENCIA, BOSQUE), "MAE"] - i.loc[(SINTETICOS, SIN_COORDENADAS, BOSQUE), "MAE"]
    assert fila["dif_MAE"] == pytest.approx(esperado)


def test_proceso_gaussiano(base):
    """Entrena con pocas filas sin submuestrear, y su probabilidad es coherente con la media."""
    tr, te = base[base["altura_cm"] < ALTURA_RETENIDA], base[base["altura_cm"] == ALTURA_RETENIDA]
    columnas = ["lux", "latencia_ms", "usuarios"]
    regresor, clasificador = entrenar(PROCESO_GAUSSIANO, columnas, tr, np.ones(len(tr)), 1, {"nucleo": "matern"})
    pred, p = predecir_modelo(regresor, clasificador, te, columnas)
    assert np.isfinite(pred).all() and ((p >= 0) & (p <= 1)).all()
    # Una media sobre la referencia implica probabilidad mayor que 0,5, y al revés.
    assert ((pred >= 50) == (p >= 0.5)).all()
    with pytest.raises(ValueError):
        pesos = np.r_[np.ones(len(tr) - 1), 2.0]
        entrenar(PROCESO_GAUSSIANO, columnas, tr, pesos, 1, {"nucleo": "rbf"})


def test_precision_promedio_con_empates():
    rng = np.random.default_rng(0)
    for _ in range(200):
        cierto = rng.random(81) < 0.15
        if not cierto.any():
            continue
        puntaje = np.round(rng.random(81) * 0.5 + cierto * 0.3, 1)
        assert precision_promedio(cierto, puntaje) == pytest.approx(average_precision_score(cierto, puntaje))


def test_umbral_y_ponderacion(comparacion):
    t = comparacion["predicciones"]
    aprendidos = t[t["modelo"].isin(MODELOS)]
    assert aprendidos["umbral"].isin(UMBRALES).all()
    # El corte de Hill directo se elige en el entrenamiento sobre su tasa predicha.
    hill = t.loc[t["modelo"] == HILL_DIRECTO, "umbral"]
    assert hill.between(5, 80).all() and (hill * 2 == (hill * 2).round()).all()
    assert set(t.loc[t["regimen"] == PONDERADOS, "modelo"]) == {BOSQUE}


def test_tablas_usan_coma_decimal():
    assert num(1.234) == "1,23"
    assert num(-0.5) == "$-$0,50"
    assert num(float("nan")) == "--"


def test_excel(base, sim, sinteticos, comparacion, retencion, tmp_path):
    distribuciones = comparar_distribuciones(base, sinteticos, sim)
    destino = tmp_path / "prueba.xlsx"
    exportar(base, sinteticos, sim, caracterizar(base), retencion, incertidumbre(base, n=8),
             distribuciones, comparacion, destino=destino)
    libro = load_workbook(destino, read_only=True)
    assert libro.sheetnames == ["Léeme", "Datos_sinteticos", "Datos_reales", "Caracterizacion",
                                "Parametros", "Validacion_modelo", "Real_vs_sintetico",
                                "Comparacion_modelos", "Penalizacion", "Anteproyecto_vs_recalculo",
                                "Modelos", "Notas"]
    sint = pd.read_excel(destino, sheet_name="Datos_sinteticos")
    reales = pd.read_excel(destino, sheet_name="Datos_reales")
    assert len(sint) == 4000 and set(sint["origen"]) == {"sintetico"}
    assert len(reales) == 81 and set(reales["origen"]) == {"medido"}
    assert not {"cumple_50mbps", "cumple_4ms"} & set(sint.columns)


def test_anova_factorial(base):
    from src.caracterizacion import anova_factorial
    a = anova_factorial(base)
    t = a["tabla"]
    assert a["supuestos"]["unidades"] == 54
    assert (t["gl_residual"] == 44).all()
    assert t["eta2_parcial"].between(0, 1).all()


def test_techo_acotado_y_formas_pareadas(base):
    from src.modelo_fisico import diferencia_formas, sensibilidad_techo
    t = sensibilidad_techo(base)
    assert (t.loc[t["variante"] == "tope de 100", "techo_mbps"] <= 100 + 1e-9).all()
    d = diferencia_formas(base, n=50).set_index("altura_retenida")
    assert d.loc["todas", "ic_bajo"] <= d.loc["todas", "ic_alto"]


def test_mapas(base):
    from src.mapas import mapas
    m = mapas(base, n=5)
    a = m["area"]
    assert a["fraccion"].between(0, 1).all()
    for _, g in a.groupby(["altura_cm", "usuarios"]):
        f = g.set_index("umbral")["fraccion"]
        assert f.loc[40.0] >= f.loc[50.0] >= f.loc[60.0]
    assert len(m["campos"]) == 6 * 60 * 60
