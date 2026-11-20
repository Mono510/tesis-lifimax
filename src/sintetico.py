"""Fase 4, objetivo específico 5. Datos sintéticos y su desplazamiento distribucional.

Es aumentación basada en modelo y no evidencia nueva: densifica las hipótesis del modelo
calibrado, y la columna origen lo deja explícito. La información física disponible sigue
siendo la de las mediciones, así que toda evaluación concluyente se hace sobre ellas.

El ruido es lognormal de media uno, con sigma según radio y carga, y conserva la correlación
de los residuos entre subida, bajada y latencia. Los valores fuera del rango medido se vuelven
a sortear, de modo que el conjunto no extrapola las tasas observadas.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from .geometria import agregar_geometria
from .modelo_fisico import ajustar_potencia_log, medias, predecir_potencia_log
from .rutas import REFERENCIA_SUBIDA, SEMILLA, SINTETICO

N_FILAS = 4000
PROPORCION_2U = 2 / 3  # igual que las mediciones: 54 de 81 registros
PERCENTIL_RECORTE = 99
INTENTOS = 200


def posiciones_continuas(n: int, rng) -> pd.DataFrame:
    usuarios = np.where(np.arange(n) < round(n * PROPORCION_2U), 2, 1)
    return agregar_geometria(pd.DataFrame({
        "x_cm": rng.uniform(0, 150, n), "y_cm": rng.uniform(0, 150, n),
        "altura_cm": rng.uniform(0, 145, n), "usuarios": rng.permutation(usuarios),
    }))


def posiciones_malla(reales: pd.DataFrame, repeticiones: int) -> pd.DataFrame:
    """Repite las 81 configuraciones reales, para comparar con el mismo peso por zona."""
    t = reales[["x_cm", "y_cm", "altura_cm", "usuarios"]]
    return agregar_geometria(pd.concat([t] * repeticiones, ignore_index=True))


def sigma_por_fila(sim: dict, variable: str, radial, usuarios) -> np.ndarray:
    return np.where(usuarios == 2,
                    np.interp(radial, sim["radios"], sim["sigma"][variable][2]),
                    np.interp(radial, sim["radios"], sim["sigma"][variable][1]))


def sortear_ruido(sim: dict, medio: pd.DataFrame, radial, usuarios, rng) -> pd.DataFrame:
    """Sortea en logaritmos y repite solo las filas que salen del rango medido."""
    variables = ["subida_mbps", "bajada_mbps", "latencia_ms"]
    sigma = np.column_stack([sigma_por_fila(sim, v, radial, usuarios) for v in variables])
    base = medio[variables].to_numpy()
    salida = base.copy()
    bajo = np.array([sim["limites"][v][0] for v in variables])
    alto = np.array([sim["limites"][v][1] for v in variables])
    pendientes = np.arange(len(medio))
    for _ in range(INTENTOS):
        z = rng.multivariate_normal(np.zeros(3), sim["correlacion"], len(pendientes))
        s = sigma[pendientes]
        salida[pendientes] = base[pendientes] * np.exp(s * z - s ** 2 / 2)
        fuera = ((salida[pendientes] < bajo) | (salida[pendientes] > alto)).any(axis=1)
        pendientes = pendientes[fuera]
        if len(pendientes) == 0:
            break
    return pd.DataFrame(np.clip(salida, bajo, alto), columns=variables, index=medio.index)


def simular(sim: dict, posiciones: pd.DataFrame, rng) -> pd.DataFrame:
    medio = medias(sim, posiciones)
    ruido = sortear_ruido(sim, medio, posiciones["radial_cm"].values,
                          posiciones["usuarios"].values, rng)
    t = posiciones.copy()
    t["subida_mbps"] = ruido["subida_mbps"].round(2)
    t["bajada_mbps"] = ruido["bajada_mbps"].round(2)
    t["latencia_ms"] = ruido["latencia_ms"].round().astype(int)
    lux = medio["lux"] + rng.normal(0, sim["sigma_lux"], len(t))
    t["lux"] = lux.clip(*sim["limites"]["lux"]).round().astype(int)
    t["supera_50mbps"] = t["subida_mbps"] >= REFERENCIA_SUBIDA
    return t


def pesos_importancia(sinteticos: pd.DataFrame, reales: pd.DataFrame) -> np.ndarray:
    """Ecuación (2.6): w(x) = p_eval(x) / p_ent(x), estimada con un clasificador de dominio.

    Solo usa posiciones de la malla, que son un dato de diseño y no un resultado, de modo
    que no filtra mediciones retenidas. Se recortan los extremos para acotar la varianza.
    """
    columnas = ["radial_cm", "altura_cm"]
    X = np.r_[sinteticos[columnas].values, reales[columnas].values]
    dominio = np.r_[np.zeros(len(sinteticos)), np.ones(len(reales))]
    clasificador = make_pipeline(StandardScaler(), PolynomialFeatures(2),
                                 LogisticRegression(class_weight="balanced", max_iter=2000))
    clasificador.fit(X, dominio)
    p = clasificador.predict_proba(sinteticos[columnas].values)[:, 1]
    w = p / (1 - p)
    w = np.minimum(w, np.percentile(w, PERCENTIL_RECORTE))
    return w / w.mean()


def generar(sim: dict, n: int = N_FILAS, semilla: int = SEMILLA) -> pd.DataFrame:
    rng = np.random.default_rng(semilla)
    t = simular(sim, posiciones_continuas(n, rng), rng)
    t.insert(0, "id", [f"S{i:04d}" for i in range(1, n + 1)])
    t["origen"] = "sintetico"
    columnas = ["id", "x_cm", "y_cm", "altura_cm", "usuarios", "radial_cm", "d_cm", "phi_grados",
                "psi_grados", "zona", "dentro_cobertura", "lux", "latencia_ms", "subida_mbps",
                "bajada_mbps", "supera_50mbps", "origen"]
    t = t[columnas].round({"x_cm": 2, "y_cm": 2, "altura_cm": 2, "radial_cm": 2, "d_cm": 2,
                           "phi_grados": 2, "psi_grados": 2})
    t.to_csv(SINTETICO, index=False, lineterminator="\n")
    return t


def percentil_ponderado(x, pesos, q: float) -> float:
    orden = np.argsort(x)
    acumulado = np.cumsum(pesos[orden]) / pesos.sum()
    return float(np.asarray(x)[orden][np.searchsorted(acumulado, q / 100)])


def fila_distribucion(nombre: str, t: pd.DataFrame, pesos=None) -> dict:
    pesos = np.ones(len(t)) if pesos is None else pesos
    sobre = (t["subida_mbps"] >= REFERENCIA_SUBIDA).values
    return {"conjunto": nombre, "filas": len(t), "filas_efectivas": pesos.sum() ** 2 / (pesos ** 2).sum(),
            "subida_p95": percentil_ponderado(t["subida_mbps"].values, pesos, 95),
            "latencia_p95": percentil_ponderado(t["latencia_ms"].values, pesos, 95),
            "subida_media": np.average(t["subida_mbps"], weights=pesos),
            "subida_mediana": t["subida_mbps"].median() if len(set(pesos)) == 1 else np.nan,
            "subida_max": t["subida_mbps"].max(),
            "pct_sobre_50": 100 * np.average(sobre, weights=pesos),
            "pct_sobre_50_1u": 100 * np.average(sobre[t["usuarios"] == 1], weights=pesos[t["usuarios"] == 1]),
            "pct_sobre_50_2u": 100 * np.average(sobre[t["usuarios"] == 2], weights=pesos[t["usuarios"] == 2]),
            "bajada_media": np.average(t["bajada_mbps"], weights=pesos),
            "latencia_media": np.average(t["latencia_ms"], weights=pesos),
            "lux_medio": np.average(t["lux"], weights=pesos)}


def comparar_distribuciones(reales: pd.DataFrame, sinteticos: pd.DataFrame, sim: dict) -> pd.DataFrame:
    malla = simular(sim, posiciones_malla(reales, 50), np.random.default_rng(SEMILLA + 1))
    pesos = pesos_importancia(sinteticos, reales)
    return pd.DataFrame([
        fila_distribucion("medido, 81 registros", reales),
        fila_distribucion("sintético en volumen continuo", sinteticos),
        fila_distribucion("sintético ponderado por importancia", sinteticos, pesos),
        fila_distribucion("sintético remuestreado en la malla", malla),
    ])


def distribucion_acumulada(x, pesos, puntos) -> np.ndarray:
    orden = np.argsort(x)
    acumulado = np.r_[0, np.cumsum(pesos[orden])] / pesos.sum()
    return acumulado[np.searchsorted(x[orden], puntos, side="right")]


def distancia_ks(x, y, pesos_y=None) -> float:
    """Máxima diferencia entre las distribuciones acumuladas de x e y, con pesos opcionales en y."""
    pesos_y = np.ones(len(y)) if pesos_y is None else pesos_y
    puntos = np.union1d(x, y)
    return float(np.abs(distribucion_acumulada(x, np.ones(len(x)), puntos)
                        - distribucion_acumulada(y, pesos_y, puntos)).max())


def comparar_variables(reales: pd.DataFrame, sinteticos: pd.DataFrame) -> pd.DataFrame:
    """Media y distancia de Kolmogorov-Smirnov de cada variable generada frente a la medida.

    La distancia es descriptiva: las mediciones no son independientes, así que no se
    acompaña de un valor p.
    """
    pesos = pesos_importancia(sinteticos, reales)
    filas = []
    for v in ("subida_mbps", "bajada_mbps", "lux", "latencia_ms"):
        x, y = reales[v].values.astype(float), sinteticos[v].values.astype(float)
        filas.append({"variable": v, "media_medida": x.mean(), "media_ponderada": np.average(y, weights=pesos),
                      "media_sin_ponderar": y.mean(), "ks_ponderada": distancia_ks(x, y, pesos),
                      "ks_sin_ponderar": distancia_ks(x, y)})
    return pd.DataFrame(filas)


def sesgo_potencia(reales: pd.DataFrame, n: int = 200_000) -> dict:
    """Muestreo uniforme con la ley de potencia sin techo, como el conjunto preliminar."""
    rng = np.random.default_rng(SEMILLA)
    posiciones = posiciones_continuas(n, rng)
    tasa = predecir_potencia_log(ajustar_potencia_log(reales[reales["usuarios"] == 1]), posiciones)
    return {"pct_sobre_50": 100 * (tasa >= REFERENCIA_SUBIDA).mean(), "maximo": tasa.max()}
