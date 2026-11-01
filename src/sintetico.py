"""Fase 4, objetivo O5. Datos sintéticos y su validación simulación a realidad.

Cada fila es una observación simulada de un usuario en una posición continua de la
malla. No hay personas ni mediciones detrás: la columna origen lo deja explícito.
El ruido es lognormal de media uno, con sigma según el radio, y conserva la correlación
de los residuos entre subida, bajada y latencia. Los valores fuera del rango medido se
vuelven a sortear, de modo que el conjunto no extrapola las tasas observadas.
"""
# El ruido se sortea en logaritmos y no se puede separar del error de modelo: la
# campaña tiene un valor por configuración, sin réplicas.
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from .geometria import descriptores, zona
from .modelo_fisico import (ALTURAS, ajustar_potencia, calibrar, medias, metricas,
                            predecir_potencia)
from .rutas import SEMILLA, SINTETICO, UMBRAL_LATENCIA, UMBRAL_SUBIDA

N_FILAS = 4000
REPETICIONES = 10
PROPORCION_2U = 2 / 3  # igual que las mediciones: 54 de 81 registros
CON_GEOMETRIA = ["radial_cm", "altura_cm", "d_cm", "phi_grados", "usuarios"]
SIN_POSICION = ["lux", "latencia_ms"]
HOJA_MINIMA = 0.005
INTENTOS = 200


def completar(t: pd.DataFrame) -> pd.DataFrame:
    t = t.copy()
    for nombre, valores in descriptores(t["x_cm"], t["y_cm"], t["altura_cm"]).items():
        t[nombre] = valores
    t["zona"] = zona(t["radial_cm"])
    return t


def posiciones_continuas(n: int, rng) -> pd.DataFrame:
    usuarios = np.where(np.arange(n) < round(n * PROPORCION_2U), 2, 1)
    return completar(pd.DataFrame({
        "x_cm": rng.uniform(0, 150, n), "y_cm": rng.uniform(0, 150, n),
        "altura_cm": rng.uniform(0, 145, n), "usuarios": rng.permutation(usuarios),
    }))


def posiciones_malla(reales: pd.DataFrame, repeticiones: int) -> pd.DataFrame:
    """Repite las 81 configuraciones reales, para comparar con el mismo peso por zona."""
    t = reales[["x_cm", "y_cm", "altura_cm", "usuarios"]]
    return completar(pd.concat([t] * repeticiones, ignore_index=True))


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
    r = pd.DataFrame(np.clip(salida, bajo, alto), columns=variables, index=medio.index)
    r["sin_resolver"] = False
    r.iloc[pendientes, r.columns.get_loc("sin_resolver")] = True
    return r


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
    t["cumple_50mbps"] = t["subida_mbps"] >= UMBRAL_SUBIDA
    t["cumple_4ms"] = t["latencia_ms"] <= UMBRAL_LATENCIA
    t["sin_resolver"] = ruido["sin_resolver"].values
    return t


def generar(sim: dict, n: int = N_FILAS, semilla: int = SEMILLA) -> pd.DataFrame:
    rng = np.random.default_rng(semilla)
    t = simular(sim, posiciones_continuas(n, rng), rng)
    t.insert(0, "id", [f"S{i:04d}" for i in range(1, n + 1)])
    t["origen"] = "sintetico"
    columnas = ["id", "x_cm", "y_cm", "altura_cm", "usuarios", "radial_cm", "d_cm", "phi_grados",
                "psi_grados", "zona", "lux", "latencia_ms", "subida_mbps", "bajada_mbps",
                "cumple_50mbps", "cumple_4ms", "origen"]
    t = t[columnas].round({"x_cm": 2, "y_cm": 2, "altura_cm": 2, "radial_cm": 2, "d_cm": 2,
                           "phi_grados": 2, "psi_grados": 2})
    t.to_csv(SINTETICO, index=False, lineterminator="\n")
    return t


def fila_distribucion(nombre: str, t: pd.DataFrame) -> dict:
    sobre = t["subida_mbps"] >= UMBRAL_SUBIDA
    return {"conjunto": nombre, "filas": len(t),
            "subida_media": t["subida_mbps"].mean(),
            "subida_p10": t["subida_mbps"].quantile(0.1),
            "subida_mediana": t["subida_mbps"].median(),
            "subida_p90": t["subida_mbps"].quantile(0.9),
            "subida_max": t["subida_mbps"].max(),
            "pct_sobre_50": 100 * sobre.mean(),
            "pct_sobre_50_1u": 100 * sobre[t["usuarios"] == 1].mean(),
            "pct_sobre_50_2u": 100 * sobre[t["usuarios"] == 2].mean(),
            "bajada_media": t["bajada_mbps"].mean(),
            "latencia_mediana": t["latencia_ms"].median(),
            "latencia_p90": t["latencia_ms"].quantile(0.9),
            "lux_medio": t["lux"].mean()}


def comparar_distribuciones(reales: pd.DataFrame, sinteticos: pd.DataFrame, sim: dict) -> pd.DataFrame:
    malla = simular(sim, posiciones_malla(reales, 50), np.random.default_rng(SEMILLA + 1))
    return pd.DataFrame([
        fila_distribucion("medido, 81 registros", reales),
        fila_distribucion("sintético en volumen continuo", sinteticos),
        fila_distribucion("sintético remuestreado en la malla", malla),
    ])


def sesgo_formula3(reales: pd.DataFrame, n: int = 200_000) -> dict:
    """Muestreo uniforme con la fórmula (3) sin tope, como el conjunto preliminar."""
    rng = np.random.default_rng(SEMILLA)
    posiciones = posiciones_continuas(n, rng)
    p = ajustar_potencia(reales[reales["usuarios"] == 1])
    tasa = predecir_potencia(p, posiciones)
    return {"pct_sobre_50": 100 * (tasa >= UMBRAL_SUBIDA).mean(), "maximo": tasa.max()}


def bosques(semilla: int = SEMILLA) -> tuple:
    """Hoja mínima del 0,5 %: 20 filas con 4.000 sintéticos y una con pocas mediciones."""
    comunes = dict(n_estimators=300, min_samples_leaf=HOJA_MINIMA, random_state=semilla, n_jobs=-1)
    return (RandomForestRegressor(**comunes),
            RandomForestClassifier(class_weight="balanced", **comunes))


def evaluar(columnas, base: pd.DataFrame, prueba: pd.DataFrame) -> tuple:
    regresor, clasificador = bosques()
    y = base["subida_mbps"].values
    regresor.fit(base[columnas], y)
    clasificador.fit(base[columnas], y >= UMBRAL_SUBIDA)
    return regresor.predict(prueba[columnas]), clasificador.predict_proba(prueba[columnas])[:, 1]


def fila_transferencia(protocolo, caracteristicas, y, pred, prob) -> dict:
    clase = y >= UMBRAL_SUBIDA
    return {"protocolo": protocolo, "caracteristicas": caracteristicas,
            **metricas(y, pred), "AUC": roc_auc_score(clase, prob),
            "AUC_PR": average_precision_score(clase, prob),
            "F1": f1_score(clase, prob >= 0.5, zero_division=0)}


def por_altura(reales: pd.DataFrame, columnas, bases: dict) -> tuple:
    """Predice cada altura con su conjunto de entrenamiento y junta las predicciones."""
    partes = []
    for altura, base in bases.items():
        te = reales[reales["altura_cm"] == altura]
        partes.append((te["subida_mbps"].values, *evaluar(columnas, base, te)))
    return tuple(np.concatenate([p[i] for p in partes]) for i in range(3))


def transferencia(reales: pd.DataFrame, repeticiones: int = REPETICIONES) -> pd.DataFrame:
    """Entrena un bosque aleatorio y evalúa en mediciones, con tres protocolos.

    El protocolo limpio recalibra el simulador sin la altura evaluada. La versión del
    anteproyecto usa el simulador calibrado con todo: esas mediciones influyeron en el
    entrenamiento, así que no es independiente. El tercero entrena solo con mediciones de
    las otras alturas y muestra cuánto aportan los sintéticos.

    Con 11 casos positivos las métricas varían mucho según el sorteo, así que cada
    protocolo sintético se repite y se reporta su media y desviación.
    """
    conjuntos = (("con geometría", CON_GEOMETRIA), ("sin posición", SIN_POSICION))
    limpio, optimista = "sintéticos, altura retenida (limpio)", "sintéticos, simulador calibrado con todo (optimista)"
    sim_total = calibrar(reales)
    sim_parcial = {h: calibrar(reales[reales["altura_cm"] != h]) for h in ALTURAS}
    medidos = {h: reales[reales["altura_cm"] != h] for h in ALTURAS}
    y_real = reales["subida_mbps"].values
    filas = []
    for nombre, columnas in conjuntos:
        filas.append(fila_transferencia("solo mediciones, altura retenida", nombre,
                                        *por_altura(reales, columnas, medidos)))
    for repeticion in range(repeticiones):
        rng = np.random.default_rng(SEMILLA + 100 + repeticion)
        total = simular(sim_total, posiciones_continuas(N_FILAS, rng), rng)
        parcial = {h: simular(s, posiciones_continuas(N_FILAS, rng), rng)
                   for h, s in sim_parcial.items()}
        for nombre, columnas in conjuntos:
            filas.append(fila_transferencia(optimista, nombre, y_real, *evaluar(columnas, total, reales)))
            filas.append(fila_transferencia(limpio, nombre, *por_altura(reales, columnas, parcial)))
    t = pd.DataFrame(filas)
    grupos = t.groupby(["caracteristicas", "protocolo"], as_index=False)
    media = grupos[["R2", "MAE", "RMSE", "AUC", "AUC_PR", "F1"]].mean()
    media.insert(2, "repeticiones", grupos.size()["size"])
    media.insert(4, "R2_desv", grupos["R2"].std()["R2"])
    media.insert(8, "AUC_desv", grupos["AUC"].std()["AUC"])
    return media
