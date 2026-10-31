"""Fase 3, objetivos O3 y O4. Simulador de canal calibrado contra las mediciones.

La tasa por usuario combina la ganancia de línea de vista con un tope de saturación:

    g = k cos^alfa(phi) (d/d0)^-beta
    S = T (1 - exp(-g/T)),  multiplicada por rho con dos usuarios

Sin tope, la fórmula (3) del anteproyecto predice más de 100 Mbit/s cerca del emisor
a 145 cm, muy por encima de lo medido. Se conserva como comparación. Lux depende solo
de la posición, porque se midió una vez por punto y altura. La latencia se modela
sobre la tasa esperada y la carga.
"""
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .rutas import ALTURA_EMISOR

D0 = ALTURA_EMISOR
ALTURAS = (0, 72, 145)
PARAMETROS_TASA = ["ln_k", "alfa", "beta", "tope_mbps", "reparto_2u"]
INICIOS_TASA = ([4, 6, 1, 70, 0.7], [4, 15, 4, 70, 0.7], [5, 10, 2, 90, 0.7])
LIMITES_TASA = ([-5, 0, 0, 10, 0.1], [20, 50, 15, 300, 1.5])
PISO = 1e-3


def tasa(p, cos_phi, d, usuarios) -> np.ndarray:
    ln_k, alfa, beta, tope, reparto = p
    ganancia = np.exp(ln_k) * cos_phi ** alfa * (d / D0) ** (-beta)
    return tope * (1 - np.exp(-ganancia / tope)) * np.where(usuarios == 2, reparto, 1.0)


def ajustar_tasa(df: pd.DataFrame, variable: str) -> np.ndarray:
    """Mínimos cuadrados en raíz, que equilibra el centro con las esquinas de tasa baja."""
    cos_phi, d, usuarios = df["cos_phi"].values, df["d_cm"].values, df["usuarios"].values
    observado = np.sqrt(df[variable].values)

    def residuo(p):
        return np.sqrt(np.maximum(tasa(p, cos_phi, d, usuarios), PISO)) - observado

    ajustes = [least_squares(residuo, x0, bounds=LIMITES_TASA, max_nfev=3000)
               for x0 in INICIOS_TASA]
    return min(ajustes, key=lambda a: a.cost).x


def predecir_tasa(p, df: pd.DataFrame) -> np.ndarray:
    return tasa(p, df["cos_phi"].values, df["d_cm"].values, df["usuarios"].values)


def ajustar_potencia(df: pd.DataFrame, variable: str = "subida_mbps") -> np.ndarray:
    """Fórmula (3) del anteproyecto, S = k cos^alfa(phi) d^-beta, ajustada en logaritmos."""
    X = np.c_[np.ones(len(df)), np.log(df["cos_phi"]), np.log(df["d_cm"])]
    b = np.linalg.lstsq(X, np.log(df[variable]), rcond=None)[0]
    return np.array([np.exp(b[0]), b[1], -b[2]])


def predecir_potencia(p, df: pd.DataFrame) -> np.ndarray:
    return p[0] * df["cos_phi"].values ** p[1] * df["d_cm"].values ** (-p[2])


def lux_medio(p, radial, altura) -> np.ndarray:
    pico, ancho, pendiente, forma = p
    return pico * np.exp(-(radial / (ancho + pendiente * altura)) ** forma)


def ajustar_lux(df: pd.DataFrame) -> np.ndarray:
    t = df.drop_duplicates(["punto", "altura_cm"])
    r, h, y = t["radial_cm"].values, t["altura_cm"].values, t["lux"].values
    return least_squares(lambda p: lux_medio(p, r, h) - y, [52, 100, 0.2, 2], max_nfev=3000).x


def predecir_lux(p, df: pd.DataFrame) -> np.ndarray:
    return lux_medio(p, df["radial_cm"].values, df["altura_cm"].values)


def diseno_latencia(subida, usuarios) -> np.ndarray:
    dos = (usuarios == 2).astype(float)
    # Piso de 1 Mbit/s, la tasa mínima medida: bajo eso la latencia no sigue creciendo.
    log_s = np.log(np.maximum(subida, 1.0))
    return np.c_[np.ones(len(log_s)), log_s, dos, dos * log_s]


def ajustar_latencia(df: pd.DataFrame, p_subida) -> np.ndarray:
    X = diseno_latencia(predecir_tasa(p_subida, df), df["usuarios"].values)
    return np.linalg.lstsq(X, np.log(df["latencia_ms"].values), rcond=None)[0]


def predecir_latencia(b, subida, usuarios) -> np.ndarray:
    return np.exp(diseno_latencia(subida, usuarios) @ b)


def ajustar_medias(df: pd.DataFrame) -> dict:
    subida = ajustar_tasa(df, "subida_mbps")
    return {"subida": subida, "bajada": ajustar_tasa(df, "bajada_mbps"),
            "lux": ajustar_lux(df), "latencia": ajustar_latencia(df, subida)}


def medias(sim: dict, df: pd.DataFrame) -> pd.DataFrame:
    subida = predecir_tasa(sim["subida"], df)
    return pd.DataFrame({
        "subida_mbps": subida, "bajada_mbps": predecir_tasa(sim["bajada"], df),
        "lux": predecir_lux(sim["lux"], df),
        "latencia_ms": predecir_latencia(sim["latencia"], subida, df["usuarios"].values),
    }, index=df.index)


def residuos_fuera_de_muestra(df: pd.DataFrame) -> pd.DataFrame:
    """Deja fuera cada unidad experimental: punto, altura y carga.

    No se retira un punto o una altura completa: E es el único con radio cero y sin
    él el ajuste pierde el tope, lo que inflaría el ruido del centro.
    """
    variables = ["subida_mbps", "bajada_mbps", "latencia_ms"]
    partes = []
    for _, grupo in df.groupby("unidad"):
        fuera = df.index.isin(grupo.index)
        pred = medias(ajustar_medias(df[~fuera]), df[fuera])
        e = np.log(df.loc[fuera, variables] / pred[variables].clip(lower=PISO))
        e["lux"] = df.loc[fuera, "lux"] - pred["lux"]
        e["radial_cm"] = df.loc[fuera, "radial_cm"].round(2)
        e["usuarios"] = df.loc[fuera, "usuarios"]
        partes.append(e)
    return pd.concat(partes).sort_index()


def calibrar(df: pd.DataFrame) -> dict:
    """Parámetros de las medias más el ruido: sigma por radio y carga, y correlación."""
    sim = ajustar_medias(df)
    e = residuos_fuera_de_muestra(df)
    variables = ["subida_mbps", "bajada_mbps", "latencia_ms"]
    sim["radios"] = sorted(e["radial_cm"].unique())
    sim["sigma"] = {v: {u: [e.loc[(e["radial_cm"] == r) & (e["usuarios"] == u), v].std()
                            for r in sim["radios"]] for u in (1, 2)} for v in variables}
    sim["correlacion"] = e[variables].corr().values
    sim["sigma_lux"] = e["lux"].std()
    sim["limites"] = {v: (df[v].min(), df[v].max()) for v in variables + ["lux"]}
    return sim


def metricas(y, pred) -> dict:
    return {"R2": r2_score(y, pred), "MAE": mean_absolute_error(y, pred),
            "RMSE": mean_squared_error(y, pred) ** 0.5}


def retencion_altura(df: pd.DataFrame) -> pd.DataFrame:
    """Valida cada variable en una altura que el ajuste no vio, siempre en sus unidades."""
    filas, acumulado = [], {}

    def registrar(modelo, variable, altura, y, pred):
        filas.append({"modelo": modelo, "variable": variable, "altura_retenida": altura,
                      **metricas(y, pred)})
        acumulado.setdefault((modelo, variable), []).append((y, pred))

    for altura in ALTURAS:
        fuera = df["altura_cm"] == altura
        tr, te = df[~fuera], df[fuera]
        pred = medias(ajustar_medias(tr), te)
        for variable in ("subida_mbps", "bajada_mbps", "lux", "latencia_ms"):
            registrar("simulador saturado", variable, altura, te[variable].values,
                      pred[variable].values)
        tr1, te1 = tr[tr["usuarios"] == 1], te[te["usuarios"] == 1]
        registrar("fórmula (3), 1 usuario", "subida_mbps", altura, te1["subida_mbps"].values,
                  predecir_potencia(ajustar_potencia(tr1), te1))
        registrar("fórmula (3), todos", "subida_mbps", altura, te["subida_mbps"].values,
                  predecir_potencia(ajustar_potencia(tr), te))
    for (modelo, variable), pares in acumulado.items():
        y = np.concatenate([a for a, _ in pares])
        pred = np.concatenate([b for _, b in pares])
        filas.append({"modelo": modelo, "variable": variable, "altura_retenida": "todas",
                      **metricas(y, pred)})
    return pd.DataFrame(filas)


def tabla_parametros(sim: dict, df: pd.DataFrame) -> pd.DataFrame:
    filas = []
    for variable in ("subida", "bajada"):
        filas += [{"modelo": f"tasa de {variable}", "parametro": n, "valor": v}
                  for n, v in zip(PARAMETROS_TASA, sim[variable])]
        filas.append({"modelo": f"tasa de {variable}", "parametro": "R2 sobre las 81 mediciones",
                      "valor": r2_score(df[f"{variable}_mbps"], predecir_tasa(sim[variable], df))})
    filas += [{"modelo": "lux", "parametro": n, "valor": v}
              for n, v in zip(["pico", "ancho_cm", "pendiente_ancho", "forma"], sim["lux"])]
    filas += [{"modelo": "latencia (log)", "parametro": n, "valor": v}
              for n, v in zip(["constante", "log_subida", "dos_usuarios",
                               "dos_usuarios_x_log_subida"], sim["latencia"])]
    for variable, por_carga in sim["sigma"].items():
        for usuarios, sigmas in por_carga.items():
            filas += [{"modelo": f"ruido {variable}",
                       "parametro": f"sigma log, {usuarios} usuario(s), radio {r} cm", "valor": s}
                      for r, s in zip(sim["radios"], sigmas)]
    filas.append({"modelo": "ruido lux", "parametro": "sigma, lux", "valor": sim["sigma_lux"]})
    nombres = ["subida_mbps", "bajada_mbps", "latencia_ms"]
    for i, j in ((0, 1), (0, 2), (1, 2)):
        filas.append({"modelo": "ruido", "parametro": f"correlación {nombres[i]} y {nombres[j]}",
                      "valor": sim["correlacion"][i, j]})
    uno = df[df["usuarios"] == 1]
    p = ajustar_potencia(uno)
    etiqueta = "fórmula (3), 1 usuario, ajuste en log"
    filas += [{"modelo": etiqueta, "parametro": n, "valor": v}
              for n, v in zip(["k", "alfa", "beta"], p)]
    filas.append({"modelo": etiqueta, "parametro": "R2 en log",
                  "valor": r2_score(np.log(uno["subida_mbps"]), np.log(predecir_potencia(p, uno)))})
    filas.append({"modelo": etiqueta, "parametro": "R2 en Mbit/s",
                  "valor": r2_score(uno["subida_mbps"], predecir_potencia(p, uno))})
    return pd.DataFrame(filas)
