"""Fase 3, objetivos específicos 3 y 4. Modelo físico-empírico de desempeño.

Compara tres formas bajo retención de altura, en el orden en que aparecen en la memoria:

    ley de potencia, ecuación (5.1):  S = k cos^alfa(phi) d^-beta
    Hill, ecuación (5.2):             S = Smax x^gamma / (x0^gamma + x^gamma)

donde x es la potencia de la ecuación (2.1) con phi = psi y las constantes absorbidas en x0.
Hill se ajusta con el Smax de la ficha técnica y con un techo libre: la tasa medida satura
muy por debajo de los 150 Mbit/s declarados, porque la prueba cruza un servidor externo y
el medio es semidúplex. Con dos usuarios la tasa se multiplica por un factor de reparto.

Lux depende solo de la posición, porque se midió una vez por punto y altura. La latencia se
modela sobre la tasa esperada y la carga.
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import least_squares
from scipy.special import expit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .rutas import ALTURA_EMISOR, SEMILLA, SMAX_FICHA

D0 = ALTURA_EMISOR
ALTURAS = (0, 72, 145)
ALTURA_RETENIDA = 145
POTENCIA, HILL_FICHA, HILL = "ley de potencia", "Hill con Smáx de ficha", "Hill con techo libre"
PARAMETROS_HILL = ["m", "ln_x0", "gamma", "techo_mbps", "reparto_2u"]
INICIOS_HILL = ([3, 0, 2, 75, 0.7], [8, 0, 2, 75, 0.7], [5, 1, 3, 100, 0.7])
LIMITES_HILL = ([0, -15, 0.1, 40, 0.1], [60, 15, 15, 300, 1.5])
INICIOS_POTENCIA = ([4, 6, 1, 0.7], [4, 10, 2, 0.7])
LIMITES_POTENCIA = ([-5, 0, 0, 0.1], [20, 60, 15, 1.5])
REMUESTREOS_PARAMETROS = 300
PISO = 1e-3
TASA_MINIMA = 1.0  # Mbit/s, orden de la menor tasa medida


def hill(p, cos_phi, d, usuarios) -> np.ndarray:
    m, ln_x0, gamma, techo, reparto = p
    ln_x = (m + 1) * np.log(cos_phi) - 2 * np.log(d / D0)
    return techo * expit(gamma * (ln_x - ln_x0)) * np.where(usuarios == 2, reparto, 1.0)


def potencia(p, cos_phi, d, usuarios) -> np.ndarray:
    ln_k, alfa, beta, reparto = p
    return np.exp(ln_k) * cos_phi ** alfa * (d / D0) ** (-beta) * np.where(usuarios == 2, reparto, 1.0)


def ajustar(forma, inicios, limites, df: pd.DataFrame, variable: str) -> np.ndarray:
    """Mínimos cuadrados en raíz, que equilibra el centro con las esquinas de tasa baja."""
    cos_phi, d, usuarios = df["cos_phi"].values, df["d_cm"].values, df["usuarios"].values
    observado = np.sqrt(df[variable].values)

    def residuo(p):
        return np.sqrt(np.maximum(forma(p, cos_phi, d, usuarios), PISO)) - observado

    ajustes = [least_squares(residuo, x0, bounds=limites, max_nfev=3000) for x0 in inicios]
    return min(ajustes, key=lambda a: a.cost).x


def ajustar_hill(df: pd.DataFrame, variable: str) -> np.ndarray:
    return ajustar(hill, INICIOS_HILL, LIMITES_HILL, df, variable)


def ajustar_hill_ficha(df: pd.DataFrame, variable: str) -> np.ndarray:
    """Fija el techo en el valor de la ficha técnica, como propone la ecuación (5.2)."""
    def forma(p, cos_phi, d, usuarios):
        return hill(np.insert(p, 3, SMAX_FICHA), cos_phi, d, usuarios)

    bajo, alto = LIMITES_HILL
    limites = (np.delete(bajo, 3), np.delete(alto, 3))
    inicios = [np.delete(x, 3) for x in INICIOS_HILL]
    return np.insert(ajustar(forma, inicios, limites, df, variable), 3, SMAX_FICHA)


def ajustar_potencia(df: pd.DataFrame, variable: str = "subida_mbps") -> np.ndarray:
    return ajustar(potencia, INICIOS_POTENCIA, LIMITES_POTENCIA, df, variable)


def predecir(forma, p, df: pd.DataFrame) -> np.ndarray:
    return forma(p, df["cos_phi"].values, df["d_cm"].values, df["usuarios"].values)


def ajustar_potencia_log(df: pd.DataFrame) -> np.ndarray:
    """Ajuste en logaritmos del anteproyecto, conservado solo para contrastar sus cifras."""
    X = np.c_[np.ones(len(df)), np.log(df["cos_phi"]), np.log(df["d_cm"])]
    b = np.linalg.lstsq(X, np.log(df["subida_mbps"]), rcond=None)[0]
    return np.array([np.exp(b[0]), b[1], -b[2]])


def predecir_potencia_log(p, df: pd.DataFrame) -> np.ndarray:
    return p[0] * df["cos_phi"].values ** p[1] * df["d_cm"].values ** (-p[2])


def lux_medio(p, radial, altura) -> np.ndarray:
    pico, ancho, pendiente, forma = p
    return pico * np.exp(-(radial / (ancho + pendiente * altura)) ** forma)


def ajustar_lux(df: pd.DataFrame) -> np.ndarray:
    t = df.drop_duplicates(["punto", "altura_cm"])
    r, h, y = t["radial_cm"].values, t["altura_cm"].values, t["lux"].values
    return least_squares(lambda p: lux_medio(p, r, h) - y, [52, 100, 0.2, 2],
                         bounds=([10, 10, -1, 0.5], [100, 500, 2, 8]), max_nfev=3000).x


def predecir_lux(p, df: pd.DataFrame) -> np.ndarray:
    return lux_medio(p, df["radial_cm"].values, df["altura_cm"].values)


def diseno_latencia(subida, usuarios) -> np.ndarray:
    dos = (usuarios == 2).astype(float)
    # Piso de 1 Mbit/s, la tasa mínima medida: bajo eso la latencia no sigue creciendo.
    log_s = np.log(np.maximum(subida, 1.0))
    return np.c_[np.ones(len(log_s)), log_s, dos, dos * log_s]


def ajustar_latencia(df: pd.DataFrame, p_subida) -> np.ndarray:
    X = diseno_latencia(predecir(hill, p_subida, df), df["usuarios"].values)
    return np.linalg.lstsq(X, np.log(df["latencia_ms"].values), rcond=None)[0]


def predecir_latencia(b, subida, usuarios) -> np.ndarray:
    return np.exp(diseno_latencia(subida, usuarios) @ b)


def ajustar_medias(df: pd.DataFrame) -> dict:
    subida = ajustar_hill(df, "subida_mbps")
    return {"subida": subida, "bajada": ajustar_hill(df, "bajada_mbps"),
            "lux": ajustar_lux(df), "latencia": ajustar_latencia(df, subida)}


def medias(sim: dict, df: pd.DataFrame) -> pd.DataFrame:
    subida = predecir(hill, sim["subida"], df)
    return pd.DataFrame({
        "subida_mbps": subida, "bajada_mbps": predecir(hill, sim["bajada"], df),
        "lux": predecir_lux(sim["lux"], df),
        "latencia_ms": predecir_latencia(sim["latencia"], subida, df["usuarios"].values),
    }, index=df.index)


def residuos_fuera_de_muestra(df: pd.DataFrame) -> pd.DataFrame:
    """Deja fuera cada unidad experimental: punto, altura y carga.

    No se retira un punto o una altura completa: E es el único con radio cero y sin
    él el ajuste pierde el techo, lo que inflaría el ruido del centro.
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
    """Parámetros de las medias más el ruido: sigma por radio y carga, y correlación.

    Los residuos son fuera de muestra, por lo que el ruido ya incorpora la incertidumbre
    de los parámetros, y como no hay réplicas también incluye el error de modelo.
    """
    sim = ajustar_medias(df)
    e = residuos_fuera_de_muestra(df)
    variables = ["subida_mbps", "bajada_mbps", "latencia_ms"]
    sim["radios"] = sorted(e["radial_cm"].unique())
    sim["sigma"] = {}
    for v in variables:
        global_ = e[v].std()
        sim["sigma"][v] = {u: [np.nan_to_num(e.loc[(e["radial_cm"] == r) & (e["usuarios"] == u), v].std(),
                                             nan=global_) for r in sim["radios"]] for u in (1, 2)}
    sim["correlacion"] = e[variables].corr().values
    sim["sigma_lux"] = e["lux"].std()
    sim["limites"] = {v: (df[v].min(), df[v].max()) for v in variables + ["lux"]}
    # El techo sale de los datos, pero el piso no: al calibrar sin una altura, su mínimo
    # borraría las tasas bajísimas de las esquinas, que el modelo sí predice.
    for v in ("subida_mbps", "bajada_mbps"):
        sim["limites"][v] = (TASA_MINIMA, sim["limites"][v][1])
    return sim


def metricas(y, pred) -> dict:
    return {"R2": r2_score(y, pred), "MAE": mean_absolute_error(y, pred),
            "RMSE": mean_squared_error(y, pred) ** 0.5}


AJUSTES = {POTENCIA: (potencia, ajustar_potencia), HILL_FICHA: (hill, ajustar_hill_ficha),
           HILL: (hill, ajustar_hill)}


def formas(tr: pd.DataFrame, te: pd.DataFrame, variable: str) -> dict:
    return {modelo: predecir(forma, ajuste(tr, variable), te) for modelo, (forma, ajuste) in AJUSTES.items()}


def parametros_formas(df: pd.DataFrame) -> dict:
    """Parámetros de cada forma calibrados sin la altura retenida, para subida y bajada."""
    tr = df[df["altura_cm"] != ALTURA_RETENIDA]
    return {(modelo, variable): ajuste(tr, variable) for modelo, (_, ajuste) in AJUSTES.items()
            for variable in ("subida_mbps", "bajada_mbps")}


def retencion_altura(df: pd.DataFrame) -> pd.DataFrame:
    """Valida cada forma en una altura que el ajuste no vio, en las unidades de cada variable."""
    filas, acumulado = [], {}

    def registrar(modelo, variable, altura, y, pred):
        filas.append({"modelo": modelo, "variable": variable, "altura_retenida": altura,
                      **metricas(y, pred)})
        acumulado.setdefault((modelo, variable), []).append((y, pred))

    for altura in ALTURAS:
        fuera = df["altura_cm"] == altura
        tr, te = df[~fuera], df[fuera]
        for variable in ("subida_mbps", "bajada_mbps"):
            for modelo, pred in formas(tr, te, variable).items():
                registrar(modelo, variable, altura, te[variable].values, pred)
        pred = medias(ajustar_medias(tr), te)
        for variable in ("lux", "latencia_ms"):
            registrar("modelo empírico", variable, altura, te[variable].values, pred[variable].values)
    for (modelo, variable), pares in acumulado.items():
        y = np.concatenate([a for a, _ in pares])
        pred = np.concatenate([b for _, b in pares])
        filas.append({"modelo": modelo, "variable": variable, "altura_retenida": "todas",
                      **metricas(y, pred)})
    return pd.DataFrame(filas)


def remuestrear_unidades(df: pd.DataFrame, rng) -> pd.DataFrame:
    unidades = df["unidad"].unique()
    grupos = dict(tuple(df.groupby("unidad")))
    return pd.concat([grupos[u] for u in rng.choice(unidades, len(unidades))], ignore_index=True)


def ajuste_remuestreado(tr: pd.DataFrame, te: pd.DataFrame, semilla: int) -> tuple:
    p = ajustar_hill(remuestrear_unidades(tr, np.random.default_rng(semilla)), "subida_mbps")
    return p, predecir(hill, p, te)


def incertidumbre(df: pd.DataFrame, n: int = REMUESTREOS_PARAMETROS) -> dict:
    """Intervalos de los parámetros y su propagación a las predicciones de la altura retenida."""
    fuera = df["altura_cm"] == ALTURA_RETENIDA
    tr, te = df[~fuera], df[fuera]
    partes = Parallel(n_jobs=-1)(delayed(ajuste_remuestreado)(tr, te, SEMILLA + i) for i in range(n))
    parametros = np.array([p for p, _ in partes])
    predicciones = np.array([q for _, q in partes])
    bajo, alto = np.percentile(predicciones, [2.5, 97.5], axis=0)
    y = te["subida_mbps"].values
    tabla = pd.DataFrame({"parametro": PARAMETROS_HILL, "valor": ajustar_hill(tr, "subida_mbps"),
                          "ic_bajo": np.percentile(parametros, 2.5, axis=0),
                          "ic_alto": np.percentile(parametros, 97.5, axis=0)})
    return {"parametros": tabla, "ancho_banda_mbps": float((alto - bajo).mean()),
            "cobertura_banda": float(((y >= bajo) & (y <= alto)).mean())}


def tabla_parametros(sim: dict, df: pd.DataFrame) -> pd.DataFrame:
    filas = []
    for variable in ("subida", "bajada"):
        filas += [{"modelo": f"tasa de {variable}", "parametro": n, "valor": v}
                  for n, v in zip(PARAMETROS_HILL, sim[variable])]
        filas.append({"modelo": f"tasa de {variable}", "parametro": "R2 sobre los datos de ajuste",
                      "valor": r2_score(df[f"{variable}_mbps"], predecir(hill, sim[variable], df))})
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
    return pd.DataFrame(filas)
