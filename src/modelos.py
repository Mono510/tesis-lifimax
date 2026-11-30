"""Fase 5, objetivos específicos 6 y 7. Compara estrategias con un protocolo común.

Cada estrategia resuelve la regresión de la subida y su clasificación respecto de los
50 Mbit/s de referencia, con las mismas particiones, entradas y semillas. Toda partición
respeta el grupo punto-altura, que comparte iluminancia y geometría entre las dos cargas,
y el modelo físico-empírico se recalibra en cada pliegue sin las mediciones retenidas, de
modo que estas no intervienen en ninguna etapa previa.

Cuatro esquemas miden la generalización: pliegues agrupados por punto-altura, retención de
altura, de posición y de anillo. Los hiperparámetros y el umbral de clasificación se eligen
con un ciclo interno que nunca ve el pliegue externo.

El régimen principal entrena con sintéticos sin ponderar, cuyo dominio es el volumen uniforme
del recinto y no depende de ningún pliegue. La ponderación por importancia se evalúa aparte,
porque usa la geometría de las 81 mediciones, incluida la retenida: es un supuesto
transductivo que se declara.

Todas las métricas, diferencias e intervalos usan un solo estimador: la predicción promedio de
los sorteos sintéticos. Hay solo 11 casos positivos, así que los intervalos remuestrean grupos
punto-altura y son los que deciden si una diferencia es real.
"""
import time
import warnings
import zlib

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import norm
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, Matern, RationalQuadratic, WhiteKernel
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, matthews_corrcoef,
                             roc_auc_score)
from sklearn.model_selection import GroupKFold, KFold, StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .modelo_fisico import ALTURAS, calibrar, hill, metricas, predecir
from .rutas import REFERENCIA_SUBIDA, SEMILLA
from .sintetico import N_FILAS, pesos_importancia, posiciones_continuas, simular

LINEA_BASE, BOSQUE, PERCEPTRON = "línea base", "bosque aleatorio", "perceptrón multicapa"
PROCESO_GAUSSIANO = "proceso gaussiano"
# El proceso gaussiano va al final: así las semillas y permutaciones de los otros no cambian.
MODELOS = (LINEA_BASE, BOSQUE, PERCEPTRON, PROCESO_GAUSSIANO)
MODELO_SELECCIONADO = BOSQUE
# Referencias sin aprendizaje: el modelo físico calibrado en el pliegue y la mediana.
HILL_DIRECTO, MEDIANA = "Hill directo", "mediana"
BASES = (HILL_DIRECTO, MEDIANA)
GEOMETRIA = ["radial_cm", "altura_cm", "d_cm", "phi_grados"]
SIN_COORDENADAS, REFERENCIA, SIN_ENTRADAS = "sin coordenadas", "con geometría", "sin entradas"
CONFIGURACIONES = {
    "solo iluminancia": ["lux"],
    "solo latencia": ["latencia_ms"],
    "iluminancia y latencia": ["lux", "latencia_ms"],
    SIN_COORDENADAS: ["lux", "latencia_ms", "usuarios"],
    REFERENCIA: ["lux", "latencia_ms", "usuarios"] + GEOMETRIA,
}
SINTETICOS, PONDERADOS, MEDICIONES = "sintéticos", "sintéticos ponderados", "solo mediciones"
PUNTO_ALTURA, ALTURA, POSICION, ANILLO = "punto-altura", "altura", "posición", "anillo"
ESQUEMAS = (PUNTO_ALTURA, ALTURA, POSICION, ANILLO)
REPETICIONES = 5
REPETICIONES_IMPORTANCIA = 3
BOOTSTRAP = 2000
PERMUTACIONES = 20
PLIEGUES = 5
PLIEGUES_INTERNOS = 3
ARBOLES, ARBOLES_INTERNOS = 300, 60
FILAS_CICLO_INTERNO = 800
# El proceso gaussiano exacto crece con el cubo de las filas: con más, entrena con una submuestra.
FILAS_GP = 1000
UMBRALES = np.round(np.arange(0.05, 0.951, 0.05), 2)
GRILLAS = {
    LINEA_BASE: [{}],
    # Hoja mínima como fracción: 20, 50 y 100 filas con 4.000 sintéticos.
    BOSQUE: [{"min_samples_leaf": h} for h in (0.005, 0.0125, 0.025)],
    PERCEPTRON: [{"hidden_layer_sizes": c, "alpha": a} for c in ((8,), (16,)) for a in (0.01, 0.1, 1.0)],
    # La grilla elige la familia del núcleo; sus escalas se ajustan por máxima verosimilitud.
    PROCESO_GAUSSIANO: [{"nucleo": n} for n in ("rbf", "matern", "cuadrático racional")],
}
INTERPRETABILIDAD = {
    LINEA_BASE: "Alta: cada coeficiente se lee directamente.",
    BOSQUE: "Media: permite medir la importancia de cada variable.",
    PERCEPTRON: "Baja: solo se interpreta con técnicas externas.",
    PROCESO_GAUSSIANO: "Media: sus escalas de longitud indican el peso de cada variable, y entrega incertidumbre.",
}
METRICAS = ("R2", "MAE", "AUC_PR", "MCC")
LLAVE = ["esquema", "regimen", "configuracion", "modelo"]


def grupos_punto_altura(reales: pd.DataFrame) -> np.ndarray:
    return (reales["punto"].astype(str) + "-" + reales["altura_cm"].astype(str)).values


class ProcesoGaussiano(BaseEstimator, RegressorMixin):
    """Regresión con proceso gaussiano (kriging) sobre entradas estandarizadas.

    El núcleo es una constante por un núcleo estacionario más ruido blanco. RBF y Matérn
    (nu = 1,5) tienen una escala de longitud por variable; el cuadrático racional, una sola.
    Con más de FILAS_GP filas entrena con una submuestra aleatoria, proporcional a los pesos
    si los hay. La probabilidad de superar la referencia sale de la distribución predictiva,
    que incluye el ruido: P(Y >= 50) = 1 - Phi((50 - media) / desviación).
    """

    def __init__(self, nucleo: str = "rbf", filas: int = FILAS_GP, random_state=None):
        self.nucleo = nucleo
        self.filas = filas
        self.random_state = random_state

    def _nucleo(self, dimension: int):
        if self.nucleo == "rbf":
            base = RBF(np.ones(dimension), (1e-2, 1e3))
        elif self.nucleo == "matern":
            base = Matern(np.ones(dimension), (1e-2, 1e3), nu=1.5)
        else:
            base = RationalQuadratic(1.0, 1.0, length_scale_bounds=(1e-2, 1e3))
        return ConstantKernel(1.0, (1e-2, 1e2)) * base + WhiteKernel(0.1, (1e-5, 1e1))

    def fit(self, X, y, sample_weight=None):
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        uniformes = sample_weight is None or np.ptp(sample_weight) == 0
        if len(X) > self.filas:
            probabilidad = None if uniformes else sample_weight / sample_weight.sum()
            indice = np.random.default_rng(self.random_state).choice(len(X), self.filas, replace=False,
                                                                     p=probabilidad)
            X, y = X[indice], y[indice]
        elif not uniformes:
            raise ValueError("El proceso gaussiano no admite pesos distintos sin submuestrear.")
        self.gp_ = GaussianProcessRegressor(self._nucleo(X.shape[1]), normalize_y=True,
                                            random_state=self.random_state)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            self.gp_.fit(X, y)
        return self

    def predict(self, X):
        return self.gp_.predict(np.asarray(X, dtype=float))

    def predict_proba(self, X):
        media, desviacion = self.gp_.predict(np.asarray(X, dtype=float), return_std=True)
        p = norm.sf((REFERENCIA_SUBIDA - media) / np.maximum(desviacion, 1e-9))
        return np.column_stack([1 - p, p])


def tubo(estimador, escalar: bool = True) -> Pipeline:
    pasos = [("escala", StandardScaler())] if escalar else []
    return Pipeline(pasos + [("modelo", estimador)])


def construir(modelo: str, n: int, semilla: int, hiper: dict, arboles: int = ARBOLES) -> tuple:
    if modelo == LINEA_BASE:
        return tubo(LinearRegression()), tubo(LogisticRegression(max_iter=2000))
    if modelo == PROCESO_GAUSSIANO:
        # Un solo estimador hace la regresión y da la probabilidad de clase.
        proceso = tubo(ProcesoGaussiano(random_state=semilla, **hiper))
        return proceso, proceso
    if modelo == BOSQUE:
        comunes = dict(n_estimators=arboles, random_state=semilla, n_jobs=-1, **hiper)
        return (tubo(RandomForestRegressor(**comunes), escalar=False),
                tubo(RandomForestClassifier(**comunes), escalar=False))
    # La detención temprana separa un 10 %, que con pocas mediciones serían cinco filas.
    grande = n >= 500
    comunes = dict(early_stopping=grande, solver="adam" if grande else "lbfgs",
                   max_iter=400 if grande else 2000, random_state=semilla, **hiper)
    return tubo(MLPRegressor(**comunes)), tubo(MLPClassifier(**comunes))


def peso_de_clase(clase: np.ndarray) -> np.ndarray:
    positivos = max(clase.mean(), 1e-9)
    return np.where(clase, 0.5 / positivos, 0.5 / max(1 - positivos, 1e-9))


def entrenar(modelo: str, columnas, base: pd.DataFrame, pesos, semilla: int, hiper: dict) -> tuple:
    regresor, clasificador = construir(modelo, len(base), semilla, hiper)
    y = base["subida_mbps"].values
    clase = y >= REFERENCIA_SUBIDA
    regresor.fit(base[columnas], y, modelo__sample_weight=pesos)
    if modelo == PROCESO_GAUSSIANO:
        return regresor, regresor
    if clase.min() == clase.max():
        return regresor, float(clase[0])
    clasificador.fit(base[columnas], clase, modelo__sample_weight=pesos * peso_de_clase(clase))
    return regresor, clasificador


def predecir_modelo(regresor, clasificador, prueba: pd.DataFrame, columnas) -> tuple:
    pred = regresor.predict(prueba[columnas])
    if isinstance(clasificador, float):
        return pred, np.full(len(prueba), clasificador)
    return pred, clasificador.predict_proba(prueba[columnas])[:, 1]


def ciclo_interno(base: pd.DataFrame, pesos, semilla: int, grupos=None) -> tuple:
    """Submuestra de hasta 800 filas y sus tres pliegues internos, agrupados si hay grupos."""
    if len(base) > FILAS_CICLO_INTERNO:
        indice = np.random.default_rng(semilla).choice(len(base), FILAS_CICLO_INTERNO, replace=False)
        base, pesos = base.iloc[indice], pesos[indice]
        grupos = None if grupos is None else grupos[indice]
    if grupos is not None:
        pliegues = list(GroupKFold(PLIEGUES_INTERNOS).split(base, groups=grupos))
    else:
        pliegues = list(KFold(PLIEGUES_INTERNOS, shuffle=True, random_state=semilla).split(base))
    return base, pesos, pliegues


def elegir_hiper(modelo: str, columnas, base: pd.DataFrame, pesos, semilla: int, grupos=None) -> dict:
    """Ciclo interno de la validación anidada: minimiza el error absoluto en la regresión."""
    grilla = GRILLAS[modelo]
    if len(grilla) == 1:
        return grilla[0]
    base, pesos, pliegues = ciclo_interno(base, pesos, semilla, grupos)
    y = base["subida_mbps"].values

    def error(hiper) -> float:
        total = 0.0
        for tr, va in pliegues:
            regresor, _ = construir(modelo, len(tr), semilla, hiper, arboles=ARBOLES_INTERNOS)
            regresor.fit(base.iloc[tr][columnas], y[tr], modelo__sample_weight=pesos[tr])
            total += np.average(np.abs(y[va] - regresor.predict(base.iloc[va][columnas])),
                                weights=pesos[va])
        # Con pocas filas varias opciones dan el mismo modelo: redondear resuelve el empate.
        return round(total, 6)

    return min(grilla, key=error)


def elegir_umbral(modelo: str, columnas, base: pd.DataFrame, pesos, semilla: int, hiper: dict,
                  grupos=None) -> float:
    """Umbral que maximiza la exactitud balanceada con predicciones fuera de pliegue internas.

    La exactitud balanceada pesa igual un falso negativo que un falso positivo relativos a su
    clase, y no depende de la prevalencia, que en los sintéticos difiere de la medida. Ante
    empates se elige el umbral más cercano a 0,5.
    """
    base, pesos, pliegues = ciclo_interno(base, pesos, semilla, grupos)
    y = base["subida_mbps"].values
    cierto = y >= REFERENCIA_SUBIDA
    puntaje = np.full(len(base), np.nan)
    for tr, va in pliegues:
        if cierto[tr].min() == cierto[tr].max():
            continue
        _, clasificador = construir(modelo, len(tr), semilla, hiper, arboles=ARBOLES_INTERNOS)
        if modelo == PROCESO_GAUSSIANO:
            # Su probabilidad viene de la regresión, así que se ajusta con la tasa y no con la clase.
            clasificador.fit(base.iloc[tr][columnas], y[tr], modelo__sample_weight=pesos[tr])
        else:
            clasificador.fit(base.iloc[tr][columnas], cierto[tr],
                             modelo__sample_weight=pesos[tr] * peso_de_clase(cierto[tr]))
        puntaje[va] = clasificador.predict_proba(base.iloc[va][columnas])[:, 1]
    ok = ~np.isnan(puntaje)
    if ok.sum() == 0 or cierto[ok].min() == cierto[ok].max():
        return 0.5
    exactitud = np.array([balanced_accuracy_score(cierto[ok], puntaje[ok] >= u, sample_weight=pesos[ok])
                          for u in UMBRALES])
    candidatos = UMBRALES[exactitud >= exactitud.max() - 1e-9]
    return float(candidatos[np.argmin(np.abs(candidatos - 0.5))])


def umbral_tasa(pred: np.ndarray, medido: np.ndarray) -> float:
    """Corte sobre la tasa predicha que maximiza la exactitud balanceada en el entrenamiento.

    Se usa para Hill, que no entrega una probabilidad. Ante empates se elige el más cercano
    a la referencia.
    """
    cierto = medido >= REFERENCIA_SUBIDA
    if cierto.min() == cierto.max():
        return float(REFERENCIA_SUBIDA)
    cortes = np.arange(5.0, 80.01, 0.5)
    exactitud = np.array([balanced_accuracy_score(cierto, pred >= c) for c in cortes])
    candidatos = cortes[exactitud >= exactitud.max() - 1e-9]
    return float(candidatos[np.argmin(np.abs(candidatos - REFERENCIA_SUBIDA))])


def particiones(reales: pd.DataFrame, esquema: str) -> list:
    if esquema == PUNTO_ALTURA:
        clase = reales["subida_mbps"].values >= REFERENCIA_SUBIDA
        divisor = StratifiedGroupKFold(PLIEGUES, shuffle=True, random_state=SEMILLA)
        return [(f"pliegue {i}", np.isin(np.arange(len(reales)), te))
                for i, (_, te) in enumerate(divisor.split(reales, clase, grupos_punto_altura(reales)))]
    columna = {ALTURA: "altura_cm", POSICION: "punto", ANILLO: "zona"}[esquema]
    return [(str(v), (reales[columna] == v).values) for v in sorted(reales[columna].unique())]


def evaluar_pliegue(reales, esquema, pliegue, fuera, repeticiones, configuraciones) -> tuple:
    tr, te = reales[~fuera], reales[fuera]
    semilla = SEMILLA + zlib.crc32(f"{esquema}{pliegue}".encode()) % 100_000
    filas, elegidos = [], []

    def registrar(regimen, configuracion, modelo, repeticion, pred, puntaje, umbral):
        filas.append(pd.DataFrame({
            "esquema": esquema, "regimen": regimen, "configuracion": configuracion, "modelo": modelo,
            "repeticion": repeticion, "registro": te["registro"].values, "pred": pred,
            "puntaje": puntaje, "umbral": umbral}))

    def evaluar(regimen, configuracion, modelo, repeticion, base, pesos, hiper, umbral):
        columnas = CONFIGURACIONES[configuracion]
        ajustados = entrenar(modelo, columnas, base, pesos, semilla + repeticion, hiper)
        registrar(regimen, configuracion, modelo, repeticion, *predecir_modelo(*ajustados, te, columnas), umbral)

    # Solo mediciones, con ciclo interno agrupado por punto-altura.
    unos, grupos = np.ones(len(tr)), grupos_punto_altura(tr)
    for configuracion in configuraciones:
        columnas = CONFIGURACIONES[configuracion]
        for modelo in MODELOS:
            hiper = elegir_hiper(modelo, columnas, tr, unos, semilla, grupos=grupos)
            umbral = elegir_umbral(modelo, columnas, tr, unos, semilla, hiper, grupos=grupos)
            evaluar(MEDICIONES, configuracion, modelo, 0, tr, unos, hiper, umbral)
            elegidos.append({"regimen": MEDICIONES, "modelo": modelo, "hiper": str(hiper), "umbral": umbral})

    # Referencias sin aprendizaje. Hill conoce la posición; la mediana no usa entradas.
    sim = calibrar(tr)
    hill_pred = predecir(hill, sim["subida"], te)
    # Como los aprendidos, Hill elige su corte con el entrenamiento, no con la prueba.
    umbral_hill = umbral_tasa(predecir(hill, sim["subida"], tr), tr["subida_mbps"].values)
    registrar(MEDICIONES, REFERENCIA, HILL_DIRECTO, 0, hill_pred, hill_pred, umbral_hill)
    elegidos.append({"regimen": MEDICIONES, "modelo": HILL_DIRECTO, "hiper": "{}", "umbral": umbral_hill})
    prevalencia = float((tr["subida_mbps"] >= REFERENCIA_SUBIDA).mean())
    registrar(MEDICIONES, SIN_ENTRADAS, MEDIANA, 0, np.full(len(te), tr["subida_mbps"].median()),
              np.full(len(te), prevalencia), 0.5)

    # Sintéticos sin ponderar, y la variante ponderada para el modelo seleccionado.
    ajustes = {}
    for repeticion in range(repeticiones):
        rng = np.random.default_rng(semilla + repeticion)
        sint = simular(sim, posiciones_continuas(N_FILAS, rng), rng)
        unos_sint = np.ones(len(sint))
        ponderados = pesos_importancia(sint, reales)
        for configuracion in configuraciones:
            columnas = CONFIGURACIONES[configuracion]
            for modelo in MODELOS:
                clave = (configuracion, modelo)
                if clave not in ajustes:
                    hiper = elegir_hiper(modelo, columnas, sint, unos_sint, semilla)
                    ajustes[clave] = hiper, elegir_umbral(modelo, columnas, sint, unos_sint, semilla, hiper)
                    elegidos.append({"regimen": SINTETICOS, "modelo": modelo, "hiper": str(ajustes[clave][0]),
                                     "umbral": ajustes[clave][1]})
                evaluar(SINTETICOS, configuracion, modelo, repeticion, sint, unos_sint, *ajustes[clave])
                if modelo == MODELO_SELECCIONADO and configuracion in (SIN_COORDENADAS, REFERENCIA):
                    evaluar(PONDERADOS, configuracion, modelo, repeticion, sint, ponderados, *ajustes[clave])
    return pd.concat(filas, ignore_index=True), elegidos


def predicciones(reales: pd.DataFrame, repeticiones: int, esquemas, configuraciones) -> tuple:
    tareas = [(e, p, f) for e in esquemas for p, f in particiones(reales, e)]
    partes = Parallel(n_jobs=-1)(delayed(evaluar_pliegue)(reales, e, p, f, repeticiones, configuraciones)
                                 for e, p, f in tareas)
    elegidos = pd.DataFrame([f for _, lista in partes for f in lista])
    tabla = (elegidos.groupby(["regimen", "modelo", "hiper", "umbral"]).size().reset_index(name="veces")
             .sort_values(["regimen", "modelo", "veces"], ascending=[True, True, False]))
    return pd.concat([t for t, _ in partes], ignore_index=True), tabla


def promedios(reales: pd.DataFrame, t: pd.DataFrame) -> dict:
    """Predicción promedio de los sorteos, por combinación y en el orden de los registros."""
    salida = {}
    for clave, g in t.groupby(LLAVE):
        m = g.groupby("registro")[["pred", "puntaje", "umbral"]].mean().reindex(reales["registro"])
        salida[clave] = m["pred"].values, m["puntaje"].values, m["umbral"].values
    return salida


def fila_metricas(y, pred, puntaje, umbral) -> dict:
    cierto = y >= REFERENCIA_SUBIDA
    clase = puntaje >= umbral
    # Sesgo: error medio con signo; positivo si el modelo sobrestima la tasa.
    return {**metricas(y, pred), "sesgo": float(np.mean(pred - y)),
            "AUC_PR": average_precision_score(cierto, puntaje),
            "exactitud_balanceada": balanced_accuracy_score(cierto, clase),
            "MCC": matthews_corrcoef(cierto, clase), "AUC": roc_auc_score(cierto, puntaje)}


def resumen(reales: pd.DataFrame, t: pd.DataFrame) -> pd.DataFrame:
    """Métricas de la predicción promedio. La desviación entre sorteos se informa aparte."""
    y = reales["subida_mbps"].values
    medido = reales.set_index("registro")["subida_mbps"].reindex(t["registro"]).values
    mae = (t.assign(error=np.abs(t["pred"].values - medido))
           .groupby(LLAVE + ["repeticion"])["error"].mean().groupby(level=LLAVE))
    desviacion, sorteos = mae.std(), mae.size()
    filas = []
    for clave, (pred, puntaje, umbral) in promedios(reales, t).items():
        filas.append({**dict(zip(LLAVE, clave)), **fila_metricas(y, pred, puntaje, umbral),
                      "MAE_desv_sorteos": desviacion.loc[clave], "sorteos": int(sorteos.loc[clave])})
    return pd.DataFrame(filas)


def precision_promedio(cierto, s) -> float:
    """Average precision con empates como scikit-learn: cada valor distinto es un umbral."""
    if cierto.sum() == 0:
        return np.nan
    orden = np.argsort(-s, kind="mergesort")
    s, c = s[orden], cierto[orden]
    vp, fp = np.cumsum(c), np.cumsum(~c)
    corte = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    vp, fp = vp[corte], fp[corte]
    return float((np.diff(np.r_[0, vp / vp[-1]]) * vp / (vp + fp)).sum())


def mcc_rapido(cierto, clase) -> float:
    """Como scikit-learn, vale 0 cuando una fila o columna de la matriz de confusión está vacía."""
    vp, vn = (cierto & clase).sum(), (~cierto & ~clase).sum()
    fp, fn = (~cierto & clase).sum(), (cierto & ~clase).sum()
    d = float(vp + fp) * (vp + fn) * (vn + fp) * (vn + fn)
    return (vp * vn - fp * fn) / np.sqrt(d) if d > 0 else 0.0


def metricas_rapidas(y, p, cierto, s, u) -> tuple:
    return (1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum(), np.abs(y - p).mean(),
            precision_promedio(cierto, s), mcc_rapido(cierto, s >= u))


def remuestreos(reales: pd.DataFrame, n: int) -> list:
    """Remuestrea grupos punto-altura: las dos cargas de un punto y altura van siempre juntas."""
    rng = np.random.default_rng(SEMILLA)
    etiquetas = grupos_punto_altura(reales)
    grupos = [np.flatnonzero(etiquetas == g) for g in pd.unique(etiquetas)]
    return [np.concatenate([grupos[i] for i in rng.integers(0, len(grupos), len(grupos))])
            for _ in range(n)]


def intervalos(reales: pd.DataFrame, t: pd.DataFrame, n: int = BOOTSTRAP) -> dict:
    """Intervalos al 95 % de la predicción promedio de cada combinación, y de sus diferencias.

    El punto es la métrica de la predicción promedio sobre las 81 mediciones; la diferencia
    puntual es la resta de esos puntos, y el intervalo, el percentil de las diferencias
    remuestreadas.
    """
    y = reales["subida_mbps"].values
    cierto = y >= REFERENCIA_SUBIDA
    indices = remuestreos(reales, n)
    muestras, puntos, filas = {}, {}, []
    for clave, (p, s, u) in promedios(reales, t).items():
        muestras[clave] = np.array([metricas_rapidas(y[i], p[i], cierto[i], s[i], u[i]) for i in indices])
        puntos[clave] = np.array(metricas_rapidas(y, p, cierto, s, u))
        bajo, alto = np.nanpercentile(muestras[clave], [2.5, 97.5], axis=0)
        fila = dict(zip(LLAVE, clave))
        for i, nombre in enumerate(METRICAS):
            fila.update({nombre: puntos[clave][i], f"{nombre}_bajo": bajo[i], f"{nombre}_alto": alto[i]})
        filas.append(fila)

    def diferencia(a, b) -> dict:
        d = muestras[a] - muestras[b]
        bajo, alto = np.nanpercentile(d, [2.5, 97.5], axis=0)
        fila = {}
        for i, nombre in enumerate(METRICAS):
            fila.update({f"dif_{nombre}": puntos[a][i] - puntos[b][i], f"{nombre}_bajo": bajo[i],
                         f"{nombre}_alto": alto[i], f"{nombre}_excluye_0": bool(bajo[i] > 0 or alto[i] < 0),
                         f"{nombre}_identicas": bool(np.all(d[:, i] == 0))})
        return fila

    esquemas = sorted({c[0] for c in muestras})
    entre, bases, penalizacion, aporte, ponderacion, perceptron, gaussiano = [], [], [], [], [], [], []
    for esquema in esquemas:
        for regimen in (SINTETICOS, MEDICIONES):
            for configuracion in (SIN_COORDENADAS, REFERENCIA):
                bosque = (esquema, regimen, configuracion, BOSQUE)
                if bosque not in muestras:
                    continue
                for otro in (LINEA_BASE, PERCEPTRON, PROCESO_GAUSSIANO):
                    entre.append({"esquema": esquema, "regimen": regimen, "configuracion": configuracion,
                                  "frente_a": otro,
                                  **diferencia(bosque, (esquema, regimen, configuracion, otro))})
                perceptron.append({"esquema": esquema, "regimen": regimen, "configuracion": configuracion,
                                   **diferencia((esquema, regimen, configuracion, PERCEPTRON),
                                                (esquema, regimen, configuracion, LINEA_BASE))})
                gaussiano.append({"esquema": esquema, "regimen": regimen, "configuracion": configuracion,
                                  **diferencia((esquema, regimen, configuracion, PROCESO_GAUSSIANO),
                                               (esquema, regimen, configuracion, LINEA_BASE))})
            for modelo in MODELOS:
                if (esquema, regimen, REFERENCIA, modelo) in muestras:
                    penalizacion.append({"esquema": esquema, "regimen": regimen, "modelo": modelo,
                                         **diferencia((esquema, regimen, REFERENCIA, modelo),
                                                      (esquema, regimen, SIN_COORDENADAS, modelo))})
        referencias = {HILL_DIRECTO: (esquema, MEDICIONES, REFERENCIA, HILL_DIRECTO),
                       MEDIANA: (esquema, MEDICIONES, SIN_ENTRADAS, MEDIANA)}
        for configuracion in (SIN_COORDENADAS, REFERENCIA):
            bosque = (esquema, SINTETICOS, configuracion, BOSQUE)
            if bosque not in muestras:
                continue
            for nombre, clave in referencias.items():
                # Frente a Hill, la configuración sin coordenadas mide cuánto se pierde respecto de
                # un modelo físico que sí conoce la posición.
                bases.append({"esquema": esquema, "configuracion": configuracion, "frente_a": nombre,
                              **diferencia(bosque, clave)})
            for modelo in MODELOS:
                if (esquema, MEDICIONES, configuracion, modelo) in muestras:
                    aporte.append({"esquema": esquema, "configuracion": configuracion, "modelo": modelo,
                                   **diferencia((esquema, SINTETICOS, configuracion, modelo),
                                                (esquema, MEDICIONES, configuracion, modelo))})
            if (esquema, PONDERADOS, configuracion, BOSQUE) in muestras:
                ponderacion.append({"esquema": esquema, "configuracion": configuracion,
                                    **diferencia((esquema, PONDERADOS, configuracion, BOSQUE), bosque)})
    return {"intervalos": pd.DataFrame(filas), "entre_modelos": pd.DataFrame(entre),
            "frente_bases": pd.DataFrame(bases), "penalizacion": pd.DataFrame(penalizacion),
            "aporte_sinteticos": pd.DataFrame(aporte), "ponderacion": pd.DataFrame(ponderacion),
            "perceptron_base": pd.DataFrame(perceptron), "gaussiano_base": pd.DataFrame(gaussiano)}


def desglose(reales: pd.DataFrame, t: pd.DataFrame) -> pd.DataFrame:
    """Desempeño por carga y altura en mediciones retenidas, con la predicción promedio."""
    m = (t[(t["esquema"] == ALTURA) & (t["regimen"] == SINTETICOS)]
         .groupby(["configuracion", "modelo", "registro"], as_index=False)[["pred", "puntaje"]].mean()
         .merge(reales[["registro", "usuarios", "altura_cm", "subida_mbps"]], on="registro"))
    filas = []
    for corte, columna in (("usuarios", "usuarios"), ("altura", "altura_cm")):
        for clave, g in m.groupby(["configuracion", "modelo", columna]):
            y = g["subida_mbps"].values
            cierto = y >= REFERENCIA_SUBIDA
            filas.append({"corte": corte, "valor": clave[2], "configuracion": clave[0], "modelo": clave[1],
                          "registros": len(g), "sobre_50": int(cierto.sum()), **metricas(y, g["pred"]),
                          "sesgo": float((g["pred"] - y).mean()),
                          "AUC_PR": precision_promedio(cierto, g["puntaje"].values)})
    return pd.DataFrame(filas).sort_values(["corte", "valor", "configuracion", "modelo"])


def importancia_repeticion(reales, sim_parcial, repeticion, configuraciones) -> list:
    """Cambio de error y de AUC-PR al permutar cada variable en la altura retenida."""
    bases = {}
    rng = np.random.default_rng(SEMILLA + 300 + repeticion)
    for h, s in sim_parcial.items():
        bases[h] = simular(s, posiciones_continuas(N_FILAS, rng), rng)
    y = np.concatenate([reales.loc[reales["altura_cm"] == h, "subida_mbps"].values for h in bases])
    cierto = y >= REFERENCIA_SUBIDA
    filas = []
    # El bosque va primero para que sus permutaciones no cambien al sumar los otros modelos.
    for modelo in (MODELO_SELECCIONADO, *[m for m in MODELOS if m != MODELO_SELECCIONADO]):
        hiper = GRILLAS[modelo][min(1, len(GRILLAS[modelo]) - 1)]
        for configuracion in configuraciones:
            columnas = CONFIGURACIONES[configuracion]
            ajustados = {h: entrenar(modelo, columnas, b, np.ones(len(b)), SEMILLA + repeticion, hiper)
                         for h, b in bases.items()}

            def puntuar(cambiar=None) -> tuple:
                p, s = [], []
                for h, (regresor, clasificador) in ajustados.items():
                    te = reales[reales["altura_cm"] == h].copy()
                    if cambiar is not None:
                        te[cambiar] = rng.permutation(te[cambiar].values)
                    pred, puntaje = predecir_modelo(regresor, clasificador, te, columnas)
                    p.append(pred)
                    s.append(puntaje)
                return np.abs(y - np.concatenate(p)).mean(), precision_promedio(cierto, np.concatenate(s))

            mae_base, auc_base = puntuar()
            for columna in columnas:
                valores = np.array([puntuar(columna) for _ in range(PERMUTACIONES)])
                filas.append({"modelo": modelo, "configuracion": configuracion, "variable": columna,
                              "aumento_MAE": valores[:, 0].mean() - mae_base,
                              "caida_AUC_PR": auc_base - valores[:, 1].mean()})
    return filas


def importancia(reales: pd.DataFrame, repeticiones: int = REPETICIONES_IMPORTANCIA) -> pd.DataFrame:
    """Importancia por permutación con hiperparámetros fijos y sintéticos sin ponderar."""
    sim_parcial = {h: calibrar(reales[reales["altura_cm"] != h]) for h in ALTURAS}
    partes = Parallel(n_jobs=-1)(delayed(importancia_repeticion)(reales, sim_parcial, r,
                                                                 (SIN_COORDENADAS, REFERENCIA))
                                 for r in range(repeticiones))
    t = pd.DataFrame([f for parte in partes for f in parte])
    return (t.groupby(["modelo", "configuracion", "variable"], as_index=False).mean()
            .sort_values(["modelo", "configuracion", "aumento_MAE"], ascending=[True, True, False]))


def confusion(reales: pd.DataFrame, t: pd.DataFrame) -> pd.DataFrame:
    """Matriz de confusión respecto de la referencia en retención de altura, con la predicción promedio."""
    m = (t[(t["esquema"] == ALTURA) & (t["regimen"] == SINTETICOS)]
         .groupby(["configuracion", "modelo", "registro"], as_index=False)[["puntaje", "umbral"]].mean()
         .merge(reales[["registro", "subida_mbps"]], on="registro"))
    filas = []
    for (configuracion, modelo), g in m.groupby(["configuracion", "modelo"]):
        cierto, clase = g["subida_mbps"].values >= REFERENCIA_SUBIDA, g["puntaje"].values >= g["umbral"].values
        umbrales = sorted(g["umbral"].unique())
        filas.append({"configuracion": configuracion, "modelo": modelo, "VP": int((cierto & clase).sum()),
                      "FN": int((cierto & ~clase).sum()), "FP": int((~cierto & clase).sum()),
                      "VN": int((~cierto & ~clase).sum()), "umbral_min": umbrales[0], "umbral_max": umbrales[-1]})
    return pd.DataFrame(filas)


def costo(reales: pd.DataFrame) -> pd.DataFrame:
    """Tiempos sobre 4.000 filas sintéticas, con la configuración de referencia."""
    rng = np.random.default_rng(SEMILLA)
    base = simular(calibrar(reales), posiciones_continuas(N_FILAS, rng), rng)
    columnas = CONFIGURACIONES[REFERENCIA]
    filas = []
    for modelo in MODELOS:
        hiper = GRILLAS[modelo][min(1, len(GRILLAS[modelo]) - 1)]
        inicio = time.perf_counter()
        ajustados = entrenar(modelo, columnas, base, np.ones(len(base)), SEMILLA, hiper)
        entrenamiento = time.perf_counter() - inicio
        inicio = time.perf_counter()
        predecir_modelo(*ajustados, base, columnas)
        filas.append({"modelo": modelo, "entrenamiento_s": entrenamiento,
                      "prediccion_ms_por_1000": 1e6 * (time.perf_counter() - inicio) / len(base),
                      "interpretabilidad": INTERPRETABILIDAD[modelo]})
    return pd.DataFrame(filas)


def comparar(reales: pd.DataFrame, repeticiones: int = REPETICIONES, esquemas=ESQUEMAS,
             configuraciones=tuple(CONFIGURACIONES),
             repeticiones_importancia: int = REPETICIONES_IMPORTANCIA) -> dict:
    t, hiper = predicciones(reales, repeticiones, esquemas, configuraciones)
    return {"resumen": resumen(reales, t), **intervalos(reales, t), "desglose": desglose(reales, t),
            "hiperparametros": hiper, "costo": costo(reales),
            "importancia": importancia(reales, repeticiones_importancia),
            "confusion": confusion(reales, t), "predicciones": t}
