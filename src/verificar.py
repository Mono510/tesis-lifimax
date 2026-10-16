"""Fase 1, objetivo O1. Verifica el conjunto consolidado registro a registro.

Fuentes contra las que se contrasta cada medición:
  1. Datos Lifimax.txt, las matrices originales escritas durante la campaña.
  2. Las capturas de speedtest, cuyo nombre de archivo trae descarga, subida y
     ping (convención speedtest_<altura>_F#C#_D<bajada>_U<subida>_P<ping>ms.png).

La latencia de la planilla viene de las capturas de ping, no del speedtest, así
que el ping del speedtest se reporta como referencia y no cuenta como error.
"""
import re

import pandas as pd

from .rutas import CAPTURAS, DATASET, RESULTS, TXT, punto_desde_celda

TOL = 0.005  # los valores se registraron con dos decimales

ENCABEZADO = re.compile(r"(?i)(?:(\d+)\s*cm\s*(\d)\s*pc|(\d)\s*pc\s*(\d+)\s*cm)")
ASIGNACION = re.compile(r"(latencia|vel_subida|vel_descarga)(?:_2pc)?\s*=")
VARIABLE = {"latencia": "latencia_ms", "vel_subida": "subida_mbps", "vel_descarga": "bajada_mbps"}


def leer_txt() -> pd.DataFrame:
    """Lee las matrices de Datos Lifimax.txt y las pasa a formato largo."""
    texto = re.sub(r"#[^\n]*", "", TXT.read_text(encoding="utf-8"))
    cabeceras = list(ENCABEZADO.finditer(texto))
    filas = []
    for i, m in enumerate(cabeceras):
        if m.group(1):
            altura, usuarios = int(m.group(1)), int(m.group(2))
        else:
            usuarios, altura = int(m.group(3)), int(m.group(4))
        fin = cabeceras[i + 1].start() if i + 1 < len(cabeceras) else len(texto)
        segmento = texto[m.end():fin]
        asignaciones = list(ASIGNACION.finditer(segmento))
        for j, a in enumerate(asignaciones):
            fin_a = asignaciones[j + 1].start() if j + 1 < len(asignaciones) else len(segmento)
            bloque = segmento[a.end():fin_a]
            matriz = [[float(v) for v in r.split(",") if v.strip()]
                      for r in re.findall(r"\[([^\[\]]+)\]", bloque)]
            if len(matriz) != 3:
                raise ValueError(f"{altura} cm {usuarios} PC {a.group(1)}: {len(matriz)} filas")
            for f, valores in enumerate(matriz, start=1):
                # 1 PC: tres columnas. 2 PC: seis columnas, pares (PC1, PC2) por punto.
                por_punto = 1 if usuarios == 1 else 2
                if len(valores) != 3 * por_punto:
                    raise ValueError(f"{altura} cm {usuarios} PC fila {f}: {len(valores)} valores")
                for k, v in enumerate(valores):
                    col, pc = divmod(k, por_punto)
                    filas.append({
                        "altura_cm": altura, "usuarios": usuarios,
                        "punto": punto_desde_celda(f, col + 1), "pc": pc + 1,
                        "variable": VARIABLE[a.group(1)], "valor_txt": v,
                    })
    largo = pd.DataFrame(filas)
    return largo.pivot_table(index=["altura_cm", "usuarios", "punto", "pc"],
                             columns="variable", values="valor_txt").reset_index()


def leer_capturas() -> pd.DataFrame:
    """Extrae bajada, subida y ping desde el nombre de cada captura de speedtest."""
    patron = re.compile(r"speedtest_(\d+)cm_F(\d)C(\d)_D([\d.]+)_U([\d.]+)_P(\d+)ms")
    filas = []
    for archivo in sorted(CAPTURAS.rglob("speedtest_*.png")):
        m = patron.search(archivo.name)
        if not m:
            continue
        filas.append({
            "altura_cm": int(m.group(1)), "usuarios": 1, "pc": 1,
            "punto": punto_desde_celda(int(m.group(2)), int(m.group(3))),
            "bajada_captura": float(m.group(4)), "subida_captura": float(m.group(5)),
            "ping_captura": int(m.group(6)), "captura": archivo.name,
        })
    return pd.DataFrame(filas)


def verificar() -> pd.DataFrame:
    ds = pd.read_csv(DATASET)
    llave = ["altura_cm", "usuarios", "punto", "pc"]
    txt = leer_txt().rename(columns={"latencia_ms": "latencia_txt",
                                     "subida_mbps": "subida_txt", "bajada_mbps": "bajada_txt"})
    cap = leer_capturas()
    v = ds.merge(txt, on=llave, how="left").merge(cap, on=llave, how="left")

    for var in ("latencia", "subida", "bajada"):
        col = {"latencia": "latencia_ms", "subida": "subida_mbps", "bajada": "bajada_mbps"}[var]
        v[f"{var}_ok_txt"] = (v[col] - v[f"{var}_txt"]).abs() <= TOL
    v["ok_txt"] = v[["latencia_ok_txt", "subida_ok_txt", "bajada_ok_txt"]].all(axis=1)

    v["tiene_captura"] = v["captura"].notna()
    v["subida_ok_captura"] = (v["subida_mbps"] - v["subida_captura"]).abs() <= TOL
    v["bajada_ok_captura"] = (v["bajada_mbps"] - v["bajada_captura"]).abs() <= TOL
    v["ok_captura"] = v["subida_ok_captura"] & v["bajada_ok_captura"]
    # Sin captura no hay contra qué comparar: se deja vacío, no falso.
    for c in ("subida_ok_captura", "bajada_ok_captura", "ok_captura"):
        v[c] = v[c].astype("boolean")
        v.loc[~v["tiene_captura"], c] = pd.NA

    RESULTS.mkdir(parents=True, exist_ok=True)
    columnas = ["registro", "altura_cm", "usuarios", "punto", "pc",
                "latencia_ms", "latencia_txt", "subida_mbps", "subida_txt", "subida_captura",
                "bajada_mbps", "bajada_txt", "bajada_captura", "ping_captura",
                "ok_txt", "tiene_captura", "ok_captura", "captura"]
    v[columnas].to_csv(RESULTS / "verificacion_registros.csv", index=False)
    resumen = resumir(v)
    (RESULTS / "verificacion_resumen.txt").write_text(resumen, encoding="utf-8")
    (RESULTS / "tabla_verificacion.tex").write_text(tabla_latex(v), encoding="utf-8")
    print(resumen)
    return v


def tabla_latex(v: pd.DataFrame) -> str:
    """Tabla de verificación por carga y altura, lista para \\input en la memoria."""
    g = v.groupby(["usuarios", "altura_cm"]).agg(
        registros=("registro", "size"),
        ok_txt=("ok_txt", "sum"),
        con_captura=("tiene_captura", "sum"),
        ok_captura=("ok_captura", lambda s: int(s.dropna().astype(bool).sum())),
    )
    filas = []
    for (u, h), r in g.iterrows():
        cap = f"{int(r.ok_captura)} de {int(r.con_captura)}" if r.con_captura else "pendiente"
        filas.append(f"{u} & {h} & {int(r.registros)} & {int(r.ok_txt)} & {cap} \\\\")
    t = g.sum()
    total_cap = f"{int(t.ok_captura)} de {int(t.con_captura)}"
    return "\n".join([
        "% Generado por src/verificar.py. No editar a mano.",
        "\\begin{tabular}{ccccc}",
        "\\toprule",
        "Usuarios & Altura & Registros & Coinciden & Coinciden \\\\",
        " & (cm) & & con matrices & con captura \\\\",
        "\\midrule",
        *filas,
        "\\midrule",
        f"\\multicolumn{{2}}{{c}}{{Total}} & {int(t.registros)} & {int(t.ok_txt)} & {total_cap} \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "",
    ])


def resumir(v: pd.DataFrame) -> str:
    lineas = ["VERIFICACIÓN DEL CONJUNTO CONSOLIDADO", ""]
    lineas.append(f"Registros: {len(v)}")
    lineas.append(f"Coinciden con Datos Lifimax.txt: {int(v['ok_txt'].sum())} de {len(v)}")
    con_cap = v[v["tiene_captura"]]
    lineas.append(f"Con captura de speedtest: {len(con_cap)} de {len(v)}")
    lineas.append(f"Coinciden con su captura: {int(con_cap['ok_captura'].sum())} de {len(con_cap)}")
    falla_captura = v["tiene_captura"] & ~v["ok_captura"].fillna(True)
    discrepancias = v[~v["ok_txt"] | falla_captura]
    lineas += ["", f"Discrepancias: {len(discrepancias)}"]
    for _, r in discrepancias.iterrows():
        lineas.append(
            f"  {r['registro']}: planilla sub={r['subida_mbps']} baj={r['bajada_mbps']} "
            f"lat={r['latencia_ms']} | txt sub={r['subida_txt']} baj={r['bajada_txt']} "
            f"lat={r['latencia_txt']} | captura sub={r['subida_captura']} baj={r['bajada_captura']}"
        )
    sin_cap = v[~v["tiene_captura"]].groupby(["altura_cm", "usuarios"]).size()
    lineas += ["", "Registros sin captura de speedtest en el repositorio (altura, usuarios):"]
    lineas += [f"  {h} cm, {u} PC: {n}" for (h, u), n in sin_cap.items()]
    return "\n".join(lineas) + "\n"


if __name__ == "__main__":
    verificar()
