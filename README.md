# tesis-lifimax

Código reproducible de la memoria de título *Predicción del throughput de subida
en LiFi de interiores mediante modelado híbrido físico-empírico y aprendizaje
automático* (Benjamín Salinas Santana, Escuela de Informática y
Telecomunicaciones, UDP. Profesor guía Pablo Palacios Játiva).

## Reproducir

```bash
pip install -r requirements.txt
python run_all.py
python -m pytest
```

`run_all.py` regenera todo `data/processed`, `results`, `memoria/tablas` y
`memoria/figuras` a partir de `data/raw`, que no se modifica nunca. Requiere
Python 3.12 y las versiones fijadas en `requirements.txt`, y tarda unos
10 minutos en un portátil de 8 núcleos. Las pruebas tardan unos 3 minutos y
reescriben `data/processed` con los mismos valores.

## Determinismo

La semilla es 2026 (`src/rutas.py`). Con las versiones fijadas, cada ejecución
produce las mismas tablas, figuras y datos, salvo `memoria/tablas/costo.tex`,
que mide tiempos de cómputo. Los PDF de las figuras se guardan sin fecha de
creación, de modo que tampoco cambian entre ejecuciones.

## Sincronizar con la memoria

El texto vive en el repositorio de Overleaf (`Mono510/tesis-overleaf`). Después
de `run_all.py`, copiar `memoria/tablas/*.tex` a `tablas/` y
`memoria/figuras/*.pdf` a `figuras/` de ese repositorio, y compilar.

## Otros archivos

- `memoria/auditoria_protocolo.md`: auditoría del protocolo de validación que
  pidió el profesor guía, con los cambios aplicados.
- `results/verificacion_*`: contraste de los 81 registros con las matrices de la
  campaña y de 18 de ellos con sus capturas.
- `data/raw/capturas`: capturas originales. En la carpeta de ping a 0 cm hay dos
  archivos con el nombre «inferior derecha» y ninguno «inferior izquierda»; es un
  error de nombre que no afecta al análisis.

## Estructura

| Carpeta | Contenido |
|---|---|
| `data/raw` | Planilla organizada, `Datos Lifimax.txt` y capturas originales de la campaña |
| `data/processed` | Conjunto consolidado (`lifimax_v1.csv`), base de análisis (`lifimax_v2.csv`) y datos sintéticos (`lifimax_sintetico_v1.csv`) |
| `src` | Un módulo por fase del trabajo |
| `results` | Tablas y reportes. El Excel de entrega está en `results/sintetico` |
| `memoria` | Tablas y figuras generadas para la memoria, y preparación del avance. El texto vive en Overleaf |
| `tests` | Pruebas de integridad |

## Fases y objetivos

| Fase | Módulo | Objetivo | Estado |
|---|---|---|---|
| 1 | `consolidar.py`, `verificar.py` | O1, conjunto trazable y verificado | Hecho |
| 2 | `geometria.py`, `caracterizacion.py` | O2, caracterización espacial y equidad | Hecho |
| 3 | `modelo_fisico.py` | O3 y O4, modelo físico-empírico y validación | Hecho |
| 4 | `sintetico.py`, `exportar.py` | O5, datos sintéticos y transferencia | Hecho |
| 5 | `modelos.py` | O6 y O7, aprendizaje automático y penalización sin coordenadas | Hecho |
| 6 | `mapas.py` | O8, mapas frente a IMT-2020 | Hecho |

## Datos

81 mediciones del sistema LiFiMAX (Oledcomm) en una malla de 3x3 puntos
separados 75 cm, bajo un emisor a 230 cm del piso, con receptor a 0, 72 y
145 cm y con uno o dos usuarios. La unidad experimental es la combinación de
punto, altura y carga, y las particiones agrupan por punto y altura,
porque la iluminancia se midió una vez por punto y altura.

`lifimax_v2.csv` agrega descriptores geométricos a `lifimax_v1.csv` y conserva
los valores de la planilla.

`lifimax_sintetico_v1.csv` contiene 4.000 observaciones simuladas, no mediciones,
generadas con el modelo calibrado en 0 y 72 cm y semilla fija. Su columna `origen`
lo indica.
