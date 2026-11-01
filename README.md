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
`memoria/figuras` a partir de `data/raw`, que no se modifica nunca.

## Estructura

| Carpeta | Contenido |
|---|---|
| `data/raw` | Planilla organizada, `Datos Lifimax.txt` y capturas originales de la campaña |
| `data/processed` | Conjunto consolidado (`lifimax_v1.csv`), base de análisis (`lifimax_v2.csv`) y datos sintéticos (`lifimax_sintetico_v1.csv`) |
| `src` | Un módulo por fase del trabajo |
| `results` | Tablas y reportes. El Excel de entrega está en `results/sintetico` |
| `memoria` | Documento LaTeX de avance, con sus tablas y figuras generadas |
| `tests` | Pruebas de integridad |

## Fases y objetivos

| Fase | Módulo | Objetivo | Estado |
|---|---|---|---|
| 1 | `consolidar.py`, `verificar.py` | O1, conjunto trazable y verificado | Hecho |
| 2 | `geometria.py`, `caracterizacion.py` | O2, caracterización espacial y equidad | Hecho |
| 3 | `modelo_fisico.py` | O3 y O4, modelo físico-empírico y validación | Hecho |
| 4 | `sintetico.py`, `exportar.py` | O5, datos sintéticos y transferencia | Hecho |
| 5 | `modelos.py` | O6 y O7, aprendizaje automático y costo sin coordenadas | Hecho |
| 6 | `mapas.py` | O8, mapas frente a IMT-2020 | Pendiente |

## Datos

81 mediciones del sistema LiFiMAX (Oledcomm) en una malla de 3x3 puntos
separados 75 cm, bajo un emisor a 230 cm del piso, con receptor a 0, 72 y
145 cm y con uno o dos usuarios. La unidad experimental es la combinación de
punto, altura y carga.

`lifimax_v2.csv` usa los valores del notebook `Practica1.ipynb` y difiere de
`lifimax_v1.csv` solo en la subida de E y H a 72 cm con un PC.

`lifimax_sintetico_v1.csv` contiene 4.000 observaciones simuladas, no mediciones,
generadas con el simulador calibrado y semilla fija. Su columna `origen` lo indica.
