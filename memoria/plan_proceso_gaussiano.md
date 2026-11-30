# Plan: proceso gaussiano como cuarta estrategia

Preparado el 2026-11-30 para ejecutarlo el 2026-12-01 en la mañana. Objetivo: cumplir el criterio M de la rúbrica de memoria UDP ("comparar con otros métodos del estado del arte") sin cambiar los resultados que ya existen. Tiempo estimado: 2 a 3 horas (hasta 4 si el GP supera al bosque y hay que reescribir la discusión).

## Decisión

Se agrega un regresor de proceso gaussiano (GP, equivalente al kriging) como cuarta estrategia, junto a la línea base, el bosque aleatorio y el perceptrón. Se descartó TabPFN porque no se encontró ninguna aplicación en redes inalámbricas que lo respalde y porque agrega PyTorch. SVR y k-NN se descartaron por ser menos actuales o rendir mal al extrapolar.

Motivos para elegir el GP:

- Es el método de referencia para interpolar variables en el espacio y para mapas de radio en interiores. El kriging es un caso de GP.
- Funciona bien con pocos datos y entrega una incertidumbre propia, coherente con los intervalos que reporta la tesis.
- Tiene uso documentado en posicionamiento por luz visible con potencia recibida (el mismo tipo de dato de la tesis) y en predicción de throughput en 5G.
- No se encontró ningún trabajo que use GP para predecir throughput en LiFi o VLC: se puede presentar como aporte.
- Viene en scikit-learn, sin dependencias nuevas.

## Cambios en el código (`src/modelos.py`)

1. Importar `GaussianProcessRegressor` y los kernels `RBF`, `Matern`, `RationalQuadratic`, `WhiteKernel`, `ConstantKernel`.
2. Constante `PROCESO_GAUSSIANO = "proceso gaussiano"` y agregarla a `MODELOS`.
3. `GRILLAS[PROCESO_GAUSSIANO]`: tres kernels, todos con `ConstantKernel * K + WhiteKernel`, con K en {RBF, Matern(nu=1.5), RationalQuadratic}. Escala de longitud por variable (anisotrópica). `normalize_y=True`. Los hiperparámetros del kernel se ajustan por máxima verosimilitud dentro de `fit`, y la grilla solo elige la familia de kernel.
4. `INTERPRETABILIDAD[PROCESO_GAUSSIANO]`: "Media: las escalas de longitud indican cuánto pesa cada variable, y entrega incertidumbre."
5. En `construir`: el GP usa `tubo(..., escalar=True)` y `random_state=semilla`, con `n_restarts_optimizer=2`.
6. Tamaño: el GP exacto crece con n³. Constante `FILAS_GP = 1000`. Si la base tiene más filas (régimen con sintéticos), entrenar con una submuestra aleatoria fija de 1000 filas (semilla de la repetición). Con solo mediciones (hasta 81 filas) se usa todo. El ciclo interno ya limita a 800 filas.
7. Pesos: `GaussianProcessRegressor.fit` no acepta `sample_weight`. En `entrenar`, para el GP no pasar pesos (todos valen 1 fuera del régimen ponderado, y el régimen ponderado solo se usa con `MODELO_SELECCIONADO`, que sigue siendo el bosque).
8. Clasificación: no usar `GaussianProcessClassifier` (no acepta pesos de clase y es lento). La probabilidad de superar 50 Mbit/s sale de la predicción del regresor: `p = 1 - Φ((50 - μ) / σ)`, con `μ, σ = predict(X, return_std=True)`. Envolverlo en una pequeña clase con `predict_proba`, para que `predecir_modelo` y `elegir_umbral` funcionen igual que con los demás modelos.
9. Revisar los lugares que recorren `MODELOS` o nombran `PERCEPTRON` (líneas cercanas a 235, 261, 389 a 415, 453 y 512): comparaciones del bosque contra los otros, tabla de H4 e importancia por permutación. Agregar el GP donde corresponda sin alterar las filas existentes.
10. `src/tablas.py` y `src/figuras.py`: tabla y figuras del GP con el mismo formato de 7.3.x (tabla por partición con Sesgo, matriz de confusión, predicho vs medido, curva PR, importancia por permutación).
11. Tests: agregar una prueba corta que entrene el GP con 81 filas y verifique que `predict_proba` queda entre 0 y 1. Correr `pytest`.
12. Correr `run_all.py` en segundo plano (hoy tarda unos 10 minutos y el GP agrega cómputo). Si se vuelve demasiado lento, bajar `FILAS_GP` a 500 o dejar dos kernels, y declararlo en la metodología.

Criterio de aceptación: los números del bosque, el perceptrón y la línea base no cambian (comparar las tablas antes y después).

## Cambios en la tesis (`overleaf-tesis/tesislifimax.tex`)

- Capítulo 2: subsección breve de regresión con procesos gaussianos (media y covarianza, kernel, predicción con varianza, relación con el kriging, costo n³).
- Capítulo 3: trabajos que usan GP en posicionamiento por luz visible y en throughput, y el vacío en LiFi. Agregar una fila a la Tabla 3.1 si corresponde.
- Metodología (Secciones 7.1 y 7.2): cuatro estrategias en vez de tres, la grilla de kernels, la submuestra de 1000 sintéticos y la probabilidad de clase a partir de μ y σ.
- Sección 7.3: nueva subsección "Proceso gaussiano", con tablas, figuras, párrafo de interpretación con sesgo y `\FloatBarrier` al final.
- Secciones 7.4 a 7.7 y Capítulo 8 (discusión): comparar el GP con el bosque, en especial al retener 145 cm (extrapolación) y con o sin sintéticos.
- Capítulo 9 (hipótesis H1 y H4) y Capítulo 10 (conclusiones y logro del objetivo 6, "al menos tres estrategias"): actualizar si cambia el modelo más estable.
- Resumen y abstract: mencionar las cuatro estrategias.
- Anexo B: actualizar el hash de la versión del repositorio.
- Revisar que no quede ningún punto y coma en la redacción, salvo en [a; b].
- Compilar con pdflatex dos veces y bibtex. Verificar 0 Overfull, 0 LaTeX Warning, 0 "??" y ninguna página del cuerpo con menos de 14 líneas.

## Agregados aprobados el 2026-11-30

1. Justificación de cada modelo en la Sección 7.2 (criterio "Diseño metodológico", que en el nivel 4 pide explicar y detallar la selección). Hoy la sección solo dice "Cuál de ellas generaliza mejor es parte de lo que la comparación determina" (tesislifimax.tex, cerca de la línea 1519). Agregar un párrafo, con una o dos frases y su cita por modelo:
   - Línea base lineal y logística: referencia más simple e interpretable, sin hiperparámetros. La H4 la necesita y muestra que la relación no es lineal.
   - Bosque aleatorio: modelo no lineal de referencia en datos tabulares, capta la saturación sin suponer su forma, no requiere escalar, se sobreajusta poco y mide la importancia de cada variable. Respaldado en trabajos de LiFi y VLC.
   - Perceptrón multicapa pequeño y regularizado: representa a las redes neuronales con el tamaño que admiten pocos datos reales. Contrasta árboles frente a funciones continuas (segunda parte de H4).
   - Proceso gaussiano: método de kernel de referencia en mapas de radio y posicionamiento por luz visible, adecuado con pocos datos y con incertidumbre propia. Completa tres familias (árboles, redes y kernels) más la referencia lineal.
   - Hill directo y mediana: referencias sin aprendizaje, la cota física con posición conocida y el piso sin entradas.
2. Tabla de comparación con la literatura en el Capítulo 8 (discusión), para la lectura del criterio "Validación" que pide comparar con otros métodos del estado del arte. Incluir de 4 a 6 trabajos publicados, con tecnología, método, cantidad de datos, métrica y error reportado, junto a los resultados de la tesis (MAE de 6,8 a 11,5 Mbit/s en la partición principal). Aclarar en el texto que los números no son directamente comparables porque cambian el montaje, la métrica y la variable predicha. Usar solo trabajos con metadatos verificados. Tiempo estimado: 20 a 30 minutos.

## Referencias a verificar antes de citar

Confirmar autores, año, revista y DOI en Crossref o en la fuente antes de agregarlas al .bib:

- Entrenamiento eficiente de GP para posicionamiento por luz visible, Sensors 2024: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11679103/
- GP frente a MLP en posicionamiento por RSS con luz visible en entornos industriales (KU Leuven): https://lirias.kuleuven.be/3647941
- GP con kernel cuadrático racional para throughput en 5G industrial, arXiv 2026: https://arxiv.org/pdf/2603.08865
- GP escalable para predicción de tráfico inalámbrico, arXiv 2019: https://arxiv.org/pdf/1902.04763
- Kriging como GP en huellas de RSS: https://eprints.whiterose.ac.uk/131527/1/GP_for%20FSS_Fingerprinting_Fusion_2018.pdf
- Revisión de modelos GP para mapas de radio, Sensors 2015: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4610506/
- Bosque aleatorio para el sesgo DC en LiFi DCO-OFDM, PLOS ONE 2025 (respaldo del bosque, criterio B): https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12599948/
- Bosque frente a SVM en posicionamiento VLC: https://squ.elsevierpure.com/ar/publications/vlc-indoor-positioning-using-rfr-and-svm-reduced-features-machine
- TabPFN, Nature 2025 (solo para justificar por qué no se usó, si se menciona): https://pubmed.ncbi.nlm.nih.gov/39780007/

## Riesgo esperado

Al retener 145 cm, el GP con solo mediciones tiende a volver a la media de entrenamiento y puede subestimar la tasa. Con sintéticos tiene ejemplos a 145 cm generados por el modelo físico, así que debería mejorar. Ambos resultados se reportan tal cual: si mejora con sintéticos, refuerza el aporte de la parte física (H2 y H4).

## Al terminar

Mostrar los resultados al usuario antes de subir. Commit y push solo con su OK, en los dos repositorios (`Mono510/tesis-lifimax` y `Mono510/tesis-overleaf`).
