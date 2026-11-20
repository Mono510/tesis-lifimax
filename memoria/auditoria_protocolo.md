# Auditoría del protocolo de validación

Fecha: 2026-11-18. Responde a las observaciones críticas del profesor guía sobre fuga de información (§6.2, §6.4, §7.1 y Tablas 7.7 a 7.16 del documento enviado). Revisa el código de `src/modelos.py`, `src/sintetico.py` y `src/modelo_fisico.py` en el commit `0836923`, y mide con ejecuciones el efecto de cada punto dudoso. Los guiones de esas ejecuciones no forman parte del repositorio.

## Respuesta corta

No hay fuga de etiquetas. Ninguna medición retenida entra en la calibración del generador, en sus residuos, en sus límites, en la elección de hiperparámetros ni en el escalado.

Sí hay cuatro usos de información que deben declararse o corregirse:

1. Los pesos de importancia usan la geometría de las 81 mediciones, incluida la del pliegue retenido. No usan sus tasas, pero es un supuesto transductivo.
2. La forma Hill y el bosque aleatorio se eligieron mirando resultados de evaluación. Esas elecciones son exploratorias y no un test independiente.
3. En la partición por unidad, registros del mismo punto y altura con distinta carga quedan a ambos lados del corte, y comparten iluminancia y geometría.
4. Las tablas del Capítulo 7 mezclan dos estimadores. Explica las diferencias que encontró el profesor y debe unificarse.

## Qué usa cada paso de un pliegue externo

El orden es el de `evaluar_pliegue` en `src/modelos.py`. «Entrenamiento» son las mediciones que quedan dentro del pliegue y «prueba» las retenidas.

| Paso | Datos que usa | Veredicto |
|---|---|---|
| 1. División externa | Unidad: 5 pliegues estratificados por clase y agrupados por unidad. Altura: 3. Posición: 9. Anillo: 3 | Correcto. La estratificación usa la clase, como es habitual |
| 2. Ajuste de las medias del generador (Hill de subida y bajada, iluminancia, latencia) | Solo entrenamiento (`calibrar(tr)`) | Correcto |
| 3. Residuos y su correlación | Dejando fuera cada unidad, dentro del entrenamiento | Correcto |
| 4. Límites del generador | Máximo de cada variable en el entrenamiento. El piso de subida y bajada es una constante, 1,0 Mbit/s | Correcto, salvo que la constante se fijó viendo todas las mediciones (la mínima es 1,15 Mbit/s, a 145 cm). Efecto despreciable; declararlo |
| 5. Posiciones sintéticas | Uniformes en 150 × 150 × 145 cm, dos tercios con dos usuarios, semilla por pliegue y repetición | Correcto |
| 6. Pesos de importancia | Radio y altura de las 81 mediciones, incluidas las retenidas. No usa tasas | Supuesto transductivo. Ver sección A |
| 7. Hiperparámetros, régimen sintético | 3 pliegues aleatorios sobre 800 filas sintéticas ponderadas, elegidos en la primera repetición y reutilizados | No ve mediciones. Pero el criterio es el error sobre sintéticos, no sobre mediciones. Declararlo |
| 8. Hiperparámetros, régimen de mediciones | 3 pliegues agrupados por unidad dentro del entrenamiento | Correcto |
| 9. Escalado | Dentro del `Pipeline`, ajustado solo con el conjunto de entrenamiento | Correcto |
| 10. Umbral de clasificación | Fijo en 0,5 | No usa la prueba, pero tampoco se elige en validación interna. El profesor lo pide |
| 11. Evaluación | Una vez, sobre las mediciones retenidas | Correcto |

Además, dos elecciones se hicieron después de mirar resultados de evaluación:

- **Hill frente a ley de potencia.** Se eligió con la retención de las tres alturas (Tabla 5.2). Es evidencia descriptiva fuerte, pero no un test independiente de selección de forma. Debe presentarse como selección exploratoria.
- **Bosque aleatorio como modelo seleccionado.** Se eligió viendo las cuatro particiones externas. Su desempeño reportado es, por eso, algo optimista frente a un modelo elegido en el ciclo interno.

La importancia por permutación (Tabla 7.13) usa hiperparámetros fijos (hoja mínima de 1,25 %), tres repeticiones y los mismos pesos transductivos. Debe decirse en el texto.

## Casos positivos por pliegue

Las métricas se calculan juntando las predicciones de todos los pliegues de un esquema, así que un pliegue sin positivos no deja métricas indefinidas. Pero condiciona la lectura:

| Esquema | Positivos (≥ 50 Mbit/s) en cada pliegue de prueba |
|---|---|
| Unidad | 2, 2, 2, 2 y 3 |
| Altura | 0 cm: 4. 72 cm: 6. 145 cm: 1 |
| Posición | E: 7. H: 2. B y F: 1. A, C, D, G e I: 0 |
| Anillo | Centro: 7. Borde: 4. Esquina: 0 |

Al retener E o el centro, el entrenamiento queda con solo 4 positivos. Retener 72 cm o el borde es interpolación; retener 0 cm, 145 cm, el centro o la esquina es extrapolación. Retener una posición distinta de E queda dentro de la envolvente geométrica.

## A. Pesos de importancia

`pesos_importancia(sint, reales)` estima con un clasificador de dominio cuánto se parece cada fila sintética a la geometría de las 81 mediciones. Usa solo radio y altura, nunca tasas. Pero en cada pliegue incluye la geometría retenida: al retener 145 cm, los pesos favorecen las filas sintéticas cercanas a 145 cm. Es un supuesto transductivo, y el profesor tiene razón en que esa geometría de diseño no equivale a conocer las coordenadas del terminal.

Para medir su efecto, se repitió el régimen sintético del bosque con pesos que solo miran la geometría del entrenamiento. Cifras con la predicción promedio de cinco sorteos; intervalos al 95 % por remuestreo de unidades:

| Partición | Configuración | MAE con las 81 | MAE solo entrenamiento | Diferencia [IC 95 %] |
|---|---|---|---|---|
| Altura | Sin coordenadas | 10,1 | 13,5 | +3,4 [2,2; 4,6] |
| Altura | Referencia | 7,5 | 11,3 | +3,8 [2,3; 5,5] |
| Anillo | Sin coordenadas | 9,3 | 11,6 | +2,2 [1,3; 3,3] |
| Anillo | Referencia | 7,3 | 8,2 | +0,9 [−0,9; 2,6] |
| Posición | Sin coordenadas | 9,2 | 9,8 | +0,6 [−0,3; 1,6] |
| Posición | Referencia | 7,8 | 7,9 | +0,0 [−1,5; 1,2] |

Pesar hacia la geometría del entrenamiento empeora mucho la extrapolación en altura, porque resta peso justo a las filas sintéticas de la altura que no se midió. Con esos pesos, el error en retención de altura con referencia (11,3) queda al nivel de entrenar solo con mediciones (Tabla 7.15), y la ventaja de los sintéticos desaparece.

La alternativa no transductiva correcta no es esa, sino no ponderar: tomar como dominio objetivo el volumen uniforme del recinto, que no depende de ningún pliegue. La Tabla 7.16 ya la mide en retención de altura, y la diferencia es pequeña: −0,9 [−2,1; 0,3] Mbit/s sin coordenadas y −0,4 [−0,8; −0,1] con referencia.

**Conclusión.** La ventaja de los sintéticos al extrapolar en altura viene de que el generador cubre la altura no medida, no de los pesos. Los pesos transductivos agregan como mucho 0,9 Mbit/s.

**Corrección propuesta.** Usar los sintéticos sin ponderar como régimen principal, que es no transductivo, y dejar la ponderación como variante declarada. Hay que medir la diferencia también en las particiones de anillo y posición, que hoy no se evalúan sin ponderar.

Los tamaños muestrales efectivos por pliegue van de 447 a 691 filas de 4.000 con las 81 mediciones, y bajan hasta 59 con solo el entrenamiento.

## B. Agrupación por unidad frente a punto-altura

La iluminancia se midió una vez por punto y altura, y la comparten las dos cargas. En los cinco pliegues por unidad, 66 de los 81 registros de prueba tienen en el entrenamiento otro registro del mismo punto y altura, con la misma iluminancia y geometría.

Se repitió la partición con 5 pliegues agrupados por punto-altura (27 grupos), con las mismas semillas, los tres modelos y los dos regímenes. Predicción promedio de cinco sorteos:

| Régimen | Configuración | Modelo | MAE por unidad | MAE por punto-altura |
|---|---|---|---|---|
| Sintéticos | Sin coordenadas | Bosque | 9,3 | 9,8 |
| Sintéticos | Sin coordenadas | Línea base | 13,0 | 13,2 |
| Sintéticos | Sin coordenadas | Perceptrón | 9,6 | 9,2 |
| Sintéticos | Referencia | Bosque | 7,8 | 7,5 |
| Sintéticos | Referencia | Línea base | 10,2 | 10,3 |
| Sintéticos | Referencia | Perceptrón | 8,5 | 8,7 |
| Mediciones | Sin coordenadas | Bosque | 8,6 | 8,5 |
| Mediciones | Referencia | Bosque | 6,5 | 6,8 |

Ningún cambio supera 0,5 Mbit/s y no van en una sola dirección: la dependencia existe, pero no infla los resultados de forma detectable.

**Corrección propuesta.** Reemplazar la partición por unidad por la de punto-altura, que es más estricta y cuesta lo mismo. El remuestreo de los intervalos también debe hacerse por punto-altura.

## C. Latencia sintética

El profesor advierte que la latencia sintética se genera desde la subida y podría enseñar al predictor una relación artificial. La correlación de Spearman entre latencia y subida muestra lo contrario: el generador la debilita.

| Conjunto | 1 usuario | 2 usuarios |
|---|---|---|
| Mediciones | −0,88 | −0,80 |
| Sintético del Capítulo 6 | −0,45 | −0,58 |

El predictor no aprende en los sintéticos una relación más fuerte que la medida. Sigue abierta otra pregunta del profesor: si el ping se tomó durante la prueba de velocidad, la latencia es una medición contemporánea y no un predictor previo. Eso depende de cómo se hizo la campaña.

## D. Ponderación y prevalencia

El tamaño muestral efectivo de los 4.000 sintéticos ponderados del Capítulo 6 es ESS = (Σw)²/Σw² = 479. La ponderación concentra el peso en unas 480 filas.

La prevalencia de tasas ≥ 50 Mbit/s queda por debajo de la medida en las dos cargas:

| Carga | Medido | Sintético sin ponderar | Sintético ponderado |
|---|---|---|---|
| 1 usuario | 25,9 % | 57,2 % | 17,5 % |
| 2 usuarios | 7,4 % | 21,0 % | 5,4 % |

## E. Agregación de métricas

Las tablas del Capítulo 7 usan dos estimadores:

- **Media por repetición:** se calcula la métrica en cada uno de los cinco sorteos y se promedia. La usan los valores puntuales de las Tablas 7.1, 7.3, 7.5, 7.7, 7.10 y 7.12.
- **Predicción promedio:** se promedian las predicciones de los cinco sorteos y se calcula una sola métrica. La usan los intervalos de la Tabla 7.7, las matrices de confusión, el desglose de la Tabla 7.14, las figuras por modelo y las diferencias de las Tablas 7.8, 7.11, 7.15 y 7.16.

Esto explica las dos discrepancias que señala el profesor, y ninguna es un error de cálculo:

- La Figura 7.3 da R² = 0,58 y la Tabla 7.7 da 0,44 para el perceptrón con referencia. Promediar predicciones reduce su varianza y sube el R².
- La Tabla 7.8 da ΔMCC = −0,20 entre el bosque y la línea base sin coordenadas, y la Tabla 7.7 da −0,06. Con las matrices de confusión de la predicción promedio, el MCC del bosque es 0,648 y el de la logística 0,849: la diferencia es −0,202.

Hay además tres detalles:

1. En la Tabla 7.7, el MAE puntual es la media por repetición, pero su intervalo viene de la predicción promedio. El punto y su intervalo no corresponden al mismo estimador.
2. Las diferencias reportan la media de las diferencias remuestreadas, no la diferencia puntual.
3. Los intervalos [0,00; 0,00] del MCC (cuatro filas de la Tabla 7.8) aparecen porque los dos modelos clasifican igual cada registro al umbral 0,5, en todos los remuestreos. No es un error, pero hay que explicarlo.

El AUC-PR de los remuestreos usa una implementación propia que, ante puntajes empatados, depende del orden de los registros. Con empates difiere del `average_precision_score` de scikit-learn en 0,04 en promedio. Sin empates coincide. Es average precision, no integración trapezoidal, como pide aclarar el profesor.

**Corrección propuesta.** Un solo estimador para todo: la predicción promedio de los cinco sorteos. Punto, diferencia puntual e intervalo percentil salen de esa misma predicción, y el AUC-PR trata los empates como sklearn.

## Qué cambia en las conclusiones

- **H1 (saturación):** no cambia, salvo que la selección de Hill debe presentarse como exploratoria.
- **H2 (aumentación):** se mantiene donde ya se establecía. Sin ponderar, la ventaja en retención de altura con referencia sigue siendo de unos 4 Mbit/s. Sin coordenadas ya no se establecía con pesos, y sin ellos la ventaja sería menor. Falta medir anillo y posición sin ponderar.
- **H3 (sin coordenadas):** no depende de los pesos, porque las dos configuraciones usan los mismos. Cambia la lectura: no detectar diferencia en AUC-PR no demuestra equivalencia.
- **H4 (no lineales):** no cambia. Con el estimador común habrá que recalcular las diferencias.

## Correcciones propuestas, en orden

1. Un solo estimador, la predicción promedio de cinco sorteos, para puntos, diferencias e intervalos, y AUC-PR con empates como scikit-learn.
2. Partición y remuestreo por punto-altura en vez de por unidad.
3. Sintéticos sin ponderar como régimen principal en las cuatro particiones, con la ponderación como variante.
4. Umbral de clasificación elegido en el ciclo interno, no fijo en 0,5.
5. Nuevas líneas base que pidió el profesor: Hill directo calibrado en el pliegue, mediana y prevalencia.
6. Regenerar las tablas y figuras, y reescribir las cifras del Capítulo 7.

Y en el texto: declarar el supuesto transductivo de los pesos, la selección exploratoria de Hill y del bosque, el criterio de los hiperparámetros sintéticos, el piso de 1,0 Mbit/s y los positivos por pliegue.

## Resultado tras aplicar las correcciones

Las seis correcciones están aplicadas desde el 2026-11-20 en `src/modelos.py`, `src/tablas.py`, `src/exportar.py` y los tests, y el Capítulo 7 de la memoria se reescribió con las cifras nuevas. Lo que cambió respecto de lo anterior:

- **El bosque empeoró en retención de altura**, de 7,7 a 9,2 Mbit/s con referencia. Sin pesos, el ciclo interno elige casi siempre la hoja mínima más grande (2,5 %), porque el error sobre sintéticos uniformes premia suavizar. Es el criterio declarado y no se ajustó mirando la prueba.
- **Hill calibrado en el pliegue supera al bosque** al retener una altura (6,8 frente a 9,2 Mbit/s) y grupos de punto y altura (7,2 frente a 9,1). Pierde cuando se retiene el punto E o el centro, porque se queda sin el punto que fija su techo.
- **Los sintéticos empeoran la interpolación.** Con el régimen sin ponderar y la partición por punto-altura, entrenar con sintéticos sube el error entre 2,2 y 3,4 Mbit/s al retener grupos o posiciones. Siguen ayudando al extrapolar: −7,4 y −6,2 en anillo, y −2,8 en altura con referencia.
- **La ponderación ayuda más de lo estimado en la sección A** fuera de la retención de altura: entre 1,2 y 2,3 Mbit/s al retener grupos o posiciones. Como es transductiva, queda como variante.
- **La penalización sin coordenadas se establece en las cuatro particiones** (1,9 a 2,9 Mbit/s), y en altura el coeficiente de Matthews también baja, en 0,18 [0,04; 0,34].
- **En clasificación la logística detecta más casos** (10 de 11) que el bosque (7) y el perceptrón (8) sin coordenadas, con umbrales elegidos entre 0,45 y 0,65.
