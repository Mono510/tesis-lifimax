# Preparación del avance frente a la rúbrica

La rúbrica la completa y firma el profesor guía. Este archivo no la llena: muestra dónde responde la memoria a cada criterio, cuánta confianza hay y qué falta.

Regla de la rúbrica: cumplir los 4 criterios de la lista de cotejo y tener nivel bueno o excelente en los 4 de la rúbrica.

El documento del avance es la memoria, en el template oficial. La versión integrada está en `Tesis/overleaf-tesis/` y en `Tesis/tesis_para_overleaf.zip`.

## Lista de cotejo

| Criterio | Dónde está | Estado | Falta |
|---|---|---|---|
| Introducción, problema, objetivos e hipótesis completos | Capítulo 1, Sección 1.4 | Listo | Nada |
| Estado del arte completo, exhaustivo, actualizado e integrado | Capítulo 3 | Sólido | Leer los trabajos completos; se revisaron títulos y resúmenes |
| Referencias suficientes | 38 citadas | Listo | Revisar que cada cita diga lo que quieres |
| Template LaTeX UDP, ortografía y redacción | `udpthesis.cls` | Listo en formato | Leer el documento completo en voz alta |

## Rúbrica

| Criterio | Dónde está | Nivel que se sostiene | Por qué |
|---|---|---|---|
| Diseño | Capítulos 4 a 7 | Bueno | Completo y justificado. Lo novedoso es el techo efectivo y la penalización asimétrica |
| Implementación y escenarios de prueba | Capítulos 5 a 7, Anexo B | Bueno a excelente | Cuatro particiones de generalización, validación anidada y código reproducible |
| Avance según Gantt | Anexo C | Bueno a excelente | Técnica completa hasta la semana 14, con reporte en la semana 13 |
| Manejo del tema | Lo evalúa el profesor contigo | Depende de ti | Usa las preguntas de abajo |

## Cambios hechos a tu texto existente

Puedes verlos con `git diff` en `overleaf-tesis`, y tu original quedó en el primer commit.

1. **Sección 1.2:** ya no dice que la subida es la variable más lejos de su referencia, porque ninguna bajada llega a 100 Mbit/s.
2. **Sección 3.1:** Jain de subida pasa de 0,586 a 0,585, y la introducción del capítulo menciona las secciones nuevas.
3. **Sección 5.1:** el campo de visión queda como descriptor, porque fuera de él se midieron unos 2,4 Mbit/s.
4. **Sección 5.3:** techo libre y factor de reparto en la ecuación, en vez de Smáx fijo en 150 Mbit/s.
5. **Secciones 7.1 y 7.2:** agregué los regímenes de entrenamiento, los intervalos y la grilla de hiperparámetros.
6. **Anexo B:** menciona `lifimax_v2.csv`.
7. **Preámbulo y bibliografía:** activé la lista de figuras, agregué `\graphicspath` y cambié el mes de 802.11bb a noviembre.

La Sección 3.1 mantiene los 66 Mbit/s y el Pearson de −0,74 porque citan lo publicado en LATINCOM. El Capítulo 4 usa los de la planilla: 64,5 y −0,72. Prepárate para explicar esa diferencia.

## Pendientes

**Antes de entregar**

- Subir el proyecto a Overleaf.
- Confirmar la herramienta de medición. Tu comentario en la Sección 4.2 dice que el paper describe iperf3 UDP y que las capturas son de Speedtest.
- Indicar el instrumento con que se midió la iluminancia, como pide tu comentario en la misma sección.
- Avisar a tu profesor del cambio en Smáx.

**Para el documento final**

- Mapas del Capítulo 8 y Conclusiones del Capítulo 10.
- Resumen, abstract y ficha técnica del Anexo A.
- Contrastar la captura de H y los registros de 145 cm y de dos usuarios.
- Retirar el Anexo C.

## Preguntas probables

**¿Por qué datos sintéticos?** Con 81 mediciones no se puede entrenar un modelo que generalice. El modelo calibrado amplía la muestra de forma controlada, y toda evaluación se hace sobre mediciones.

**¿Los sintéticos son evidencia?** No. Son aumentación basada en modelo: agregan la forma del modelo, no información física. Por eso ayudan al extrapolar y no al interpolar.

**¿Por qué cambiaste Smáx?** Con 150 Mbit/s el R² a 145 cm es de −0,89. Con techo libre sube a 0,69. Los 150 son del enlace aislado, y la prueba cruza un servidor externo sobre un medio semidúplex.

**¿Por qué el techo tiene un intervalo tan ancho?** Porque se calibra sin 145 cm, y ninguna medición de 0 o 72 cm está lo bastante cerca del emisor para fijarlo.

**¿Por qué 50 Mbit/s no es un criterio de cumplimiento?** Porque es el percentil 5 de una distribución sobre muchos usuarios en otro entorno. Se usa como valor de comparación.

**¿Cuál es el resultado principal?** La penalización es asimétrica. Sin coordenadas el error sube entre 1,4 y 2,6 Mbit/s, pero la clasificación respecto de la referencia no se degrada de forma detectable.

**¿Por qué el bosque y no la logística?** En clasificación ninguna diferencia se establece, pero en regresión el bosque reduce el error en las cuatro particiones. Se elige un modelo para ambas tareas.

**¿Por qué no el perceptrón?** No supera al bosque en ninguna partición, y el bosque lo supera en tres de ocho casos. Además, el bosque es más interpretable y estable.

**¿Por qué intervalos tan amplios en clasificación?** Hay solo 11 casos sobre 50 Mbit/s. Por eso una diferencia se da por establecida solo si su intervalo excluye el cero.

**¿Qué limita el trabajo?** Pocos casos positivos, sin réplicas, un modelo radial, una sola sala y receptores fijos.

**¿Qué falta?** Los mapas de cobertura, cerrar la verificación de capturas y el documento final.
