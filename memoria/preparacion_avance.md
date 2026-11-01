# Preparación del avance frente a la rúbrica

La rúbrica la completa y firma el profesor guía. Este archivo no la llena: muestra dónde responde el documento a cada criterio, cuánta confianza hay y qué falta.

Regla de la rúbrica: cumplir los 4 criterios de la lista de cotejo y tener nivel bueno o excelente en los 4 de la rúbrica.

## Lista de cotejo

| Criterio | Dónde está | Estado | Falta |
|---|---|---|---|
| Introducción, problema, objetivos e hipótesis completos | Secciones 1 y 2 | Listo en borrador | Confirmar título y objetivos vigentes |
| Estado del arte completo, exhaustivo, actualizado e integrado | Secciones 3 y 4 | Sólido, no exhaustivo | Leer los trabajos completos; se revisaron títulos y resúmenes |
| Referencias suficientes | 39 referencias, 25 nuevas verificadas en Crossref y OpenAlex | Listo | Revisar que cada cita diga lo que quieres |
| Template LaTeX UDP, ortografía y redacción | `avance.tex`, basado en una plantilla pública | **En riesgo** | Pasar al template oficial y agregar el logo |

## Rúbrica

| Criterio | Dónde está | Nivel que sostiene el documento | Por qué |
|---|---|---|---|
| Diseño | Sección 5 | Bueno | Completo, con arquitectura y decisiones justificadas. Para excelente hay que defender lo innovador: tope de saturación y costo asimétrico de la posición |
| Implementación y escenarios de prueba | Sección 6 | Bueno a excelente | Código reproducible, 7 escenarios de prueba y tests automáticos |
| Avance según Gantt | Sección 8 | Bueno a excelente | Técnica completa hasta la semana 14, con reporte en la semana 13 |
| Manejo del tema | Lo evalúa el profesor contigo | Depende de ti | Usa las preguntas de abajo |

## Antes de entregar

1. **Template:** cambia `avance.tex` al template oficial si es distinto, y agrega `img/udp_logo.png`. Sin ese archivo el documento compila, pero sale sin logo.
2. **Marca amarilla de la Sección 6.2:** define si el throughput se midió con iperf3 o Speedtest. Las 18 capturas son de Speedtest y el anteproyecto dice iperf3.
3. **Título y objetivos:** el documento usa los del anteproyecto, porque son los únicos con texto completo. El README del repo usa otro título, con 8 objetivos. Si el vigente es ese, cámbialo en `\titulo` y en la Sección 2.4.
4. **Cambio de modelo:** avisa al profesor que el simulador agrega un tope que la fórmula (3) no tiene.
5. **Bajada:** el anteproyecto dice que la subida tiene la mayor brecha, pero ninguna medición llega a los 100 Mbit/s de bajada. El documento ya apoya la selección en otros criterios.
6. **Subida de E y H a 72 cm:** la Sección 6.2 declara en una frase que notebook y capturas difieren. Decide si la mantienes; si la quitas, prepara la respuesta por si te lo preguntan.
7. **Carta Gantt:** revisa que la tabla refleje lo acordado con el profesor y si las fechas reales coinciden.
8. **Lectura final:** lee todo el documento en voz alta. Es un borrador generado con ayuda: debe quedar con tus palabras y debes poder defender cada frase.

## Preguntas probables

**¿Por qué datos sintéticos?** Con 81 mediciones irrepetibles no se puede entrenar un modelo que generalice. El simulador calibrado amplía la muestra respetando la física, y todo se evalúa contra mediciones reales.

**¿Los datos sintéticos no son inventados?** Son observaciones simuladas y están rotuladas así. Nunca se usan como evidencia: solo para entrenar. La evaluación es siempre sobre mediciones.

**¿Por qué cambiaste la fórmula (3)?** Porque crece sin límite. Cerca del emisor predice más de 100 Mbit/s cuando lo medido llega a 72. Con tope, el R² en alturas retenidas pasa de negativo a 0,81.

**¿Por qué tus cifras son menores que las del anteproyecto?** Las preliminares del simulador estaban en escala logarítmica y solo con un usuario. Las de transferencia usaban un simulador que ya había visto las mediciones evaluadas. Ahora se recalibra sin la altura evaluada.

**¿Qué significa R² de 0,71 y AUC de 0,97?** R² es la fracción de la variación de la tasa que el modelo explica. AUC es la probabilidad de ordenar bien un caso que cumple frente a uno que no.

**¿Por qué AUC-PR además de AUC?** Solo 14 % de los casos cumple. Con desbalance, AUC puede verse optimista.

**¿Por qué el bosque y no la red?** El intervalo de la diferencia incluye el cero: no se puede decir que sea mejor. Se elige por interpretabilidad y mejor F1, con desempeño equivalente.

**¿Cuál es el resultado principal?** El costo de no conocer la posición es asimétrico: la decisión de si cumple 50 Mbit/s se conserva (AUC de 0,95), pero la estimación de la tasa cae (R² de 0,71 a 0,48).

**¿Por qué falla el modelo sin posición a 145 cm?** A esa altura la tasa cae abruptamente con pocos centímetros, y la iluminancia y la latencia no capturan bien esa caída.

**¿Por qué la latencia no se predice bien?** Depende sobre todo de la contención de acceso al medio, no de la geometría.

**¿Qué limita el trabajo?** Solo 11 casos positivos, sin réplicas, un simulador radialmente simétrico y una sola sala.

**¿Qué falta?** Mapas de conformidad frente a IMT-2020, la extensión de adaptación y multiusuario, y el documento final.
