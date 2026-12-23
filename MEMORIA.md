# Recomendador de vídeos por objetos

Proyecto fin de máster de Deep Learning. Ejecución full-v2, creada el 2026-10-18. Autor: Joaquín Fernández Lobato.

## Resumen del experimento

Se ha construido y ejecutado un recomendador basado en contenido para ciclismo, equitación y remo. Se procesaron 433 clips únicos de UCF101 y 7.693 fotogramas de MobileNet. El bonus Mask R-CNN analizó 3.874 fotogramas y produjo 9.829 instancias detectadas.

El modelo final usa Probabilidades 2 fps con C = 100. Se eligió por validación cruzada agrupada en los 347 vídeos de desarrollo y se ajustó con todos ellos. En el test histórico alcanza 95,35 % de exactitud, por debajo del 98,84 % del modelo histórico elegido con una sola validación. Se mantiene el primero porque la regla de selección no mira el test. El recomendador es Probabilidades 2 fps, con Precision@10 por categoría de 93,84 %.

**Límites de la evaluación.** Se declaran aquí una sola vez y valen para todo el documento. El test histórico ya se inspeccionó en la versión inicial: sus cifras son retrospectivas, aunque ninguna selección utiliza el test. Puede haber relaciones de evento entre particiones, que se estudian con sensibilidades aparte. Precision@10 por categoría mide si los vecinos comparten actividad, no la similitud percibida por personas. La evaluación humana tiene el formulario preparado y cero valoraciones: piloto top-5 de seis consultas por conveniencia, con dos fotogramas estáticos por pareja y métodos ocultos al evaluador, sin doble ciego. El test externo con 69 vídeos nuevos tiene etiquetas confirmadas por el autor, no por un revisor independiente.

La auditoría de datos encontró clips casi idénticos en particiones distintas. ANEXO_ROBUSTEZ.md documenta el hallazgo, cuatro sensibilidades y una partición alternativa que mantiene juntos los eventos relacionados.

## Respuesta al enunciado

Esta tabla localiza las salidas solicitadas. El desarrollo explica cómo se obtienen; los bonus y las auditorías amplían la solución en sus apartados correspondientes.

| Paso del enunciado | Resultado principal | Implementación o evidencia |
| --- | --- | --- |
| Datos | Ciclismo: 132; Equitación: 164; Remo: 137 | manifest.csv |
| Fotogramas | 7.693; 2 fps; 224 x 224; nombres consecutivos | vision.extract_frames |
| CNN y DataFrame | MobileNetV3; frame, class, confidence | ImageClassifier.predict_directory |
| Clasificación de vídeos | Probabilidades 2 fps; F1 test 95,15 % | reports/grouped_cv_v1 |
| Recomendación | 10 vecinos por coseno; P@10 test 93,84 % | inference.recommend |
| Bonus cabeza nueva | 256 recortes; extractor congelado; exactitud test 91,67 % | transfer/head.pt y results.json |
| Bonus multiinstancia | 9.829 instancias; área desde máscaras, no cajas | InstanceSegmenter y objects.csv |

## Problema de negocio y alcance

Una plataforma de actividades al aire libre necesita proponer diez vídeos relacionados con el que consulta una persona, sin usar títulos ni historial. La hipótesis es que los objetos visuales persistentes proporcionan una señal de similitud. La primera versión utiliza las clases de una CNN de imágenes; el bonus incorpora varios objetos, confianza y superficie segmentada por fotograma.

Las tres categorías se escogieron por sus objetos principales distinguibles y por disponer de más de cien clips descargables en una fuente común. El alcance es un catálogo pequeño y cerrado: no se demuestra todavía utilidad en una plataforma real, diversidad de intereses ni satisfacción de usuarios. La etiqueta de categoría se usa para entrenar y evaluar, nunca como entrada del cálculo de similitud.

![Flujo del sistema y separación experimental](runs/full-v2/reports/documentos/assets/figures/pipeline.png)

## Datos y control de calidad

Los clips proceden de UCF101, de las clases Biking (ciclismo), HorseRiding (equitación) y Rowing (remo). Se conserva un manifiesto con URL, SHA256, duración, grupo original, grupo efectivo y partición. De 435 candidatos del inventario se excluyeron 2 copias exactas. Los grupos conectados por esas copias se unieron antes de dividir los datos. Un fotograma o un recorte no cuenta como un vídeo nuevo.

| Categoría | Entrenamiento | Validación | Test | Total |
| --- | --- | --- | --- | --- |
| Ciclismo | 70 | 38 | 24 | 132 |
| Equitación | 96 | 35 | 33 | 164 |
| Remo | 81 | 27 | 29 | 137 |

La división se realiza por grupos dentro de cada categoría, con semilla 42. Aproximadamente 60/20/20 de los grupos se asignan a entrenamiento, validación y test; los recuentos de clips no tienen por qué seguir exactamente esa proporción. El test contiene 15 grupos y 86 clips, por lo que no se tratan todos los clips como observaciones independientes al calcular intervalos.

Las listas oficiales se utilizan para enumerar los archivos. La partición por grupos es propia de este subconjunto de tres categorías; sus métricas no se comparan directamente con las del benchmark completo de 101 acciones.

![Distribución y duración de los vídeos](runs/full-v2/reports/documentos/assets/figures/dataset.png)

## Modelos y preprocesamiento

La elección se apoya en dos trabajos de referencia: MobileNetV3 (Howard y colaboradores, 2019), que busca eficiencia en CPU mediante diseño y búsqueda de arquitectura, y Mask R-CNN (He y colaboradores, 2017), que añade una rama de máscaras por instancia a la detección de objetos. Se ha realizado una comparación acotada de representaciones interpretables, no una revisión exhaustiva del estado del arte actual. Los embeddings visuales y los modelos temporales son alternativas, pero sus dimensiones no describen directamente clases de objetos como solicita esta práctica.

Como alternativas publicadas, CLIP (Radford y colaboradores, 2021) aprende representaciones visuales con supervisión de lenguaje natural y permite formular etiquetas con texto; VideoMAE (Tong y colaboradores, 2022) aprende representaciones temporales mediante reconstrucción enmascarada. Serían líneas de comparación para similitud abierta y movimiento, respectivamente. No se han ejecutado aquí: sus embeddings no tienen directamente una dimensión por clase de objeto y añadirían otro objetivo y coste. Se conserva una solución de objetos explícitos que responde al enunciado, sin atribuirle superioridad sobre esos trabajos. Fuentes primarias: https://arxiv.org/abs/2103.00020 y https://arxiv.org/abs/2203.12602.

MobileNetV3-Large, con pesos ImageNet-1K V2, ofrece una CNN ligera con mil clases y coste compatible con CPU. Se extraen 2 fps, se conservan proporciones mediante bandas y se guardan imágenes 224 x 224. Se aplica el transform oficial de los pesos, incluido su recorte central y normalización. El resultado obligatorio es un DataFrame con frame, class y confidence, ordenado por el número real del archivo. Su contrato verifica esquema exacto, tipos numéricos, ausencia de nulos, etiquetas válidas, confianza finita entre cero y uno y secuencia consecutiva de fotogramas; la misma función se aplica a los CSV guardados y a la demostración real. El modelo clasifica el fotograma completo y no enumera todos los objetos presentes.

Mask R-CNN con backbone ResNet-50-FPN y pesos COCO V1 realiza segmentación de instancias. Analiza 1 fps a 320 x 240, con lado mínimo interno 240 y máximo 320, umbral de confianza 0,5 y umbral de máscara 0,5. Se limitan propuestas y detecciones para que el experimento sea viable en CPU. Es una modificación explícita del tamaño de inferencia habitual, que puede afectar especialmente a objetos pequeños. En los seis métodos históricos se mantienen congeladas ambas redes. La extensión de transfer learning entrena únicamente una cabeza nueva, como se detalla en su sección.

Los JPG guardados conservan la escena completa y la proporción de los objetos gracias al relleno con bandas negras. La entrada de la CNN no es exactamente ese JPG: el transform oficial lo redimensiona a 232 píxeles y recorta el centro a 224, de modo que se pierde alrededor del 1,7 % en cada borde. Recortar directamente el vídeo original perdería mucho más en escenas anchas, como las de remo. El efecto del relleno sobre las métricas no se ha medido.

La segmentación devuelve una fila por instancia, con fotograma, clase, confianza, área fraccional, porcentaje de área y caja. La superficie se calcula con píxeles de la máscara binaria, no con la caja. También se conserva un índice de todos los fotogramas, incluidos los que no contienen detecciones.

## Representaciones y ablación

Se comparan seis representaciones, fijadas antes de evaluar esta versión. Las dimensiones de los vectores representan clases de objetos. Cada vídeo produce un vector de longitud fija, independientemente de su duración.

- Frecuencia: número de fotogramas cuya clase top-1 es j, dividido entre N.
- Confianza: suma de la confianza top-1 asignada a j, dividida entre N.
- Probabilidades: promedio del vector completo de mil probabilidades por fotograma; conserva información que descarta top-1. No equivale a detectar múltiples objetos.
- Confianza a 1 fps: submuestreo de los fotogramas de MobileNet, como control aproximado del cambio de frecuencia del bonus. Los instantes de muestreo no son necesariamente idénticos a los que selecciona FFmpeg directamente a 1 fps.
- Máscaras sin área: suma de confianzas de instancias de cada clase, dividida entre todos los fotogramas. Es una tasa, puede superar uno y no es una probabilidad.
- Máscaras con área: en cada píxel se toma el máximo de confianza de las máscaras de una clase que lo cubren, y se promedia sobre imagen y tiempo. Evita contar dos veces el solapamiento de instancias de la misma clase y queda entre cero y uno.

Las representaciones se normalizan con L2 para la regresión logística y se comparan con similitud coseno para recuperar vecinos. Normalizar por N facilita interpretar la importancia como promedio temporal; la dirección del vector es la que gobierna la similitud coseno. La comparación entre redes también cambia ontología y resolución, de modo que no aísla exclusivamente el efecto de la arquitectura.

Los perfiles de objetos por categoría se conservan en ANEXO_ROBUSTEZ.md y en el cuaderno.

## Diseño experimental y selección

### Comparación histórica con una validación

Cada representación entrena una regresión logística con C en 0,1, 1 y 10, usando exclusivamente entrenamiento. C se selecciona por F1 macro en validación; los empates favorecen menor C. Se elige el clasificador histórico por F1 macro de validación. El recomendador se elige primero por cobertura y después por Precision@10 de validación contra el catálogo de entrenamiento. El orden de métodos prefijado resuelve empates. Se guarda la selección antes de calcular los resultados v2 de test.

El test histórico se evalúa contra entrenamiento más validación. Se excluyen la consulta y su grupo; los vectores nulos no participan en el catálogo. Una consulta sin características no se oculta: cuenta como cero en Precision@10 y reduce la cobertura. Para esa consulta la API explica que faltan objetos, en lugar de inventar recomendaciones.

En clasificación, un vector sin objetos provoca una abstención explícita que cuenta como error en exactitud y F1. No se acepta como acierto una predicción basada únicamente en la clase previa del clasificador. Los JSON de métricas conservan la cobertura y las abstenciones por clase.

| Método | F1 val. | F1 test | P@10 val. | P@10 test | Vectores nulos |
| --- | --- | --- | --- | --- | --- |
| Frecuencia 2 fps | 95,07 % | 96,58 % | 94,30 % | 90,35 % | 0 |
| Confianza 2 fps | 96,90 % | 93,03 % | 94,50 % | 91,40 % | 0 |
| Probabilidades 2 fps | 100,00 % | 98,92 % | 97,10 % | 93,84 % | 0 |
| Confianza 1 fps | 95,99 % | 95,48 % | 93,10 % | 89,42 % | 0 |
| Máscaras sin área 1 fps | 96,12 % | 97,08 % | 94,40 % | 94,19 % | 8 |
| Máscaras con área 1 fps | 95,24 % | 99,42 % | 92,80 % | 95,70 % | 8 |

![Comparación de métodos y generalización](runs/full-v2/reports/documentos/assets/figures/comparison.png)


### Selección final por validación cruzada agrupada

**Por qué.** Con una sola validación, Probabilidades obtiene 100,00 % de F1 con C igual a 0,1, 1 y 10. Esos 100 vídeos no distinguen entre los valores y C = 0,1 salía de una regla de desempate.

**Cómo.** Se usan los 347 vídeos de desarrollo, con 5 pliegues y 3 repeticiones. Las 56 fuentes o eventos relacionados no se reparten entre pliegues. C va de 0,1 a 1.000. Gana el mayor F1 medio; el recomendador se elige por cobertura y P@10 media. La regla está en el código y no recibe datos de test. Se escribió después de un ensayo con C hasta 10, cuyo mejor valor quedaba en el borde, y de conocer el test con los modelos anteriores.

| Representación | Mejor C | F1 medio | Desv. entre pliegues | P@10 medio | Cobertura |
| --- | --- | --- | --- | --- | --- |
| Probabilidades 2 fps | 100,0 | 99,37 % | 1,30 % | 96,54 % | 100,00 % |
| Confianza 2 fps | 10,0 | 96,55 % | 2,57 % | 94,25 % | 100,00 % |
| Frecuencia 2 fps | 10,0 | 96,48 % | 1,91 % | 94,14 % | 100,00 % |
| Confianza 1 fps | 100,0 | 95,98 % | 2,56 % | 93,55 % | 100,00 % |
| Máscaras sin área 1 fps | 1.000,0 | 94,99 % | 3,55 % | 92,36 % | 98,01 % |
| Máscaras con área 1 fps | 1.000,0 | 94,68 % | 3,19 % | 91,41 % | 98,01 % |

**Qué se elige.** Probabilidades 2 fps para clasificar y Probabilidades 2 fps para recomendar. Con esa representación, F1 pasa de 98,30 % con C = 0,1 a 99,37 % con C = 100. La diferencia es menor que la dispersión entre pliegues. El cambio claro está en la pérdida logarítmica, que mide lo ajustadas que son las probabilidades.

| C | F1 medio | Desv. entre pliegues | Pérdida logarítmica |
| --- | --- | --- | --- |
| 0,1 | 98,30 % | 3,03 % | 0,462 |
| 1,0 | 98,69 % | 2,51 % | 0,154 |
| 10,0 | 99,06 % | 2,06 % | 0,061 |
| 100,0 | 99,37 % | 1,30 % | 0,033 |
| 1.000,0 | 99,07 % | 2,03 % | 0,024 |

En la validación cruzada de desarrollo, entre C = 1 y C = 1.000, el F1 medio va de 98,69 % a 99,37 %. Es una zona de rendimiento próximo, no una equivalencia estadística demostrada. La pérdida logarítmica pasa de 0,154 a 0,024. C = 100 es el máximo de F1 según la regla fijada, no un óptimo universal; la pérdida logarítmica no se usa para sustituir esa regla.

**Qué ocurre en el test histórico.** Se puntuó una vez, con el modelo ya guardado. La segunda fila de cada modelo retira los clips cuya fuente está relacionada con desarrollo.

| Modelo | Test histórico | Exactitud | F1 macro | Errores | Pérdida logarítmica |
| --- | --- | --- | --- | --- | --- |
| Final: validación cruzada, 347 vídeos | completo (86) | 95,35 % | 95,15 % | 4 | 0,076 |
| Final: validación cruzada, 347 vídeos | sin fuentes relacionadas (72) | 94,44 % | 94,21 % | 4 | 0,078 |
| Histórico: una validación, 247 vídeos | completo (86) | 98,84 % | 98,92 % | 1 | 0,471 |
| Histórico: una validación, 247 vídeos | sin fuentes relacionadas (72) | 98,61 % | 98,61 % | 1 | 0,457 |

El modelo final comete más errores, aunque obtiene menor pérdida logarítmica. Esto no demuestra por sí solo calibración ni justifica cambiar el criterio de selección. No se cambia C por este resultado: sería elegir con el test. El F1 usado para seleccionar puede ser optimista como estimación de rendimiento, porque el mismo cálculo elige y puntúa. La comprobación anidada siguiente separa ambas funciones.


Una comprobación adicional repite la comparación histórica con los eventos relacionados en una sola partición: Frecuencia 2 fps alcanza 97,83 % de exactitud y Probabilidades 2 fps 96,96 % de P@10 en 92 vídeos. El detalle está en ANEXO_ROBUSTEZ.md.

### Comprobación anidada y diversidad

Se evalúa la selección en cinco pliegues externos sobre 347 clips de desarrollo y 56 componentes conocidas. Cada ajuste repite internamente la receta final: cinco pliegues y tres repeticiones, 2.250 ajustes internos. El test histórico queda fuera.

| Medida en desarrollo | Resultado |
| --- | --- |
| Exactitud anidada | 98,85 % |
| F1 macro anidado | 98,84 % |
| P@10 base / fuentes distintas | 96,46 % / 5,11 |
| P@10 diversificada / fuentes distintas | 93,00 % / 10,00 |

Los errores anidados se concentran por fuente: 4 de 4 en Biking_g08. El límite de un clip por componente aumenta la diversidad y reduce la coincidencia de categoría. Son resultados retrospectivos del procedimiento, no del modelo final en datos nuevos. Protocolo, intervalos exploratorios, estabilidad de C y predicciones están en ANEXO_ROBUSTEZ.md y en el cuaderno.


## Clasificación y generalización

| Partición | Vídeos | Exactitud | F1 macro |
| --- | --- | --- | --- |
| Entrenamiento | 247 | 99,60 % | 99,56 % |
| Validación | 100 | 100,00 % | 100,00 % |
| Test | 86 | 98,84 % | 98,92 % |

La tabla corresponde a la comparación histórica. La referencia que siempre predice la clase mayoritaria de entrenamiento alcanza 38,37 % de exactitud y el modelo histórico 98,84 %. Su diferencia entre entrenamiento y test es de 0,76 puntos porcentuales.

El intervalo exploratorio al 95 % de la exactitud, remuestreando grupos dentro de cada clase, es [96,51 %, 100,00 %] para el histórico y [87,35 %, 100,00 %] para el final. Se solapan. Son 1.000 réplicas y sólo 15 grupos.

![Matriz de confusión del modelo final en el test histórico](runs/full-v2/reports/documentos/assets/figures/confusion.png)


### Test externo con vídeos nuevos

Para medir la generalización sin reutilizar datos ya vistos se descargaron 69 vídeos de Wikimedia Commons con licencia libre: 30 de ciclismo, 20 de equitación y 19 de remo, de 17 a 26 autores por clase. Las reglas de selección, el segmento (10 s desde el segundo 2) y las etiquetas se fijaron en un acta antes de predecir. El modelo final se aplicó una sola vez, sin cambiar nada después.

| Medida | Test externo | Referencia |
| --- | --- | --- |
| Exactitud | 79,71 % [70,42 %; 88,41 %] | Constante elegida en desarrollo (Equitación): 28,99 % |
| F1 macro | 79,76 % | |
| P@10 por categoría (catálogo de 433) | 77,10 % [69,57 %; 84,46 %] | Azar: 32,95 % |
| Por clase | Ciclismo 66,67 % · Equitación 80,00 % · Remo 100,00 % | |
| Avisos de fuera de dominio | 5 de 69 | 0 de 86 en el test histórico |

El 43,48 % del registro es la proporción de la clase más frecuente del test; describe su composición y no es la referencia elegida en desarrollo.

Los intervalos remuestrean autores. La exactitud baja del 95,35 % del test histórico al 79,71 %: es la estimación más baja y la única no retrospectiva. Un protocolo futuro debería elegir, antes de predecir, un tramo donde se vea la actividad. El test se aparta de la propuesta inicial: etiquetó el autor, no un revisor independiente; la actividad no siempre se ve en el segmento; no se registró el evento ni se buscaron casi duplicados. Las fechas del acta son un registro propio. Detalle: reports/external_test_v1_desviaciones.json.


## Recomendaciones y significado de las métricas

Precision@10 automática mide cuántos de los diez vecinos comparten categoría. El recomendador seleccionado obtiene 93,84 %, frente a 33,67 % esperado con selección uniforme en el catálogo válido. La mejora es de 60,17 puntos porcentuales. La cobertura es 100,00 % y se recuperan, de media, 5,66 grupos distintos entre diez resultados.

El intervalo exploratorio por grupos para Precision@10 es [88,14 %, 98,57 %]. Compartir categoría no garantiza similitud fina: diez vídeos cualesquiera de ciclismo podrían puntuar perfectamente para una consulta de ciclismo.

![Distribución de calidad de recuperación](runs/full-v2/reports/documentos/assets/figures/retrieval.png)

> *Imagen omitida: Consulta con mayor P@10 y sus diez vecinos. Contiene fotogramas de UCF101.*

> *Imagen omitida: Consulta con menor P@10 y sus diez vecinos. Contiene fotogramas de UCF101.*

Los dos ejemplos se eligen automáticamente por máximo y mínimo P@10 del recomendador seleccionado; los empates se resuelven por identificador. Son extremos ilustrativos del test histórico, no una muestra representativa ni una nueva selección de modelo. Las imágenes permiten distinguir acierto de categoría y similitud fina.



## Bonus de transfer learning: cabeza de objetos

Se ha entrenado una nueva cabeza lineal de cuatro clases: persona, bicicleta, embarcación y caballo. El conjunto de datos es una selección propia de 256 recortes de COCO 2017 con etiquetas humanas y cajas oficiales; no son fotografías propias ni etiquetas inferidas a partir de la actividad del vídeo. Hay 64 fuentes distintas por objeto: 40/12/12 para entrenamiento, validación y test. Una fuente no aparece en dos clases ni particiones; también se comprueba la ausencia de SHA256 compartidos entre particiones. Se conserva ID de imagen, anotación, caja, URL, licencia individual y hash. Los originales no se redistribuyen. El tamaño previsto se redujo de 80 a 64 imágenes por clase por disponibilidad de embarcaciones antes del entrenamiento; ambos protocolos se conservan.

MobileNetV3-Large ImageNet V2 conserva el extractor convolucional (features) y el promedio espacial (average pooling, 960 dimensiones), en modo de evaluación (eval) y con requires_grad=False, es decir, sin calcular gradientes. Se sustituye su clasificador por Linear(960,4). Las características se calculan una vez; sólo se optimizan los 3.844 parámetros de la cabeza con Adam (lr=0,003, weight_decay=0,0001), 60 épocas, semilla 42 y lote completo. El checkpoint se elige por menor entropía cruzada de validación; no por test. Se archiva la curva completa. Este protocolo se guardó antes de entrenar, pero no es un prerregistro externo.

El SHA256 de todos los parámetros y buffers del extractor coincide antes y después del entrenamiento; la cabeza sí cambió. Se cargó el checkpoint de nuevo y sus probabilidades coincidieron con las del modelo en memoria. El código y los pesos se verifican por hash al cargar.

### Arquitectura y decisiones de entrenamiento

| Etapa | Configuración comprobada |
| --- | --- |
| Entrada | RGB; transform oficial de los pesos; 3×224×224 |
| CNN principal | MobileNetV3 ImageNet V2; 1.000 clases; sólo inferencia |
| Extractor del bonus | extractor (features) + promedio espacial; 960 valores; 2.971.952 parámetros congelados |
| Cabeza del bonus | Linear(960,4); 960×4+4 = 3.844 parámetros entrenables |
| Salida de la cabeza | Cuatro logits para CrossEntropyLoss; softmax sólo al inferir |
| Vídeo | Agregación temporal; clasificador de categoría o diez vecinos por coseno |

![Arquitectura de la CNN principal y la cabeza transferida](runs/full-v2/reports/documentos/assets/figures/architecture_details.png)

En la época elegida (60), la entropía cruzada es 0,01178 en entrenamiento y 0,13674 en validación; las exactitudes son 100,00 % y 95,83 %. Entre las épocas 50 y 60, la pérdida de validación baja 0,00308. El checkpoint guarda la menor pérdida de validación; el bucle no implementa early stopping. Alcanzar la última época del presupuesto no demuestra convergencia. Se usa una cabeza lineal pequeña, Adam con weight_decay=0,0001 y lote completo. No se ensayaron dropout ni aumentación: no se atribuye superioridad a su ausencia. Una comparación con aumentación requeriría vistas nuevas sólo en entrenamiento, validación determinista y selección por validación en una ejecución separada. Se conserva la cabeza de referencia de 60 épocas y su evaluación histórica. El diagnóstico posterior de 240 épocas guarda candidatos separados, sin sustituir esta cabeza ni calcular métricas de prueba para los candidatos.

Los conceptos de congelación, seguimiento y checkpoint del módulo se implementan aquí en PyTorch. La arquitectura y los pesos permiten reconstruir la inferencia; no se guarda el estado de Adam para reanudar exactamente el entrenamiento.

| Partición de objetos | Recortes | Exactitud | F1 macro |
| --- | --- | --- | --- |
| Entrenamiento | 160 | 100,00 % | 100,00 % |
| Validación | 48 | 95,83 % | 95,83 % |
| Test | 48 | 91,67 % | 91,64 % |

La brecha de exactitud entre entrenamiento y test es de 8,33 puntos porcentuales. Un test de 48 recortes es pequeño, así que se añadió una confirmación con 200 recortes nuevos de COCO train2017, 50 por objeto, sin fuentes en común con los anteriores. La selección se fijó antes de descargar, con la misma regla de recorte, y la cabeza no se reentrenó.

| Test de la cabeza | Recortes | Exactitud | IC de Wilson al 95 % | F1 macro |
| --- | --- | --- | --- | --- |
| Original | 48 | 91,67 % | [80,45 %; 96,71 %] | 91,64 % |
| Confirmación | 200 | 92,00 % | [87,40 %; 95,02 %] | 92,11 % |

La exactitud es próxima a la original y el intervalo se estrecha. Por objeto: persona 98,00 %, bicicleta 94,00 %, caballo 92,00 % y barco 84,00 %. Los fallos de barco son sobre todo embarcaciones con tripulantes clasificadas como persona. Mask R-CNN se entrenó con COCO train2017, pero ni MobileNet ni esta cabeza. Reproducción: python scripts/reproducir_estudio.py cabeza.

![Curvas de entrenamiento y selección de la nueva cabeza](runs/full-v2/reports/documentos/assets/figures/transfer_learning.png)

![Confusión de objetos en los recortes de prueba](runs/full-v2/reports/documentos/assets/figures/transfer_confusion.png)

Para comprobar utilidad en la práctica, se procesaron además todos los fotogramas MobileNet de los 433 vídeos con la cabeza guardada. Cada vídeo se representa por el promedio de sus cuatro probabilidades. Una regresión logística adicional usa las mismas particiones y rejilla C; el recomendador usa coseno y excluye grupos. Es una extensión posterior separada: conserva el ganador de los seis métodos históricos y no lo sustituye mirando el test.

| Representación | F1 val. vídeos | F1 test vídeos | P@10 test vídeos |
| --- | --- | --- | --- |
| Cabeza de cuatro objetos | 88,25 % | 94,20 % | 85,47 % |
| Probabilidades ImageNet (histórico) | 100,00 % | 98,92 % | 93,84 % |

El pequeño conjunto centrado en objetos facilita clasificar recortes, pero los fotogramas de vídeo incluyen contexto y varios objetos. Cuatro salidas compiten con softmax y no equivalen a detección multietiqueta. Cambian vocabulario y datos de entrenamiento, por lo que no se aísla el efecto de entrenar la cabeza. El test de recortes es pequeño y no garantiza independencia respecto de los datos de preentrenamiento. No se afirma que este bonus supere al modelo base.

El clasificador de vídeo con cabeza transferida comete 5 errores entre 86 clips de test. Se conservan todas las predicciones y la matriz de confusión en transfer/video_test_predictions.csv y video_errors.json. Los primeros casos por orden de manifiesto, sin selección subjetiva, son:

| Vídeo | Real | Predicción |
| --- | --- | --- |
| v_HorseRiding_g12_c01 | Equitación | Remo |
| v_HorseRiding_g12_c02 | Equitación | Remo |
| v_Rowing_g17_c02 | Remo | Ciclismo |
| v_Rowing_g17_c03 | Remo | Equitación |
| v_Rowing_g17_c06 | Remo | Ciclismo |

Fuentes: tutorial oficial de transfer learning de PyTorch, https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html; dataset y condiciones COCO, https://cocodataset.org/#download y https://cocodataset.org/#termsofuse. Las licencias de las imágenes se conservan individualmente en transfer/dataset.json.




La curva de 60 épocas aún descendía, así que se amplió a 240 con tres penalizaciones de pesos, sólo con entrenamiento y validación. La pérdida de validación baja de 0,137 a 0,126, el F1 del elegido es 95,83 % y la mejor época sigue siendo la última. Se conserva la cabeza de 60 épocas. Detalle en ANEXO_ROBUSTEZ.md.


## Bonus de segmentación y coste

El bonus está implementado y ejecutado sobre todos los vídeos de la ejecución. Se guardan CSV por instancia y fotograma, índices de fotogramas sin objetos, vectores de confianza y de área, y máscaras de ejemplos para auditar el cálculo. Las pruebas comprueban que los solapamientos no duplican área y que los fotogramas vacíos entran en el denominador.

El área es una estimación de la máscara predicha, no una anotación verdadera del objeto. La inspección inicial mostró una bicicleta segmentada parcialmente y detecciones solapadas de esa bicicleta. La unión por clase evita sumar área duplicada, pero no elimina las detecciones falsas ni completa objetos omitidos. Sin anotaciones de máscaras de referencia no se informa IoU ni mAP del dataset propio.

MobileNet sumó 11,66 minutos y Mask R-CNN 37,78 para todo el catálogo. Son sumas medidas en un equipo, dependientes de caché, CPU y disco.

El ejemplo de remo con detecciones se elige por número de instancias entre los vídeos de test ilustrados. Contiene personas y falsos positivos de aves: más instancias no significa mejor segmentación. Se muestra también el caso sin detecciones.

> *Imagen omitida: Máscaras: ciclismo. Contiene fotogramas de UCF101.*

> *Imagen omitida: Máscaras: equitación. Contiene fotogramas de UCF101.*

> *Imagen omitida: Máscaras: remo, caso seleccionado con detecciones. Contiene fotogramas de UCF101.*

> *Imagen omitida: Máscaras: remo, imagen sin detecciones. Contiene fotogramas de UCF101.*

## Errores y límites

El modelo final se equivoca en 4 de 86 vídeos de test. 3 proceden de una misma fuente, Rowing_g09: con 15 grupos de test, una sola grabación mueve varios puntos de exactitud. Las imágenes ayudan a formular hipótesis, sin demostrar dónde atiende la red.

| Vídeo | Real | Predicción |
| --- | --- | --- |
| v_HorseRiding_g01_c02 | Equitación | Remo |
| v_Rowing_g09_c01 | Remo | Ciclismo |
| v_Rowing_g09_c05 | Remo | Ciclismo |
| v_Rowing_g09_c06 | Remo | Ciclismo |

> *Imagen omitida: Errores del modelo final en el test histórico. Contiene fotogramas de UCF101.*

El contexto, los bordes de las grabaciones y la resolución pueden influir en los fallos. El modelo tiene tres categorías cerradas y asigna una de ellas a cualquier vídeo.


### Vídeos ajenos a las tres categorías

La CLI avisa cuando el coseno con el vecino de entrenamiento más próximo queda por debajo del mínimo observado en validación (0,264). Con el umbral ya fijado se descargaron 30 clips de otras tres clases de UCF101, elegidas antes de ver resultados.

| Clase ajena | Avisos | Coseno mediano | Probabilidad máxima mediana |
| --- | --- | --- | --- |
| Kayak | 0 de 10 | 0,713 | 99,32 % |
| Monopatín | 5 de 10 | 0,313 | 59,56 % |
| Tocar la guitarra | 10 de 10 | 0,021 | 43,77 % |

El aviso aparece en 15 de 30 clips ajenos y en 0 de 86 vídeos del test histórico. Detecta escenas sin relación con el catálogo, pero no kayak: comparte agua y embarcación con el remo y el modelo lo clasifica como remo con probabilidades altas. Es un límite del enfoque por objetos. No se ajusta el umbral con estos clips, que son pocos y de la misma base de datos.



### Activaciones y diagnóstico de casos conocidos

Se inspeccionaron tres fotogramas conocidos. Los mapas iniciales y finales ilustran respuestas de la CNN, no una explicación causal ni Grad-CAM. Las entradas, figuras y la lectura de bandas negras y contexto se conservan en ANEXO_ROBUSTEZ.md y en el cuaderno.


## Reproducibilidad y comprobación de entrega

La ejecución full-v2 conserva manifiesto, configuración de visión, hash del extractor, características, selección previa al test, modelos y métricas. Cada modelo verifica el hash de sus características, las etiquetas, dimensiones y manifiesto. Piloto y completo usan carpetas independientes. Hay caché por vídeo con marcadores de finalización para reanudar una interrupción sin mezclar resultados.

El entorno verificado usa Python 3.12 y versiones fijadas en requirements-lock.txt. setup.ps1 instala ese lock y no lo sobrescribe al actualizar dependencias. La CLI expone classify y recommend para identificadores o archivos. Los modelos cargados deben proceder de esta entrega, pues joblib no es un formato seguro para archivos de origen desconocido.

El repositorio incluye código, cuaderno ejecutado, documentos, modelos pequeños y métricas; excluye entorno virtual, vídeos originales, fotogramas y pesos descargables.

**Reproducción.** El cuaderno conserva las salidas guardadas de la entrega, salvo las imágenes con fotogramas de vídeo. Para reejecutarlo completo hacen falta los vídeos originales, FFmpeg y los pesos oficiales; los modelos guardados sí se pueden consultar por identificador.

## Despliegue propuesto y evaluación futura

El servicio guardaría el vector de cada vídeo al incorporarlo. Una consulta ya indexada sólo busca cosenos; un archivo nuevo añade extracción e inferencia. Con 433 vídeos la búsqueda exacta basta. No se ha desplegado una API.

| Camino medido en el cuaderno | Tiempo |
| --- | --- |
| Extraer 10 fotogramas de demostración | 1,19 s |
| Cargar MobileNet y clasificar ese directorio | 50,77 s |
| Cargar Mask R-CNN e inferir un fotograma | 7,40 s |
| Recomendar por ID (20 repeticiones), p50 / p95 | 111,72 / 194,88 ms |

Son medidas locales, con la carga inicial de las redes incluida; no equivalen a la latencia de un servicio.

La propuesta inicial de evaluación externa se conserva en reports/external_evaluation_protocol.json. El test ejecutado se rige por su propia acta, reports/external_test_v1/protocol.json, y se aparta de la propuesta en los puntos indicados en «Test externo con vídeos nuevos».

## Conclusiones y siguientes experimentos

Elijo Probabilidades 2 fps para clasificar y Probabilidades 2 fps para recomendar, por validación cruzada agrupada en desarrollo. La exactitud del clasificador en el test histórico es 95,35 %, frente a 38,37 % de la referencia mayoritaria (56,98 puntos porcentuales de diferencia). El modelo histórico, elegido con una sola validación, alcanza 98,84 %. Conservo el final aunque acierte menos en ese test, porque cambiarlo sería elegir con el test. La P@10 por categoría es 93,84 %, frente a 33,67 % esperado al azar; indica recuperación de la misma actividad, no similitud fina demostrada por personas. Máscaras con área 1 fps obtiene la mayor P@10 en el test histórico (95,70 %), pero no se elige porque la selección se hace con validación. La cabeza transferida alcanza 91,67 % en recortes, pero su P@10 de vídeo es 85,47 %: el cambio de recortes a escenas completas resta información y no sustituye al método elegido. En 69 vídeos externos nuevos, sin ajustar nada, el modelo final acierta el 79,71 % y su P@10 es 77,10 %: es la primera estimación no retrospectiva y la más baja. Estas cifras se leen con los límites de la evaluación declarados al inicio.

La exactitud anidada retrospectiva es 98,85 % en 347 clips de desarrollo (4 de 4 en Biking_g08). El modelo final alcanza 95,35 % en los 86 clips del test histórico: 3 de 4 errores son de Rowing_g09. Son evaluaciones de alcance distinto; la concentración de errores por fuente limita ambas lecturas.

Se realizaron ambos bonus: segmentación de instancias con superficie calculada desde máscaras y una cabeza nueva con extractor congelado.

Los siguientes pasos serían ampliar el test externo con un revisor independiente de etiquetas y segmentos elegidos por mostrar la actividad, completar la evaluación humana preparada y, en una plataforma real, medir el uso con usuarios. La utilidad comercial y la satisfacción de usuarios permanecen sin evaluar.

## Referencias

- Soomro, Zamir y Shah. UCF101, 2012. https://arxiv.org/abs/1212.0402
- Howard y colaboradores. Searching for MobileNetV3, 2019. https://arxiv.org/abs/1905.02244
- He, Gkioxari, Dollár y Girshick. Mask R-CNN, 2017. https://arxiv.org/abs/1703.06870
- Descargas oficiales UCF101. https://www.crcv.ucf.edu/THUMOS14/download.html
- Torchvision, MobileNetV3-Large y pesos ImageNet. https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_large.html
- Torchvision, Mask R-CNN ResNet-50-FPN y pesos COCO. https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.maskrcnn_resnet50_fpn.html

- Radford y colaboradores. Learning Transferable Visual Models From Natural Language Supervision, 2021. https://arxiv.org/abs/2103.00020
- Tong y colaboradores. VideoMAE, 2022. https://arxiv.org/abs/2203.12602
- PyTorch. Transfer Learning for Computer Vision Tutorial. https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html
- COCO 2017, descargas y condiciones. https://cocodataset.org/#download y https://cocodataset.org/#termsofuse

- Cawley y Talbot (2010), sobre sesgo de selección y evaluación: https://jmlr.org/papers/v11/cawley10a.html
