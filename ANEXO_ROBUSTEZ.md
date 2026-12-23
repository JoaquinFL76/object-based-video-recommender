# Anexo de robustez y procedencia

Complementa MEMORIA.md. Reúne comprobaciones que no forman parte del flujo pedido por el enunciado. Los límites de la evaluación se declaran en el resumen de la memoria.


## Auditoría de procedencia y sensibilidad

Los 433 conjuntos de fotogramas MobileNet de v2 reutilizan la caché v1, validada contra el SHA256 del vídeo fuente. Las probabilidades y los vectores v2 se calcularon de nuevo. Se reextrajeron seis vídeos: el primero de train y test de cada categoría. Coincidencia de recuentos en toda la muestra: sí; identidad de píxeles decodificados: sí; máxima diferencia absoluta de probabilidades: 0,00000000. La muestra inicial no probaba equivalencia de toda la caché; la auditoría completa posterior reextrae y compara todos los clips, como se detalla más adelante. CSV: reports/frame_cache_audit.csv.

Se examinaron 7.693 fotogramas con dHash de 256 bits y 18.254 parejas de vídeos de la misma categoría en particiones distintas. Regla exploratoria: al menos dos coincidencias de distancia <=10 con fotogramas distintos de ambos vídeos, o mínimo <=6. El mínimo observado fue 2/256 y se marcaron 2 parejas. Se conservan todos los mínimos, candidatos y hojas de inspección. Este cribado perceptivo detecta candidatos: no demuestra ausencia de fuga ni reconoce todas las tomas del mismo evento. La revisión visual y sus límites se documentan en reports/near_duplicates_visual_review.json. Este cribado conserva las particiones y los modelos históricos. La comparación por eventos utiliza una nueva partición y modelos separados.

La inspección confirmó dos parejas casi idénticas entre Biking_g05 (validación) y Biking_g11 (entrenamiento), y observó semejanza de evento entre HorseRiding_g10 y HorseRiding_g11 sin demostrar duplicación. La separación por grupos oficiales no garantizaba independencia visual. El dHash no marcó candidatos de test con ese umbral; el cribado semántico posterior sí encontró posibles relaciones de evento con test, detalladas en los análisis complementarios; lo que no demuestra ausencia de dependencia. Las métricas originales se conservan como históricas y su validación puede ser optimista.

Se entrenaron de nuevo los seis métodos en cuatro escenarios de sensibilidad. Los dos primeros excluyen del entrenamiento Biking_g11 (6 clips) y, además, HorseRiding_g10 (13 clips en total); los otros dos atienden las posibles relaciones de evento con test descritas en los análisis complementarios. La validación y el test permanecieron iguales; el catálogo de recuperación excluyó los grupos retirados. C se volvió a elegir en validación en cada caso. Son análisis posteriores al diagnóstico, no nuevas pruebas ciegas. Probabilidades sigue ganando en validación en los cuatro escenarios.

La tabla completa de los cuatro escenarios se presenta en los análisis complementarios de robustez; los 24 modelos adicionales y sus rejillas se conservan en models/sensitivity y sensitivity_summary.json.

No se sustituyen los modelos históricos ni se cambia el ganador en función del test. La API de consulta aplica además la relación confirmada Biking_g05/Biking_g11 para excluir ambos grupos al recibir una fuente conocida de cualquiera de ellos. Esta protección del catálogo no modifica retrospectivamente las métricas históricas.



## Análisis complementarios de robustez

Estos análisis se añadieron tras una revisión técnica que reprodujo
las métricas y las salidas de inferencia guardadas y señaló dos reservas: posibles
relaciones de evento con el test y redundancia del catálogo. No modifican los modelos
históricos ni constituyen una evaluación confirmatoria. La revisión de imágenes y de
posibles duplicados no la hizo un evaluador humano independiente.

**Independencia por evento.** El cribado complementario usa embeddings MobileNetV3
de 960 dimensiones sobre la primera y la miniatura central de cada clip. Se ordenan
todas las parejas entre particiones por el máximo coseno de sus cuatro combinaciones.
Es un mecanismo de búsqueda de candidatos, sin umbral validado de duplicación.
HorseRiding g23/g24 muestra caballo blanco, jinete y playa visualmente coherentes:
es una probable fuente o evento compartido. Rowing g03/g17 comparte indicios de emisión
y contexto de regata, pero el logotipo no demuestra que sea la misma competición.
Otros candidatos de alto coseno permanecen sin resolver; no se afirma exhaustividad.

> *Imagen omitida: Parejas ilustrativas: coincidencia Biking; probable fuente HorseRiding; posible emisión Rowing. Contiene fotogramas de UCF101.*

La sensibilidad semantic_events excluye HorseRiding g23 de entrenamiento y, además, Rowing g03
del catálogo de recuperación. cumulative_events añade las exclusiones anteriores de
Biking g11 y HorseRiding g10. C se sigue eligiendo por validación. Se conservan sus consultas
de validación y test: quitar un grupo del catálogo no crea un test ciego ni elimina toda
posible dependencia entre validación y prueba. Estos resultados son exploratorios.

| Sensibilidad | Vídeos de entrenamiento | Exactitud test | F1 test | P@10 test |
| --- | --- | --- | --- | --- |
| confirmed_biking | 241 | 98,84 % | 98,92 % | 93,84 % |
| conservative_biking_horse | 234 | 98,84 % | 98,92 % | 94,42 % |
| semantic_events | 241 | 97,67 % | 97,85 % | 93,49 % |
| cumulative_events | 228 | 97,67 % | 97,85 % | 94,19 % |

**Diversidad y empates.** El catálogo contiene 433 clips y 73 grupos efectivos.
Un grupo no equivale necesariamente a una única grabación original; tampoco los clips
equivalen a 433 eventos independientes. Hay cinco grupos de test por categoría.
La variante diversificada permite un máximo de un clip por grupo relacionado y se activa
con la opción recommend --diversify. Las dos variantes de esta tabla aplican la misma exclusión
conservadora de grupos relacionados; por ello la base de la tabla puede diferir del histórico.
No se utiliza la categoría para ordenar. Se informa cobertura y todos los ceros cuentan.

| Método | Variante | P@10 test | Grupos/top-10 | Cobertura |
| --- | --- | --- | --- | --- |
| Frecuencia 2 fps | Base | 89,65 % | 5,80 | 100,00 % |
| Frecuencia 2 fps | 1/grupo | 88,26 % | 10,00 | 100,00 % |
| Confianza 2 fps | Base | 91,28 % | 5,79 | 100,00 % |
| Confianza 2 fps | 1/grupo | 88,95 % | 10,00 | 100,00 % |
| Probabilidades 2 fps | Base | 93,49 % | 5,57 | 100,00 % |
| Probabilidades 2 fps | 1/grupo | 92,56 % | 10,00 | 100,00 % |
| Confianza 1 fps | Base | 89,19 % | 5,94 | 100,00 % |
| Confianza 1 fps | 1/grupo | 86,98 % | 10,00 | 100,00 % |
| Máscaras sin área 1 fps | Base | 94,19 % | 6,98 | 98,84 % |
| Máscaras sin área 1 fps | 1/grupo | 93,95 % | 9,88 | 98,84 % |
| Máscaras con área 1 fps | Base | 95,70 % | 7,28 | 98,84 % |
| Máscaras con área 1 fps | 1/grupo | 95,47 % | 9,88 | 98,84 % |

| Método | Consultas con empates en top-10 | Porcentaje sobre cubiertas |
| --- | --- | --- |
| Frecuencia 2 fps | 39/86 | 45,35 % |
| Confianza 2 fps | 34/86 | 39,53 % |
| Probabilidades 2 fps | 0/86 | 0,00 % |
| Confianza 1 fps | 43/86 | 50,00 % |
| Máscaras sin área 1 fps | 16/85 | 18,82 % |
| Máscaras con área 1 fps | 14/85 | 16,47 % |

Se consideran empates diferencias de coseno menores o iguales a 1e-12 entre
vecinos consecutivos. Se mantiene explícitamente el orden del catálogo como desempate
histórico reproducible. Los vectores dispersos pueden tener coseno 1 sin garantizar una
similitud visual fina; no es confianza calibrada. Desempatar con otro vector sería un
método híbrido nuevo que requeriría evaluación separada.

**Incertidumbre de diferencias.** Se comparan diferencias emparejadas de P@10 en
validación, con 2.000 remuestreos de grupos dentro de cada categoría, conservando todos
los clips de cada grupo muestreado. Son sólo 15 grupos. Los intervalos de métodos
individuales no sustituyen al intervalo de su diferencia. No se cambia el ganador histórico.

| Diferencia del elegido frente a | Delta P@10 | IC 95 % por grupos |
| --- | --- | --- |
| Frecuencia 2 fps | 2,90 pp | [0,69; 5,41] pp |
| Confianza 2 fps | 2,80 pp | [0,57; 6,15] pp |
| Confianza 1 fps | 4,00 pp | [0,61; 8,96] pp |
| Máscaras sin área 1 fps | 2,70 pp | [-1,20; 7,17] pp |
| Máscaras con área 1 fps | 4,30 pp | [-0,79; 9,50] pp |

En clasificación, Probabilidades 2 fps frente al segundo por validación, Confianza 2 fps, presenta una diferencia de F1 macro de 3,10 pp, IC 95 % [0,00; 5,84] pp, con los mismos 15 grupos de validación. Se remuestrean predicciones emparejadas sin reentrenar: el intervalo no incluye variabilidad de entrenamiento ni acredita superioridad universal.

**Diagnóstico de la cabeza transferida.** Probabilidad media por categoría de vídeo:

| Categoría | persona | bicicleta | barco | caballo |
| --- | --- | --- | --- | --- |
| Ciclismo | 0,215 | 0,538 | 0,229 | 0,018 |
| Equitación | 0,255 | 0,128 | 0,246 | 0,371 |
| Remo | 0,059 | 0,015 | 0,918 | 0,008 |

La exactitud del test de recortes es 44/48 (91,67 %), con IC de Wilson 95 % [80,45 %; 96,71 %]. Este intervalo corresponde a exactitud, no a F1 macro. El coseno medio del décimo vecino de vídeo es 0,979: el espacio de cuatro objetos tiene poca resolución para ordenar escenas dentro de una actividad. La softmax obliga a elegir entre cuatro objetos incluso ante fondo u objetos desconocidos. Una clase de fondo o una salida multietiqueta exigirían nuevos ejemplos y anotaciones; no se añaden sin un experimento específico.

**Procedencia de fotogramas.** Se reextrajeron los 433 clips con el extractor v2 y se compararon los 7.693 fotogramas, su numeración y sus píxeles decodificados. Estado: superada. Se conserva la ruta histórica de la caché para mantener su procedencia; no se ha sustituido una verificación por un cambio de marcadores. Esto verifica equivalencia de entrada; no se presenta como otra inferencia CNN de todo el catálogo.

**Entrega y límites de uso.** La validación del evaluador es de sólo lectura;
las consultas escriben en session, fuera de los archivos originales del manifiesto.
La secuencia completa de uso se comprueba antes y después con el verificador de integridad.
La validación técnica certifica las comprobaciones ejecutadas, no independencia científica.
La CLI sigue asignando una de las tres categorías a un vector no nulo; sus probabilidades
no están calibradas y la probabilidad máxima no separa consultas ajenas. Como aviso, classify y
recommend comparan el coseno con el vecino de entrenamiento más próximo con el mínimo observado
en validación, sin usar el test. Es una señal descriptiva, no un detector calibrado: medir su
cobertura y sus errores requiere negativos externos etiquetados.
Las tablas completas, candidatos, revisiones y métodos reproducibles se incluyen en
reports/post_audit y sensitivity_summary.json.



## Comparación con eventos conocidos separados

Esta comparación une las fuentes relacionadas antes de dividir el catálogo. Conserva los 433 clips y reduce de 73 a 69 las componentes de procedencia. Las 4 relaciones revisadas no cruzan particiones. Las uniones conservadoras no se presentan como identidades de evento demostradas ni garantizan ausencia de otras dependencias.

La regla fija semilla 42, rejilla C y orden de métodos antes de ajustar. La selección usa validación. Se mantienen juntas Biking g05/g11, HorseRiding g10/g11, HorseRiding g23/g24 y Rowing g03/g17, además de las uniones previas por duplicados exactos.

| Partición | Vídeos | Componentes | Grupos originales |
| --- | --- | --- | --- |
| Entrenamiento | 246 | 39 | 44 |
| Validación | 95 | 15 | 16 |
| Test | 92 | 15 | 15 |

**Clasificación.** En validación empatan 4 representaciones en el mejor F1. La regla de orden prefijada elige Frecuencia 2 fps. El resultado de prueba de otro método no cambia esa selección.

| Comparación | Vídeos de test | Clasificador | Exactitud | F1 macro |
| --- | --- | --- | --- | --- |
| Histórico | 86 | Probabilidades 2 fps | 98,84 % | 98,92 % |
| Eventos conocidos separados | 92 | Frecuencia 2 fps | 97,83 % | 97,85 % |

**Recomendación.** La selección por cobertura y P@10 de validación elige Probabilidades 2 fps. Se excluye la componente completa de la consulta.

| Comparación | Vídeos de test | Recomendador | P@10 | Azar |
| --- | --- | --- | --- | --- |
| Histórico | 86 | Probabilidades 2 fps | 93,84 % | 33,67 % |
| Eventos conocidos separados | 92 | Probabilidades 2 fps | 96,96 % | 33,52 % |

El intervalo exploratorio por componentes para exactitud es [93,55 %; 100,00 %] y para P@10 [93,08 %; 99,17 %]. La referencia mayoritaria de este experimento alcanza 35,87 % de exactitud.

**Poblaciones distintas.** El nuevo test tiene 92 vídeos frente a 86 del histórico: comparten 34, incorpora 58 y retira 52. Las diferencias de métricas no estiman una mejora emparejada del modelo. Ambos experimentos son retrospectivos. La CLI usa el modelo final de la validación cruzada, que también mantiene juntas estas relaciones.

Protocolo, rejillas, modelos y verificación: reports/event_separation_v1. Reproducción: python scripts/reproducir_estudio.py eventos.



## Cobertura y ajuste de la receta fijada

La búsqueda original y el ajuste de referencia usan los 247 vídeos de entrenamiento y sus 4.449 fotogramas MobileNet. La validación reserva 100 vídeos y la prueba histórica 86, con 43, 15 y 15 fuentes oficiales respectivamente. El cuaderno ejecuta la búsqueda de C en 0,1, 1 y 10 y reproduce el ganador de las seis representaciones. Probabilidades 2 fps alcanza F1 macro de 100,00 % en validación con los tres valores, de modo que la validación no distingue entre ellos: C = 0,1 procede de la regla de desempate fijada de antemano, que prefiere la mayor regularización.

| Ajuste | Vídeos de desarrollo usados | Exactitud de prueba histórica | F1 macro de prueba histórica |
| --- | --- | --- | --- |
| Referencia | 247 | 98,84 % | 98,92 % |
| Receta fijada, desarrollo completo | 347 | 98,84 % | 98,92 % |

El candidato incorpora los 347 vídeos de desarrollo y mantiene C = 0,1. Su ajuste costó 1,07 s y conserva la misma exactitud histórica. Se guarda con identidad propia en reports/revision_profesor_20261118/development_classifier.joblib como paso intermedio. El modelo final lo sustituye, con C elegido por validación cruzada.




## Estudio del presupuesto de la cabeza

Se entrenaron candidatos hasta 240 épocas, con penalizaciones de pesos 0,0001, 0,001 y 0,01, utilizando todos los 160 recortes de entrenamiento y los 48 de validación del conjunto reducido. Cada clase aporta 40 recortes de entrenamiento y 12 de validación. El estudio sobre vectores congelados costó 58,33 s. La menor entropía cruzada de validación pasó de 0,13674 a 0,12575, con penalización 0,0010 y época 240. El candidato seleccionado por pérdida obtiene F1 macro de 95,83 %. Las tres penalizaciones alcanzan su mínimo en la época 240, el límite del presupuesto, y la pérdida aún baja entre 0,0002 y 0,0004 en las diez últimas épocas. Por tanto, 240 épocas tampoco demuestran convergencia. La cabeza entregada conserva las 60 épocas y su evaluación histórica. Los candidatos quedan guardados para revisión y sus métricas de prueba no se calculan. La curva y las huellas se conservan en reports/revision_profesor_20261118.




## Evaluación anidada y diversidad: detalle

### Evaluación anidada del proceso de selección

Se comprueba el procedimiento completo con 5 pliegues externos y 5 internos con 3 repeticiones, sólo en los 347 vídeos de desarrollo y sus 56 componentes conocidas. Cada decisión de representación y C usa únicamente los pliegues internos. El pliegue externo queda fuera del ajuste y de la selección; cada clip recibe una predicción externa. El nivel interno reproduce los pliegues, repeticiones, rejilla y criterio de la selección final. Se realizaron 2.250 ajustes internos. Semillas, rejilla y criterio se guardaron antes de ejecutar.

| Medida anidada | Resultado |
| --- | --- |
| Exactitud por clip | 98,85 % |
| F1 macro de predicciones externas | 98,84 % |
| Exactitud media por componente | 98,81 % |
| Referencia mayoritaria elegida dentro de cada pliegue | 37,75 % |
| Pérdida logarítmica externa | 0,063 |

**Concentración de errores:** 4 de 4 en Biking_g08.

| Vídeo | Real | Predicción | Componente |
| --- | --- | --- | --- |
| v_Biking_g08_c02 | Ciclismo | Equitación | Biking_g08 |
| v_Biking_g08_c04 | Ciclismo | Equitación | Biking_g08 |
| v_Biking_g08_c05 | Ciclismo | Remo | Biking_g08 |
| v_Biking_g08_c06 | Ciclismo | Equitación | Biking_g08 |

| Pliegue | Vídeos | Componentes | Clasificador | C | Exactitud | Recomendador |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 71 | 11 | Probabilidades 2 fps | 100,0 | 100,00 % | Probabilidades 2 fps |
| 2 | 67 | 10 | Probabilidades 2 fps | 10,0 | 100,00 % | Probabilidades 2 fps |
| 3 | 69 | 12 | Probabilidades 2 fps | 1.000,0 | 100,00 % | Probabilidades 2 fps |
| 4 | 70 | 12 | Probabilidades 2 fps | 1,0 | 94,29 % | Probabilidades 2 fps |
| 5 | 70 | 11 | Probabilidades 2 fps | 10,0 | 100,00 % | Probabilidades 2 fps |

La interpretación de la meseta de C se presenta junto a su rejilla en la memoria, apartado de selección final.

**Estabilidad de la selección interna:** Probabilidades 2 fps, C = 1: 1 de 5; Probabilidades 2 fps, C = 10: 2 de 5; Probabilidades 2 fps, C = 100: 1 de 5; Probabilidades 2 fps, C = 1.000: 1 de 5. No se convierte el valor más frecuente en una nueva elección de C para la CLI: estos modelos se han ajustado con menos datos, aunque el criterio interno sea el mismo. El modelo final conserva la regla ya fijada.

El intervalo exploratorio por componentes para exactitud es [96,49 %; 100,00 %]. Se remuestrean las predicciones externas ya obtenidas: no incorpora la variación de reentrenar y los modelos de pliegues comparten datos de ajuste. No es un intervalo confirmatorio de generalización.

Este análisis evita puntuar una decisión en los mismos pliegues usados para tomarla. Sigue siendo retrospectivo, con decisiones y datos ya explorados. No usa los 86 vídeos de test histórico y no cambia el modelo final ni su evaluación. Las selecciones de los cinco pliegues y todas las predicciones se muestran en el cuaderno; archivos: reports/nested_selection_v1.

### Diversidad de recomendaciones sin cambiar el criterio de similitud

En las mismas consultas externas se compara el top-10 por coseno con un límite fijado de un clip por componente conocida. El método de representación se elige dentro de cada pliegue; ambos catálogos contienen sólo el entrenamiento externo y excluyen la fuente de la consulta. La categoría se usa para medir, nunca para ordenar.

| Variante | P@10 por clip | P@10 por componente | Fuentes distintas | Cobertura |
| --- | --- | --- | --- | --- |
| Top-10 base | 96,46 % | 96,23 % | 5,11 | 100,00 % |
| Máximo un clip por componente | 93,00 % | 92,46 % | 10,00 | 100,00 % |

La diferencia pareada de P@10, diversificado menos base, es -3,46 puntos porcentuales, con intervalo exploratorio por componentes [-4,85; -2,19]. Se aplica el mismo remuestreo a ambas variantes. Esta comparación cuantifica el intercambio entre redundancia y coincidencia de categoría; no demuestra mejor similitud percibida. Diez componentes tampoco garantizan diez eventos o autores independientes si quedan relaciones desconocidas.

La CLI conserva el top-10 solicitado por defecto. La opción --diversify ofrece el límite por fuente; no se ha optimizado con el test ni con valoraciones humanas. La evaluación humana sigue pendiente.



## Perfiles de objetos por categoría

Estos perfiles describen las representaciones del catálogo; no son explicaciones causales del clasificador.

![Importancia media de clases de ImageNet por categoría](runs/full-v2/reports/documentos/assets/figures/objects_mobilenet.png)

![Confianza y cobertura de clases de COCO por categoría](runs/full-v2/reports/documentos/assets/figures/objects_masks.png)

## Diagnóstico ilustrativo de activaciones


### Activaciones y diagnóstico de casos conocidos

Se ilustran tres primeros fotogramas de fuentes de test conocidas, elegidas para mostrar casos concretos, no como muestra aleatoria ni evaluación nueva. Se representa la entrada exacta tras el transform y la media absoluta de los canales iniciales (16×112×112) y finales (960×7×7). Cada mapa usa su propia escala. Los bordes de las bandas negras de relleno también producen respuestas en los mapas iniciales. No son máscaras, Grad-CAM ni pruebas causales de la decisión. En HorseRiding_g01_c02, el clasificador de vídeo confunde equitación con remo, aunque la etiqueta del primer fotograma es sorrel (caballo): no cabe atribuir el error a que todos sus fotogramas fallen. Sus 7 fotogramas guardados se reparten así: 3 lakeside, 2 kelpie, 1 sorrel, 1 oxcart. El contexto de agua y paisaje pesa en el promedio del vídeo. En Rowing_g01_c01, el primer fotograma obtiene lakeside: ImageNet también representa contexto, aunque la categoría final del vídeo sea correcta. La agregación pierde el orden temporal y no modela movimiento; una RNN sería otra hipótesis y no un requisito del recomendador de objetos. La figura y sus fuentes se verifican en reports/pedagogy/activations.json.

> *Imagen omitida: Entrada y activaciones de tres casos conocidos. Contiene fotogramas de UCF101.*



