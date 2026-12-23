# Guía de consulta de la práctica

[Volver al README](README.md).

## Incidencias frecuentes

| Síntoma o mensaje | Causa probable | Qué hacer |
|---|---|---|
| `WinError 206`, «nombre de archivo demasiado largo». | La ruta de la carpeta supera el límite de Windows al crear fotogramas temporales. | Usar una ruta más corta. Se admiten espacios y tildes. |
| «FFmpeg debe estar en PATH» al consultar un archivo de vídeo. | La extracción de fotogramas de un vídeo nuevo necesita FFmpeg. | Instalar FFmpeg y FFprobe y añadirlos al PATH, o consultar por identificador del catálogo, que no lo necesita. |
| La primera inferencia tarda o falla sin conexión. | Faltan los pesos oficiales de Torchvision en `models/torch_hub/checkpoints`. | Repetir con conexión, o copiar allí `mobilenet_v3_large-5c1a4163.pth` y `maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth`. Leer los resultados guardados no los necesita. |
| «No se detectaron objetos: usar un método MobileNet para esta consulta». | Mask R-CNN no encontró instancias por encima del umbral en ese vídeo. | Es una abstención prevista, no un error. Consultar con el método por defecto (Probabilidades 2 fps). |
| «Vídeo desconocido». | El identificador no pertenece al catálogo. | Usar un identificador de `runs/full-v2/manifest.csv`, por ejemplo `v_Biking_g01_c01`. |
| «AVISO: La consulta se parece al catálogo menos que cualquier vídeo de validación». | El vídeo queda fuera del rango de similitud observado en validación; probablemente no es ciclismo, equitación ni remo. | Es un aviso, no un error. La categoría y los vecinos devueltos no son fiables para ese vídeo. |
| La columna `original` muestra «no incluido en la entrega». | La entrega no redistribuye los vídeos de UCF101. | Es lo previsto: el identificador basta para localizar el clip en la fuente oficial. |
| «Fuente histórica o revisión modificada» o «Configuración incompatible». | Se cambió `vision.py`, `transfer.py`, su fuente en `provenance/` o la configuración de la ejecución. | Restaurar los archivos originales. No editar huellas para forzar la carga. |
| Una celda muestra `[*]` o `NameError`. | Sigue calculando, o se ejecutó una celda intermedia sin las anteriores. | Esperar a que termine. Ante `NameError`, reiniciar el kernel y ejecutar de arriba abajo. |

## Correspondencia con el temario

| Concepto del módulo | Dónde se aplica en la práctica | Qué no se ha hecho |
|---|---|---|
| CNN preentrenada en ImageNet | MobileNetV3-Large con sus pesos oficiales y su transform. | No se reentrena la CNN principal. |
| Mapas de activación | Tres casos conocidos en la memoria y el cuaderno: entrada, mapa inicial 16×112×112 y final 960×7×7. | No son Grad-CAM ni explicaciones causales. |
| Transfer learning y capas congeladas | Extractor con `requires_grad=False` y modo `eval`; se comprueba que parámetros y buffers de BatchNorm no cambian. | |
| Softmax y entropía cruzada | La cabeza produce cuatro logits para `CrossEntropyLoss`; la softmax se aplica al inferir. | |
| ModelCheckpoint y EarlyStopping | Se guarda la época con menor pérdida de validación. | No hay parada anticipada: el presupuesto de 60 épocas está fijado. |
| Dropout y aumentación de datos | | No se ensayaron; no se atribuye superioridad a su ausencia. |
| Métricas y matriz de confusión | Exactitud, F1 macro, matrices de confusión y referencia mayoritaria. | |
| Redes recurrentes | | Fuera del alcance: la recomendación se basa en presencia de objetos, no en movimiento. |

## Glosario

Sólo términos propios de esta práctica; los conceptos generales del módulo se dan por conocidos.

| Término | Qué significa aquí |
|---|---|
| Grupo y componente: 73, 69 y 56 | Un grupo de UCF101 reúne clips del mismo vídeo original. Hay 73 grupos efectivos tras unir copias exactas; con las relaciones revisadas quedan 69 componentes, 56 de ellas en los 347 clips de desarrollo. |
| Test histórico | Los 86 vídeos de test, ya inspeccionados durante el desarrollo: sus cifras son retrospectivas. |
| Test externo | 69 vídeos nuevos de Wikimedia Commons, con acta propia previa a las predicciones y una sola ejecución registrada. `external_evaluation_protocol.json` es la propuesta inicial, que no se cumplió en todos sus puntos. |
| Vector de longitud fija | Una dimensión por clase de objeto, dividida entre el número de fotogramas para no depender de la duración. |
| Modelo final e histórico | El final (C = 100, 347 vídeos) lo eligió la validación cruzada agrupada y es el de la CLI; el histórico (C = 0,1, 247 vídeos) queda como referencia. |
| Validación cruzada agrupada y anidada | Pliegues que no separan clips de una misma fuente; la anidada vuelve a elegir dentro de cada pliegue para medir el procedimiento sin reutilizar datos. |
| Abstención | Si Mask R-CNN no detecta objetos el vector es nulo; cuenta como error o consulta no cubierta. |
| Precision@10 por categoría | Fracción de los diez vecinos que comparten categoría: indicador indirecto, no similitud percibida. |
| Diversificación | Como máximo un clip por componente en el top-10 (`--diversify`). |
| Sensibilidad | Repetición del análisis retirando grupos sospechosos para ver si cambia el ganador. |
| Aviso de fuera de dominio | Coseno con el vecino de entrenamiento más próximo por debajo del mínimo de validación (0,264). |
| Validación completa | Comprueba una ejecución entera; necesita los vídeos y fotogramas originales, que no se publican. |

## Consultar los modelos desde Python

```python
from video_recommender import ImageClassifier, InstanceSegmenter
from video_recommender.transfer import TransferClassifier

df = ImageClassifier().predict_directory("mis_fotogramas")
# Columnas exactas: frame, class, confidence. Orden por número real de archivo.

objects, frame_index, confidence_vector, area_vector = (
    InstanceSegmenter().predict_directory("mis_fotogramas")
)
# Una fila por instancia: clase, confianza, área de máscara y caja.

heads = TransferClassifier().predict_directory("mis_fotogramas")
# Cabeza de cuatro objetos del bonus, con el extractor congelado.
```

La inferencia necesita los pesos oficiales de Torchvision, que se descargan en `models/torch_hub` en el primer uso. Los modelos `joblib` sólo deben cargarse desde este repositorio, porque no es un formato seguro para archivos de origen desconocido.

## Reproducir el experimento

El experimento completo necesita los vídeos originales y los pesos, que no se publican aquí:

```powershell
.\.venv\Scripts\python.exe -m video_recommender full --run experimento-nuevo
.\run.ps1 -Mode report -RunId experimento-nuevo
```

`full` descarga, extrae fotogramas, ejecuta MobileNetV3 y Mask R-CNN, entrena y publica; las cachés por vídeo permiten reanudar.

Los estudios posteriores se reproducen con `python scripts/reproducir_estudio.py <estudio>`: `seleccion`, `anidada`, `eventos` y `cabeza` usan los vectores incluidos; `dominio` y `externo` necesitan los vídeos descargados en `data/`, y el test externo sólo se ejecuta una vez. El bonus se reproduce con `scripts/prepare_transfer.py` y `scripts/run_transfer.py`.

## Organización de los resultados

`runs/full-v2/reports/` agrupa todas las evidencias de la ejecución. Las gráficas están en `reports/documentos/assets/figures/`; las métricas y protocolos conservan sus carpetas dentro de `reports/`.

## Estructura del código

| Módulo | Responsabilidad |
|---|---|
| `data.py`, `vision.py`, `experiments.py` | Descarga, fotogramas, CNN, segmentación y vectores por vídeo. |
| `modeling.py`, `core.py`, `inference.py` | Selección histórica, métricas, vecinos por coseno y CLI. |
| `grouped_cv.py`, `nested_evaluation.py` | Modelo final por validación cruzada agrupada y su evaluación anidada. |
| `event_study.py`, `domain_study.py`, `external_test.py` | Partición por eventos, aviso de dominio y test externo. |
| `transfer.py`, `transfer_confirmation.py` | Bonus de cabeza nueva y su confirmación con 200 recortes. |
| `reports.py`, `publishing.py`, `report_templates/` | Tablas y redacción de los documentos; cuaderno, PDF e informe navegable. |
| `validation.py`, `revision_delivery.py` | Comprobaciones de artefactos, modelos, bonus y estudios. |

Las fuentes exactas con las que se generaron los resultados históricos de `vision.py` y `transfer.py` se conservan como texto no ejecutable en `video_recommender/provenance/`; `revisions.json` identifica la versión histórica y la revisada, y la validación comprueba ambas.

## Guía breve para defender el trabajo

1. **¿Qué problema resuelve?** Recupera diez vídeos por objetos persistentes sin títulos ni historial; no demuestra satisfacción comercial.
2. **¿Por qué estas redes?** MobileNetV3 clasifica fotogramas en CPU con mil clases; Mask R-CNN aporta instancias y superficie. Una clasificación top-1 no equivale a detectar todos los objetos.
3. **¿Cómo se representa un vídeo?** Se agregan las clases por frecuencia, confianza o probabilidades y se divide entre el número de fotogramas; el coseno compara direcciones, no duraciones.
4. **¿Por qué no elegir el mejor test?** Elegir por test introduciría selección retrospectiva. Por eso Máscaras con área no se elige aunque obtiene la mayor P@10 de test, y el modelo final se mantiene aunque el histórico acierte más en ese test (98,84 % frente a 95,35 %).
5. **¿Qué descubrió la auditoría de datos?** Los grupos oficiales no eliminaron toda dependencia. Se documentan las relaciones y se repite el análisis en cuatro escenarios de sensibilidad.
6. **¿Por qué una P@10 alta no basta?** Compartir actividad puede ocultar diferencias de composición. Para medir la similitud percibida haría falta una evaluación humana.
7. **¿Qué aporta la cabeza nueva?** Se entrenan 3.844 parámetros para cuatro objetos con el extractor y sus buffers congelados. El checkpoint se elige por pérdida de validación; no hay early stopping. Al pasar de recortes a escenas completas su P@10 baja, y así se informa.
8. **¿Qué falta para desplegarlo?** Un test externo mayor con etiquetas de un revisor independiente, evaluación humana, un rechazo fiable de contenido ajeno (el aviso detecta 15 de 30 clips y ninguno de kayak) y latencia de servicio medida.
