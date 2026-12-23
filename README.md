# Recomendador de vídeos por objetos con Deep Learning

Proyecto fin de máster de **Joaquín Fernández Lobato**, desarrollado en el Máster de Inteligencia Artificial de Atrium.

¿Bastan los objetos que una red convolucional reconoce en los fotogramas para clasificar un vídeo y recomendar los diez más parecidos? El proyecto lo estudia con **433 clips de UCF101**: ciclismo (132), equitación (164) y remo (137).

> No se incluyen vídeos ni fotogramas de terceros; las figuras que los mostraban aparecen como imagen omitida.

## Por dónde empezar

1. **[Memoria](MEMORIA.md):** problema, método, resultados y límites.
2. **[Cuaderno](Practica_Deep_Learning.ipynb):** 42 celdas de código con sus resultados guardados.
3. **[Guía de consulta](GUIA_DE_CONSULTA.md):** [glosario](GUIA_DE_CONSULTA.md#glosario), estructura del código y reproducción.
4. **[Anexo de robustez](ANEXO_ROBUSTEZ.md):** auditoría de datos y estudios complementarios.

![Flujo del sistema](runs/full-v2/reports/documentos/assets/figures/pipeline.png)

## Resultados

| Parte | Solución | Resultado | Referencia |
|---|---|---:|---:|
| Clasificación, test histórico (86 vídeos) | MobileNetV3 y regresión logística | Exactitud: **95,35 %** | 38,37 % |
| Clasificación, vídeos externos (69) | El mismo modelo, sin reajustar | Exactitud: **79,71 %** | 28,99 % |
| Recomendación, test histórico | Diez vecinos por similitud coseno | P@10: **93,84 %** | 33,67 % |
| Cabeza nueva | Capa lineal de cuatro clases sobre MobileNetV3 congelada | Exactitud en 200 recortes nuevos: **92,00 %** | |
| Segmentación | Mask R-CNN, una fila por objeto con su superficie | **9.829 instancias** | |

El modelo final se eligió por validación cruzada agrupada, sin mirar el test. P@10 mide cuántos de los diez vecinos comparten categoría, no la similitud percibida por personas.

![Comparación de representaciones](runs/full-v2/reports/documentos/assets/figures/comparison.png)

## Límites y siguientes pasos

- La exactitud baja en vídeos externos: el escenario, por ejemplo el agua, influye en la predicción además de los objetos.
- El test histórico se inspeccionó durante el desarrollo; sus cifras son retrospectivas.
- La evaluación humana de similitud está preparada, pero no realizada.
- Como continuación: reducir el peso de las etiquetas de escenario y entrenar la cabeza nueva con imágenes completas y etiquetas múltiples.

## Probarlo

El entorno comprobado es Windows x64 con Python 3.12:

```powershell
.\setup.ps1 -PythonExe python
.\.venv\Scripts\python.exe -m video_recommender classify --video-id v_Biking_g01_c01
.\.venv\Scripts\python.exe -m video_recommender recommend --video-id v_Biking_g01_c01
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

Estas consultas usan los vectores guardados y no necesitan los vídeos. Para analizar un vídeo nuevo hacen falta FFmpeg y los pesos oficiales, que se descargan en el primer uso. La orden `validate` y la regeneración de los informes de `full-v2` requieren los fotogramas originales y registros de revisión que no se incluyen. Los archivos `.joblib` y `.pt` sólo deben cargarse si se confía en su origen.

## Datos de terceros

| Fuente | Uso | Condiciones |
|---|---|---|
| [UCF101](https://www.crcv.ucf.edu/research/data-sets/ucf101/) (Soomro, Zamir y Shah, 2012) | Vídeos del experimento | Vídeos recopilados de YouTube. No se redistribuyen; aquí sólo hay identificadores, huellas y resultados calculados. |
| [COCO 2017](https://cocodataset.org/#termsofuse) (COCO Consortium) | Recortes para la cabeza nueva | Anotaciones con licencia [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); se seleccionaron cajas y se simplificaron a cuatro clases. Las fotografías no se incluyen; su enlace y su licencia figuran en [`dataset.json`](runs/full-v2/transfer/dataset.json) y [`selection.csv`](runs/full-v2/reports/transfer_confirmation_v1/selection.csv). |
| [Wikimedia Commons](https://commons.wikimedia.org/) | 69 vídeos del test externo | No se incluyen. Autor, licencia y enlace de cada uno, en [`videos.csv`](runs/full-v2/reports/external_test_v1/videos.csv). |
| [Torchvision](https://docs.pytorch.org/vision/stable/models.html) | Pesos de MobileNetV3 y Mask R-CNN | No se incluyen; se descargan de su fuente oficial. |

El repositorio no concede una licencia de uso general sobre el código y los textos propios.
