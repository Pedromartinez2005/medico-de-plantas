# Médico de plantas

**Proyecto 11 · Algoritmos y Arquitecturas para Procesado de Imágenes (UPM, curso 2026–2027)**
Pedro Martínez Gutiérrez (trabajo individual)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Pedromartinez2005/medico-de-plantas/blob/main/medico_de_plantas.ipynb)

**Vídeo de la demo (1 min 39 s):** [ver en OneDrive](https://upm365-my.sharepoint.com/:v:/g/personal/pedroalvaro_martinez_alumnos_upm_es/IQB8S3q754U_SJMAWEjdTGb4Acvaens9kB8NAxdllEI4BaE?e=kZuN5I) · **Diapositivas:** [`medico_de_plantas_presentacion.pdf`](medico_de_plantas_presentacion.pdf)

---

## El reto

**Pregunta:** ¿pueden el color y la textura de una hoja diagnosticar una enfermedad?

**Reto:** el fondo de PlantVillage es muy uniforme: ¿aprende la máquina la hoja o el fondo? Demostradlo.

## La solución, en breve

1. **Datos.** Fotos de tomate de PlantVillage (10 clases: 9 enfermedades y la hoja sana). Una muestra de 3 000 fotos, 300 por clase, elegidas al azar y separadas por hoja: 240 para entrenar y 60 para evaluar por clase. Una misma hoja nunca está en los dos lados.
2. **Análisis de los datos.** En el nombre de cada foto viene la sesión en la que se hizo, y 21 de las 22 sesiones son de una sola enfermedad. Cada enfermedad tiene su tela, su luz y su cámara.
3. **Descriptores clásicos.** Se recorta la hoja y se buscan las manchas. Se mide:
   - el color: momentos e histogramas en HSV y Lab;
   - la textura: GLCM y LBP;
   - las manchas: porcentaje de área afectada, número, tamaño y textura.
4. **Embeddings.** ResNet50 y CLIP ViT-B/32 como extractores, sin entrenar.
5. **Tres formas de diagnosticar:**
   - un SVM;
   - k-NN con un índice FAISS: busca las hojas más parecidas y votan;
   - CLIP *zero-shot* con 4 formas de escribir los prompts.
6. **El reto.** Cada foto se analiza en tres versiones: la foto entera, solo la hoja y solo el fondo (un mosaico de trozos de tela). Con ellas se hacen seis pruebas, entre ellas:
   - diagnosticar viendo solo el fondo;
   - poner la hoja sobre el fondo de otra enfermedad;
   - evaluar con fotos de una sesión que el modelo no ha visto.

## Resultados principales

| Qué se mide | Resultado |
|---|---|
| SVM con color y textura de la hoja (F1 macro, 10 clases) | **0,89** |
| SVM: sana o enferma (F1 macro) | 0,97 |
| k-NN con FAISS: descriptores / ResNet50 / CLIP (F1 macro) | 0,80 / 0,80 / 0,82 |
| Descriptor que más aporta: momentos de color (F1 con k-NN) | 0,76 (manchas solas: 0,22) |
| CLIP *zero-shot* (precisión, 10 clases; azar = 10 %) | 13 % |
| Tiempo por consulta: a lo bruto / FAISS exacto / HNSW (recall 99 %) | 0,36 / 1,53 / 0,17 ms |
| **Reto:** F1 viendo solo la hoja / viendo solo el fondo (descriptores) | 0,80 / **0,80** |
| **Reto:** acierto con la hoja sobre su fondo / sobre el fondo de otra enfermedad | 82 % / 24 % |
| **Reto:** acierto con una sesión conocida / con una sesión nueva | 80–89 % / **10–25 %** |

**Respuesta al reto.** El color y la textura sí diagnostican en PlantVillage, sobre todo el color. Pero no es solo el fondo: el modelo aprende **cómo se hizo cada foto** (la tela, la luz y la cámara de cada sesión). Esa huella está también en la propia hoja, y por eso, con fotos de una sesión nueva, el acierto se hunde. Un 89 % en el laboratorio no es un 89 % en el campo.

## Datos

- **Descarga (OneDrive):** [carpeta `medico_plantas_datos`](https://upm365-my.sharepoint.com/:f:/g/personal/pedroalvaro_martinez_alumnos_upm_es/IgBsytKOHdrNQ6o3mFwWxHMOAf0yFNz0Wg6pwGR-sKfinxc?e=bIBBVG) · unos 150 MB. Con el botón *Descargar* de OneDrive se baja como un único `.zip`.
- **Contenido:**
  - las 3 000 fotos de la muestra, en color y en su versión recortada;
  - la carpeta `datos/` con la partición, los descriptores (`.csv`) y los embeddings (`.npy`).
- **No hace falta descomprimirlo:** basta con dejar el `.zip` descargado junto al cuaderno; la primera celda lo descomprime sola.
- **Fuente original:** PlantVillage, [github.com/spMohanty/PlantVillage-Dataset](https://github.com/spMohanty/PlantVillage-Dataset).
  - Hughes, D. P. y Salathé, M. (2015). *An open access repository of images on plant health to enable the development of mobile disease diagnostics*. arXiv:1511.08060.
  - Mohanty, S. P., Hughes, D. P. y Salathé, M. (2016). *Using deep learning for image-based plant disease detection*. Frontiers in Plant Science, 7, 1419. doi:10.3389/fpls.2016.01419.
- **Licencia:** los datos originales se publicaron como CC0 1.0 (dominio público), según la ficha de [Meta-Album](https://meta-album.github.io/datasets/PLT_VIL.html). El repositorio de GitHub no indica licencia.

## Cómo reproducirlo

**En Colab:**
1. Descarga la carpeta de datos de OneDrive con el botón *Descargar* (se baja como un `.zip`).
2. Pulsa el botón *Open in Colab* de arriba.
3. En Colab, abre el icono de la carpeta (a la izquierda) y sube ese `.zip`, sin descomprimirlo.
4. *Entorno de ejecución → Ejecutar todo*. La primera celda instala lo que falta (faiss) y descomprime los datos.

**En local:** descarga el `.zip` de OneDrive, déjalo en la misma carpeta que el cuaderno y:
```bash
pip install -r requirements.txt
jupyter notebook medico_de_plantas.ipynb
```

El cuaderno usa los descriptores y los embeddings ya calculados que vienen con los datos. Con `RECALCULAR = True` (primera celda) los vuelve a calcular desde las fotos. Para eso hacen falta `torch`, `torchvision` y `transformers`, y tarda bastante más.

## Qué hay en el repositorio

| Fichero | Qué es |
|---|---|
| `medico_de_plantas.ipynb` | El cuaderno completo, guardado con las salidas |
| `requirements.txt` | Librerías necesarias |
| `medico_de_plantas_presentacion.pdf` | Diapositivas de la presentación |
| `README.md` | Este documento |

Las fotos y los ficheros grandes no están en el repositorio: están en OneDrive.
