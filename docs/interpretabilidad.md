# Interpretabilidad del modelo U-Net: Seg-Grad-CAM, confianza y entropía

> **Fuente de los resultados:** notebook `interpretabilidad_unet.ipynb` (ejecución en Colab con GPU CUDA). Todas las cifras de este documento provienen de las salidas almacenadas en el notebook; los valores marcados como *derivados* se calcularon a partir de ellas sin reejecutar nada. Las figuras se encuentran en [`figuras/`](figuras/).

---

## 1. Introducción

Una red de segmentación semántica asigna una clase a cada píxel, y las métricas agregadas (IoU, Dice, exactitud) no indican **dónde** ni **con qué grado de certeza** se equivoca el modelo. El análisis de interpretabilidad complementa esas métricas con mapas espaciales de relevancia, confianza e incertidumbre, de modo que los errores puedan localizarse y relacionarse con tipos de cobertura y con zonas de transición entre clases.

Se utilizó el modelo **U-Net previamente entrenado** (`UNetCompacta`, pesos `unet_best.pth`), **sin reentrenar ni modificar sus parámetros**. La arquitectura es una variante compacta de la U-Net de Ronneberger et al. (2015): tres niveles de submuestreo, canales entre 32 y 256, convoluciones con relleno y normalización por lotes; en total 1,928,582 parámetros. La carga de pesos se realizó con coincidencia estricta de claves (sin claves faltantes ni inesperadas).

**Contexto experimental (según el notebook):**

- Conjunto de prueba reconstruido con la división original 70/15/15 (semilla 51) sobre 790 pares: 553 / 118 / **119 imágenes de prueba** de 256×256 px. El recuento de píxeles reales por clase coincide con el del notebook de entrenamiento.
- Entrada RGB normalizada con `/255`. Los códigos de clase originales no incluidos en las seis clases analizadas se mapean a `255` (ignorado) y no cuentan en las métricas.
- Las métricas recalculadas coinciden con las documentadas en el entrenamiento (tolerancia 1e-3).

| Clase | Píxeles reales (prueba) | % de píxeles válidos* | IoU | Dice |
|---|---:|---:|---:|---:|
| Árboles | 5,523,617 | 70.88 % | 0.8946 | 0.9443 |
| Pastizales | 646,891 | 8.30 % | 0.3577 | 0.5269 |
| Cultivos | 597,947 | 7.67 % | 0.6688 | 0.8015 |
| Zonas construidas | 363,532 | 4.66 % | 0.6154 | 0.7619 |
| Suelo desnudo / vegetación escasa | 9,925 | 0.13 % | 0.1778 | 0.3019 |
| Cuerpos de agua | 651,423 | 8.36 % | 0.9182 | 0.9574 |

\*Derivado de los recuentos (total de 7,793,335 píxeles válidos). Globales: **mIoU 0.6054 · mDice 0.7157 · exactitud global 0.8963** (media simple por clase). El coeficiente Dice, usado aquí como métrica, es la medida de solapamiento que Milletari et al. (2016) popularizaron como función de pérdida en segmentación.

> **Nota sobre «clases mayoritarias».** Solo *Árboles* es claramente mayoritaria (70.88 %). *Cuerpos de agua* (8.36 %) y *Zonas construidas* (4.66 %) tienen un peso similar o menor que *Pastizales* (8.30 %) y *Cultivos* (7.67 %). En este documento, «aciertos» se refiere a las clases con buen desempeño, no estrictamente a las más frecuentes.

---

## 2. Técnicas de interpretabilidad utilizadas

El notebook implementa tres técnicas; no se emplean otras (por ejemplo, no hay análisis de perturbaciones ni de calibración).

### 2.1 Seg-Grad-CAM

Adaptación de Grad-CAM (Selvaraju et al., 2017) a segmentación (Vinogradova et al., 2020). En esta implementación:

- El **puntaje** a explicar es la suma del logit de la clase objetivo sobre los píxeles **predichos** como esa clase (y válidos).
- Los gradientes del puntaje respecto de las activaciones de una capa se promedian espacialmente para obtener un peso por canal; el mapa es `ReLU(Σ pesos · activación)`, normalizado a [0, 1] y reescalado a 256×256.
- Si la clase no aparece en la predicción de la imagen, no se genera mapa.

Se aplicó en **dos capas**, ambas implementadas:

| Capa | Resolución nativa | Papel en el notebook |
|---|---|---|
| `dec1` | 256×256 (último bloque del decodificador, antes de la convolución 1×1 de salida) | Principal |
| `bottleneck` | 32×32 (256 canales) | Comparación |

**Consecuencia importante (indicada en el notebook):** como `dec1` alimenta directamente la convolución 1×1 de salida, su mapa equivale a `ReLU(logit − sesgo)` normalizado y **no depende de la región elegida**. El notebook lo verificó numéricamente en una imagen (clase Árboles; diferencia máxima 2.4×10⁻⁷). Por tanto, el mapa de `dec1` aporta poca información adicional respecto a la propia predicción del logit. `bottleneck` sí depende de la región (los gradientes atraviesan el decodificador), pero su resolución de 32×32 produce mapas gruesos.

Como medida cuantitativa auxiliar, el notebook calcula la **masa Grad-CAM dentro de la región predicha**: fracción de la suma del mapa que cae sobre los píxeles predichos como la clase analizada.

### 2.2 Mapa de confianza (softmax)

Confianza = valor máximo del softmax de los logits por píxel. Con seis clases, el mínimo posible es 1/6 ≈ 0.167. Indica cuánta probabilidad concentra la clase predicha, no si esta es correcta.

### 2.3 Mapa de entropía normalizada

Entropía de Shannon (1948) de la distribución softmax, dividida por log 6: H = −Σ p·log p / log 6. Vale 0 si toda la masa está en una clase y 1 si el reparto es uniforme. Mide la dispersión de la distribución de probabilidades, no la existencia de error.

---

## 3. Análisis de aciertos

**Criterio de selección (código del notebook):** para cada clase se toma la imagen de **mayor IoU de esa clase** entre las que la contienen en al menos el 10 % de la imagen real y la predicen en ≥ 50 px. Estos ejemplos son, por construcción, los mejores casos y **no son representativos** del conjunto de prueba. *Cultivos* no tiene figura dedicada.

En las métricas de cada ejemplo, «% real» y «% predicho» son porcentajes de los píxeles válidos de la imagen; la confianza y la entropía medias se calculan sobre los píxeles predichos como la clase analizada.

### 3.1 Árboles — imagen de prueba 782

| IoU | % real | % predicho | Conf. media | Entropía media | Masa CAM `dec1` / `bottleneck` |
|---:|---:|---:|---:|---:|---:|
| 0.974 | 94.2 % | 96.0 % | 0.989 | 0.020 | 99.6 % / 99.2 % |

![Acierto en la clasificación de árboles (imagen 782)](figuras/acierto_arboles.png)

**Figura 1.** Acierto en Árboles. Fila superior: imagen, Ground Truth, predicción y TP/FP/FN de la clase. Fila inferior: Seg-Grad-CAM en `dec1` y `bottleneck`, confianza y entropía.

**Qué muestra:**

- La predicción reproduce casi toda la máscara real. Los FP (magenta) son manchas pequeñas dispersas; según la comparación visual con el Ground Truth, coinciden con pequeños parches de Pastizales etiquetados que el modelo asigna a Árboles. Los FN se concentran en la esquina inferior izquierda (zona de cultivos y construido).
- Entre los píxeles reales de Árboles, los destinos de error más frecuentes (Pastizales y Zonas construidas) están por debajo del 0.5 % cada uno (el notebook los imprime redondeados a 0 %).
- La confianza es prácticamente uniforme y alta en el interior del bosque; desciende en los contornos de los parches y en la esquina inferior izquierda, donde la entropía también aumenta.
- `dec1` es alto de forma amplia sobre el dosel y bajo en la esquina de agua (arriba a la derecha) y en la inferior izquierda; `bottleneck` presenta focos más contrastados y bloques gruesos (32×32), también bajos en esas esquinas. Dado que `dec1` ≈ logit de la clase (sección 2.1), su extensión sobre todo el bosque refleja el puntaje de la clase y no una característica concreta.
- La confianza en los FP (0.859) y en los FN (0.630) es menor que en los TP (0.992), aunque en los FP sigue siendo elevada.

### 3.2 Cuerpos de agua — imagen de prueba 329

| IoU | % real | % predicho | Conf. media | Entropía media | Masa CAM `dec1` / `bottleneck` |
|---:|---:|---:|---:|---:|---:|
| 0.997 | 74.7 % | 74.6 % | 0.996 | 0.011 | 99.8 % / 37.9 % |

![Acierto en la clasificación de cuerpos de agua (imagen 329)](figuras/acierto_agua.png)

**Figura 2.** Acierto en Cuerpos de agua. Mismos paneles que la Figura 1.

**Qué muestra:**

- Los únicos errores visibles son franjas finas de FN (cian) a lo largo de la línea de costa. Los destinos de error (Árboles, Pastizales) son inferiores al 0.5 %.
- Confianza ≈ 0.996 y entropía próxima a 0 en el interior del agua. Hay una línea delgada de menor confianza y mayor entropía siguiendo la costa, y valores de mayor incertidumbre en el sector terrestre de clases mezcladas (izquierda).
- `dec1` es uniformemente alto sobre el agua y cae de forma abrupta en la orilla. `bottleneck` se comporta de otro modo: es bajo en el interior del agua y se concentra cerca de la línea de costa, por lo que solo el 37.9 % de su masa cae dentro de la región predicha.

### 3.3 Zonas construidas — imagen de prueba 198

| IoU | % real | % predicho | Conf. media | Entropía media | Masa CAM `dec1` / `bottleneck` |
|---:|---:|---:|---:|---:|---:|
| 0.838 | 57.8 % | 64.6 % | 0.904 | 0.162 | 93.0 % / 72.9 % |

![Acierto en la clasificación de zonas construidas (imagen 198)](figuras/acierto_zonas_construidas.png)

**Figura 3.** Acierto en Zonas construidas. Mismos paneles que la Figura 1.

**Qué muestra:**

- El modelo **sobreestima** la clase (64.6 % predicho frente a 57.8 % real). Los FP aparecen sobre el mosaico fino de edificación y vegetación y en los bordes de la zona portuaria; también hay FN en los contornos.
- Entre los píxeles reales de la clase, los destinos de error principales son Árboles (3 %) y Cuerpos de agua (1 %).
- Es el acierto con mayor incertidumbre de los tres: entropía media 0.162 frente a 0.020 (Árboles) y 0.011 (agua). La entropía se concentra en los contornos del puerto y en el tejido urbano-vegetal.
- `dec1` es alto sobre la superficie construida, con textura fina que sigue el patrón de calles y edificios, y bajo en el agua y las masas de bosque. `bottleneck`, más grueso, destaca en la zona urbana del sector norte y es débil en el agua y en el bosque del sur.

---

## 4. Análisis de fallos

**Criterio de selección (código del notebook):** para cada clase se toma la imagen de **menor IoU de esa clase** entre las que la contienen en el Ground Truth (≥ 2 %, relajado a 0.5 % y 0.1 %) y la predicen en ≥ 50 px. En *Suelo desnudo* el umbral de 2 % tuvo que relajarse (la imagen elegida contiene 1.0 %). El notebook advierte que, con pocos píxeles, el IoU por imagen es ruidoso.

### 4.1 Suelo desnudo / vegetación escasa — imagen de prueba 197

| IoU | % real | % predicho | Conf. media | Entropía media | Masa CAM `dec1` / `bottleneck` |
|---:|---:|---:|---:|---:|---:|
| 0.121 | 1.0 % | 0.2 % | 0.855 | 0.249 | 92 % / 2.5 % |

![Fallo en la segmentación de suelo desnudo (imagen 197)](figuras/fallo_suelo_desnudo.png)

**Figura 4.** Fallo en Suelo desnudo / vegetación escasa. Mismos paneles que la Figura 1.

**Distribución de errores:** en esta imagen, los píxeles reales de la clase se predicen como **Zonas construidas (66 %)** y **Cuerpos de agua (21 %)**. En todo el conjunto de prueba, el 62.1 % de los píxeles reales de la clase se predice como Zonas construidas y el 3.5 % como Cuerpos de agua; recall 27.9 % y precisión 32.9 %.

**Evidencia visual y numérica:**

- La clase se subestima: 1.0 % real frente a 0.2 % predicho. Solo se acierta una mancha pequeña en la parte superior de la imagen (TP, con algo de FP adyacente); los FN aparecen como tiras finas y puntos dispersos a lo largo de muelles y orillas.
- Los mapas de confianza y entropía no señalan el fallo de forma clara: la confianza media sobre los píxeles predichos es 0.855, y en los píxeles FN es 0.816 (en la clase que el modelo predijo en su lugar).
- `dec1` se concentra únicamente en la mancha predicha (como cabe esperar de su equivalencia con el logit). En `bottleneck`, el máximo visible está junto a esa mancha y hay focos débiles dispersos en la zona portuaria; solo el 2.5 % de su masa cae en la región predicha, aunque esta ocupa apenas el 0.2 % de los píxeles válidos.

**Hipótesis (no verificadas en el notebook):**

- Escasez de ejemplos: la clase representa el 0.13 % de los píxeles de prueba (9,925). El notebook no reporta su frecuencia en entrenamiento.
- Similitud visual en RGB entre superficies desnudas y superficies construidas, coherente con la confusión dominante hacia Zonas construidas.
- Predominio de estructuras finas cerca de límites, donde el IoU por imagen es especialmente sensible.

### 4.2 Pastizales — imagen de prueba 575

| IoU | % real | % predicho | Conf. media | Entropía media | Masa CAM `dec1` / `bottleneck` |
|---:|---:|---:|---:|---:|---:|
| 0.046 | 4.7 % | 1.3 % | 0.509 | 0.553 | 7 % / 2.7 % |

![Fallo en la segmentación de pastizales (imagen 575)](figuras/fallo_pastizales.png)

**Figura 5.** Fallo en Pastizales. Mismos paneles que la Figura 1.

**Distribución de errores:** en esta imagen, los píxeles reales de la clase se predicen como **Árboles (56 %)** y **Cultivos (31 %)**. En todo el conjunto de prueba, el 42.1 % se predice como Árboles y el 12.0 % como Cultivos; recall 42.8 % y precisión 68.5 %.

**Evidencia visual y numérica:**

- La clase se subestima (4.7 % real frente a 1.3 % predicho). Los FN son manchas extensas (cian) y los FP, pequeños.
- A diferencia del caso anterior, aquí el fallo sí coincide con alta incertidumbre: confianza media 0.509 y entropía media 0.553, con entropía elevada en el borde izquierdo (donde hay nubes en la imagen) y alrededor de los contornos de parcelas.
- `dec1` es bajo en casi toda la imagen y destaca en unos pocos focos pequeños. Como `dec1` ≈ `ReLU(logit − sesgo)` (sección 2.1), que solo el 7 % de la masa quede dentro de los píxeles predichos como Pastizales implica que la mayor parte del puntaje positivo de la clase se encuentra en píxeles donde finalmente gana otra clase. `bottleneck` es grueso y también tiene poca masa dentro de la región (2.7 %).

**Hipótesis (no verificadas en el notebook):**

- Similitud espectral y de textura en RGB con Árboles y Cultivos, coherente con las dos confusiones dominantes.
- Mosaico de parcelas pequeñas y límites ambiguos entre cobertura herbácea, cultivo y arbolado.
- Posible efecto de las nubes y sombras presentes en la imagen sobre la confianza.
- Ambigüedad en la etiqueta de referencia en las transiciones entre estas clases.

---

## 5. Análisis de incertidumbre

### 5.1 Panorama general

Sobre todo el conjunto de prueba (píxeles válidos):

| Grupo | Píxeles | Confianza media | Entropía media |
|---|---:|---:|---:|
| Correctos | 6,985,526 | 0.9389 | 0.0962 |
| Incorrectos | 807,809 | 0.7004 | 0.3752 |

Los píxeles con confianza ≥ 0.9 son el 74.4 % de los válidos y tienen una exactitud del 97.8 % en ese grupo.

![Confianza y entropía en las primeras cuatro imágenes de prueba](figuras/confianza_entropia_general.png)

**Figura 6.** Imagen original, predicción, confianza y entropía para las **primeras cuatro imágenes de prueba (idx 691, 563, 413, 572), sin selección**. No incluye Ground Truth, por lo que no permite evaluar la corrección de cada predicción.

### 5.2 Regiones de confianza alta y reducida

- **Confianza elevada:** interiores homogéneos de bosque y de agua (Figuras 1, 2 y 6), donde la entropía es cercana a 0.
- **Confianza reducida y mayor entropía:** parches pequeños de clases minoritarias, trazados lineales finos como caminos (imagen 691 en la Figura 6), contornos de cultivos o zonas construidas (imágenes 413 y 572) y zonas con nubes o sombras (imagen 563, donde la reducción es moderada).
- La imagen 575 (Figura 5) ilustra el extremo opuesto a los interiores homogéneos: confianza media 0.509 y entropía media 0.553 sobre los píxeles predichos como Pastizales, con incertidumbre extendida y no solo en contornos.

### 5.3 Comportamiento en los límites entre clases

El notebook define una **banda de transición** como los píxeles a ≤ 2 px de un cambio de clase en el Ground Truth y la compara con el «interior» (píxeles válidos fuera de toda banda) de las mismas imágenes, sin suponer a priori que los bordes sean más inciertos.

| Transición | Imágenes | Píxeles en banda | Entropía banda / interior | Confianza banda / interior | Error banda / interior | % imágenes con más entropía en banda |
|---|---:|---:|---:|---:|---:|---:|
| Árboles ↔ Pastizales | 119 | 983,074 | 0.289 / 0.063 | 0.778 / 0.963 | 0.359 / 0.024 | 100 % |
| Cultivos ↔ Suelo desnudo | 27 | 779 | 0.316 / 0.112 | 0.798 / 0.934 | 0.700 / 0.046 | 92.6 % |
| Cuerpos de agua ↔ Vegetación | 112 | 154,477 | 0.241 / 0.060 | 0.833 / 0.966 | 0.274 / 0.023 | 95.5 % |
| Zonas construidas ↔ Vegetación | 109 | 637,823 | 0.338 / 0.064 | 0.748 / 0.963 | 0.314 / 0.024 | 98.2 % |
| **Cualquier transición** | 119 | 1,980,025 | 0.306 / 0.063 | 0.770 / 0.963 | 0.337 / 0.024 | 100 % |

**Lectura:** en las cuatro transiciones evaluadas, la entropía media es mayor, la confianza menor y la tasa de error más alta en la banda que en el interior. Esta evidencia es experimental y se limita a estas transiciones, a este ancho de banda y a este conjunto de prueba. Dos matices:

- *Cultivos ↔ Suelo desnudo* se basa en solo 779 píxeles de banda en 27 imágenes; su respaldo estadístico es bajo.
- Los porcentajes de la última columna indican en cuántas imágenes la entropía media de la banda supera la del interior; no miden la magnitud del efecto.

![Incertidumbre en los límites entre clases](figuras/incertidumbre_bordes.png)

**Figura 7.** Un ejemplo por transición (imágenes 147, 195, 11 y 194), elegido como la imagen con más píxeles de transición de cada tipo (no al azar). El contorno blanco marca la banda de ±2 px del Ground Truth. Los valores entre paréntesis en los títulos (redondeados a dos decimales) son banda · interior.

| Transición (imagen) | Confianza banda · interior | Entropía banda · interior |
|---|---:|---:|
| Árboles ↔ Pastizales (147) | 0.79 · 0.94 | 0.25 · 0.09 |
| Cultivos ↔ Suelo desnudo (195) | 0.96 · 0.94 | 0.11 · 0.11 |
| Cuerpos de agua ↔ Vegetación (11) | 0.85 · 0.98 | 0.21 · 0.03 |
| Zonas construidas ↔ Vegetación (194) | 0.74 · 0.89 | 0.32 · 0.17 |

**Excepción visible:** en la imagen 195 (*Cultivos ↔ Suelo desnudo*) la banda no muestra más entropía que el interior (0.11 en ambos) y su confianza es incluso ligeramente mayor (0.96 frente a 0.94), aunque el agregado de esa transición sí muestra un aumento. Un ejemplo individual puede no reflejar la tendencia general.

### 5.4 Confianza frente a exactitud

- Los errores tienen en promedio menor confianza (0.700 frente a 0.939) y mayor entropía (0.375 frente a 0.096).
- Aun así, **el 15.9 % de los errores ocurre con confianza ≥ 0.9** (≈ 128,000 píxeles, derivado). La confianza discrimina en promedio, pero no es una garantía individual de acierto.
- Dos fallos con comportamientos distintos: en *Pastizales* (imagen 575) la baja confianza y alta entropía acompañan al error; en *Suelo desnudo* (imagen 197) los píxeles FN conservan una confianza media de 0.816 y los FP de 0.725, de modo que la incertidumbre señala el fallo solo de forma parcial.

---

## 6. Comparación entre aciertos y fallos

| Tipo | Imagen | Clase | IoU (imagen) | % real | % predicho | Conf. media | Entropía media |
|---|---:|---|---:|---:|---:|---:|---:|
| Acierto | 782 | Árboles | 0.974 | 94.2 % | 96.0 % | 0.989 | 0.020 |
| Acierto | 329 | Cuerpos de agua | 0.997 | 74.7 % | 74.6 % | 0.996 | 0.011 |
| Acierto | 198 | Zonas construidas | 0.838 | 57.8 % | 64.6 % | 0.904 | 0.162 |
| Fallo | 197 | Suelo desnudo / veg. escasa | 0.121 | 1.0 % | 0.2 % | 0.855 | 0.249 |
| Fallo | 575 | Pastizales | 0.046 | 4.7 % | 1.3 % | 0.509 | 0.553 |

Los IoU de la tabla corresponden a **una sola imagen** elegida por criterio de máximo o mínimo IoU; los IoU globales por clase están en la sección 1.

**Diferencias observadas:**

- **Relación entre métricas.** De los aciertos a los fallos, la confianza media baja y la entropía media sube, salvo en Suelo desnudo, que tiene una confianza (0.855) superior a la de Zonas construidas en su acierto menor (0.904 vs. 0.855 no se invierte, pero la diferencia es pequeña pese a un IoU de 0.121 frente a 0.838). Es decir, la confianza media por sí sola no distingue bien ese fallo.
- **Cobertura de la clase.** En los aciertos, el % predicho es cercano al real (Árboles, agua) o lo sobreestima (Zonas construidas). En ambos fallos la clase se **subestima**: el modelo predice entre un cuarto y un quinto de lo real (0.2 % vs. 1.0 %; 1.3 % vs. 4.7 %).
- **Frecuencia no explica todo el contraste.** Pastizales y Cuerpos de agua tienen un peso casi igual en prueba (8.30 % y 8.36 %), pero IoU globales muy distintos (0.358 y 0.918). El desbalance explica con más verosimilitud el caso de Suelo desnudo (0.13 %), pero no por sí solo el de Pastizales. La confusión de Pastizales con Árboles (42.1 %) y Cultivos (12.0 %) sugiere un problema de separabilidad entre clases de vegetación, que sigue siendo una hipótesis.
- **Clases mayoritarias frente a minoritarias.** Árboles (70.88 %) logra IoU 0.895; las dos clases peor segmentadas, Suelo desnudo (0.178) y Pastizales (0.358), son las que presentan los mayores errores de confusión con clases vecinas.
- **Grad-CAM.** En los aciertos, la masa de `dec1` dentro de la región predicha es ≥ 93 %; en los fallos, 92 % (Suelo desnudo, región diminuta) y 7 % (Pastizales). En `bottleneck` el rango global fue 3 %–99 % (Figuras 1–5). Dada la equivalencia de `dec1` con el logit, estas cifras describen la coherencia entre el puntaje de la clase y la predicción final más que una explicación independiente.

---

## 7. Limitaciones del análisis

- **Grad-CAM no demuestra causalidad.** Muestra qué activaciones respaldan el logit de una clase en una región (Selvaraju et al., 2017), no qué características usó o «aprendió» la red.
- **`dec1` es casi redundante con el logit** (sección 2.1), y `bottleneck` tiene resolución de 32×32. Solo se analizaron estas dos capas; no se examinaron `dec2` ni `dec3`.
- **Confianza elevada no garantiza acierto:** el 15.9 % de los errores ocurre con confianza ≥ 0.9. No se evaluó la calibración del softmax.
- **La entropía mide dispersión de probabilidades, no error** (Shannon, 1948). Los píxeles correctos también tienen entropía no nula (media 0.096), y un error puede presentar baja entropía (por ejemplo, los FN de la imagen 197).
- **Entrada RGB:** no hay evidencia para atribuir al modelo el uso de información espectral específica ni de bandas NIR/SWIR, y las bandas visibles pueden ser insuficientes para separar coberturas parecidas (pastizal, cultivo, arbolado; suelo desnudo, superficie construida). Esto último es una hipótesis compatible con las confusiones observadas, no un resultado demostrado.
- **Ejemplos no representativos y métricas ruidosas:** las figuras de aciertos y fallos se eligieron por IoU máximo o mínimo; en clases con pocos píxeles el IoU por imagen es ruidoso. Se analizó una única ejecución, un único modelo y un único conjunto de prueba (119 imágenes), sin intervalos de confianza.
- **Banda de transición:** se define en píxeles de imagen alrededor de las transiciones del Ground Truth; no se atribuye a la resolución espacial de un sensor porque el notebook original no la documenta. La lectura de qué texturas, tonos o contornos resaltan los mapas es cualitativa y no está automatizada.

---

## 8. Conclusiones y oportunidades de mejora

### 8.1 Principales hallazgos

- **Rendimiento desigual por clase:** mejores IoU en Cuerpos de agua (0.918) y Árboles (0.895); peores en Suelo desnudo / vegetación escasa (0.178) y Pastizales (0.358). mIoU 0.605, mDice 0.716, exactitud global 0.896.
- **Pastizales:** recall 42.8 % y precisión 68.5 %; el 42.1 % de sus píxeles reales se predice como Árboles y el 12.0 % como Cultivos. En la imagen 575 el fallo se acompaña de alta incertidumbre (confianza 0.509, entropía 0.553).
- **Suelo desnudo:** solo el 0.13 % de los píxeles de prueba; recall 27.9 % y precisión 32.9 %; el 62.1 % de sus píxeles reales se predice como Zonas construidas. En la imagen 197 la confianza se mantiene alta pese al fallo.
- **Bordes:** en las cuatro transiciones evaluadas, la entropía y el error son mayores y la confianza menor en la banda que en el interior (entropía 0.306 frente a 0.063; error 33.7 % frente a 2.4 %). Un ejemplo individual (imagen 195) no sigue esa tendencia.
- **Confianza ≠ exactitud:** el 15.9 % de los errores tiene confianza ≥ 0.9.
- **Seg-Grad-CAM:** útil para ver dónde se apoya el puntaje de una clase, pero `dec1` replica el logit y `bottleneck` es grueso; no permite concluir sobre causas de error.

### 8.2 Mejoras ya implementadas

- El entrenamiento original combina **entropía cruzada y Dice** (según lo indicado en el notebook de interpretabilidad), lo que ya aborda parcialmente el desbalance.

### 8.3 Propuestas futuras (**no implementadas**)

- **Aumentación dirigida** para Pastizales y Suelo desnudo (por ejemplo, sobremuestreo de recortes que contengan estas clases).
- **Funciones de pérdida sensibles al desbalance o a los bordes**, como Focal Loss o Boundary Loss.
- **Bandas multiespectrales NIR/SWIR**, si se dispone de datos compatibles, para mejorar la separación entre coberturas vegetales y entre suelo desnudo y superficie construida.
- **Técnicas especializadas para bordes**, con evaluación específica por banda de transición, dado el aumento de error observado.
- **Interpretabilidad ampliada:** analizar capas intermedias (`dec2`, `dec3`) y evaluar la calibración de las probabilidades.

---

## Referencias

Milletari, F., Navab, N., & Ahmadi, S.-A. (2016). V-Net: Fully convolutional neural networks for volumetric medical image segmentation. En *2016 Fourth International Conference on 3D Vision (3DV)* (pp. 565–571). IEEE. https://doi.org/10.1109/3DV.2016.79

Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: Convolutional networks for biomedical image segmentation. En N. Navab, J. Hornegger, W. M. Wells, & A. F. Frangi (Eds.), *Medical Image Computing and Computer-Assisted Intervention – MICCAI 2015* (pp. 234–241). Springer. https://doi.org/10.1007/978-3-319-24574-4_28

Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. En *Proceedings of the IEEE International Conference on Computer Vision (ICCV)* (pp. 618–626). IEEE. https://doi.org/10.1109/ICCV.2017.74

Shannon, C. E. (1948). A mathematical theory of communication. *The Bell System Technical Journal, 27*(3), 379–423. https://doi.org/10.1002/j.1538-7305.1948.tb01338.x

Vinogradova, K., Dibrov, A., & Myers, G. (2020). Towards interpretable semantic segmentation via gradient-weighted class activation mapping. *Proceedings of the AAAI Conference on Artificial Intelligence, 34*(10), 13943–13944.
