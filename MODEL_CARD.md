# Model Card: UNetCompacta — Segmentación Semántica Satelital

## 1. Detalles del Modelo
* **Desarrollador:** Jorge Loza Olvera (`221756709`) — Licenciatura en Inteligencia Artificial y Ciencia de los Datos, Centro Universitario de Guadalajara (UDG).
* **Fecha y versión:** Diciembre 2026 — `v1.0-final`.
* **Arquitectura:** `UNetCompacta` (U-Net simétrica de 3 niveles de codificación `[32, 64, 128]`, bottleneck de `256` canales y reconstrucción mediante `ConvTranspose2d` con *skip connections*). Total de parámetros: **1,928,582**.
* **Entradas y salidas:**
  * **Entrada:** Tensor RGB de imagen satelital `256 × 256 × 3` (resolución espacial de 10 m/píxel, equivalente a Sentinel-2).
  * **Salida:** Tensor de logits `256 × 256 × 6` correspondiente a las 6 clases activas de cobertura terrestre (*Árboles, Pastizales, Cultivos, Zonas construidas, Suelo desnudo, Cuerpos de agua*) más la clase de fondo/sin etiqueta.
* **Licencia:** Código y pesos bajo licencia del repositorio; entrenado sobre datos derivados de **ESA WorldCover / Sentinel-2** (`CC BY 4.0`).

---

## 2. Usos Previstos y Usos No Previstos

### Usos Previstos (Primarios)
* **Monitoreo territorial y ambiental en Jalisco:** Apoyo a dependencias gubernamentales e instituciones públicas (como **INEGI**, **CONAFOR** y el **Gobierno del Estado de Jalisco**) para análisis exploratorio de cobertura vegetal, expansión de mancha urbana, seguimiento estacional de cultivos y detección macroscópica de cambios en cuerpos de agua.
* **Prototipado de inferencia en tiempo real:** Procesamiento ágil de flujos de imágenes o video satelital a escala de 10 m/píxel en entornos con recursos computacionales limitados.

### Usos No Previstos (Fuera de Alcance)
* **Catastro legal, peritajes o delimitación de propiedad privada:** La resolución de 10 metros por píxel no permite identificar linderos precisos, edificaciones individuales pequeñas ni infraestructura vial menor con validez jurídica.
* **Vigilancia o identificación de personas/vehículos:** El modelo es técnicamente incapaz de resolver objetos sub-métricos (personas, rostros o vehículos) y no debe emplearse para tareas de seguridad pública o rastreo individual.
* **Toma de decisiones automatizada sin supervisión:** No debe utilizarse como única fuente para emitir sanciones ambientales, declaratorias de deforestación o asignación automática de subsidios agrícolas sin validación de expertos en percepción remota o verificación en campo.
* **Imágenes de dron o sensores de distinta altitud:** El modelo está calibrado exclusivamente para recortes satelitales nadir a 10 m/píxel (`256 × 256`); su uso directo en tomas aéreas de baja altura o ángulos oblicuos degradará severamente su precisión.

---

## 3. Evaluación Cuantitativa y Desempeño por Subgrupo
Evaluado sobre el conjunto de prueba aislado (15% del dataset, `15 lotes` de tamaño 8, sin aumento de datos) en GPU NVIDIA Tesla T4:

* **Test Loss:** `0.7769`
* **mIoU Global:** `0.6181`
* **mDice Global:** `0.7303`

### Desempeño Desagregado y Brechas Detectadas
| Categoría / Subgrupo | IoU | Dice | Estado de Desempeño |
| :--- | :---: | :---: | :--- |
| **Clases mayoritarias** (*Árboles, Agua, Cultivos, Zonas construidas*) | Alto | Alto | Delimitación consistente gracias a su alta representación de píxeles. |
| **Pastizales (*Grassland*)** | `0.39` | `0.56` | Confusión frecuente en bordes con cultivos y áreas boscosas dispersas. |
| **Suelo desnudo / veg. escasa** | `0.21` | `0.34` | Clase crítica minoritaria (0.18% de los píxeles originales); alta tasa de falsos negativos. |

---

## 4. Sesgos Identificados, Limitaciones y Mitigaciones

### Sesgos y Limitaciones Técnicas
1. **Sesgo de distribución de clases (Desbalance extremo):** El conjunto de entrenamiento está fuertemente sesgado hacia zonas boscosas (*Árboles* representa el **70.62%** de los píxeles totales), mientras que ecosistemas áridos, matorrales (`0.00%`) o zonas de alta montaña (`0.00%`) están subrepresentados o ausentes.
2. **Sesgo geográfico de dominio:** El repositorio público `nikolkoo/SatelliteSegmentation` no incluye metadatos de coordenadas geográficas individuales (`lat/lon`) ni biomas específicos. Por ello, los patrones espectrales aprendidos pueden reflejar regiones templadas o europeas/globales que difieren de la estacionalidad semiárida o tropical seca del occidente de México (Jalisco).
3. **Desfase temporal sensor-etiqueta:** Las etiquetas de ESA WorldCover representan un compuesto anual, mientras que las imágenes RGB de Sentinel-2 corresponden a una fecha puntual, generando ruido en parcelas agrícolas que cambian entre temporada de lluvia y estiaje.

### Mitigaciones Aplicadas y Recomendadas
* **Mitigación aplicada en entrenamiento (Aumentación Dirigida en 3 Niveles):** Para contrarrestar el sesgo hacia clases dominantes sin provocar fuga de datos, se implementó un pipeline de aumentación escalado por clase exclusivamente en el `TrainLoader` (ampliando el set de entrenamiento a **1,664 muestras**), aplicando transformaciones geométricas agresivas (recortes con escala `0.50–1.0`, rotaciones afines $\pm 10^\circ$) y fotométricas (variación de brillo/contraste/tono, desenfoque atmosférico y ruido de sensor) específicamente sobre las imágenes con presencia de *Suelo desnudo* y *Pastizales*.
* **Mitigación aplicada en función de pérdida:** Enmascaramiento de píxeles sin etiqueta (`ID 0`) y bordes de relleno (`255`) para evitar que el modelo aprenda patrones artificiales en zonas sin validez cartográfica.
* **Mitigación operativa recomendada para despliegue:** Implementar un **umbral de confianza ajustable** en la aplicación en tiempo real para filtrar predicciones inciertas y exigir calibración (*fine-tuning*) con recortes georreferenciados locales de Jalisco antes de su uso institucional.