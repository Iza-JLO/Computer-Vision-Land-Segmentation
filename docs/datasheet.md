# Datasheet: Conjunto de Datos de Segmentación Satelital (ESA WorldCover / Sentinel-2)

Este documento describe la procedencia, estructura, distribución estadística, auditoría de calidad y limitaciones del conjunto de datos utilizado para entrenar y evaluar el modelo `UNetCompacta` de segmentación semántica de cobertura terrestre.

---

## 1. Motivación y Selección del Conjunto de Datos

* **Propósito y usuario real:** El conjunto de datos fue seleccionado para desarrollar un prototipo funcional de monitoreo automatizado de cobertura terrestre orientado a instituciones públicas del estado de Jalisco y dependencias gubernamentales de México (como **INEGI**, **CONAFOR** y el **Gobierno del Estado de Jalisco**), con aplicaciones en planificación territorial, seguimiento estacional de cultivos/vegetación y detección de cambios en el uso de suelo.
* **Justificación de representatividad:** El producto **ESA WorldCover** proporciona cartografía de cobertura terrestre a una resolución espacial de **10 metros por píxel** derivada de sensores **Sentinel-2** (ópticos multiespectrales) y **Sentinel-1** (radar SAR). Esta resolución permite distinguir con claridad estructuras críticas para la gestión territorial —como zonas urbanas (*Built-up*), parcelas agrícolas (*Cropland*), masas forestales (*Tree cover*), pastizales (*Grassland*) y cuerpos de agua (*Permanent water bodies*)— manteniendo un balance adecuado entre detalle espacial y peso computacional para inferencia en tiempo real sobre recortes de `256x256` píxeles.

---

## 2. Composición, Origen y Licencia

* **Repositorio utilizado:** [`nikolkoo/SatelliteSegmentation`](https://huggingface.co/datasets/nikolkoo/SatelliteSegmentation) en Hugging Face.
* **Fuentes primarias:**
  1. **Imágenes de entrada:** Capturas ópticas RGB derivadas de **Sentinel-2 L2A**, obtenidas a través de *Microsoft Planetary Computer (STAC)*.
  2. **Máscaras de segmentación:** Mapas categóricos derivados de **ESA WorldCover** (productos globales 2020/2021).
* **Licencia y atribución:** Tanto el repositorio derivado en Hugging Face como los productos originales de ESA WorldCover se distribuyen bajo la licencia **Creative Commons Attribution 4.0 International (CC BY 4.0)**. Su uso exige citar las fuentes originales de Copernicus/ESA WorldCover y el repositorio empaquetado.
* **Especificaciones técnicas de las muestras:**
  * **Volumen total:** 790 pares de imagen satelital y máscara de segmentación.
  * **Dimensiones:** `256 × 256` píxeles (canales RGB en imágenes; máscara monocanal de enteros por clase).
  * **Resolución espacial:** 10 metros por píxel (equivalente a un área de $2.56 \text{ km} \times 2.56 \text{ km}$ por recorte).
  * **Sistema de referencia espacial:** Coordenadas geográficas `EPSG:4326`.

### Referencias Oficiales
* Repositorio en Hugging Face: https://huggingface.co/datasets/nikolkoo/SatelliteSegmentation
* Acceso y licencia ESA WorldCover: https://esa-worldcover.org/en/data-access
* Manual técnico de usuario (PUM V1.0): https://esa-worldcover.s3.amazonaws.com/v100/2020/docs/WorldCover_PUM_V1.0.pdf
* Catálogo en Google Earth Engine: https://developers.google.com/earth-engine/datasets/catalog/ESA_WorldCover_v100

---

## 3. Proceso de Etiquetado y Representación por Subgrupos

### Proceso de Generación de Etiquetas
Las máscaras de referencia no provienen de un etiquetado manual píxel por píxel, sino de un **flujo de clasificación automatizada** desarrollado por el consorcio **ESA WorldCover**, el cual integra preprocesamiento radiométrico/atmosférico de series temporales de Sentinel-1 y Sentinel-2, extracción de características y modelos de aprendizaje automático para cartografía global. Posteriormente, el mapa resultante fue sometido a una **validación estadística y espacial independiente** a nivel global (alcanzando una exactitud global reportada de ~75% en la versión 2020 y 76.7% en la versión 2021).

### Representación Geográfica y Subgrupos
* **Limitación de metadatos espaciales:** Aunque ESA WorldCover posee cobertura mundial, la ficha pública del subconjunto `nikolkoo/SatelliteSegmentation` no incluye las coordenadas geográficas individuales, países ni biomas específicos de cada uno de los 790 recortes. En consecuencia, no es posible garantizar cobertura equitativa sobre todos los ecosistemas globales sin extraer los metadatos geográficos originales, lo cual constituye un sesgo potencial de dominio al aplicar el modelo directamente sobre regiones específicas de Jalisco sin calibración local.
* **Subgrupos temáticos de cobertura:** El dataset se estructura en categorías de cobertura terrestre con una marcada asimetría entre entornos forestales/agrícolas y zonas áridas o de alta montaña.

---

## 4. Distribución de Clases y Selección del Esquema Final

El análisis exploratorio sobre las 790 máscaras originales (51,773,440 píxeles en total) evidenció un desbalance extremo entre las 11 categorías base de ESA WorldCover:

| ID Original | Clase (ESA WorldCover) | Píxeles Totales | Porcentaje (%) | Imágenes con presencia | Decisión en el Proyecto |
| :---: | :--- | :---: | :---: | :---: | :--- |
| `0` | Sin etiqueta (*No data*) | 10,752 | 0.02% | 21 | Ignorada en pérdida (`ignore_index`) |
| `10` | Árboles (*Tree cover*) | 36,560,738 | 70.62% | 790 | **Clase activa 1** |
| `20` | Matorrales (*Shrubland*) | 1,626 | 0.00% | 25 | Excluida (representación nula) |
| `30` | Pastizales (*Grassland*) | 4,801,317 | 9.27% | 790 | **Clase activa 2** |
| `40` | Cultivos (*Cropland*) | 3,821,687 | 7.38% | 577 | **Clase activa 3** |
| `50` | Zonas construidas (*Built-up*) | 1,955,765 | 3.78% | 716 | **Clase activa 4** |
| `60` | Suelo desnudo / veg. escasa | 92,350 | 0.18% | 587 | **Clase activa 5** |
| `70` | Nieve y hielo (*Snow and ice*) | 49 | 0.00% | 15 | Excluida (representación nula) |
| `80` | Cuerpos de agua permanentes | 4,456,426 | 8.61% | 753 | **Clase activa 6** |
| `90` | Humedales herbáceos (*Wetland*) | 40,555 | 0.08% | 471 | Excluida (subrepresentada) |
| `100` | Musgos y líquenes (*Moss/lichen*) | 32,175 | 0.06% | 67 | Excluida (subrepresentada) |

### Estrategia ante el Desbalance
1. **Consolidación de clases:** Se conservaron las **6 clases con relevancia operativa y masa crítica de píxeles** (más la clase de fondo/sin etiqueta para el mapeo de tensores de 7 canales).
2. **Aumentación dirigida en 3 niveles:** Sobre el conjunto de entrenamiento (70% de los datos, ampliado a `1,664` muestras en 208 lotes de tamaño 8), se aplicó aumentación geométrica y fotométrica escalada según la presencia de clases minoritarias (*Nivel base*, *Nivel moderado* y *Nivel intenso* para *Suelo desnudo* y *Pastizales*).

---

## 5. Auditoría Manual de Calidad de Etiquetas (20 Muestras)

Para verificar la fidelidad espacial entre las imágenes RGB de Sentinel-2 y las máscaras derivadas de ESA WorldCover, se realizó una inspección visual directa superponiendo ambas capas en una muestra aleatoria de **20 pares imagen-máscara** (ver gráfica de inspección en `docs/figuras/auditoria_20_muestras.jpeg`)

![Inspección visual de 20 muestras con máscara solapada](figuras/auditoria_1-10_muestras.jpeg)

### Resultados de la Inspección y Tratamiento Aplicado
* **Porcentaje de muestras con discrepancias detectadas:** Varias imagenes presentaron imprecisiones menores en los bordes de transición (por ejemplo, caminos estrechos dentro de zonas boscosas o límites difusos entre pastizal y suelo desnudo debido a la resolución de 10 m/píxel y al desfase temporal entre la captura óptica RGB y el compuesto anual de WorldCover), así como píxeles aislados sin etiqueta (`ID 0`).
* **Tratamiento y corrección:**
  * No se reetiquetaron manualmente los polígonos originales para preservar la integridad cartográfica estándar del producto ESA WorldCover y evitar introducir sesgos de anotación humana sin verificación en campo.
  * Para mitigar el impacto de píxeles sin etiqueta (`ID 0`) y bordes de relleno tras transformaciones afines (`valor 255`), se configuró la función de pérdida para **enmascarar e ignorar dichos píxeles durante el cálculo de gradientes**, evitando que el modelo penalice regiones sin validez cartográfica.

---

## 6. Privacidad y Datos Personales

Dado que las imágenes provienen de sensores satelitales **Sentinel-2** con una resolución espacial de **10 metros por píxel**, resulta físicamente imposible identificar rostros humanos, placas vehiculares o información personal identificable (PII). El conjunto de datos no contiene datos sensibles de personas y cumple íntegramente con las políticas de uso abierto de Copernicus.