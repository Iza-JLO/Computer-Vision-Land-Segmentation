# Segmentación Semántica de Cobertura Terrestre en Imágenes Satelitales

## Deep Learing para Visión de Computadoras

## 1. Problema y Usuario Real
El monitoreo continuo del uso de suelo y la evolución territorial requiere herramientas automatizadas capaces de procesar imágenes satelitales de forma ágil. Este proyecto implementa un modelo de segmentación semántica para identificar distintos tipos de cobertura terrestre a partir de imágenes satelitales ópticas.

**Usuarios previstos:** Instituciones públicas del estado de Jalisco y dependencias gubernamentales como el **INEGI**, **CONAFOR** y el **Gobierno del Estado de Jalisco**, enfocado en aplicaciones de planificación ciudadana, monitoreo de cambios en el terreno a lo largo de distintas épocas del año y análisis de evolución temporal del territorio.

---

## 2. Integrantes
* **Jorge Loza Olvera** — Código: `221756709` (Licenciatura en Inteligencia Artificial y Ciencia de los Datos)

---

## 3. Conjunto de Datos
El proyecto utiliza el conjunto de datos [`nikolkoo/SatelliteSegmentation`](https://huggingface.co/datasets/nikolkoo/SatelliteSegmentation) alojado en Hugging Face, derivado de los productos globales **ESA WorldCover (Sentinel-2 / Copernicus)** con una resolución espacial de 10 metros por píxel y recortes de `256x256` píxeles.

* **Total de muestras originales:** 790 imágenes y 790 máscaras de segmentación.
* **Clases utilizadas:** Aunque el dataset original contiene 11 categorías (con clases prácticamente inexistentes en la muestra como nieve/hielo o matorrales), para este proyecto se filtraron y entrenaron las **6 clases principales** (más la clase de fondo/sin etiqueta):
  1. Árboles (*Tree cover*)
  2. Pastizales (*Grassland*)
  3. Cultivos (*Cropland*)
  4. Zonas construidas (*Built-up*)
  5. Suelo desnudo / vegetación escasa (*Bare / sparse vegetation*)
  6. Cuerpos de agua permanentes (*Permanent water bodies*)
* **Partición, prevención de fuga y tamaño final tras aumentación:** Se ignoró la partición original de Hugging Face y se redistribuyó el dataset en proporciones **70% entrenamiento (~553 imgs) / 15% validación (~118 imgs) / 15% prueba (~119 imgs)**. Para evitar fuga de datos (*data leakage*), el aumento de datos se aplicó exclusivamente sobre el conjunto de entrenamiento una vez cargado en los `DataLoaders` (`batch_size = 8`):
  * **Train Loader (post-aumentación):** `208 lotes` = **1,664 imágenes** (~3x el tamaño original de entrenamiento).
  * **Validation Loader:** `15 lotes` = **~118 imágenes** (sin aumento).
  * **Test Loader:** `15 lotes` = **~119 imágenes** (sin aumento).
* **Estrategia de Aumentación Dirigida (3 niveles):** Se diseñó un esquema de transformaciones geométricas (aplicadas conjuntamente a imagen y máscara con interpolación `NEAREST` y relleno `255` en máscara) y fotométricas (solo a la imagen) escaladas según la presencia de clases minoritarias:
  * **Nivel base (imágenes sin clases minoritarias objetivo):** Volteos horizontales/verticales ($p=0.5$), rotaciones ortogonales de grupo diedral ($0^\circ, 90^\circ, 180^\circ, 270^\circ$) y `ColorJitter` leve (brillo/contraste $0.15$, saturación $0.10$).
  * **Nivel moderado (clases minoritarias intermedias):** Grupo diedral + recortes con zoom suave (`RandomResizedCrop`, escala $0.70\text{–}1.0$, $p=0.4$), `ColorJitter` ($0.20/0.15$) y desenfoque gaussiano leve (`GaussianBlur`, $p=0.15$) simulando neblina atmosférica.
  * **Nivel intenso (clases críticas: *Suelo desnudo* y *Pastizales*):** Grupo diedral + `RandomResizedCrop` agresivo (escala $0.50\text{–}1.0$) o rotación afín libre ($\pm 10^\circ$ con escala $\ge 1.16$ para evitar esquinas vacías), `ColorJitter` ($0.25/0.20$, tono $0.02$), `GaussianBlur` ($p=0.25$) e inyección de ruido gaussiano de sensor ($\sigma \in [0.005, 0.02]$, $p=0.30$).

**Documentación detallada:** Consulta el análisis completo, distribución de píxeles y revisión de calidad en [`docs/datasheet.md`](docs/datasheet.md).

---

## 4. Arquitectura y Justificación

### Diagrama de la Arquitectura (`UNetCompacta`)
El modelo implementa una U-Net simétrica de 3 niveles de profundidad (`1,928,582` parámetros), diseñada con bloques de doble convolución `3x3` (`Conv2d` + `BatchNorm2d` + `ReLU`), submuestreo mediante `MaxPool2d(2)` y reconstrucción espacial con convoluciones transpuestas (`ConvTranspose2d`) unidas por *skip connections* (`torch.cat`):

```text
Entrada: Imagen Satelital [B, 3, 256, 256]
  │
  ├─► enc1 (3 → 32)   ──[256x256]─────────────────────────────┐ (Skip 1)
  │     └─ MaxPool2d(2)                                       │
  ├─► enc2 (32 → 64)  ──[128x128]───────────────────────┐     │ (Skip 2)
  │     └─ MaxPool2d(2)                                 │     │
  ├─► enc3 (64 → 128) ──[64x64]───────────────────┐     │     │ (Skip 3)
  │     └─ MaxPool2d(2)                           │     │     │
  │                                               │     │     │
  ▼                                               ▼     ▼     ▼
[Bottleneck: 128 → 256 (32x32)] ──► up3 ──► cat ──► dec3 (256 → 128) [64x64]
                                                      │
                                                    up2 ──► cat ──► dec2 (128 → 64) [128x128]
                                                                      │
                                                                    up1 ──► cat ──► dec1 (64 → 32) [256x256]
                                                                                      │
                                                                            out: Conv2d(32 → 7, k=1)
                                                                                      │
                                                                                      ▼
                                                                      Salida: Logits [B, 6, 256, 256]

---


```
## 5. Uso de IA Generativa y Créditos
* **Uso de IA generativa:** Se utilizó **Google Gemini** como herramienta de asistencia técnica para:
  * La estructuración de scripts de descarga y evaluación (`data/data_install.py`, `src/eval.py`).
  * El diseño y depuración del pipeline de aumentación dirigida en 3 niveles con `torchvision.transforms.v2`.
  * La redacción y formateo de la documentación técnica del repositorio (`README.md`, `datasheet.md`, `MODEL_CARD.md`, `robustez_y_despliegue.md` e `informe_etico.pdf`).
* **Código base y material de clase:** Parte de la estructura inicial del flujo de entrenamiento, visualización de máscaras y métricas en PyTorch se basó en los notebooks de Google Colaboratory proporcionados por la profesora de la materia.
* **Créditos de datos y librerías:** Conjunto de datos original proporcionado por **ESA WorldCover (Copernicus / Sentinel-2)** y empaquetado en Hugging Face por [`nikolkoo/SatelliteSegmentation`](https://huggingface.co/datasets/nikolkoo/SatelliteSegmentation) bajo licencia `CC BY 4.0`.

* Se utilizó el modelo **sonnet 5.5 de Claude** para el trabajo de debug a lo largo de la implementación del proyecto con mayor focalización en el apartado de app/ app_video.ipynb.
