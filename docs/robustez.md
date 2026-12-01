# Robustez, Optimización y Despliegue en Tiempo Real

Este documento detalla el proceso de exportación y optimización del modelo **`UNetCompacta`** para su despliegue en producción, la comparativa cuantitativa de latencia y fidelidad numérica antes y después de la optimización, así como las estrategias implementadas para garantizar estabilidad y robustez en tiempo real.

---

## 1. Optimización y Exportación del Modelo (PyTorch → ONNX)

Para desacoplar el modelo del entorno de entrenamiento en PyTorch y acelerar la inferencia sobre flujos continuos de imágenes satelitales (`256 × 256 × 3`), se exportaron los pesos entrenados de `UNetCompacta` (`1,928,582` parámetros) al formato estándar **ONNX** (*Open Neural Network Exchange*) utilizando `torch.onnx.export` (opset compatible con inferencia estática/dinámica por lote) y ejecutándolo mediante **ONNX Runtime**.

### Ventajas Técnicas de la Exportación
* **Fusión de operadores (*Graph Optimization*):** ONNX Runtime fusiona secuencias consecutivas de `Conv2d + BatchNorm2d + ReLU` en un único nodo computacional, reduciendo lecturas/escrituras intermedias en memoria.
* **Eliminación de sobrecarga del grafo dinámico:** Se suprime la construcción del grafo autograd de PyTorch durante la evaluación.
* **Portabilidad multiplataforma:** Permite integrar el modelo en servicios ligeros o entornos institucionales (INEGI, CONAFOR, Gobierno de Jalisco) sin requerir la instalación completa de PyTorch.

---

## 2. Comparativa de Latencia y Rendimiento (Antes vs. Después)

Se evaluó el tiempo de inferencia cuadro por cuadro en entorno CPU (`[Especificar modelo de CPU, ej. Intel Xeon / Ryzen]`) comparando el modelo original en PyTorch frente al modelo exportado a ONNX:

| Formato / Motor de Inferencia | Latencia Promedio (ms/imagen) | Latencia Mediana (ms/imagen) | Rendimiento (FPS) | Aceleración (*Speedup*) |
| :--- | :---: | :---: | :---: | :---: |
| **PyTorch (Original — CPU)** | `299.01 ms` | `281.24 ms` | `3.34 FPS` | `1.00x` (Baseline) |
| **ONNX Runtime (Exportado — CPU)** | **`197.09 ms`** | **`174.82 ms`** | **`5.07 FPS`** | **`1.52x` (-34.1% latencia)** |

*(Nota de hardware para despliegue en tiempo real: En ejecución sobre CPU estándar, la exportación a ONNX reduce la latencia promedio en **101.92 ms** por imagen, incrementando los FPS en un **51.8%**. Para el despliegue operativo en vivo con meta $\ge 10\text{ FPS}$ ($\le 100\text{ ms}$), se utiliza aceleración por GPU NVIDIA Tesla T4 / GPU dedicada especificada en el `README.md`)*.

---

## 3. Verificación de Fidelidad Numérica Post-Exportación

Para asegurar que la optimización a ONNX no introdujera degradación por precisión numérica ni alteraciones en la reconstrucción de máscaras, se evaluaron ambos modelos exactamente sobre el mismo conjunto de prueba (`Test`):

| Métrica de Evaluación | PyTorch (Original) | ONNX (Exportado) | Diferencia ($\Delta$) |
| :--- | :---: | :---: | :---: |
| **Test Loss** | `0.7941` | `0.7941` | `0.0000` (Sin pérdida) |
| **mIoU** | `0.6054` | `0.6054` | `0.0000` (Idéntico) |
| **mDice** | `0.7157` | `0.7157` | `0.0000` (Idéntico) |

La equivalencia exacta hasta el cuarto decimal demuestra una conversión libre de errores de cuantización o interpolación.

---

## 4. Robustez Operativa y Manejo de Casos Límite en Tiempo Real

La aplicación de inferencia en flujo continuo (`app/`) incorpora mecanismos defensivos para evitar caídas durante la ejecución en vivo y controlar la incertidumbre del modelo:

1. **Umbral de confianza ajustable dinámicamente:** El operador puede modificar en tiempo real el umbral mínimo de probabilidad (`softmax`) requerido para asignar una clase a cada píxel.
2. **Comportamiento definido ante baja confianza o ausencia de detección:** Cuando la probabilidad máxima de un píxel no supera el umbral configurado, el sistema lo clasifica automáticamente como *"Incierto / Sin detección"* (mostrando el mapa satelital original sin superposición opaca), evitando falsos positivos visuales en zonas ambiguas como bordes entre pastizal y suelo desnudo.
3. **Validación y normalización automática de entradas:** Antes de pasar cada cuadro al motor de inferencia, el pipeline verifica dimensiones, canales (`RGB`) y rango de valores, reescalando automáticamente entradas de tamaño arbitrario a `256 × 256` píxeles y capturando excepciones de lectura de flujo/cámara para impedir que la aplicación se detenga ante cuadros corruptos o inesperados.
4. **Telemetría en pantalla:** La interfaz superpone en vivo los **FPS actuales** (o latencia en milisegundos por cuadro), la leyenda de colores por clase y el nivel de confianza promedio de la predicción.