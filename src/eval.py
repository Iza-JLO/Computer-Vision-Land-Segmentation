"""
eval.py - Evaluación final de la U-Net (UNetCompacta) sobre el conjunto de test.

Uso:
    python eval.py

Requisitos: train.py en la misma carpeta y outputs/best_model.pth generado por él.
No entrena, no modifica pesos ni archivos de train.py / outputs/.

Salidas (carpeta results/ junto a este archivo):
    results/summary_test.csv
    results/class_metrics_test.csv
    results/predictions/*.png
"""

import random
from pathlib import Path
import time
import onnxruntime as ort
import matplotlib
matplotlib.use("Agg")  # backend sin pantalla
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch
from torch.utils.data import TensorDataset, DataLoader, random_split
from torchmetrics.classification import MulticlassJaccardIndex, MulticlassF1Score


from train import (
    SEED,
    DEVICE,
    BATCH_SIZE,
    IGNORE_INDEX,
    NUM_CLASSES,
    OUTPUT_DIR,
    label_mapping,
    model_class_names,
    UNetCompacta,
    loss_combinada,
    crear_metricas,
    preparar_dataset,
    emparejar_imagenes_mascaras,
    cargar_muestras,
)

WEIGHTS_PATH = OUTPUT_DIR / "best_model.pth"
ONNX_PATH = OUTPUT_DIR / "modelo_unet.onnx"

RESULTS_DIR = Path(__file__).resolve().parent / "results"
PREDICTIONS_DIR = RESULTS_DIR / "predictions"

NUM_VISUALIZACIONES = 8  # imágenes de test a visualizar (selección reproducible con SEED)


CLASS_NAMES = [model_class_names[i] for i in range(NUM_CLASSES)]

_CLASES_ESPERADAS = [
    "Árboles",
    "Pastizales",
    "Cultivos",
    "Zonas construidas",
    "Suelo desnudo / vegetación escasa",
    "Cuerpos de agua",
]
assert CLASS_NAMES == _CLASES_ESPERADAS, (
    f"Las clases de train.py no coinciden con las esperadas: {CLASS_NAMES}"
)


PALETTE = [
    "#006400",  # 0 Árboles
    "#7CFC00",  # 1 Pastizales
    "#FFD700",  # 2 Cultivos
    "#FF0000",  # 3 Zonas construidas
    "#A0522D",  # 4 Suelo desnudo / vegetación escasa
    "#0000FF",  # 5 Cuerpos de agua
]
IGNORE_COLOR = "#808080"  # píxeles 255: ignorados, NO son una clase
assert len(PALETTE) == NUM_CLASSES



def recuperar_split(common_names):
    """Reproduce EXACTAMENTE el split de train.py (preparar_datos):
    mismos tamaños 70/15/resto, mismo generador con SEED y misma llamada a
    random_split sobre la lista de índices."""
    n_total = len(common_names)

    train_size = int(n_total * 0.70)
    val_size = int(n_total * 0.15)
    test_size = n_total - (train_size + val_size)

    generator = torch.Generator()
    generator.manual_seed(SEED)

    train_idx, val_idx, test_idx = random_split(
        list(range(n_total)), [train_size, val_size, test_size],
        generator=generator
    )

    s_train, s_val, s_test = set(train_idx.indices), set(val_idx.indices), set(test_idx.indices)
    assert not (s_train & s_val) and not (s_train & s_test) and not (s_val & s_test), \
        "El split tiene solapamientos entre conjuntos"
    assert len(s_train) + len(s_val) + len(s_test) == n_total
    assert len(s_test) == test_size

    print(f"Split recuperado (SEED={SEED}) -> train: {train_size} | val: {val_size} | test: {test_size}")

    return test_idx.indices



def cargar_test(images_by_name, masks_by_name, common_names, test_indices):
    """Carga SOLO las muestras de test (sin aumentación ni transformaciones)."""
    names_test = [common_names[i] for i in test_indices]
    X_test, Y_test = cargar_muestras(names_test, images_by_name, masks_by_name)

    # Las máscaras solo pueden contener clases 0..NUM_CLASSES-1 o IGNORE_INDEX
    valores = set(torch.unique(Y_test).tolist())
    validos = set(range(NUM_CLASSES)) | {IGNORE_INDEX}
    assert valores <= validos, f"Valores inesperados en las máscaras de test: {valores - validos}"

    test_loader = DataLoader(
        TensorDataset(X_test, Y_test),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    return names_test, X_test, Y_test, test_loader


def cargar_modelo():
    if not WEIGHTS_PATH.exists():
        raise FileNotFoundError(
            f"No se encontró {WEIGHTS_PATH}. Ejecuta primero: python train.py"
        )

    modelo = UNetCompacta(in_channels=3, num_classes=NUM_CLASSES).to(DEVICE)
    state_dict = torch.load(WEIGHTS_PATH, map_location=DEVICE)
    modelo.load_state_dict(state_dict)  # strict: falla si la arquitectura no coincide
    modelo.eval()

    return modelo
def exportar_onnx(modelo, img_size):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    dummy_input = torch.randn(
        1, 3, *img_size,
        device=DEVICE
    )

    modelo.eval()

    torch.onnx.export(
        modelo,
        dummy_input,
        ONNX_PATH,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["imagen"],
        output_names=["logits"],
        dynamic_axes={
            "imagen": {0: "batch_size"},
            "logits": {0: "batch_size"}
        },
        dynamo=False
    )

    print(f"Modelo ONNX exportado: {ONNX_PATH}")


class ModeloONNX(torch.nn.Module):

    def __init__(self, ruta):
        super().__init__()

        self.sesion = ort.InferenceSession(
            str(ruta),
            providers=["CPUExecutionProvider"]
        )

        self.input_name = self.sesion.get_inputs()[0].name

    def forward(self, images):
        images_np = images.detach().cpu().numpy()

        outputs = self.sesion.run(
            None,
            {self.input_name: images_np}
        )[0]

        return torch.from_numpy(outputs).to(images.device)


def medir_rendimiento(modelo, test_loader):
    modelo.eval()

    tiempos = []
    total_imagenes = 0

    with torch.inference_mode():

        for images, _ in test_loader:
            images = images.cpu()

            inicio = time.perf_counter()
            modelo(images)
            fin = time.perf_counter()

            tiempos.append(fin - inicio)
            total_imagenes += images.shape[0]

    tiempo_total = sum(tiempos)

    return {
        "latencia_ms": tiempo_total / total_imagenes * 1000,
        "fps": total_imagenes / tiempo_total
    }


def crear_metricas_por_clase():
    """IoU y Dice por clase (average=None), ignorando IGNORE_INDEX."""
    iou_clase = MulticlassJaccardIndex(
        num_classes=NUM_CLASSES, average=None, ignore_index=255
    ).to(DEVICE)
    dice_clase = MulticlassF1Score(
        num_classes=NUM_CLASSES, average=None, ignore_index=255
    ).to(DEVICE)
    return iou_clase, dice_clase



def evaluar(modelo, test_loader):
    metric_iou, metric_dice = crear_metricas()            # macro (criterio de entrenamiento)
    iou_clase, dice_clase = crear_metricas_por_clase()    # por clase

    test_loss = 0.0
    pixeles_referencia = torch.zeros(NUM_CLASSES, dtype=torch.long)
    pixeles_ignorados = 0
    pixeles_totales = 0

    modelo.eval()

    with torch.no_grad():

        for images, masks in test_loader:

            images = images.to(DEVICE)
            masks = masks.to(DEVICE)

            outputs = modelo(images)
            assert outputs.shape[1] == NUM_CLASSES, \
                f"El modelo produjo {outputs.shape[1]} canales; se esperaban {NUM_CLASSES}"

            loss = loss_combinada(outputs, masks)
            test_loss += loss.item()   # media de pérdidas por lote, igual que en validación

            predictions = outputs.argmax(dim=1)

            metric_iou.update(predictions, masks)
            metric_dice.update(predictions, masks)
            iou_clase.update(predictions, masks)
            dice_clase.update(predictions, masks)

            # Píxeles de referencia por clase (los 255 no cuentan)
            validos = masks != IGNORE_INDEX
            pixeles_referencia += torch.bincount(
                masks[validos], minlength=NUM_CLASSES
            ).cpu()
            pixeles_ignorados += (~validos).sum().item()
            pixeles_totales += masks.numel()

    test_loss /= len(test_loader)

    miou = metric_iou.compute().item()
    mdice = metric_dice.compute().item()
    iou_values = iou_clase.compute().cpu().numpy().astype(float)
    dice_values = dice_clase.compute().cpu().numpy().astype(float)

    # Clases sin píxeles de referencia en test: sus métricas no están definidas
    sin_referencia = [c for c in range(NUM_CLASSES) if pixeles_referencia[c].item() == 0]
    for c in sin_referencia:
        iou_values[c] = np.nan
        dice_values[c] = np.nan

    return {
        "test_loss": test_loss,
        "miou": miou,
        "mdice": mdice,
        "iou_values": iou_values,
        "dice_values": dice_values,
        "pixeles_referencia": pixeles_referencia.numpy(),
        "sin_referencia": sin_referencia,
        "pixeles_ignorados": pixeles_ignorados,
        "pixeles_totales": pixeles_totales,
    }



def mascara_a_rgb(mask):
    """Clases 0..5 -> paleta; 255 (ignorado) -> gris. Misma paleta para GT y predicción."""
    lut = np.zeros((256, 3), dtype=np.float32)
    for i, color in enumerate(PALETTE):
        lut[i] = to_rgb(color)
    lut[IGNORE_INDEX] = to_rgb(IGNORE_COLOR)
    return lut[np.asarray(mask).astype(np.int64)]


def visualizar_predicciones(modelo, names_test, X_test, Y_test):
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)

    # Selección reproducible: posiciones de test elegidas con un RNG local sembrado
    n_vis = min(NUM_VISUALIZACIONES, len(names_test))
    seleccion = sorted(random.Random(SEED).sample(range(len(names_test)), n_vis))

    imgs = X_test[seleccion]
    masks = Y_test[seleccion]

    modelo.eval()
    with torch.no_grad():
        preds = modelo(imgs.to(DEVICE)).argmax(dim=1).cpu()

    assert int(preds.min()) >= 0 and int(preds.max()) < NUM_CLASSES

    legend_elements = [
        Patch(facecolor=PALETTE[i], label=CLASS_NAMES[i]) for i in range(NUM_CLASSES)
    ] + [Patch(facecolor=IGNORE_COLOR, label="Sin etiqueta (255, ignorado)")]

    rutas = []
    for k, pos in enumerate(seleccion):
        fig, axs = plt.subplots(1, 3, figsize=(15, 5.8))

        axs[0].imshow(imgs[k].permute(1, 2, 0).numpy())
        axs[0].set_title("Imagen satelital")

        axs[1].imshow(mascara_a_rgb(masks[k].numpy()))
        axs[1].set_title("Ground Truth")

        axs[2].imshow(mascara_a_rgb(preds[k].numpy()))
        axs[2].set_title("Predicción U-Net")

        for ax in axs:
            ax.axis("off")

        fig.suptitle(f"Test - imagen {names_test[pos]}")
        fig.legend(
            handles=legend_elements,
            loc="lower center",
            ncol=4,
            title="Clases"
        )
        fig.tight_layout(rect=(0, 0.14, 1, 0.95))

        ruta = PREDICTIONS_DIR / f"test_{names_test[pos]}.png"
        fig.savefig(ruta, dpi=150)
        plt.close(fig)
        rutas.append(ruta)

    return rutas


def fmt(valor):
    return "sin referencia" if np.isnan(valor) else f"{valor:.4f}"


def imprimir_resultados(n_imagenes, res):
    print("\n" + "=" * 60)
    print("RESULTADOS EN TEST")
    print("=" * 60)
    print(f"Imágenes evaluadas: {n_imagenes}")
    print(f"Dispositivo:        {DEVICE}")
    print(f"Test Loss:          {res['test_loss']:.4f}")
    print(f"mIoU:               {res['miou']:.4f}")
    print(f"mDice:              {res['mdice']:.4f}")

    ancho = max(len(n) for n in CLASS_NAMES + ["Clase"])
    print(f"\n{'Clase':<{ancho}} | {'IoU':>14} | {'Dice':>14}")
    print(f"{'-' * ancho}-+-{'-' * 14}-+-{'-' * 14}")
    for i in range(NUM_CLASSES):
        print(f"{CLASS_NAMES[i]:<{ancho}} | {fmt(res['iou_values'][i]):>14} | {fmt(res['dice_values'][i]):>14}")

    if res["sin_referencia"]:
        nombres = [CLASS_NAMES[c] for c in res["sin_referencia"]]
        print(f"\nAVISO: sin píxeles de referencia en test: {nombres}. "
              f"Sus IoU/Dice no están definidos (se dejan vacíos en el CSV).")

    # Comprobación de consistencia entre el promedio macro y las métricas por clase
    definidos = ~np.isnan(res["iou_values"])
    if definidos.any():
        media_iou = float(np.mean(res["iou_values"][definidos]))
        media_dice = float(np.mean(res["dice_values"][definidos]))
        if abs(media_iou - res["miou"]) > 1e-4 or abs(media_dice - res["mdice"]) > 1e-4:
            print(f"NOTA: media de las clases con referencia -> IoU {media_iou:.4f}, Dice {media_dice:.4f}; "
                  f"difiere del macro de torchmetrics (mIoU {res['miou']:.4f}, mDice {res['mdice']:.4f}), "
                  f"que es el criterio usado en train.py.")

    print(f"\nPíxeles ignorados (255): {res['pixeles_ignorados']:,} de {res['pixeles_totales']:,} "
          f"(excluidos de pérdida y métricas)")


def guardar_resultados(res):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    pd.DataFrame({
        "test_loss": [res["test_loss"]],
        "miou": [res["miou"]],
        "mdice": [res["mdice"]],
    }).to_csv(RESULTS_DIR / "summary_test.csv", index=False)

    pd.DataFrame({
        "class_id": list(range(NUM_CLASSES)),
        "class_name": CLASS_NAMES,
        "iou": res["iou_values"],
        "dice": res["dice_values"],
    }).to_csv(RESULTS_DIR / "class_metrics_test.csv", index=False)

    print(f"\nResultados guardados en: {RESULTS_DIR}")


def main():
    print("Dispositivo:", DEVICE)

    # Dataset y split
    preparar_dataset()
    images_by_name, masks_by_name, common_names = emparejar_imagenes_mascaras()
    test_indices = recuperar_split(common_names)

    # Test
    names_test, X_test, Y_test, test_loader = cargar_test(
        images_by_name, masks_by_name, common_names, test_indices
    )
    print(f"Imágenes de test cargadas: {len(names_test)} | tamaño: {tuple(X_test.shape[-2:])}")


    # Modelo PyTorch
    modelo = cargar_modelo()
    print(f"Pesos cargados desde: {WEIGHTS_PATH}")

    # Exportación ONNX
    exportar_onnx(modelo, tuple(X_test.shape[-2:]))

    # Carga del modelo ONNX
    modelo_onnx = ModeloONNX(ONNX_PATH).to(DEVICE)

    # Evaluación de ambos modelos
    res = evaluar(modelo, test_loader)
    res_onnx = evaluar(modelo_onnx, test_loader)

    # Visualizaciones
    rutas = visualizar_predicciones(
        modelo, names_test, X_test, Y_test
    )

    # Resultados originales
    guardar_resultados(res)

    # Benchmark en CPU para ambos formatos
    modelo_cpu = cargar_modelo().cpu()
    modelo_onnx_cpu = ModeloONNX(ONNX_PATH)

    rendimiento_torch = medir_rendimiento(modelo_cpu, test_loader)
    rendimiento_onnx = medir_rendimiento(modelo_onnx_cpu, test_loader)

    comparacion = pd.DataFrame([
        {
            "modelo": "PyTorch",
            "test_loss": res["test_loss"],
            "mIoU": res["miou"],
            "mDice": res["mdice"],
            "latencia_ms": rendimiento_torch["latencia_ms"],
            "FPS": rendimiento_torch["fps"],
            "tamano_MB": WEIGHTS_PATH.stat().st_size / (1024 ** 2)
        },
        {
            "modelo": "ONNX",
            "test_loss": res_onnx["test_loss"],
            "mIoU": res_onnx["miou"],
            "mDice": res_onnx["mdice"],
            "latencia_ms": rendimiento_onnx["latencia_ms"],
            "FPS": rendimiento_onnx["fps"],
            "tamano_MB": ONNX_PATH.stat().st_size / (1024 ** 2)
        }
    ])

    comparacion.to_csv(
        RESULTS_DIR / "comparison_formats.csv",
        index=False
    )

    print("\\nCOMPARACIÓN DE FORMATOS")
    print(comparacion.to_string(index=False))
if __name__ == "__main__":
    main()