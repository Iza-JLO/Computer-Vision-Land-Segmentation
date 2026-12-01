# 1. IMPORTACIONES

import csv
import random
from collections import Counter
from pathlib import Path
 
import matplotlib
matplotlib.use("Agg")  # backend sin pantalla: permite correr desde terminal/servidor
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.v2 as T
from PIL import Image
from torch.utils.data import TensorDataset, DataLoader, random_split, WeightedRandomSampler
from torchmetrics.classification import MulticlassJaccardIndex, MulticlassF1Score
from torchvision import tv_tensors
from torchvision.transforms import InterpolationMode
 
 
# ============================================================
# 2. CONFIGURACIÓN GENERAL Y SEMILLAS
# ============================================================
SEED = 51
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 8
EPOCHS = 45
LEARNING_RATE = 0.0001
IGNORE_INDEX = 255
 
# Rutas del dataset (idénticas al código de descarga original)
DATASET_ID = "nikolkoo/SatelliteSegmentation"
ROOT = Path.home() / "data" / "SatelliteSegmentation"
IMAGE_DIR = ROOT / "images"
MASK_DIR = ROOT / "masks"
 
# Salidas
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
PLOTS_DIR = OUTPUT_DIR / "plots"
 
# Clases y mapeo de etiquetas (idéntico al notebook)
class_names = {
    0: "Sin etiqueta",
    10: "Árboles",
    20: "Matorrales",
    30: "Pastizales",
    40: "Cultivos",
    50: "Zonas construidas",
    60: "Suelo desnudo / vegetación escasa",
    70: "Nieve y hielo",
    80: "Cuerpos de agua",
    90: "Humedales",
    95: "Manglares",
    100: "Musgos y líquenes"
}
 
label_mapping = {
    0: 255,
    10: 0,
    20: 255,
    30: 1,
    40: 2,
    50: 3,
    60: 4,
    70: 255,
    80: 5,
    90: 255,
    95: 255,
    100: 255
}
 
model_class_names = {
    label_mapping[original]: name
    for original, name in class_names.items()
    if label_mapping[original] != 255
}
 
NUM_CLASSES = len(model_class_names)  # = 6 (el notebook sobrescribe el 7 inicial con este valor)
 
# Aumentación dirigida (idéntico al notebook)
CLASES_AUMENTAR = {3, 4, 1}
CLASES_PRIORITARIAS_DESEADAS = {1, 4, 3}  # Pastizales, Suelo desnudo / vegetación escasa
CLASES_PRIORITARIAS = CLASES_PRIORITARIAS_DESEADAS & CLASES_AUMENTAR
CLASES_MODERADAS = CLASES_AUMENTAR - CLASES_PRIORITARIAS
 
# Intensidad del sobremuestreo por clase: prioritarias 4.0, moderadas 2.0
TARGET_MULTIPLIER = {
    c: (6.0 if c in CLASES_PRIORITARIAS else 2.0)
    for c in CLASES_AUMENTAR
}
 
# Muestras por época = len(train_set) * FACTOR_MUESTRAS
FACTOR_MUESTRAS = 3
 
# Mínimo de píxeles de una clase para considerar que una imagen la "contiene"
# al elegir el nivel de aumentación
MIN_PIXELES_CLASE = 50
 
# Ruido de sensor (solo nivel intenso, solo imagen)
PROB_RUIDO_INTENSO = 0.30
SIGMA_RUIDO_INTENSO = (0.005, 0.02)
 
 
def fijar_semillas(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
 
 
fijar_semillas()
 
 
# ============================================================
# 3. DESCARGA Y PREPARACIÓN DEL DATASET
# ============================================================
def dataset_completo():
    """True si manifest.csv existe y todas las imágenes/máscaras que lista existen."""
    manifest_path = ROOT / "manifest.csv"
    if not manifest_path.exists():
        return False
 
    with open(manifest_path, newline="") as file:
        filas = list(csv.DictReader(file))
 
    if not filas:
        return False
 
    return all(
        (IMAGE_DIR / fila["image"]).exists() and (MASK_DIR / fila["mask"]).exists()
        for fila in filas
    )
 
 
def descargar_dataset():
    """Procedimiento de descarga original (Hugging Face -> PNG + manifest.csv)."""
    from datasets import load_dataset  # import local: solo si hay que descargar
 
    print("Conectando con Hugging Face")
    ds = load_dataset(DATASET_ID, split="train")
    print(f"\nImágenes encontradas: {len(ds)}")
    print(f"Columnas: {ds.column_names}")
 
    manifest = []
    for i, sample in enumerate(ds):
        image = sample["image"]
        mask = sample["mask"]
 
        image_name = f"{i:04d}.png"
        mask_name = f"{i:04d}_mask.png"
 
        image_path = IMAGE_DIR / image_name
        mask_path = MASK_DIR / mask_name
        image.convert("RGB").save(image_path)
 
        # Conservar los valores originales de las etiquetas
        mask.save(mask_path)
 
        manifest.append({
            "id": i,
            "image": image_name,
            "mask": mask_name,
            "width": image.width,
            "height": image.height,
            "mask_mode": mask.mode
        })
        if (i + 1) % 100 == 0:
            print(f"Descargadas: {i + 1}/{len(ds)}")
 
    with open(ROOT / "manifest.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=manifest[0].keys())
        writer.writeheader()
        writer.writerows(manifest)
 
    print("\nDescarga completada.")
    print(f"Imágenes: {len(list(IMAGE_DIR.glob('*.png')))}")
    print(f"Máscaras: {len(list(MASK_DIR.glob('*.png')))}")
    print(f"Directorio: {ROOT}")
 
 
def preparar_dataset():
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    MASK_DIR.mkdir(parents=True, exist_ok=True)
 
    if dataset_completo():
        print(f"Dataset ya descargado y completo en {ROOT}; no se descarga de nuevo.")
    else:
        descargar_dataset()
 
 
def emparejar_imagenes_mascaras():
    """Empareja imagen y máscara por nombre: 0000.png <-> 0000_mask.png."""
    image_files = sorted(IMAGE_DIR.glob("*.png"))
    mask_files = sorted(MASK_DIR.glob("*_mask.png"))
 
    images_by_name = {f.stem: f for f in image_files}
    masks_by_name = {
        f.stem.replace("_mask", ""): f
        for f in mask_files
    }
 
    common_names = sorted(set(images_by_name) & set(masks_by_name))
 
    print("Imágenes:", len(image_files))
    print("Máscaras:", len(mask_files))
    print("Pares encontrados:", len(common_names))
 
    if len(common_names) == 0:
        raise RuntimeError(f"No se encontraron pares imagen/máscara en {ROOT}")
 
    return images_by_name, masks_by_name, common_names
 
 
def cargar_muestras(names, images_by_name, masks_by_name):
    """Carga imágenes (float32 en [0,1], CHW) y máscaras remapeadas (int64, 255 = ignorar)."""
    images = []
    masks = []
 
    for name in names:
        image = Image.open(images_by_name[name]).convert("RGB")
        image = np.array(image, dtype=np.float32) / 255.0
        mask = np.array(Image.open(masks_by_name[name]))
 
        mapped_mask = np.full(mask.shape, 255, dtype=np.uint8)
 
        for original, mapped in label_mapping.items():
            mapped_mask[mask == original] = mapped
 
        images.append(torch.from_numpy(image).permute(2, 0, 1))
        masks.append(torch.from_numpy(mapped_mask.astype(np.int64)))
 
    return torch.stack(images), torch.stack(masks)
 
 
# ============================================================
# 4. TRANSFORMACIONES Y AUMENTACIONES
# ============================================================
# Geométricas -> se aplican JUNTAS a imagen y máscara (v2 usa NEAREST para
#                tv_tensors.Mask; el relleno de la máscara es 255).
# Fotométricas -> se aplican SOLO a la imagen.
# Solo se usan en el train_loader (collate_fn); validación no se aumenta.
def construir_pipelines(img_size):
    FILL = {tv_tensors.Image: 0.0, tv_tensors.Mask: 255}
 
    rotaciones = [
        T.RandomRotation(
            degrees=(angulo, angulo),
            interpolation=InterpolationMode.NEAREST,
            fill={tv_tensors.Mask: 255}
        )
        for angulo in [0, 90, 180, 270]
    ]
 
    # ---- Nivel base: imágenes SIN clases objetivo ----
    geometricas_base = T.Compose([
        T.RandomHorizontalFlip(p=0.5),
        T.RandomVerticalFlip(p=0.5),
        T.RandomChoice(rotaciones),
    ])
    fotometricas_base = T.ColorJitter(
        brightness=0.15,
        contrast=0.15,
        saturation=0.10
    )
 
    # ---- Nivel moderado: resto de CLASES_AUMENTAR ----
    geometricas_moderadas = T.Compose([
        T.RandomHorizontalFlip(p=0.5),
        T.RandomVerticalFlip(p=0.5),
        T.RandomChoice(rotaciones),
        # Zoom suave (simula variación de resolución / altura del sensor)
        T.RandomApply([
            T.RandomResizedCrop(img_size, scale=(0.70, 1.0), ratio=(0.9, 1.1), antialias=True)
        ], p=0.4),
    ])
    fotometricas_moderadas = T.Compose([
        T.ColorJitter(brightness=0.20, contrast=0.20, saturation=0.15),
        # Neblina atmosférica / leve desenfoque del sensor
        T.RandomApply([T.GaussianBlur(kernel_size=3, sigma=(0.1, 0.8))], p=0.15),
    ])
 
    # ---- Nivel intenso: Suelo desnudo / vegetación escasa y Pastizales ----
    # Rotación libre de ±10° con escala >= 1.16 (> cos10° + sin10° ≈ 1.158):
    # el zoom cubre las esquinas, así que no aparecen bordes negros ni 255 extra.
    geometricas_intensas = T.Compose([
        T.RandomHorizontalFlip(p=0.5),
        T.RandomVerticalFlip(p=0.5),
        T.RandomChoice(rotaciones),
        T.RandomChoice([
            T.RandomResizedCrop(img_size, scale=(0.50, 1.0), ratio=(0.8, 1.25), antialias=True),
            T.RandomAffine(degrees=10, scale=(1.16, 1.35), fill=FILL),
            T.Identity(),
        ], p=[0.45, 0.35, 0.20]),
    ])
    fotometricas_intensas = T.Compose([
        T.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.20, hue=0.02),
        T.RandomApply([T.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0))], p=0.25),
    ])
 
    return {
        "base": (geometricas_base, fotometricas_base),
        "moderada": (geometricas_moderadas, fotometricas_moderadas),
        "intensa": (geometricas_intensas, fotometricas_intensas),
    }
 
 
def nivel_aumentacion(mask):
    """Nivel según las clases de CLASES_AUMENTAR presentes en la máscara."""
    presentes = {
        c for c in CLASES_AUMENTAR
        if (mask == c).sum().item() >= MIN_PIXELES_CLASE
    }
    if presentes & CLASES_PRIORITARIAS:
        return "intensa"
    if presentes & CLASES_MODERADAS:
        return "moderada"
    return "base"
 
 
def crear_collate_aumentacion(img_size):
    """Devuelve el collate_fn (augmentation_batch) del notebook con sus pipelines."""
    PIPELINES = construir_pipelines(img_size)
 
    def augmentation_batch(batch):
        images, masks = zip(*batch)
 
        augmented_images = []
        augmented_masks = []
 
        for image, mask in zip(images, masks):
            nivel = nivel_aumentacion(mask)
            geometricas, fotometricas = PIPELINES[nivel]
 
            image = tv_tensors.Image(image)
            mask = tv_tensors.Mask(mask)
 
            # 1) Geométricas: imagen y máscara juntas (misma transformación)
            image, mask = geometricas(image, mask)
 
            # 2) Fotométricas: SOLO la imagen
            image = fotometricas(image)
            if nivel == "intensa" and torch.rand(1).item() < PROB_RUIDO_INTENSO:
                sigma = random.uniform(*SIGMA_RUIDO_INTENSO)
                image = image + torch.randn_like(image) * sigma
 
            augmented_images.append(image.as_subclass(torch.Tensor).float().clamp(0.0, 1.0))
            augmented_masks.append(mask.as_subclass(torch.Tensor).long())
 
        return torch.stack(augmented_images), torch.stack(augmented_masks)
 
    return augmentation_batch
 
 
# ============================================================
# 5. CONJUNTOS DE DATOS Y DATALOADERS
# ============================================================
def preparar_datos(images_by_name, masks_by_name, common_names):
    n_total = len(common_names)
 
    # Mismo cálculo de tamaños que el notebook (70 / 15 / resto)
    train_size = int(n_total * 0.70)
    val_size = int(n_total * 0.15)
    test_size = n_total - (train_size + val_size)
 
    # Mismo generador, misma semilla y misma llamada a random_split que el notebook.
    # random_split solo usa len(dataset) para generar la permutación, así que se
    # divide la lista de índices: el resultado es idéntico y NO se cargan
    # imágenes de test. El mismo `generator` se reutiliza luego en el sampler
    # (igual que en el notebook).
    generator = torch.Generator()
    generator.manual_seed(SEED)
 
    train_idx, val_idx, _test_idx = random_split(
        list(range(n_total)), [train_size, val_size, test_size],
        generator=generator
    )
 
    names_train = [common_names[i] for i in train_idx.indices]
    names_val = [common_names[i] for i in val_idx.indices]
 
    X_train, Y_train = cargar_muestras(names_train, images_by_name, masks_by_name)
    X_val, Y_val = cargar_muestras(names_val, images_by_name, masks_by_name)
 
    print("Dimensiones de imágenes (train):", tuple(X_train.shape))
    print("Dimensiones de máscaras (train):", tuple(Y_train.shape))
    print("Tipo de imágenes:", X_train.dtype)
    print("Tipo de máscaras:", Y_train.dtype)
    print(f"Tamaño de imagen: {tuple(X_train.shape[-2:])}")
    print(f"Muestras -> train: {train_size} | val: {val_size} "
          f"| test: {test_size} (reservado para eval.py, no se carga aquí)")
    print("Número de clases:", NUM_CLASSES)
    print("Clases del modelo:", model_class_names)
 
    train_set = TensorDataset(X_train, Y_train)
    val_set = TensorDataset(X_val, Y_val)
 
    sampler = construir_sampler(train_set, Y_train, generator)
 
    return train_set, val_set, sampler, tuple(X_train.shape[-2:])
 
 
def construir_sampler(train_set, Y_train, generator):
    """Sobremuestreo dirigido por clase (WeightedRandomSampler), igual que el notebook."""
    indices = range(len(train_set))
 
    # Clases objetivo presentes en cada imagen de entrenamiento
    class_image_counts = {c: 0 for c in CLASES_AUMENTAR}
    image_classes = {}
 
    for idx in indices:
        mask = Y_train[idx]
 
        present_classes = set(torch.unique(mask).tolist())
        present_classes = present_classes & CLASES_AUMENTAR
 
        image_classes[idx] = present_classes
 
        for c in present_classes:
            class_image_counts[c] += 1
 
    for c, count in class_image_counts.items():
        print(f"{model_class_names[c]}: {count} imágenes")
 
    for c in sorted(CLASES_PRIORITARIAS_DESEADAS - CLASES_AUMENTAR):
        print(f"Aviso: '{model_class_names[c]}' no está en CLASES_AUMENTAR; no se aumenta.")
 
    # Fracción de píxeles válidos (≠ 255) de cada clase objetivo por imagen
    fraccion_clase = {}
    for idx in indices:
        mask = Y_train[idx]
        validos = (mask != 255).sum().item()
        fraccion_clase[idx] = {
            c: ((mask == c).sum().item() / validos if validos > 0 else 0.0)
            for c in CLASES_AUMENTAR
        }
 
    # Fracción media de cada clase entre las imágenes que la contienen
    fraccion_media = {}
    for c in CLASES_AUMENTAR:
        valores = [fraccion_clase[idx][c] for idx in indices if c in image_classes[idx]]
        fraccion_media[c] = max(float(np.mean(valores)) if valores else 0.0, 1e-8)
 
    sample_weights = []
 
    for idx in indices:
        present_classes = image_classes[idx]
 
        weight = 1.0
 
        for c in present_classes:
            # Rareza de la clase por número de imágenes ...
            rareza = len(train_set) / class_image_counts[c]
            # ... modulada por cuánta superficie ocupa la clase en ESTA imagen.
            # sqrt + recorte [0.25, 4] para no repetir en exceso unas pocas imágenes.
            cobertura = float(np.clip(
                np.sqrt(fraccion_clase[idx][c] / fraccion_media[c]), 0.25, 4.0
            ))
            weight += TARGET_MULTIPLIER[c] * rareza * cobertura
 
        sample_weights.append(weight)
 
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(train_set) * FACTOR_MUESTRAS,
        replacement=True,
        generator=generator
    )
 
    print("Clases prioritarias (aumentación intensa):",
          [model_class_names[c] for c in sorted(CLASES_PRIORITARIAS)])
    print("Clases moderadas:",
          [model_class_names[c] for c in sorted(CLASES_MODERADAS)])
    print(f"Muestras de entrenamiento por época: {len(train_set) * FACTOR_MUESTRAS}")
    print(f"Pesos de muestreo: min={min(sample_weights):.2f} | "
          f"media={np.mean(sample_weights):.2f} | max={max(sample_weights):.2f}")
 
    reportar_sobremuestreo(sampler, Y_train)
 
    return sampler
 
 
def reportar_sobremuestreo(sampler, Y_train):
    """Informe de cuánto se sobremuestrean las clases objetivo (celdas 10-11 del notebook).
 
    Recorre el sampler una vez, igual que el notebook; esto avanza el estado del
    generador compartido y por eso se conserva (mantiene el mismo flujo de
    muestreo que tuvo el entrenamiento original)."""
    class_pixels = Counter()
 
    for idx in range(len(Y_train)):
        values, counts = torch.unique(Y_train[idx], return_counts=True)
 
        for value, count in zip(values.tolist(), counts.tolist()):
            if value != 255:
                class_pixels[value] += count
 
    sampled_indices = list(iter(sampler))
 
    sampled_pixels = Counter()
 
    for idx in sampled_indices:
        values, counts = torch.unique(Y_train[idx], return_counts=True)
 
        for value, count in zip(values.tolist(), counts.tolist()):
            if value in CLASES_AUMENTAR:
                sampled_pixels[value] += count
 
    for c in sorted(CLASES_AUMENTAR):
        original = class_pixels[c]
        augmented = sampled_pixels[c]
 
        if original > 0:
            print(
                f"{model_class_names[c]}: "
                f"{original:,} -> {augmented:,} | "
                f"Aumento: {augmented / original:.2f}x"
            )
 
 
# ============================================================
# 6. ARQUITECTURA U-NET
# ============================================================
class BloqueDobleConv(nn.Module):
 
    def __init__(self, in_channels, out_channels):
 
        super().__init__()
 
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
 
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
 
    def forward(self, x):
        return self.conv(x)
 
 
class UNetCompacta(nn.Module):
 
    def __init__(self, in_channels=3, num_classes=7):
 
        super().__init__()
 
        self.enc1 = BloqueDobleConv(in_channels, 32)
        self.enc2 = BloqueDobleConv(32, 64)
        self.enc3 = BloqueDobleConv(64, 128)
 
        self.pool = nn.MaxPool2d(2)
 
        self.bottleneck = BloqueDobleConv(128, 256)
 
        self.up3 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec3 = BloqueDobleConv(256, 128)
 
        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec2 = BloqueDobleConv(128, 64)
 
        self.up1 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec1 = BloqueDobleConv(64, 32)
 
        self.out = nn.Conv2d(32, num_classes, 1)
 
    def forward(self, x):
 
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
 
        b = self.bottleneck(self.pool(e3))
 
        d3 = self.up3(b)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))
 
        d2 = self.up2(d3)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
 
        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))
 
        return self.out(d1)
 
 
# ============================================================
# 7. FUNCIÓN DE PÉRDIDA Y MÉTRICAS
# ============================================================
# Los píxeles sin etiqueta valen 255 (ver label_mapping y el relleno de las
# aumentaciones). Ni CrossEntropy ni Dice deben contarlos.
def _validar_formas(logits, targets):
    if logits.dim() != 4 or targets.shape != (logits.shape[0], *logits.shape[2:]):
        raise ValueError(
            f"Se esperaban logits [B,C,H,W] y targets [B,H,W]; "
            f"recibí {tuple(logits.shape)} y {tuple(targets.shape)}"
        )
 
 
class DiceLoss(nn.Module):
    """Dice multiclase (softmax). Dice por imagen y por clase, promediado;
    ignorando los píxeles con IGNORE_INDEX."""
 
    def __init__(self, eps=1e-6, ignore_index=IGNORE_INDEX):
        super().__init__()
        self.eps = eps
        self.ignore_index = ignore_index
 
    def forward(self, logits, targets):
        _validar_formas(logits, targets)
 
        num_classes = logits.shape[1]
        logits = logits.float()          # softmax/Dice siempre en fp32
        targets = targets.long()
 
        # Píxeles válidos: se excluyen de la intersección y de la unión
        valid = targets != self.ignore_index                       # [B, H, W]
        safe_targets = targets.masked_fill(~valid, 0)              # evita índices fuera de rango
        valid_f = valid.unsqueeze(1).float()                       # [B, 1, H, W]
 
        probs = F.softmax(logits, dim=1)
 
        # One-hot [B, C, H, W] por comparación (equivale a F.one_hot + permute,
        # pero sin scatter_: es determinista en CUDA con deterministic=True)
        clases = torch.arange(num_classes, device=targets.device).view(1, -1, 1, 1)
        targets_one_hot = (safe_targets.unsqueeze(1) == clases).float()
 
        # Aplanar dimensiones espaciales para el cálculo vectorial
        probs = (probs * valid_f).flatten(2)
        targets_one_hot = (targets_one_hot * valid_f).flatten(2)
 
        interseccion = (probs * targets_one_hot).sum(dim=2)
        union = probs.sum(dim=2) + targets_one_hot.sum(dim=2)
 
        dice = (2. * interseccion + self.eps) / (union + self.eps)
        return 1.0 - dice.mean()
 
 
class CrossEntropySegura(nn.Module):
    """Equivale a nn.CrossEntropyLoss(ignore_index=255) (media sobre píxeles
    válidos), pero:
      - no da NaN si un lote no tiene ningún píxel válido (0/0)
      - suma "a mano" (reduction='none'): nll_loss2d con reduction mean/sum
        NO es determinista en CUDA y falla si hay deterministic=True."""
 
    def __init__(self, ignore_index=IGNORE_INDEX):
        super().__init__()
        self.ignore_index = ignore_index
 
    def forward(self, logits, targets):
        _validar_formas(logits, targets)
        logits = logits.float()
        targets = targets.long()
        valid = targets != self.ignore_index
        loss_px = F.cross_entropy(
            logits, targets, ignore_index=self.ignore_index, reduction="none"
        )                                                           # [B, H, W]; 0 en ignorados
        return loss_px.sum() / valid.sum().clamp(min=1)
 
 
# Instanciación de pérdidas
ce_fn = CrossEntropySegura()
dice_fn = DiceLoss()
 
 
def loss_combinada(logits, targets):
    return ce_fn(logits, targets) + dice_fn(logits, targets)
 
 
def crear_metricas():
    """IoU (Jaccard) y Dice (F1) macro, ignorando IGNORE_INDEX (igual que el notebook)."""
    metric_iou = MulticlassJaccardIndex(
        num_classes=NUM_CLASSES,
        average="macro",
        ignore_index=255
    ).to(DEVICE)
 
    metric_dice = MulticlassF1Score(
        num_classes=NUM_CLASSES,
        average="macro",
        ignore_index=255
    ).to(DEVICE)
 
    return metric_iou, metric_dice
 
 
# ============================================================
# 8. FUNCIONES DE ENTRENAMIENTO Y VALIDACIÓN
# ============================================================
def entrenar_epoca(modelo, loader, optimizador, loss_fun, metric_iou, metric_dice):
    modelo.train()
 
    train_loss = 0.0
 
    metric_iou.reset()
    metric_dice.reset()
 
    for images, masks in loader:
 
        images = images.to(DEVICE)
        masks = masks.to(DEVICE)
 
        optimizador.zero_grad()
 
        outputs = modelo(images)
        loss = loss_fun(outputs, masks)
 
        loss.backward()
        optimizador.step()
 
        train_loss += loss.item()
 
        predictions = outputs.argmax(dim=1)
 
        metric_iou.update(predictions, masks)
        metric_dice.update(predictions, masks)
 
    train_loss /= len(loader)
 
    train_iou = metric_iou.compute().item()
    train_dice = metric_dice.compute().item()
 
    return train_loss, train_iou, train_dice
 
 
def validar_epoca(modelo, loader, loss_fun, metric_iou, metric_dice):
    metric_iou.reset()
    metric_dice.reset()
 
    modelo.eval()
 
    val_loss = 0.0
 
    with torch.no_grad():
 
        for images, masks in loader:
 
            images = images.to(DEVICE)
            masks = masks.to(DEVICE)
 
            outputs = modelo(images)
            loss = loss_fun(outputs, masks)
 
            val_loss += loss.item()
 
            predictions = outputs.argmax(dim=1)
 
            metric_iou.update(predictions, masks)
            metric_dice.update(predictions, masks)
 
    val_loss /= len(loader)
 
    val_iou = metric_iou.compute().item()
    val_dice = metric_dice.compute().item()
 
    return val_loss, val_iou, val_dice
 
 
# ============================================================
# 9. EJECUCIÓN DEL ENTRENAMIENTO
# ============================================================
def main():
    print("Dispositivo:", DEVICE)
 
    # --- Datos ---
    preparar_dataset()
    images_by_name, masks_by_name, common_names = emparejar_imagenes_mascaras()
 
    train_set, val_set, sampler, img_size = preparar_datos(
        images_by_name, masks_by_name, common_names
    )
 
    train_loader = DataLoader(
        train_set,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        num_workers=0,
        collate_fn=crear_collate_aumentacion(img_size)
    )
 
    val_loader = DataLoader(
        val_set,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )
 
    # --- Modelo, pérdida, métricas y optimizador ---
    # Se vuelven a fijar las semillas para que la inicialización del modelo y la
    # aleatoriedad del entrenamiento no dependan de si hubo o no descarga previa.
    fijar_semillas()
 
    loss_fun = loss_combinada  # CE + Dice
 
    metric_iou, metric_dice = crear_metricas()
 
    modelo = UNetCompacta(
        in_channels=3,
        num_classes=NUM_CLASSES
    ).to(DEVICE)
 
    optimizador = torch.optim.Adam(
        modelo.parameters(),
        lr=LEARNING_RATE
    )
 
    n_params = sum(p.numel() for p in modelo.parameters())
    print(f"Modelo: UNetCompacta | parámetros: {n_params:,} | clases de salida: {NUM_CLASSES}")
    print(f"Entrenamiento: Adam lr={LEARNING_RATE} | batch={BATCH_SIZE} | épocas={EPOCHS} "
          f"| batches/época: {len(train_loader)}")
 
    # --- Ciclo de entrenamiento y validación ---
    epochs_list = []
    train_loss_list = []
    val_loss_list = []
    train_iou_list = []
    val_iou_list = []
    train_dice_list = []
    val_dice_list = []
 
    for epoch in range(EPOCHS):
 
        train_loss, train_iou, train_dice = entrenar_epoca(
            modelo, train_loader, optimizador, loss_fun, metric_iou, metric_dice
        )
 
        val_loss, val_iou, val_dice = validar_epoca(
            modelo, val_loader, loss_fun, metric_iou, metric_dice
        )
 
        epochs_list.append(epoch + 1)
 
        train_loss_list.append(train_loss)
        val_loss_list.append(val_loss)
 
        train_iou_list.append(train_iou)
        val_iou_list.append(val_iou)
 
        train_dice_list.append(train_dice)
        val_dice_list.append(val_dice)
 
        print(
            f"Época {epoch + 1:02d} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Train IoU: {train_iou:.4f} | "
            f"Val IoU: {val_iou:.4f} | "
            f"Train Dice: {train_dice:.4f} | "
            f"Val Dice: {val_dice:.4f}")
 
    # --- Guardado ---
    history = pd.DataFrame({
        "epoch": epochs_list,
        "train_loss": train_loss_list,
        "val_loss": val_loss_list,
        "train_iou": train_iou_list,
        "val_iou": val_iou_list,
        "train_dice": train_dice_list,
        "val_dice": val_dice_list
    })
 
    guardar_resultados(modelo, history, img_size)
 
 
# ============================================================
# 10. GUARDADO DE MODELO, HISTORIAL Y GRÁFICAS
# ============================================================
def guardar_grafica(epochs, train_vals, val_vals, titulo, ylabel, ruta):
    fig, ax = plt.subplots(figsize=(8, 5))
 
    ax.plot(epochs, train_vals, label="Train")
    ax.plot(epochs, val_vals, label="Validation")
    ax.set_title(titulo)
    ax.set_xlabel("Época")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    ax.legend()
 
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)
 
 
def exportar_onnx(modelo, img_size):
    import onnx

    modelo.eval()
    device = next(modelo.parameters()).device
    alto, ancho = img_size
    entrada = torch.randn(1, 3, alto, ancho, device=device)

    with torch.no_grad():
        salida = modelo(entrada)

    if salida.shape[1] != NUM_CLASSES:
        raise ValueError(
            f"Se esperaban {NUM_CLASSES} clases, pero el modelo genera "
            f"{salida.shape[1]}."
        )

    ruta_onnx = OUTPUT_DIR / "modelo_unet.onnx"

    torch.onnx.export(
        modelo,
        entrada,
        str(ruta_onnx),
        input_names=["imagen"],
        output_names=["logits"],
        dynamic_axes={
            "imagen": {0: "batch_size"},
            "logits": {0: "batch_size"}
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False
    )

    modelo_onnx = onnx.load(str(ruta_onnx))
    onnx.checker.check_model(modelo_onnx)

    print(f"Modelo ONNX exportado y validado: {ruta_onnx}")
    print(f"Tamaño ONNX: {ruta_onnx.stat().st_size / (1024**2):.2f} MB")


def guardar_resultados(modelo, history, img_size):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
 
    # El notebook guarda los pesos finales (última época) como "unet_best.pth";
    # no existe un criterio de selección por métrica de validación.
    torch.save(modelo.state_dict(), OUTPUT_DIR / "best_model.pth")

    exportar_onnx(modelo, img_size)
 
    history.to_csv(OUTPUT_DIR / "history.csv", index=False)
 
    epochs = history["epoch"]
    guardar_grafica(epochs, history["train_loss"], history["val_loss"],
                    "U-Net - Pérdida (CE + Dice)", "Loss", PLOTS_DIR / "loss.png")
    guardar_grafica(epochs, history["train_iou"], history["val_iou"],
                    "U-Net - IoU (macro)", "IoU", PLOTS_DIR / "iou.png")
    guardar_grafica(epochs, history["train_dice"], history["val_dice"],
                    "U-Net - Dice (macro)", "Dice", PLOTS_DIR / "dice.png")
 
    print(f"Modelo guardado en: {OUTPUT_DIR / 'best_model.pth'}")
    print(f"Historial guardado en: {OUTPUT_DIR / 'history.csv'}")
    print(f"Gráficas guardadas en: {PLOTS_DIR}")
 
 
if __name__ == "__main__":
    main()
 