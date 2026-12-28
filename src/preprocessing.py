"""Preprocessing dan Dataset PyTorch untuk Brain Tumor MRI (lazy loading)."""
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
IMG_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Peluang sebuah gambar Training diaugmentasi pada tiap epoch (on-the-fly).
# Rasio original : augmented per epoch = (1 - AUG_P) : AUG_P  ->  jauh di bawah batas 1:4.
AUG_P = 0.7


def get_eval_transform():
    """Resize 224x224 + normalisasi ImageNet (tanpa augmentasi). Untuk Validation dan Testing."""
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def _aug_list():
    """Daftar augmentasi ringan (latar hitam dipertahankan dengan fill=0)."""
    return [
        transforms.RandomRotation(degrees=10, fill=0),
        transforms.RandomAffine(degrees=0, translate=(0.05, 0.05),
                                scale=(0.95, 1.05), shear=5, fill=0),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.RandomHorizontalFlip(p=0.5),
    ]


def get_augment_only():
    """Hanya augmentasi (input dan output PIL), dipakai untuk visualisasi."""
    return transforms.Compose(_aug_list())


def get_train_transform(aug_p: float = AUG_P):
    """Resize -> augmentasi acak (peluang aug_p) -> tensor -> normalisasi. Hanya untuk Train."""
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomApply(_aug_list(), p=aug_p),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class MRIDataset(Dataset):
    """Membaca gambar hanya saat dibutuhkan (lazy), selalu dikonversi ke RGB."""

    def __init__(self, df: pd.DataFrame, root, transform=None):
        self.root = Path(root)
        self.paths = df["filepath"].tolist()
        self.labels = df["label_idx"].astype(int).tolist()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.root / self.paths[i]) as im:
            img = im.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, self.labels[i]


def make_loader(df, root, transform, batch_size=4, shuffle=False, seed=42):
    """DataLoader hemat RAM: num_workers=0, persistent_workers=False."""
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(
        MRIDataset(df, root, transform),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=False,
        generator=g if shuffle else None,
    )


def denormalize(x: torch.Tensor) -> torch.Tensor:
    """Mengembalikan tensor ternormalisasi ke rentang 0-1 untuk visualisasi."""
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (x * std + mean).clamp(0, 1)