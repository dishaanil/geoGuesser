# src/dataset.py

import pandas as pd
from pathlib import Path
from typing import Optional, Callable

import torch
from torch.utils.data import Dataset, DataLoader

from torchvision.io import read_image, ImageReadMode
import torchvision.transforms as T
import torchvision.transforms.functional as F

from .config import (
    IMG_SIZE,
    TRAIN_IMG_DIR,
    TEST_IMG_DIR,
    NUM_WORKERS,
    PREFETCH_FACTOR,
    PERSISTENT_WORKERS,
)


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)


def build_transforms(train: bool, img_size: int) -> Callable:
    """
    No flips (N/E/S/W semantics).
    Crop policy:
      - train: Resize slightly larger -> RandomCrop
      - val/test: Resize slightly larger -> CenterCrop
    """
    resize_to = img_size + 32  # common safe margin

    if train:
        return T.Compose([
            T.Resize((resize_to, resize_to), antialias=True),
            T.RandomCrop((img_size, img_size)),
            # light photometric jitter can help, but keep mild
            T.ColorJitter(brightness=0.10, contrast=0.10, saturation=0.05, hue=0.02),
            # convert + normalize
            T.Lambda(lambda x: x.float().div(255.0)),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
    else:
        return T.Compose([
            T.Resize((resize_to, resize_to), antialias=True),
            T.CenterCrop((img_size, img_size)),
            T.Lambda(lambda x: x.float().div(255.0)),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])


class GeoDataset(Dataset):
    """
    Returns:
      train=True:
        imgs: [4, 3, H, W] (N,E,S,W)
        target_state: LongTensor []
        target_gps: FloatTensor [2] (lat, lon)
      train=False:
        imgs: [4, 3, H, W]
        sample_id
    """

    def __init__(
        self,
        df: pd.DataFrame,
        img_dir: Path,
        train: bool = True,
        transform: Optional[Callable] = None,
        img_size: int = IMG_SIZE,
    ):
        self.df = df.reset_index(drop=True)
        self.img_dir = Path(img_dir)
        self.train = train
        self.img_size = img_size
        self.transform = transform if transform is not None else build_transforms(train=train, img_size=img_size)

    def __len__(self):
        return len(self.df)

    def _load_image(self, fname: str) -> torch.Tensor:
        # read_image returns uint8 tensor [C,H,W] in RGB with ImageReadMode.RGB
        img_path = str(self.img_dir / fname)
        x = read_image(img_path, mode=ImageReadMode.RGB)  # uint8 [3,H,W]
        x = self.transform(x)  # float [3,H,W] normalized
        return x

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]

        imgs = []
        for col in ["image_north", "image_east", "image_south", "image_west"]:
            imgs.append(self._load_image(row[col]))
        imgs = torch.stack(imgs, dim=0)  # [4, 3, H, W]

        if self.train:
            target_state = torch.tensor(int(row["state_idx"]), dtype=torch.long)
            target_gps = torch.tensor([float(row["latitude"]), float(row["longitude"])], dtype=torch.float32)
            return imgs, target_state, target_gps
        else:
            return imgs, row["sample_id"]


def create_dataloaders(train_df, val_df, batch_size: int, num_workers: int = NUM_WORKERS):
    train_ds = GeoDataset(train_df, TRAIN_IMG_DIR, train=True, img_size=IMG_SIZE)
    val_ds   = GeoDataset(val_df,   TRAIN_IMG_DIR, train=True, img_size=IMG_SIZE, transform=build_transforms(train=False, img_size=IMG_SIZE))

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        prefetch_factor=PREFETCH_FACTOR,
        persistent_workers=PERSISTENT_WORKERS,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        prefetch_factor=PREFETCH_FACTOR,
        persistent_workers=PERSISTENT_WORKERS,
    )
    return train_loader, val_loader
