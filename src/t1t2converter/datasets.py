import os
import random
import re
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image


class UnifiedBrainDataset(Dataset):
    def __init__(self, root_dir, transform=None, split="train", seed=42):
        assert split in ["train", "val",
                         "test"], "split must be 'train', 'val' or 'test'"
        self.root_dir = root_dir
        self.transform = transform
        self.split = split
        self.seed = seed
        self.samples = self._create_file_pairs()
        self._split_dataset()

    def _create_file_pairs(self):
        t1_dir = os.path.join(self.root_dir, "t1")
        t2_dir = os.path.join(self.root_dir, "t2")

        t1_files = set(os.listdir(t1_dir))
        t2_files = set(os.listdir(t2_dir))
        common_files = list(t1_files.intersection(t2_files))
        common_files.sort()

        pairs = [(os.path.join(t1_dir, fname), os.path.join(t2_dir, fname))
                 for fname in common_files]
        return pairs

    def _split_dataset(self):
        random.seed(self.seed)
        random.shuffle(self.samples)

        n_total = len(self.samples)
        n_train = int(n_total * 0.80)
        n_val = int(n_total * 0.05)

        if self.split == "train":
            self.samples = self.samples[:n_train]
        elif self.split == "val":
            self.samples = self.samples[n_train:n_train + n_val]
        elif self.split == "test":
            self.samples = self.samples[n_train + n_val:]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        t1_path, t2_path = self.samples[idx]
        t1_image = Image.open(t1_path).convert("L")
        t2_image = Image.open(t2_path).convert("L")

        if self.transform:
            t1_image = self.transform(t1_image)
            t2_image = self.transform(t2_image)

        return {
            "t1": t1_image,
            "t2": t2_image,
            "filename": os.path.basename(t1_path)
        }


def _natural_key(path: Path):
    """Sort 2.png before 10.png while still supporting arbitrary filenames."""
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", path.name)]


def _pil_grayscale_to_tensor(image: Image.Image) -> torch.Tensor:
    array = np.asarray(image, dtype=np.float32) / 255.0
    if array.ndim != 2:
        raise ValueError(f"Expected a grayscale image, got shape {array.shape}.")
    return torch.from_numpy(array).unsqueeze(0)


class PairedSideBySidePNGsDataset(Dataset):
    """Dataset for registered source->target pairs stored in one side-by-side PNG.

    Expected layout:

        dataset_root/task_name/split/*.png

    Each PNG is converted to grayscale, split down the middle, and returned as a
    source tensor from the left half and target tensor from the right half.
    """

    valid_splits = {"train", "val", "test"}

    def __init__(
        self,
        dataset_root,
        task_name: str,
        split: str = "train",
        image_size: int = 256,
        augment: bool = False,
    ):
        if split not in self.valid_splits:
            raise ValueError(f"split must be one of {sorted(self.valid_splits)}, got {split!r}.")
        if image_size <= 0:
            raise ValueError("image_size must be a positive integer.")

        self.dataset_root = Path(dataset_root)
        self.task_name = task_name
        self.split = split
        self.image_size = image_size
        self.augment = augment
        self.split_dir = self.dataset_root / task_name / split

        if not self.split_dir.is_dir():
            raise FileNotFoundError(
                f"Dataset split directory does not exist: {self.split_dir}. "
                "Expected dataset_root/task_name/split, for example IXI/PD_T2/train."
            )

        self.files = sorted(
            [path for path in self.split_dir.iterdir() if path.suffix.lower() == ".png"],
            key=_natural_key,
        )
        if not self.files:
            raise FileNotFoundError(f"No PNG files found in {self.split_dir}.")

    def __len__(self):
        return len(self.files)

    def _split_pair(self, image_path: Path):
        image = Image.open(image_path).convert("L")
        width, height = image.size
        if width < 2 or width % 2 != 0:
            raise ValueError(
                f"Expected an even-width side-by-side PNG, got {width}x{height}: {image_path}"
            )

        midpoint = width // 2
        source = image.crop((0, 0, midpoint, height))
        target = image.crop((midpoint, 0, width, height))

        expected_size = (self.image_size, self.image_size)
        if source.size != expected_size:
            source = source.resize(expected_size, Image.Resampling.BILINEAR)
        if target.size != expected_size:
            target = target.resize(expected_size, Image.Resampling.BILINEAR)

        if self.augment and self.split == "train" and random.random() < 0.5:
            source = source.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            target = target.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

        return source, target

    def __getitem__(self, idx):
        image_path = self.files[idx]
        source_image, target_image = self._split_pair(image_path)

        return {
            "source": _pil_grayscale_to_tensor(source_image),
            "target": _pil_grayscale_to_tensor(target_image),
            "filename": image_path.name,
            "task_name": self.task_name,
        }


class PredictionDataset(Dataset):
    def __init__(self, directory):
        super().__init__()
        self.directory = directory
        self.files = sorted([
            f for f in os.listdir(directory) if f.endswith('.pt')
        ])
        if not self.files:
            raise ValueError(f"No .pt files found in directory: {directory}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        file_path = os.path.join(self.directory, self.files[idx])
        data = torch.load(file_path)
        # expected shape: [1, H, W] or [C, H, W]
        pred = data["prediction"]
        gt = data["target"]
        return pred, gt
