from pathlib import Path
import random

from PIL import Image
from torch.utils.data import Dataset


def _build_samples(data_root, split):
    data_root = Path(data_root)
    image_root = data_root / "car_data" / "car_data"
    split_dir = image_root / split

    if not split_dir.exists():
        raise FileNotFoundError(f"Missing split directory: {split_dir}")

    class_names = sorted(path.name for path in split_dir.iterdir() if path.is_dir())
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}
    samples = []

    for class_name in class_names:
        class_dir = split_dir / class_name
        for image_path in sorted(class_dir.iterdir()):
            if image_path.is_file() and image_path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                samples.append((image_path, class_to_idx[class_name]))
    return samples, class_names


class StanfordCarsDataset(Dataset):
    def __init__(self, samples, class_names, transform=None):
        self.samples = list(samples)
        self.class_names = list(class_names)
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_path, label = self.samples[index]
        image = Image.open(image_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label


def build_datasets(data_root, train_transform, eval_transform, val_ratio=0.1, seed=42):
    train_samples, class_names = _build_samples(data_root, split="train")
    test_samples, _ = _build_samples(data_root, split="test")

    rng = random.Random(seed)
    indices = list(range(len(train_samples)))
    rng.shuffle(indices)

    val_size = max(1, int(len(indices) * val_ratio))
    val_size = min(val_size, len(indices) - 1)
    val_indices = set(indices[:val_size])

    train_split = [train_samples[i] for i in indices if i not in val_indices]
    val_split = [train_samples[i] for i in indices if i in val_indices]

    train_dataset = StanfordCarsDataset(train_split, class_names, transform=train_transform)
    val_dataset = StanfordCarsDataset(val_split, class_names, transform=eval_transform)
    test_dataset = StanfordCarsDataset(test_samples, class_names, transform=eval_transform)
    return train_dataset, val_dataset, test_dataset, class_names
