import os
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset, DataLoader


def create_metal_surface_image(has_defect: bool, rng: np.random.Generator, size: int = 256) -> np.ndarray:
    """
    Формує макрознімок поверхні металевої заготовки 256x256 px (RGB):
      - Клас 0 (No Defect): шліфована металева текстура з напрямленими рисками,
        нерівномірним цеховим освітленням та технологічними відблисками.
      - Клас 1 (Crack Defect): поверхня з розгалуженими мікротріщинами та
        локальними зонами пластичної деформації / вм'ятин.
    """
    x_grid = np.linspace(-1.0, 1.0, size, dtype=np.float32)
    y_grid = np.linspace(-1.0, 1.0, size, dtype=np.float32)
    xx, yy = np.meshgrid(x_grid, y_grid)
    angle = float(rng.uniform(0, np.pi))
    illum = 146.0 + 24.0 * (xx * np.cos(angle) + yy * np.sin(angle))

    streaks_1d = rng.normal(0, 10.0, size=(1, size)).astype(np.float32)
    streaks = np.repeat(streaks_1d, size, axis=0)
    if rng.random() > 0.5:
        streaks = streaks.T
    streaks = cv2.GaussianBlur(streaks, (3, 3), 0.75)

    sensor_noise = rng.normal(0, 5.0, size=(size, size)).astype(np.float32)
    gray = illum + streaks + sensor_noise

    # Імітація технологічних відблисків в обох класах (hard negatives)
    if rng.random() < 0.42:
        cx, cy = int(rng.integers(44, size - 44)), int(rng.integers(44, size - 44))
        rad = int(rng.integers(14, 28))
        glare = np.zeros((size, size), dtype=np.float32)
        cv2.circle(glare, (cx, cy), rad, float(rng.uniform(-20, 26)), -1)
        glare = cv2.GaussianBlur(glare, (21, 21), 7.0)
        gray += glare

    if has_defect:
        # 1. Локальна зона пластичної деформації
        if rng.random() < 0.75:
            dx, dy = int(rng.integers(48, size - 48)), int(rng.integers(48, size - 48))
            ax1, ax2 = int(rng.integers(16, 35)), int(rng.integers(10, 24))
            rot = float(rng.uniform(0, 180))
            deform = np.zeros((size, size), dtype=np.float32)
            cv2.ellipse(deform, (dx, dy), (ax1, ax2), rot, 0, 360, float(rng.uniform(-38, -20)), -1)
            deform = cv2.GaussianBlur(deform, (13, 13), 4.0)
            gray += deform

        # 2. Розгалужені мікротріщини
        num_cracks = int(rng.integers(1, 3))
        for _ in range(num_cracks):
            px = float(rng.integers(30, size - 30))
            py = float(rng.integers(30, size - 30))
            theta = float(rng.uniform(0, 2 * np.pi))
            steps = int(rng.integers(48, 96))
            thickness = int(rng.choice([1, 1, 2]))
            depth = float(rng.uniform(55, 90))
            pts = []
            for _ in range(steps):
                pts.append((int(round(px)), int(round(py))))
                theta += float(rng.normal(0, 0.28))
                px = np.clip(px + 2.1 * np.cos(theta), 4, size - 5)
                py = np.clip(py + 2.1 * np.sin(theta), 4, size - 5)
            crack_mask = np.zeros((size, size), dtype=np.uint8)
            for i in range(len(pts) - 1):
                cv2.line(crack_mask, pts[i], pts[i + 1], 255, thickness=thickness, lineType=cv2.LINE_AA)
            crack_blur = cv2.GaussianBlur(crack_mask.astype(np.float32) / 255.0, (3, 3), 0.55)
            gray -= depth * crack_blur

    gray = np.clip(gray, 0, 255).astype(np.uint8)
    b_ch = np.clip(gray.astype(np.int16) + 5, 0, 255).astype(np.uint8)
    g_ch = gray
    r_ch = np.clip(gray.astype(np.int16) - 4, 0, 255).astype(np.uint8)
    return np.stack([r_ch, g_ch, b_ch], axis=-1)


def generate_surface_dataset_files(
    root_dir: str = "data/metal_surface_256x256",
    samples_per_class: int = 50,
    seed: int = 42,
) -> tuple[list[str], list[int]]:
    """Генерує та зберігає PNG-макрознімки 256x256 px у каталоги класів 0 та 1."""
    class_dirs = {
        0: os.path.join(root_dir, "0_no_defect"),
        1: os.path.join(root_dir, "1_crack_defect"),
    }
    for d in class_dirs.values():
        os.makedirs(d, exist_ok=True)

    rng = np.random.default_rng(seed)
    filepaths: list[str] = []
    labels: list[int] = []

    for label in (0, 1):
        prefix = "ok" if label == 0 else "crack"
        for idx in range(samples_per_class):
            fname = os.path.join(class_dirs[label], f"{prefix}_{idx:03d}.png")
            if not os.path.exists(fname):
                rgb = create_metal_surface_image(has_defect=bool(label), rng=rng, size=256)
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                cv2.imwrite(fname, bgr)
            filepaths.append(fname)
            labels.append(label)

    return filepaths, labels


class MetalSurfaceDataset(Dataset):
    """PyTorch Dataset з пайплайном попередньої обробки та аугментації для макрознімків 256x256 px."""

    def __init__(self, image_paths: list[str], labels: list[int], train: bool = True, seed: int = 42):
        self.image_paths = image_paths
        self.labels = labels
        self.train = train
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.image_paths)

    def _transform(self, rgb: np.ndarray) -> torch.Tensor:
        if self.train:
            if self.rng.random() > 0.5:
                rgb = np.fliplr(rgb).copy()
            if self.rng.random() > 0.5:
                rgb = np.flipud(rgb).copy()
            k_rot = int(self.rng.integers(0, 4))
            if k_rot > 0:
                rgb = np.rot90(rgb, k=k_rot).copy()

        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
        mean = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1)
        std = torch.tensor([0.25, 0.25, 0.25]).view(3, 1, 1)
        return (tensor - mean) / std

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        bgr = cv2.imread(self.image_paths[idx], cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Не вдалося завантажити зображення: {self.image_paths[idx]}")
        if bgr.shape[0] != 256 or bgr.shape[1] != 256:
            bgr = cv2.resize(bgr, (256, 256), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return self._transform(rgb), self.labels[idx]


def build_dataloaders(
    root_dir: str = "data/metal_surface_256x256",
    samples_per_class: int = 50,
    batch_size: int = 35,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader, list[str], list[int]]:
    """Формує навчальну (70%) та тестову (30%) вибірки DataLoader для макрознімків 256x256 px."""
    paths, labels = generate_surface_dataset_files(
        root_dir=root_dir, samples_per_class=samples_per_class, seed=seed
    )
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(paths))
    paths_shuf = [paths[i] for i in indices]
    labels_shuf = [labels[i] for i in indices]

    split_idx = int(len(paths_shuf) * 0.70)
    train_ds = MetalSurfaceDataset(paths_shuf[:split_idx], labels_shuf[:split_idx], train=True, seed=seed)
    test_ds = MetalSurfaceDataset(paths_shuf[split_idx:], labels_shuf[split_idx:], train=False, seed=seed + 1)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    return train_loader, test_loader, paths_shuf, labels_shuf
