import argparse
import random
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


class LeafDataset(Dataset):
    def __init__(
        self,
        samples: Sequence[Tuple[Path, int]],
        image_size: int,
    ) -> None:
        self.samples = list(samples)
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        image_path, label = self.samples[index]
        with Image.open(image_path) as source:
            image = source.convert("RGB").resize(
                (self.image_size, self.image_size)
            )
            pixels = np.asarray(image, dtype=np.float32) / 255.0
        image_tensor = torch.from_numpy(pixels).permute(2, 0, 1)
        return image_tensor, label


class LeafCNN(nn.Module):
    def __init__(self, class_count: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(128, class_count),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(images))


def load_samples(data_dir: Path) -> Tuple[List[str], List[Tuple[Path, int]]]:
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Folder dataset tidak ditemukan: {data_dir}")

    class_dirs = sorted(
        path
        for path in data_dir.iterdir()
        if path.is_dir()
        and any(
            image.is_file() and image.suffix.lower() in IMAGE_EXTENSIONS
            for image in path.iterdir()
        )
    )
    if not class_dirs:
        raise ValueError(f"Tidak ada folder kelas di dalam: {data_dir}")

    class_names = [path.name for path in class_dirs]
    samples: List[Tuple[Path, int]] = []
    for label, class_dir in enumerate(class_dirs):
        image_paths = sorted(
            path
            for path in class_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if len(image_paths) < 3:
            raise ValueError(
                f"Kelas '{class_dir.name}' harus memiliki minimal 3 gambar; "
                f"ditemukan {len(image_paths)}."
            )
        samples.extend((path, label) for path in image_paths)

    return class_names, samples


def split_samples(
    samples: Sequence[Tuple[Path, int]],
    class_count: int,
    seed: int,
) -> Tuple[List[int], List[int], List[int]]:
    generator = torch.Generator().manual_seed(seed)
    train_indices: List[int] = []
    validation_indices: List[int] = []
    test_indices: List[int] = []

    for label in range(class_count):
        indices = [i for i, (_, sample_label) in enumerate(samples) if sample_label == label]
        shuffled = torch.randperm(len(indices), generator=generator).tolist()
        indices = [indices[i] for i in shuffled]
        train_count = max(1, int(len(indices) * 0.7))
        validation_count = max(1, int(len(indices) * 0.15))
        if train_count + validation_count >= len(indices):
            train_count = len(indices) - 2
            validation_count = 1
        train_indices.extend(indices[:train_count])
        validation_indices.extend(indices[train_count : train_count + validation_count])
        test_indices.extend(indices[train_count + validation_count :])

    return train_indices, validation_indices, test_indices


def accuracy(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            predictions = model(images).argmax(dim=1)
            correct += int((predictions == labels).sum().item())
            total += labels.numel()
    return correct / total if total else 0.0


def train(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    class_names, samples = load_samples(args.data_dir)
    train_indices, validation_indices, test_indices = split_samples(
        samples, len(class_names), args.seed
    )
    dataset = LeafDataset(samples, args.image_size)
    train_loader = DataLoader(
        Subset(dataset, train_indices), batch_size=args.batch_size, shuffle=True
    )
    validation_loader = DataLoader(
        Subset(dataset, validation_indices), batch_size=args.batch_size
    )
    test_loader = DataLoader(
        Subset(dataset, test_indices), batch_size=args.batch_size
    )

    model = LeafCNN(len(class_names)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    loss_function = nn.CrossEntropyLoss()
    print(
        f"Device: {device} | Gambar: {len(samples)} | "
        f"Kelas: {', '.join(class_names)}"
    )

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            loss = loss_function(model(images), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * labels.size(0)

        average_loss = total_loss / len(train_indices)
        validation_accuracy = accuracy(model, validation_loader, device)
        print(
            f"Epoch {epoch + 1}/{args.epochs} | "
            f"loss: {average_loss:.4f} | "
            f"akurasi validasi: {validation_accuracy:.1%}"
        )

    test_accuracy = accuracy(model, test_loader, device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "class_names": class_names,
            "image_size": args.image_size,
        },
        args.output,
    )
    print(f"Akurasi data uji: {test_accuracy:.1%}")
    print(f"Model disimpan: {args.output}")
    print("Akurasi ini adalah hasil uji pada dataset, bukan jaminan di lapangan.")


def predict(image_path: Path, model_path: Path) -> None:
    if not image_path.is_file():
        raise FileNotFoundError(f"Gambar tidak ditemukan: {image_path}")
    if not model_path.is_file():
        raise FileNotFoundError(f"File model tidak ditemukan: {model_path}")

    checkpoint: Dict[str, object] = torch.load(
        model_path, map_location="cpu", weights_only=True
    )
    class_names = checkpoint["class_names"]
    image_size = checkpoint["image_size"]
    if not isinstance(class_names, list) or not isinstance(image_size, int):
        raise ValueError("Format file model tidak sesuai.")

    model = LeafCNN(len(class_names))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    image = LeafDataset([(image_path, 0)], image_size)[0][0].unsqueeze(0)
    with torch.inference_mode():
        probabilities = torch.softmax(model(image), dim=1)[0]
    predicted_index = int(probabilities.argmax().item())
    print(
        f"Prediksi: {class_names[predicted_index]} | "
        f"skor softmax: {probabilities[predicted_index].item():.1%}"
    )


def parse_args() -> argparse.Namespace:
    default_data_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Baseline CNN untuk klasifikasi citra daun cabai."
    )
    parser.add_argument("--data-dir", type=Path, default=default_data_dir)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output", type=Path, default=Path("model_daun_cabai.pth")
    )
    parser.add_argument(
        "--predict",
        type=Path,
        help="Jalankan prediksi satu gambar menggunakan model tersimpan.",
    )
    parser.add_argument(
        "--model", type=Path, default=Path("model_daun_cabai.pth")
    )
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.image_size < 8:
        parser.error("--epochs/--batch-size harus positif dan --image-size >= 8.")
    return args


def main() -> None:
    args = parse_args()
    if args.predict:
        predict(args.predict, args.model)
    else:
        train(args)


if __name__ == "__main__":
    main()
