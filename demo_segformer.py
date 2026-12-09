from glob import glob
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as functional
from PIL import Image
from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor


# Folder dataset lokal; ubah nilainya jika folder dipindahkan.
IMAGE_DIR = Path(
    r"C:\Users\aji13\Downloads\Chili-Leaf-Disease-Dataset-main"
    r"\Chili-Leaf-Disease-Dataset-main\Spot Leaf"
)
MODEL_NAME = "nvidia/segformer-b0-finetuned-ade-512-512"
MAX_IMAGES = 3
LESION_THRESHOLD = 15
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main() -> None:
    # Validasi folder dan kumpulkan maksimal tiga gambar JPG/PNG secara berurutan.
    if not IMAGE_DIR.is_dir():
        raise FileNotFoundError(
            f"Folder gambar tidak ditemukan: {IMAGE_DIR}\n"
            "Pastikan folder 'Spot Leaf' tersedia atau ubah IMAGE_DIR di skrip."
        )

    image_paths = sorted(
        path
        for path in glob(str(IMAGE_DIR / "*"))
        if Path(path).suffix.lower() in {".jpg", ".png"}
    )[:MAX_IMAGES]
    if not image_paths:
        raise FileNotFoundError(
            f"Tidak ada gambar .jpg atau .png di folder: {IMAGE_DIR}"
        )

    # Muat prosesor dan model pra-latih sekali untuk seluruh gambar.
    print(f"Menggunakan device: {DEVICE}")
    processor = SegformerImageProcessor.from_pretrained(MODEL_NAME)
    model = SegformerForSemanticSegmentation.from_pretrained(MODEL_NAME)
    model.to(DEVICE)
    model.eval()

    # ADE20K tidak menyediakan kelas "background" khusus; gunakan kelas vegetasi
    # yang dikenal agar piksel latar seperti dinding atau langit tidak dihitung.
    plant_labels = {"plant", "tree", "grass", "flower", "palm"}
    id_to_label = model.config.id2label
    plant_class_ids = {
        int(class_id)
        for class_id, label in id_to_label.items()
        if str(label).strip().lower() in plant_labels
    }
    if not plant_class_ids:
        raise RuntimeError(
            "Label kelas tanaman tidak ditemukan pada konfigurasi model ADE20K."
        )

    # Satu baris visualisasi untuk setiap gambar: asli, segmentasi, dan overlay.
    figure, axes = plt.subplots(
        len(image_paths), 3, figsize=(18, 6 * len(image_paths)), squeeze=False
    )

    for row, image_path in enumerate(image_paths):
        # Buka dan konversi setiap gambar ke RGB untuk masukan model yang seragam.
        with Image.open(image_path) as source_image:
            image = source_image.convert("RGB")
        image_array = np.asarray(image)

        # Jalankan inferensi dan kembalikan mask prediksi ke resolusi gambar asli.
        inputs = processor(images=image, return_tensors="pt")
        inputs = {name: tensor.to(DEVICE) for name, tensor in inputs.items()}
        with torch.inference_mode():
            logits = model(**inputs).logits
        upsampled_logits = functional.interpolate(
            logits,
            size=(image.height, image.width),
            mode="bilinear",
            align_corners=False,
        )
        prediction = upsampled_logits.argmax(dim=1)[0].cpu().numpy()

        # Hitung piksel lesi dari skor hijau hanya di area yang diprediksi tanaman.
        red = image_array[:, :, 0].astype(np.float32)
        green = image_array[:, :, 1].astype(np.float32)
        blue = image_array[:, :, 2].astype(np.float32)
        green_score = green - (red + blue) / 2
        plant_mask = np.isin(prediction, list(plant_class_ids))
        lesion_mask = (green_score < LESION_THRESHOLD) & plant_mask

        plant_pixel_count = int(plant_mask.sum())
        if plant_pixel_count:
            lesion_ratio = float(lesion_mask.sum() / plant_pixel_count)
            if lesion_ratio < 0.05:
                severity = "Sehat / Ringan"
            elif lesion_ratio < 0.15:
                severity = "Ringan"
            elif lesion_ratio <= 0.30:
                severity = "Sedang"
            else:
                severity = "Berat"
            percentage_text = f"{lesion_ratio:.1%}"
            overlay_title = (
                f"Lesi: {percentage_text} | {severity}"
            )
            print(
                f"{Path(image_path).name}: luas lesi {percentage_text} "
                f"({severity})"
            )
        else:
            overlay_title = "Area tanaman tidak terdeteksi"
            print(f"{Path(image_path).name}: area tanaman tidak terdeteksi.")

        # Warnai area lesi merah pada salinan gambar, tanpa mengubah gambar asli.
        overlay = image_array.copy()
        overlay[lesion_mask] = [255, 0, 0]

        axes[row, 0].imshow(image)
        axes[row, 0].set_title(f"Gambar Asli: {Path(image_path).name}")
        axes[row, 1].imshow(
            prediction,
            cmap="tab20",
            vmin=0,
            vmax=max(len(id_to_label) - 1, 1),
        )
        axes[row, 1].set_title("Hasil Segmentasi ADE20K")
        axes[row, 2].imshow(overlay)
        axes[row, 2].set_title(overlay_title)
        for axis in axes[row]:
            axis.axis("off")

    # Simpan seluruh hasil sebelum menampilkan jendela visualisasi.
    figure.tight_layout()
    figure.savefig("hasil_segmentasi.png", dpi=150, bbox_inches="tight")
    print("Hasil visualisasi disimpan sebagai hasil_segmentasi.png")
    plt.show()


if __name__ == "__main__":
    main()
