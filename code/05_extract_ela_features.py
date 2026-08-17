from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
import cv2


PROJECT_ROOT = Path(__file__).resolve().parents[1]

ELA_DIR = PROJECT_ROOT / "ela_images"
RESULTS_DIR = PROJECT_ROOT / "results"

JPEG_QUALITIES = [98, 97, 95, 92, 90, 88, 85]
LABELS = ["real", "ai"]

IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png", ".webp"]


def list_images(folder):
    image_paths = []
    if not folder.exists():
        return image_paths

    for path in folder.iterdir():
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            image_paths.append(path)

    return sorted(image_paths)


def calculate_entropy(gray_array):
    """
    Calculate image entropy based on grayscale histogram.
    Entropy measures the complexity / randomness of the ELA image.
    """
    hist, _ = np.histogram(gray_array.flatten(), bins=256, range=(0, 256))
    prob = hist / np.sum(hist)
    prob = prob[prob > 0]

    entropy = -np.sum(prob * np.log2(prob))
    return float(entropy)


def extract_features(image_path):
    """
    Extract numerical features from one ELA image.
    """
    img = Image.open(image_path).convert("L")
    gray = np.array(img).astype(np.float32)

    # Basic statistical features
    mean_intensity = float(np.mean(gray))
    std_intensity = float(np.std(gray))
    min_value = float(np.min(gray))
    max_value = float(np.max(gray))
    median_value = float(np.median(gray))

    # Percentile features
    p90 = float(np.percentile(gray, 90))
    p95 = float(np.percentile(gray, 95))
    p99 = float(np.percentile(gray, 99))

    # Entropy feature
    entropy = calculate_entropy(gray)

    # Bright pixel ratios
    # ELA images are often dark, so thresholds 30, 50, 80 are more useful than only 200.
    bright_ratio_30 = float(np.mean(gray > 30))
    bright_ratio_50 = float(np.mean(gray > 50))
    bright_ratio_80 = float(np.mean(gray > 80))

    # Edge / gradient feature using Sobel filter
    gray_uint8 = gray.astype(np.uint8)
    sobel_x = cv2.Sobel(gray_uint8, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray_uint8, cv2.CV_64F, 0, 1, ksize=3)
    gradient_magnitude = np.sqrt(sobel_x ** 2 + sobel_y ** 2)
    edge_intensity = float(np.mean(gradient_magnitude))

    return {
        "mean": mean_intensity,
        "std": std_intensity,
        "min": min_value,
        "max": max_value,
        "median": median_value,
        "p90": p90,
        "p95": p95,
        "p99": p99,
        "entropy": entropy,
        "bright_ratio_30": bright_ratio_30,
        "bright_ratio_50": bright_ratio_50,
        "bright_ratio_80": bright_ratio_80,
        "edge_intensity": edge_intensity,
    }


def main():
    rows = []

    for quality in JPEG_QUALITIES:
        for label in LABELS:
            folder = ELA_DIR / f"quality_{quality}" / label
            image_paths = list_images(folder)

            print(f"\nProcessing {label} images at JPEG quality {quality}")
            print(f"Found {len(image_paths)} ELA images.")

            for image_path in tqdm(image_paths):
                features = extract_features(image_path)

                rows.append({
                    "image_name": image_path.name,
                    "label": label,
                    "quality": quality,
                    **features
                })

    df = pd.DataFrame(rows)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    output_path = RESULTS_DIR / "ela_features.csv"
    df.to_csv(output_path, index=False)

    print("\nFeature extraction completed.")
    print(f"Saved feature table to: {output_path}")
    print(f"Total rows: {len(df)}")

    print("\nFirst five rows:")
    print(df.head())

    print("\nMean feature values grouped by label and quality:")
    summary = df.groupby(["label", "quality"])[
        ["mean", "std", "entropy", "bright_ratio_30", "bright_ratio_50", "edge_intensity"]
    ].mean()

    print(summary)


if __name__ == "__main__":
    main()