from pathlib import Path
from PIL import Image, ImageChops, ImageEnhance
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_DIR = PROJECT_ROOT / "dataset"
COMPRESSED_DIR = PROJECT_ROOT / "compressed_images"
ELA_OUTPUT_DIR = PROJECT_ROOT / "ela_images"

IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png", ".webp"]
JPEG_QUALITIES = [98, 97, 95, 92, 90, 88, 85]


def list_images(folder):
    image_paths = []

    for path in folder.iterdir():
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            image_paths.append(path)

    return sorted(image_paths)


def generate_ela(original_path, compressed_path, output_path):
    try:
        original = Image.open(original_path).convert("RGB")
        compressed = Image.open(compressed_path).convert("RGB")

        # Make sure both images have the same size
        if original.size != compressed.size:
            compressed = compressed.resize(original.size)

        # Difference between original and recompressed image
        diff = ImageChops.difference(original, compressed)

        # Automatically amplify the difference
        extrema = diff.getextrema()
        max_diff = max([ex[1] for ex in extrema])

        if max_diff == 0:
            scale = 1
        else:
            scale = 255.0 / max_diff

        ela_image = ImageEnhance.Brightness(diff).enhance(scale)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        ela_image.save(output_path)

    except Exception as e:
        print(f"Failed to generate ELA for {original_path.name}: {e}")


def process_label(label):
    original_folder = DATASET_DIR / label
    original_images = list_images(original_folder)

    print(f"\nGenerating ELA images for {label}...")
    print(f"Found {len(original_images)} original images.")

    for quality in JPEG_QUALITIES:
        print(f"\nJPEG quality = {quality}")

        for original_path in tqdm(original_images):
            compressed_path = (
                COMPRESSED_DIR
                / f"quality_{quality}"
                / label
                / f"{original_path.stem}_q{quality}.jpg"
            )

            output_path = (
                ELA_OUTPUT_DIR
                / f"quality_{quality}"
                / label
                / f"{original_path.stem}_ela_q{quality}.jpg"
            )

            if compressed_path.exists():
                generate_ela(original_path, compressed_path, output_path)
            else:
                print(f"Compressed image not found: {compressed_path}")


def main():
    process_label("real")
    process_label("ai")

    print("\nELA generation completed.")


if __name__ == "__main__":
    main()