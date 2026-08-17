from pathlib import Path
from PIL import Image
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]

REAL_DIR = PROJECT_ROOT / "dataset" / "real"
AI_DIR = PROJECT_ROOT / "dataset" / "ai"

OUTPUT_DIR = PROJECT_ROOT / "compressed_images"

IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png", ".webp"]

JPEG_QUALITIES = [98, 97, 95, 92, 90, 88, 85]


def list_images(folder):
    image_paths = []

    for path in folder.iterdir():
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            image_paths.append(path)

    return sorted(image_paths)


def compress_image(input_path, output_path, quality):
    try:
        with Image.open(input_path) as img:
            img = img.convert("RGB")
            output_path.parent.mkdir(parents=True, exist_ok=True)
            img.save(output_path, "JPEG", quality=quality)
    except Exception as e:
        print(f"Failed to compress {input_path.name}: {e}")


def process_folder(input_folder, label):
    image_paths = list_images(input_folder)

    print(f"\nProcessing {label} images...")
    print(f"Found {len(image_paths)} images.")

    for quality in JPEG_QUALITIES:
        print(f"\nJPEG quality = {quality}")

        for image_path in tqdm(image_paths):
            output_folder = OUTPUT_DIR / f"quality_{quality}" / label
            output_filename = image_path.stem + f"_q{quality}.jpg"
            output_path = output_folder / output_filename

            compress_image(image_path, output_path, quality)


def main():
    process_folder(REAL_DIR, "real")
    process_folder(AI_DIR, "ai")

    print("\nJPEG compression completed.")


if __name__ == "__main__":
    main()