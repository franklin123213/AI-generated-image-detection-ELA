from pathlib import Path
from PIL import Image
from tqdm import tqdm
import shutil

# Project root
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Kaggle dataset root
SOURCE_ROOT = PROJECT_ROOT / "dataset" / "512" / "archive"

# Source folders
AI_SOURCE = SOURCE_ROOT / "Ai_generated_dataset"
REAL_SOURCE = SOURCE_ROOT / "real_dataset"

# Output folders used by our project
OUTPUT_REAL = PROJECT_ROOT / "dataset" / "real"
OUTPUT_AI = PROJECT_ROOT / "dataset" / "ai"

# Supported image formats
IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png", ".webp"]

# How many images to copy from each class
MAX_IMAGES_PER_CLASS = 200


def list_images_recursive(folder):
    image_paths = []
    for path in folder.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            image_paths.append(path)
    return sorted(image_paths)


def clear_folder(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for item in folder.iterdir():
        if item.is_file():
            item.unlink()


def copy_and_rename_images(source_images, output_folder, prefix, max_images):
    selected_images = source_images[:max_images]

    for idx, image_path in enumerate(tqdm(selected_images, desc=f"Copying {prefix} images"), start=1):
        output_path = output_folder / f"{prefix}_{idx:03d}.jpg"

        try:
            with Image.open(image_path) as img:
                img = img.convert("RGB")
                img.save(output_path, "JPEG", quality=95)
        except Exception as e:
            print(f"Failed to process {image_path}: {e}")


def main():
    print("Source root:", SOURCE_ROOT)
    print("AI source:", AI_SOURCE)
    print("Real source:", REAL_SOURCE)

    if not AI_SOURCE.exists():
        print("AI source folder does not exist.")
        return

    if not REAL_SOURCE.exists():
        print("Real source folder does not exist.")
        return

    ai_images = list_images_recursive(AI_SOURCE)
    real_images = list_images_recursive(REAL_SOURCE)

    print(f"\nFound AI images: {len(ai_images)}")
    print(f"Found real images: {len(real_images)}")

    clear_folder(OUTPUT_AI)
    clear_folder(OUTPUT_REAL)

    copy_and_rename_images(ai_images, OUTPUT_AI, "ai", MAX_IMAGES_PER_CLASS)
    copy_and_rename_images(real_images, OUTPUT_REAL, "real", MAX_IMAGES_PER_CLASS)

    print("\nDataset preparation completed.")
    print(f"Saved AI images to: {OUTPUT_AI}")
    print(f"Saved real images to: {OUTPUT_REAL}")


if __name__ == "__main__":
    main()