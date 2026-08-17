from pathlib import Path
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]

REAL_DIR = PROJECT_ROOT / "dataset" / "real"
AI_DIR = PROJECT_ROOT / "dataset" / "ai"

IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png", ".webp"]


def list_images(folder):
    image_paths = []

    for path in folder.iterdir():
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            image_paths.append(path)

    return sorted(image_paths)


def check_images(image_paths, label):
    print(f"\nChecking {label} images...")
    print(f"Found {len(image_paths)} images.")

    for path in image_paths:
        try:
            with Image.open(path) as img:
                print(f"{path.name} | size={img.size} | mode={img.mode}")
        except Exception as e:
            print(f"Failed to open {path.name}: {e}")


def main():
    real_images = list_images(REAL_DIR)
    ai_images = list_images(AI_DIR)

    check_images(real_images, "real")
    check_images(ai_images, "AI")

    print("\nImage loading test completed.")


if __name__ == "__main__":
    main()