from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_DIR = PROJECT_ROOT / "dataset"
ELA_DIR = PROJECT_ROOT / "ela_images"
FIGURE_DIR = PROJECT_ROOT / "figures"

# Updated JPEG quality levels based on supervisor's advice
JPEG_QUALITIES = [98, 97, 95, 92, 90, 88, 85]


def load_image(path):
    return Image.open(path).convert("RGB")


def main():
    # Select one real image and one AI-generated image for visual comparison
    real_original = DATASET_DIR / "real" / "real_001.jpg"
    ai_original = DATASET_DIR / "ai" / "ai_001.jpg"

    # Number of columns = original image + number of ELA quality levels
    num_cols = len(JPEG_QUALITIES) + 1

    fig, axes = plt.subplots(2, num_cols, figsize=(4 * num_cols, 6))

    # Show original real image
    axes[0, 0].imshow(load_image(real_original))
    axes[0, 0].set_title("Real Original")
    axes[0, 0].axis("off")

    # Show original AI image
    axes[1, 0].imshow(load_image(ai_original))
    axes[1, 0].set_title("AI Original")
    axes[1, 0].axis("off")

    # Show ELA images under different JPEG quality levels
    for idx, quality in enumerate(JPEG_QUALITIES, start=1):
        real_ela = ELA_DIR / f"quality_{quality}" / "real" / f"real_001_ela_q{quality}.jpg"
        ai_ela = ELA_DIR / f"quality_{quality}" / "ai" / f"ai_001_ela_q{quality}.jpg"

        if real_ela.exists():
            axes[0, idx].imshow(load_image(real_ela))
            axes[0, idx].set_title(f"Real ELA Q{quality}")
        else:
            axes[0, idx].text(0.5, 0.5, "Missing", ha="center", va="center")
            axes[0, idx].set_title(f"Real ELA Q{quality}")

        axes[0, idx].axis("off")

        if ai_ela.exists():
            axes[1, idx].imshow(load_image(ai_ela))
            axes[1, idx].set_title(f"AI ELA Q{quality}")
        else:
            axes[1, idx].text(0.5, 0.5, "Missing", ha="center", va="center")
            axes[1, idx].set_title(f"AI ELA Q{quality}")

        axes[1, idx].axis("off")

    plt.tight_layout()

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    output_path = FIGURE_DIR / "ela_comparison_real_vs_ai_high_quality.png"

    plt.savefig(output_path, dpi=300)
    plt.show()

    print(f"ELA comparison figure saved to: {output_path}")


if __name__ == "__main__":
    main()