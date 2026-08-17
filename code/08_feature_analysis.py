from pathlib import Path
import re

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = PROJECT_ROOT / "results"
FIGURE_DIR = PROJECT_ROOT / "figures"

FEATURE_CSV = RESULTS_DIR / "ela_features.csv"

JPEG_QUALITIES = [98, 97, 95, 92, 90, 88, 85]

FEATURE_COLUMNS = [
    "mean",
    "std",
    "min",
    "max",
    "median",
    "p90",
    "p95",
    "p99",
    "entropy",
    "bright_ratio_30",
    "bright_ratio_50",
    "bright_ratio_80",
    "edge_intensity",
]

KEY_FEATURES = [
    "mean",
    "std",
    "entropy",
    "bright_ratio_30",
    "bright_ratio_50",
    "edge_intensity",
]

BEST_QUALITY = 88


def get_base_image_name(image_name):
    """
    Convert:
    real_001_ela_q98.jpg -> real_001
    ai_001_ela_q98.jpg   -> ai_001
    """
    name = Path(image_name).stem
    name = re.sub(r"_ela_q\d+$", "", name)
    return name


def plot_feature_trend(df, feature):
    """
    Plot mean feature value across JPEG quality levels for real and AI images.
    """
    summary = (
        df.groupby(["quality", "label"])[feature]
        .mean()
        .reset_index()
    )

    plt.figure(figsize=(8, 5))

    for label in ["real", "ai"]:
        label_df = summary[summary["label"] == label]
        plt.plot(
            label_df["quality"],
            label_df[feature],
            marker="o",
            label=label
        )

    plt.xlabel("JPEG Quality")
    plt.ylabel(feature)
    plt.title(f"{feature} across JPEG quality levels")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    output_path = FIGURE_DIR / f"feature_trend_{feature}.png"
    plt.savefig(output_path, dpi=300)
    plt.close()

    print(f"Saved feature trend figure: {output_path}")


def plot_feature_boxplot(df, feature, quality):
    """
    Plot real vs AI feature distribution at one JPEG quality level.
    """
    quality_df = df[df["quality"] == quality]

    real_values = quality_df[quality_df["label"] == "real"][feature]
    ai_values = quality_df[quality_df["label"] == "ai"][feature]

    plt.figure(figsize=(6, 5))

    # Newer Matplotlib uses tick_labels instead of labels
    plt.boxplot(
        [real_values, ai_values],
        tick_labels=["real", "ai"]
    )

    plt.xlabel("Class")
    plt.ylabel(feature)
    plt.title(f"{feature} distribution at JPEG Q{quality}")
    plt.grid(True)
    plt.tight_layout()

    output_path = FIGURE_DIR / f"boxplot_{feature}_q{quality}.png"
    plt.savefig(output_path, dpi=300)
    plt.close()

    print(f"Saved boxplot figure: {output_path}")


def run_feature_importance(df, quality):
    """
    Train a Random Forest classifier at one selected JPEG quality
    and extract feature importance values.
    """
    quality_df = df[df["quality"] == quality].copy()

    quality_df["target"] = quality_df["label"].map({"real": 0, "ai": 1})
    quality_df["base_image"] = quality_df["image_name"].apply(get_base_image_name)

    base_df = quality_df[["base_image", "target"]].drop_duplicates()

    train_bases, test_bases = train_test_split(
        base_df,
        test_size=0.3,
        random_state=42,
        stratify=base_df["target"]
    )

    train_base_set = set(train_bases["base_image"])
    test_base_set = set(test_bases["base_image"])

    train_df = quality_df[quality_df["base_image"].isin(train_base_set)]
    test_df = quality_df[quality_df["base_image"].isin(test_base_set)]

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df["target"]

    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df["target"]

    model = RandomForestClassifier(
        n_estimators=300,
        random_state=42
    )

    model.fit(X_train, y_train)

    accuracy = model.score(X_test, y_test)

    importance_df = pd.DataFrame({
        "feature": FEATURE_COLUMNS,
        "importance": model.feature_importances_
    }).sort_values("importance", ascending=False)

    output_csv = RESULTS_DIR / f"feature_importance_q{quality}.csv"
    importance_df.to_csv(output_csv, index=False)

    print("\nRandom Forest feature importance")
    print(f"JPEG Quality: {quality}")
    print(f"Test accuracy: {accuracy:.4f}")
    print(importance_df)
    print(f"Saved feature importance CSV: {output_csv}")

    plt.figure(figsize=(8, 6))
    plt.barh(
        importance_df["feature"],
        importance_df["importance"]
    )
    plt.xlabel("Feature importance")
    plt.ylabel("Feature")
    plt.title(f"Random Forest feature importance at JPEG Q{quality}")
    plt.gca().invert_yaxis()
    plt.tight_layout()

    output_fig = FIGURE_DIR / f"feature_importance_q{quality}.png"
    plt.savefig(output_fig, dpi=300)
    plt.close()

    print(f"Saved feature importance figure: {output_fig}")


def main():
    if not FEATURE_CSV.exists():
        print(f"Feature CSV not found: {FEATURE_CSV}")
        return

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(FEATURE_CSV)

    print("Loaded feature table:")
    print(df.head())
    print(f"\nTotal rows: {len(df)}")

    # 1. Save summary table grouped by label and JPEG quality
    summary = df.groupby(["label", "quality"])[KEY_FEATURES].mean().reset_index()
    summary_path = RESULTS_DIR / "feature_summary_by_quality.csv"
    summary.to_csv(summary_path, index=False)

    print("\nFeature summary by label and quality:")
    print(summary)
    print(f"\nSaved summary table to: {summary_path}")

    # 2. Plot feature trend across JPEG qualities
    for feature in KEY_FEATURES:
        plot_feature_trend(df, feature)

    # 3. Plot real vs AI boxplots at the best quality level
    for feature in KEY_FEATURES:
        plot_feature_boxplot(df, feature, BEST_QUALITY)

    # 4. Random Forest feature importance at the best quality level
    run_feature_importance(df, BEST_QUALITY)

    print("\nFeature analysis completed.")


if __name__ == "__main__":
    main()