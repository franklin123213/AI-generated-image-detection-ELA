from pathlib import Path
import re

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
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


def get_base_image_name(image_name):
    """
    Convert:
    real_001_ela_q98.jpg -> real_001
    ai_001_ela_q98.jpg   -> ai_001
    """
    name = Path(image_name).stem
    name = re.sub(r"_ela_q\d+$", "", name)
    return name


def main():
    if not FEATURE_CSV.exists():
        print(f"Feature CSV not found: {FEATURE_CSV}")
        return

    df = pd.read_csv(FEATURE_CSV)
    df["target"] = df["label"].map({"real": 0, "ai": 1})
    df["base_image"] = df["image_name"].apply(get_base_image_name)

    print("Loaded feature table:")
    print(df.head())
    print(f"\nTotal rows: {len(df)}")

    # Create a consistent train/test split based on original image names.
    # This keeps the same images in train/test across all JPEG quality levels.
    base_df = df[["base_image", "label", "target"]].drop_duplicates()

    train_bases, test_bases = train_test_split(
        base_df,
        test_size=0.3,
        random_state=42,
        stratify=base_df["target"]
    )

    train_base_set = set(train_bases["base_image"])
    test_base_set = set(test_bases["base_image"])

    print("\nBase image split:")
    print(f"Training base images: {len(train_base_set)}")
    print(f"Testing base images: {len(test_base_set)}")

    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=1000))
        ]),

        "SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", SVC(kernel="rbf"))
        ]),

        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            random_state=42
        )
    }

    all_results = []

    for quality in JPEG_QUALITIES:
        print("\n" + "=" * 70)
        print(f"JPEG Quality: {quality}")

        quality_df = df[df["quality"] == quality].copy()

        train_df = quality_df[quality_df["base_image"].isin(train_base_set)]
        test_df = quality_df[quality_df["base_image"].isin(test_base_set)]

        X_train = train_df[FEATURE_COLUMNS]
        y_train = train_df["target"]

        X_test = test_df[FEATURE_COLUMNS]
        y_test = test_df["target"]

        print(f"Training rows: {len(X_train)}")
        print(f"Testing rows: {len(X_test)}")

        for model_name, model in models.items():
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred)
            recall = recall_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)
            cm = confusion_matrix(y_test, y_pred)

            print(f"\nModel: {model_name}")
            print(f"Accuracy : {accuracy:.4f}")
            print(f"Precision: {precision:.4f}")
            print(f"Recall   : {recall:.4f}")
            print(f"F1-score : {f1:.4f}")
            print("Confusion matrix:")
            print(cm)

            all_results.append({
                "quality": quality,
                "model": model_name,
                "accuracy": accuracy,
                "precision": precision,
                "recall": recall,
                "f1_score": f1,
                "tn": cm[0, 0],
                "fp": cm[0, 1],
                "fn": cm[1, 0],
                "tp": cm[1, 1],
            })

    results_df = pd.DataFrame(all_results)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    results_path = RESULTS_DIR / "quality_wise_results.csv"
    results_df.to_csv(results_path, index=False)

    print("\n" + "=" * 70)
    print("Quality-wise results saved to:")
    print(results_path)

    print("\nSummary:")
    print(results_df)

    # Plot accuracy comparison
    plt.figure(figsize=(10, 6))

    for model_name in results_df["model"].unique():
        model_df = results_df[results_df["model"] == model_name]
        plt.plot(
            model_df["quality"],
            model_df["accuracy"],
            marker="o",
            label=model_name
        )

    plt.xlabel("JPEG Quality")
    plt.ylabel("Accuracy")
    plt.title("Classification Accuracy under Different JPEG Quality Levels")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    accuracy_fig_path = FIGURE_DIR / "quality_wise_accuracy.png"
    plt.savefig(accuracy_fig_path, dpi=300)
    plt.close()

    # Plot F1-score comparison
    plt.figure(figsize=(10, 6))

    for model_name in results_df["model"].unique():
        model_df = results_df[results_df["model"] == model_name]
        plt.plot(
            model_df["quality"],
            model_df["f1_score"],
            marker="o",
            label=model_name
        )

    plt.xlabel("JPEG Quality")
    plt.ylabel("F1-score")
    plt.title("Classification F1-score under Different JPEG Quality Levels")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    f1_fig_path = FIGURE_DIR / "quality_wise_f1_score.png"
    plt.savefig(f1_fig_path, dpi=300)
    plt.close()

    print("\nFigures saved to:")
    print(accuracy_fig_path)
    print(f1_fig_path)


if __name__ == "__main__":
    main()