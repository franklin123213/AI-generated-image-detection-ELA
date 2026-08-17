from pathlib import Path
import re

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURE_DIR = PROJECT_ROOT / "figures"

FEATURE_CSV = RESULTS_DIR / "ela_features.csv"

FEATURE_COLUMNS = [
    "quality",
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

    This is used to avoid data leakage.
    The same original image appears under different JPEG qualities,
    so all qualities of the same image should stay either in train or test.
    """
    name = Path(image_name).stem
    name = re.sub(r"_ela_q\d+$", "", name)
    return name


def plot_confusion_matrix(cm, model_name, output_path):
    fig, ax = plt.subplots(figsize=(5, 4))

    im = ax.imshow(cm)

    ax.set_title(f"Confusion Matrix - {model_name}")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["real", "ai"])
    ax.set_yticklabels(["real", "ai"])

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")

    fig.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def main():
    if not FEATURE_CSV.exists():
        print(f"Feature CSV not found: {FEATURE_CSV}")
        return

    df = pd.read_csv(FEATURE_CSV)

    print("Loaded feature table:")
    print(df.head())
    print(f"\nTotal rows: {len(df)}")

    # Encode labels: real = 0, ai = 1
    df["target"] = df["label"].map({"real": 0, "ai": 1})

    # Group by original image name to avoid data leakage
    df["base_image"] = df["image_name"].apply(get_base_image_name)

    X = df[FEATURE_COLUMNS]
    y = df["target"]
    groups = df["base_image"]

    # Group-aware train/test split
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.3,
        random_state=42
    )

    train_idx, test_idx = next(splitter.split(X, y, groups=groups))

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]
    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    print("\nTrain/test split:")
    print(f"Training rows: {len(X_train)}")
    print(f"Testing rows: {len(X_test)}")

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

    results = []

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    for model_name, model in models.items():
        print("\n" + "=" * 60)
        print(f"Training model: {model_name}")

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)

        cm = confusion_matrix(y_test, y_pred)

        print(f"Accuracy : {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall   : {recall:.4f}")
        print(f"F1-score : {f1:.4f}")

        print("\nConfusion matrix:")
        print(cm)

        print("\nClassification report:")
        print(classification_report(
            y_test,
            y_pred,
            target_names=["real", "ai"]
        ))

        results.append({
            "model": model_name,
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
        })

        safe_model_name = model_name.lower().replace(" ", "_")
        cm_path = FIGURE_DIR / f"confusion_matrix_{safe_model_name}.png"
        plot_confusion_matrix(cm, model_name, cm_path)

    results_df = pd.DataFrame(results)
    results_path = RESULTS_DIR / "classification_results.csv"
    results_df.to_csv(results_path, index=False)

    print("\n" + "=" * 60)
    print("Classification results saved to:")
    print(results_path)

    print("\nSummary:")
    print(results_df)


if __name__ == "__main__":
    main()