from pathlib import Path
import json
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "task1_iris"
OUT.mkdir(parents=True, exist_ok=True)

def main():
    iris = load_iris(as_frame=True)
    X, y = iris.data, iris.target
    print("IRIS DATASET")
    print("Rows, columns:", X.shape)
    print(X.head())
    print("\nMissing values:", int(X.isna().sum().sum()))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    model = RandomForestClassifier(
        n_estimators=200, random_state=42, class_weight="balanced"
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    report = classification_report(
        y_test, predictions, target_names=iris.target_names, output_dict=True
    )
    metrics = {
        "dataset": "scikit-learn Iris (UCI Iris dataset)",
        "total_rows": int(len(X)),
        "training_rows": int(len(X_train)),
        "testing_rows": int(len(X_test)),
        "accuracy": float(accuracy),
        "classification_report": report,
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    joblib.dump(model, OUT / "iris_random_forest.joblib")

    cm = confusion_matrix(y_test, predictions)
    plt.figure(figsize=(7, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=iris.target_names, yticklabels=iris.target_names)
    plt.title("Iris Flower Classification – Confusion Matrix")
    plt.xlabel("Predicted species")
    plt.ylabel("Actual species")
    plt.tight_layout()
    plt.savefig(OUT / "confusion_matrix.png", dpi=160)
    plt.close()

    importances = model.feature_importances_
    plt.figure(figsize=(8, 5))
    sns.barplot(x=importances, y=X.columns, color="steelblue")
    plt.title("Importance of Flower Measurements")
    plt.xlabel("Feature importance")
    plt.ylabel("Measurement")
    plt.tight_layout()
    plt.savefig(OUT / "feature_importance.png", dpi=160)
    plt.close()

    print(f"\nAccuracy: {accuracy:.3f}")
    print("\nClassification report:\n",
          classification_report(y_test, predictions, target_names=iris.target_names))
    print("Saved model, metrics and charts to:", OUT)

if __name__ == "__main__":
    main()
