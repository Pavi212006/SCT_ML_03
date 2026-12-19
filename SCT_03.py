"""Synthetic two-class SVM exercise using generated feature vectors.

The feature vectors are simulated numeric data, not pixels from real images.
This script demonstrates classification workflow only.
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def main():
    features, labels = make_classification(
        n_samples=500,
        n_features=20,
        n_informative=8,
        n_redundant=4,
        n_classes=2,
        class_sep=1.2,
        random_state=88,
    )
    X_train, X_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.2, random_state=42, stratify=labels
    )

    model = make_pipeline(StandardScaler(), SVC(kernel="linear", C=1.0))
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    print("Synthetic two-class SVM demonstration")
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    print(f"Test accuracy: {accuracy:.3f}")
    print("\nClassification report:")
    print(classification_report(y_test, predictions, target_names=["Class 0", "Class 1"]))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, predictions))

    ConfusionMatrixDisplay.from_predictions(
        y_test, predictions, display_labels=["Class 0", "Class 1"]
    )
    plt.title("SVM on generated feature data")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
