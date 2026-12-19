# SVM Classification with Synthetic Features

This project demonstrates a supervised classification workflow using a Support Vector Machine (SVM). It generates a two-class numeric dataset, trains a linear SVM, and evaluates predictions on a held-out test split.

The generated values are simulated feature vectors. They are not images, pixel data, or samples from a real cats-and-dogs dataset. The class labels are generic and should not be interpreted as animal recognition.

## What the script does

- Generates a reproducible two-class dataset.
- Splits the data into training and test sets using stratification.
- Scales features and trains a linear SVM.
- Prints test accuracy, a classification report, and a confusion matrix.
- Displays the confusion matrix.

## Requirements

- Python 3.10+
- NumPy
- scikit-learn
- Matplotlib

Install dependencies:

```bash
python -m pip install numpy scikit-learn matplotlib
```

## Run

```bash
python SCT_03.py
```

The reported score measures performance only on the generated synthetic dataset. It is not evidence of image-classification accuracy.
