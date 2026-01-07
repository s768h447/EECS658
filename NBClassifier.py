# EECS 658 Assignment 1
# Program: NBClassifier
# Author: Sam Harrison
# Date: 2025-08-28
# Description: Naive Bayes classifier with 2-fold CV on iris dataset
# Inputs: Iris dataset (150 samples)
# Output: Accuracy, confusion matrix, precision, recall, F1 scores
# Sources: ChatGPT (assisted with code structure)

from sklearn.datasets import load_iris
from sklearn.model_selection import KFold
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import numpy as np

# Load dataset
iris = load_iris()
X, y = iris.data, iris.target

# 2-fold CV setup
kf = KFold(n_splits=2, shuffle=True, random_state=42)
gnb = GaussianNB()

y_true, y_pred = [], []

# Train and test with both folds
for train_idx, test_idx in kf.split(X):
    gnb.fit(X[train_idx], y[train_idx])
    preds = gnb.predict(X[test_idx])
    y_true.extend(y[test_idx])
    y_pred.extend(preds)

# Convert lists to arrays
y_true, y_pred = np.array(y_true), np.array(y_pred)

# Outputs
print("Accuracy:", accuracy_score(y_true, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_true, y_pred))
print("\nPrecision, Recall, F1:\n", classification_report(y_true, y_pred, target_names=iris.target_names))
