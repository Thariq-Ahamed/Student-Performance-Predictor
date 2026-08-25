import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_curve, auc,
    precision_recall_curve, average_precision_score
)

def load_results(path="models/training_results.pkl"):
    return joblib.load(path)

def plot_confusion_matrix(y_true, y_pred, model_name, save_path=None):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["No Dropout", "Dropout"],
                yticklabels=["No Dropout", "Dropout"])
    plt.title(f"Confusion Matrix — {model_name}")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    plt.close()

def plot_roc_curve(y_true, y_probs, model_name, save_path=None):
    fpr, tpr, _ = roc_curve(y_true, y_probs)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color="darkorange", lw=2, label=f"AUC = {roc_auc:.4f}")
    plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve — {model_name}")
    plt.legend(loc="lower right")
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    plt.close()

def plot_precision_recall(y_true, y_probs, model_name, save_path=None):
    precision, recall, _ = precision_recall_curve(y_true, y_probs)
    ap = average_precision_score(y_true, y_probs)
    plt.figure(figsize=(6, 5))
    plt.plot(recall, precision, color="green", lw=2, label=f"AP = {ap:.4f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"Precision-Recall Curve — {model_name}")
    plt.legend(loc="lower left")
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    plt.close()

def print_summary(results):
    print("\n" + "=" * 60)
    print("MODEL COMPARISON SUMMARY")
    print("=" * 60)
    for name, metrics in results.items():
        print(f"\n{name}:")
        print(f"  F1 Score:  {metrics['f1_score']:.4f}")
        print(f"  AUC-ROC:   {metrics['auc']:.4f}")
        print(f"  Best Params: {metrics['best_params']}")
    print("\n" + "=" * 60)
