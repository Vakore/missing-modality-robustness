"""
Standard CMU-MOSEI sentiment metrics, so results can be compared against the
published literature rather than only reported as MAE.

Metrics:
  mae   mean absolute error (lower is better)
  corr  Pearson correlation between predicted and true sentiment (higher better)
  acc2  binary accuracy, non-negative convention: sentiment >= 0 counts as
        positive. This is the common "Acc-2" reported by recent MOSEI papers.
  f1    weighted F1 for that same binary split
  acc7  seven-class accuracy: predictions and labels rounded to the nearest
        integer in [-3, 3], then compared for exact match. This is "Acc-7".
"""
import numpy as np
from sklearn.metrics import accuracy_score, f1_score


def _to7(x):
    return np.clip(np.round(x), -3, 3).astype(int)


def compute_metrics(preds, labels):
    preds = np.asarray(preds, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)

    mae = float(np.mean(np.abs(preds - labels)))

    if np.std(preds) > 1e-8 and np.std(labels) > 1e-8:
        corr = float(np.corrcoef(preds, labels)[0, 1])
    else:
        corr = 0.0

    bin_preds = preds >= 0
    bin_labels = labels >= 0
    acc2 = float(accuracy_score(bin_labels, bin_preds))
    f1 = float(f1_score(bin_labels, bin_preds, average="weighted", zero_division=0))

    acc7 = float(accuracy_score(_to7(labels), _to7(preds)))

    return {"mae": mae, "corr": corr, "acc2": acc2, "f1": f1, "acc7": acc7}
