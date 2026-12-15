"""Metrics, the threshold rule and timing helpers used by every model."""
import time

import numpy as np
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_recall_curve, roc_auc_score)


def pr_auc(y, scores):
    return float(average_precision_score(y, scores))


def threshold_max_f1(y_val, s_val):
    """Threshold rule: the score cut that gives the highest F1 on the VALIDATION set."""
    p, r, t = precision_recall_curve(y_val, s_val)
    f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-12, None)
    i = int(np.argmax(f1))
    return float(t[i]), float(f1[i])


def metrics_at(y, scores, thr):
    """All reported metrics for one model at a fixed threshold."""
    y = np.asarray(y).astype(int)
    pred = (scores >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "PR-AUC": pr_auc(y, scores),
        "ROC-AUC": float(roc_auc_score(y, scores)),
        "F1": f1,
        "Precision": precision,
        "Recall": recall,
        "FPR": fp / (fp + tn),
        "Accuracy": (tp + tn) / len(y),
        "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
        "threshold": float(thr),
    }


def time_per_10k(predict, X, repeats=5, n=10_000):
    """Median wall time (ms) to score n flows, after one warm-up call."""
    Xs = X[:n]
    predict(Xs)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        predict(Xs)
        times.append(time.perf_counter() - t0)
    return 1000 * float(np.median(times))
