import json, os
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

DATA_DIR = "data/processed"
ART_DIR = "artifacts"


def compute_metrics(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {
        "count": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "fpr": float(fp / (fp + tn)) if (fp + tn) > 0 else None,
        "fnr": float(fn / (fn + tp)) if (fn + tp) > 0 else None,
        "missed_attacks": int(fn),
        "detected_attacks": int(tp),
        "confusion_matrix": cm.tolist(),
    }


def main():
    y_test = np.load(os.path.join(DATA_DIR, "y_test.npy"))
    real_preds = np.load(os.path.join(ART_DIR, "real_test_preds.npy"))
    summary = {"real_test": compute_metrics(y_test, real_preds)}

    syn_preds_path = os.path.join(ART_DIR, "synthetic_preds.npy")
    if os.path.exists(syn_preds_path):
        syn_preds = np.load(syn_preds_path)
        syn_true = np.ones_like(syn_preds)
        summary["synthetic_attacks"] = compute_metrics(syn_true, syn_preds)

    with open(os.path.join(ART_DIR, "metrics_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
