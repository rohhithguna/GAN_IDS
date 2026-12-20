import json, os
import numpy as np

DATA_DIR = "data/processed"
ART_DIR = "artifacts"
os.makedirs(ART_DIR, exist_ok=True)


def main():
    X_train = np.load(os.path.join(DATA_DIR, "X_train.npy"))
    y_train = np.load(os.path.join(DATA_DIR, "y_train.npy"))
    X_atk = X_train[y_train == 1]

    X_syn = np.load(os.path.join(DATA_DIR, "synthetic_attacks.npy"))

    # 1. Finite check
    finite_mask = np.isfinite(X_syn).all(axis=1)
    X_fin = X_syn[finite_mask]

    # 2. Check how many features are in range before clipping
    f_min, f_max = X_atk.min(axis=0), X_atk.max(axis=0)
    pad = 0.10 * (f_max - f_min + 1e-6)
    in_range_frac = ((X_fin >= (f_min - pad)) & (X_fin <= (f_max + pad))).mean(axis=1)

    # Accept rows where >= 90% of features are inside the padded training range, then clip
    valid_mask = in_range_frac >= 0.90
    X_valid = np.clip(X_fin[valid_mask], f_min, f_max).astype(np.float32)

    np.save(os.path.join(DATA_DIR, "synthetic_attacks_valid.npy"), X_valid)

    report = {
        "generated": int(len(X_syn)),
        "finite_passed": int(finite_mask.sum()),
        "avg_features_in_range_pct": round(float(in_range_frac.mean() * 100), 2),
        "accepted": int(len(X_valid)),
        "rejected": int(len(X_syn) - len(X_valid)),
        "mean_abs_diff": float(np.abs(X_atk.mean(axis=0) - X_valid.mean(axis=0)).mean()) if len(X_valid) else None,
        "std_abs_diff": float(np.abs(X_atk.std(axis=0) - X_valid.std(axis=0)).mean()) if len(X_valid) else None,
    }
    with open(os.path.join(ART_DIR, "synthetic_validation_report.json"), "w") as f:
        json.dump(report, f, indent=2)

    print("Validation report:", json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
