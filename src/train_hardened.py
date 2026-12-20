import json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"
ART_DIR = ROOT / "artifacts"
ART_DIR.mkdir(parents=True, exist_ok=True)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class LSTMIDS(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 64, num_layers: int = 1, dropout: float = 0.0):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        x = x.unsqueeze(1)
        out, _ = self.lstm(x)
        logits = self.fc(out[:, -1, :])
        return logits.squeeze(-1)


def compute_metrics(y_true, y_pred, is_attack_only=False):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]
    fpr = None if is_attack_only or (fp + tn) == 0 else float(fp / (fp + tn))
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0
    return {
        "count": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "fpr": fpr,
        "fnr": fnr,
        "detected_attacks": tp,
        "missed_attacks": fn,
        "confusion_matrix": cm.tolist(),
    }


@torch.no_grad()
def predict(model, X_np, device, batch_size=2048):
    model.eval()
    probs = []
    for i in range(0, len(X_np), batch_size):
        xb = torch.tensor(X_np[i : i + batch_size], dtype=torch.float32, device=device)
        p = torch.sigmoid(model(xb)).cpu().numpy()
        probs.append(p)
    probs = np.concatenate(probs)
    return (probs >= 0.5).astype(np.int64), probs


def load_baseline_config():
    cfg_path = ART_DIR / "lstm_config.json"
    if cfg_path.exists():
        with open(cfg_path) as f:
            cfg = json.load(f)
        return (
            cfg.get("hidden_dim", 64),
            cfg.get("num_layers", 1),
            cfg.get("dropout", 0.0),
            cfg.get("epochs", 5),
            cfg.get("lr", 1e-3),
        )
    return 64, 1, 0.0, 5, 1e-3


def main():
    device = get_device()
    print(f"Using device: {device}")

    X_train = np.load(DATA_DIR / "X_train.npy").astype(np.float32)
    y_train = np.load(DATA_DIR / "y_train.npy").astype(np.float32)
    X_test = np.load(DATA_DIR / "X_test.npy").astype(np.float32)
    y_test = np.load(DATA_DIR / "y_test.npy").astype(np.int64)

    synth_path = DATA_DIR / "synthetic_attacks_valid.npy"
    if not synth_path.exists():
        raise FileNotFoundError(f"Missing {synth_path}. Run src/validate_synthetic.py first.")
    synth_all = np.load(synth_path).astype(np.float32)

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(synth_all))
    mid = len(synth_all) // 2
    synth_aug = synth_all[perm[:mid]]
    synth_unseen = synth_all[perm[mid:]]
    y_synth_unseen = np.ones(len(synth_unseen), dtype=np.int64)

    np.save(ART_DIR / "unseen_synthetic_test.npy", synth_unseen)
    print(f"Synthetic split -> augment train: {len(synth_aug):,}, unseen test: {len(synth_unseen):,}")

    X_aug = np.vstack([X_train, synth_aug])
    y_aug = np.concatenate([y_train, np.ones(len(synth_aug), dtype=np.float32)])

    input_dim = X_train.shape[1]
    hidden_dim, num_layers, dropout, epochs, lr = load_baseline_config()

    hardened = LSTMIDS(input_dim, hidden_dim=hidden_dim, num_layers=num_layers, dropout=dropout).to(device)
    optimizer = torch.optim.Adam(hardened.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()

    dataset = TensorDataset(torch.from_numpy(X_aug), torch.from_numpy(y_aug))
    loader = DataLoader(dataset, batch_size=1024, shuffle=True)

    print(f"Training Hardened LSTM for {epochs} epochs on {len(X_aug):,} rows...")
    for ep in range(1, epochs + 1):
        hardened.train()
        total_loss = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(hardened(xb), yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(xb)
        print(f"  Epoch {ep}/{epochs} | Loss: {total_loss / len(X_aug):.4f}")

    torch.save(hardened.state_dict(), ART_DIR / "lstm_hardened.pt")
    print("Saved artifacts/lstm_hardened.pt")

    h_real_pred, _ = predict(hardened, X_test, device)
    h_synth_pred, _ = predict(hardened, synth_unseen, device)

    results = {
        "split_info": {
            "real_train_rows": int(len(X_train)),
            "synth_aug_rows": int(len(synth_aug)),
            "synth_unseen_test_rows": int(len(synth_unseen)),
            "real_test_rows": int(len(X_test)),
        },
        "hardened": {
            "real_test": compute_metrics(y_test, h_real_pred, is_attack_only=False),
            "unseen_synthetic": compute_metrics(y_synth_unseen, h_synth_pred, is_attack_only=True),
        },
    }

    base_path = ART_DIR / "lstm_model.pt"
    if base_path.exists():
        baseline = LSTMIDS(input_dim, hidden_dim=hidden_dim, num_layers=num_layers, dropout=dropout).to(device)
        baseline.load_state_dict(torch.load(base_path, map_location=device))
        b_real_pred, _ = predict(baseline, X_test, device)
        b_synth_pred, _ = predict(baseline, synth_unseen, device)
        results["baseline"] = {
            "real_test": compute_metrics(y_test, b_real_pred, is_attack_only=False),
            "unseen_synthetic": compute_metrics(y_synth_unseen, b_synth_pred, is_attack_only=True),
        }

    out_path = ART_DIR / "hardened_metrics.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {out_path}")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
