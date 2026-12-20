import json, os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import f1_score

DATA_DIR = "data/processed"
ART_DIR = "artifacts"
os.makedirs(ART_DIR, exist_ok=True)


class LSTMIDS(nn.Module):
    def __init__(self, feat_dim: int, hidden: int = 64, layers: int = 1):
        super().__init__()
        self.lstm = nn.LSTM(feat_dim, hidden, layers, batch_first=True)
        self.fc = nn.Linear(hidden, 1)

    def forward(self, x):
        # x: (batch, seq_len=1, feat_dim)
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :]).squeeze(1)


def predict(model, X_np, device, batch_size=2048):
    model.eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(X_np), batch_size):
            xb = torch.from_numpy(X_np[i:i + batch_size]).unsqueeze(1).to(device)
            probs.append(torch.sigmoid(model(xb)).cpu().numpy())
    return np.concatenate(probs)


def main(epochs=10, batch_size=1024, lr=1e-3):
    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    X_train = np.load(os.path.join(DATA_DIR, "X_train.npy"))
    y_train = np.load(os.path.join(DATA_DIR, "y_train.npy"))
    X_val = np.load(os.path.join(DATA_DIR, "X_val.npy"))
    y_val = np.load(os.path.join(DATA_DIR, "y_val.npy"))
    X_test = np.load(os.path.join(DATA_DIR, "X_test.npy"))
    y_test = np.load(os.path.join(DATA_DIR, "y_test.npy"))

    feat_dim = X_train.shape[1]
    pos_weight = torch.tensor([(y_train == 0).sum() / max((y_train == 1).sum(), 1)], dtype=torch.float32, device=device)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train.astype(np.float32))),
        batch_size=batch_size,
        shuffle=True,
    )

    model = LSTMIDS(feat_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_f1, best_th = -1.0, 0.5
    for ep in range(1, epochs + 1):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.unsqueeze(1).to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()

        val_probs = predict(model, X_val, device)
        val_f1 = f1_score(y_val, (val_probs >= 0.5).astype(int), zero_division=0)
        print(f"Epoch {ep}/{epochs} | Val F1@0.5: {val_f1:.4f}")
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), os.path.join(ART_DIR, "lstm_model.pt"))

    # Load frozen best checkpoint & pick threshold on val
    model.load_state_dict(torch.load(os.path.join(ART_DIR, "lstm_model.pt"), map_location=device))
    val_probs = predict(model, X_val, device)
    for th in np.linspace(0.2, 0.8, 13):
        f1 = f1_score(y_val, (val_probs >= th).astype(int), zero_division=0)
        if f1 >= best_f1:
            best_f1, best_th = f1, float(th)

    with open(os.path.join(ART_DIR, "lstm_config.json"), "w") as f:
        json.dump({"feat_dim": feat_dim, "threshold": best_th}, f, indent=2)

    real_probs = predict(model, X_test, device)
    real_preds = (real_probs >= best_th).astype(int)
    np.save(os.path.join(ART_DIR, "real_test_probs.npy"), real_probs)
    np.save(os.path.join(ART_DIR, "real_test_preds.npy"), real_preds)
    print(f"Frozen LSTM saved | Threshold: {best_th:.2f} | Test F1: {f1_score(y_test, real_preds):.4f}")

    # If synthetic attacks already exist, run frozen evaluation immediately
    synth_path = os.path.join(DATA_DIR, "synthetic_attacks_valid.npy")
    if os.path.exists(synth_path):
        X_syn = np.load(synth_path)
        syn_probs = predict(model, X_syn, device)
        syn_preds = (syn_probs >= best_th).astype(int)
        np.save(os.path.join(ART_DIR, "synthetic_probs.npy"), syn_probs)
        np.save(os.path.join(ART_DIR, "synthetic_preds.npy"), syn_preds)
        print(f"Frozen synthetic eval saved | Detected: {syn_preds.sum()}/{len(syn_preds)}")


if __name__ == "__main__":
    main()
