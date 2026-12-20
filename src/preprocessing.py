import glob
import json
import os
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

RAW_DIR = "data/raw"
OUT_DIR = "data/processed"
os.makedirs(OUT_DIR, exist_ok=True)


def main():
  files = sorted(glob.glob(os.path.join(RAW_DIR, "*.csv")))
  if not files:
    raise FileNotFoundError(
        f"Put CICIDS2017 CSV files inside {RAW_DIR}/ first."
    )

  dfs = [pd.read_csv(f, low_memory=False) for f in files]
  df = pd.concat(dfs, ignore_index=True)

  df.columns = df.columns.str.strip()
  if "Label" not in df.columns:
    raise ValueError("Expected a 'Label' column in CICIDS2017 CSVs.")

  y = (df["Label"].astype(str).str.strip().str.upper() != "BENIGN").astype(
      np.int64
  )
  X = df.drop(columns=["Label"])

  X = X.apply(pd.to_numeric, errors="coerce")
  X.replace([np.inf, -np.inf], np.nan, inplace=True)
  valid_mask = ~X.isna().any(axis=1)
  X, y = X.loc[valid_mask], y.loc[valid_mask]

  combined = X.copy()
  combined["__y__"] = y.values
  combined.drop_duplicates(inplace=True)
  y = combined.pop("__y__").values
  X = combined

  nunique = X.nunique()
  keep_cols = nunique[nunique > 1].index.tolist()
  X = X[keep_cols]

  X_train, X_tmp, y_train, y_tmp = train_test_split(
      X.values, y, test_size=0.30, random_state=42, stratify=y
  )
  X_val, X_test, y_val, y_test = train_test_split(
      X_tmp, y_tmp, test_size=0.50, random_state=42, stratify=y_tmp
  )

  scaler = StandardScaler()
  X_train = scaler.fit_transform(X_train).astype(np.float32)
  X_val = scaler.transform(X_val).astype(np.float32)
  X_test = scaler.transform(X_test).astype(np.float32)

  for name, arr in [
      ("X_train", X_train),
      ("y_train", y_train),
      ("X_val", X_val),
      ("y_val", y_val),
      ("X_test", X_test),
      ("y_test", y_test),
  ]:
    np.save(os.path.join(OUT_DIR, f"{name}.npy"), arr)

  with open(os.path.join(OUT_DIR, "scaler.pkl"), "wb") as f:
    pickle.dump(scaler, f)
  with open(os.path.join(OUT_DIR, "selected_features.json"), "w") as f:
    json.dump(keep_cols, f, indent=2)

  print(
      f"Done! Features: {len(keep_cols)} | Train: {X_train.shape} | Val:"
      f" {X_val.shape} | Test: {X_test.shape}"
  )


if __name__ == "__main__":
  main()
