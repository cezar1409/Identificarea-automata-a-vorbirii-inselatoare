import json
import os
from typing import Any, List, Tuple
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


CSV_PATH = "/kaggle/input/datasets/shamdiaiso/iaecv-first-preproc/First_Preproc/features_fcnn.csv"
SAVE_JSON_PATH = "/kaggle/working/folds_indices.json"
N_SPLITS = 5
SEED = 45
DEFAULT_META_COLS = ["file", "speaker", "gender", "t_start", "t_stop", "label"]


def gender_code(g: Any) -> int:
    s = str(g).strip().upper()
    return 0 if s == "F" else (1 if s == "M" else 2)

def build_stratification_y(df: pd.DataFrame, label_col: str, gender_col: str) -> np.ndarray:
    y_lab = df[label_col].to_numpy(dtype=np.int64)
    g_num = df[gender_col].map(gender_code).to_numpy(dtype=np.int64)
    return (y_lab * 10 + g_num).astype(np.int64)

def assert_no_speaker_leakage(train_idx: np.ndarray, val_idx: np.ndarray, groups: np.ndarray) -> None:
    inter = set(groups[train_idx]) & set(groups[val_idx])
    if inter:
        raise RuntimeError(f"Speaker leakage train/val: {list(inter)[:15]}...")

def print_fold_statistics(df, y_label, groups, folds, n_splits, gender_col="gender", speaker_col="speaker"):
    print("\n--- STATISTICI 5-FOLD ---")
    for k, (tr, va) in enumerate(folds):
        assert_no_speaker_leakage(tr, va, groups)
        
        df_tr = df.iloc[tr]
        df_va = df.iloc[va]
        
        yy_tr = y_label[tr]
        yy_va = y_label[va]
        
        g_tr = df_tr[gender_col].astype(str).str.strip().str.upper()
        g_va = df_va[gender_col].astype(str).str.strip().str.upper()
        
        print(f"\nFold {k + 1}/{n_splits}:")
        print(f"  TRAIN -> Rostiri: {len(tr):<4} | Truth: {np.sum(yy_tr==0):<3} Lie: {np.sum(yy_tr==1):<3} | Femei: {(g_tr=='F').sum():<3} Barbati: {(g_tr=='M').sum():<3}")
        print(f"  VAL   -> Rostiri: {len(va):<4} | Truth: {np.sum(yy_va==0):<3} Lie: {np.sum(yy_va==1):<3} | Femei: {(g_va=='F').sum():<3} Barbati: {(g_va=='M').sum():<3}")

print(f"Search file: {CSV_PATH}")

if not os.path.isfile(CSV_PATH):
    print("File not found.")
else:
    print("File found.")
    df = pd.read_csv(CSV_PATH)
    
    if 'Unnamed: 1' in df.columns:
        print("Unnamed json -> editare")
        headers = df['Unnamed: 1'].iloc[0].split(',')
        data_reparata = df['Unnamed: 1'].iloc[1:].str.split(',', expand=True)
        data_reparata.columns = headers
        df = data_reparata.reset_index(drop=True)
        df = df.apply(pd.to_numeric, errors='ignore')
        print("Tabel refacut")
    else:
        print("Format normal.")

    missing = [c for c in DEFAULT_META_COLS if c not in df.columns]
    if missing:
        print(f"Lipsesc coloanele {missing}. S-au găsit: {list(df.columns)}")
    else:
        print("Label-uri gasite")
        
        feature_cols = [c for c in df.columns if c not in DEFAULT_META_COLS]
        X = df[feature_cols].to_numpy(dtype=np.float64)
        y_label = df["label"].to_numpy()
        groups = df["speaker"].astype(str).to_numpy()
        y_strat = build_stratification_y(df, "label", "gender")

        print("Stratified Group K-Fold...")
        sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
        folds = list(sgkf.split(X, y_strat, groups=groups))
        
        print_fold_statistics(df, y_label, groups, folds, N_SPLITS)

        print("\nSalvăm rezultatele în JSON...")
        payload = {
            "n_splits": N_SPLITS,
            "random_state": SEED,
            "folds": [
                {"train": tr.astype(int).tolist(), "val": va.astype(int).tolist()}
                for tr, va in folds
            ],
        }
        with open(SAVE_JSON_PATH, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
            