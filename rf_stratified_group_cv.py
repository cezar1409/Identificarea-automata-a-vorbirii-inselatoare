from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

# ==========================================
# 1. PATHS 
# ==========================================
if os.path.exists('/kaggle/working'):
    BASE_DIR = '/kaggle/working'
    # Modificat pentru features_rf.csv
    CSV_PATH = '/kaggle/input/datasets/shamdiaiso/iaecv-first-preproc/First_Preproc/features_rf.csv'
    if not os.path.exists(CSV_PATH):
        CSV_PATH = '/kaggle/input/datasets/shamdiaiso/iaecv-first-preproc/features_rf.csv'
    
    FOLDS_JSON_PATH = '/kaggle/working/folds_indices.json'
else:
    BASE_DIR = '.'
    CSV_PATH = 'features_rf.csv'
    FOLDS_JSON_PATH = 'fold_indices.json'

RESULTS_CSV = os.path.join(BASE_DIR, '20_rf_models_results.csv')

DEFAULT_META_COLS = [
    "file",
    "speaker",
    "gender",
    "t_start",
    "t_stop",
    "label"
]

# ==========================================
# 2. UTILS
# ==========================================
def gender_code(g: Any) -> int:
    s = str(g).strip().upper()
    if s == "F": return 0
    if s == "M": return 1
    return 2

def build_stratification_y(df: pd.DataFrame, label_col: str, gender_col: str) -> np.ndarray:
    y_lab = df[label_col].to_numpy()
    g_num = df[gender_col].map(gender_code).to_numpy()
    return (y_lab.astype(np.int64) * 10 + g_num.astype(np.int64)).astype(np.int64)

def assert_no_group_leakage(train_idx: np.ndarray, val_idx: np.ndarray, groups: np.ndarray) -> None:
    g_tr = set(groups[train_idx])
    g_va = set(groups[val_idx])
    inter = g_tr & g_va
    if inter:
        raise RuntimeError(f"Leakage de vorbitor intre train si val: {sorted(inter)[:10]}...")

def print_fold_statistics(df, Y, folds_list):
    print("\n--- STATISTICI FOLDURI ÎNCĂRCATE ---")
    for fold_idx, (idx_train, idx_val) in enumerate(folds_list):
        df_tr = df.iloc[idx_train]
        df_va = df.iloc[idx_val]
        y_tr = Y[idx_train]
        y_va = Y[idx_val]
        
        g_tr = df_tr["gender"].astype(str).str.strip().str.upper()
        g_va = df_va["gender"].astype(str).str.strip().str.upper()

        print(f"\nFold {fold_idx+1}/{len(folds_list)}:")
        print(
            f"  TRAIN -> "
            f"Rostiri: {len(idx_train):<4} | "
            f"Truth: {np.sum(y_tr==0):<3} "
            f"Lie: {np.sum(y_tr==1):<3} | "
            f"Femei: {(g_tr=='F').sum():<3} "
            f"Barbati: {(g_tr=='M').sum():<3}"
        )
        print(
            f"  VAL   -> "
            f"Rostiri: {len(idx_val):<4} | "
            f"Truth: {np.sum(y_va==0):<3} "
            f"Lie: {np.sum(y_va==1):<3} | "
            f"Femei: {(g_va=='F').sum():<3} "
            f"Barbati: {(g_va=='M').sum():<3}"
        )

# ==========================================
# 3. RF CONFIGS & TRAINING LOGIC
# ==========================================
@dataclass(frozen=True)
class RFConfig:
    name: str
    params: Dict[str, Any]

def get_twenty_rf_configs() -> List[RFConfig]:
    return [
        RFConfig("RF01", dict(n_estimators=100, max_depth=None, criterion="gini")),
        RFConfig("RF02", dict(n_estimators=200, max_depth=None, criterion="entropy")),
        RFConfig("RF03", dict(n_estimators=50, max_depth=10, criterion="gini")),
        RFConfig("RF04", dict(n_estimators=100, max_depth=20, criterion="gini")),
        RFConfig("RF05", dict(n_estimators=200, max_depth=30, criterion="entropy")),
        RFConfig("RF06", dict(n_estimators=300, max_depth=None, criterion="gini", min_samples_split=5)),
        RFConfig("RF07", dict(n_estimators=150, max_depth=15, criterion="entropy", min_samples_leaf=2)),
        RFConfig("RF08", dict(n_estimators=250, max_depth=None, criterion="gini", max_features="log2")),
        RFConfig("RF09", dict(n_estimators=180, max_depth=25, criterion="entropy", max_features=None)),
        RFConfig("RF10", dict(n_estimators=400, max_depth=20, criterion="gini", min_samples_split=10)),
        RFConfig("RF11", dict(n_estimators=80, max_depth=8, criterion="gini")),
        RFConfig("RF12", dict(n_estimators=500, max_depth=None, criterion="entropy", max_samples=0.7)),
        RFConfig("RF13", dict(n_estimators=220, max_depth=12, criterion="gini", min_samples_leaf=4)),
        RFConfig("RF14", dict(n_estimators=120, max_depth=None, criterion="entropy", min_samples_split=20)),
        RFConfig("RF15", dict(n_estimators=160, max_depth=18, criterion="gini", max_features=0.5)),
        RFConfig("RF16", dict(n_estimators=280, max_depth=40, criterion="entropy")),
        RFConfig("RF17", dict(n_estimators=120, max_depth=14, criterion="gini", class_weight="balanced")),
        RFConfig("RF18", dict(n_estimators=350, max_depth=None, criterion="entropy", bootstrap=False)),
        RFConfig("RF19", dict(n_estimators=60, max_depth=6, criterion="gini", min_samples_leaf=2)),
        RFConfig(
            "RF20",
            dict(
                n_estimators=320,
                max_depth=None,
                criterion="gini",
                min_samples_leaf=8,
                min_samples_split=15,
                max_features="sqrt",
            ),
        ),
    ]

def run_cv_one_config(X, y, groups, folds, cfg, random_state=42):
    acc_tr_list, acc_va_list = [], [] 
    ua_tr_list, ua_va_list = [], []   

    for idx_train, idx_val in folds:
        assert_no_group_leakage(idx_train, idx_val, groups)

        X_tr, X_va = X[idx_train], X[idx_val]
        y_tr, y_va = y[idx_train], y[idx_val]

        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_tr)
        X_va = scaler.transform(X_va)

        clf = RandomForestClassifier(random_state=random_state, n_jobs=-1, **cfg.params)
        clf.fit(X_tr, y_tr)

        pred_tr = clf.predict(X_tr)
        pred_va = clf.predict(X_va)

        acc_tr_list.append(accuracy_score(y_tr, pred_tr))
        acc_va_list.append(accuracy_score(y_va, pred_va))
        ua_tr_list.append(recall_score(y_tr, pred_tr, average='macro', zero_division=0))
        ua_va_list.append(recall_score(y_va, pred_va, average='macro', zero_division=0))

    return {
        "acc_train_mean": float(np.mean(acc_tr_list)),
        "acc_train_std": float(np.std(acc_tr_list)),
        "acc_val_mean": float(np.mean(acc_va_list)),
        "acc_val_std": float(np.std(acc_va_list)),
        "ua_train_mean": float(np.mean(ua_tr_list)),
        "ua_train_std": float(np.std(ua_tr_list)),
        "ua_val_mean": float(np.mean(ua_va_list)),
        "ua_val_std": float(np.std(ua_va_list)),
    }

# ==========================================
# 4. MAIN EXECUTION
# ==========================================
def main():

    global FOLDS_JSON_PATH
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(f"Fisier inexistent: {CSV_PATH}")

    print("Încărcare date...")
    df = pd.read_csv(CSV_PATH)

    if 'Unnamed: 1' in df.columns:
        headers = df['Unnamed: 1'].iloc[0].split(',')
        df_rep = df['Unnamed: 1'].iloc[1:].str.split(',', expand=True)
        df_rep.columns = headers
        df = df_rep.reset_index(drop=True).apply(pd.to_numeric, errors='ignore')

    feature_cols = [c for c in df.columns if c not in DEFAULT_META_COLS]
    
    X = df[feature_cols].to_numpy(dtype=np.float32)
    Y = df["label"].to_numpy(dtype=np.int32)
    groups = df["speaker"].astype(str).to_numpy()
    
    print(f"Instanțe: {X.shape[0]} | Trăsături: {X.shape[1]} | Vorbitori unici: {len(np.unique(groups))}")

    # ==============================================
    # ÎNCĂRCARE FOLD-URI DIN JSON
    # ==============================================
    if not os.path.exists(FOLDS_JSON_PATH):

        fallback_path = '/kaggle/working/folds_indices.json'
        if os.path.exists(fallback_path):
            FOLDS_JSON_PATH = fallback_path
        else:
            raise FileNotFoundError(f"Fisierul de fold-uri nu a fost gasit la calea: {FOLDS_JSON_PATH}")

    print(f"\nÎncărcare indici fold-uri din: {FOLDS_JSON_PATH}")
    with open(FOLDS_JSON_PATH, "r", encoding="utf-8") as f:
        folds_data = json.load(f)

    folds = []
    for fld in folds_data["folds"]:
        idx_train = np.array(fld["train"], dtype=int)
        idx_val = np.array(fld["val"], dtype=int)
        folds.append((idx_train, idx_val))

    print_fold_statistics(df, Y, folds)

    print("\nÎncepere antrenare Modele Random Forest...")
    configs = get_twenty_rf_configs()
    rows = []

    for cfg in configs:
        metrics = run_cv_one_config(X, Y, groups, folds, cfg, random_state=42)
        row = {
            "config_name": cfg.name,
            **{f"param_{k}": v for k, v in sorted(cfg.params.items())},
            **metrics,
        }
        rows.append(row)
        print(f"{cfg.name} -> UA_val: {metrics['ua_val_mean']*100:.2f}% (WA: {metrics['acc_val_mean']*100:.2f}%)")

    # Salvare rezultate
    out_df = pd.DataFrame(rows)
    out_df.to_csv(RESULTS_CSV, index=False)
    print(f"\nRezultate salvate în: {RESULTS_CSV}")

    # Cautare si afisare cel mai bun model bazat pe UA
    best_idx = int(out_df["ua_val_mean"].values.argmax())
    best = out_df.iloc[best_idx]
    print(f"\nBest RF:\n{best.to_string()}")
# ==========================================
# 4. MAIN EXECUTION
# ==========================================


if __name__ == "__main__":
    main()