import os
import itertools
import numpy as np
import pandas as pd
from typing import Any

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import SVC
from sklearn.metrics import recall_score, accuracy_score

# ==========================================
# 1. CONFIGURARE CĂI
# ==========================================
if os.path.exists('/kaggle/working'):
    BASE_DIR = '/kaggle/working'

    CSV_PATH = '/kaggle/input/datasets/shamdiaiso/iaecv-first-preproc/First_Preproc/features_fcnn.csv'
else:

    BASE_DIR = '.' 
    CSV_PATH = 'features_fcnn.csv'

DEFAULT_META_COLS = ["file", "speaker", "gender", "t_start", "t_stop", "label"]

# ==========================================
# 2. FUNCȚII PENTRU STRATIFICARE ȘI EVALUARE
# ==========================================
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
        raise RuntimeError(f"Scurgere pe vorbitor train/val: {list(inter)[:15]}...")

def getUA(y_true, y_pred):
    return np.round(recall_score(y_true, y_pred, average='macro', zero_division=0) * 100, 1)

def getWA(y_true, y_pred):
    return np.round(accuracy_score(y_true, y_pred) * 100, 1)

# ==========================================
# 3. ÎNCĂRCAREA ȘI PREGĂTIREA DATELOR
# ==========================================
df = pd.read_csv(CSV_PATH)

if 'Unnamed: 1' in df.columns:
    headers = df['Unnamed: 1'].iloc[0].split(',')
    df_rep = df['Unnamed: 1'].iloc[1:].str.split(',', expand=True)
    df_rep.columns = headers
    df = df_rep.reset_index(drop=True).apply(pd.to_numeric, errors='ignore')

feature_cols = [c for c in df.columns if c not in DEFAULT_META_COLS]
X = df[feature_cols].to_numpy(dtype=np.float64)
Y = df["label"].to_numpy(dtype=np.int64)
groups = df["speaker"].astype(str).to_numpy()

y_strat = build_stratification_y(df, "label", "gender")

sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
folds_list = list(sgkf.split(X, y_strat, groups=groups))

for tr, va in folds_list:
    assert_no_speaker_leakage(tr, va, groups)
print("Fold-uri generate")

# ==========================================
# 4. DEFINIREA GRILEI SVM (10 MODELE)
# ==========================================
SVM_kernels = ['linear', 'rbf']
Cs = [0.01, 0.1, 1, 10, 100]

param_combinations = list(itertools.product(SVM_kernels, Cs))
Nsim = len(param_combinations)

print(f"\nStart Grid Search SVM cu CLASS_WEIGHT='BALANCED' pentru {Nsim} modele...")
print(f"Total antrenări: {Nsim * 5} (5 fold-uri per model)\n")

METRIX_ = np.zeros((Nsim, 4)) 

# ==========================================
# 5. BUCLA DE ANTRENARE SVM
# ==========================================
for idx_sim, (SVM_kernel, C) in enumerate(param_combinations):
    print(f"[{idx_sim+1}/{Nsim}] Antrenez SVM -> Kernel: {SVM_kernel.upper()}, C: {C}")
    
    METRIX = [] 
    
    for fold_idx, (idx_train, idx_val) in enumerate(folds_list):

        X_train, Y_train = X[idx_train], Y[idx_train]
        X_val, Y_val = X[idx_val], Y[idx_val]

        SSS = StandardScaler()
        X_train = SSS.fit_transform(X_train)
        X_val = SSS.transform(X_val)

        # MODIFICARE AICI: Adăugăm class_weight='balanced'
        MODEL = SVC(C=C, kernel=SVM_kernel, class_weight='balanced', random_state=42)
        MODEL.fit(X_train, Y_train)
        
        OUT_train = MODEL.predict(X_train)
        OUT_val = MODEL.predict(X_val)

        UA_train = getUA(Y_train, OUT_train)
        WA_train = getWA(Y_train, OUT_train)
        UA_val = getUA(Y_val, OUT_val)
        WA_val = getWA(Y_val, OUT_val)
        
        METRIX.append([UA_train, WA_train, UA_val, WA_val])

    METRIX_ARRAY = np.array(METRIX)
    UA_train_avg, WA_train_avg, UA_val_avg, WA_val_avg = np.round(np.mean(METRIX_ARRAY, axis=0), 1)
    
    METRIX_[idx_sim, :] = [UA_train_avg, WA_train_avg, UA_val_avg, WA_val_avg]
    print(f"    -> Val: UA={UA_val_avg:.1f}% | WA={WA_val_avg:.1f}%\n")

# ==========================================
# 6. SALVARE REZULTATE
# ==========================================
print(20*'=' + " FINALIZAT " + 20*'=')
sim_list_idx = list(range(1, Nsim + 1))
sim_list_SVM_kernels = [p[0] for p in param_combinations]
sim_list_Cs = [p[1] for p in param_combinations]

df_dict = {
    'SIM': sim_list_idx,
    'Kernel': sim_list_SVM_kernels,
    'C': sim_list_Cs,
    'UA_train [%]': METRIX_[:, 0],
    'WA_train [%]': METRIX_[:, 1],
    'UA_val [%]': METRIX_[:, 2],
    'WA_val [%]': METRIX_[:, 3]
}

df_results = pd.DataFrame(df_dict)
df_results = df_results.sort_values(by='UA_val [%]', ascending=False).reset_index(drop=True)

csv_out = os.path.join(OUTPUT_PATH, 'SVM_Balanced_Results.csv')
df_results.to_csv(csv_out, index=False)

print("\nBest 3 SVM-uri (Weighted):")
print(df_results[['SIM', 'Kernel', 'C', 'UA_val [%]', 'WA_val [%]']].head(3).to_string(index=False))