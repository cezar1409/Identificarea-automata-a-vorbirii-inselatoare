import time
import os
import itertools
import gc
import json
import numpy as np
import pandas as pd
from typing import Any

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import recall_score, accuracy_score
from sklearn.utils.class_weight import compute_class_weight

import tensorflow as tf
from tensorflow.keras import backend as KKK
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import (
    Input,
    Dense,
    Activation,
    Dropout,
    BatchNormalization
)
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau
)
from tensorflow.keras.optimizers import Adam

# ==========================================
# 1. PATHS
# ==========================================
if os.path.exists('/kaggle/working'):
    BASE_DIR = '/kaggle/working'

    CSV_PATH = '/kaggle/input/datasets/shamdiaiso/iaecv-first-preproc/First_Preproc/features_fcnn.csv'

    FOLDS_JSON_PATH = '/kaggle/working/folds_indices.json'

else:
    BASE_DIR = '.'

    CSV_PATH = 'features_fcnn.csv'
    FOLDS_JSON_PATH = 'folds_indices.json'

RESULTS_CSV = os.path.join(BASE_DIR, '100_models_balanced_results.csv')
BEST_MODEL_PATH = os.path.join(BASE_DIR, 'BEST_MODEL_BALANCED.keras')

MODELS_TEMP_DIR = os.path.join(BASE_DIR, 'temp_models_balanced')

if not os.path.exists(MODELS_TEMP_DIR):
    os.makedirs(MODELS_TEMP_DIR)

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
def getUA(OUT, TAR):
    y_pred = (OUT > 0.5).astype(np.int32).flatten()

    return np.round(
        recall_score(
            TAR,
            y_pred,
            average='macro',
            zero_division=0
        ) * 100,
        1
    )

def getWA(OUT, TAR):
    y_pred = (OUT > 0.5).astype(np.int32).flatten()

    return np.round(
        accuracy_score(TAR, y_pred) * 100,
        1
    )

def print_fold_statistics(df, Y, folds_list):

    print("\n--- STATISTICI FOLDURI ÎNCĂRCATE ---")

    for fold_idx, (idx_train, idx_val) in enumerate(folds_list):

        df_tr = df.iloc[idx_train]
        df_va = df.iloc[idx_val]

        y_tr = Y[idx_train]
        y_va = Y[idx_val]

        g_tr = (
            df_tr["gender"]
            .astype(str)
            .str.strip()
            .str.upper()
        )

        g_va = (
            df_va["gender"]
            .astype(str)
            .str.strip()
            .str.upper()
        )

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
# 3. LOAD DATA
# ==========================================
print("Încărcare date...")

df = pd.read_csv(CSV_PATH)


if 'Unnamed: 1' in df.columns:

    headers = df['Unnamed: 1'].iloc[0].split(',')

    df_rep = (
        df['Unnamed: 1']
        .iloc[1:]
        .str.split(',', expand=True)
    )

    df_rep.columns = headers

    df = (
        df_rep
        .reset_index(drop=True)
        .apply(pd.to_numeric, errors='ignore')
    )

feature_cols = [
    c for c in df.columns
    if c not in DEFAULT_META_COLS
]

X = df[feature_cols].to_numpy(dtype=np.float32)

Y = df["label"].to_numpy(dtype=np.int32)

input_dim = X.shape[1]

# ==========================================
# 4. LOAD FOLDS FROM JSON
# ==========================================
print("\nÎncărcare folduri din JSON.")

with open(FOLDS_JSON_PATH, "r", encoding="utf-8") as f:
    folds_payload = json.load(f)

folds_list = []

for fold in folds_payload["folds"]:

    idx_train = np.array(
        fold["train"],
        dtype=np.int32
    )

    idx_val = np.array(
        fold["val"],
        dtype=np.int32
    )

    folds_list.append((idx_train, idx_val))

print(f"{len(folds_list)} folduri incarcate.")

# ==========================================
# 5. RAPORTARE FOLDURI
# ==========================================
print_fold_statistics(df, Y, folds_list)

# ==========================================
# 6. GRID SEARCH
# ==========================================
grid_lr = [0.01, 0.005, 0.001, 0.0005, 0.0001]

grid_l1 = [32, 64, 128, 192, 256]

grid_l2 = [16, 32]

grid_drop = [0.4, 0.5]

param_combinations = list(
    itertools.product(
        grid_lr,
        grid_l1,
        grid_l2,
        grid_drop
    )
)

# ==========================================
# 7. TRACKING BEST MODEL
# ==========================================
best_ua_overall = -1.0
start_idx = 0

if os.path.exists(RESULTS_CSV):

    existing_df = pd.read_csv(RESULTS_CSV)

    start_idx = len(existing_df)

    best_ua_overall = (
        existing_df['Mean_Val_UA'].max()
        if start_idx > 0
        else -1.0
    )

    print(
        f"\nReluare de la modelul "
        f"{start_idx + 1}. "
        f"Best UA: {best_ua_overall}%"
    )

# ==========================================
# 8. TRAINING LOOP
# ==========================================
start_time = time.time()

for combo_idx in range(start_idx, len(param_combinations)):

    lr, l1, l2, drop = param_combinations[combo_idx]

    l3 = 16

    print(
        f"\n[{combo_idx+1}/100] "
        f"LR:{lr} | "
        f"L1:{l1} | "
        f"L2:{l2} | "
        f"D:{drop}"
    )

    fold_uas = []
    fold_was = []
    keras_accuracies = []

    for fold_idx, (idx_train, idx_val) in enumerate(folds_list):

        x_tr = X[idx_train]
        y_tr = Y[idx_train]

        x_va = X[idx_val]
        y_va = Y[idx_val]

        # ======================================
        # CLASS WEIGHTS
        # ======================================
        weights = compute_class_weight(
            class_weight='balanced',
            classes=np.unique(y_tr),
            y=y_tr
        )

        cw_dict = {
            i: weights[i]
            for i in range(len(weights))
        }

        # ======================================
        # STANDARDIZATION
        # ======================================
        sc = StandardScaler()

        x_tr = sc.fit_transform(x_tr)

        x_va = sc.transform(x_va)

        KKK.clear_session()
        gc.collect()

        # ======================================
        # MODEL
        # ======================================
        IN = Input(shape=(input_dim,))

        x = Dense(l1)(IN)
        x = BatchNormalization()(x)
        x = Activation('relu')(x)
        x = Dropout(drop)(x)

        x = Dense(l2)(x)
        x = BatchNormalization()(x)
        x = Activation('relu')(x)
        x = Dropout(drop)(x)

        x = Dense(l3)(x)
        x = BatchNormalization()(x)
        x = Activation('relu')(x)

        OUT = Dense(1, activation='sigmoid')(x)

        MODEL = Model(inputs=IN, outputs=OUT)

        MODEL.compile(
            optimizer=Adam(learning_rate=lr),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )

        # ======================================
        # CALLBACKS
        # ======================================
        temp_fold_path = os.path.join(
            MODELS_TEMP_DIR,
            f'temp_fold_{fold_idx}.keras'
        )

        callbacks = [

            EarlyStopping(
                monitor='val_loss',
                patience=15,
                verbose=0
            ),

            ModelCheckpoint(
                temp_fold_path,
                monitor='val_loss',
                save_best_only=True,
                verbose=0
            ),

            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-5
            )
        ]

        # ======================================
        # TRAIN
        # ======================================
        history = MODEL.fit(
            x_tr,
            y_tr,
            batch_size=32,
            epochs=150,
            validation_data=(x_va, y_va),
            class_weight=cw_dict,
            callbacks=callbacks,
            verbose=0
        )

        # ======================================
        # EVALUATION
        # ======================================
        M_BEST = load_model(temp_fold_path)

        preds = M_BEST.predict(x_va, verbose=0)

        fold_uas.append(getUA(preds, y_va))

        fold_was.append(getWA(preds, y_va))

        best_epoch = np.argmin(
            history.history['val_loss']
        )

        keras_accuracies.append(
            np.round(
                history.history['val_accuracy'][best_epoch] * 100,
                1
            )
        )

        del MODEL, M_BEST

        gc.collect()

    # ==========================================
    # FINAL RESULTS
    # ==========================================
    avg_ua = np.round(np.mean(fold_uas), 2)

    avg_wa = np.round(np.mean(fold_was), 2)

    avg_k_acc = np.round(
        np.mean(keras_accuracies),
        2
    )

    print(
        f"Rezultat: "
        f"UA: {avg_ua}% | "
        f"WA: {avg_wa}%"
    )

    # ==========================================
    # SAVE BEST MODEL
    # ==========================================
    if avg_ua > best_ua_overall:

        best_ua_overall = avg_ua

        os.system(
            f"cp {temp_fold_path} "
            f"{BEST_MODEL_PATH}"
        )

    # ==========================================
    # SAVE CSV
    # ==========================================
    res_entry = pd.DataFrame([{
        'Model_ID': combo_idx + 1,
        'LR': lr,
        'L1': l1,
        'L2': l2,
        'Dropout': drop,
        'Mean_Val_UA': avg_ua,
        'Mean_Val_WA': avg_wa,
        'Keras_Accuracy': avg_k_acc
    }])

    res_entry.to_csv(
        RESULTS_CSV,
        mode='a',
        index=False,
        header=not os.path.exists(RESULTS_CSV)
    )

print(
    f"\nDone: runtime: "
    f"{(time.time() - start_time)/60:.1f} minute."
)