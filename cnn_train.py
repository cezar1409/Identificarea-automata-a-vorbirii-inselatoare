```
"""
CNN 2D pe spectrograme — Grid Search 20 configuratii, 5-fold CV (StratifiedGroupKFold).
Ruleaza pe Kaggle cu GPU.

Date de intrare:
  CSV_PATH — metadate: file, speaker, gender, t_start, t_stop, label
  NPZ_PATH — spectrograme: cheia 'X', shape (N, 257, 1188), dtype float32

Variabile in grid:
  lr, filters_base, n_conv_blocks, kernel_size, dense_units, dropout, batch_norm, l2_reg
"""

import os
import time
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import backend as K
from tensorflow.keras import mixed_precision
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import (
    Input, Conv2D, MaxPooling2D, GlobalAveragePooling2D,
    Flatten, Dense, Dropout, BatchNormalization, Activation,
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.regularizers import l2 as L2Reg
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import recall_score, accuracy_score

CSV_PATH = "/kaggle/input/datasets/cezarandreidiaconu/cnntest2/spectrograms_meta_cnn.csv"
NPZ_PATH = "/kaggle/input/datasets/cezarandreidiaconu/cnntest2/spectrograms_cnn.npz"
OUTPUT_PATH = "/kaggle/working"
MODELS_DIR = os.path.join(OUTPUT_PATH, "Models_CNN_2D")
RESULTS_CSV = os.path.join(OUTPUT_PATH, "20_cnn_spectrograms_results.csv")

os.makedirs(MODELS_DIR, exist_ok=True)

mixed_precision.set_global_policy("mixed_float16")

# ─────────────────────────────────────────
# 2. INCARCARE DATE
# ─────────────────────────────────────────
print("Incarcare CSV si NPZ...")
df = pd.read_csv(CSV_PATH)

with np.load(NPZ_PATH) as npz:
    X_raw = npz["X"]              

if len(X_raw) != len(df):
    raise ValueError(f"NPZ are {len(X_raw)} mostre, CSV are {len(df)} randuri — nepotrivire!")

X_all = X_raw.reshape(X_raw.shape[0], X_raw.shape[1], X_raw.shape[2], 1)
Y_all = df["label"].to_numpy(dtype=np.int64)
groups = df["speaker"].astype(str).to_numpy()

INPUT_SHAPE = X_all.shape[1:]    
print(f"Forma intrare CNN: {INPUT_SHAPE} | Mostre: {len(df)} | Vorbitori: {len(np.unique(groups))}")
print(f"Distributie label — truth(0): {(Y_all==0).sum()}  lie(1): {(Y_all==1).sum()}")

# ─────────────────────────────────────────
# 3. STRATIFICARE SI FOLD-URI
# ─────────────────────────────────────────
def build_strat_y(df: pd.DataFrame) -> np.ndarray:
    """y_strat = label * 10 + gender_code  (F=0, M=1, altceva=2)"""
    def gc(g):
        s = str(g).strip().upper()
        return 0 if s == "F" else (1 if s == "M" else 2)
    return (df["label"].to_numpy() * 10 + df["gender"].map(gc).to_numpy()).astype(np.int64)

y_strat = build_strat_y(df)
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
folds = list(sgkf.split(X_all, y_strat, groups=groups))

for k, (tr, va) in enumerate(folds):
    inter = set(groups[tr]) & set(groups[va])
    assert not inter, f"Fold {k+1}: scurgere vorbitor -> {inter}"
print("Fold-uri verificate: zero overlap pe vorbitor.")

# ─────────────────────────────────────────
# 4. METRICI
# ─────────────────────────────────────────
def ua(y_true, y_prob):
    """Unweighted Accuracy = macro recall (%)"""
    y_pred = (np.array(y_prob).ravel() > 0.5).astype(int)
    return round(recall_score(y_true, y_pred, average="macro", zero_division=0) * 100, 2)

def wa(y_true, y_prob):
    """Weighted Accuracy = accuracy (%)"""
    y_pred = (np.array(y_prob).ravel() > 0.5).astype(int)
    return round(accuracy_score(y_true, y_pred) * 100, 2)

# ─────────────────────────────────────────
# 5. 20 CONFIGURATII CNN
# ─────────────────────────────────────────

CONFIGS = [

    dict(name="CNN01", lr=1e-3,  filters=32, blocks=2, kernel=(3,3), dense=64,  dropout=0.5, bn=True,  l2=0.0),
    dict(name="CNN02", lr=1e-3,  filters=32, blocks=2, kernel=(3,3), dense=128, dropout=0.5, bn=True,  l2=0.0),
    dict(name="CNN03", lr=1e-3,  filters=64, blocks=2, kernel=(3,3), dense=128, dropout=0.5, bn=True,  l2=0.0),
    dict(name="CNN04", lr=5e-4,  filters=32, blocks=2, kernel=(3,3), dense=64,  dropout=0.5, bn=True,  l2=0.0),
    dict(name="CNN05", lr=5e-4,  filters=64, blocks=2, kernel=(3,3), dense=128, dropout=0.5, bn=True,  l2=0.0),
    dict(name="CNN06", lr=1e-4,  filters=32, blocks=2, kernel=(3,3), dense=64,  dropout=0.5, bn=True,  l2=0.0),
    dict(name="CNN07", lr=1e-4,  filters=64, blocks=2, kernel=(3,3), dense=256, dropout=0.5, bn=True,  l2=0.0),
    dict(name="CNN08", lr=1e-3,  filters=16, blocks=2, kernel=(3,3), dense=64,  dropout=0.3, bn=True,  l2=0.0),
    dict(name="CNN09", lr=1e-3,  filters=32, blocks=2, kernel=(5,5), dense=64,  dropout=0.5, bn=True,  l2=0.0),
    dict(name="CNN10", lr=5e-4,  filters=32, blocks=2, kernel=(5,5), dense=128, dropout=0.5, bn=True,  l2=0.0),

    dict(name="CNN11", lr=1e-3,  filters=32, blocks=3, kernel=(3,3), dense=64,  dropout=0.5, bn=True,  l2=0.0),
    dict(name="CNN12", lr=1e-3,  filters=32, blocks=3, kernel=(3,3), dense=128, dropout=0.5, bn=True,  l2=0.0),
    dict(name="CNN13", lr=1e-3,  filters=64, blocks=3, kernel=(3,3), dense=128, dropout=0.5, bn=True,  l2=0.0),
    dict(name="CNN14", lr=5e-4,  filters=32, blocks=3, kernel=(3,3), dense=64,  dropout=0.5, bn=True,  l2=0.0),
    dict(name="CNN15", lr=5e-4,  filters=64, blocks=3, kernel=(3,3), dense=256, dropout=0.5, bn=True,  l2=0.0),
    dict(name="CNN16", lr=1e-4,  filters=32, blocks=3, kernel=(3,3), dense=128, dropout=0.3, bn=True,  l2=0.0),

    dict(name="CNN17", lr=1e-3,  filters=32, blocks=2, kernel=(3,3), dense=128, dropout=0.5, bn=False, l2=0.0),
    dict(name="CNN18", lr=1e-3,  filters=32, blocks=2, kernel=(3,3), dense=128, dropout=0.5, bn=True,  l2=1e-4),
    dict(name="CNN19", lr=5e-4,  filters=32, blocks=3, kernel=(3,3), dense=128, dropout=0.3, bn=True,  l2=1e-4),
    dict(name="CNN20", lr=1e-3,  filters=16, blocks=3, kernel=(3,3), dense=64,  dropout=0.3, bn=True,  l2=0.0),
]
assert len(CONFIGS) == 20, "CNN 20 de configuratii"

# ─────────────────────────────────────────
# 6. CONSTRUCTIE MODEL
# ─────────────────────────────────────────
def build_cnn(input_shape, filters_base, n_blocks, kernel_size,
              dense_units, dropout_rate, use_bn, l2_reg, lr):

    reg = L2Reg(l2_reg) if l2_reg > 0 else None

    inp = Input(shape=input_shape)

    x = MaxPooling2D((4, 4))(inp)

    for b in range(n_blocks):
        n_filters = filters_base * (2 ** b)
        x = Conv2D(n_filters, kernel_size, padding="same",
                   kernel_regularizer=reg)(x)
        if use_bn:
            x = BatchNormalization()(x)
        x = Activation("relu")(x)
        x = MaxPooling2D((2, 2))(x)

    x = GlobalAveragePooling2D()(x)
    x = Dense(dense_units, activation="relu", kernel_regularizer=reg)(x)
    x = Dropout(dropout_rate)(x)

    out = Dense(1, activation="sigmoid", dtype="float32")(x)

    model = Model(inp, out)
    model.compile(
        optimizer=Adam(learning_rate=lr),
        loss="binary_crossentropy",
    )
    return model

# ─────────────────────────────────────────
# 7. GRID SEARCH
# ─────────────────────────────────────────
print(f"\nStart Grid Search CNN 2D — {len(CONFIGS)} configuratii x 5 fold-uri...\n")

results_log = []
start_total = time.time()

for cfg_idx, cfg in enumerate(CONFIGS):
    name = cfg["name"]
    print(f"[{cfg_idx+1}/20] {name}  lr={cfg['lr']}  filters={cfg['filters']}  "
          f"blocks={cfg['blocks']}  kernel={cfg['kernel']}  "
          f"dense={cfg['dense']}  dropout={cfg['dropout']}  "
          f"bn={cfg['bn']}  l2={cfg['l2']}")

    fold_ua, fold_wa = [], []
    t0 = time.time()

    for fold_idx, (idx_train, idx_val) in enumerate(folds):
        X_tr = X_all[idx_train].astype("float32")
        X_va = X_all[idx_val].astype("float32")
        y_tr = Y_all[idx_train]
        y_va = Y_all[idx_val]

        x_max = np.max(X_tr) + 1e-7
        X_tr /= x_max
        X_va /= x_max

        K.clear_session()

        model = build_cnn(
            input_shape=INPUT_SHAPE,
            filters_base=cfg["filters"],
            n_blocks=cfg["blocks"],
            kernel_size=cfg["kernel"],
            dense_units=cfg["dense"],
            dropout_rate=cfg["dropout"],
            use_bn=cfg["bn"],
            l2_reg=cfg["l2"],
            lr=cfg["lr"],
        )

        cp_path = os.path.join(MODELS_DIR, f"{name}_fold{fold_idx+1}.keras")
        callbacks = [
            EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=False),
            ModelCheckpoint(cp_path, monitor="val_loss", save_best_only=True, verbose=0),
            ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6, verbose=0),
        ]

        model.fit(
            X_tr, y_tr,
            batch_size=8,
            epochs=60,
            validation_data=(X_va, y_va),
            callbacks=callbacks,
            verbose=0,
        )

        try:
            best_model = load_model(cp_path)
        except Exception:
            best_model = model

        preds = best_model.predict(X_va, verbose=0)
        fold_ua.append(ua(y_va, preds))
        fold_wa.append(wa(y_va, preds))

    avg_ua = round(float(np.mean(fold_ua)), 2)
    avg_wa = round(float(np.mean(fold_wa)), 2)
    std_ua = round(float(np.std(fold_ua)), 2)
    elapsed = round((time.time() - t0) / 60, 1)

    print(f"   -> UA={avg_ua}% (+/-{std_ua}%)  WA={avg_wa}%  timp={elapsed}min")

    results_log.append({
        "config": name,
        "lr": cfg["lr"],
        "filters_base": cfg["filters"],
        "n_conv_blocks": cfg["blocks"],
        "kernel_size": str(cfg["kernel"]),
        "dense_units": cfg["dense"],
        "dropout": cfg["dropout"],
        "batch_norm": cfg["bn"],
        "l2_reg": cfg["l2"],
        "UA_mean": avg_ua,
        "UA_std": std_ua,
        "WA_mean": avg_wa,
        "WA_fold1": fold_wa[0],
        "WA_fold2": fold_wa[1],
        "WA_fold3": fold_wa[2],
        "WA_fold4": fold_wa[3],
        "WA_fold5": fold_wa[4],
    })

    pd.DataFrame(results_log).to_csv(RESULTS_CSV, index=False)

# ─────────────────────────────────────────
# 8. SUMAR FINAL
# ─────────────────────────────────────────
total_min = round((time.time() - start_total) / 60, 1)
print(f"\nFinalizat in {total_min} minute.")

results_df = pd.DataFrame(results_log).sort_values("UA_mean", ascending=False)
print("\nTop 5 configuratii dupa UA:")
print(results_df[["config", "lr", "filters_base", "n_conv_blocks",
                   "kernel_size", "dense_units", "UA_mean", "WA_mean"]].head(5).to_string(index=False))

best = results_df.iloc[0]
print(f"\nCea mai buna configuratie: {best['config']}  UA={best['UA_mean']}%  WA={best['WA_mean']}%")
print(f"Rezultate salvate in: {RESULTS_CSV}")
```