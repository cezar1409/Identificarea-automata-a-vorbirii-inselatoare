"""
================================================================================
PIPELINE DE PREPROCESARE - DETECTIA MINCIUNILOR DIN VORBIRE
================================================================================
Produce 4 seturi de date, cate unul pentru fiecare tip de model:

  1. SVM  -> features_svm.csv          (trasaturi algoritmice normalizate, flat vector)
  2. RF   -> features_rf.csv           (identic cu SVM, fara normalizare - RF nu are nevoie)
  3. FCNN -> features_fcnn.csv         (identic cu SVM - trasaturi normalizate)
  4. CNN  -> spectrograms_cnn.npz      (spectrograme 2D padded, shape: N x 257 x T_max)
             spectrograms_meta_cnn.csv (labels + speaker info pentru CNN)

Parametri comuni:
  - SR          = 16000 Hz
  - Frame       = 20 ms  (320 esantioane)   [parametrul tau]
  - Step        = 8 ms   (128 esantioane)   [suprapunere 12 ms]
  - Fereastra   = Blackman
  - MFCC        = 17 coeficienti

Parametri spectrograma (CNN):
  - Frame       = 25 ms  (400 esantioane)   [recomandat in enunt]
  - Step        = 10 ms  (160 esantioane)   [suprapunere 15 ms]
  - Fereastra   = Hamming
  - N_FFT       = 512 puncte
  - Frecvente   = [0, 8] kHz -> primele 257 puncte
  - Amplitudine = 10 * log10 [dB]
  - Padding     = zero-padding la durata maxima din dataset

Structura de fisiere:
  AUDIO_DIR/  -> fisiere .wav (ex: trial_lie_001.wav)
  ANNOT_DIR/  -> fisiere .csv (ex: trial_lie_001.csv)  <- fisierele din proiect

================================================================================
"""

import os
import glob
import numpy as np
import pandas as pd
import librosa
import warnings
warnings.filterwarnings("ignore")

# ==============================================================================
# CONFIGURATIE - AJUSTEAZA CAILE PENTRU KAGGLE
# ==============================================================================

AUDIO_DIR  = "/kaggle/input/datasets/ioneladriandumitriu/pachetzel/pachetzel/extrAudio"       # directorul cu fisierele .wav
ANNOT_DIR  = "/kaggle/input/datasets/ioneladriandumitriu/pachetzel/pachetzel/datasetAnnotation"                 # directorul cu fisierele .csv (sau /kaggle/input/...)
OUTPUT_DIR = "/kaggle/working/"          # unde se salveaza outputurile

# Parametri semnale / trasaturi algoritmice
SR         = 16000
FRAME_MS   = 20                             # durata cadru [ms]
STEP_MS    = 8                              # pas cadru [ms]  -> suprapunere 12 ms
N_FRAME    = int(SR * FRAME_MS / 1000)      # 320 esantioane
N_STEP     = int(SR * STEP_MS  / 1000)      # 128 esantioane
N_MFCC     = 17
F0_MIN     = 50   # [Hz]
F0_MAX     = 400  # [Hz]

# Parametri spectrograma (CNN)
SPEC_FRAME_MS  = 20                              # 25 ms
SPEC_STEP_MS   = 8                              # 10 ms -> suprapunere 15 ms
N_FRAME_SPEC   = int(SR * SPEC_FRAME_MS / 1000)  # 400 esantioane
N_STEP_SPEC    = int(SR * SPEC_STEP_MS  / 1000)  # 160 esantioane
N_FFT          = 512
N_FREQ_BINS    = 257    # primele 257 puncte = [0, 8] kHz la SR=16000

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==============================================================================
# UTILITARE
# ==============================================================================

def load_annotations(annot_dir):
    """Incarca toate fisierele CSV de adnotare, returneaza lista de dictionare."""
    csv_files = sorted(glob.glob(os.path.join(annot_dir, "trial_*.csv")))
    entries = []
    for csv_path in csv_files:
        basename = os.path.splitext(os.path.basename(csv_path))[0]
        if "_lie_" in basename:
            label = 1       # 1 = lie
        elif "_truth_" in basename:
            label = 0       # 0 = truth
        else:
            continue
        wav_path = os.path.join(AUDIO_DIR, basename + ".wav")
        entries.append({
            "csv_path": csv_path,
            "wav_path": wav_path,
            "basename": basename,
            "label":    label,
        })
    return entries


def load_wav(wav_path):
    """Incarca fisierul wav la SR tinta. Returneaza None daca nu exista."""
    if not os.path.isfile(wav_path):
        return None
    audio, _ = librosa.load(wav_path, sr=SR, mono=True)
    return audio


def iter_utterances(entry, audio_full):
    """
    Itera prin rostirile unui fisier (exclude TM).
    Yield: (segment_audio, speaker_id, gender, t_start, t_stop)
    """
    df = pd.read_csv(entry["csv_path"])
    df.columns = df.columns.str.strip()
    for _, row in df.iterrows():
        speaker = str(row["Speaker"]).strip()
        if speaker.upper() == "TM":
            continue
        gender  = str(row["Gender"]).strip()
        t_start = float(row["Start time"])
        t_stop  = float(row["Stop time"])
        s_start = int(t_start * SR)
        s_stop  = int(t_stop  * SR)
        segment = audio_full[s_start:s_stop]
        if len(segment) < N_FRAME:
            continue
        yield segment, speaker, gender, t_start, t_stop


# ==============================================================================
# EXTRAGERE TRASATURI ALGORITMICE (pentru SVM / RF / FCNN)
# ==============================================================================

def f0_autocorr(frame, sr, f0_min, f0_max):
    """Estimeaza F0 dintr-un cadru prin autocorrelatie. Returneaza Hz sau 0."""
    n = len(frame)
    lag_min = max(1, int(sr / f0_max))
    lag_max = min(n - 1, int(sr / f0_min))
    if lag_min >= lag_max:
        return 0.0
    corr = np.correlate(frame, frame, mode="full")[n - 1:]
    denom = corr[0] + 1e-10
    corr_norm = corr / denom
    seg = corr_norm[lag_min : lag_max + 1]
    if len(seg) == 0:
        return 0.0
    peak = lag_min + int(np.argmax(seg))
    if corr_norm[peak] < 0.3:
        return 0.0
    return sr / peak


def extract_algorithmic_features(segment):
    """
    Extrage vectorul de trasaturi pentru o rostire.
    Returneaza (feat_mean, feat_std), fiecare de lungime N_FEAT.

    Trasaturi per cadru (total 53):
      - MFCC C0..C16          (17)
      - Delta MFCC            (17)
      - Delta-Delta MFCC      (17)
      - Energie RMS           ( 1)
      - F0 (autocorrelatie)   ( 1)

    Functii statistice: medie + std -> vector final de 106 valori.
    """
    window = np.blackman(N_FRAME)

    # --- MFCC via librosa (fereastra Blackman, parametrii nostri) ---
    mfcc = librosa.feature.mfcc(
        y=segment, sr=SR,
        n_mfcc=N_MFCC,
        n_fft=N_FRAME,
        hop_length=N_STEP,
        win_length=N_FRAME,
        window="blackman",
        center=False,
    )   # (17, T)

    delta_mfcc  = librosa.feature.delta(mfcc, order=1)
    delta2_mfcc = librosa.feature.delta(mfcc, order=2)

    # --- Cadre manuale cu fereastra Blackman (pentru energie si F0) ---
    n_frames = 1 + (len(segment) - N_FRAME) // N_STEP
    frames = np.stack([
        segment[i * N_STEP : i * N_STEP + N_FRAME] * window
        for i in range(n_frames)
    ])   # (T_manual, N_FRAME)

    energy = np.sum(frames ** 2, axis=1)               # (T_manual,)
    f0_vals = np.array([f0_autocorr(frames[i], SR, F0_MIN, F0_MAX)
                        for i in range(len(frames))])   # (T_manual,)

    # Aliniere numar de cadre
    T = min(mfcc.shape[1], len(f0_vals))
    mfcc        = mfcc[:, :T]
    delta_mfcc  = delta_mfcc[:, :T]
    delta2_mfcc = delta2_mfcc[:, :T]
    energy      = energy[:T]
    f0_vals     = f0_vals[:T]

    # Matrice (T, 53)
    feat_mat = np.vstack([
        mfcc, delta_mfcc, delta2_mfcc,
        energy[np.newaxis, :],
        f0_vals[np.newaxis, :]
    ]).T

    return feat_mat.mean(axis=0), feat_mat.std(axis=0)


def build_feature_names():
    """Returneaza lista de nume pentru cei 106 descriptori."""
    names = []
    for prefix in ["mfcc", "delta_mfcc", "delta2_mfcc"]:
        for i in range(N_MFCC):
            names.append(f"{prefix}_{i}")
    names += ["energy", "f0"]
    return [f"{n}_mean" for n in names] + [f"{n}_std" for n in names]


FEAT_NAMES = build_feature_names()   # 106 elemente


def zscore_per_speaker(df, feat_cols):
    """Normalizare z-score per vorbitor distinct. Returneaza df normalizat + parametri."""
    df_n = df.copy()
    params = []
    for spk, grp in df.groupby("speaker"):
        idx = grp.index
        for col in feat_cols:
            mu  = grp[col].mean()
            std = grp[col].std(ddof=0)
            if std < 1e-9:
                std = 1.0
            df_n.loc[idx, col] = (grp[col] - mu) / std
            params.append({"speaker": spk, "feature": col, "mean": mu, "std": std})
    return df_n, pd.DataFrame(params)


# ==============================================================================
# EXTRAGERE SPECTROGRAME (pentru CNN)
# ==============================================================================

def compute_spectrogram(segment):
    """
    Calculeaza spectrograma [dB] pentru un segment audio.
    Fereastra Hamming, 25 ms / 10 ms step, DFT 512 puncte.
    Returneaza matrice (257, T_frames).
    """
    window = np.blackman(N_FRAME_SPEC)
    n_frames = 1 + (len(segment) - N_FRAME_SPEC) // N_STEP_SPEC
    if n_frames <= 0:
        n_frames = 1
        segment = np.pad(segment, (0, N_FRAME_SPEC - len(segment)))

    spec = np.zeros((N_FREQ_BINS, n_frames), dtype=np.float32)
    for i in range(n_frames):
        frame = segment[i * N_STEP_SPEC : i * N_STEP_SPEC + N_FRAME_SPEC]
        if len(frame) < N_FRAME_SPEC:
            frame = np.pad(frame, (0, N_FRAME_SPEC - len(frame)))
        frame_w = frame * window
        fft_out = np.fft.rfft(frame_w, n=N_FFT)          # 257 puncte complexe
        magnitude = np.abs(fft_out[:N_FREQ_BINS])
        spec[:, i] = 10 * np.log10(magnitude ** 2 + 1e-10)

    return spec   # (257, T_frames)


# ==============================================================================
# PIPELINE PRINCIPAL
# ==============================================================================

def run_pipeline():
    print("=" * 65)
    print("PIPELINE DE PREPROCESARE - DETECTIA MINCIUNILOR")
    print("=" * 65)
    print(f"  [Trasaturi] Frame={FRAME_MS}ms | Step={STEP_MS}ms | Fereastra=Blackman | MFCC={N_MFCC}")
    print(f"  [CNN/Spec]  Frame={SPEC_FRAME_MS}ms | Step={SPEC_STEP_MS}ms | Fereastra=Hamming | FFT={N_FFT}")
    print()

    entries = load_annotations(ANNOT_DIR)
    print(f"Fisiere adnotare gasite: {len(entries)}")
    print(f"  Lie:   {sum(1 for e in entries if e['label']==1)}")
    print(f"  Truth: {sum(1 for e in entries if e['label']==0)}")
    print()

    # ------------------------------------------------------------------
    # Pasul 1: Prima trecere - afla durata maxima a rostirilor (pentru padding CNN)
    # ------------------------------------------------------------------
    print("Pasul 1/3: Calculam durata maxima a rostirilor (pentru padding CNN)...")
    max_samples = 0
    for entry in entries:
        audio = load_wav(entry["wav_path"])
        if audio is None:
            continue
        df_a = pd.read_csv(entry["csv_path"])
        df_a.columns = df_a.columns.str.strip()
        for _, row in df_a.iterrows():
            if str(row["Speaker"]).strip().upper() == "TM":
                continue
            t_start = float(row["Start time"])
            t_stop  = float(row["Stop time"])
            dur = int((t_stop - t_start) * SR)
            if dur > max_samples:
                max_samples = dur

    # Calculeaza T_max (numarul maxim de cadre spectrograma)
    T_max = 1 + (max_samples - N_FRAME_SPEC) // N_STEP_SPEC
    T_max = max(T_max, 1)
    print(f"  Durata maxima rostire: {max_samples} esantioane ({max_samples/SR*1000:.0f} ms)")
    print(f"  T_max spectrograma:    {T_max} cadre")
    print()

    # ------------------------------------------------------------------
    # Pasul 2: Extragere trasaturi algoritmice
    # ------------------------------------------------------------------
    print("Pasul 2/3: Extragere trasaturi algoritmice (SVM / RF / FCNN)...")
    algo_records = []

    for entry in entries:
        audio = load_wav(entry["wav_path"])
        if audio is None:
            print(f"  [SKIP] {entry['basename']} - fisier wav lipsa")
            continue

        n_utt = 0
        for segment, speaker, gender, t_start, t_stop in iter_utterances(entry, audio):
            try:
                feat_mean, feat_std = extract_algorithmic_features(segment)
            except Exception as ex:
                print(f"  [ERR] {entry['basename']} [{t_start:.2f}-{t_stop:.2f}]: {ex}")
                continue

            feat_vec = np.concatenate([feat_mean, feat_std])
            rec = {
                "file":    entry["basename"],
                "speaker": speaker,
                "gender":  gender,
                "t_start": t_start,
                "t_stop":  t_stop,
                "label":   entry["label"],
            }
            for i, fn in enumerate(FEAT_NAMES):
                rec[fn] = float(feat_vec[i])
            algo_records.append(rec)
            n_utt += 1

        print(f"  [OK] {entry['basename']}  ({n_utt} rostiri)")

    df_algo = pd.DataFrame(algo_records)
    print(f"\n  Total instante extrase: {len(df_algo)}")

    # ------------------------------------------------------------------
    # Pasul 3: Extragere spectrograme
    # ------------------------------------------------------------------
    print("\nPasul 3/3: Extragere spectrograme (CNN)...")
    spec_list   = []   # lista de array-uri (257, T_max)
    spec_meta   = []   # meta-informatii

    for entry in entries:
        audio = load_wav(entry["wav_path"])
        if audio is None:
            continue

        n_utt = 0
        for segment, speaker, gender, t_start, t_stop in iter_utterances(entry, audio):
            # Zero-padding la durata maxima INAINTE de spectrograma
            if len(segment) < max_samples:
                segment_padded = np.pad(segment, (0, max_samples - len(segment)))
            else:
                segment_padded = segment[:max_samples]

            spec = compute_spectrogram(segment_padded)   # (257, T_frames)

           
            if spec.shape[1] < T_max:
                spec = np.pad(spec, ((0, 0), (0, T_max - spec.shape[1])),
                              constant_values=-100.0)
            else:
                spec = spec[:, :T_max]

            spec_list.append(spec)
            spec_meta.append({
                "file":    entry["basename"],
                "speaker": speaker,
                "gender":  gender,
                "t_start": t_start,
                "t_stop":  t_stop,
                "label":   entry["label"],
            })
            n_utt += 1

        print(f"  [OK] {entry['basename']}  ({n_utt} rostiri)")

    print(f"\n  Total spectrograme: {len(spec_list)}")

    # ==================================================================
    # SALVARE OUTPUTURI
    # ==================================================================
    print("\n" + "=" * 65)
    print("SALVARE OUTPUTURI")
    print("=" * 65)

    meta_cols = ["file", "speaker", "gender", "t_start", "t_stop", "label"]

    # ------------------------------------------------------------------
    # OUTPUT 1: SVM  (trasaturi normalizate z-score per vorbitor)
    # ------------------------------------------------------------------
    print("\n[1/4] SVM -> features_svm.csv + scaler_params_svm.csv")
    df_svm, df_scaler = zscore_per_speaker(df_algo, FEAT_NAMES)
    df_svm.to_csv(os.path.join(OUTPUT_DIR, "features_svm.csv"), index=False)
    df_scaler.to_csv(os.path.join(OUTPUT_DIR, "scaler_params_svm.csv"), index=False)
    print(f"  Shape: {df_svm.shape}  (instante x (meta + {len(FEAT_NAMES)} trasaturi))")
    print(f"  Label distribution: lie={df_svm[df_svm.label==1].shape[0]},"
          f" truth={df_svm[df_svm.label==0].shape[0]}")

    # ------------------------------------------------------------------
    # OUTPUT 2: RF  (trasaturi BRUTE - Random Forest nu necesita normalizare)
    # ------------------------------------------------------------------
    print("\n[2/4] RF -> features_rf.csv")
    df_algo.to_csv(os.path.join(OUTPUT_DIR, "features_rf.csv"), index=False)
    print(f"  Shape: {df_algo.shape}  (trasaturi brute, nenormalizate)")

    # ------------------------------------------------------------------
    # OUTPUT 3: FCNN  (identic cu SVM - trasaturi normalizate)
    # ------------------------------------------------------------------
    print("\n[3/4] FCNN -> features_fcnn.csv")
    # Foloseste aceeasi normalizare ca SVM (z-score per vorbitor)
    df_fcnn = df_svm.copy()
    df_fcnn.to_csv(os.path.join(OUTPUT_DIR, "features_fcnn.csv"), index=False)
    print(f"  Shape: {df_fcnn.shape}  (identic cu SVM - normalizare z-score per vorbitor)")

    # ------------------------------------------------------------------
    # OUTPUT 4: CNN  (spectrograme 3D + meta CSV)
    # ------------------------------------------------------------------
    print("\n[4/4] CNN -> spectrograms_cnn.npz + spectrograms_meta_cnn.csv")
    X_spec = np.array(spec_list, dtype=np.float32)   # (N, 257, T_max)
    df_spec_meta = pd.DataFrame(spec_meta)
    y_spec = df_spec_meta["label"].values.astype(np.int8)

    npz_path  = os.path.join(OUTPUT_DIR, "spectrograms_cnn.npz")
    meta_path = os.path.join(OUTPUT_DIR, "spectrograms_meta_cnn.csv")

    np.savez_compressed(npz_path, X=X_spec, y=y_spec)
    df_spec_meta.to_csv(meta_path, index=False)

    print(f"  X shape:  {X_spec.shape}  -> (N_utterances, N_freq_bins=257, T_frames={T_max})")
    print(f"  y shape:  {y_spec.shape}")
    print(f"  Label distribution: lie={int((y_spec==1).sum())},"
          f" truth={int((y_spec==0).sum())}")

    # ------------------------------------------------------------------
    # SUMAR FINAL
    # ------------------------------------------------------------------
    print("\n" + "=" * 65)
    print("SUMAR OUTPUTURI")
    print("=" * 65)
    print(f"\n  [SVM]  {OUTPUT_DIR}/features_svm.csv")
    print(f"         Intrare: vector de {len(FEAT_NAMES)} trasaturi normalizate per rostire")
    print(f"         Hiperparametri de explorat: C, kernel (rbf/linear/poly), gamma, degree")

    print(f"\n  [RF]   {OUTPUT_DIR}/features_rf.csv")
    print(f"         Intrare: vector de {len(FEAT_NAMES)} trasaturi brute per rostire")
    print(f"         Hiperparametri: n_estimators, max_depth, criterion (gini/entropy), max_features")

    print(f"\n  [FCNN] {OUTPUT_DIR}/features_fcnn.csv")
    print(f"         Intrare: vector de {len(FEAT_NAMES)} trasaturi normalizate per rostire")
    print(f"         Hiperparametri: n_layers, neurons_per_layer, activation, dropout, lr")

    print(f"\n  [CNN]  {OUTPUT_DIR}/spectrograms_cnn.npz  (X, y)")
    print(f"         {OUTPUT_DIR}/spectrograms_meta_cnn.csv")
    print(f"         Intrare: spectrograma 2D {N_FREQ_BINS}x{T_max} per rostire")
    print(f"         Hiperparametri: n_conv_layers, n_filters, kernel_size, pooling, fc_neurons")

    print("\nPreprocesare finalizata cu succes.\n")
# ==============================================================================
# FACETI SI O VARIANTA CU 
#SPEC_FRAME_MS = 25 → 20 (400 → 320 eșantioane)
#SPEC_STEP_MS = 10 → 8 (160 → 128 eșantioane)
#fereastra Hamming → Blackman
# LA FCNN
# ==============================================================================

# ==============================================================================
# EXEMPLU DE INCARCARE A DATELOR IN MODELELE ML
# ==============================================================================

USAGE_EXAMPLE = """
# ==============================================================================
# CUM SE FOLOSESC OUTPUTURILE IN MODELELE ML
# ==============================================================================

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

FEAT_COLS = [c for c in df.columns if c not in
             ["file","speaker","gender","t_start","t_stop","label"]]

# ---- SVM / FCNN ----
df_svm = pd.read_csv("output/features_svm.csv")
X = df_svm[FEAT_COLS].values    # (N, 106)
y = df_svm["label"].values      # (N,)  0=truth, 1=lie
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,
                                                     stratify=y, random_state=42)
# SVM: C, kernel={'rbf','linear','poly'}, gamma, degree
from sklearn.svm import SVC
svm = SVC(C=1.0, kernel='rbf', gamma='scale')
svm.fit(X_train, y_train)

# ---- RF ----
df_rf = pd.read_csv("output/features_rf.csv")
X = df_rf[FEAT_COLS].values
y = df_rf["label"].values
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,
                                                     stratify=y, random_state=42)
# RF: n_estimators, max_depth, criterion={'gini','entropy'}, max_features
from sklearn.ensemble import RandomForestClassifier
rf = RandomForestClassifier(n_estimators=100, max_depth=None,
                             criterion='gini', random_state=42)
rf.fit(X_train, y_train)

# ---- CNN ----
data = np.load("output/spectrograms_cnn.npz")
X = data["X"]    # (N, 257, T_max) float32
y = data["y"]    # (N,)
# Adauga dimensiunea canalului pentru Conv2D: (N, 1, 257, T_max)
X = X[:, np.newaxis, :, :]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,
                                                     stratify=y, random_state=42)
# CNN: n_conv_layers, n_filters (ex: 32/64/128), kernel_size (ex: 3x3),
#      pooling, n_fc_neurons
"""

if __name__ == "__main__":
    run_pipeline()
    print(USAGE_EXAMPLE)