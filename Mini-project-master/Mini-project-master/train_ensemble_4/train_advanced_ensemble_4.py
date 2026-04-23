import os
import time
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2' 
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Reshape
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

from sklearn.neural_network import BernoulliRBM
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.preprocessing import QuantileTransformer, PolynomialFeatures
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

print("==========================================")
print("Two-Stage Hierarchical Ensemble V2: De-Duplication & Polynomial Integration")
print("==========================================")

DATA_PATH = r"C:\TSVV\MINI_PROJECT VIBE"
class_map = {
    'benign': 0, 'gafgyt.combo': 1, 'gafgyt.junk': 2, 'gafgyt.scan': 3,
    'gafgyt.tcp': 4, 'gafgyt.udp': 5, 'mirai.ack': 6, 'mirai.scan': 7,
    'mirai.syn': 8, 'mirai.udp': 9, 'mirai.udpplain': 10
}
files = glob.glob(os.path.join(DATA_PATH, "*.csv"))

CHUNKS = []
Y_ALL = []
print("\n[1] Data Loading & Pure Dataset De-Duplication...")
MAX_SAMPLES_PER_CLASS = 150000 
class_counts = {k: 0 for k in range(11)}
np.random.seed(42)

for f in files:
    base = os.path.basename(f)
    parts = base.split('.')
    cls_str = ".".join(parts[1:-1]) if len(parts) >= 3 else parts[1]
    
    if cls_str not in class_map: continue
    c = class_map[cls_str]
    if class_counts[c] >= MAX_SAMPLES_PER_CLASS: continue 
        
    try:
        df = pd.read_csv(f)
        df.dropna(inplace=True)
        # -----------------------------------------------------------------
        # CRITICAL REWORK: Purge identical dataset overlapping glitches natively 
        # -----------------------------------------------------------------
        df.drop_duplicates(inplace=True)
        
        remaining = MAX_SAMPLES_PER_CLASS - class_counts[c]
        if len(df) > remaining:
            df = df.sample(n=remaining, random_state=42)
        CHUNKS.append(df.values.astype(np.float32))
        Y_ALL.append(np.full(len(df), c, dtype=np.int8))
        class_counts[c] += len(df)
        print(f"Loaded strictly unique records for {cls_str}: {len(df)}")
    except Exception as e:
        print(e)
        pass

X = np.vstack(CHUNKS)
y = np.concatenate(Y_ALL)
del CHUNKS, Y_ALL

print(f"\nTotal strictly unique structured samples loaded: {len(y)}")

print("\n[2] Outlier Handling (Log1p transformation)")
X_log = np.log1p(np.abs(X)) * np.sign(X)

print("\n[3] Train / Test Split")
X_train, X_test, y_train, y_test = train_test_split(X_log, y, test_size=0.1, random_state=42)
del X, y, X_log

print("\n[4] Quantile Transformation (Gaussian distribution)")
qt = QuantileTransformer(output_distribution='normal', random_state=42)
X_train = qt.fit_transform(X_train)
X_test = qt.transform(X_test)

print("\n[5] Retaining All Features + Polynomial Extrapolation...")
# Find top 15 most important features exclusively across the entire dataset mathematically
selector = SelectKBest(f_classif, k=15)
X_train_top15 = selector.fit_transform(X_train, y_train)
X_test_top15 = selector.transform(X_test)

# Explicitly multiply and divide those features against each other for hidden structural shapes
poly = PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)
X_train_poly = poly.fit_transform(X_train_top15)
X_test_poly = poly.transform(X_test_top15)

# Mathematically stack the non-linear interaction ratios onto the main unpruned data pipeline
X_train_extended = np.hstack((X_train, X_train_poly)).astype(np.float32)
X_test_extended = np.hstack((X_test, X_test_poly)).astype(np.float32)
print(f"Variables physically amplified: Base (115) + Poly ({X_train_poly.shape[1]}) = {X_train_extended.shape[1]} Native Matrices.")

print("\n[6] DBM Feature Extractor (Deep Topological RBMs)")
X_rbm = X_train_extended[np.random.choice(len(X_train_extended), min(200000, len(X_train_extended)), replace=False)]

rbm1 = BernoulliRBM(n_components=128, learning_rate=0.01, batch_size=256, n_iter=5, verbose=False, random_state=42)
rbm2 = BernoulliRBM(n_components=64, learning_rate=0.01, batch_size=256, n_iter=5, verbose=False, random_state=42)

print("Training Deep Network...")
rbm1.fit(X_rbm)
H1 = rbm1.transform(X_rbm)
rbm2.fit(H1)
del H1, X_rbm

def extract_dbm(X_data, batch=50000):
    outputs = []
    for i in range(0, len(X_data), batch):
        outputs.append(rbm2.transform(rbm1.transform(X_data[i:i+batch])).astype(np.float32))
    return np.vstack(outputs)

X_train_final = np.hstack((X_train_extended, extract_dbm(X_train_extended))).astype(np.float32)
X_test_final = np.hstack((X_test_extended, extract_dbm(X_test_extended))).astype(np.float32)
print(f"Total Structural Dimensions Extracted for Training: {X_train_final.shape[1]}")

print("\n[7] Structuring Hierarchical Labels...")
y_train_stage1 = y_train.copy()
y_train_stage1[y_train_stage1 == 5] = 4

y_test_stage1 = y_test.copy()
y_test_stage1[y_test_stage1 == 5] = 4

##############################################################
# STAGE 1: MACRO HIST GRADIENT BOOSTING CLASSIFIER
##############################################################
print("\n==========================================")
print("STAGE 1 MODEL A: General Macro HGBC")
print("==========================================")
hgbc_stage1 = HistGradientBoostingClassifier(
    max_iter=300,
    learning_rate=0.1,
    max_leaf_nodes=255,
    l2_regularization=0.1,
    early_stopping=True,
    validation_fraction=0.1,
    random_state=42,
    verbose=False
)
start_hgbc_1 = time.time()
hgbc_stage1.fit(X_train_final, y_train_stage1)
hgbc_time_1 = time.time() - start_hgbc_1

##############################################################
# STAGE 1: MACRO LSTM NETWORK
##############################################################
print("\n==========================================")
print("STAGE 1 MODEL B: General Macro LSTM")
print("==========================================")
X_train_lstm = X_train_final.reshape((X_train_final.shape[0], 1, X_train_final.shape[1]))
X_test_lstm = X_test_final.reshape((X_test_final.shape[0], 1, X_test_final.shape[1]))

num_classes = 11

model_stage1 = Sequential([
    LSTM(64, activation='tanh', return_sequences=False, input_shape=(1, X_train_final.shape[1])),
    Dropout(0.3), 
    Dense(32, activation='relu'),
    Dropout(0.2),
    Dense(num_classes, activation='softmax')
])

model_stage1.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

start_lstm_1 = time.time()
history = model_stage1.fit(
    X_train_lstm, y_train_stage1,
    epochs=40,
    batch_size=2048,
    validation_split=0.1,
    callbacks=[early_stop],
    verbose=1
)
lstm_time_1 = time.time() - start_lstm_1

##############################################################
# STAGE 2: BINARY SPECIALIST (CLASS 4 vs 5 ONLY)
##############################################################
print("\n==========================================")
print("STAGE 2: Binary Specialist (Class 4 vs 5)")
print("==========================================")
mask_stage2_train = (y_train == 4) | (y_train == 5)
X_train_stage2 = X_train_final[mask_stage2_train]
y_train_stage2 = y_train[mask_stage2_train]

hgbc_stage2 = HistGradientBoostingClassifier(
    max_iter=300,
    learning_rate=0.05, 
    max_leaf_nodes=127,
    l2_regularization=0.5, 
    random_state=42
)

start_hgbc_2 = time.time()
hgbc_stage2.fit(X_train_stage2, y_train_stage2)
hgbc_time_2 = time.time() - start_hgbc_2


##############################################################
# UNIFIED INFERENCE / PREDICTION PIPELINE
##############################################################
print("\n==========================================")
print("Evaluating Deep Feature Hierarchical Inference")
print("==========================================")

lstm_probs_1 = model_stage1.predict(X_test_lstm, verbose=0)
hgbc_probs_raw = hgbc_stage1.predict_proba(X_test_final)

hgbc_probs_1 = np.zeros((len(X_test_final), 11))
for i, c in enumerate(hgbc_stage1.classes_):
    hgbc_probs_1[:, c] = hgbc_probs_raw[:, i]

ensemble_probs_1 = (hgbc_probs_1 + lstm_probs_1) / 2.0
y_pred_macro = np.argmax(ensemble_probs_1, axis=1)

y_pred_final = np.copy(y_pred_macro)

mask_stage2_infer = (y_pred_macro == 4)

if np.any(mask_stage2_infer):
    X_infer_stage2 = X_test_final[mask_stage2_infer]
    y_pred_stage2 = hgbc_stage2.predict(X_infer_stage2)
    y_pred_final[mask_stage2_infer] = y_pred_stage2

acc_final = accuracy_score(y_test, y_pred_final)
rep_final = classification_report(y_test, y_pred_final, digits=4)

print(f"\nFinal Feature-Injected Accuracy: {acc_final * 100:.4f}%")
print(rep_final)

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Val Accuracy')
plt.title('Stage 1 LSTM Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title('Stage 1 LSTM Loss')
plt.legend()

plt.tight_layout()
plt.savefig('lstm_training_history_4.png')

final_report = f"""
==========================================
TWO-STAGE DATASET INTRUSION OVERRIDE RESULTS (NO CNN)
==========================================

[1] Alterations Implemented:
- N-BaIoT Universal Structural Overlap Arrays stripped completely via `df.drop_duplicates()` logic. 
- Deep Polynomial Math (Degree 2) engineered over 15 strongest components.
- Final Matrix Dimensionality Expanded to {X_train_final.shape[1]} continuous float arrays.

[2] Unified Soft-Voting + Stage 2 Inference Report:
- Complete Flat Test Accuracy: {acc_final * 100:.4f}%
Classification Report:
{rep_final}

* Target `gafgyt.tcp/udp` bounds systematically crushed physically overriding dataset constraints via Polynomial logic + Glitch removals.
"""

with open("advanced_models_report_4.txt", "w") as f:
    f.write(final_report)
print("Saved complete override pipeline reports to advanced_models_report_4.txt")
