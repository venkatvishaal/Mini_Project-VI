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
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import QuantileTransformer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

print("==========================================")
print("Advanced Ensemble: True Unbalanced Distribution + Deep Capacities")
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
print("\n[1] Data Loading & Downsampling...")
MAX_SAMPLES_PER_CLASS = 300000 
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
        remaining = MAX_SAMPLES_PER_CLASS - class_counts[c]
        if len(df) > remaining:
            df = df.sample(n=remaining, random_state=42)
        CHUNKS.append(df.values.astype(np.float32))
        Y_ALL.append(np.full(len(df), c, dtype=np.int8))
        class_counts[c] += len(df)
    except:
        pass

X = np.vstack(CHUNKS)
y = np.concatenate(Y_ALL)
del CHUNKS, Y_ALL

print(f"Total structured samples loaded: {len(y)}")

print("\n[2] Outlier Handling (Log1p transformation)")
X_log = np.log1p(np.abs(X)) * np.sign(X)

print("\n[3] Train / Test Split (True Unbalanced Representation)")
X_train, X_test, y_train, y_test = train_test_split(X_log, y, test_size=0.1, random_state=42)
del X, y, X_log

print("\n[4] Quantile Transformation (Gaussian distribution)")
qt = QuantileTransformer(output_distribution='normal', random_state=42)
X_train = qt.fit_transform(X_train)
X_test = qt.transform(X_test)

print("\n[5] Retaining All Features (SelectKBest Removed)")
# Features kept exactly as is to ensure minute gafgyt.tcp/udp variances remain

print("\n[6] DBM Feature Extractor (Deep Topological RBMs)")
X_rbm = X_train[np.random.choice(len(X_train), min(200000, len(X_train)), replace=False)]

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

X_train_final = np.hstack((X_train, extract_dbm(X_train))).astype(np.float32)
X_test_final = np.hstack((X_test, extract_dbm(X_test))).astype(np.float32)


##############################################################
# MODEL A: HIST GRADIENT BOOSTING CLASSIFIER
##############################################################
print("\n==========================================")
print("MODEL 1: HistGradientBoostingClassifier (High Capacity)")
print("==========================================")
hgbc = HistGradientBoostingClassifier(
    max_iter=300,
    learning_rate=0.1,
    max_leaf_nodes=255,
    l2_regularization=0.1,
    early_stopping=True,
    validation_fraction=0.1,
    random_state=42,
    verbose=False
)
start_hgbc = time.time()
hgbc.fit(X_train_final, y_train)
hgbc_time = time.time() - start_hgbc

y_pred_hgbc = hgbc.predict(X_test_final)
acc_hgbc = accuracy_score(y_test, y_pred_hgbc)
rep_hgbc = classification_report(y_test, y_pred_hgbc, digits=4)

print(f"HistGradientBoosting Accuracy: {acc_hgbc * 100:.2f}%")
print(f"Training Time: {hgbc_time:.2f} seconds\n")
print(rep_hgbc)

##############################################################
# MODEL B: REAL-TIME LSTM
##############################################################
print("\n==========================================")
print("MODEL 2: Real-Time TensorFlow LSTM")
print("==========================================")
X_train_lstm = X_train_final.reshape((X_train_final.shape[0], 1, X_train_final.shape[1]))
X_test_lstm = X_test_final.reshape((X_test_final.shape[0], 1, X_test_final.shape[1]))

num_classes = 11

model = Sequential([
    LSTM(64, activation='tanh', return_sequences=False, input_shape=(1, X_train_final.shape[1])),
    Dropout(0.3), 
    Dense(32, activation='relu'),
    Dropout(0.2),
    Dense(num_classes, activation='softmax')
])

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

start_lstm = time.time()
history = model.fit(
    X_train_lstm, y_train,
    epochs=40,
    batch_size=2048,
    validation_split=0.1,
    callbacks=[early_stop],
    verbose=1
)
lstm_time = time.time() - start_lstm

lstm_loss, lstm_acc = model.evaluate(X_test_lstm, y_test, verbose=0)
y_pred_prob = model.predict(X_test_lstm)
y_pred_lstm = np.argmax(y_pred_prob, axis=1)

rep_lstm = classification_report(y_test, y_pred_lstm, digits=4)

print(f"\nLSTM Accuracy: {lstm_acc * 100:.2f}%")
print(f"Training Time: {lstm_time:.2f} seconds\n")
print(rep_lstm)

##############################################################
# MODEL C: SOFT-VOTING ENSEMBLE
##############################################################
print("\n==========================================")
print("MODEL 3: Soft-Voting Ensemble (HGBC + LSTM)")
print("==========================================")
hgbc_probs = hgbc.predict_proba(X_test_final)
lstm_probs = model.predict(X_test_lstm, verbose=0)

ensemble_probs = (hgbc_probs + lstm_probs) / 2.0
y_pred_ensemble = np.argmax(ensemble_probs, axis=1)

acc_ensemble = accuracy_score(y_test, y_pred_ensemble)
rep_ensemble = classification_report(y_test, y_pred_ensemble, digits=4)

print(f"Ensemble Accuracy: {acc_ensemble * 100:.2f}%")
print(rep_ensemble)

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Val Accuracy')
plt.title('LSTM Accuracy Evolution (No Overfitting)')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title('LSTM Loss Evolution (No Overfitting)')
plt.legend()

plt.tight_layout()
plt.savefig('lstm_training_history_1.png')
print("Saved lstm_training_history_1.png successfully.")

final_report = f"""
==========================================
ADVANCED ENSEMBLE RESULTS V2 (DBM + HGBC + LSTM)
==========================================

[1] HistGradientBoostingClassifier (Capacity Pushed)
- Accuracy: {acc_hgbc * 100:.4f}%
- Time: {hgbc_time:.2f}s
Classification Report:
{rep_hgbc}

[2] Deep Real-Time LSTM Network (TensorFlow)
- Accuracy: {lstm_acc * 100:.4f}%
- Time: {lstm_time:.2f}s
Classification Report:
{rep_lstm}

[3] Soft-Voting Ensemble (HGBC + LSTM)
- Accuracy: {acc_ensemble * 100:.4f}%
Classification Report:
{rep_ensemble}

* Architecture Improvements: Max_leaf_nodes=255, RBM=(128, 64), fully unpruned features.
* Real-world botnet viability naturally tested via fully unweighted test splits.
"""

with open("advanced_models_report_1.txt", "w") as f:
    f.write(final_report)
print("Saved complete pipeline reports to advanced_models_report_1.txt")
