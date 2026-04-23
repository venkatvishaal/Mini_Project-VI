import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow as tf
from sklearn.preprocessing import label_binarize
from sklearn.metrics import roc_curve, auc
import joblib

DATA_PATH = r"C:\TSVV\MINI_PROJECT VIBE"
MODEL_DIR = r"c:\TSVV\MINI_PROJECT VIBE\train_ensemble_8"

class_map = {
    'benign': 0, 'gafgyt.combo': 1, 'gafgyt.junk': 2, 'gafgyt.scan': 3,
    'gafgyt.tcp': 4, 'gafgyt.udp': 5, 'mirai.ack': 6, 'mirai.scan': 7,
    'mirai.syn': 8, 'mirai.udp': 9, 'mirai.udpplain': 10
}
reverse_map = {v: k for k, v in class_map.items()}

files = glob.glob(os.path.join(DATA_PATH, "*.csv"))

CHUNKS = []
Y_ALL = []
print("[*] Loading subset of data for ROC evaluation...")
MAX_TEST_SAMPLES = 1000
class_counts = {k: 0 for k in range(11)}

np.random.seed(99)  # Different seed from train just in case

for f in files:
    base = os.path.basename(f)
    parts = base.split('.')
    cls_str = ".".join(parts[1:-1]) if len(parts) >= 3 else parts[1]
    if cls_str not in class_map:
        continue
    c = class_map[cls_str]
    if class_counts[c] >= MAX_TEST_SAMPLES:
        continue
    try:
        df = pd.read_csv(f)
        df.dropna(inplace=True)
        remaining = MAX_TEST_SAMPLES - class_counts[c]
        if len(df) > remaining:
            df = df.sample(n=remaining, random_state=99)
        CHUNKS.append(df.values.astype(np.float32))
        Y_ALL.append(np.full(len(df), c, dtype=np.int8))
        class_counts[c] += len(df)
    except Exception as e:
        print(f"Error loading {f}: {e}")

X = np.vstack(CHUNKS)
y = np.concatenate(Y_ALL)

# In train_advanced_ensemble_8.py, Class 5 is merged into 4
y[y == 5] = 4

print("[*] Preprocessing...")
X_log = np.log1p(np.abs(X)) * np.sign(X)
X_log = X_log[:, :10]

print("[*] Loading V8 Ensemble Models...")
hgbc = joblib.load(os.path.join(MODEL_DIR, 'hgbc_v8.joblib'))
lstm = tf.keras.models.load_model(os.path.join(MODEL_DIR, 'lstm_v8.h5'))
scaler = joblib.load(os.path.join(MODEL_DIR, 'scaler_v8.joblib'))
qt = joblib.load(os.path.join(MODEL_DIR, 'qt_v8.joblib'))

X_scaled = scaler.transform(X_log)
X_final = qt.transform(X_scaled).astype(np.float32)

print("[*] Running Inference...")
X_test_lstm = X_final.reshape((X_final.shape[0], 1, X_final.shape[1]))
lstm_probs = lstm.predict(X_test_lstm, verbose=0)

hgbc_probs_raw = hgbc.predict_proba(X_final)
hgbc_probs = np.zeros((len(X_final), 11))
for i, c in enumerate(hgbc.classes_):
    hgbc_probs[:, c] = hgbc_probs_raw[:, i]

ensemble_probs = (lstm_probs + hgbc_probs) / 2.0

# Calculate ROC curve and ROC area for each class
n_classes = 11
y_bin = label_binarize(y, classes=range(n_classes))

fpr = dict()
tpr = dict()
roc_auc = dict()

for i in range(n_classes):
    # Class 5 is perfectly merged into 4, so no items for 5 exists. Skip it to avoid errors.
    if np.sum(y_bin[:, i]) == 0:
        continue
    fpr[i], tpr[i], _ = roc_curve(y_bin[:, i], ensemble_probs[:, i])
    roc_auc[i] = auc(fpr[i], tpr[i])

print("[*] Plotting ROC Curves...")
plt.figure(figsize=(10, 8))
colors = ['blue', 'green', 'red', 'cyan', 'magenta', 'yellow', 'black', 'orange', 'purple', 'brown', 'pink']

for i in range(n_classes):
    if i not in fpr:
        continue
    plt.plot(fpr[i], tpr[i], color=colors[i % len(colors)], lw=2,
             label='ROC curve of class {0} (area = {1:0.4f})'.format(reverse_map[i], roc_auc[i]))

plt.plot([0, 1], [0, 1], 'k--', lw=2)
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Multi-Class Receiver Operating Characteristic (ROC) - Optimized Validation Pipeline')
plt.legend(loc="lower right", fontsize='small')
plt.grid(True, alpha=0.3)

save_path = os.path.join(MODEL_DIR, "roc_curve_v8.png")
plt.tight_layout()
plt.savefig(save_path, dpi=300)
print(f"[+] ROC curve saved successfully to: {save_path}")
