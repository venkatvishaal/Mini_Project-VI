import os
import time
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.neural_network import BernoulliRBM, MLPClassifier
from sklearn.preprocessing import RobustScaler, MinMaxScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

print("==========================================")
print("DBM + MONA IDS (Quick Evaluation)")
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
print("Data Loading & Label Creation...")
# Very small sample size to test pipeline and output cleanly
MAX_SAMPLES_PER_CLASS = 15000 
class_counts = {k: 0 for k in range(11)}
np.random.seed(42)

for f in files:
    base = os.path.basename(f)
    parts = base.split('.')
    cls_str = ".".join(parts[1:-1]) if len(parts) >= 3 else parts[1]
    
    if cls_str not in class_map:
        continue
    c = class_map[cls_str]
    if class_counts[c] >= MAX_SAMPLES_PER_CLASS:
        continue 
        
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

print(f"Total samples loaded: {len(y)}")

print("\nMissing Values & Outlier Handling (Log1p transformation)")
X_log = np.log1p(np.abs(X)) * np.sign(X)

print("\nTrain / Test Split")
X_train, X_test, y_train, y_test = train_test_split(X_log, y, test_size=0.1, stratify=y, random_state=42)
del X, y, X_log

print("\nScaling Features (RobustScaler + MinMaxScaler)")
robust = RobustScaler()
X_train = robust.fit_transform(X_train)
X_test = robust.transform(X_test)

mm = MinMaxScaler()
X_train = mm.fit_transform(X_train)
X_test = mm.transform(X_test)

print("\nFeature Selection (selecting top 41)")
selector = SelectKBest(f_classif, k=41)
X_train = selector.fit_transform(X_train, y_train)
X_test = selector.transform(X_test)

print("\nReducing RBM training size")
MAX_RBM_SAMPLES = 100000
if len(X_train) > MAX_RBM_SAMPLES:
    idx = np.random.choice(len(X_train), MAX_RBM_SAMPLES, replace=False)
    X_rbm = X_train[idx]
else:
    X_rbm = X_train

print("\nInitializing DBM")
rbm1 = BernoulliRBM(n_components=64, learning_rate=0.01, batch_size=256, n_iter=5, verbose=False, random_state=42)
rbm2 = BernoulliRBM(n_components=32, learning_rate=0.01, batch_size=256, n_iter=5, verbose=False, random_state=42)

print("\nTraining RBMs...")
rbm1.fit(X_rbm)
H1 = rbm1.transform(X_rbm)
rbm2.fit(H1)
del H1, X_rbm

def extract_dbm_features(X_data, batch=50000):
    outputs = []
    for i in range(0, len(X_data), batch):
        outputs.append(rbm2.transform(rbm1.transform(X_data[i:i+batch])).astype(np.float32))
    return np.vstack(outputs)

X_train_dbm = extract_dbm_features(X_train)
X_test_dbm = extract_dbm_features(X_test)

X_train_final = np.hstack((X_train, X_train_dbm)).astype(np.float32)
X_test_final = np.hstack((X_test, X_test_dbm)).astype(np.float32)

del X_train_dbm, X_test_dbm

print("\nInitializing MONA classifier (MLP)")
mona = MLPClassifier(hidden_layer_sizes=(128, 64), activation="relu", solver="adam", alpha=0.001, batch_size=256, learning_rate_init=0.001, max_iter=25, early_stopping=False, verbose=False, random_state=42)

print("\nTraining MONA...")
start = time.time()
mona.fit(X_train_final, y_train)
train_time = time.time() - start

print("\nTesting IDS...")
y_pred = mona.predict(X_test_final)
acc = accuracy_score(y_test, y_pred)
rep = classification_report(y_test, y_pred, digits=4)

final_text = f"==========================================\n"
final_text += f"DBM + MONA IDS (Quick Eval Output)\n"
final_text += f"==========================================\n"
final_text += f"Accuracy: {acc}\n"
final_text += f"Training time: {round(train_time, 2)} seconds\n\n"
final_text += "Classification Report:\n"
final_text += f"{rep}\n"

with open("final_report.txt", "w") as f:
    f.write(final_text)

print("Saved output to final_report.txt")
