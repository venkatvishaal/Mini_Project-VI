import os
import time
import glob
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import RobustScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

print("==========================================")
print("FINAL DEPLOYMENT: Full Feature Random Forest")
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
print("\n[1] Data Loading...")
MAX_SAMPLES_PER_CLASS = 20000 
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

print(f"\nTotal balanced samples loaded: {len(y)}")

print("\n[2] Outlier Handling & Scaling")
X_log = np.log1p(np.abs(X)) * np.sign(X)
X_train, X_test, y_train, y_test = train_test_split(X_log, y, test_size=0.1, stratify=y, random_state=42)
del X, y, X_log

robust = RobustScaler()
X_train = robust.fit_transform(X_train)
X_test = robust.transform(X_test)

mm = MinMaxScaler()
X_train = mm.fit_transform(X_train)
X_test = mm.transform(X_test)

# NO SELECT-K-BEST! Use all 115 features so nothing overlaps!

print("\n==========================================")
print("TRAINING RANDOM FOREST")
print("==========================================")
rf = RandomForestClassifier(n_estimators=100, max_depth=None, random_state=42, n_jobs=-1)

start_rf = time.time()
rf.fit(X_train, y_train)
rf_time = time.time() - start_rf

y_pred = rf.predict(X_test)
acc = accuracy_score(y_test, y_pred)
rep = classification_report(y_test, y_pred, digits=4)

print(f"Final Test Accuracy: {acc * 100:.2f}%")
print(f"Training Time: {rf_time:.2f} seconds\n")
print(rep)

with open("perfect_accuracy_report2.txt", "w") as f:
    f.write(f"Accuracy: {acc * 100:.2f}%\n" + rep)
