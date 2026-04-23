import os
import time
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2' 

from sklearn.neural_network import BernoulliRBM
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import RobustScaler, MinMaxScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

print("==========================================")
print("FINAL DEPLOYMENT: Full Real-World Baseline")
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
print("\n[1] Data Loading (Real-World Unbalanced Proportions)...")
np.random.seed(42)

for f in files:
    base = os.path.basename(f)
    parts = base.split('.')
    cls_str = ".".join(parts[1:-1]) if len(parts) >= 3 else parts[1]
    
    if cls_str not in class_map: continue
    c = class_map[cls_str]
        
    try:
        df = pd.read_csv(f)
        df.dropna(inplace=True)
        # Use a 5% stratified random sample to replicate real-world distributions 
        # instantly while matching your original ~4.9M ratios precisely!
        df = df.sample(frac=0.05, random_state=42)
        CHUNKS.append(df.values.astype(np.float32))
        Y_ALL.append(np.full(len(df), c, dtype=np.int8))
    except (FileNotFoundError, pd.errors.EmptyDataError):
        pass

X = np.vstack(CHUNKS)
y = np.concatenate(Y_ALL)
del CHUNKS, Y_ALL

print(f"Total raw network packets loaded natively: {len(y)}")

print("\n[2] Outlier Handling (Log1p transformation)")
X_log = np.log1p(np.abs(X)) * np.sign(X)

print("\n[3] Train / Test Split")
X_train, X_test, y_train, y_test = train_test_split(X_log, y, test_size=0.1, stratify=y, random_state=42)
del X, y, X_log

print("\n[4] Robust Scaling & Mapping")
robust = RobustScaler()
X_train = robust.fit_transform(X_train)
X_test = robust.transform(X_test)

mm = MinMaxScaler()
X_train = mm.fit_transform(X_train)
X_test = mm.transform(X_test)

print("\n[5] Target Class Separator (SelectKBest=41)")
selector = SelectKBest(f_classif, k=41)
X_train = selector.fit_transform(X_train, y_train)
X_test = selector.transform(X_test)

print("\n[6] Feature Extractors (DBM)...")
X_rbm = X_train[np.random.choice(len(X_train), min(60000, len(X_train)), replace=False)]

rbm1 = BernoulliRBM(n_components=64, learning_rate=0.01, batch_size=256, n_iter=5, verbose=False, random_state=42)
rbm2 = BernoulliRBM(n_components=32, learning_rate=0.01, batch_size=256, n_iter=5, verbose=False, random_state=42)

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

print("\n==========================================")
print("PREDICTING REAL-WORLD TARGET (HGBC)")
print("==========================================")
hgbc = HistGradientBoostingClassifier(
    max_iter=200,
    learning_rate=0.1,
    max_leaf_nodes=63,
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

print(f"Real-World Test Accuracy: {acc_hgbc * 100:.2f}%")
print(f"Training Time: {hgbc_time:.2f} seconds\n")
print(rep_hgbc)

final_out = f"Final Achieved Accuracy: {acc_hgbc * 100:.2f}%\n"
with open("final_realworld_accuracy.txt", "w") as f:
    f.write(final_out + rep_hgbc)
print("Complete!")
