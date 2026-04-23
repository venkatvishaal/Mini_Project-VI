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
print("DBM + MONA IDS (Robust Preprocessing)")
print("==========================================")

DATA_PATH = r"C:\TSVV\MINI_PROJECT VIBE"

# Mapping words to classes based on default N-BaIoT splits
class_map = {
    'benign': 0,
    'gafgyt.combo': 1,
    'gafgyt.junk': 2,
    'gafgyt.scan': 3,
    'gafgyt.tcp': 4,
    'gafgyt.udp': 5,
    'mirai.ack': 6,
    'mirai.scan': 7,
    'mirai.syn': 8,
    'mirai.udp': 9,
    'mirai.udpplain': 10
}

files = glob.glob(os.path.join(DATA_PATH, "*.csv"))

# To avoid massive memory usage and speed up, we'll limit the samples per class.
# The original dataset is very redundant. 
CHUNKS = []
Y_ALL = []

print("Data Loading & Label Creation...")
# We implement undersampling directly during reading to save memory and balance classes roughly
MAX_SAMPLES_PER_CLASS = 150000 

class_counts = {k: 0 for k in range(11)}

np.random.seed(42)

for f in files:
    # identify class
    base = os.path.basename(f)
    # Expected format: "1.benign.csv" or "2.gafgyt.tcp.csv"
    parts = base.split('.')
    if len(parts) >= 3:
        cls_str = ".".join(parts[1:-1])
    else:
        cls_str = parts[1] # e.g. benign
    
    if cls_str not in class_map:
        continue
    c = class_map[cls_str]
    
    if class_counts[c] >= MAX_SAMPLES_PER_CLASS:
        continue # Already enough samples for this class
        
    try:
        df = pd.read_csv(f)
        
        # Some rows could be completely empty or NaN
        df.dropna(inplace=True)
        
        # Limit rows if it exceeds
        remaining = MAX_SAMPLES_PER_CLASS - class_counts[c]
        if len(df) > remaining:
            df = df.sample(n=remaining, random_state=42)
            
        CHUNKS.append(df.values.astype(np.float32))
        Y_ALL.append(np.full(len(df), c, dtype=np.int8))
        
        class_counts[c] += len(df)
    except Exception as e:
        print(f"Failed to read {f}: {e}")

X = np.vstack(CHUNKS)
y = np.concatenate(Y_ALL)

del CHUNKS, Y_ALL

print(f"Total samples loaded: {len(y)}")
for k, v in class_counts.items():
    name = [name for name, val in class_map.items() if val == k][0]
    print(f"Class {k} ({name}): {v}")

print("\nMissing Values & Outlier Handling (Log1p transformation)")
# N-BaIoT has immense variances/covariance up to 10^17. 
# MinMax without Log1p compresses all minor variance to 0, which destroys classes 3 and 4!
# Log1p shrinks the extreme outliers naturally.
X_log = np.log1p(np.abs(X)) * np.sign(X) # Handle negative values if covariance is negative

print("\nTrain / Test Split (no data leakage)")
X_train, X_test, y_train, y_test = train_test_split(X_log, y, test_size=0.1, stratify=y, random_state=42)

# Save memory
del X, y, X_log

print("\nScaling Features (RobustScaler + MinMaxScaler)")
# Fit strictly on train to avoid data leakage
robust = RobustScaler()
X_train = robust.fit_transform(X_train)
X_test = robust.transform(X_test)

mm = MinMaxScaler()
X_train = mm.fit_transform(X_train)
X_test = mm.transform(X_test)

print("\nFeature Selection (selecting top 41)")
# This helps separate Class 3 and 4 cleanly
selector = SelectKBest(f_classif, k=41)
X_train = selector.fit_transform(X_train, y_train)
X_test = selector.transform(X_test)

print("Train shape:", X_train.shape)
print("Test shape:", X_test.shape)

print("\nReducing RBM training size")
MAX_RBM_SAMPLES = 200000
if len(X_train) > MAX_RBM_SAMPLES:
    idx = np.random.choice(len(X_train), MAX_RBM_SAMPLES, replace=False)
    X_rbm = X_train[idx]
else:
    X_rbm = X_train
    
print("RBM samples:", len(X_rbm))

print("\nInitializing DBM")
rbm1 = BernoulliRBM(
    n_components=64,
    learning_rate=0.01, # slightly higher learning rate
    batch_size=256,
    n_iter=5,
    verbose=True,
    random_state=42
)

rbm2 = BernoulliRBM(
    n_components=32,
    learning_rate=0.01,
    batch_size=256,
    n_iter=5,
    verbose=True,
    random_state=42
)

print("\nTraining RBM Layer 1...")
rbm1.fit(X_rbm)
H1 = rbm1.transform(X_rbm)

print("\nTraining RBM Layer 2...")
rbm2.fit(H1)
del H1, X_rbm

def extract_dbm_features(X_data, batch=50000):
    outputs = []
    for i in range(0, len(X_data), batch):
        chunk = X_data[i:i+batch]
        h1 = rbm1.transform(chunk)
        h2 = rbm2.transform(h1)
        outputs.append(h2.astype(np.float32))
    return np.vstack(outputs)

print("\nExtracting DBM features...")
X_train_dbm = extract_dbm_features(X_train)
X_test_dbm = extract_dbm_features(X_test)

print("\nCombining Original + DBM features")
X_train_final = np.hstack((X_train, X_train_dbm)).astype(np.float32)
X_test_final = np.hstack((X_test, X_test_dbm)).astype(np.float32)

print("Final feature size:", X_train_final.shape)
del X_train_dbm, X_test_dbm

print("\nInitializing MONA classifier (MLP)")
mona = MLPClassifier(
    hidden_layer_sizes=(128, 64),
    activation="relu",
    solver="adam",
    alpha=0.001, # L2 Penalty to avoid overfitting
    batch_size=256,
    learning_rate_init=0.001,
    max_iter=40,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=5,
    verbose=True,
    random_state=42
)

print("\nTraining MONA...")
start = time.time()
mona.fit(X_train_final, y_train)
train_time = time.time() - start

print("\nTesting IDS...")
y_pred = mona.predict(X_test_final)
accuracy = accuracy_score(y_test, y_pred)

print("\n==========================================")
print("IDS RESULTS")
print("==========================================")
print("Accuracy:", accuracy)

print("\nClassification Report")
report = classification_report(y_test, y_pred)
print(report)

print("\nTraining time:", round(train_time, 2), "seconds")

# Generate confusion matrix to verify no zeroes on 3 and 4
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(10, 8))
plt.imshow(cm, cmap='Blues')
plt.title("Confusion Matrix (DBM+MONA)")
plt.colorbar()
plt.xlabel("Predicted")
plt.ylabel("True")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
print("Saved confusion_matrix.png to disk")
