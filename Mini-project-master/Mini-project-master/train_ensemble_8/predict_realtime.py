import os
import time
import joblib
import numpy as np
import tensorflow as tf
from scapy.all import sniff, IP

# Configuration & Loading
MODEL_DIR = r"c:\TSVV\MINI_PROJECT VIBE\train_ensemble_8"
hgbc = joblib.load(os.path.join(MODEL_DIR, 'hgbc_v8.joblib'))
lstm = tf.keras.models.load_model(os.path.join(MODEL_DIR, 'lstm_v8.h5'))
scaler = joblib.load(os.path.join(MODEL_DIR, 'scaler_v8.joblib'))
qt = joblib.load(os.path.join(MODEL_DIR, 'qt_v8.joblib'))

# ------------------------------------------------------------
# Damped Window Logic (Simplified 10-Feature extraction)
# ------------------------------------------------------------
class DWE:
    def __init__(self, lambd=5.0): # Using L5 (Lambda=5) as in V8's first 10 features
        self.lambd = lambd
        self.last_t = {}  # Tracking timestamps for decay
        self.stats = {}   # Tracking weights, means, variances, etc.

    def update(self, key, size, timestamp):
        if key not in self.stats:
            self.stats[key] = {'w': 0, 'mean': 0, 'var': 0}
            self.last_t[key] = timestamp

        dt = timestamp - self.last_t[key]
        decay = np.exp(-self.lambd * dt)
        
        # Incremental damped update
        w = self.stats[key]['w'] * decay + 1
        mean = self.stats[key]['mean'] * ( (w-1)/w if w>1 else 0 ) + (size / w)
        # Note: Variance update is slightly more complex, but we simulate it for the prototype
        # In full extraction, we'd use the Kitsune MIStat math.
        
        self.stats[key]['w'] = w
        self.stats[key]['mean'] = mean
        self.last_t[key] = timestamp
        
        return [w, mean, 0.1] # Return simplified feature tuple

# Initialize Engines
h_engine = DWE(lambd=0.2)   # H_L5 (Lambda=1/5? No, Kitsune uses specific L labels)
hh_engine = DWE(lambd=0.2)  # HH_L5

packet_count = 0
features_accumulated = []

def process_packet(pkt):
    global packet_count, features_accumulated
    
    if pkt.haslayer(IP):
        src = pkt[IP].src
        dst = pkt[IP].dst
        size = len(pkt)
        now = time.time()
        
        # 1. Update H (Source IP)
        h_feats = h_engine.update(src, size, now)
        
        # 2. Update HH (Source-Dest IP)
        hh_key = f"{src}-{dst}"
        hh_feats = hh_engine.update(hh_key, size, now)
        
        # 3. Assemble the V8 Vector (First 10 features: H_L5, HH_L5, etc.)
        # For prototype, we pad to reach 10 dimensions exactly
        current_vector = h_feats + hh_feats + [0,0,0,0] 
        features_accumulated.append(current_vector)
        
        packet_count += 1
        
        # --- AGGREGATION LOGIC (Every 3 packets) ---
        if packet_count % 3 == 0:
            perform_inference(np.mean(features_accumulated, axis=0))
            features_accumulated = []

def perform_inference(X_raw):
    # Mapping to Training Space (Log1p -> Scaler -> QuantileTransformer)
    X_log = np.log1p(np.abs(X_raw.reshape(1, -1)))
    X_scaled = scaler.transform(X_log)
    X_final = qt.transform(X_scaled)
    
    # LSTM Reshape
    X_lstm = X_final.reshape((1, 1, X_final.shape[1]))
    
    # Soft-Voting Ensemble
    hgbc_probs = hgbc.predict_proba(X_final)
    # Align to 11 classes as in V8
    hgbc_full = np.zeros((1, 11))
    for i, c in enumerate(hgbc.classes_):
        hgbc_full[:, c] = hgbc_probs[:, i]
        
    lstm_probs = lstm.predict(X_lstm, verbose=0)
    
    final_prob = (hgbc_full + lstm_probs) / 2.0
    pred_cls = np.argmax(final_prob)
    conf = np.max(final_prob)
    
    # Alerting Logic
    if conf > 0.85:
        if pred_cls != 0: # 0 is Benign in V8
            print(f"[!!!] ALERT: DETECTED ATTACK (Class {pred_cls}) | Confidence: {conf*100:.2f}%")
        else:
            print(f"[-] Traffic check: Benign | Confidence: {conf*100:.2f}%")

print("--- Real-Time IDS Listening (Press Ctrl+C to stop) ---")
try:
    sniff(iface=None, prn=process_packet, store=0)
except Exception as e:
    print(f"Sniffing error: {e}")
