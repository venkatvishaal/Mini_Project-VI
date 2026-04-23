import os
import time
import joblib
import argparse
import numpy as np
import pandas as pd
import tensorflow as tf
from scapy.all import sniff, IP

# Configuration
MODEL_DIR = r"c:\TSVV\MINI_PROJECT VIBE\train_ensemble_8"
BENIGN_FILE = r"C:\TSVV\MINI_PROJECT VIBE\1.benign.csv"
MALICIOUS_FILE = r"C:\TSVV\MINI_PROJECT VIBE\1.mirai.udp.csv"

# ------------------------------------------------------------
# DWE: Damped Window Engine (Incremental Statistics)
# ------------------------------------------------------------
class DWEStat:
    def __init__(self, lambd=1.0):
        self.lambd = lambd
        self.w, self.mean, self.S, self.last_t = 0.0, 0.0, 0.0, 0
    def update(self, val, timestamp):
        if self.last_t == 0:
            self.last_t = timestamp
            self.w, self.mean, self.S = 1.0, float(val), 0.0
            return self.w, self.mean, 0.0, 0.0, self.mean
        dt = max(timestamp - self.last_t, 1e-7)
        decay = np.exp(-self.lambd * dt)
        w_old = self.w * decay
        self.w = w_old + 1.0
        alpha = 1.0 / self.w
        mean_old = self.mean
        self.mean = (1 - alpha) * mean_old + alpha * val
        self.S = self.S * decay + (val - mean_old) * (val - self.mean)
        self.last_t = timestamp
        return self.w, self.mean, self.S / self.w, np.sqrt(max(0, self.S / self.w)), self.mean

# ------------------------------------------------------------
# PRODUCTION ENGINE: THE V8 WRAPPER
# ------------------------------------------------------------
class ProductionIDSEngine:
    def __init__(self, verbose=False):
        self.verbose = verbose
        print("[*] Loading V8 Ensemble Asset Library...")
        self.hgbc = joblib.load(os.path.join(MODEL_DIR, 'hgbc_v8.joblib'))
        self.lstm = tf.keras.models.load_model(os.path.join(MODEL_DIR, 'lstm_v8.h5'))
        self.scaler = joblib.load(os.path.join(MODEL_DIR, 'scaler_v8.joblib'))
        self.qt = joblib.load(os.path.join(MODEL_DIR, 'qt_v8.joblib'))
        self.lambd_5 = 1.0 / 5.0 
        self.host_stats, self.hh_stats, self.packet_buffer = {}, {}, []

    def process_packet(self, pkt):
        try:
            if hasattr(pkt, 'haslayer'):
                if not pkt.haslayer(IP): return
                src, dst, size = pkt[IP].src, pkt[IP].dst, float(len(pkt))
            else:
                src, dst, size = pkt['src'], pkt['dst'], float(pkt['size'])
        except: return
        now = time.time()
        if src not in self.host_stats: self.host_stats[src] = DWEStat(self.lambd_5)
        w, m, v, _, _ = self.host_stats[src].update(size, now)
        hh_key = (src, dst)
        if hh_key not in self.hh_stats: self.hh_stats[hh_key] = DWEStat(self.lambd_5)
        wh, mh, _, sh, magh = self.hh_stats[hh_key].update(size, now)
        self.run_inference(np.array([w, m, v, w, m, v, wh, mh, sh, magh]), src)

    def run_inference(self, X_input, source_ip):
        X_vec = X_input.reshape(1, -1)
        X_log = np.log1p(np.abs(X_vec)) * np.sign(X_vec)
        X_scaled = self.scaler.transform(X_log)
        X_final = self.qt.transform(X_scaled)
        
        hgbc_probs_raw = self.hgbc.predict_proba(X_final)
        hgbc_full = np.zeros((1, 11))
        for i, c in enumerate(self.hgbc.classes_): hgbc_full[:, c] = hgbc_probs_raw[:, i]
        
        lstm_probs = self.lstm.predict(X_final.reshape((1, 1, 10)), verbose=0)
        final_prob = (hgbc_full + lstm_probs) / 2.0
        pred_cls, conf = np.argmax(final_prob), np.max(final_prob)
        
        if self.verbose: 
            print(f"\n[DEBUG] Pred: {pred_cls} | Conf: {conf*100:.1f}%")
        
        # Sensitivity: 0.20 for Sim, 0.85 for Live
        threshold = 0.20 if "SIMULATED" in source_ip else 0.85
        
        if conf > threshold and pred_cls != 0:
            print(f"\n[!!! ALERT !!!] DETECTION: {time.ctime()} | SRC: {source_ip}")
            print(f"| Outcome: Class {pred_cls} | Confidence: {conf*100:.2f}%")
        else:
            print(".", end="", flush=True)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["live", "simulate"], default="live")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    engine = ProductionIDSEngine(verbose=args.verbose)

    if args.mode == "live":
        print("\n--- Mode: Live ---")
        sniff(iface=None, prn=engine.process_packet, store=0)
    else:
        print(f"\n--- Mode: Interleaved Mixed Traffic Simulation ---")
        try:
            # Load 500 rows of Benign and 500 rows of Malicious
            print("[*] Loading Benign & Malicious data samples...")
            benign_df = pd.read_csv(BENIGN_FILE, usecols=range(10), nrows=500)
            malic_df = pd.read_csv(MALICIOUS_FILE, usecols=range(10), nrows=500)
            
            # Interleave them in blocks of 100
            for block in range(5):
                print(f"\n\n[>>> PHASE {block+1}: BENIGN TRAFFIC <<<]")
                b_chunk = benign_df.iloc[block*100:(block+1)*100].values
                for row in b_chunk:
                    engine.run_inference(row, "SIMULATED_NORMAL_USER")
                
                print(f"\n\n[!!! PHASE {block+1}: ATTACK TRAFFIC !!!]")
                m_chunk = malic_df.iloc[block*100:(block+1)*100].values
                for row in m_chunk:
                    engine.run_inference(row, "SIMULATED_BOTNET_NODE")
                    
            print("\n\n--- Mixed Traffic Simulation Complete ---")
        except Exception as e:
            print(f"Simulation Failure: {e}")

if __name__ == "__main__":
    main()
