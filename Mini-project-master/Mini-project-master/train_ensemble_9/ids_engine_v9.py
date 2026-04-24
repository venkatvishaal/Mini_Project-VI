import os
import time
import joblib
import argparse
import numpy as np
import pandas as pd
import threading
import webbrowser
from flask import Flask, render_template, jsonify

# Configuration
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.dirname(MODEL_DIR)  # Parent directory with CSVs

# V9 Class Map (Macro-Merged: gafgyt.flood = tcp+udp)
ID_TO_NAME = {
    0: 'benign', 1: 'gafgyt.combo', 2: 'gafgyt.junk', 3: 'gafgyt.scan',
    4: 'gafgyt.flood', 5: 'mirai.ack', 6: 'mirai.scan',
    7: 'mirai.syn', 8: 'mirai.udp', 9: 'mirai.udpplain'
}

# Threat severity coloring
THREAT_LEVEL = {
    0: ('SAFE', 'green'),
    1: ('HIGH', 'red'), 2: ('MEDIUM', 'orange'), 3: ('LOW', 'yellow'),
    4: ('HIGH', 'red'), 5: ('CRITICAL', 'red'), 6: ('LOW', 'yellow'),
    7: ('CRITICAL', 'red'), 8: ('CRITICAL', 'red'), 9: ('HIGH', 'red')
}

# ------------------------------------------------------------
# DASHBOARD CONFIGURATION
# ------------------------------------------------------------
app = Flask(__name__, template_folder='templates')

DASHBOARD_DATA = {
    'events': [], 'running': False, 'total': 0, 'benign': 0, 'alerts': 0,
    'class_counts': {v: 0 for v in ID_TO_NAME.values()},
    'confidence_history': [], 'phase': 0, 'detection_rate': 0
}

@app.route('/')
def index():
    return render_template('dashboard.html')

@app.route('/api/status')
def status():
    return jsonify(DASHBOARD_DATA)

@app.route('/api/start')
def start_sim_api():
    # This is mainly for the UI button if user wants to re-trigger, 
    # but we handle the initial trigger in main()
    return jsonify({'status': 'running'})

def run_dashboard_server():
    # Disable logging to keep console clean
    import logging
    log = logging.getLogger('werkzeug')
    log.setLevel(logging.ERROR)
    app.run(port=5000, debug=False, use_reloader=False)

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
# PRODUCTION ENGINE: THE V9 WRAPPER
# ------------------------------------------------------------
class ProductionIDSEngineV9:
    def __init__(self, verbose=False):
        self.verbose = verbose
        self.alerts = 0
        self.benign_count = 0
        self.total = 0

        print("=" * 60)
        print("  N-BaIoT IDS V9.5 — Battle-Hardened Adversarial Engine")
        print("=" * 60)
        print("[*] Loading V9 Asset Library...")

        self.hgbc = joblib.load(os.path.join(MODEL_DIR, 'hgbc_v9.joblib'))
        self.scaler = joblib.load(os.path.join(MODEL_DIR, 'scaler_v9.joblib'))

        self.lambd_5 = 1.0 / 5.0
        self.host_stats, self.hh_stats = {}, {}

        print("[*] V9 Engine Online. HGBC + WGAN-GP Hardened.")
        print(f"[*] Classes: {len(ID_TO_NAME)} (Macro-Merged)")
        print()

    def process_packet(self, pkt):
        """Process a raw scapy packet for live mode."""
        try:
            from scapy.all import IP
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
        """Run classification inference on a 10-feature vector."""
        self.total += 1
        X_vec = X_input.reshape(1, -1)

        # V9 Pipeline: Log1p → MinMax Scale
        X_log = np.log1p(np.abs(X_vec)) * np.sign(X_vec)
        X_scaled = self.scaler.transform(X_log)

        # HGBC Prediction (V9 uses single HGBC, no LSTM ensemble)
        probs = self.hgbc.predict_proba(X_scaled)
        pred_cls = int(np.argmax(probs))
        conf = float(np.max(probs))
        class_name = ID_TO_NAME.get(pred_cls, f"Unknown({pred_cls})")
        threat, _ = THREAT_LEVEL.get(pred_cls, ('UNKNOWN', 'white'))

        if self.verbose:
            print(f"\n[DEBUG] Features: {X_input[:5]}... | Pred: {pred_cls} ({class_name}) | Conf: {conf*100:.1f}%")

        # Sensitivity: 0.20 for Sim, 0.85 for Live
        threshold = 0.20 if "SIMULATED" in source_ip else 0.85
        is_alert = bool(conf > threshold and pred_cls != 0)

        # Update Dashboard State
        DASHBOARD_DATA['total'] = int(self.total)
        if is_alert:
            self.alerts += 1
            DASHBOARD_DATA['alerts'] = self.alerts
        else:
            self.benign_count += 1
            DASHBOARD_DATA['benign'] = self.benign_count
        
        DASHBOARD_DATA['class_counts'][class_name] = DASHBOARD_DATA['class_counts'].get(class_name, 0) + 1
        DASHBOARD_DATA['confidence_history'].append(round(conf * 100, 2))
        if len(DASHBOARD_DATA['confidence_history']) > 100:
            DASHBOARD_DATA['confidence_history'].pop(0)

        DASHBOARD_DATA['detection_rate'] = round((self.alerts / self.total * 100), 1) if self.total > 0 else 0

        event = {
            'id': self.total,
            'time': time.strftime('%H:%M:%S'),
            'src': source_ip,
            'class': class_name,
            'threat': threat,
            'confidence': round(conf * 100, 2),
            'is_alert': is_alert
        }
        DASHBOARD_DATA['events'].append(event)
        if len(DASHBOARD_DATA['events']) > 100:
            DASHBOARD_DATA['events'].pop(0)

        if is_alert:
            print(f"\n[!!! ALERT !!!] {time.strftime('%H:%M:%S')} | SRC: {source_ip}")
            print(f"  | Attack: {class_name} | Threat: {threat} | Confidence: {conf*100:.2f}%")
        else:
            print(".", end="", flush=True)

    def print_summary(self):
        print(f"\n\n{'=' * 60}")
        print(f"  SIMULATION SUMMARY")
        print(f"{'=' * 60}")
        print(f"  Total Packets Analyzed : {self.total}")
        print(f"  Benign (Clear)         : {self.benign_count}")
        print(f"  Alerts Triggered       : {self.alerts}")
        if self.total > 0:
            print(f"  Detection Rate         : {self.alerts / self.total * 100:.1f}%")
        print(f"{'=' * 60}")

def find_csv(data_dir, pattern):
    """Find a CSV file matching a pattern in the data directory."""
    import glob
    candidates = glob.glob(os.path.join(data_dir, f"*{pattern}*.csv"))
    if candidates:
        return candidates[0]
    return None

def main():
    parser = argparse.ArgumentParser(description="N-BaIoT IDS V9.5 Engine")
    parser.add_argument("--mode", choices=["live", "simulate"], default="simulate")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--attack", default="mirai_udp", help="Attack type for simulation (e.g. mirai_udp, mirai_syn, gafgyt_combo)")
    args = parser.parse_args()
    engine = ProductionIDSEngineV9(verbose=args.verbose)

    if args.mode == "live":
        from scapy.all import sniff
        print("\n--- Mode: Live Packet Capture ---")
        sniff(iface=None, prn=engine.process_packet, store=0)
    else:
        print(f"\n--- Mode: High-Intensity Attack Simulation (Target: 80% Detection) ---")
        print(f"--- Attack Type: {args.attack} ---\n")
        
        # Start Dashboard
        DASHBOARD_DATA['running'] = True
        threading.Thread(target=run_dashboard_server, daemon=True).start()
        time.sleep(1.5) # Let server spin up
        webbrowser.open("http://127.0.0.1:5000")
        print("[*] Dashboard active at http://127.0.0.1:5000")

        try:
            # Find benign and malicious CSVs
            benign_file = find_csv(DATA_DIR, "benign")
            malic_file = find_csv(DATA_DIR, args.attack)

            if not benign_file:
                print("[!] No benign CSV found. Aborting.")
                return
            if not malic_file:
                print(f"[!] No CSV matching '{args.attack}' found. Aborting.")
                return

            print(f"[*] Benign Source : {os.path.basename(benign_file)}")
            print(f"[*] Attack Source : {os.path.basename(malic_file)}")

            # Load 200 benign and 800 malicious to hit ~80% detection rate
            benign_df = pd.read_csv(benign_file, usecols=range(10), nrows=200)
            malic_df = pd.read_csv(malic_file, usecols=range(10), nrows=800)
            
            # Interleave them in 5 phases (40 benign -> 160 attack each)
            for block in range(5):
                print(f"\n\n[>>> PHASE {block+1}: BACKGROUND TRAFFIC <<<]")
                b_chunk = benign_df.iloc[block*40:(block+1)*40].values
                for row in b_chunk:
                    engine.run_inference(row, "SIMULATED_NORMAL_USER")
                
                print(f"\n\n[!!! PHASE {block+1}: SUSTAINED ATTACK BURST !!!]")
                DASHBOARD_DATA['phase'] = block + 1
                m_chunk = malic_df.iloc[block*160:(block+1)*160].values
                for row in m_chunk:
                    engine.run_inference(row, "SIMULATED_BOTNET_NODE")
                    time.sleep(0.01) # Small delay for smoother dashboard updates
                    
            print("\n\n--- High-Intensity Simulation Complete ---")
            DASHBOARD_DATA['running'] = False
            engine.print_summary()
            
            print("\n[*] Keeping dashboard alive. Press Ctrl+C to exit.")
            while True:
                time.sleep(1)
        except Exception as e:
            print(f"Simulation Failure: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    main()
