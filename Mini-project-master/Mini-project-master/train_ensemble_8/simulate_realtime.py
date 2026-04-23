import os
import time
import pandas as pd
import numpy as np

# Import the core logic from the detector script
# (Assumes predict_realtime.py is in the same folder)
from predict_realtime import h_engine, hh_engine, perform_inference

# Configuration
TEST_FILE = r"C:\TSVV\MINI_PROJECT VIBE\1.mirai.udp.csv"
SAMPLE_SIZE = 300 # Test 100 windows (3 packets each)

print(f"--- Real-Time IDS Simulation: Starting Test on {os.path.basename(TEST_FILE)} ---")

try:
    # 1. Load a raw attack sample
    df = pd.read_csv(TEST_FILE, nrows=SAMPLE_SIZE)
    X_raw = df.values.astype(np.float32)
    
    packet_count = 0
    features_accumulated = []
    
    # 2. Simulate packet-by-packet ingestion
    for i in range(len(X_raw)):
        # Simulate raw packet size (using first column as a proxy for size if needed)
        # N-BaIoT features are already stats, so we simulate the "packet size" as 60 bytes
        size = 60 
        now = time.time()
        src = "192.168.1.100" # Simulated local IoT device
        dst = "8.8.8.8"
        
        # Update Damped Stats
        h_feats = h_engine.update(src, size, now)
        hh_key = f"{src}-{dst}"
        hh_feats = hh_engine.update(hh_key, size, now)
        
        # Assemble the 10-feature vector
        current_vector = h_feats + hh_feats + [0,0,0,0]
        features_accumulated.append(current_vector)
        
        packet_count += 1
        
        # 3. Every 3rd packet: TRIGGER INFERENCE
        if packet_count % 3 == 0:
            avg_vector = np.mean(features_accumulated, axis=0)
            print(f"[*] Processing Window {packet_count//3}... ", end="")
            perform_inference(avg_vector)
            features_accumulated = []
            
            # Simulate real network delay (50ms)
            time.sleep(0.05)
            
    print("\n--- Simulation Complete ---")

except Exception as e:
    print(f"Simulation Error: {e}")
