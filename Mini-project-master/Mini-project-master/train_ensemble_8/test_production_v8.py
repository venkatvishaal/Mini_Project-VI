import os
import time
import pandas as pd
import numpy as np
import tensorflow as tf
from scapy.all import IP
from ids_engine_v8 import ProductionIDSEngine

# Configuration
SAMPLE_SIZE = 1000 # Test 333 windows (1000 packets)

print(f"--- IDS V8 Production Integration Test (1000-Packet Run) ---")

# Mock Scapy Packet Object 
class MockPacket:
    def __init__(self, size, src, dst):
        self.size = size
        self.src_ip = src
        self.dst_ip = dst
        self.layers = [IP]
    def haslayer(self, layer): return layer in self.layers
    def __getitem__(self, val): 
        class IPLayer:
            def __init__(self, s, d):
                self.src = s
                self.dst = d
        return IPLayer(self.src_ip, self.dst_ip)
    def __len__(self): return self.size

engine = ProductionIDSEngine()

try:
    print(f"\n[+] Simulating 1000 packets of Mirai UDP (60 bytes each)...")
    src_ip = "192.168.1.100"
    dst_ip = "8.8.8.8"
    
    for i in range(SAMPLE_SIZE):
        mock_pkt = MockPacket(60, src_ip, dst_ip)
        engine.process_packet(mock_pkt)
        
        if (i+1) % 500 == 0:
            print(f"\n[*] Status: {i+1} packets processed.")
            
    print("\n\n--- Integration Test Complete ---")

except Exception as e:
    print(f"Integration Failure: {e}")
    import traceback
    traceback.print_exc()
