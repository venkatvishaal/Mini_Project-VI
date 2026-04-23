# N-BaIoT IDS: Manual Attack Simulation & Verification Guide (V8)

This guide provides instructions for safely triggering the **Live IDS Production Engine** on your local network to verify its real-time detection and alerting capabilities.

---

## ⚠️ Safety & Compliance (CRITICAL)

> [!CAUTION]
> **NETWORK SAFETY**: Only perform these simulations on your **own local area network (LAN)**. 
> 
> **TARGET SELECTION**: Target only devices you own. **NEVER** target external IP addresses, public websites, or shared infrastructure. 

---

## Step 1: Prepare the IDS Machine (The "Target")

1.  Identify the **Local IP Address** of your IDS machine (e.g., `192.168.1.50`).
2.  Start the IDS Production Engine in **Live Mode**:
    ```powershell
    python "c:\TSVV\MINI_PROJECT VIBE\train_ensemble_8\ids_engine_v8.py" --mode live
    ```
    *(Note: Ensure you are running as Administrator and have Npcap installed.)*

---

## Step 2: The "Attacker" Simulation (Method A: Python Flood)

This method simulates a **Mirai UDP Flood (Class 9)** by sending thousands of 60-byte packets as fast as possible. Run this from a **different machine** on the same network.

### Attacker Script (`attacker_sim.py`)

```python
import socket
import time
import argparse

# ---------------------------------------------------------
# CONFIGURATION (Edit these values or use CLI args)
# ---------------------------------------------------------
TARGET_IP = "192.168.1.XX"  # <--- REPLACE WITH IDS MACHINE IP
TARGET_PORT = 12345
PACKET_SIZE = 60            # N-BaIoT Mirai UDP signature size
COUNT = 15000               # Packets to send

def run_flood(ip, port, size, count):
    print(f"[*] Initializing safety-simulation against {ip}...")
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    bytes_to_send = b"A" * size
    
    start_t = time.time()
    try:
        for i in range(count):
            sock.sendto(bytes_to_send, (ip, port))
            if (i+1) % 1000 == 0:
                print(f"[*] Sent {i+1} packets...")
        
        duration = time.time() - start_t
        print(f"\n[+] Simulation Complete in {duration:.2f}s.")
        print(f"[*] Average Throughput: {count/duration:.1f} packets/sec")
    except KeyboardInterrupt:
        print("\n[!] Stopped by user.")
    finally:
        sock.close()

if __name__ == "__main__":
    run_flood(TARGET_IP, TARGET_PORT, PACKET_SIZE, COUNT)
```

**Instruction**: Run this script using `python attacker_sim.py`.

---

## Step 3: The "Attacker" Simulation (Method B: Nmap Scan)

This method simulates a **Gafgyt/Mirai Scan (Class 3/7)** using standard network auditing tools. Run this from a different machine targeting the IDS node.

```powershell
# Aggressive scan to trigger the "Scan" fingerprint
nmap -T4 -p 1-1000 --reason <IDS_MACHINE_IP>
```

---

## Step 4: Verification & Analysis

Once you begin the simulation, watch the IDS machine's terminal.

### What should happen:
1.  **Passive Monitoring**: While the network is idle, you will see dots (`.`) appear slowly.
2.  **Detection Trigger**: As soon as the "Attacker" starts, the dots will stop.
3.  **The [!!! ALERT !!!]**: Once the attack "Weight" stabilizes (after ~300 packets), you will see:
    ```
    [!!! ALERT !!!] DETECTION: Tue Mar 31 23:45:00 2026 | SRC: <ATTACKER_IP>
    | Outcome: Class 9 | Confidence: 89.42%
    ```

### Troubleshooting
*   **No Alerts?**: Run the IDS with `--verbose`. If you see `Pred: 9` or `Pred: 4` but no alert, the confidence is likely just below 85%. You can lower the `threshold` in `ids_engine_v8.py` if your network is very clean.
*   **No Packets?**: Check your firewall (Windows Firewall) on the Target machine to ensure it isn't dropping the UDP packets silently.
