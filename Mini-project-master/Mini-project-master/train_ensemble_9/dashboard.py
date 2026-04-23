import os, time, glob, json, joblib, threading
import numpy as np
import pandas as pd
from flask import Flask, render_template, jsonify

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

app = Flask(__name__, template_folder='templates', static_folder='.')

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.dirname(MODEL_DIR)

ID_TO_NAME = {
    0:'benign',1:'gafgyt.combo',2:'gafgyt.junk',3:'gafgyt.scan',
    4:'gafgyt.flood',5:'mirai.ack',6:'mirai.scan',
    7:'mirai.syn',8:'mirai.udp',9:'mirai.udpplain'
}
THREAT_MAP = {0:'SAFE',1:'HIGH',2:'MEDIUM',3:'LOW',4:'HIGH',5:'CRITICAL',6:'LOW',7:'CRITICAL',8:'CRITICAL',9:'HIGH'}

# Global state
sim_data = {
    'events': [], 'running': False, 'total': 0, 'benign': 0, 'alerts': 0,
    'class_counts': {v:0 for v in ID_TO_NAME.values()},
    'confidence_history': [], 'phase': 0
}

hgbc = joblib.load(os.path.join(MODEL_DIR, 'hgbc_v9.joblib'))
scaler = joblib.load(os.path.join(MODEL_DIR, 'scaler_v9.joblib'))

def run_inference(X_input, source_ip):
    X_vec = X_input.reshape(1, -1)
    X_log = np.log1p(np.abs(X_vec)) * np.sign(X_vec)
    X_scaled = scaler.transform(X_log)
    probs = hgbc.predict_proba(X_scaled)
    pred_cls = int(np.argmax(probs))
    conf = float(np.max(probs))
    class_name = ID_TO_NAME.get(pred_cls, 'unknown')
    threat = THREAT_MAP.get(pred_cls, 'UNKNOWN')
    is_alert = conf > 0.20 and pred_cls != 0

    sim_data['total'] += 1
    if is_alert:
        sim_data['alerts'] += 1
    else:
        sim_data['benign'] += 1
    sim_data['class_counts'][class_name] = sim_data['class_counts'].get(class_name, 0) + 1
    sim_data['confidence_history'].append(round(conf * 100, 2))

    event = {
        'id': sim_data['total'], 'time': time.strftime('%H:%M:%S'),
        'src': source_ip, 'class': class_name, 'threat': threat,
        'confidence': round(conf * 100, 2), 'is_alert': is_alert
    }
    sim_data['events'].append(event)
    if len(sim_data['events']) > 200:
        sim_data['events'] = sim_data['events'][-200:]

def simulate():
    sim_data['running'] = True
    sim_data['events'].clear()
    sim_data['total'] = sim_data['benign'] = sim_data['alerts'] = 0
    sim_data['class_counts'] = {v:0 for v in ID_TO_NAME.values()}
    sim_data['confidence_history'].clear()
    sim_data['phase'] = 0

    benign_files = glob.glob(os.path.join(DATA_DIR, "*benign*.csv"))
    attack_files = glob.glob(os.path.join(DATA_DIR, "*mirai_udp*.csv"))
    if not benign_files or not attack_files:
        sim_data['running'] = False
        return

    benign_df = pd.read_csv(benign_files[0], usecols=range(10), nrows=200)
    malic_df = pd.read_csv(attack_files[0], usecols=range(10), nrows=800)

    for block in range(5):
        sim_data['phase'] = block + 1
        b = benign_df.iloc[block*40:(block+1)*40].values
        for row in b:
            run_inference(row, "192.168.1." + str(np.random.randint(10,99)))
            time.sleep(0.02)
        m = malic_df.iloc[block*160:(block+1)*160].values
        for row in m:
            run_inference(row, "10.0.0." + str(np.random.randint(100,255)))
            time.sleep(0.02)

    sim_data['running'] = False

@app.route('/')
def index():
    return render_template('dashboard.html')

@app.route('/api/start')
def start_sim():
    if not sim_data['running']:
        threading.Thread(target=simulate, daemon=True).start()
    return jsonify({'status': 'started'})

@app.route('/api/status')
def status():
    rate = (sim_data['alerts']/sim_data['total']*100) if sim_data['total'] > 0 else 0
    return jsonify({
        'running': sim_data['running'], 'total': sim_data['total'],
        'benign': sim_data['benign'], 'alerts': sim_data['alerts'],
        'detection_rate': round(rate, 1), 'phase': sim_data['phase'],
        'events': sim_data['events'][-30:],
        'class_counts': sim_data['class_counts'],
        'confidence_history': sim_data['confidence_history'][-50:]
    })

if __name__ == '__main__':
    os.makedirs(os.path.join(MODEL_DIR, 'templates'), exist_ok=True)
    print("\n[*] Dashboard: http://127.0.0.1:5000")
    app.run(debug=False, port=5000)
