import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import warnings
warnings.filterwarnings("ignore")

import cv2
import mediapipe as mp
import time
import pygame
import numpy as np
from fer import FER
from flask import Flask, render_template_string, request, jsonify, Response
import threading
import json
from datetime import datetime
import sqlite3
import csv
from io import StringIO

pygame.mixer.init()
eye_sound   = "sleepalert.wav"
head_sound  = "headalert.wav"
yawn_sound  = "yawnalert.wav"
phone_sound = "phonealert.wav"
angry_sound = "angryalert.wav"

EYE_AR_THRESH = 0.25  
CLOSE_DURATION = 3.0  
YAWN_THRESH = 4.0     
YAWN_DURATION = 1.5   
HEAD_TURN_DURATION  = 2.0
HEAD_UP_DOWN_DURATION = 2.0
PHONE_DISTANCE_THRESH = 0.25
PHONE_DURATION        = 2.0
ANGRY_THRESH        = 0.30

mp_face_mesh = mp.solutions.face_mesh
mp_hands = mp.solutions.hands
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True, max_num_faces=1)
hands = mp_hands.Hands()
emotion_detector = FER()

start_eye, start_yawn, start_head, start_head_ud, start_phone, start_angry = None, None, None, None, None, None
head_direction = None
head_ud_direction = None
current_alerts = []
session_start_time = datetime.now()

def init_databases():
    try:
        conn = sqlite3.connect('driver_monitoring.db')
        c = conn.cursor()
        
        c.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='alerts_history'")
        if not c.fetchone():
            c.execute('''CREATE TABLE alerts_history
                         (id INTEGER PRIMARY KEY AUTOINCREMENT,
                          alert_type TEXT,
                          alert_message TEXT,
                          timestamp TEXT,
                          duration REAL,
                          ear REAL,
                          mar REAL,
                          head_x REAL,
                          head_y REAL,
                          phone_dist REAL,
                          angry_score REAL)''')
            print("Created alerts_history table")
        
        c.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='records'")
        if not c.fetchone():
            c.execute('''CREATE TABLE records
                         (id INTEGER PRIMARY KEY AUTOINCREMENT,
                          timestamp TEXT,
                          ear REAL,
                          mar REAL,
                          head_x REAL,
                          head_y REAL,
                          phone_dist REAL,
                          angry_score REAL,
                          alerts TEXT)''')
            print("Created records table")
        
        c.execute("SELECT COUNT(*) FROM alerts_history")
        if c.fetchone()[0] == 0:
            sample_time = datetime.now().isoformat()
            sample_alerts = [
                ('sleep', 'Drowsiness detected', sample_time, 3.5, 0.15, 0.4, 0.5, 0.5, 1.0, 0.1),
                ('yawn', 'Yawning detected', sample_time, 2.8, 0.3, 5.2, 0.5, 0.5, 1.0, 0.1),
                ('head', 'Head turned LEFT', sample_time, 4.2, 0.3, 0.4, 0.2, 0.5, 1.0, 0.1),
            ]
            c.executemany("INSERT INTO alerts_history (alert_type, alert_message, timestamp, duration, ear, mar, head_x, head_y, phone_dist, angry_score) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", sample_alerts)
            print("Added sample alert data")
        
        conn.commit()
        conn.close()
        print("Database initialized successfully")
        
    except Exception as e:
        print(f"Error initializing database: {e}")
        try:
            os.remove('driver_monitoring.db')
            init_databases()
        except:
            print("Could not recreate database. Please check file permissions.")

init_databases()

def save_record(ear, mar, head_x, head_y, phone_dist, angry_score, alerts):
    try:
        conn = sqlite3.connect('driver_monitoring.db')
        c = conn.cursor()
        c.execute("INSERT INTO records (timestamp, ear, mar, head_x, head_y, phone_dist, angry_score, alerts) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                  (datetime.now().isoformat(), ear, mar, head_x, head_y, phone_dist, angry_score, json.dumps(alerts)))
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"Error saving record: {e}")

def save_alert(alert_type, alert_message, duration, ear, mar, head_x, head_y, phone_dist, angry_score):
    try:
        conn = sqlite3.connect('driver_monitoring.db')
        c = conn.cursor()
        c.execute("INSERT INTO alerts_history (alert_type, alert_message, timestamp, duration, ear, mar, head_x, head_y, phone_dist, angry_score) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                  (alert_type, alert_message, datetime.now().isoformat(), duration, ear, mar, head_x, head_y, phone_dist, angry_score))
        conn.commit()
        conn.close()
        print(f"Alert saved: {alert_type} - {alert_message}")
    except Exception as e:
        print(f"Error saving alert: {e}")

def get_alerts_history():
    try:
        conn = sqlite3.connect('driver_monitoring.db')
        c = conn.cursor()
        c.execute("SELECT * FROM alerts_history ORDER BY timestamp DESC")
        alerts = c.fetchall()
        conn.close()
        return alerts
    except Exception as e:
        print(f"Error getting alerts history: {e}")
        return []

def get_session_summary():
    try:
        conn = sqlite3.connect('driver_monitoring.db')
        c = conn.cursor()
        
        c.execute("SELECT COUNT(*) FROM alerts_history WHERE timestamp >= ?", (session_start_time.isoformat(),))
        total_alerts = c.fetchone()[0]
        
        c.execute("SELECT alert_type, COUNT(*) FROM alerts_history WHERE timestamp >= ? GROUP BY alert_type", (session_start_time.isoformat(),))
        alerts_by_type = dict(c.fetchall())
        
        c.execute("SELECT * FROM alerts_history WHERE timestamp >= ? ORDER BY timestamp DESC LIMIT 10", (session_start_time.isoformat(),))
        latest_alerts = c.fetchall()
        
        conn.close()
        
        return {
            'total_alerts': total_alerts,
            'alerts_by_type': alerts_by_type,
            'latest_alerts': latest_alerts,
            'session_start': session_start_time.isoformat()
        }
    except Exception as e:
        print(f"Error getting session summary: {e}")
        return {'total_alerts': 0, 'alerts_by_type': {}, 'latest_alerts': [], 'session_start': session_start_time.isoformat()}

HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>Driver Monitoring - Alert History</title>
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <style>
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body { font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; background: #0f1b2d; color: white; padding: 20px; }
        .container { max-width: 1200px; margin: 0 auto; }
        header { text-align: center; margin-bottom: 30px; padding: 20px; background: #1e2b3f; border-radius: 10px; }
        h1 { color: #4ecdc4; margin-bottom: 10px; }
        .dashboard { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 20px; margin-bottom: 30px; }
        .card { background: #1e2b3f; padding: 20px; border-radius: 10px; box-shadow: 0 4px 20px rgba(0,0,0,0.3); }
        .card.alert { background: #ff4757; animation: pulse 2s infinite; }
        @keyframes pulse { 0% { opacity: 1; } 50% { opacity: 0.7; } 100% { opacity: 1; } }
        .metric { font-size: 2em; font-weight: bold; margin: 10px 0; color: #4ecdc4; }
        .led { width: 15px; height: 15px; border-radius: 50%; display: inline-block; margin-right: 5px; }
        .led-green { background: #2ed573; }
        .led-red { background: #ff4757; }
        .tabs { display: flex; margin-bottom: 20px; background: #1e2b3f; border-radius: 10px; overflow: hidden; }
        .tab { padding: 15px 20px; flex: 1; text-align: center; cursor: pointer; transition: background 0.3s; }
        .tab.active { background: #4ecdc4; color: #0f1b2d; font-weight: bold; }
        .tab-content { display: none; }
        .tab-content.active { display: block; }
        table { width: 100%; border-collapse: collapse; background: #1e2b3f; border-radius: 10px; overflow: hidden; margin: 20px 0; }
        th, td { padding: 12px 15px; text-align: left; border-bottom: 1px solid #2a3b52; }
        th { background: #2a3b52; color: #4ecdc4; }
        tr:hover { background: #2a3b52; }
        .btn { background: #4ecdc4; color: #0f1b2d; border: none; padding: 10px 20px; border-radius: 5px; cursor: pointer; font-weight: bold; margin: 5px; }
        .btn:hover { background: #3bb4ac; }
        .status { padding: 10px; border-radius: 5px; margin: 10px 0; text-align: center; }
        .status.online { background: #2ed573; color: #0f1b2d; }
        .status.offline { background: #ff4757; }
        .alert-badge { background: #ff4757; padding: 5px 10px; border-radius: 20px; font-size: 0.8em; margin-left: 10px; }
        .summary-card { grid-column: 1 / -1; }
        .summary-stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 15px; margin: 15px 0; }
        .stat { background: #2a3b52; padding: 15px; border-radius: 8px; text-align: center; }
        .stat-number { font-size: 2.5em; font-weight: bold; color: #4ecdc4; }
        .stat-label { font-size: 0.9em; opacity: 0.8; }
        .no-data { text-align: center; padding: 40px; background: #1e2b3f; border-radius: 10px; }
        .no-data h3 { color: #4ecdc4; margin-bottom: 10px; }
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>🚗 Driver Monitoring System</h1>
            <p>Alert History & Real-time Monitoring</p>
            <div class="status offline" id="connection-status">Offline Mode</div>
        </header>

        <div class="tabs">
            <div class="tab active" onclick="switchTab('live')">Live Monitoring</div>
            <div class="tab" onclick="switchTab('alerts')">Alert History</div>
            <div class="tab" onclick="switchTab('summary')">Session Summary</div>
            <div class="tab" onclick="switchTab('export')">Export Data</div>
        </div>

        <div id="live-tab" class="tab-content active">
            <div class="dashboard">
                <div class="card" id="sleep-card">
                    <h2>😴 Drowsiness <span class="led led-green" id="sleep-led"></span></h2>
                    <div class="metric" id="ear-value">0.30</div>
                    <div>EAR (Alert if < 0.25)</div>
                </div>
                
                <div class="card" id="yawn-card">
                    <h2>🥱 Yawning <span class="led led-green" id="yawn-led"></span></h2>
                    <div class="metric" id="mar-value">0.40</div>
                    <div>MAR (Alert if > 4.0)</div>
                </div>
                
                <div class="card" id="head-card">
                    <h2>👀 Attention <span class="led led-green" id="head-led"></span></h2>
                    <div class="metric" id="head-value">X: 0.50, Y: 0.50</div>
                    <div>Head Position</div>
                </div>
                
                <div class="card" id="phone-card">
                    <h2>📱 Phone Use <span class="led led-green" id="phone-led"></span></h2>
                    <div class="metric" id="phone-value">1.00</div>
                    <div>Distance (Alert if < 0.25)</div>
                </div>
                
                <div class="card" id="emotion-card">
                    <h2>😠 Emotion <span class="led led-green" id="anger-led"></span></h2>
                    <div class="metric" id="anger-value">0.10</div>
                    <div>Anger (Alert if > 0.20)</div>
                </div>
            </div>
        </div>

        <div id="alerts-tab" class="tab-content">
            <h2>📋 Alert History</h2>
            <p>All alerts detected during this monitoring session:</p>
            <div id="alerts-content">
                <p>Loading alert history...</p>
            </div>
        </div>

        <div id="summary-tab" class="tab-content">
            <h2>📊 Session Summary</h2>
            <div id="summary-content">
                <p>Loading session summary...</p>
            </div>
        </div>

        <div id="export-tab" class="tab-content">
            <h2>💾 Export Data</h2>
            <div class="export-options">
                <button class="btn" onclick="exportData('json')">Export as JSON</button>
                <button class="btn" onclick="exportData('csv')">Export as CSV</button>
                <button class="btn" onclick="clearData()">Clear All Data</button>
            </div>
            <div id="export-result"></div>
        </div>
    </div>

    <script>
    function switchTab(tabName) {
        // Hide all tabs
        document.querySelectorAll('.tab-content').forEach(tab => {
            tab.classList.remove('active');
        });
        document.querySelectorAll('.tab').forEach(tab => {
            tab.classList.remove('active');
        });
        
        // Show selected tab
        document.getElementById(tabName + '-tab').classList.add('active');
        document.querySelector(`.tab:nth-child(${tabName === 'live' ? 1 : tabName === 'alerts' ? 2 : tabName === 'summary' ? 3 : 4})`).classList.add('active');
        
        // Load data if needed
        if (tabName === 'alerts') {
            loadAlertsHistory();
        } else if (tabName === 'summary') {
            loadSessionSummary();
        }
    }
    
    function updateDashboard(data) {
        // Update metrics
        document.getElementById('ear-value').textContent = data.ear.toFixed(2);
        document.getElementById('mar-value').textContent = data.mar.toFixed(2);
        document.getElementById('head-value').textContent = `X: ${data.head_x.toFixed(2)}, Y: ${data.head_y.toFixed(2)}`;
        document.getElementById('phone-value').textContent = data.phone_dist.toFixed(2);
        document.getElementById('anger-value').textContent = data.angry_score.toFixed(2);
        
        // Update alerts
        document.getElementById('sleep-card').className = data.alerts.sleep ? 'card alert' : 'card';
        document.getElementById('yawn-card').className = data.alerts.yawn ? 'card alert' : 'card';
        document.getElementById('head-card').className = data.alerts.head ? 'card alert' : 'card';
        document.getElementById('phone-card').className = data.alerts.phone ? 'card alert' : 'card';
        document.getElementById('emotion-card').className = data.alerts.anger ? 'card alert' : 'card';
        
        // Update LEDs
        document.getElementById('sleep-led').className = data.alerts.sleep ? 'led led-red' : 'led led-green';
        document.getElementById('yawn-led').className = data.alerts.yawn ? 'led led-red' : 'led led-green';
        document.getElementById('head-led').className = data.alerts.head ? 'led led-red' : 'led led-green';
        document.getElementById('phone-led').className = data.alerts.phone ? 'led led-red' : 'led led-green';
        document.getElementById('anger-led').className = data.alerts.anger ? 'led led-red' : 'led led-green';
    }
    
    function loadAlertsHistory() {
        fetch('/alerts-history')
            .then(response => response.json())
            .then(alerts => {
                if (alerts.length === 0) {
                    document.getElementById('alerts-content').innerHTML = `
                        <div class="no-data">
                            <h3>No Alerts Recorded Yet</h3>
                            <p>Start the monitoring system to detect and record alerts.</p>
                            <p>Sample data will be shown here once alerts are detected.</p>
                        </div>
                    `;
                    return;
                }
                let html = '<table><tr><th>Time</th><th>Alert Type</th><th>Message</th><th>Duration</th><th>EAR</th><th>MAR</th><th>Head Position</th></tr>';
                
                alerts.forEach(alert => {
                    const date = new Date(alert[3]);
                    html += `<tr>
                        <td>${date.toLocaleString()}</td>
                        <td><strong>${alert[1]}</strong></td>
                        <td>${alert[2]}</td>
                        <td>${alert[4] ? alert[4].toFixed(1) + 's' : 'N/A'}</td>
                        <td>${alert[5]?.toFixed(2) || 'N/A'}</td>
                        <td>${alert[6]?.toFixed(2) || 'N/A'}</td>
                        <td>X:${alert[7]?.toFixed(2) || 'N/A'}, Y:${alert[8]?.toFixed(2) || 'N/A'}</td>
                    </tr>`;
                });
                
                html += '</table>';
                document.getElementById('alerts-content').innerHTML = html;
            })
            .catch(error => {
                document.getElementById('alerts-content').innerHTML = '<p>Error loading alert history</p>';
                console.error('Error:', error);
            });
    }

    function loadSessionSummary() {
        fetch('/session-summary')
            .then(response => response.json())
            .then(summary => {
                let html = `
                    <div class="card summary-card">
                        <h2>Session Overview</h2>
                        <p><strong>Started at:</strong> ${new Date(summary.session_start).toLocaleString()}</p>
                        
                        <div class="summary-stats">
                            <div class="stat">
                                <div class="stat-number">${summary.total_alerts}</div>
                                <div class="stat-label">Total Alerts</div>
                            </div>
                            <div class="stat">
                                <div class="stat-number">${summary.alerts_by_type.sleep || 0}</div>
                                <div class="stat-label">Sleep Alerts</div>
                            </div>
                            <div class="stat">
                                <div class="stat-number">${summary.alerts_by_type.yawn || 0}</div>
                                <div class="stat-label">Yawn Alerts</div>
                            </div>
                            <div class="stat">
                                <div class="stat-number">${summary.alerts_by_type.head || 0}</div>
                                <div class="stat-label">Head Turn Alerts</div>
                            </div>
                        </div>
                    </div>
                    
                    <div class="card">
                        <h2>Recent Alerts</h2>
                `;
                
                if (summary.latest_alerts.length === 0) {
                    html += '<p>No alerts in this session yet.</p>';
                } else {
                    html += '<table><tr><th>Time</th><th>Type</th><th>Message</th></tr>';
                    summary.latest_alerts.forEach(alert => {
                        const date = new Date(alert[3]);
                        html += `<tr>
                            <td>${date.toLocaleTimeString()}</td>
                            <td><strong>${alert[1]}</strong></td>
                            <td>${alert[2]}</td>
                        </tr>`;
                    });
                    html += '</table>';
                }
                
                html += '</div>';
                document.getElementById('summary-content').innerHTML = html;
            })
            .catch(error => {
                document.getElementById('summary-content').innerHTML = '<p>Error loading session summary</p>';
                console.error('Error:', error);
            });
    }
    
    function exportData(format) {
        fetch(`/export/${format}`)
            .then(response => response.blob())
            .then(blob => {
                const url = window.URL.createObjectURL(blob);
                const a = document.createElement('a');
                a.style.display = 'none';
                a.href = url;
                a.download = `driver_alerts.${format}`;
                document.body.appendChild(a);
                a.click();
                window.URL.revokeObjectURL(url);
                document.getElementById('export-result').innerHTML = '<p class="status online">Download started!</p>';
            })
            .catch(error => {
                document.getElementById('export-result').innerHTML = '<p class="status offline">Export failed</p>';
                console.error('Error:', error);
            });
    }
    
    function clearData() {
        if (confirm('Are you sure you want to clear all data? This cannot be undone.')) {
            fetch('/clear', { method: 'POST' })
                .then(response => response.json())
                .then(data => {
                    document.getElementById('export-result').innerHTML = '<p class="status online">Data cleared successfully</p>';
                    if (document.getElementById('alerts-tab').classList.contains('active')) {
                        loadAlertsHistory();
                    }
                    if (document.getElementById('summary-tab').classList.contains('active')) {
                        loadSessionSummary();
                    }
                })
                .catch(error => {
                    document.getElementById('export-result').innerHTML = '<p class="status offline">Failed to clear data</p>';
                    console.error('Error:', error);
                });
        }
    }
    
    // Set up periodic data updates
    setInterval(() => {
        fetch('/data')
            .then(response => response.json())
            .then(data => updateDashboard(data))
            .catch(error => {
                document.getElementById('connection-status').className = 'status offline';
                document.getElementById('connection-status').textContent = 'Offline Mode';
            });
    }, 1000);
    
    // Load initial data
    loadAlertsHistory();
    </script>
</body>
</html>
"""

app = Flask(__name__)
current_metrics = {
    'ear': 0.3, 'mar': 0.4, 'head_x': 0.5, 'head_y': 0.5, 
    'phone_dist': 1.0, 'angry_score': 0.1,
    'alerts': {'sleep': False, 'yawn': False, 'head': False, 'phone': False, 'anger': False}
}

@app.route('/')
def dashboard():
    return render_template_string(HTML_TEMPLATE)

@app.route('/data')
def get_data():
    return jsonify(current_metrics)

@app.route('/alerts-history')
def get_alerts_history():
    alerts = get_alerts_history()
    return jsonify(alerts)

@app.route('/session-summary')
def get_session_summary():
    summary = get_session_summary()
    return jsonify(summary)

@app.route('/export/<format>')
def export_data(format):
    alerts = get_alerts_history()
    if format == 'json':
        data = [{
            'id': a[0],
            'alert_type': a[1],
            'alert_message': a[2],
            'timestamp': a[3],
            'duration': a[4],
            'ear': a[5],
            'mar': a[6],
            'head_x': a[7],
            'head_y': a[8],
            'phone_dist': a[9],
            'angry_score': a[10]
        } for a in alerts]
        
        return Response(
            json.dumps(data, indent=2),
            mimetype='application/json',
            headers={'Content-Disposition': 'attachment;filename=driver_alerts.json'}
        )
    else: 
        si = StringIO()
        cw = csv.writer(si)
        cw.writerow(['ID', 'Alert Type', 'Message', 'Timestamp', 'Duration', 'EAR', 'MAR', 'Head_X', 'Head_Y', 'Phone_Dist', 'Anger_Score'])
        for a in alerts:
            cw.writerow(a)
        
        output = si.getvalue()
        return Response(
            output,
            mimetype='text/csv',
            headers={'Content-Disposition': 'attachment;filename=driver_alerts.csv'}
        )

@app.route('/clear', methods=['POST'])
def clear_data():
    try:
        conn = sqlite3.connect('driver_monitoring.db')
        c = conn.cursor()
        c.execute("DELETE FROM alerts_history")
        c.execute("DELETE FROM records")
        conn.commit()
        conn.close()
        return jsonify({'status': 'success', 'message': 'All data cleared'})
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)})

def run_flask():
    app.run(host='0.0.0.0', port=5000, debug=False, use_reloader=False)

flask_thread = threading.Thread(target=run_flask, daemon=True)
flask_thread.start()

def play_sound(sound_file):
    try:
        pygame.mixer.music.load(sound_file)
        pygame.mixer.music.play()
    except:
        print(f"Could not play sound: {sound_file}")

def euclidean(p1, p2):
    return ((p1.x - p2.x)**2 + (p1.y - p2.y)**2)**0.5

def eye_aspect_ratio(landmarks, eye_points):
    A = euclidean(landmarks[eye_points[1]], landmarks[eye_points[5]])
    B = euclidean(landmarks[eye_points[2]], landmarks[eye_points[4]])
    C = euclidean(landmarks[eye_points[0]], landmarks[eye_points[3]])
    return (A + B) / (2.0 * C)

def mouth_aspect_ratio(landmarks, mouth_points):
    A = euclidean(landmarks[mouth_points[1]], landmarks[mouth_points[7]])
    B = euclidean(landmarks[mouth_points[2]], landmarks[mouth_points[6]])
    C = euclidean(landmarks[mouth_points[3]], landmarks[mouth_points[5]])
    D = euclidean(landmarks[mouth_points[0]], landmarks[mouth_points[4]])
    return (A + B + C) / (3.0 * D)

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
MOUTH = [61, 81, 311, 291, 78, 308, 14, 13]
LEFT_EAR_POINT, RIGHT_EAR_POINT = 234, 454

alert_start_times = {}

print("Starting Driver Monitoring System with Alert History...")
print("Web Dashboard: http://localhost:5000")
print("Press 'q' to quit")

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    cap = cv2.VideoCapture(1)

ear = mar = phone_dist = angry_score = 0
head_x = head_y = 0.5
last_save_time = time.time()
SAVE_INTERVAL = 2  

try:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results_face = face_mesh.process(rgb)
        results_hand = hands.process(rgb)
        h, w, _ = frame.shape

        ear = mar = phone_dist = angry_score = 0
        head_x = head_y = 0.5
        alert_states = {'sleep': False, 'yawn': False, 'head': False, 'phone': False, 'anger': False}
        current_alerts = []

        if results_face.multi_face_landmarks:
            for face_landmarks in results_face.multi_face_landmarks:
                landmarks = face_landmarks.landmark
                
                nose = landmarks[1]
                head_x = nose.x
                head_y = nose.y
                
                ear = (eye_aspect_ratio(landmarks, LEFT_EYE) + eye_aspect_ratio(landmarks, RIGHT_EYE)) / 2

                # Improved eye closure detection: require 3 consecutive frames below threshold
                if 'eye_consec_frames' not in globals():
                    eye_consec_frames = 0
                if ear < EYE_AR_THRESH:
                    eye_consec_frames += 1
                else:
                    eye_consec_frames = 0
                if eye_consec_frames >= 3:
                    if start_eye is None:
                        start_eye = time.time()
                        alert_start_times['sleep'] = time.time()
                    elif time.time() - start_eye >= CLOSE_DURATION:
                        # Only trigger alert if not already in alert state
                        if not alert_states['sleep']:
                            alert_states['sleep'] = True
                            current_alerts.append("SLEEPINESS DETECTED")
                            if not pygame.mixer.music.get_busy():
                                play_sound(eye_sound)
                else:
                    if start_eye is not None and 'sleep' in alert_start_times:
                        duration = time.time() - alert_start_times['sleep']
                        # Only save alert if it lasted for the full duration
                        if duration >= CLOSE_DURATION:
                            save_alert('sleep', 'Drowsiness detected', duration, ear, mar, head_x, head_y, phone_dist, angry_score)
                        del alert_start_times['sleep']
                    start_eye = None
                    alert_states['sleep'] = False

                mar = mouth_aspect_ratio(landmarks, MOUTH)
                if mar > YAWN_THRESH:
                    if start_yawn is None:
                        start_yawn = time.time()
                        alert_start_times['yawn'] = time.time()
                    elif time.time() - start_yawn >= YAWN_DURATION:
                        # Only trigger alert if not already in alert state
                        if not alert_states['yawn']:
                            alert_states['yawn'] = True
                            current_alerts.append("YAWNING DETECTED")
                            if not pygame.mixer.music.get_busy():
                                play_sound(yawn_sound)
                else:
                    if start_yawn is not None and 'yawn' in alert_start_times:
                        duration = time.time() - alert_start_times['yawn']
                        # Only save alert if it lasted for the full duration
                        if duration >= YAWN_DURATION:
                            save_alert('yawn', 'Yawning detected', duration, ear, mar, head_x, head_y, phone_dist, angry_score)
                        del alert_start_times['yawn']
                    start_yawn = None
                    alert_states['yawn'] = False

                if head_x < 0.35:
                    direction = "LEFT"
                elif head_x > 0.65:
                    direction = "RIGHT"
                else:
                    direction = None

                if direction:
                    if start_head is None:
                        start_head = time.time()
                        head_direction = direction
                        alert_start_times['head'] = time.time()
                    elif time.time() - start_head >= HEAD_TURN_DURATION:
                        alert_states['head'] = True
                        current_alerts.append(f"HEAD TURNED {head_direction}")
                        if not pygame.mixer.music.get_busy():
                            play_sound(head_sound)
                else:
                    if start_head is not None and 'head' in alert_start_times:
                        duration = time.time() - alert_start_times['head']
                        save_alert('head', f'Head turned {head_direction}', duration, ear, mar, head_x, head_y, phone_dist, angry_score)
                        del alert_start_times['head']
                    start_head = None
                    head_direction = None
                    
                
                if head_y < 0.55:
                    ud_direction = "UP"
                elif head_y > 0.80:
                    ud_direction = "DOWN"
                else:
                    ud_direction = None

                if ud_direction:
                    if start_head_ud is None:
                        start_head_ud = time.time()
                        head_ud_direction = ud_direction
                        alert_start_times['head_ud'] = time.time()
                    elif time.time() - start_head_ud >= HEAD_UP_DOWN_DURATION:
                        alert_states['head'] = True
                        current_alerts.append(f"HEAD TURNED {head_ud_direction}")
                        if not pygame.mixer.music.get_busy():
                            play_sound(head_sound)
                else:
                    if start_head_ud is not None and 'head_ud' in alert_start_times:
                        duration = time.time() - alert_start_times['head_ud']
                        save_alert('head', f'Head turned {head_ud_direction}', duration, ear, mar, head_x, head_y, phone_dist, angry_score)
                        del alert_start_times['head_ud']
                    start_head_ud = None
                    head_ud_direction = None

                # Phone detection
                if results_hand.multi_hand_landmarks:
                    for hand_landmarks in results_hand.multi_hand_landmarks:
                        wrist = hand_landmarks.landmark[0]
                        left_ear, right_ear = landmarks[LEFT_EAR_POINT], landmarks[RIGHT_EAR_POINT]
                        phone_dist = min(euclidean(wrist, left_ear), euclidean(wrist, right_ear))

                        if phone_dist < PHONE_DISTANCE_THRESH:
                            if start_phone is None:
                                start_phone = time.time()
                                alert_start_times['phone'] = time.time()
                            elif time.time() - start_phone >= PHONE_DURATION:
                                alert_states['phone'] = True
                                current_alerts.append("PHONE USAGE DETECTED")
                                if not pygame.mixer.music.get_busy():
                                    play_sound(phone_sound)
                        else:
                            if start_phone is not None and 'phone' in alert_start_times:
                                duration = time.time() - alert_start_times['phone']
                                save_alert('phone', 'Phone usage detected', duration, ear, mar, head_x, head_y, phone_dist, angry_score)
                                del alert_start_times['phone']
                            start_phone = None

        # Improved anger detection: require 3 consecutive frames above threshold
        if 'angry_consec_frames' not in globals():
            angry_consec_frames = 0
        emotions = emotion_detector.detect_emotions(frame)
        if emotions:
            angry_score = emotions[0]["emotions"]["angry"]
            if angry_score > ANGRY_THRESH:
                angry_consec_frames += 1
            else:
                angry_consec_frames = 0
            if angry_consec_frames >= 3:
                if start_angry is None:
                    start_angry = time.time()
                    alert_start_times['anger'] = time.time()
                elif time.time() - start_angry >= 1.0:
                    alert_states['anger'] = True
                    current_alerts.append("ANGER DETECTED")
                    if not pygame.mixer.music.get_busy():
                        play_sound(angry_sound)
            else:
                if start_angry is not None and 'anger' in alert_start_times:
                    duration = time.time() - alert_start_times['anger']
                    save_alert('anger', 'Anger detected', duration, ear, mar, head_x, head_y, phone_dist, angry_score)
                    del alert_start_times['anger']
                start_angry = None
        else:
            angry_consec_frames = 0

        # Update web dashboard metrics
        current_metrics = {
            'ear': ear, 'mar': mar, 'head_x': head_x, 'head_y': head_y,
            'phone_dist': phone_dist, 'angry_score': angry_score,
            'alerts': alert_states
        }

        # Save data periodically
        current_time = time.time()
        if current_time - last_save_time >= SAVE_INTERVAL:
            save_record(ear, mar, head_x, head_y, phone_dist, angry_score, current_alerts)
            last_save_time = current_time

        # Display on camera feed
        overlay = frame.copy()
        cv2.rectangle(overlay, (5, 5), (350, 185), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        cv2.putText(frame, f"Head X: {head_x:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f"Head Y: {head_y:.2f}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f"EAR (Sleep): {ear:.2f}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f"MAR (Yawn): {mar:.2f}", (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f"Phone Dist: {phone_dist:.2f}", (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f"Angry: {angry_score:.2f}", (10, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.imshow("Driver Monitoring", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

except Exception as e:
    print(f"Error: {e}")

finally:
    # Save any ongoing alerts when closing
    for alert_type, start_time in alert_start_times.items():
        duration = time.time() - start_time
        save_alert(alert_type, f'{alert_type} detected', duration, ear, mar, head_x, head_y, phone_dist, angry_score)
    
    cap.release()
    cv2.destroyAllWindows()
    print("System stopped. All alerts saved to database.")