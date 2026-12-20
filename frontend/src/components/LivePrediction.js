import React, { useRef, useState, useEffect, useCallback } from 'react';
import axios from 'axios';
import './LivePrediction.css';

const API_BASE_URL = process.env.REACT_APP_API_URL || 'http://localhost:5001';

// EMA smoother
function useEMA(alpha = 0.25) {
  const ref = useRef(null);
  return (newVal) => {
    if (!newVal) { ref.current = null; return null; }
    if (!ref.current) { ref.current = [...newVal]; return ref.current; }
    ref.current = [
      alpha * newVal[0] + (1 - alpha) * ref.current[0],
      alpha * newVal[1] + (1 - alpha) * ref.current[1],
    ];
    return ref.current;
  };
}

function LivePrediction() {
  const videoRef = useRef(null);
  const [isRunning, setIsRunning] = useState(false);
  const [gazePoint, setGazePoint] = useState(null);
  const [faceDetected, setFaceDetected] = useState(false);
  const [headPose, setHeadPose] = useState(null);
  const [message, setMessage] = useState('Click "Start" to begin');
  const [modelStatus, setModelStatus] = useState(null);
  const smoothGaze = useEMA(0.3);

  // ── Proctoring state ───────────────────────────────────────────────────────
  const [faceCount, setFaceCount] = useState(null);
  const [devices, setDevices] = useState([]);
  const [gazeLabel, setGazeLabel] = useState(null); // 'on_screen' | 'left' | 'right' | 'up' | 'down'
  const [alerts, setAlerts] = useState([]);   // [{ time, text, type }]
  const [flashType, setFlashType] = useState(null); // 'face' | 'device' | 'gaze'
  const [screenCount, setScreenCount] = useState(1);    // number of active monitors

  const addAlert = useCallback((text, type) => {
    setAlerts(prev => [
      { time: new Date().toLocaleTimeString(), text, type },
      ...prev.slice(0, 49),            // keep last 50
    ]);
  }, []);

  const triggerFlash = useCallback((type) => {
    setFlashType(type);
    setTimeout(() => setFlashType(null), 700);
  }, []);

  const getGazeZone = (x, y) => {
    if (x == null || y == null) return 'Unknown';
    const w = window.innerWidth;
    const h = window.innerHeight;
    if (x < 0 || x > w || y < 0 || y > h) return 'Danger (Definite Cheating)';
    const mx = w * 0.1, my = h * 0.1;
    if (x >= mx && x <= w - mx && y >= my && y <= h - my) return 'Safe (No Cheating)';
    return 'Risk (Possibility to Cheat)';
  };

  // Model status on mount
  useEffect(() => {
    axios.get(`${API_BASE_URL}/model-status`).then(r => setModelStatus(r.data)).catch(() => { });
  }, []);

  // Camera start / stop
  const startStream = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
      videoRef.current.srcObject = stream;
      setIsRunning(true);
      setMessage('Tracking…');

      // Check for multiple monitors
      if ('getScreenDetails' in window) {
        try {
          const screenDetails = await window.getScreenDetails();
          setScreenCount(screenDetails.screens.length);
          if (screenDetails.screens.length > 1) {
            addAlert(`Multiple monitors detected! (${screenDetails.screens.length})`, 'warning');
            triggerFlash('device');
          }

          screenDetails.addEventListener('screenschange', () => {
            setScreenCount(screenDetails.screens.length);
            if (screenDetails.screens.length > 1) {
              addAlert('Multiple monitors detected!', 'warning');
              triggerFlash('device');
            } else {
              addAlert('Extra monitor disconnected. Setup is safe.', 'success');
            }
          });
        } catch (e) {
          console.warn('Screen details permission denied.', e);
        }
      }
    } catch (err) {
      setMessage(`Camera access denied: ${err.message}`);
    }
  };

  const stopStream = () => {
    if (videoRef.current?.srcObject) {
      videoRef.current.srcObject.getTracks().forEach(t => t.stop());
    }
    setIsRunning(false);
    setGazePoint(null);
    setFaceCount(null);
    setDevices([]);
    setMessage('Stream stopped');
  };

  // Helper: grab a JPEG blob from the video element
  const captureBlob = useCallback(() => new Promise((resolve) => {
    const video = videoRef.current;
    if (!video || !video.videoWidth) return resolve(null);
    const canvas = document.createElement('canvas');
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext('2d').drawImage(video, 0, 0);
    canvas.toBlob(resolve, 'image/jpeg', 0.8);
  }), []);

  // ── Gaze prediction loop — every 500 ms ───────────────────────────────────
  useEffect(() => {
    if (!isRunning) return;
    const interval = setInterval(async () => {
      const blob = await captureBlob();
      if (!blob) return;
      const form = new FormData();
      form.append('image', blob, 'frame.jpg');
      try {
        const { data } = await axios.post(`${API_BASE_URL}/predict-frame`, form);
        if (data.success) {
          setFaceDetected(true);
          if (data.head_pose) setHeadPose(data.head_pose);
          if (data.gaze_point) {
            const s = smoothGaze(data.gaze_point);
            setGazePoint(s ? [...s] : null);
          }
          setMessage('Tracking…');
        } else {
          setFaceDetected(false);
          setGazePoint(null);
          setMessage('No face detected');
        }
      } catch (_) { }
    }, 500);
    return () => clearInterval(interval);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [isRunning]);

  // ── Proctoring loop — every 1500 ms ───────────────────────────────────────
  useEffect(() => {
    if (!isRunning) return;
    const interval = setInterval(async () => {
      const blob = await captureBlob();
      if (!blob) return;
      const form = new FormData();
      form.append('image', blob, 'frame.jpg');
      try {
        const { data } = await axios.post(`${API_BASE_URL}/proctor-frame`, form);
        setFaceCount(data.face_count);
        setDevices(data.devices_detected || []);
        if (data.gaze_label) setGazeLabel(data.gaze_label);

        if (data.multiple_faces) {
          addAlert(`Multiple faces detected (${data.face_count})`, 'face');
          triggerFlash('face');
        }
        if (data.any_device) {
          addAlert(`Device detected: ${data.devices_detected.join(', ')}`, 'device');
          triggerFlash('device');
        }
        if (data.looking_away && data.gaze_label) {
          const direction = data.gaze_label.charAt(0).toUpperCase() + data.gaze_label.slice(1);
          addAlert(`Looking Away (→ ${direction}) — ${Math.round((data.gaze_confidence || 0) * 100)}% confidence`, 'gaze');
          triggerFlash('gaze');
        }
      } catch (_) { }
    }, 1500);
    return () => clearInterval(interval);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [isRunning]);

  // derived UI values
  const zone = isRunning && faceDetected && gazePoint ? getGazeZone(gazePoint[0], gazePoint[1]) : null;
  const zoneColor = zone?.includes('Danger') ? '#ef4444' : zone?.includes('Risk') ? '#f59e0b' : '#10b981';

  const faceStatus = faceCount === null
    ? { icon: '—', label: 'Not checked', cls: 'neutral' }
    : faceCount === 0
      ? { icon: '⚠️', label: 'No face', cls: 'warn' }
      : faceCount === 1
        ? { icon: '✅', label: '1 face — OK', cls: 'ok' }
        : { icon: '🚨', label: `${faceCount} faces!`, cls: 'danger' };

  const deviceStatus = faceCount === null
    ? { icon: '—', label: 'Not checked', cls: 'neutral' }
    : devices.length === 0
      ? { icon: '✅', label: 'No devices', cls: 'ok' }
      : { icon: '📱', label: devices.join(', '), cls: 'danger' };

  return (
    <div className={`live-prediction${flashType ? ` lp-flash-${flashType}` : ''}`}>
      <div className="prediction-container">

        {/* ── Left: camera ── */}
        <div className="video-section">
          <h2>👁 Live Gaze Tracking</h2>

          {modelStatus && !modelStatus.user_trained && (
            <div className="lp-warning">
              ⚠️ No personal model — calibrate first for accurate results.
            </div>
          )}

          <div className="video-wrapper">
            <video ref={videoRef} autoPlay playsInline className="video-stream" />

            {/* Proctoring badges overlaid on video */}
            {isRunning && (
              <div className="lp-video-badges">
                <span className={`lp-badge lp-badge--${faceStatus.cls}`}>
                  {faceStatus.icon} {faceStatus.label}
                </span>
                <span className={`lp-badge lp-badge--${deviceStatus.cls}`}>
                  {deviceStatus.icon} {deviceStatus.label}
                </span>
                {gazeLabel && (
                  <span className={`lp-badge lp-badge--${gazeLabel === 'on_screen' ? 'ok' : 'danger'}`}>
                    👁️ Gaze: {gazeLabel === 'on_screen' ? 'On Screen' : gazeLabel.charAt(0).toUpperCase() + gazeLabel.slice(1)}
                  </span>
                )}
              </div>
            )}
          </div>

          <div className="controls">
            {!isRunning ? (
              <button className="btn btn-primary" id="start-camera-btn" onClick={startStream}>▶ Start Camera</button>
            ) : (
              <button className="btn btn-danger" id="stop-camera-btn" onClick={stopStream}>⏹ Stop Camera</button>
            )}
          </div>
        </div>

        {/* ── Right: data panels ── */}
        <div className="data-section">

          {/* Head pose */}
          <div className="data-panel">
            <h3>🎯 Head Pose</h3>
            {headPose ? (
              <div className="data-display">
                <p>Pitch: <span className="value">{headPose.pitch.toFixed(2)}°</span></p>
                <p>Yaw:   <span className="value">{headPose.yaw.toFixed(2)}°</span></p>
                <p>Roll:  <span className="value">{headPose.roll.toFixed(2)}°</span></p>
              </div>
            ) : <p className="no-data">Waiting for data…</p>}
          </div>

          {/* Gaze zone */}
          <div className="data-panel">
            <h3>🖱 Live Status</h3>
            <div className="data-display">
              <p>Monitors:
                <span className="value" style={{ color: screenCount > 1 ? '#ef4444' : '#10b981' }}>
                  {screenCount} {screenCount > 1 ? '(Danger)' : '(Safe)'}
                </span>
              </p>
              <p>Face Visible:
                <span className="value" style={{ color: !faceDetected && isRunning ? '#ef4444' : undefined }}>
                  {isRunning ? (faceDetected ? 'Yes' : 'No (Danger)') : 'N/A'}
                </span>
              </p>
              <p>Zone:
                <span className="value" style={{ color: zone ? zoneColor : undefined }}>
                  {zone ?? 'N/A'}
                </span>
              </p>
            </div>
          </div>

          {/* Status + model badge */}
          <div className="status-panel">
            <h3>📊 Status</h3>
            <p className="status-message">{message}</p>
            {modelStatus && (
              <p className={`model-badge ${modelStatus.user_trained ? 'trained' : 'pretrained'}`}>
                {modelStatus.user_trained ? '✅ Personal model' : '⚙️ Pre-trained model'}
              </p>
            )}
          </div>

          {/* ── Proctoring alert log ── */}
          <div className="lp-proctor-panel">
            <h3>
              🔒 Proctoring Alerts
              {alerts.length > 0 && <span className="lp-alert-count">{alerts.length}</span>}
            </h3>

            {/* Status row */}
            <div className="lp-proctor-status-row">
              <div className={`lp-proctor-badge lp-proctor-badge--${faceStatus.cls}`}>
                {faceStatus.icon} {faceStatus.label}
              </div>
              <div className={`lp-proctor-badge lp-proctor-badge--${deviceStatus.cls}`}>
                {deviceStatus.icon} {deviceStatus.label}
              </div>
            </div>

            {alerts.length === 0 ? (
              <p className="lp-no-alerts">✓ No alerts — all clear</p>
            ) : (
              <ul className="lp-alerts-list">
                {alerts.map((a, i) => (
                  <li key={i} className={`lp-alert-item lp-alert-item--${a.type}`}>
                    <span className="lp-alert-time">{a.time}</span>
                    <span className="lp-alert-text">{a.text}</span>
                  </li>
                ))}
              </ul>
            )}
          </div>

        </div>
      </div>
    </div>
  );
}

export default LivePrediction;
