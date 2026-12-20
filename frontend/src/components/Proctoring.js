import React, { useRef, useState, useEffect, useCallback } from 'react';
import axios from 'axios';
import './Proctoring.css';

const API_BASE_URL = process.env.REACT_APP_API_URL || 'http://localhost:5001';

// Violation categories for colour-coding the log
const VIOLATION_TYPE = {
  'Tab Switch': 'tab',
  'Window Lost Focus': 'focus',
  'Copy Attempt': 'copy',
  'Paste Attempt': 'copy',
  'Right Click': 'click',
  'Ctrl+': 'key',
  'Exited Fullscreen': 'fullscreen',
  'Multiple faces': 'face',
  'No face': 'face',
  'Device detected': 'device',
  'Looking Away': 'gaze',
};

function getViolationType(text) {
  for (const [prefix, type] of Object.entries(VIOLATION_TYPE)) {
    if (text.toLowerCase().includes(prefix.toLowerCase())) return type;
  }
  return 'other';
}

export default function Proctoring() {
  const videoRef = useRef(null);

  // Camera state
  const [cameraOn, setCameraOn] = useState(false);
  const [cameraError, setCameraError] = useState(null);

  // Live status from backend
  const [faceCount, setFaceCount] = useState(null);   // null = not analysed yet
  const [devices, setDevices] = useState([]);
  const [flashType, setFlashType] = useState(null);   // 'face' | 'device' | 'gaze' | null
  const [gazeLabel, setGazeLabel] = useState(null);   // 'on_screen' | 'left' | 'right' | 'up' | 'down' | null

  // Unified violation log
  const [violations, setViolations] = useState([]);

  // ── helpers ────────────────────────────────────────────────────────────────
  const addViolation = useCallback((message) => {
    setViolations(prev => [
      { time: new Date().toLocaleTimeString(), text: message, type: getViolationType(message) },
      ...prev,
    ]);
  }, []);

  const triggerFlash = useCallback((type) => {
    setFlashType(type);
    setTimeout(() => setFlashType(null), 800);
  }, []);

  // ── camera start / stop ───────────────────────────────────────────────────
  const startCamera = async () => {
    setCameraError(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
      videoRef.current.srcObject = stream;
      setCameraOn(true);
    } catch (err) {
      setCameraError(`Camera error: ${err.message}`);
    }
  };

  const stopCamera = () => {
    if (videoRef.current?.srcObject) {
      videoRef.current.srcObject.getTracks().forEach(t => t.stop());
      videoRef.current.srcObject = null;
    }
    setCameraOn(false);
    setFaceCount(null);
    setDevices([]);
  };

  // ── periodic frame analysis ───────────────────────────────────────────────
  useEffect(() => {
    if (!cameraOn) return;

    const interval = setInterval(async () => {
      const video = videoRef.current;
      if (!video || !video.videoWidth) return;

      const canvas = document.createElement('canvas');
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      canvas.getContext('2d').drawImage(video, 0, 0);

      canvas.toBlob(async (blob) => {
        if (!blob) return;
        const form = new FormData();
        form.append('image', blob, 'frame.jpg');
        try {
          const { data } = await axios.post(`${API_BASE_URL}/proctor-frame`, form);

          setFaceCount(data.face_count);
          setDevices(data.devices_detected || []);
          if (data.gaze_label) setGazeLabel(data.gaze_label);

          // Log violations that came from the camera
          if (data.violations?.length) {
            data.violations.forEach(v => {
              addViolation(v);
              if (v.toLowerCase().includes('face')) triggerFlash('face');
              if (v.toLowerCase().includes('device')) triggerFlash('device');
              if (v.toLowerCase().includes('looking away')) triggerFlash('gaze');
            });
          }
        } catch (_) { }
      }, 'image/jpeg', 0.8);
    }, 1500);   // analyse every 1.5 s

    return () => clearInterval(interval);
  }, [cameraOn, addViolation, triggerFlash]);

  // ── browser-level violation listeners ────────────────────────────────────
  useEffect(() => {
    const onVisibility = () => { if (document.visibilityState === 'hidden') addViolation('Tab Switch Detected'); };
    const onBlur = () => addViolation('Window Lost Focus');
    const onCopy = (e) => { e.preventDefault(); addViolation('Copy Attempt'); };
    const onPaste = (e) => { e.preventDefault(); addViolation('Paste Attempt'); };
    const onContextMenu = (e) => { e.preventDefault(); addViolation('Right Click Attempt'); };
    const onKeyDown = (e) => {
      if (e.ctrlKey && ['c', 'v', 'x', 'a'].includes(e.key.toLowerCase())) {
        e.preventDefault();
        addViolation(`Ctrl+${e.key.toUpperCase()} Attempt`);
      }
    };
    const onFullscreen = () => { if (!document.fullscreenElement) addViolation('Exited Fullscreen'); };

    document.addEventListener('visibilitychange', onVisibility);
    window.addEventListener('blur', onBlur);
    document.addEventListener('copy', onCopy);
    document.addEventListener('paste', onPaste);
    document.addEventListener('contextmenu', onContextMenu);
    document.addEventListener('keydown', onKeyDown);
    document.addEventListener('fullscreenchange', onFullscreen);

    return () => {
      document.removeEventListener('visibilitychange', onVisibility);
      window.removeEventListener('blur', onBlur);
      document.removeEventListener('copy', onCopy);
      document.removeEventListener('paste', onPaste);
      document.removeEventListener('contextmenu', onContextMenu);
      document.removeEventListener('keydown', onKeyDown);
      document.removeEventListener('fullscreenchange', onFullscreen);
    };
  }, [addViolation]);

  // cleanup camera on unmount
  useEffect(() => () => stopCamera(), []); // eslint-disable-line

  const enterFullscreen = () => document.documentElement.requestFullscreen();

  // Face status helpers
  const faceStatusLabel = faceCount === null
    ? { icon: '—', label: 'Not analysed', cls: 'neutral' }
    : faceCount === 0
      ? { icon: '⚠️', label: 'No face detected', cls: 'warn' }
      : faceCount === 1
        ? { icon: '✅', label: '1 face — OK', cls: 'ok' }
        : { icon: '🚨', label: `${faceCount} faces detected!`, cls: 'danger' };

  const deviceStatusLabel = faceCount === null
    ? { icon: '—', label: 'Not analysed', cls: 'neutral' }
    : devices.length === 0
      ? { icon: '✅', label: 'No devices detected', cls: 'ok' }
      : { icon: '📱', label: devices.join(', '), cls: 'danger' };

  const gazeStatusLabel = gazeLabel === null
    ? { icon: '—', label: 'Not analysed', cls: 'neutral' }
    : gazeLabel === 'on_screen'
      ? { icon: '👁️', label: 'On Screen', cls: 'ok' }
      : { icon: '🚨', label: `Looking ${gazeLabel.charAt(0).toUpperCase() + gazeLabel.slice(1)}!`, cls: 'danger' };

  return (
    <div className={`proctoring${flashType ? ` flash-${flashType}` : ''}`}>
      <div className="proctoring-container">

        {/* ── Header ── */}
        <div className="proctoring-header">
          <h2>🔒 Proctoring Monitor</h2>
          <p>Real-time monitoring of exam integrity and security violations</p>
        </div>

        {/* ── Controls bar ── */}
        <div className="proctoring-controls">
          {!cameraOn ? (
            <button className="btn btn-primary" onClick={startCamera} id="start-monitoring-btn">
              📷 Start Monitoring
            </button>
          ) : (
            <button className="btn btn-danger" onClick={stopCamera} id="stop-monitoring-btn">
              ⏹ Stop Monitoring
            </button>
          )}
          <button className="btn btn-secondary" onClick={enterFullscreen} id="fullscreen-btn">
            📺 Enter Fullscreen
          </button>
          <button className="btn btn-secondary" onClick={() => setViolations([])} id="clear-log-btn">
            🗑️ Clear Log
          </button>
        </div>

        {cameraError && <div className="camera-error">{cameraError}</div>}

        {/* ── Main grid: camera + status + log ── */}
        <div className="proctor-grid">

          {/* Camera + status badges */}
          <div className="camera-panel">
            <div className="camera-feed-wrapper">
              <video
                ref={videoRef}
                autoPlay
                playsInline
                className={`proctor-video${cameraOn ? '' : ' hidden'}`}
              />
              {!cameraOn && (
                <div className="camera-placeholder">
                  <span>📷</span>
                  <p>Camera off</p>
                  <small>Click "Start Monitoring" to begin</small>
                </div>
              )}
              {/* Overlay badges */}
              {cameraOn && (
                <div className="camera-badges">
                  <span className={`badge badge-${faceStatusLabel.cls}`}>
                    {faceStatusLabel.icon} {faceStatusLabel.label}
                  </span>
                  <span className={`badge badge-${deviceStatusLabel.cls}`}>
                    {deviceStatusLabel.icon} {deviceStatusLabel.label}
                  </span>
                </div>
              )}
            </div>

            {/* Status cards */}
            <div className="status-cards">
              <div className={`status-card status-card--${faceStatusLabel.cls}`}>
                <div className="status-card-icon">{faceStatusLabel.icon}</div>
                <div>
                  <div className="status-card-title">Face Detection</div>
                  <div className="status-card-value">{faceStatusLabel.label}</div>
                </div>
              </div>
              <div className={`status-card status-card--${deviceStatusLabel.cls}`}>
                <div className="status-card-icon">{deviceStatusLabel.icon}</div>
                <div>
                  <div className="status-card-title">Device Detection</div>
                  <div className="status-card-value">{deviceStatusLabel.label}</div>
                </div>
              </div>
              <div className={`status-card status-card--${gazeStatusLabel.cls}`}>
                <div className="status-card-icon">{gazeStatusLabel.icon}</div>
                <div>
                  <div className="status-card-title">Gaze Direction</div>
                  <div className="status-card-value">{gazeStatusLabel.label}</div>
                </div>
              </div>
            </div>
          </div>

          {/* Violation log */}
          <div className="violations-panel">
            <div className="violations-log">
              <h3>
                📋 Violation Log
                {violations.length > 0 && (
                  <span className="violation-count">{violations.length}</span>
                )}
              </h3>

              {violations.length === 0 ? (
                <div className="no-violations">
                  <p>✓ No violations detected</p>
                  <small>All events are being monitored in real-time</small>
                </div>
              ) : (
                <ul className="violations-list">
                  {violations.map((v, i) => (
                    <li key={i} className={`violation-item violation-item--${v.type}`}>
                      <span className="violation-number">{violations.length - i}</span>
                      <span className="violation-time">{v.time}</span>
                      <span className="violation-text">{v.text}</span>
                    </li>
                  ))}
                </ul>
              )}
            </div>

            {/* Monitored events legend */}
            <div className="proctoring-info">
              <h4>ℹ️ Monitored Events</h4>
              <div className="info-grid">
                {[
                  { icon: '👥', label: 'Multiple Faces' },
                  { icon: '📱', label: 'Devices / Books' },
                  { icon: '👁️', label: 'Eye Gaze Direction' },
                  { icon: '🔄', label: 'Tab Switches' },
                  { icon: '❌', label: 'Window Blur' },
                  { icon: '📋', label: 'Copy / Paste' },
                  { icon: '🖖️', label: 'Right Click' },
                  { icon: '⌨️', label: 'Ctrl Shortcuts' },
                  { icon: '🖥️', label: 'Fullscreen Exit' },
                ].map(({ icon, label }) => (
                  <div className="info-item" key={label}>
                    <span className="icon">{icon}</span>
                    {label}
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>

      </div>
    </div>
  );
}
