import React, { useRef, useState, useEffect, useCallback } from 'react';
import axios from 'axios';
import './Calibration.css';

const API_BASE_URL = process.env.REACT_APP_API_URL || 'http://localhost:5001';

// ─────────────────────────────────────────────────────────────
// Timing constants
// ─────────────────────────────────────────────────────────────
const TRAVEL_MS = 600;   // ms the dot takes to "move" to a new position (no capture)
const FIXATION_MS = 2000;  // ms the dot stays still and we capture frames
const CAPTURE_MS = 150;   // interval between frame captures during fixation
// Total per point ≈ TRAVEL_MS + FIXATION_MS ≈ 2.1 s

// ─────────────────────────────────────────────────────────────
// Phase 2: Off-screen directions
// ─────────────────────────────────────────────────────────────
const PHASE2_DIRECTIONS = [
  { key: 'left', icon: '⬅️', label: 'LEFT', hint: 'Look to the LEFT of your screen — past the left edge' },
  { key: 'right', icon: '➡️', label: 'RIGHT', hint: 'Look to the RIGHT of your screen — past the right edge' },
  { key: 'up', icon: '⬆️', label: 'UP', hint: 'Look ABOVE your screen — past the top edge' },
  { key: 'down', icon: '⬇️', label: 'DOWN', hint: 'Look BELOW your screen — past the bottom edge' },
];
const PHASE2_FIXATION_MS = 2000;
const PHASE2_CAPTURE_MS = 133;   // ~15 frames over 2 s

function Calibration() {
  const videoRef = useRef(null);
  const viewportRef = useRef({ width: 1920, height: 1080 }); // actual CSS viewport at calibration start
  const [isCalibrating, setIsCalibrating] = useState(false);
  const [message, setMessage] = useState('Click "Start Calibration" to begin');
  const [progress, setProgress] = useState(0);   // 0-100 fixation fill
  const [pointVisible, setPointVisible] = useState(false);
  const [phase, setPhase] = useState('idle'); // idle|calibrating|training|phase2|phase2training|done|error
  const [trainResult, setTrainResult] = useState(null);
  const [modelStatus, setModelStatus] = useState(null);
  const [isFixating, setIsFixating] = useState(false); // true during capture window

  // Phase 2 state
  const [phase2Step, setPhase2Step] = useState(0);    // 0-3 = left/right/up/down
  const [phase2Progress, setPhase2Progress] = useState(0);    // 0-100
  const [phase2Counting, setPhase2Counting] = useState(false);
  const phase1SamplesRef = useRef([]);  // stores Phase 1 samples for /calibration-offscreen
  const offscreenRef = useRef({ left: [], right: [], up: [], down: [] });
  const dotPosRef = useRef({ x: 0, y: 0 });
  const dotWrapperRef = useRef(null);

  // ── Fetch model status on mount ──────────────────────────────
  useEffect(() => {
    axios.get(`${API_BASE_URL}/model-status`)
      .then(r => setModelStatus(r.data))
      .catch(() => { });
  }, []);

  // ── Fullscreen helpers ────────────────────────────────────────
  const enterFullscreen = async () => {
    try {
      if (document.documentElement.requestFullscreen)
        await document.documentElement.requestFullscreen();
      else if (document.documentElement.webkitRequestFullscreen)
        await document.documentElement.webkitRequestFullscreen();
      await new Promise(r => setTimeout(r, 200));
    } catch (_) { }
  };

  const exitFullscreen = () => {
    try {
      if (document.fullscreenElement && document.exitFullscreen)
        document.exitFullscreen();
      else if (document.webkitFullscreenElement && document.webkitExitFullscreen)
        document.webkitExitFullscreen();
    } catch (_) { }
  };

  // ── Start calibration session ─────────────────────────────────
  const startCalibration = async () => {
    setPhase('calibrating');
    setTrainResult(null);

    try {
      await enterFullscreen();

      await new Promise(r => setTimeout(r, 300));
      const width = window.innerWidth;
      const height = window.innerHeight;
      console.log(`[Calibration] Viewport after fullscreen: ${width}x${height}`);
      viewportRef.current = { width, height };  // store for use in trainModel

      setIsCalibrating(true);
      setPointVisible(false);          // dot appears when pursuit starts
      setMessage('Get ready…');

      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: 640, height: 480 }
      });
      videoRef.current.srcObject = stream;

      setTimeout(() => {
        runSmoothPursuit(width, height);
      }, 1000);
    } catch (err) {
      alert(`Could not start calibration: ${err.message}`);
      setMessage(`Error: ${err.message}`);
      setPhase('idle');
      exitFullscreen();
    }
  };

  // ── Smooth Pursuit loop ──────────────────────────────────────
  const runSmoothPursuit = useCallback((width, height) => {
    setIsCalibrating(true);
    setPointVisible(true);
    setIsFixating(true);
    setMessage('👁 Follow the moving dot naturally…');

    const DURATION_MS = 15000; // 15 seconds
    const CAPTURE_INTERVAL_MS = 150;
    const startTime = Date.now();
    const pointSamples = [];
    let animationFrameId;

    axios.post(`${API_BASE_URL}/reset-tracker`).catch(() => { });

    const margin = 50;
    const w2 = (width - margin * 2) / 2;
    const h2 = (height - margin * 2) / 2;

    const animate = () => {
      const elapsed = Date.now() - startTime;
      let t = elapsed / DURATION_MS;
      if (t > 1) t = 1;

      setProgress(Math.min(100, t * 100));

      // Parametric path (Lissajous curve wrapping corners and center)
      const x = margin + w2 + w2 * Math.sin(t * Math.PI * 4); // 2 horizontal loops
      const y = margin + h2 + h2 * Math.sin(t * Math.PI * 6); // 3 vertical loops

      dotPosRef.current = { x, y };

      if (dotWrapperRef.current) {
        dotWrapperRef.current.style.left = `${x}px`;
        dotWrapperRef.current.style.top = `${y}px`;
      }

      if (t < 1) {
        animationFrameId = requestAnimationFrame(animate);
      }
    };
    animationFrameId = requestAnimationFrame(animate);

    const captureInterval = setInterval(() => {
      const elapsed = Date.now() - startTime;
      if (elapsed > DURATION_MS) {
        clearInterval(captureInterval);
        cancelAnimationFrame(animationFrameId);

        setIsCalibrating(false);
        setPointVisible(false);
        setIsFixating(false);
        exitFullscreen();
        phase1SamplesRef.current = pointSamples;
        trainModel(pointSamples, width, height);
        return;
      }

      try {
        const w = videoRef.current?.videoWidth;
        const h = videoRef.current?.videoHeight;
        if (!w || !h) return;

        const canvas = document.createElement('canvas');
        canvas.width = w; canvas.height = h;
        canvas.getContext('2d').drawImage(videoRef.current, 0, 0);

        const currentPt = [dotPosRef.current.x, dotPosRef.current.y];

        canvas.toBlob(async blob => {
          if (!blob) return;
          const fd = new FormData();
          fd.append('image', blob, 'frame.jpg');
          try {
            const res = await axios.post(`${API_BASE_URL}/extract-features`, fd);
            if (res.data.face_detected) {
              pointSamples.push({
                screen_x: currentPt[0],
                screen_y: currentPt[1],
                features: {
                  left_iris_x: res.data.left_iris_x,
                  left_iris_y: res.data.left_iris_y,
                  right_iris_x: res.data.right_iris_x,
                  right_iris_y: res.data.right_iris_y,
                  left_iris_x_norm: res.data.left_iris_x_norm,
                  left_iris_y_norm: res.data.left_iris_y_norm,
                  right_iris_x_norm: res.data.right_iris_x_norm,
                  right_iris_y_norm: res.data.right_iris_y_norm,
                  inter_iris_ratio: res.data.inter_iris_ratio,
                  left_eye_x_ratio: res.data.left_eye_x_ratio,
                  left_eye_y_ratio: res.data.left_eye_y_ratio,
                  right_eye_x_ratio: res.data.right_eye_x_ratio,
                  right_eye_y_ratio: res.data.right_eye_y_ratio,
                  left_iris_x_screen: res.data.left_iris_x_screen,
                  left_iris_y_screen: res.data.left_iris_y_screen,
                  right_iris_x_screen: res.data.right_iris_x_screen,
                  right_iris_y_screen: res.data.right_iris_y_screen,
                  yaw: res.data.yaw,
                  pitch: res.data.pitch,
                  roll: res.data.roll,
                }
              });
            }
          } catch (_) { }
        }, 'image/jpeg', 0.8);
      } catch (_) { }
    }, CAPTURE_INTERVAL_MS);

    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // ── Train SVR model via backend ───────────────────────────────
  const trainModel = async (samples, screenWidth, screenHeight) => {
    setPhase('training');
    setMessage(`Training coordinate model on ${samples.length} samples…`);
    try {
      const res = await axios.post(`${API_BASE_URL}/calibration-data`, {
        screen_width: screenWidth,
        screen_height: screenHeight,
        samples,
      });
      if (res.data.success) {
        setTrainResult(res.data);
        // Phase 1 SVR done — kick off Phase 2 off-screen eye calibration
        const status = await axios.get(`${API_BASE_URL}/model-status`);
        setModelStatus(status.data);
        startPhase2();
      } else {
        setPhase('error');
        setMessage(`Training failed: ${res.data.message}`);
      }
    } catch (err) {
      setPhase('error');
      setMessage(`Training error: ${err.message}`);
    }
  };

  // ── Phase 2: capture one off-screen direction ─────────────────
  const captureOffscreenDirection = useCallback((directionKey, onDone) => {
    const samples = [];
    const start = Date.now();
    setPhase2Progress(0);
    setPhase2Counting(true);

    const iv = setInterval(async () => {
      const elapsed = Date.now() - start;
      setPhase2Progress(Math.min(100, (elapsed / PHASE2_FIXATION_MS) * 100));

      if (elapsed >= PHASE2_FIXATION_MS) {
        clearInterval(iv);
        setPhase2Counting(false);
        onDone(samples);
        return;
      }

      try {
        const video = videoRef.current;
        if (!video || !video.videoWidth) return;
        const canvas = document.createElement('canvas');
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
        canvas.getContext('2d').drawImage(video, 0, 0);
        canvas.toBlob(async blob => {
          if (!blob) return;
          const fd = new FormData();
          fd.append('image', blob, 'frame.jpg');
          const res = await axios.post(`${API_BASE_URL}/extract-features`, fd);
          if (res.data.face_detected) samples.push(res.data);
        }, 'image/jpeg', 0.8);
      } catch (_) { }
    }, PHASE2_CAPTURE_MS);
  }, []);

  // ── Phase 2: step through all 4 directions ────────────────────
  const startPhase2 = useCallback(() => {
    offscreenRef.current = { left: [], right: [], up: [], down: [] };
    setPhase2Step(0);
    setPhase('phase2');
    setMessage('Phase 2: Eye Off-Screen Calibration');
  }, []);

  const handlePhase2Capture = useCallback((stepIndex) => {
    const dir = PHASE2_DIRECTIONS[stepIndex];
    captureOffscreenDirection(dir.key, (samples) => {
      offscreenRef.current[dir.key] = samples;
      if (stepIndex + 1 < PHASE2_DIRECTIONS.length) {
        // small pause then next direction
        setTimeout(() => setPhase2Step(stepIndex + 1), 600);
      } else {
        // All 4 done — submit
        submitOffscreenCalibration();
      }
    });
  }, [captureOffscreenDirection]); // eslint-disable-line

  // ── Phase 2: submit to backend ────────────────────────────────
  const submitOffscreenCalibration = async () => {
    setPhase('phase2training');
    setMessage('Training eye-gaze classifier on your real data…');
    try {
      const res = await axios.post(`${API_BASE_URL}/calibration-offscreen`, {
        on_screen_features: phase1SamplesRef.current,
        offscreen: offscreenRef.current,
      });
      // Stop camera now that both phases are done
      if (videoRef.current?.srcObject)
        videoRef.current.srcObject.getTracks().forEach(t => t.stop());

      if (res.data.success) {
        setPhase('done');
        setMessage(`✓ Both models trained! ${res.data.message}`);
      } else {
        // Non-fatal — SVR still works, just no gaze classifier
        setPhase('done');
        setMessage(`✓ Coordinate model ready. Classifier: ${res.data.message}`);
      }
    } catch (err) {
      if (videoRef.current?.srcObject)
        videoRef.current.srcObject.getTracks().forEach(t => t.stop());
      setPhase('done');  // still allow using SVR
      setMessage(`✓ Coordinate model ready. (Classifier failed: ${err.message})`);
    }
  };



  // ── Cancel ────────────────────────────────────────────────────
  const stopCalibration = () => {
    if (videoRef.current?.srcObject)
      videoRef.current.srcObject.getTracks().forEach(t => t.stop());
    exitFullscreen();
    setIsCalibrating(false);
    setPointVisible(false);
    setIsFixating(false);
    setProgress(0);
    setPhase('idle');
    setMessage('Calibration cancelled');
  };

  // ── Reset (delete user model) ─────────────────────────────────
  const resetModel = async () => {
    try {
      await axios.post(`${API_BASE_URL}/reset-model`);
      const status = await axios.get(`${API_BASE_URL}/model-status`);
      setModelStatus(status.data);
      setPhase('idle');
      setTrainResult(null);
      setMessage('Model reset. Calibrate again for best accuracy.');
    } catch (err) {
      setMessage(`Reset failed: ${err.message}`);
    }
  };

  // ── Exit fullscreen cancels session ──────────────────────────
  useEffect(() => {
    const onFsChange = () => {
      if (!document.fullscreenElement && !document.webkitFullscreenElement && isCalibrating)
        stopCalibration();
    };
    document.addEventListener('fullscreenchange', onFsChange);
    document.addEventListener('webkitfullscreenchange', onFsChange);
    return () => {
      document.removeEventListener('fullscreenchange', onFsChange);
      document.removeEventListener('webkitfullscreenchange', onFsChange);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [isCalibrating]);

  const ringCircumference = 163.4;

  return (
    <div className="calibration">

      {/* ── Fullscreen overlay ── */}
      {/* ── Fullscreen overlay ── */}
      {isCalibrating && (
        <div className="cal-overlay">
          {/* Active dot */}
          {pointVisible && (
            <div className="cal-dot-wrapper"
              ref={dotWrapperRef}
              style={{ left: dotPosRef.current.x, top: dotPosRef.current.y }}>
              <svg className="cal-ring" viewBox="0 0 60 60">
                <circle cx="30" cy="30" r="26" className="cal-ring-bg" />
                <circle cx="30" cy="30" r="26" className="cal-ring-fill"
                  strokeDasharray={`${(progress / 100) * 163.36} 163.36`} />
              </svg>
              <div className="cal-dot" />
              <div className="cal-pulse" />
            </div>
          )}

          <div className="cal-hud">
            <span>👁 Follow the dot</span>
            <span className="cal-hud-count">
              {Math.round(progress)}%
            </span>
          </div>

          <button className="cal-cancel-btn" onClick={stopCalibration}>✕ Cancel</button>
        </div>
      )}

      {/* ── Training overlay ── */}
      {(phase === 'training' || phase === 'phase2training') && (
        <div className="cal-overlay cal-training-overlay">
          <div className="cal-training-box">
            <div className="cal-spinner" />
            <h2>{phase === 'training' ? 'Training coordinate model…' : 'Training eye-gaze classifier…'}</h2>
            <p>{phase === 'training' ? 'Fitting SVR on your on-screen data' : 'Learning your personal off-screen eye angles'}</p>
          </div>
        </div>
      )}

      {/* ── Phase 2 overlay ── */}
      {phase === 'phase2' && (() => {
        const dir = PHASE2_DIRECTIONS[phase2Step];
        const prevDone = PHASE2_DIRECTIONS.slice(0, phase2Step);
        return (
          <div className="cal-overlay cal-phase2-overlay">
            <div className="cal-phase2-box">

              {/* Step indicator */}
              <div className="cal-phase2-steps">
                {PHASE2_DIRECTIONS.map((d, i) => (
                  <div key={d.key} className={`cal-phase2-step ${i < phase2Step ? 'done' : i === phase2Step ? 'active' : ''
                    }`}>
                    {i < phase2Step ? '✓' : d.icon}
                  </div>
                ))}
              </div>

              {/* Big direction arrow */}
              <div className="cal-phase2-arrow">{dir.icon}</div>
              <h2 className="cal-phase2-title">Look <strong>{dir.label}</strong></h2>
              <p className="cal-phase2-hint">{dir.hint}</p>

              {/* Progress ring / Start button */}
              {phase2Counting ? (
                <div className="cal-phase2-ring-wrap">
                  <svg className="cal-phase2-ring" viewBox="0 0 80 80">
                    <circle cx="40" cy="40" r="34" className="cal-ring-bg" />
                    <circle cx="40" cy="40" r="34" className="cal-ring-fill cal-ring-fill--green"
                      strokeDasharray={`${(phase2Progress / 100) * 213.6} 213.6`} />
                  </svg>
                  <span className="cal-phase2-ring-label">
                    {Math.round(phase2Progress)}%
                  </span>
                </div>
              ) : (
                <button
                  className="btn btn-primary btn-lg cal-phase2-start"
                  onClick={() => handlePhase2Capture(phase2Step)}
                >
                  👁️ Start Capturing
                </button>
              )}

              <p className="cal-phase2-done-text">
                {prevDone.length > 0 && `✓ ${prevDone.map(d => d.label).join(', ')} captured`}
              </p>
            </div>
          </div>
        );
      })()}

      {/* ── Normal page UI ── */}
      <div className="calibration-container">
        <div className="calibration-section">
          <h2>🎯 System Calibration</h2>
          <p className="description">
            Calibration captures your eye positions at <strong>16 positions</strong> across
            the full screen — including the true corners and edges — and trains a
            personal model specific to your camera and screen setup.
          </p>

          {modelStatus && (
            <div className={`model-status-banner ${modelStatus.user_trained ? 'trained' : 'untrained'}`}>
              {modelStatus.user_trained ? '✅' : '⚠️'} {modelStatus.message}
            </div>
          )}

          <div className="video-wrapper">
            <video ref={videoRef} autoPlay playsInline className="calibration-video" />
          </div>

          <div className="controls">
            {(phase === 'idle' || phase === 'done' || phase === 'error') && (
              <button className="btn btn-primary btn-lg" onClick={startCalibration}>
                🎯 {phase === 'done' ? 'Re-Calibrate' : 'Start Calibration'}
              </button>
            )}
            {phase === 'calibrating' && (
              <button className="btn btn-danger btn-lg" onClick={stopCalibration}>
                ✕ Cancel
              </button>
            )}
            {(phase === 'done' || phase === 'idle') && modelStatus?.user_trained && (
              <button className="btn btn-secondary btn-lg" onClick={resetModel}
                title="Delete personal model and restore pretrained baseline">
                🔄 Reset Model
              </button>
            )}
          </div>
        </div>

        <div className="info-section">
          <div className="info-panel">
            <h3>📍 Status</h3>
            <p className="status-message">{message}</p>
            {phase === 'done' && trainResult && (
              <p className="success-detail">
                {trainResult.samples_used} eye samples used to train your model.
              </p>
            )}
          </div>

          <div className="info-panel">
            <h3>ℹ️ Instructions</h3>
            <ol className="instructions">
              <li>Click <strong>"Start Calibration"</strong></li>
              <li>Page goes fullscreen — a red dot will appear</li>
              <li>Keep your head still and <strong>follow the dot smoothly with your eyes</strong></li>
              <li>The dot will trace an infinity pattern for 15 seconds</li>
              <li>Go to <strong>Live Prediction</strong> to test it!</li>
            </ol>
          </div>
        </div>
      </div>
    </div>
  );
}

export default Calibration;
