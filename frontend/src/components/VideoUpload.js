import React, { useState, useRef, useEffect, useCallback } from 'react';
import axios from 'axios';
import './VideoUpload.css';

const API_BASE_URL = process.env.REACT_APP_API_URL || 'http://localhost:5001';

const DIRECTION_META = {
  on_screen: { label: 'On Screen', emoji: '🟢', color: '#22c55e' },
  left: { label: 'Looking Away', emoji: '', color: '#ef4444' },
  right: { label: 'Looking Away', emoji: '', color: '#ef4444' },
  up: { label: 'Looking Away', emoji: '', color: '#f59e0b' },
  down: { label: 'Looking Away', emoji: '', color: '#f59e0b' },
};

function VideoUpload() {
  const [modelStatus, setModelStatus] = useState(null);
  const [selectedFile, setSelectedFile] = useState(null);
  const [dragging, setDragging] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [uploadPct, setUploadPct] = useState(0);
  const [result, setResult] = useState(null);
  const [videoBlobUrl, setVideoBlobUrl] = useState(null);
  const [error, setError] = useState(null);
  const [activeTab, setActiveTab] = useState('gaze');
  const [activeRow, setActiveRow] = useState(null);


  const videoRef = useRef(null);
  const gazeRefs = useRef({});
  const objectRefs = useRef({});
  const fileInputRef = useRef(null);
  const blobUrlRef = useRef(null);  // track for cleanup

  // ── Fetch model status on mount ────────────────────────────────────────────
  useEffect(() => {
    axios.get(`${API_BASE_URL}/model-status`)
      .then(r => setModelStatus(r.data))
      .catch(() => setModelStatus(null));
  }, []);
  // No more base64 Blob parsing! We use the direct streaming URL.

  // ── Video time → highlight current gaze row ────────────────────────────────
  useEffect(() => {
    const video = videoRef.current;
    if (!video || !result) return;
    const onTime = () => {
      const t = video.currentTime;
      const records = result.gaze_records;
      let best = null;
      for (let i = records.length - 1; i >= 0; i--) {
        if (records[i].timestamp_sec <= t) { best = i; break; }
      }
      if (best !== null && best !== activeRow) {
        setActiveRow(best);
        const el = gazeRefs.current[best];
        if (el) el.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
      }
    };
    video.addEventListener('timeupdate', onTime);
    return () => video.removeEventListener('timeupdate', onTime);
  }, [result, activeRow]);

  // ── Drag-and-drop handlers ─────────────────────────────────────────────────
  const onDragOver = useCallback(e => { e.preventDefault(); setDragging(true); }, []);
  const onDragLeave = useCallback(() => setDragging(false), []);
  const onDrop = useCallback(e => {
    e.preventDefault(); setDragging(false);
    const file = e.dataTransfer.files[0];
    if (file && file.type.startsWith('video/')) { setSelectedFile(file); setError(null); }
    else setError('Please drop a valid video file.');
  }, []);

  const onFileChange = e => {
    const file = e.target.files[0];
    if (file && file.type.startsWith('video/')) { setSelectedFile(file); setError(null); }
    else setError('Please select a valid video file.');
  };

  // ── Upload & process ───────────────────────────────────────────────────────
  const handleUpload = async () => {
    if (!selectedFile) { setError('Please select a video file first.'); return; }
    setUploading(true); setUploadPct(0); setError(null); setResult(null);

    const formData = new FormData();
    formData.append('video', selectedFile);
    formData.append('screen_width', window.screen.width || 1920);
    formData.append('screen_height', window.screen.height || 1080);
    formData.append('gaze_conf_threshold', '0.80');

    try {
      const resp = await axios.post(`${API_BASE_URL}/process-video`, formData, {
        onUploadProgress: e => setUploadPct(Math.round((e.loaded * 100) / e.total)),
        timeout: 0,
      });
      setResult(resp.data);
      setActiveTab('gaze');
      setActiveRow(null);
    } catch (err) {
      const msg = err.response?.data?.error || err.message;
      setError(`Processing failed: ${msg}`);
    } finally {
      setUploading(false);
    }
  };

  // ── Seek video to a timestamp ──────────────────────────────────────────────
  const seekTo = (sec, rowIdx) => {
    if (videoRef.current) videoRef.current.currentTime = sec;
    setActiveRow(rowIdx);
  };

  // ── Download helpers ───────────────────────────────────────────────────────
  const downloadVideo = () => {
    if (!result?.video_url) return;
    const a = document.createElement('a');
    a.href = `${API_BASE_URL}${result.video_url}`;
    a.download = 'annotated_gaze_video.mp4';
    a.click();
  };

  const downloadCSV = () => {
    if (!result) return;
    const headers = ['Frame', 'Timestamp', 'Direction', 'Confidence', 'Gaze X', 'Gaze Y', 'Zone', 'Pitch', 'Yaw', 'Roll'];
    const rows = result.gaze_records.map(r => [
      r.frame, r.timestamp_str, r.direction,
      `${(r.direction_confidence * 100).toFixed(1)}%`,
      r.gaze_x ?? '', r.gaze_y ?? '', r.zone ?? '',
      r.head_pose?.pitch ?? '', r.head_pose?.yaw ?? '', r.head_pose?.roll ?? '',
    ]);
    const csv = [headers, ...rows].map(r => r.join(',')).join('\n');
    const blob = new Blob([csv], { type: 'text/csv' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = 'gaze_log.csv';
    a.click();
  };

  // ── Render ─────────────────────────────────────────────────────────────────
  const summary = result?.summary;

  return (
    <div className="vu-root">

      {/* ── Calibration status banner ────────────────────────────────────── */}
      {modelStatus && (
        <div className={`vu-banner ${modelStatus.user_trained ? 'vu-banner--ok' : 'vu-banner--warn'}`}>
          {modelStatus.user_trained
            ? '✅ Personal calibration model ready — analysis will be personalised to you.'
            : '⚠️ No personal calibration found. Results may be inaccurate. Complete Calibration first.'}
        </div>
      )}

      {/* ── Upload card ──────────────────────────────────────────────────── */}
      <div className="vu-card">
        <h2 className="vu-title">📹 Video Upload &amp; Gaze Analysis</h2>
        <p className="vu-subtitle">
          Upload a recorded session video to analyse gaze (&ge;80% confidence) and detect objects frame by frame.
        </p>

        <div
          className={`vu-dropzone ${dragging ? 'vu-dropzone--active' : ''} ${selectedFile ? 'vu-dropzone--selected' : ''}`}
          onDragOver={onDragOver}
          onDragLeave={onDragLeave}
          onDrop={onDrop}
          onClick={() => fileInputRef.current?.click()}
        >
          <input ref={fileInputRef} type="file" accept="video/*" onChange={onFileChange} className="vu-file-hidden" />
          {selectedFile ? (
            <>
              <div className="vu-drop-icon">🎬</div>
              <p className="vu-drop-name">{selectedFile.name}</p>
              <p className="vu-drop-meta">{(selectedFile.size / 1024 / 1024).toFixed(1)} MB · Click to change</p>
            </>
          ) : (
            <>
              <div className="vu-drop-icon">📤</div>
              <p className="vu-drop-hint">Drag &amp; drop a video here, or <span className="vu-link">browse</span></p>
              <p className="vu-drop-meta">MP4, MOV, AVI, MKV, WebM supported</p>
            </>
          )}
        </div>

        {error && <div className="vu-error">{error}</div>}

        {uploading ? (
          <div className="vu-progress-wrap">
            <div className="vu-progress-bar">
              <div className="vu-progress-fill" style={{ width: `${uploadPct}%` }} />
            </div>
            <p className="vu-progress-label">
              {uploadPct < 100 ? `Uploading… ${uploadPct}%` : 'Processing frames — this may take a moment…'}
            </p>
          </div>
        ) : (
          <button className="vu-btn vu-btn--primary" onClick={handleUpload} disabled={!selectedFile}>
            🚀 Analyse Video
          </button>
        )}
      </div>

      {/* ── Results ──────────────────────────────────────────────────────── */}
      {result && (
        <>
          {/* Summary stat cards */}
          <div className="vu-summary-grid">
            <div className="vu-stat-card vu-stat-card--green">
              <span className="vu-stat-num">{summary.on_screen_pct}%</span>
              <span className="vu-stat-lbl">🟢 On Screen</span>
            </div>
            <div className="vu-stat-card vu-stat-card--red">
              <span className="vu-stat-num">{summary.off_screen_pct}%</span>
              <span className="vu-stat-lbl">🔴 Off Screen</span>
            </div>
            <div className="vu-stat-card vu-stat-card--blue">
              <span className="vu-stat-num">{summary.face_detected_pct}%</span>
              <span className="vu-stat-lbl">👤 Face Detected</span>
            </div>
            <div className="vu-stat-card vu-stat-card--orange">
              <span className="vu-stat-num">{summary.total_object_events}</span>
              <span className="vu-stat-lbl">📦 Object Events</span>
            </div>
            <div className="vu-stat-card vu-stat-card--purple">
              <span className="vu-stat-num">{summary.duration_seconds}s</span>
              <span className="vu-stat-lbl">⏱️ Duration</span>
            </div>
            <div className="vu-stat-card vu-stat-card--gray">
              <span className="vu-stat-num">{Math.round(summary.gaze_conf_threshold_used * 100)}%</span>
              <span className="vu-stat-lbl">🎯 Min Confidence</span>
            </div>
          </div>

          {/* Direction breakdown pills */}
          {Object.keys(summary.direction_counts).length > 0 && (
            <div className="vu-dir-pills">
              {Object.entries(summary.direction_counts).map(([dir, cnt]) => {
                const meta = DIRECTION_META[dir] || { label: dir, emoji: '❓', color: '#888' };
                return (
                  <span key={dir} className="vu-pill" style={{ borderColor: meta.color, color: meta.color }}>
                    {meta.emoji} {meta.label}: <strong>{cnt}</strong>
                  </span>
                );
              })}
            </div>
          )}

          {/* Video player + log side by side */}
          <div className="vu-results-layout">

            {/* Left: annotated video player */}
            <div className="vu-video-pane">
              <video
                ref={videoRef}
                className="vu-video-player"
                controls
                src={result.video_url ? `${API_BASE_URL}${result.video_url}` : ''}
              />


              <div className="vu-download-row">
                <button className="vu-btn vu-btn--secondary" onClick={downloadVideo}>⬇️ Download Video</button>
                <button className="vu-btn vu-btn--secondary" onClick={downloadCSV}>📄 Download CSV</button>
              </div>
            </div>

            {/* Right: tabs + scrollable log */}
            <div className="vu-log-pane">
              <div className="vu-tabs">
                <button
                  className={`vu-tab ${activeTab === 'gaze' ? 'vu-tab--active' : ''}`}
                  onClick={() => setActiveTab('gaze')}
                >
                  👁️ Gaze Log ({result.gaze_records.length})
                </button>
                <button
                  className={`vu-tab ${activeTab === 'objects' ? 'vu-tab--active' : ''}`}
                  onClick={() => setActiveTab('objects')}
                >
                  📦 Objects ({result.object_events.length})
                </button>
              </div>

              <div className="vu-table-wrap">
                {/* Gaze log tab */}
                {activeTab === 'gaze' && (
                  result.gaze_records.length === 0 ? (
                    <div className="vu-empty">
                      No gaze events with ≥80% confidence detected.<br />
                      Try completing <strong>Calibration</strong> first for better accuracy.
                    </div>
                  ) : (
                    <table className="vu-table">
                      <thead>
                        <tr>
                          <th>Time</th>
                          <th>Direction</th>
                          <th>Conf</th>
                          <th>Gaze X</th>
                          <th>Gaze Y</th>
                          <th>Zone</th>
                        </tr>
                      </thead>
                      <tbody>
                        {result.gaze_records.map((r, i) => {
                          const meta = DIRECTION_META[r.direction] || { label: r.direction, emoji: '❓', color: '#888' };
                          return (
                            <tr
                              key={i}
                              ref={el => (gazeRefs.current[i] = el)}
                              className={`vu-tr ${activeRow === i ? 'vu-tr--active' : ''}`}
                              onClick={() => seekTo(r.timestamp_sec, i)}
                              title="Click to jump to this moment in the video"
                            >
                              <td className="vu-td-ts">{r.timestamp_str}</td>
                              <td style={{ color: meta.color, fontWeight: 600 }}>{meta.emoji} {meta.label}</td>
                              <td>{(r.direction_confidence * 100).toFixed(0)}%</td>
                              <td>{r.gaze_x != null ? r.gaze_x : '—'}</td>
                              <td>{r.gaze_y != null ? r.gaze_y : '—'}</td>
                              <td><span className={`vu-zone vu-zone--${r.zone}`}>{r.zone ?? '—'}</span></td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  )
                )}

                {/* Object detections tab */}
                {activeTab === 'objects' && (
                  result.object_events.length === 0 ? (
                    <div className="vu-empty">No objects detected in this video.</div>
                  ) : (
                    <table className="vu-table">
                      <thead>
                        <tr>
                          <th>Time</th>
                          <th>Objects Detected</th>
                        </tr>
                      </thead>
                      <tbody>
                        {result.object_events.map((ev, i) => (
                          <tr
                            key={i}
                            ref={el => (objectRefs.current[i] = el)}
                            className="vu-tr"
                            onClick={() => {
                              if (videoRef.current) videoRef.current.currentTime = ev.timestamp_sec;
                            }}
                            title="Click to jump to this moment in the video"
                          >
                            <td className="vu-td-ts">{ev.timestamp_str}</td>
                            <td>
                              <div className="vu-obj-pills">
                                {ev.objects.map((o, j) => (
                                  <span key={j} className="vu-obj-pill">
                                    {o.object}
                                    <span className="vu-obj-conf">{(o.confidence * 100).toFixed(0)}%</span>
                                  </span>
                                ))}
                              </div>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  )
                )}
              </div>
            </div>
          </div>
        </>
      )}
    </div>
  );
}

export default VideoUpload;
