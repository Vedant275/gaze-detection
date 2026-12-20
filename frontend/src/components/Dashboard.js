import React from 'react';
import './Dashboard.css';

function Dashboard() {
  return (
    <div className="dashboard">
      <div className="dashboard-container">
        <div className="welcome-section">
          <h2>Welcome to Gaze Detection System</h2>
          <p>
            This application enables real-time eye gaze tracking using advanced
            computer vision and machine learning techniques.
          </p>
        </div>

        <div className="features-grid">
          <div className="feature-card">
            <div className="feature-icon">📹</div>
            <h3>Live Webcam Prediction</h3>
            <p>
              Real-time gaze tracking directly from your webcam. See where you're
              looking with instant predictions.
            </p>
            <div className="feature-status">✓ Ready</div>
          </div>

          <div className="feature-card">
            <div className="feature-icon">🎬</div>
            <h3>Video Processing</h3>
            <p>
              Upload recorded videos to get gaze tracking data for each frame with
              visual overlay of gaze points.
            </p>
            <div className="feature-status">✓ Ready</div>
          </div>

          <div className="feature-card">
            <div className="feature-icon">🎯</div>
            <h3>Calibration</h3>
            <p>
              Calibrate the system by looking at points on your screen. Improves
              accuracy for personalized predictions.
            </p>
            <div className="feature-status">✓ Ready</div>
          </div>

          <div className="feature-card">
            <div className="feature-icon">📊</div>
            <h3>Real-time Analytics</h3>
            <p>
              View head pose estimation (pitch, yaw, roll) alongside gaze point
              predictions in real-time.
            </p>
            <div className="feature-status">✓ Ready</div>
          </div>
        </div>

        <div className="stats-section">
          <div className="stat-box">
            <h4>Model Status</h4>
            <p className="stat-value">✓ Loaded</p>
          </div>
          <div className="stat-box">
            <h4>API Connection</h4>
            <p className="stat-value">✓ Connected</p>
          </div>
          <div className="stat-box">
            <h4>Camera Access</h4>
            <p className="stat-value">⚠ Not checked</p>
          </div>
        </div>

        <div className="getting-started">
          <h3>Getting Started</h3>
          <ol>
            <li><strong>Live Prediction:</strong> Click the "Live Prediction" tab to start real-time gaze tracking</li>
            <li><strong>Upload Videos:</strong> Use "Video Upload" to process pre-recorded videos</li>
            <li><strong>Calibrate:</strong> Run calibration to improve accuracy for your specific setup</li>
            <li><strong>Monitor:</strong> View real-time head pose and gaze point data</li>
          </ol>
        </div>
      </div>
    </div>
  );
}

export default Dashboard;
