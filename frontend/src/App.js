import React, { useState } from 'react';
import './App.css';
import Dashboard from './components/Dashboard';
import LivePrediction from './components/LivePrediction';
import VideoUpload from './components/VideoUpload';
import Calibration from './components/Calibration';
import Proctoring from './components/Proctoring';

function App() {
  const [currentView, setCurrentView] = useState('dashboard');

  const renderView = () => {
    switch (currentView) {
      case 'live':
        return <LivePrediction />;
      case 'video':
        return <VideoUpload />;
      case 'calibration':
        return <Calibration />;
      case 'proctoring':
        return <Proctoring />;
      case 'dashboard':
      default:
        return <Dashboard />;
    }
  };

  return (
    <div className="App">
      <header className="app-header">
        <h1>🎯 Gaze Detection System</h1>
        <p>Real-time Eye Gaze Tracking & Calibration</p>
      </header>

      <nav className="nav-tabs">
        <button
          className={`nav-button ${currentView === 'dashboard' ? 'active' : ''}`}
          onClick={() => setCurrentView('dashboard')}
        >
          Dashboard
        </button>
        <button
          className={`nav-button ${currentView === 'live' ? 'active' : ''}`}
          onClick={() => setCurrentView('live')}
        >
          Live Tracking
        </button>
        <button
          className={`nav-button ${currentView === 'video' ? 'active' : ''}`}
          onClick={() => setCurrentView('video')}
        >
          Video Upload
        </button>
        <button
          className={`nav-button ${currentView === 'calibration' ? 'active' : ''}`}
          onClick={() => setCurrentView('calibration')}
        >
          Calibration
        </button>
        <button
          className={`nav-button ${currentView === 'proctoring' ? 'active' : ''}`}
          onClick={() => setCurrentView('proctoring')}
        >
          Proctoring
        </button>
      </nav>

      <main className="app-main">
        {renderView()}
      </main>

      <footer className="app-footer">
        <p>Gaze Detection System © 2024 | All rights reserved</p>
      </footer>
    </div>
  );
}

export default App;
