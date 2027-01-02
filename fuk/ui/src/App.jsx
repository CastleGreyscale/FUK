/**
 * FUK Generation Pipeline - Main App
 */

import { useState, useEffect, useCallback } from 'react';
import {Loader2, AlertCircle, FukMonogram } from './components/Icons';
import ProjectBar from './components/ProjectBar';
import ImageTab from './tabs/ImageTab';
import VideoTab from './tabs/VideoTab';
import PreprocessTab from './tabs/PreprocessTab';
import PostprocessTab from './tabs/PostprocessTab';
import LayersTab from './tabs/LayersTab';
import ExportTab from './tabs/ExportTab';
import UtilitiesTab from './tabs/UtilitiesTab';
import StoryboardTab from './tabs/StoryboardTab';
import TagManagerModal from './components/TagManagerModal';
import FileBrowserHost from './components/FileBrowser';
import JobPopup from './components/JobPopup';
import JobAlerts from './components/JobAlerts';
import TabErrorBoundary from './components/TabErrorBoundary';
import { fetchConfig } from './utils/api';
import { setUiDefaults } from './utils/uiDefaults';
import { useProject } from './hooks/useProject';
import { GenerationHistory } from './components';
import { useActiveTab } from './hooks/useActiveTab';
import { useOpenResult } from './hooks/useOpenResult';
import { useKeyboardShortcuts } from './hooks/useKeyboardShortcuts';

export default function App() {
  const project = useProject();
  const [activeTab, setActiveTab] = useActiveTab(project, 'image');
  const openedResults = useOpenResult(project, setActiveTab);
  const [config, setConfig] = useState(null);
  const [status, setStatus] = useState('loading');
  const [historyCollapsed, setHistoryCollapsed] = useState(false);
  const [historyFullscreen, setHistoryFullscreen] = useState(false);
  const [playbackFPS, setPlaybackFPS] = useState(24); // Video playback FPS (6-48)
  // Tag manager popup: null when closed, else the TagManager focusRequest.
  const [tagModal, setTagModal] = useState(null);

  useKeyboardShortcuts({
    activeTab,
    setActiveTab,
    historyCollapsed,
    setHistoryCollapsed,
    historyFullscreen,
    setHistoryFullscreen,
  });
  
  // `fuk-open-tag-manager` (anything, detail `{marker, history}`) and the
  // `t` / Alt+T shortcut open the tag popup. A bare `t` while it's open is
  // left to the modal, which closes itself after a dirty-form check.
  useEffect(() => {
    const handler = (e) => {
      const { marker = null, history = false } = e.detail || {};
      setTagModal(cur => (
        cur && !marker && e.type === 'fuk-shortcut-tag-manager' ? cur : { marker, history }
      ));
    };
    window.addEventListener('fuk-open-tag-manager', handler);
    window.addEventListener('fuk-shortcut-tag-manager', handler);
    return () => {
      window.removeEventListener('fuk-open-tag-manager', handler);
      window.removeEventListener('fuk-shortcut-tag-manager', handler);
    };
  }, []);

  // Convert FPS to playback rate (assuming 24fps source)
  const playbackSpeed = playbackFPS / 24;

 
  // Load config on mount
  useEffect(() => {
    loadConfig();
  }, []);

  const loadConfig = async () => {
    try {
      const data = await fetchConfig();
      console.log('Config loaded:', data);
      console.log('Available LoRAs:', data.models.loras);
      setUiDefaults(data.defaults?.ui);
      setConfig(data);
      setStatus('ready');
    } catch (error) {
      console.error('Failed to load config:', error);
      setStatus('error');
    }
  };

  // Handle folder browser
  const handleBrowseFolder = useCallback(async () => {
    try {
      await project.openFolderBrowser();
    } catch (err) {
      console.error('Folder browser error:', err);
      // Don't alert on cancel
      if (!err.message?.includes('cancel')) {
        alert(`Failed to open folder: ${err.message}`);
      }
    }
  }, [project]);

  // Handle save
  const handleSave = useCallback(async () => {
    try {
      await project.save();
      console.log('âœ“ Project saved');
    } catch (err) {
      alert(`Failed to save: ${err.message}`);
    }
  }, [project]);

  // Handle new shot
  const handleNewShot = useCallback(async (shotNumber) => {
    try {
      const newFilename = await project.createNewShot(shotNumber);
      console.log('âœ“ New shot created:', newFilename);
    } catch (err) {
      alert(`Failed to create new shot: ${err.message}`);
    }
  }, [project]);

  // Handle new project
  const handleNewProject = useCallback(async (projectName) => {
    try {
      const newFilename = await project.createProject(projectName);
      console.log('âœ“ New project created:', newFilename);
    } catch (err) {
      alert(`Failed to create project: ${err.message}`);
    }
  }, [project]);

  // Loading state
  if (status === 'loading') {
    return (
      <div className="fuk-loading">
        <div className="fuk-loading-content">
          <Loader2 className="animate-spin" />
          <p>Loading FUK Generation Pipeline...</p>
        </div>
      </div>
    );
  }

  // Error state
  if (status === 'error') {
    return (
      <div className="fuk-error">
        <div className="fuk-error-content">
          <AlertCircle />
          <h2 className="fuk-error-title">Cannot Connect to Server</h2>
          <p className="fuk-error-message">
            Make sure the backend server is running on port 8000.
          </p>
          <pre className="fuk-error-code">python fuk_web_server.py</pre>
          <button onClick={loadConfig} className="fuk-btn fuk-btn-secondary">
            Retry
          </button>
        </div>
      </div>
    );
  }

  // Render active tab with project state
  const renderTab = () => {
    const tabProps = {
      config,
      activeTab,
      setActiveTab,
      project, // Pass project for state access
      playbackSpeed, // Global video playback speed
    };

    switch (activeTab) {
      case 'image':
        return <ImageTab {...tabProps} />;
      case 'video':
        return <VideoTab {...tabProps} />;
      case 'preprocess':
         return <PreprocessTab {...tabProps} />;
      case 'postprocess':
        return <PostprocessTab {...tabProps} />;
      case 'layers':
        return <LayersTab {...tabProps} />;
      case 'export':
        return <ExportTab {...tabProps} />;
      case 'utilities':
        return <UtilitiesTab {...tabProps} />;
      case 'storyboard':
        return <StoryboardTab {...tabProps} />;
      default:
        return null;
    }
  };

  return (
    <div className="fuk-app">
      {/* Header */}
      <header className="fuk-header">
        <div className="fuk-header-content">
          <div className="fuk-header-inner">
            <div className="fuk-logo">
              <FukMonogram />
            </div>
            <div>
              <h1 className="fuk-title">Framework for Unified Kreation</h1>
            
            </div>
            
            {/* Playback FPS Control - Right Side */}
            <div className="fuk-playback-control">
              <label>
                <span className="fuk-playback-fps">FPS: {playbackFPS}</span>
                <input
                  type="range"
                  className="fuk-slider"
                  min="6"
                  max="48"
                  step="6"
                  value={playbackFPS}
                  onChange={(e) => setPlaybackFPS(parseInt(e.target.value))}
                />
              </label>
            </div>

            <button
              className="fuk-btn fuk-btn-secondary fuk-header-tags-btn"
              onClick={() => setTagModal({ marker: null, history: false })}
              title="Manage tags (t)"
            >
              # Tags
            </button>
          </div>
        </div>
      </header>

      {/* Project Bar */}
      <ProjectBar
        projectFolder={project.projectFolder}
        projectName={project.projectName}
        currentFileInfo={project.currentFileInfo}
        shots={project.shots}
        hasUnsavedChanges={project.hasUnsavedChanges}
        isSaving={project.isSaving}
        isLoading={project.isLoading}
        hasFiles={project.projectFiles.length > 0}
        onBrowseFolder={handleBrowseFolder}
        onSwitchShot={project.switchShot}
        onSave={handleSave}
        onNewShot={handleNewShot}
        onNewProject={handleNewProject}
      />

      {/* Main Content */}
      <main className="fuk-main">
        {/* Keyed by tab, so switching tabs also clears a caught error, and by
            opened result, so a job's link works on the tab it points to. */}
        <TabErrorBoundary
          key={`${activeTab}:${openedResults}`}
          tabName={activeTab}
          onSwitchTab={setActiveTab}
          onResetTab={() => {
            // Drop this tab's restored result (lastPostprocessPreview, ...).
            const last = project?.projectState?.lastState || {};
            const cleared = Object.fromEntries(
              Object.keys(last)
                .filter(k => k.toLowerCase().includes(activeTab))
                .map(k => [k, null]));
            if (Object.keys(cleared).length) project?.updateLastState?.(cleared);
          }}
        >
          {renderTab()}
        </TabErrorBoundary>

      </main>
              <GenerationHistory
          project={project}
          collapsed={historyCollapsed}
          onToggle={() => setHistoryCollapsed(!historyCollapsed)}
          galleryOpen={historyFullscreen}
          onGalleryOpenChange={setHistoryFullscreen}
          playbackSpeed={playbackSpeed}
          onPlaybackSpeedChange={(speed) => setPlaybackFPS(Math.round(speed * 24))}
        />

      {tagModal && (
        <TagManagerModal
          project={project}
          focusRequest={tagModal}
          onClose={() => setTagModal(null)}
        />
      )}

      <JobPopup />
      <JobAlerts setActiveTab={setActiveTab} />

      <FileBrowserHost projectFolder={project.projectFolder} />
    </div>
  );
}