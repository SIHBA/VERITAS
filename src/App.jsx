import { useEffect, useRef, useState } from 'react'
import {
  Activity, AudioLines, ChevronRight, CircleHelp,
  FileSearch, Fingerprint, Home, Image, Moon,
  Settings, ShieldCheck, Sun, Video, UploadCloud,
  Clock3, ArrowLeft, File, X, CheckCircle2,
  AlertCircle, LoaderCircle, Download, FileJson
} from 'lucide-react'
import './App.css'

const API_URL = 'http://127.0.0.1:8000'
const MAX_SIZE = 500 * 1024 * 1024

const modules = {
  'Image Analysis': {
    icon: Image,
    type: 'image',
    extensions: ['jpg', 'jpeg', 'png', 'bmp', 'gif', 'webp', 'tif', 'tiff'],
    formats: 'JPG, JPEG, PNG, BMP, GIF, WEBP, TIFF',
    description: 'Examine images for potential manipulation using deep learning and forensic indicators.',
    color: 'purple',
  },
  'Audio Analysis': {
    icon: AudioLines,
    type: 'audio',
    extensions: ['wav', 'mp3', 'flac', 'ogg', 'aac', 'm4a'],
    formats: 'WAV, MP3, FLAC, OGG, AAC, M4A',
    description: 'Analyse audio recordings for potential spoofing and synthetic speech.',
    color: 'blue',
  },
  'Video Analysis': {
    icon: Video,
    type: 'video',
    extensions: ['mp4', 'mov', 'm4v', 'avi', 'mkv', 'webm'],
    formats: 'MP4, MOV, M4V, AVI, MKV, WEBM',
    description: 'Examine sampled video frames and facial manipulation indicators.',
    color: 'orange',
  },
}

const navigation = [
  { label: 'Overview', icon: Home },
  { label: 'Image Analysis', icon: Image },
  { label: 'Audio Analysis', icon: AudioLines },
  { label: 'Video Analysis', icon: Video },
  { label: 'Forensic Evidence', icon: Fingerprint },
]

function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} bytes`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`
}

function ResultPanel({ result }) {
  const detection = result.detection || {}
  const evidence = result.evidence || {}
  const interpretation = result.interpretation?.interpretation || 'inconclusive'
  const probabilities = detection.probabilities || {}
  const videoStats = detection.video_statistics || {}
  const ela = result.additional_forensics?.ela_analysis

  const predictionText = interpretation === 'authentic'
    ? 'Authentic'
    : interpretation === 'manipulated'
      ? 'Potentially Manipulated'
      : 'Inconclusive'

  const resultClass = interpretation === 'authentic'
    ? 'authentic'
    : interpretation === 'manipulated'
      ? 'manipulated'
      : 'inconclusive'

  const downloadReport = () => {
    const blob = new Blob([JSON.stringify(result, null, 2)], {
      type: 'application/json',
    })
    const url = URL.createObjectURL(blob)
    const link = document.createElement('a')
    link.href = url
    link.download = `veritas_${result.evidence?.evidence_id || 'report'}.json`
    link.click()
    URL.revokeObjectURL(url)
  }

  return (
    <div className="results-container">
      <div className="result-heading">
        <div>
          <span className="section-kicker">ANALYSIS OUTPUT</span>
          <h2>Detection Results</h2>
          <p>Model output and forensic evidence for this file.</p>
        </div>
        <button className="secondary-button" onClick={downloadReport}>
          <Download size={16} /> Export JSON
        </button>
      </div>

      <div className={`prediction-card ${resultClass}`}>
        <div className="prediction-icon">
          {interpretation === 'inconclusive'
            ? <AlertCircle size={25} />
            : <ShieldCheck size={25} />}
        </div>
        <div className="prediction-main">
          <span>DETECTION INTERPRETATION</span>
          <h2>{predictionText}</h2>
          <p>
            {result.status === 'success'
              ? 'Based on the modality-specific detection pipeline.'
              : 'The detection pipeline could not complete inference.'}
          </p>
        </div>
        {detection.confidence !== undefined && (
          <div className="confidence">
            <strong>{detection.confidence}%</strong>
            <span>MODEL CONFIDENCE</span>
          </div>
        )}
      </div>

      {result.error && (
        <div className="error-message">
          <AlertCircle size={17} />
          <span>{result.error}</span>
        </div>
      )}

      {detection.status === 'success' && (
        <div className="result-section">
          <h3>Detection Details</h3>
          <div className="detail-grid">
            <div className="detail-card">
              <span>MODEL</span>
              <strong>{detection.model || 'Not available'}</strong>
            </div>
            <div className="detail-card">
              <span>NATIVE PREDICTION</span>
              <strong>{detection.prediction_label || detection.video_prediction_label || 'Not available'}</strong>
            </div>
            <div className="detail-card">
              <span>MODALITY</span>
              <strong>{result.modality || 'Not available'}</strong>
            </div>
            <div className="detail-card">
              <span>ANALYSIS STATUS</span>
              <strong>{result.status}</strong>
            </div>
          </div>

          {Object.keys(probabilities).length > 0 && (
            <div className="probability-panel">
              <h3>Prediction Probabilities</h3>
              {Object.entries(probabilities).map(([label, value]) => (
                <div className="probability-row" key={label}>
                  <div className="probability-label">
                    <span>{label}</span>
                    <strong>{(value * 100).toFixed(2)}%</strong>
                  </div>
                  <div className="probability-track">
                    <div
                      className="probability-fill"
                      style={{ width: `${Math.max(0, Math.min(100, value * 100))}%` }}
                    />
                  </div>
                </div>
              ))}
            </div>
          )}

          {result.modality === 'image' && detection.image_information && (
            <div className="result-section">
              <h3>Image Information</h3>
              <div className="detail-grid">
                <div className="detail-card">
                  <span>ORIGINAL DIMENSIONS</span>
                  <strong>
                    {detection.image_information.original_width} × {detection.image_information.original_height}
                  </strong>
                </div>
                <div className="detail-card">
                  <span>MODEL INPUT</span>
                  <strong>
                    {detection.image_information.model_input_width} × {detection.image_information.model_input_height}
                  </strong>
                </div>
              </div>
            </div>
          )}

          {result.modality === 'audio' && detection.audio_information && (
            <div className="result-section">
              <h3>Audio Information</h3>
              <div className="detail-grid">
                <div className="detail-card">
                  <span>SAMPLE RATE</span>
                  <strong>{detection.audio_information.sample_rate} Hz</strong>
                </div>
                <div className="detail-card">
                  <span>ORIGINAL DURATION</span>
                  <strong>{detection.audio_information.original_duration_seconds}s</strong>
                </div>
                <div className="detail-card">
                  <span>MODEL INPUT DURATION</span>
                  <strong>{detection.audio_information.model_input_duration_seconds}s</strong>
                </div>
                <div className="detail-card">
                  <span>SPOOF THRESHOLD</span>
                  <strong>{detection.spoof_threshold}</strong>
                </div>
              </div>
            </div>
          )}

          {result.modality === 'video' && (
            <div className="result-section">
              <h3>Video Frame Analysis</h3>
              <div className="detail-grid">
                <div className="detail-card">
                  <span>FRAMES EXTRACTED</span>
                  <strong>{videoStats.frames_extracted ?? '—'}</strong>
                </div>
                <div className="detail-card">
                  <span>FRAMES ANALYSED</span>
                  <strong>{videoStats.frames_analysed ?? '—'}</strong>
                </div>
                <div className="detail-card">
                  <span>FACES ANALYSED</span>
                  <strong>{videoStats.total_faces_analysed ?? '—'}</strong>
                </div>
                <div className="detail-card">
                  <span>FAKE FRAME PERCENTAGE</span>
                  <strong>
                    {videoStats.fake_frame_percentage != null
                      ? `${videoStats.fake_frame_percentage}%`
                      : '—'}
                  </strong>
                </div>
                <div className="detail-card">
                  <span>REAL FRAME PREDICTIONS</span>
                  <strong>{videoStats.real_frame_predictions ?? '—'}</strong>
                </div>
                <div className="detail-card">
                  <span>FAKE FRAME PREDICTIONS</span>
                  <strong>{videoStats.fake_frame_predictions ?? '—'}</strong>
                </div>
              </div>

              {detection.temporal_analysis && (
                <details className="technical-details">
                  <summary>Temporal analysis details</summary>
                  <pre>{JSON.stringify(detection.temporal_analysis, null, 2)}</pre>
                </details>
              )}
            </div>
          )}

          {ela && (
            <div className="result-section">
              <h3>Error Level Analysis</h3>
              <div className="detail-card">
                <span>ELA STATUS</span>
                <strong>{ela.status || 'Available'}</strong>
                <pre>{JSON.stringify(ela, null, 2)}</pre>
              </div>
            </div>
          )}

          <div className="result-section">
            <h3>Forensic Evidence</h3>
            <div className="detail-grid">
              <div className="detail-card">
                <span>EVIDENCE ID</span>
                <strong className="hash-value">{evidence.evidence_id || '—'}</strong>
              </div>
              <div className="detail-card">
                <span>FILE SIZE</span>
                <strong>{evidence.file_size_bytes != null ? formatBytes(evidence.file_size_bytes) : '—'}</strong>
              </div>
              <div className="detail-card">
                <span>INTEGRITY STATUS</span>
                <strong>{evidence.integrity_status || '—'}</strong>
              </div>
              <div className="detail-card">
                <span>ACQUISITION TIME</span>
                <strong>{evidence.acquisition_timestamp ? new Date(evidence.acquisition_timestamp).toLocaleString() : '—'}</strong>
              </div>
            </div>
            <div className="hash-panel">
              <span><Fingerprint size={15} /> SHA-256</span>
              <code>{evidence.sha256 || 'Not available'}</code>
            </div>
          </div>

          {evidence.metadata && (
            <details className="technical-details">
              <summary>File metadata</summary>
              <pre>{JSON.stringify(evidence.metadata, null, 2)}</pre>
            </details>
          )}

          {evidence.validation && (
            <details className="technical-details">
              <summary>File validation details</summary>
              <pre>{JSON.stringify(evidence.validation, null, 2)}</pre>
            </details>
          )}
        </div>
      )}

      {(result.limitations?.length > 0 || detection.limitations?.length > 0) && (
        <div className="limitations-panel">
          <h3><AlertCircle size={17} /> Interpretation limitations</h3>
          {[...(result.limitations || []), ...(detection.limitations || [])]
            .map((item, index) => <p key={index}>• {item}</p>)}
        </div>
      )}
    </div>
  )
}

function App() {
  const [theme, setTheme] = useState('dark')
  const [activePage, setActivePage] = useState('Overview')
  const [apiStatus, setApiStatus] = useState('checking')
  const [mobileMenu, setMobileMenu] = useState(false)
  const [selectedFile, setSelectedFile] = useState(null)
  const [dragging, setDragging] = useState(false)
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState(null)
  const [error, setError] = useState('')
  const fileInput = useRef(null)

  useEffect(() => {
    document.documentElement.dataset.theme = theme

    const checkAPI = async () => {
      try {
        const response = await fetch(`${API_URL}/api/health`)
        if (!response.ok) throw new Error('API unavailable')
        setApiStatus('online')
      } catch {
        setApiStatus('offline')
      }
    }

    checkAPI()
    const interval = setInterval(checkAPI, 15000)
    return () => clearInterval(interval)
  }, [theme])

  const currentModule = modules[activePage]

  const resetAnalysis = () => {
    setSelectedFile(null)
    setResult(null)
    setError('')
    setLoading(false)
    if (fileInput.current) fileInput.current.value = ''
  }

  const chooseModule = (label) => {
    setActivePage(label)
    resetAnalysis()
    setMobileMenu(false)
  }

  const validateFile = (file) => {
    if (!file || !currentModule) return

    const extension = file.name.split('.').pop()?.toLowerCase()

    if (!currentModule.extensions.includes(extension)) {
      setError(`Unsupported file format. Accepted formats: ${currentModule.formats}`)
      setSelectedFile(null)
      return
    }

    if (file.size === 0) {
      setError('The selected file is empty.')
      setSelectedFile(null)
      return
    }

    if (file.size > MAX_SIZE) {
      setError('The file exceeds the 500 MB upload limit.')
      setSelectedFile(null)
      return
    }

    setError('')
    setResult(null)
    setSelectedFile(file)
  }

  const startAnalysis = async () => {
    if (!selectedFile || loading) return

    setLoading(true)
    setError('')
    setResult(null)

    const formData = new FormData()
    formData.append('file', selectedFile)

    try {
      const response = await fetch(`${API_URL}/api/analyze`, {
        method: 'POST',
        body: formData,
      })

      const data = await response.json()

      if (!response.ok) {
        throw new Error(data.detail || 'The analysis request failed.')
      }

      setResult(data)
    } catch (err) {
      setError(err.message || 'Unable to connect to the analysis service.')
    } finally {
      setLoading(false)
    }
  }

  const modulesList = [
    {
      title: 'Image Analysis',
      description: 'Detect manipulated images using deep learning and Error Level Analysis.',
      icon: Image,
      type: 'IMAGE',
      color: 'purple',
      formats: 'JPG, PNG, WEBP, TIFF',
    },
    {
      title: 'Audio Analysis',
      description: 'Identify potentially spoofed or synthetic audio recordings.',
      icon: AudioLines,
      type: 'AUDIO',
      color: 'blue',
      formats: 'WAV, MP3, FLAC, M4A',
    },
    {
      title: 'Video Analysis',
      description: 'Examine sampled video frames and facial manipulation indicators.',
      icon: Video,
      type: 'VIDEO',
      color: 'orange',
      formats: 'MP4, MOV, AVI, MKV',
    },
  ]

  return (
    <div className="app-shell">
      <aside className={`sidebar ${mobileMenu ? 'sidebar-open' : ''}`}>
        <div className="brand">
          <div className="brand-mark"><ShieldCheck size={23} /></div>
          <div>
            <h2>VERITAS</h2>
            <span>FORENSIC INTELLIGENCE</span>
          </div>
          <button className="mobile-close" onClick={() => setMobileMenu(false)}>
            <X size={19} />
          </button>
        </div>

        <div className="nav-section">
          <span className="nav-heading">WORKSPACE</span>
          {navigation.map(({ label, icon: Icon }) => (
            <button
              key={label}
              className={`nav-item ${activePage === label ? 'active' : ''}`}
              onClick={() => chooseModule(label)}
            >
              <Icon size={18} strokeWidth={1.8} />
              <span>{label}</span>
              {activePage === label && <span className="active-indicator" />}
            </button>
          ))}
        </div>

        <div className="sidebar-bottom">
          <div className="api-status">
            <span className={`status-dot ${apiStatus}`} />
            <div>
              <strong>Backend API</strong>
              <small>
                {apiStatus === 'online'
                  ? 'Connected'
                  : apiStatus === 'offline'
                    ? 'Connection unavailable'
                    : 'Checking connection...'}
              </small>
            </div>
          </div>
          <button className="nav-item" onClick={() => chooseModule('Settings')}>
            <Settings size={18} /><span>Settings</span>
          </button>
          <button className="nav-item" onClick={() => chooseModule('Help')}>
            <CircleHelp size={18} /><span>Help & Documentation</span>
          </button>
          <div className="sidebar-footer">
            <span>VERITAS FORENSICS</span><span>VERSION 1.0.0</span>
          </div>
        </div>
      </aside>

      {mobileMenu && (
        <button className="mobile-overlay" aria-label="Close navigation" onClick={() => setMobileMenu(false)} />
      )}

      <main className="main-content">
        <header className="topbar">
          <div className="breadcrumb">
            <button className="mobile-menu-button" onClick={() => setMobileMenu(true)}>
              <Activity size={21} />
            </button>
            <span>Workspace</span><span className="breadcrumb-divider">/</span>
            <strong>{activePage}</strong>
          </div>
          <div className="topbar-actions">
            <span className="system-label">
              <span className={`status-dot ${apiStatus}`} />
              SYSTEM {apiStatus === 'online' ? 'OPERATIONAL' : apiStatus.toUpperCase()}
            </span>
            <button className="theme-toggle" onClick={() => setTheme(theme === 'dark' ? 'light' : 'dark')} aria-label="Toggle theme">
              {theme === 'dark' ? <Sun size={18} /> : <Moon size={18} />}
            </button>
          </div>
        </header>

        <div className="page-content">
          {currentModule ? (
            <>
              <button className="back-button" onClick={() => chooseModule('Overview')}>
                <ArrowLeft size={16} /> Back to overview
              </button>

              <section className="welcome-section module-welcome">
                <div>
                  <div className="eyebrow"><Activity size={14} /> {currentModule.type.toUpperCase()} FORENSIC PIPELINE</div>
                  <h1>{activePage}</h1>
                  <p>{currentModule.description}</p>
                </div>
                <div className="date-label"><ShieldCheck size={15} /> EVIDENCE-FIRST ANALYSIS</div>
              </section>

              {!result && (
                <section className="upload-panel">
                  <div className="upload-heading">
                    <div>
                      <span className="section-kicker">MEDIA ACQUISITION</span>
                      <h2>Upload a file for analysis</h2>
                      <p>Select a supported file from your device.</p>
                    </div>
                    <div className={`module-icon ${currentModule.color}`}>
                      {(() => {
                        const Icon = currentModule.icon
                        return <Icon size={23} />
                      })()}
                    </div>
                  </div>

                  <input
                    ref={fileInput}
                    type="file"
                    hidden
                    accept={currentModule.extensions.map(ext => `.${ext}`).join(',')}
                    onChange={(event) => validateFile(event.target.files?.[0])}
                  />

                  <div
                    className={`drop-zone ${dragging ? 'dragging' : ''} ${selectedFile ? 'has-file' : ''}`}
                    onDragOver={(event) => {
                      event.preventDefault()
                      setDragging(true)
                    }}
                    onDragLeave={() => setDragging(false)}
                    onDrop={(event) => {
                      event.preventDefault()
                      setDragging(false)
                      validateFile(event.dataTransfer.files?.[0])
                    }}
                  >
                    {selectedFile ? (
                      <>
                        <div className="upload-symbol"><File size={27} /></div>
                        <h3>{selectedFile.name}</h3>
                        <p>{formatBytes(selectedFile.size)}</p>
                        <button className="remove-file" onClick={resetAnalysis}>
                          <X size={15} /> Remove file
                        </button>
                      </>
                    ) : (
                      <>
                        <div className="upload-symbol"><UploadCloud size={29} /></div>
                        <h3>Drag and drop your file here</h3>
                        <p>or browse files from your device</p>
                        <button className="browse-button" onClick={() => fileInput.current?.click()}>
                          Browse Files
                        </button>
                      </>
                    )}
                  </div>

                  <div className="upload-guidelines">
                    <div><FileJson size={16} /><span>Supported: {currentModule.formats}</span></div>
                    <div><ShieldCheck size={16} /><span>Maximum upload size: 500 MB</span></div>
                  </div>

                  {error && <div className="error-message"><AlertCircle size={17} />{error}</div>}

                  <button
                    className="analyse-button"
                    disabled={!selectedFile || loading || apiStatus !== 'online'}
                    onClick={startAnalysis}
                  >
                    {loading
                      ? <><LoaderCircle className="spin" size={18} /> Analysing file...</>
                      : <><FileSearch size={18} /> Start Analysis <ChevronRight size={17} /></>}
                  </button>

                  {apiStatus !== 'online' && (
                    <p className="connection-note">Backend connection is required to start an analysis.</p>
                  )}
                </section>
              )}

              {loading && (
                <div className="loading-panel">
                  <LoaderCircle className="spin" size={30} />
                  <h3>Analysing your media</h3>
                  <p>Running the detection pipeline and collecting forensic evidence. Please keep this page open.</p>
                  <div className="loading-track"><span /></div>
                  <small>Processing time varies by file size and media type.</small>
                </div>
              )}

              {result && (
                <>
                  <div className="completed-banner">
                    <CheckCircle2 size={18} />
                    <span>Analysis request completed. Review the results below.</span>
                    <button onClick={resetAnalysis}>Analyse another file</button>
                  </div>
                  <ResultPanel result={result} />
                </>
              )}
            </>
          ) : activePage === 'Overview' ? (
            <>
              <section className="welcome-section">
                <div>
                  <div className="eyebrow"><Activity size={14} /> DIGITAL FORENSICS PLATFORM</div>
                  <h1>Analysis <span>Workspace</span></h1>
                  <p>Examine digital media. Identify manipulation. Preserve forensic evidence.</p>
                </div>
                <div className="date-label"><Clock3 size={15} /><span>FORENSIC ANALYSIS ENVIRONMENT</span></div>
              </section>

              <section className="overview-grid">
                <div className="overview-card">
                  <div className="overview-card-top"><span>DETECTION MODULES</span><FileSearch size={18} /></div>
                  <strong>03</strong><small>Available analysis pipelines</small>
                </div>
                <div className="overview-card">
                  <div className="overview-card-top"><span>SUPPORTED MEDIA</span><UploadCloud size={18} /></div>
                  <strong>03</strong><small>Image · Audio · Video</small>
                </div>
                <div className="overview-card">
                  <div className="overview-card-top"><span>EVIDENCE INTEGRITY</span><Fingerprint size={18} /></div>
                  <strong>SHA-256</strong><small>Cryptographic file fingerprinting</small>
                </div>
              </section>

              <section className="section-heading">
                <div>
                  <span className="section-kicker">ANALYSIS TOOLS</span>
                  <h2>Select an analysis module</h2>
                  <p>Choose the media type you want to examine.</p>
                </div>
                <span className="module-count">03 MODULES <ChevronRight size={14} /></span>
              </section>

              <section className="module-grid">
                {modulesList.map(({ title, description, icon: Icon, type, color, formats }) => (
                  <button className="module-card" key={type} onClick={() => chooseModule(title)}>
                    <div className="module-card-top">
                      <div className={`module-icon ${color}`}><Icon size={22} /></div>
                      <span className="module-type">{type} MODULE</span>
                    </div>
                    <h3>{title}</h3><p>{description}</p>
                    <div className="module-card-bottom">
                      <span>{formats}</span><span className="module-arrow"><ChevronRight size={17} /></span>
                    </div>
                  </button>
                ))}
              </section>

              <section className="information-panel">
                <div className="info-icon"><ShieldCheck size={21} /></div>
                <div>
                  <h3>Evidence-first analysis</h3>
                  <p>Each analysis records a SHA-256 hash, file metadata and validation information alongside the model result. Detection indicators are supporting evidence, not definitive proof of authenticity.</p>
                </div>
              </section>
            </>
          ) : (
            <section className="upload-panel">
              <span className="section-kicker">WORKSPACE</span>
              <h2>{activePage}</h2>
              <p>This section is not implemented yet.</p>
              <button className="back-button" onClick={() => chooseModule('Overview')}>
                <ArrowLeft size={16} /> Return to overview
              </button>
            </section>
          )}

          <footer className="page-footer">
            <span>VERITAS · MULTIMODAL DEEPFAKE DETECTION & DIGITAL FORENSICS</span>
            <span>BUILT FOR DIGITAL MEDIA INTEGRITY</span>
          </footer>
        </div>
      </main>
    </div>
  )
}

export default App
