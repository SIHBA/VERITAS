import { useEffect, useRef, useState } from 'react'
import {
  Activity, AudioLines, FileSearch, Fingerprint, Home, Image,
  Moon, ShieldCheck, Sun, Video, UploadCloud, Clock3,
  ArrowUpRight, Menu, X, Settings, CircleHelp, FileCheck2,
  Download, RefreshCw, AlertCircle, CheckCircle2, LoaderCircle,
  Search, Copy, ExternalLink, FileJson, SlidersHorizontal, Database
} from 'lucide-react'
import './App.css'

const API_URL = 'http://127.0.0.1:8000'
const MAX_SIZE = 500 * 1024 * 1024

const modules = {
  'Image Analysis': {
    type: 'IMAGE',
    icon: Image,
    color: 'purple',
    formats: ['jpg', 'jpeg', 'png', 'bmp', 'gif', 'webp', 'tif', 'tiff'],
    description: 'Detect potentially manipulated images using deep learning and Error Level Analysis.',
    formatText: 'JPG, PNG, WEBP, TIFF',
  },
  'Audio Analysis': {
    type: 'AUDIO',
    icon: AudioLines,
    color: 'blue',
    formats: ['wav', 'mp3', 'flac', 'ogg', 'aac', 'm4a'],
    description: 'Identify potentially spoofed or synthetic audio recordings.',
    formatText: 'WAV, MP3, FLAC, M4A',
  },
  'Video Analysis': {
    type: 'VIDEO',
    icon: Video,
    color: 'orange',
    formats: ['mp4', 'mov', 'm4v', 'avi', 'mkv', 'webm'],
    description: 'Examine sampled video frames and facial manipulation indicators.',
    formatText: 'MP4, MOV, AVI, MKV',
  },
}

function App() {
  const [theme, setTheme] = useState('dark')
  const [activePage, setActivePage] = useState('Overview')
  const [apiStatus, setApiStatus] = useState('checking')
  const [mobileMenu, setMobileMenu] = useState(false)
  const [selectedFile, setSelectedFile] = useState(null)
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [evidenceRecords, setEvidenceRecords] = useState([])
  const [evidenceLoading, setEvidenceLoading] = useState(false)
  const [evidenceError, setEvidenceError] = useState('')
  const [evidenceQuery, setEvidenceQuery] = useState('')
  const [evidenceFilter, setEvidenceFilter] = useState('all')
  const [selectedReport, setSelectedReport] = useState(null)
  const [reportLoading, setReportLoading] = useState(false)
  const [reportError, setReportError] = useState('')
  const [copiedEvidenceId, setCopiedEvidenceId] = useState('')
  const fileInput = useRef(null)

  useEffect(() => {
    document.documentElement.dataset.theme = theme
  }, [theme])

  useEffect(() => {
    let mounted = true

    const checkAPI = async () => {
      try {
        const response = await fetch(`${API_URL}/api/health`)
        if (!response.ok) throw new Error()
        if (mounted) setApiStatus('online')
      } catch {
        if (mounted) setApiStatus('offline')
      }
    }

    checkAPI()
    const interval = setInterval(checkAPI, 15000)
    return () => {
      mounted = false
      clearInterval(interval)
    }
  }, [])

  const navigation = [
    { label: 'Overview', icon: Home },
    { label: 'Image Analysis', icon: Image },
    { label: 'Audio Analysis', icon: AudioLines },
    { label: 'Video Analysis', icon: Video },
    { label: 'Forensic Evidence', icon: Fingerprint },
  ]

  const loadEvidence = async () => {
    setEvidenceLoading(true)
    setEvidenceError('')

    try {
      const response = await fetch(`${API_URL}/api/evidence`)
      if (!response.ok) throw new Error('Unable to retrieve evidence records.')
      const data = await response.json()
      setEvidenceRecords(Array.isArray(data.records) ? data.records : [])
    } catch (err) {
      setEvidenceError(err.message || 'Evidence registry is unavailable.')
    } finally {
      setEvidenceLoading(false)
    }
  }

  const changePage = (page) => {
    if (page === 'Forensic Evidence' || page === 'Overview') {
      loadEvidence()
    }
    setActivePage(page)
    setActivePage(page)
    setSelectedFile(null)
    setResult(null)
    setError('')
    setLoading(false)
    setSelectedReport(null)
    setReportError('')
    setMobileMenu(false)
    if (fileInput.current) fileInput.current.value = ''
  }

  const validateFile = (file) => {
    if (!file) return false

    const module = modules[activePage]
    if (!module) return false

    const extension = file.name.split('.').pop()?.toLowerCase()

    if (!module.formats.includes(extension)) {
      setError(`Unsupported file format for ${activePage}.`)
      return false
    }

    if (file.size === 0) {
      setError('The selected file is empty.')
      return false
    }

    if (file.size > MAX_SIZE) {
      setError('File exceeds the maximum upload size of 500 MB.')
      return false
    }

    setError('')
    setResult(null)
    setSelectedFile(file)
    return true
  }

  const resetAnalysis = () => {
    setSelectedFile(null)
    setResult(null)
    setError('')
    setLoading(false)
    if (fileInput.current) fileInput.current.value = ''
  }

  const startAnalysis = async () => {
    if (!selectedFile || loading) return

    setLoading(true)
    setError('')
    setResult(null)

    try {
      const formData = new FormData()
      formData.append('file', selectedFile)

      const response = await fetch(`${API_URL}/api/analyze`, {
        method: 'POST',
        body: formData,
      })

      const data = await response.json()

      if (!response.ok) {
        throw new Error(data.detail || data.error || 'Analysis request failed.')
      }

      setResult(data)
      loadEvidence()
    } catch (err) {
      setError(err.message || 'Unable to analyse the selected file.')
    } finally {
      setLoading(false)
    }
  }

  const downloadReport = () => {
    if (!result) return

    const blob = new Blob([JSON.stringify(result, null, 2)], {
      type: 'application/json',
    })
    const url = URL.createObjectURL(blob)
    const link = document.createElement('a')
    link.href = url
    link.download = `veritas_report_${result.evidence?.evidence_id || 'analysis'}.json`
    link.click()
    setTimeout(() => URL.revokeObjectURL(url), 1000)
  }

  const downloadJson = (data, filename) => {
    const blob = new Blob([JSON.stringify(data, null, 2)], {
      type: 'application/json',
    })
    const url = URL.createObjectURL(blob)
    const link = document.createElement('a')
    link.href = url
    link.download = filename
    link.click()
    setTimeout(() => URL.revokeObjectURL(url), 1000)
  }

  const openEvidenceReport = async (record) => {
    setReportLoading(true)
    setReportError('')
    setSelectedReport(null)

    try {
      const response = await fetch(
        `${API_URL}/api/evidence/${record.evidence_id}/report`
      )
      const data = await response.json()
      if (!response.ok) {
        throw new Error(data.detail || 'Unable to retrieve this report.')
      }
      setSelectedReport(data)
    } catch (err) {
      setReportError(err.message || 'Report retrieval failed.')
    } finally {
      setReportLoading(false)
    }
  }

  const copyEvidenceHash = async (record) => {
    try {
      await navigator.clipboard.writeText(record.sha256)
      setCopiedEvidenceId(record.evidence_id)
      setTimeout(() => setCopiedEvidenceId(''), 1800)
    } catch {
      setEvidenceError('Clipboard access was unavailable. Select and copy the hash manually.')
    }
  }

  const filteredEvidence = evidenceRecords.filter((record) => {
    const matchesFilter = evidenceFilter === 'all' ||
      record.modality?.toLowerCase() === evidenceFilter
    const query = evidenceQuery.trim().toLowerCase()
    const matchesQuery = !query ||
      [record.filename, record.evidence_id, record.sha256, record.modality]
        .some(value => String(value || '').toLowerCase().includes(query))
    return matchesFilter && matchesQuery
  })

  const currentModule = modules[activePage]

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

        <div className="sidebar-section-label">WORKSPACE</div>
        <nav className="sidebar-nav">
          {navigation.map(({ label, icon: Icon }) => (
            <button
              key={label}
              className={`nav-item ${activePage === label ? 'active' : ''}`}
              onClick={() => changePage(label)}
            >
              <Icon size={18} />
              <span>{label}</span>
              {activePage === label && <span className="active-indicator" />}
            </button>
          ))}
        </nav>

        <div className="sidebar-bottom">
          <button className="nav-item" onClick={() => changePage('Settings')}>
            <Settings size={18} /><span>Settings</span>
          </button>
          <button className="nav-item" onClick={() => changePage('Help')}>
            <CircleHelp size={18} /><span>Help & Support</span>
          </button>
        </div>
      </aside>

      {mobileMenu && (
        <button
          className="mobile-overlay"
          aria-label="Close navigation"
          onClick={() => setMobileMenu(false)}
        />
      )}

      <main className="main-content">
        <header className="topbar">
          <div className="breadcrumb">
            <button className="mobile-menu-button" onClick={() => setMobileMenu(true)}>
              <Menu size={21} />
            </button>
            <span>Workspace</span>
            <span className="breadcrumb-divider">/</span>
            <strong>{activePage}</strong>
          </div>

          <div className="topbar-actions">
            <span className="system-label">
              <span className={`status-dot ${apiStatus}`} />
              SYSTEM {apiStatus === 'online' ? 'OPERATIONAL' : apiStatus.toUpperCase()}
            </span>
            <button
              className="theme-toggle"
              onClick={() => setTheme(theme === 'dark' ? 'light' : 'dark')}
              aria-label="Toggle theme"
              title="Toggle theme"
            >
              {theme === 'dark' ? <Sun size={18} /> : <Moon size={18} />}
            </button>
          </div>
        </header>

        <div className="page-content">
        
          {activePage === 'Overview' && (
            <>
              <section className="welcome-section">
                <div>
                  <div className="eyebrow"><Activity size={14} /> DIGITAL FORENSICS PLATFORM</div>
                  <h1>Analysis <span>Workspace</span></h1>
                  <p>Examine digital media. Identify manipulation. Preserve forensic evidence.</p>
                </div>
                <div className="date-label">
                  <Clock3 size={15} />
                  <span>FORENSIC ANALYSIS ENVIRONMENT</span>
                </div>
              </section>

              <section className="overview-grid">
                <div className="overview-card">
                  <div className="overview-card-top">
                    <span>DETECTION MODULES</span>
                    <div className="overview-icon"><FileSearch size={18} /></div>
                  </div>
                  <strong>03</strong>
                  <small>Available analysis pipelines</small>
                </div>
                <div className="overview-card">
                  <div className="overview-card-top">
                    <span>SUPPORTED MEDIA</span>
                    <div className="overview-icon"><UploadCloud size={18} /></div>
                  </div>
                  <strong>{evidenceRecords.length}</strong>
                  <small>Saved forensic evidence records</small>
                </div>
                <div className="overview-card">
                  <div className="overview-card-top">
                    <span>EVIDENCE INTEGRITY</span>
                    <div className="overview-icon"><Fingerprint size={18} /></div>
                  </div>
                  <strong>SHA-256</strong>
                  <small>Cryptographic file fingerprinting</small>
                </div>
              </section>

              <section className="section-heading">
                <div>
                  <span className="section-kicker">ANALYSIS TOOLS</span>
                  <h2>Select an analysis module</h2>
                  <p>Choose the media type you want to examine.</p>
                </div>
                <span className="module-count">03 MODULES <ArrowUpRight size={14} /></span>
              </section>

              <section className="module-grid">
                {Object.entries(modules).map(([title, module]) => {
                  const Icon = module.icon
                  return (
                    <button
                      className="module-card"
                      key={title}
                      onClick={() => changePage(title)}
                    >
                      <div className="module-card-top">
                        <div className={`module-icon ${module.color}`}><Icon size={22} /></div>
                        <span className="module-type">{module.type} MODULE</span>
                      </div>
                      <h3>{title}</h3>
                      <p>{module.description}</p>
                      <div className="module-card-bottom">
                        <span>{module.formatText}</span>
                        <span className="module-arrow"><ArrowUpRight size={17} /></span>
                      </div>
                    </button>
                  )
                })}
              </section>

              <section className="information-panel">
                <div className="info-icon"><ShieldCheck size={21} /></div>
                <div>
                  <h3>Evidence-first analysis</h3>
                  <p>
                    Each analysis records a SHA-256 hash, file metadata and
                    validation information alongside the model result. Detection
                    indicators are supporting evidence, not definitive proof of authenticity.
                  </p>
                </div>
              </section>
            </>
          )}

          {currentModule && (
            <section className="analysis-page">
              <button className="back-button" onClick={() => changePage('Overview')}>
                ← Back to overview
              </button>

              <div className="analysis-page-heading">
                <div className={`module-icon ${currentModule.color}`}>
                  {(() => {
                    const Icon = currentModule.icon
                    return <Icon size={24} />
                  })()}
                </div>
                <div>
                  <span className="section-kicker">{currentModule.type} FORENSIC PIPELINE</span>
                  <h1>{activePage}</h1>
                  <p>{currentModule.description}</p>
                </div>
              </div>

              {!result && (
                <section className="upload-panel">
                  <div className="upload-panel-heading">
                    <div>
                      <span className="section-kicker">MEDIA INPUT</span>
                      <h2>Upload a file for analysis</h2>
                      <p>Select a supported file from your device.</p>
                    </div>
                    <UploadCloud size={25} />
                  </div>

                  <div
                    className="drop-zone"
                    onDragOver={(event) => event.preventDefault()}
                    onDrop={(event) => {
                      event.preventDefault()
                      validateFile(event.dataTransfer.files?.[0])
                    }}
                  >
                    <div className="upload-symbol"><UploadCloud size={30} /></div>
                    <h3>Drag and drop your file here</h3>
                    <p>or</p>
                    <button className="browse-button" onClick={() => fileInput.current?.click()}>
                      Browse files
                    </button>
                    <input
                      ref={fileInput}
                      type="file"
                      hidden
                      accept={currentModule.formats.map(ext => `.${ext}`).join(',')}
                      onChange={(event) => validateFile(event.target.files?.[0])}
                    />
                    <div className="upload-guidelines">
                      Supported: {currentModule.formatText} · Maximum size: 500 MB
                    </div>
                  </div>

                  {selectedFile && (
                    <div className="selected-file">
                      <FileCheck2 size={21} />
                      <div className="selected-file-info">
                        <strong>{selectedFile.name}</strong>
                        <span>{(selectedFile.size / (1024 * 1024)).toFixed(2)} MB</span>
                      </div>
                      <button className="remove-file" onClick={resetAnalysis}>
                        <X size={18} />
                      </button>
                    </div>
                  )}

                  {error && <div className="error-message"><AlertCircle size={18} />{error}</div>}

                  <button
                    className="analyse-button"
                    disabled={!selectedFile || loading || apiStatus !== 'online'}
                    onClick={startAnalysis}
                  >
                    {loading ? <><LoaderCircle className="spin" size={18} /> Analysing...</> : 'Start forensic analysis'}
                  </button>

                  {apiStatus !== 'online' && (
                    <p className="connection-note">
                      <AlertCircle size={15} /> Backend API is offline. Start the FastAPI server to analyse files.
                    </p>
                  )}
                </section>
              )}

              {loading && (
                <section className="loading-panel">
                  <LoaderCircle className="spin" size={30} />
                  <h3>Analysis in progress</h3>
                  <p>Your file is being processed by the {currentModule.type.toLowerCase()} detection pipeline.</p>
                </section>
              )}

              {result && (
                <ResultPanel
                  result={result}
                  onReset={resetAnalysis}
                  onDownload={downloadReport}
                />
              )}
            </section>
          )}

          {activePage === 'Forensic Evidence' && (
            <section className="registry-page">
              <div className="registry-heading">
                <div>
                  <span className="section-kicker">CHAIN OF CUSTODY · RECORDS</span>
                  <h1>Forensic Evidence</h1>
                  <p>Browse saved intake records and retrieve their original analysis reports.</p>
                </div>
                <button className="secondary-button" onClick={loadEvidence} disabled={evidenceLoading}>
                  <RefreshCw size={16} /> Refresh records
                </button>
              </div>

              <div className="registry-stats">
                <div className="overview-card">
                  <span className="section-kicker">TOTAL RECORDS</span>
                  <strong>{evidenceRecords.length}</strong>
                  <small>Saved evidence entries</small>
                </div>
                {['image', 'audio', 'video'].map(type => (
                  <div className="overview-card" key={type}>
                    <span className="section-kicker">{type.toUpperCase()} RECORDS</span>
                    <strong>{evidenceRecords.filter(r => r.modality?.toLowerCase() === type).length}</strong>
                    <small>Registered {type} files</small>
                  </div>
                ))}
              </div>

              <div className="registry-toolbar">
                <label className="registry-search">
                  <Search size={17} />
                  <input
                    value={evidenceQuery}
                    onChange={event => setEvidenceQuery(event.target.value)}
                    placeholder="Search filename, evidence ID or SHA-256"
                  />
                </label>
                <label className="registry-filter">
                  <SlidersHorizontal size={16} />
                  <select value={evidenceFilter} onChange={event => setEvidenceFilter(event.target.value)}>
                    <option value="all">All modalities</option>
                    <option value="image">Image</option>
                    <option value="audio">Audio</option>
                    <option value="video">Video</option>
                  </select>
                </label>
              </div>

              {evidenceError && <div className="error-message"><AlertCircle size={17} />{evidenceError}</div>}
              {evidenceLoading && <div className="registry-empty"><LoaderCircle className="spin" size={23} /> Loading evidence records...</div>}

              {!evidenceLoading && !evidenceError && filteredEvidence.length === 0 && (
                <div className="registry-empty">
                  <Database size={27} />
                  <h3>{evidenceRecords.length ? 'No matching records' : 'No evidence records yet'}</h3>
                  <p>{evidenceRecords.length ? 'Try another search term or modality.' : 'Analyse an image, audio or video file to create an evidence record.'}</p>
                </div>
              )}

              {!evidenceLoading && filteredEvidence.length > 0 && (
                <div className="registry-table-wrap">
                  <table className="registry-table">
                    <thead>
                      <tr>
                        <th>FILE</th>
                        <th>MODALITY</th>
                        <th>ACQUIRED</th>
                        <th>VALIDATION</th>
                        <th>REPORT</th>
                      </tr>
                    </thead>
                    <tbody>
                      {filteredEvidence.map(record => (
                        <tr key={record.evidence_id}>
                          <td>
                            <strong>{record.filename}</strong>
                            <small>{record.evidence_id}</small>
                            <code className="registry-hash">{record.sha256}</code>
                            <button className="inline-action" onClick={() => copyEvidenceHash(record)}>
                              <Copy size={13} />
                              {copiedEvidenceId === record.evidence_id ? 'Copied' : 'Copy SHA-256'}
                            </button>
                          </td>
                          <td><span className={`modality-tag ${record.modality}`}>{record.modality}</span></td>
                          <td>{record.acquisition_timestamp ? new Date(record.acquisition_timestamp).toLocaleString() : '—'}</td>
                          <td><span className={`validation-tag ${record.validation_status === 'Valid' ? 'valid' : 'unknown'}`}>{record.validation_status || 'Unknown'}</span></td>
                          <td>
                            {record.report_available ? (
                              <button className="inline-action" onClick={() => openEvidenceReport(record)}>
                                <ExternalLink size={14} /> View report
                              </button>
                            ) : <span className="unavailable-label">Unavailable</span>}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                  <div className="registry-table-footer">
                    Showing {filteredEvidence.length} of {evidenceRecords.length} records
                  </div>
                </div>
              )}

              {reportLoading && <div className="registry-empty"><LoaderCircle className="spin" size={22} /> Retrieving saved report...</div>}
              {reportError && <div className="error-message"><AlertCircle size={17} />{reportError}</div>}
              {selectedReport && (
                <div className="registry-report">
                  <div className="registry-report-heading">
                    <div>
                      <span className="section-kicker">SAVED UNIFIED REPORT</span>
                      <h2>{selectedReport.filename || 'Forensic report'}</h2>
                    </div>
                    <div className="result-actions">
                      <button className="secondary-button" onClick={() => downloadJson(selectedReport, `forensic_report_${selectedReport.evidence?.evidence_id || 'record'}.json`)}>
                        <FileJson size={16} /> Export report
                      </button>
                      <button className="secondary-button" onClick={() => setSelectedReport(null)}>Close report</button>
                    </div>
                  </div>
                  <ResultPanel
                    result={selectedReport}
                    onReset={() => setSelectedReport(null)}
                    onDownload={() => downloadJson(selectedReport, `forensic_report_${selectedReport.evidence?.evidence_id || 'record'}.json`)}
                  />
                </div>
              )}
            </section>
          )}

          {activePage === 'Settings' && (
            <section className="utility-page">
              <span className="section-kicker">WORKSPACE CONFIGURATION</span>
              <h1>Settings</h1>
              <p className="utility-intro">Manage the appearance and inspect the current API connection.</p>

              <div className="utility-card">
                <div className="utility-card-icon"><Sun size={20} /></div>
                <div className="utility-card-content">
                  <h3>Appearance</h3>
                  <p>Choose the workspace colour theme.</p>
                  <div className="theme-options">
                    <button className={`theme-option ${theme === 'dark' ? 'selected' : ''}`} onClick={() => setTheme('dark')}>
                      <Moon size={17} /> Dark
                    </button>
                    <button className={`theme-option ${theme === 'light' ? 'selected' : ''}`} onClick={() => setTheme('light')}>
                      <Sun size={17} /> Light
                    </button>
                  </div>
                </div>
              </div>

              <div className="utility-card">
                <div className="utility-card-icon"><Activity size={20} /></div>
                <div className="utility-card-content">
                  <h3>Backend API</h3>
                  <p><span className={`status-dot ${apiStatus}`} /> {apiStatus === 'online' ? 'Connected and responding' : apiStatus === 'checking' ? 'Checking connection...' : 'Not reachable'}</p>
                  <code className="endpoint-value">{API_URL}</code>
                  <button className="inline-action" onClick={async () => {
                    setApiStatus('checking')
                    try {
                      const response = await fetch(`${API_URL}/api/health`)
                      if (!response.ok) throw new Error()
                      setApiStatus('online')
                    } catch { setApiStatus('offline') }
                  }}>
                    <RefreshCw size={14} /> Check connection
                  </button>
                </div>
              </div>

              <div className="utility-card">
                <div className="utility-card-icon"><ShieldCheck size={20} /></div>
                <div className="utility-card-content">
                  <h3>About this workspace</h3>
                  <p>Multimodal Deepfake Detection and Digital Forensics</p>
                  <small>Image, audio and video analysis · SHA-256 evidence intake · Unified JSON reports</small>
                </div>
              </div>
            </section>
          )}

          {activePage === 'Help' && (
            <section className="utility-page">
              <span className="section-kicker">DOCUMENTATION</span>
              <h1>Help &amp; Support</h1>
              <p className="utility-intro">A practical guide to analysing media and interpreting forensic outputs.</p>

              <div className="help-grid">
                <article className="utility-card">
                  <div className="utility-card-icon"><Image size={20} /></div>
                  <div className="utility-card-content">
                    <h3>Image analysis</h3>
                    <p>Upload a supported image. The image pipeline returns a real/fake prediction, class probabilities and image information. ELA may provide additional JPEG recompression indicators.</p>
                  </div>
                </article>
                <article className="utility-card">
                  <div className="utility-card-icon"><AudioLines size={20} /></div>
                  <div className="utility-card-content">
                    <h3>Audio analysis</h3>
                    <p>Upload a supported audio recording. The audio pipeline reports bonafide/spoof probabilities and audio properties. Short recordings may be padded to the model input duration.</p>
                  </div>
                </article>
                <article className="utility-card">
                  <div className="utility-card-icon"><Video size={20} /></div>
                  <div className="utility-card-content">
                    <h3>Video analysis</h3>
                    <p>Upload a supported video. Sampled frames and detected faces are analysed; frame predictions are aggregated into a video-level result with supporting statistics.</p>
                  </div>
                </article>
                <article className="utility-card">
                  <div className="utility-card-icon"><Fingerprint size={20} /></div>
                  <div className="utility-card-content">
                    <h3>Evidence integrity</h3>
                    <p>Each intake record stores a SHA-256 hash, file metadata and validation details. A matching hash indicates matching file content; it does not establish who created the file or whether it is authentic.</p>
                  </div>
                </article>
                <article className="utility-card">
                  <div className="utility-card-icon"><FileSearch size={20} /></div>
                  <div className="utility-card-content">
                    <h3>Understanding results</h3>
                    <p>Probabilities describe model outputs, not certainty. “Likely authentic” and “potentially manipulated” are model-based interpretations. Review the limitations and supporting evidence before drawing conclusions.</p>
                  </div>
                </article>
                <article className="utility-card">
                  <div className="utility-card-icon"><AlertCircle size={20} /></div>
                  <div className="utility-card-content">
                    <h3>Important limitations</h3>
                    <p>ELA differences do not independently prove editing. Metadata can be missing or altered. Models may misclassify unfamiliar media or manipulation methods. Treat outputs as investigative indicators, not definitive proof.</p>
                  </div>
                </article>
              </div>

              <div className="information-panel">
                <div className="info-icon"><CircleHelp size={21} /></div>
                <div>
                  <h3>Need to troubleshoot?</h3>
                  <p>Check that the FastAPI backend is running at {API_URL}. The system status in the top bar shows whether the frontend can reach the API.</p>
                </div>
              </div>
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

function ResultPanel({ result, onReset, onDownload }) {
  const detection = result.detection || {}
  const evidence = result.evidence || {}
  const interpretation = result.interpretation || {}
  const prediction = interpretation.interpretation || 'inconclusive'
  const label = prediction === 'authentic'
    ? 'Likely Authentic'
    : prediction === 'manipulated'
      ? 'Potentially Manipulated'
      : 'Inconclusive'

  const confidence = detection.confidence
  const probabilities = detection.probabilities || {}
  const videoStats = detection.video_statistics
  const mediaInfo = detection.image_information ||
    detection.audio_information || videoStats || {}

  return (
    <section className="results-container">
      <div className="result-heading">
        <div>
          <span className="section-kicker">ANALYSIS COMPLETE</span>
          <h2>Forensic analysis results</h2>
          <p>{result.filename || detection.filename || 'Uploaded file'}</p>
        </div>
        <div className="result-actions">
          <button className="secondary-button" onClick={onDownload}>
            <Download size={16} /> Export JSON
          </button>
          <button className="secondary-button" onClick={onReset}>
            <RefreshCw size={16} /> New analysis
          </button>
        </div>
      </div>

      <div className={`prediction-card ${prediction}`}>
        <div className="prediction-icon">
          {prediction === 'inconclusive' ? <AlertCircle size={25} /> : <CheckCircle2 size={25} />}
        </div>
        <div>
          <span>DETECTION INTERPRETATION</span>
          <h2>{label}</h2>
          <p>Model output: {interpretation.native_prediction || detection.prediction_label || detection.video_prediction_label || 'Unavailable'}</p>
        </div>
        {confidence !== undefined && (
          <div className="confidence">
            <strong>{Number(confidence).toFixed(2)}%</strong>
            <span>Model confidence</span>
          </div>
        )}
      </div>

      {Object.keys(probabilities).length > 0 && (
        <div className="detail-card probability-panel">
          <h3>Class probabilities</h3>
          {Object.entries(probabilities).map(([name, value]) => (
            <div className="probability-row" key={name}>
              <div><span>{name}</span><strong>{(Number(value) * 100).toFixed(2)}%</strong></div>
              <div className="probability-track">
                <div style={{ width: `${Math.max(0, Math.min(100, Number(value) * 100))}%` }} />
              </div>
            </div>
          ))}
        </div>
      )}

      {videoStats && (
        <div className="detail-grid">
          {[
            ['Frames analysed', videoStats.frames_analysed],
            ['Faces analysed', videoStats.total_faces_analysed],
            ['Fake frame percentage', videoStats.fake_frame_percentage !== undefined ? `${Number(videoStats.fake_frame_percentage).toFixed(2)}%` : '—'],
            ['Average fake probability', videoStats.average_fake_probability !== undefined ? `${(Number(videoStats.average_fake_probability) * 100).toFixed(2)}%` : '—'],
          ].map(([name, value]) => (
            <div className="detail-card" key={name}>
              <span>{name}</span><strong>{value ?? '—'}</strong>
            </div>
          ))}
        </div>
      )}

      <div className="detail-grid">
        <div className="detail-card">
          <span>MODALITY</span>
          <strong>{result.modality || '—'}</strong>
        </div>
        <div className="detail-card">
          <span>MODEL</span>
          <strong>{detection.model || '—'}</strong>
        </div>
        <div className="detail-card">
          <span>FILE SIZE</span>
          <strong>{evidence.file_size_bytes !== undefined ? `${(evidence.file_size_bytes / 1024).toFixed(2)} KB` : '—'}</strong>
        </div>
        <div className="detail-card">
          <span>INTEGRITY STATUS</span>
          <strong>{evidence.integrity_status || '—'}</strong>
        </div>
        {Object.entries(mediaInfo).slice(0, 4).map(([key, value]) => (
          <div className="detail-card" key={key}>
            <span>{key.replaceAll('_', ' ')}</span>
            <strong>{typeof value === 'object' ? JSON.stringify(value) : String(value ?? '—')}</strong>
          </div>
        ))}
      </div>

      <div className="hash-panel">
        <div><Fingerprint size={19} /><strong>SHA-256 Evidence Hash</strong></div>
        <code>{evidence.sha256 || 'Not available'}</code>
        <small>Use this hash to verify whether the analysed file has changed.</small>
      </div>

     
{result.additional_forensics?.ela_analysis && (
  <div className="result-section">
    <h3>Error Level Analysis</h3>

    <div className="detail-grid">
      <div className="detail-card">
        <span>ELA STATUS</span>
        <strong>{result.additional_forensics.ela_analysis.status || 'Available'}</strong>
      </div>

      <div className="detail-card">
        <span>JPEG QUALITY</span>
        <strong>{result.additional_forensics.ela_analysis.jpeg_quality ?? '—'}</strong>
      </div>

      <div className="detail-card">
        <span>MEAN PIXEL DIFFERENCE</span>
        <strong>{result.additional_forensics.ela_analysis.statistics?.mean_pixel_difference ?? '—'}</strong>
      </div>

      <div className="detail-card">
        <span>MAXIMUM PIXEL DIFFERENCE</span>
        <strong>{result.additional_forensics.ela_analysis.statistics?.maximum_pixel_difference ?? '—'}</strong>
      </div>

      <div className="detail-card">
        <span>NON-ZERO DIFFERENCE</span>
        <strong>
          {result.additional_forensics.ela_analysis.statistics?.nonzero_difference_percentage != null
            ? `${result.additional_forensics.ela_analysis.statistics.nonzero_difference_percentage}%`
            : '—'}
        </strong>
      </div>
    </div>

    <p className="result-note">
      ELA highlights differences after JPEG recompression.
      These indicators are supporting forensic evidence and do not
      independently establish image manipulation.
    </p>
  </div>
)}


      {result.limitations?.length > 0 && (
        <div className="limitations-panel">
          <h3>Interpretation limitations</h3>
          <ul>{result.limitations.map((item, index) => <li key={index}>{item}</li>)}</ul>
        </div>
      )}
    </section>
  )
}

export default App
