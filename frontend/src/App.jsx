import { useState, useRef, useEffect, useCallback } from 'react'
import './App.css'

const API_BASE = 'http://localhost:8080/api'

function App() {
  const [query, setQuery] = useState('')
  const [results, setResults] = useState(null)
  const [docState, setDocState] = useState({
    loaded: false,
    file: null,
    pages: 0,
    chunks: 0,
    indexSize: 0,
    docType: null,
  })
  const [processing, setProcessing] = useState(false)
  const [searching, setSearching] = useState(false)
  const [sseConnected, setSseConnected] = useState(false)
  const [dragOver, setDragOver] = useState(false)
  const [pipelineStatus, setPipelineStatus] = useState(null)
  const [events, setEvents] = useState([])

  const fileInputRef = useRef(null)
  const resultsRef = useRef(null)

  // SSE connection
  useEffect(() => {
    const es = new EventSource(`${API_BASE}/events`)
    es.onopen = () => setSseConnected(true)
    es.onmessage = (e) => {
      try {
        const evt = JSON.parse(e.data)
        if (evt.type === 'connected') { setSseConnected(true); return }
        setEvents(prev => [...prev.slice(-20), { ...evt, id: Date.now() }])
      } catch { /* ignore */ }
    }
    es.onerror = () => setSseConnected(false)
    return () => es.close()
  }, [])

  // Fetch status on load
  useEffect(() => {
    fetch(`${API_BASE}/status`)
      .then(r => r.json())
      .then(setPipelineStatus)
      .catch(() => { })
  }, [docState.loaded])

  // Upload handler
  const uploadFile = useCallback(async (file) => {
    if (!file || !file.name.toLowerCase().endsWith('.pdf')) return
    setProcessing(true)
    setResults(null)

    const form = new FormData()
    form.append('pdf', file)

    try {
      const resp = await fetch(`${API_BASE}/upload`, { method: 'POST', body: form })
      const data = await resp.json()
      if (!resp.ok) throw new Error(data.error || 'Upload failed')

      setDocState({
        loaded: true,
        file: data.source_file,
        pages: data.total_pages,
        chunks: data.total_chunks,
        indexSize: data.index_size,
        docType: data.doc_type,
      })
    } catch (err) {
      setEvents(prev => [...prev, { type: 'error', data: { error: err.message }, id: Date.now() }])
    } finally {
      setProcessing(false)
    }
  }, [])

  // Retrieve handler
  const handleRetrieve = async () => {
    const q = query.trim()
    if (!q || searching) return
    setSearching(true)

    try {
      const resp = await fetch(`${API_BASE}/retrieve`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query: q }),
      })
      const data = await resp.json()
      if (!resp.ok) throw new Error(data.error || 'Retrieval failed')
      setResults(data)
    } catch (err) {
      setResults({ error: err.message })
    } finally {
      setSearching(false)
    }
  }

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); handleRetrieve() }
  }

  const handleDrop = (e) => {
    e.preventDefault(); setDragOver(false)
    const file = e.dataTransfer.files[0]
    if (file) uploadFile(file)
  }

  const scoreColor = (score) => {
    if (score >= 0.7) return 'var(--success)'
    if (score >= 0.4) return 'var(--accent-light)'
    if (score >= 0.2) return 'var(--warning)'
    return 'var(--text-muted)'
  }

  return (
    <div className="app">
      {/* ── Sidebar ── */}
      <aside className="sidebar">
        <div className="sidebar-brand">
          <div className="logo">F</div>
          <div>
            <h1>Stratify</h1>
            <span>Semantic Retrieval Engine</span>
          </div>
        </div>

        {/* Upload */}
        <div
          className={`upload-zone${dragOver ? ' drag-over' : ''}${processing ? ' processing' : ''}${docState.loaded ? ' ready' : ''}`}
          onClick={() => !processing && fileInputRef.current?.click()}
          onDragOver={(e) => { e.preventDefault(); setDragOver(true) }}
          onDragLeave={() => setDragOver(false)}
          onDrop={handleDrop}
        >
          <div className="upload-icon">
            {processing ? '\u23F3' : docState.loaded ? '\u2705' : '\uD83D\uDCC4'}
          </div>
          <h3>{processing ? 'Indexing...' : docState.loaded ? docState.file : 'Upload PDF'}</h3>
          <p>
            {processing ? 'Building FAISS index'
              : docState.loaded ? `${docState.pages} pages \u00B7 ${docState.chunks} chunks \u00B7 ${docState.indexSize} vectors`
                : 'Drag & drop or click'}
          </p>
          {processing && <div className="progress-bar"><div className="fill indeterminate" /></div>}
          <input ref={fileInputRef} type="file" accept=".pdf" hidden
            onChange={(e) => { if (e.target.files[0]) uploadFile(e.target.files[0]); e.target.value = '' }} />
        </div>

        {/* Pipeline Status */}
        <div className="status-card">
          <h4>Pipeline</h4>
          <div className="status-row">
            <span className="label">Gateway</span>
            <span className="value">
              <span className={`status-dot ${sseConnected ? 'green' : 'red'}`} />
              {sseConnected ? 'Online' : 'Offline'}
            </span>
          </div>
          <div className="status-row">
            <span className="label">Index</span>
            <span className="value">{docState.loaded ? `${docState.indexSize} vectors` : 'Empty'}</span>
          </div>
          {pipelineStatus && (
            <>
              <div className="status-row">
                <span className="label">Embedder</span>
                <span className="value" title={pipelineStatus.embedding_model}>
                  {pipelineStatus.embedding_model?.split('/').pop() || '—'}
                </span>
              </div>
              <div className="status-row">
                <span className="label">Reranker</span>
                <span className="value" title={pipelineStatus.reranker_model}>
                  {pipelineStatus.reranker_model?.split('/').pop() || '—'}
                </span>
              </div>
              <div className="status-row">
                <span className="label">LLM</span>
                <span className="value">{pipelineStatus.provider || 'none'}</span>
              </div>
            </>
          )}
        </div>

        {/* Event Log */}
        {events.length > 0 && (
          <div className="status-card event-log">
            <h4>Event Log</h4>
            {events.slice(-5).reverse().map(evt => (
              <div key={evt.id} className="event-entry">
                <span className="event-type">{evt.type}</span>
                <span className="event-time">
                  {new Date(evt.timestamp || Date.now()).toLocaleTimeString()}
                </span>
              </div>
            ))}
          </div>
        )}
      </aside>

      {/* ── Main ── */}
      <main className="main">
        <div className="chat-header">
          <h2>{docState.loaded ? docState.file : 'Semantic Retrieval'}</h2>
          <span className={`badge ${sseConnected ? 'connected' : 'disconnected'}`}>
            {sseConnected ? 'LIVE' : 'OFFLINE'}
          </span>
        </div>

        <div className="messages">
          {!results && !searching && (
            <div className="empty-state">
              <div className="icon">{'\uD83D\uDD0D'}</div>
              <h3>Semantic Document Search</h3>
              <p>
                Upload a PDF, then query it. The engine performs dense retrieval
                with FAISS, reranks with a cross-encoder, and returns passages
                with calibrated relevance scores.
              </p>
              {docState.loaded && (
                <div className="stats-grid">
                  <div className="stat"><span className="stat-value">{docState.pages}</span><span className="stat-label">Pages</span></div>
                  <div className="stat"><span className="stat-value">{docState.chunks}</span><span className="stat-label">Chunks</span></div>
                  <div className="stat"><span className="stat-value">{docState.indexSize}</span><span className="stat-label">Vectors</span></div>
                </div>
              )}
            </div>
          )}

          {searching && (
            <div className="empty-state">
              <div className="loading-dots"><span /><span /><span /></div>
              <p>Retrieving and reranking passages...</p>
            </div>
          )}

          {results && !results.error && (
            <div className="retrieval-results" ref={resultsRef}>
              <div className="results-header">
                <h3>Retrieved Passages</h3>
                <div className="results-meta">
                  <span className="meta-tag">{results.passages?.length || 0} passages</span>
                  <span className="meta-tag">{results.total_candidates} candidates searched</span>
                  <span className="meta-tag">top score: {((results.top_score || 0) * 100).toFixed(1)}%</span>
                </div>
              </div>

              {results.passages?.map((p, i) => (
                <div key={i} className="passage-card">
                  <div className="passage-header">
                    <div className="passage-rank">#{i + 1}</div>
                    <div className="passage-meta">
                      <span className="passage-page">Page {p.page_number}</span>
                      <span className="passage-type">{p.section_type}</span>
                      <span className="passage-tokens">{p.token_count} tokens</span>
                    </div>
                    <div className="passage-score" style={{ color: scoreColor(p.score) }}>
                      {(p.score * 100).toFixed(1)}%
                    </div>
                  </div>
                  <div className="score-bar">
                    <div className="score-fill" style={{ width: `${p.score * 100}%`, background: scoreColor(p.score) }} />
                  </div>
                  <p className="passage-text">{p.text}</p>
                </div>
              ))}

              {results.generated && (
                <div className="generated-card">
                  <h4>Generated Summary</h4>
                  <p>{results.generated}</p>
                  <span className="meta-tag">{results.provider}</span>
                </div>
              )}
            </div>
          )}

          {results?.error && (
            <div className="empty-state">
              <p className="error-text">Error: {results.error}</p>
            </div>
          )}
        </div>

        <div className="input-bar">
          <div className="input-wrapper">
            <input
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              onKeyDown={handleKeyDown}
              placeholder={docState.loaded ? 'Search the document...' : 'Upload a PDF first'}
              disabled={!docState.loaded || searching}
            />
            <button className="send-btn" onClick={handleRetrieve}
              disabled={!query.trim() || !docState.loaded || searching}>
              {'\u2192'}
            </button>
          </div>
        </div>
      </main>
    </div>
  )
}

export default App
