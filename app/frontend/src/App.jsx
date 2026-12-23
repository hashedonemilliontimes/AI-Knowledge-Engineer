import React, { useEffect, useRef, useState } from 'react'

const SOURCE_MARKER = /\s*Sources:\s*\[[^\]]*\]\s*$/i

function normalizeChunkId(value) {
  return String(value ?? '').trim()
}

function chunkTitle(chunk, fallback = 'NAGA Rulebook Source') {
  const metadata = chunk?.metadata || {}
  if (typeof metadata.heading === 'string' && metadata.heading.trim()) return metadata.heading.trim()
  if (typeof metadata.section_path === 'string' && metadata.section_path.trim()) {
    const pathParts = metadata.section_path.split('>').map((part) => part.trim()).filter(Boolean)
    if (pathParts.length) return pathParts[pathParts.length - 1]
  }
  if (typeof metadata.section === 'string' && metadata.section.trim()) return metadata.section.trim()
  return fallback
}

function stripSourceMarker(text) {
  return String(text || '').replace(SOURCE_MARKER, '').trim()
}

function sourceIdsFor(message) {
  const ids = []

  for (const value of message?.source_ids || []) {
    const normalized = normalizeChunkId(value)
    if (normalized && !ids.includes(normalized)) ids.push(normalized)
  }

  const marker = String(message?.text || '').match(/Sources:\s*\[([^\]]*)\]/i)
  if (marker) {
    for (const value of marker[1].split(',')) {
      const normalized = normalizeChunkId(value.replace(/^\s*ChunkId\s+/i, ''))
      if (/^[A-Za-z0-9_-]+$/.test(normalized) && !ids.includes(normalized)) {
        ids.push(normalized)
      }
    }
  }

  return ids
}

function sourceChunksFor(message) {
  const returned = [
    ...(message?.cited_chunks || []),
    ...(message?.chunks || []),
  ]
  const unique = new Map()
  returned.forEach((chunk) => {
    if (chunk?.id != null) unique.set(normalizeChunkId(chunk.id), chunk)
  })
  return unique
}

function InlineText({ text, sources, onOpenSource }) {
  const chunks = sourceChunksFor(sources)
  const pattern = /(\[[A-Za-z0-9_-]+\]|\bChunkId\s+[A-Za-z0-9_-]+)/gi
  const parts = []
  let cursor = 0

  text.replace(pattern, (match, _group, offset) => {
    if (offset > cursor) parts.push(text.slice(cursor, offset))
    let chunkId
    if (match.startsWith('[')) chunkId = match.slice(1, -1)
    else chunkId = match.replace(/^ChunkId\s+/i, '')

    const chunk = chunks.get(normalizeChunkId(chunkId))
    parts.push(
      <button
        className="citation"
        key={`${offset}-${chunkId}`}
        type="button"
        onClick={() => onOpenSource(normalizeChunkId(chunkId), chunk)}
        title={chunk ? chunkTitle(chunk) : 'Open source'}
      >
        {chunk ? chunkTitle(chunk) : match}
      </button>,
    )
    cursor = offset + match.length
  })

  if (cursor < text.length) parts.push(text.slice(cursor))
  return <>{parts}</>
}

function MarkdownText({ text, sources, onOpenSource, compact = false }) {
  const lines = String(text || '').split('\n')
  const elements = []
  let i = 0

  while (i < lines.length) {
    const line = lines[i]

    if (!line.trim()) {
      i += 1
      continue
    }

    if (/^\|.*\|$/.test(line.trim())) {
      const table = []
      while (i < lines.length && /^\|.*\|$/.test(lines[i].trim())) {
        table.push(lines[i])
        i += 1
      }
      const rows = table
        .filter((row) => !/^\|\s*:?-+:?/.test(row))
        .map((row) => row.trim().replace(/^\||\|$/g, '').split('|').map((cell) => cell.trim()))
      if (rows.length) {
        elements.push(
          <div className="table-wrap" key={`table-${i}`}>
            <table>
              {rows.map((row, rowIndex) => (
                <tbody key={rowIndex}>
                  <tr>
                    {row.map((cell, cellIndex) => {
                      const CellTag = rowIndex === 0 ? 'th' : 'td'
                      return (
                        <CellTag key={cellIndex}>
                          <InlineText text={cell} sources={sources} onOpenSource={onOpenSource} />
                        </CellTag>
                      )
                    })}
                  </tr>
                </tbody>
              ))}
            </table>
          </div>,
        )
      }
      continue
    }

    const heading = line.match(/^#{1,6}\s+(.*)$/)
    if (heading) {
      elements.push(<h3 key={`heading-${i}`}>{heading[1]}</h3>)
      i += 1
      continue
    }

    const bullet = line.match(/^\s*[-*]\s+(.*)$/)
    if (bullet) {
      const items = []
      while (i < lines.length) {
        const match = lines[i].match(/^\s*[-*]\s+(.*)$/)
        if (!match) break
        items.push(match[1])
        i += 1
      }
      elements.push(
        <ul key={`list-${i}`}>
          {items.map((item, itemIndex) => (
            <li key={itemIndex}><InlineText text={item} sources={sources} onOpenSource={onOpenSource} /></li>
          ))}
        </ul>,
      )
      continue
    }

    const numbered = line.match(/^\s*\d+[.)]\s+(.*)$/)
    if (numbered) {
      const items = []
      while (i < lines.length) {
        const match = lines[i].match(/^\s*\d+[.)]\s+(.*)$/)
        if (!match) break
        items.push(match[1])
        i += 1
      }
      elements.push(
        <ol key={`ordered-${i}`}>
          {items.map((item, itemIndex) => (
            <li key={itemIndex}><InlineText text={item} sources={sources} onOpenSource={onOpenSource} /></li>
          ))}
        </ol>,
      )
      continue
    }

    const paragraph = []
    while (
      i < lines.length &&
      lines[i].trim() &&
      !/^\|.*\|$/.test(lines[i].trim()) &&
      !/^#{1,6}\s/.test(lines[i]) &&
      !/^\s*[-*]\s/.test(lines[i]) &&
      !/^\s*\d+[.)]\s/.test(lines[i])
    ) {
      paragraph.push(lines[i].trim())
      i += 1
    }
    if (paragraph.length) {
      elements.push(
        <p className={compact ? 'compact-paragraph' : ''} key={`paragraph-${i}`}>
          <InlineText text={paragraph.join(' ')} sources={sources} onOpenSource={onOpenSource} />
        </p>,
      )
    }
  }

  return <div className="markdown-text">{elements}</div>
}

function SourceModal({ chunkId, chunk, onClose }) {
  const closeButtonRef = useRef(null)

  useEffect(() => {
    closeButtonRef.current?.focus()
    const handleKey = (event) => {
      if (event.key === 'Escape') onClose()
    }
    window.addEventListener('keydown', handleKey)
    return () => window.removeEventListener('keydown', handleKey)
  }, [onClose])

  return (
    <div className="modal-backdrop" role="presentation" onMouseDown={(event) => {
      if (event.target === event.currentTarget) onClose()
    }}>
      <section className="source-modal" role="dialog" aria-modal="true" aria-labelledby="source-title">
        <header className="source-modal-header">
          <div>
            <span className="eyebrow">Source</span>
            <h2 id="source-title">{chunkTitle(chunk)}</h2>
          </div>
          <button ref={closeButtonRef} className="close-button" type="button" onClick={onClose} aria-label="Close source">×</button>
        </header>

        {chunk ? (
          <>
            <div className="source-content">
              <MarkdownText text={chunk.text || ''} sources={{}} onOpenSource={() => {}} compact />
            </div>
          </>
        ) : (
          <p className="source-fallback">Source text not returned for this chunk ID</p>
        )}
      </section>
    </div>
  )
}

function AssistantAvatar() {
  return <img className="avatar assistant-avatar" src="/NAGA-Logo.jpg" alt="NAGA assistant" />
}

function FileIcon() {
  return (
    <svg aria-hidden="true" viewBox="0 0 20 20" fill="none">
      <path d="M5.5 2.75h5.25l3.75 3.75v10.75H5.5V2.75Z" stroke="currentColor" strokeWidth="1.5" strokeLinejoin="round" />
      <path d="M10.75 2.9v3.85h3.6M7.75 10h4.5M7.75 13h4.5" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
    </svg>
  )
}

function App() {
  const [messages, setMessages] = useState([])
  const [input, setInput] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [activeSource, setActiveSource] = useState(null)
  const feedRef = useRef(null)

  useEffect(() => {
    feedRef.current?.scrollTo({ top: feedRef.current.scrollHeight, behavior: 'smooth' })
  }, [messages, loading])

  const openSource = (chunkId, chunk) => setActiveSource({ chunkId, chunk })

  const openSourceBubble = async (chunkId, message) => {
    const knownChunk = sourceChunksFor(message).get(normalizeChunkId(chunkId))
    if (knownChunk) {
      setMessages((current) => [...current, {
        role: 'source',
        chunkId: normalizeChunkId(chunkId),
        sourceTitle: chunkTitle(knownChunk),
        chunk: knownChunk,
      }])
      return
    }

    try {
      const response = await fetch(`/api/chunks/${encodeURIComponent(chunkId)}`)
      const payload = await response.json().catch(() => ({}))
      if (!response.ok) throw new Error(payload.detail || 'Source chunk could not be loaded.')
      setMessages((current) => [...current, {
        role: 'source',
        chunkId: normalizeChunkId(chunkId),
        sourceTitle: chunkTitle(payload),
        chunk: payload,
      }])
    } catch (requestError) {
      setMessages((current) => [...current, {
        role: 'source',
        chunkId: normalizeChunkId(chunkId),
        sourceTitle: 'Source unavailable',
        chunk: null,
        fallback: requestError.message || 'Source text not returned for this chunk ID',
      }])
    }
  }

  const resetChat = () => {
    setMessages([])
    setInput('')
    setError('')
  }

  const sendMessage = async () => {
    const question = input.trim()
    if (!question || loading) return

    setInput('')
    setError('')
    setMessages((current) => [...current, { role: 'user', text: question }])
    setLoading(true)

    try {
      const response = await fetch('/api/query', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question, top_k: 5 }),
      })
      const payload = await response.json().catch(() => ({}))
      if (!response.ok) throw new Error(payload.detail || 'The rulebook assistant could not answer that question.')

      setMessages((current) => [...current, {
        role: 'assistant',
        text: payload.answer || 'No answer was returned.',
        cited_chunks: payload.cited_chunks || [],
        chunks: payload.chunks || [],
        source_ids: payload.source_ids || [],
      }])
    } catch (requestError) {
      setError(requestError.message || 'Unable to reach the NAGA Rulebook Assistant.')
    } finally {
      setLoading(false)
    }
  }

  const handleKeyDown = (event) => {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault()
      sendMessage()
    }
  }

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <img src="/NAGA-Logo.jpg" alt="NAGA logo" />
          <div>
            <span className="brand-kicker">NORTH AMERICAN GRAPPLING ASSOCIATION</span>
            <h1>NAGA Rulebook Assistant</h1>
            <span className="brand-subtitle">Official Competition Rules Assistant</span>
          </div>
        </div>
        <button className="new-chat-button" type="button" onClick={resetChat} disabled={loading && messages.length === 0}>
          <span className="new-chat-icon" aria-hidden="true">＋</span>
          <span>New Chat</span>
        </button>
      </header>

      <main className="chat-area">
        <div className="message-feed" ref={feedRef}>
          {messages.length === 0 && (
            <section className="empty-state">
              <img src="/NAGA-Logo.jpg" alt="" />
              <h2>Ask the rulebook</h2>
              <p>Get answers grounded in NAGA rules, with clickable source chunks.</p>
              <div className="suggestions">
                {['Can I slam out of a triangle?', 'Can I do a heel hook in no gi as an adult intermediate?', 'Which kids divisions can do submissions?'].map((suggestion) => (
                  <button key={suggestion} type="button" onClick={() => setInput(suggestion)}>{suggestion}</button>
                ))}
              </div>
            </section>
          )}

          {messages.map((message, index) => (
            <article className={`message-row ${message.role}`} key={index}>
              {message.role === 'assistant' ? <AssistantAvatar /> : (
                <div className={`avatar ${message.role === 'source' ? 'source-avatar' : 'user-avatar'}`} aria-hidden="true">
                  {message.role === 'user' ? 'YOU' : <FileIcon />}
                </div>
              )}
              <div className="message-bubble">
                {message.role === 'assistant' ? (
                  <>
                    <MarkdownText
                      text={stripSourceMarker(message.text)}
                      sources={message}
                      onOpenSource={openSource}
                    />
                    {sourceIdsFor(message).length > 0 && (
                      <div className="source-list" aria-label="Cited source chunks">
                        <span className="source-list-label">Sources</span>
                        {sourceIdsFor(message).map((chunkId) => {
                          const knownChunk = sourceChunksFor(message).get(chunkId)
                          return (
                            <button
                              className="source-chip"
                              type="button"
                              key={chunkId}
                              onClick={() => openSourceBubble(chunkId, message)}
                              title={knownChunk ? chunkTitle(knownChunk) : 'Open source'}
                            >
                              {chunkTitle(knownChunk)}
                            </button>
                          )
                        })}
                      </div>
                    )}
                  </>
                ) : message.role === 'source' ? (
                  <>
                    <div className="source-bubble-heading">SOURCE: {message.sourceTitle || chunkTitle(message.chunk)}</div>
                    {message.chunk ? (
                      <>
                        <MarkdownText text={message.chunk.text || ''} sources={{}} onOpenSource={() => {}} compact />
                      </>
                    ) : (
                      <p className="source-fallback">{message.fallback || 'Source text not returned for this chunk ID'}</p>
                    )}
                  </>
                ) : (
                  <p>{message.text}</p>
                )}
              </div>
            </article>
          ))}

          {loading && (
            <article className="message-row assistant">
              <AssistantAvatar />
              <div className="typing-indicator" aria-label="Assistant is thinking">
                <span /><span /><span />
              </div>
            </article>
          )}

          {error && <div className="error-banner" role="alert">{error}</div>}
        </div>

        <div className="composer-wrap">
          <div className="composer">
            <textarea
              rows="1"
              value={input}
              onChange={(event) => setInput(event.target.value)}
              onKeyDown={handleKeyDown}
              placeholder="Ask about NAGA rules…"
              disabled={loading}
              aria-label="Message the NAGA Rulebook Assistant"
            />
            <button className="send-button" type="button" onClick={sendMessage} disabled={!input.trim() || loading} aria-label="Send message">
              <span>Send</span>
              <span aria-hidden="true">↑</span>
            </button>
          </div>
          <p className="composer-note">Press Enter to send · Shift+Enter for a new line</p>
        </div>
      </main>

      {activeSource && (
        <SourceModal
          chunkId={activeSource.chunkId}
          chunk={activeSource.chunk}
          onClose={() => setActiveSource(null)}
        />
      )}
    </div>
  )
}

export default App
