import { useEffect, useMemo, useRef, useState } from 'react'
import { ChatComposer } from './components/ChatComposer'
import { ChatMessage } from './components/ChatMessage'
import { SessionStartForm } from './components/SessionStartForm'
import { Toast } from './components/Toast'
import { closeSession, saveFeedback, sendMessage, startSession } from './lib/api'

type Msg = { id: string; role: 'user' | 'assistant'; text: string; latencyMs?: number }

export default function App() {
  const [session, setSession] = useState<{ id: string; user: string; role?: string; startedAt: string } | null>(null)
  const [messages, setMessages] = useState<Msg[]>([])
  const [loading, setLoading] = useState(false)
  const [toast, setToast] = useState('')
  const ref = useRef<HTMLDivElement>(null)

  useEffect(() => {
    ref.current?.scrollTo({ top: ref.current.scrollHeight, behavior: 'smooth' })
  }, [messages, loading])

  useEffect(() => {
    if (!toast) return
    const t = setTimeout(() => setToast(''), 1600)
    return () => clearTimeout(t)
  }, [toast])

  const meta = useMemo(() => {
    if (!session) return null
    return [
      { icon: 'bi-person', label: session.user },
      { icon: 'bi-briefcase', label: session.role || '—' },
      { icon: 'bi-fingerprint', label: session.id },
      { icon: 'bi-calendar3', label: new Date(session.startedAt).toLocaleString('ru-RU') },
    ]
  }, [session])

  if (!session) {
    return <main className="app-shell"><SessionStartForm onStart={async (user, role) => {
      const data = await startSession(user, role)
      setSession({ id: data.session_id, user, role, startedAt: data.started_at })
    }} /></main>
  }

  return (
    <main className="app-shell">
      <header className="glass-card app-header">
        <h1>AI Studio Agent Console</h1>
        <button className="glass-btn" onClick={async () => {
          await closeSession(session.id)
          setSession(null)
          setMessages([])
        }}><i className="bi bi-plus-circle" /> Новая сессия</button>
      </header>

      <section className="glass-card metadata-panel">
        {meta?.map((m) => <span className="chip" key={m.icon}><i className={`bi ${m.icon}`} /> {m.label}</span>)}
      </section>

      <section ref={ref} className="chat-feed">
        {messages.map((m) => (
          <ChatMessage
            key={m.id}
            role={m.role}
            text={m.text}
            latencyMs={m.latencyMs}
            onCopy={() => { navigator.clipboard.writeText(m.text); setToast('Ответ скопирован') }}
            onFeedback={(rating, comment) => saveFeedback(m.id, rating, comment)}
          />
        ))}
        {loading && <div className="typing">AI печатает…</div>}
      </section>

      <ChatComposer loading={loading} onSend={async (text) => {
        setLoading(true)
        setMessages((v) => [...v, { id: crypto.randomUUID(), role: 'user', text }])
        try {
          const resp = await sendMessage(session.id, text)
          setMessages((v) => [...v, { id: resp.assistant_message_id, role: 'assistant', text: resp.assistant_text, latencyMs: resp.latency_ms }])
        } finally {
          setLoading(false)
        }
      }} />

      {toast && <Toast text={toast} />}
    </main>
  )
}
