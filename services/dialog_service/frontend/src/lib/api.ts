export type SessionInfo = {
  sessionId: string
  startedAt: string
  userLabel: string
  roleLabel?: string
}

export type ChatMessage = {
  id: string
  role: 'user' | 'assistant'
  text: string
  createdAt: string
  latencyMs?: number
}

const API_BASE = import.meta.env.VITE_API_BASE ?? '/api'

export async function startSession(userLabel: string, roleLabel?: string) {
  const res = await fetch(`${API_BASE}/session/start`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ user_label: userLabel, role_label: roleLabel || null }),
  })
  if (!res.ok) throw new Error('Не удалось создать сессию')
  return res.json()
}

export async function sendMessage(sessionId: string, text: string) {
  const res = await fetch(`${API_BASE}/chat/send`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ session_id: sessionId, text }),
  })
  if (!res.ok) throw new Error('Ошибка отправки сообщения')
  return res.json()
}

export async function saveFeedback(messageId: string, rating: 'like' | 'dislike', comment?: string) {
  const res = await fetch(`${API_BASE}/message/feedback`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ message_id: messageId, rating, comment }),
  })
  if (!res.ok) throw new Error('Не удалось сохранить feedback')
}

export async function closeSession(sessionId: string) {
  await fetch(`${API_BASE}/session/close`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ session_id: sessionId }),
  })
}
