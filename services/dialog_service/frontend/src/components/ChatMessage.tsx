import { FeedbackBar } from './FeedbackBar'
import { TransportChips } from './TransportChips'

export function ChatMessage({
  role,
  text,
  latencyMs,
  onCopy,
  onFeedback,
}: {
  role: 'user' | 'assistant'
  text: string
  latencyMs?: number
  onCopy?: () => void
  onFeedback?: (rating: 'like' | 'dislike', comment?: string) => void
}) {
  return (
    <article className={`message ${role} glass-card fade-up`}>
      <div className="message-header">
        <strong>{role === 'user' ? 'Вы' : 'AI Агент'}</strong>
        {latencyMs !== undefined && <span className="chip"><i className="bi bi-clock-history" /> {latencyMs}ms</span>}
      </div>
      <p>{text}</p>
      {role === 'assistant' && (
        <>
          <TransportChips text={text} />
          <div className="message-actions">
            <button className="chip" onClick={onCopy}><i className="bi bi-copy" /> Копировать</button>
          </div>
          {onFeedback && <FeedbackBar onVote={onFeedback} />}
        </>
      )}
    </article>
  )
}
