import { useState } from 'react'

type Props = {
  onVote: (rating: 'like' | 'dislike', comment?: string) => void
}

export function FeedbackBar({ onVote }: Props) {
  const [open, setOpen] = useState(false)
  const [comment, setComment] = useState('')

  return (
    <div className="feedback-bar">
      <button className="chip" onClick={() => onVote('like')}><i className="bi bi-hand-thumbs-up" /> Полезно</button>
      <button className="chip" onClick={() => setOpen((v) => !v)}><i className="bi bi-hand-thumbs-down" /> Не полезно</button>
      {open && (
        <div className="feedback-comment">
          <textarea value={comment} onChange={(e) => setComment(e.target.value)} placeholder="Что улучшить?" />
          <button className="glass-btn" onClick={() => onVote('dislike', comment)}>Сохранить</button>
        </div>
      )}
    </div>
  )
}
