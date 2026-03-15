import { useState } from 'react'

export function ChatComposer({ loading, onSend }: { loading: boolean; onSend: (v: string) => void }) {
  const [value, setValue] = useState('')
  return (
    <div className="composer glass-card">
      <textarea
        placeholder="Введите сообщение..."
        value={value}
        onChange={(e) => setValue(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault()
            if (value.trim()) {
              onSend(value)
              setValue('')
            }
          }
        }}
      />
      <button disabled={loading} className="glass-btn" onClick={() => { if (value.trim()) { onSend(value); setValue('') } }}>
        <i className="bi bi-send" /> Отправить
      </button>
    </div>
  )
}
