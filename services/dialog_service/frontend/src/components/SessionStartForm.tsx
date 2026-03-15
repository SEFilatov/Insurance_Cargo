type Props = {
  onStart: (user: string, role: string) => void
}

export function SessionStartForm({ onStart }: Props) {
  return (
    <div className="glass-card start-form">
      <h1>Тестирование AI-агента</h1>
      <p className="muted">Введите данные тестировщика и начните новую сессию.</p>
      <form
        onSubmit={(e) => {
          e.preventDefault()
          const form = e.currentTarget
          const fd = new FormData(form)
          onStart(String(fd.get('user') ?? ''), String(fd.get('role') ?? ''))
        }}
      >
        <label>Имя / псевдоним</label>
        <input name="user" required placeholder="Например, QA-ivanov" />
        <label>Подразделение / роль</label>
        <input name="role" placeholder="Например, underwriting" />
        <button className="glass-btn" type="submit">
          <i className="bi bi-play-circle" /> Начать сессию
        </button>
      </form>
    </div>
  )
}
