const MAP: Record<string, { icon: string; label: string }> = {
  авто: { icon: 'bi-truck', label: 'Авто' },
  ж_д: { icon: 'bi-train-freight-front', label: 'Ж/Д' },
  авиа: { icon: 'bi-airplane', label: 'Авиа' },
  море: { icon: 'bi-water', label: 'Море' },
}

export function TransportChips({ text }: { text: string }) {
  const lower = text.toLowerCase()
  const chips = [
    lower.includes('автомобиль') && MAP.авто,
    lower.includes('железнодорож') && MAP.ж_д,
    lower.includes('авиацион') && MAP.авиа,
    lower.includes('морск') && MAP.море,
  ].filter(Boolean)

  if (!chips.length) return null

  return (
    <div className="chip-row">
      {chips.map((chip) => (
        <span key={chip!.label} className="chip"><i className={`bi ${chip!.icon}`} /> {chip!.label}</span>
      ))}
    </div>
  )
}
