export function Toast({ text }: { text: string }) {
  return <div className="toast glass-card"><i className="bi bi-check2-circle" /> {text}</div>
}
