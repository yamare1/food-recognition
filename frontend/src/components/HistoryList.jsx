function timeAgo(iso) {
  const seconds = (Date.now() - new Date(`${iso}Z`).getTime()) / 1000;
  if (seconds < 60) return "just now";
  if (seconds < 3600) return `${Math.floor(seconds / 60)} min ago`;
  if (seconds < 86400) return `${Math.floor(seconds / 3600)} h ago`;
  return `${Math.floor(seconds / 86400)} d ago`;
}

export default function HistoryList({ items }) {
  if (!items.length) return null;
  return (
    <section className="history" aria-labelledby="history-heading">
      <h2 id="history-heading">Recent analyses</h2>
      <ul>
        {items.map((h) => (
          <li key={h.analysis_id}>
            <span>{h.display_name}</span>
            <span className="muted">
              {Math.round(h.confidence * 100)}% · {Math.round(h.estimated_grams)} g · {Math.round(h.calories)} kcal
              {h.questions_asked > 0 && ` · ${h.questions_asked} question${h.questions_asked > 1 ? "s" : ""}`}
            </span>
            <span className="muted">{timeAgo(h.created_at)}</span>
          </li>
        ))}
      </ul>
    </section>
  );
}
