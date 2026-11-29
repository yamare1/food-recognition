export default function PredictionList({ predictions, selected, onSelect }) {
  return (
    <fieldset className="predictions">
      <legend>Not right? Pick the closest match</legend>
      {predictions.map((p) => (
        <label key={p.name} className={`prediction ${p.name === selected ? "prediction--active" : ""}`}>
          <input
            type="radio"
            name="prediction"
            value={p.name}
            checked={p.name === selected}
            onChange={() => onSelect(p.name)}
          />
          <span className="prediction__name">{p.display_name}</span>
          <span className="prediction__bar" aria-hidden="true">
            <span style={{ width: `${Math.max(2, p.probability * 100)}%` }} />
          </span>
          <span className="prediction__pct">{(p.probability * 100).toFixed(1)}%</span>
        </label>
      ))}
    </fieldset>
  );
}
