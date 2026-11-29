import { useEffect, useState } from "react";
import { searchFoods } from "../api.js";

// Look up any of the 101 foods directly, without a photo.
export default function FoodSearch({ onPick }) {
  const [q, setQ] = useState("");
  const [results, setResults] = useState([]);

  useEffect(() => {
    if (!q.trim()) return;
    let cancelled = false;
    const t = setTimeout(() => {
      searchFoods(q.trim())
        .then((r) => !cancelled && setResults(r))
        .catch(() => !cancelled && setResults([]));
    }, 200);
    return () => {
      cancelled = true;
      clearTimeout(t);
    };
  }, [q]);

  const shown = q.trim() ? results : [];

  return (
    <div className="food-search">
      <input
        type="search"
        value={q}
        placeholder="…or look up a food by name"
        aria-label="Search foods"
        onChange={(e) => setQ(e.target.value)}
      />
      {shown.length > 0 && (
        <ul className="food-search__results">
          {shown.map((f) => (
            <li key={f.name}>
              <button
                type="button"
                onClick={() => {
                  onPick(f);
                  setQ("");
                }}
              >
                {f.display_name} <span className="muted">{f.calories} kcal / 100 g</span>
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
