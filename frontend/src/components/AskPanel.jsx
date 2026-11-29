import { useState } from "react";
import { askQuestion } from "../api.js";

const SUGGESTIONS = ["How much protein is in this?", "Is it vegan?", "Does it contain gluten?", "Is this healthy?"];

export default function AskPanel({ food, grams, analysisId }) {
  const [question, setQuestion] = useState("");
  const [thread, setThread] = useState([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  async function submit(text) {
    const q = text.trim();
    if (!q || busy) return;
    setBusy(true);
    setError("");
    try {
      const res = await askQuestion({ question: q, food: food.name, grams, analysisId });
      setThread((t) => [...t, { question: q, ...res }]);
      setQuestion("");
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="card" aria-labelledby="ask-heading">
      <h2 id="ask-heading">Ask about this food</h2>

      {thread.length > 0 && (
        <ol className="thread" aria-live="polite">
          {thread.map((m, i) => (
            <li key={i}>
              <p className="thread__q">{m.question}</p>
              <p className="thread__a">{m.answer}</p>
            </li>
          ))}
        </ol>
      )}

      <form
        className="ask-form"
        onSubmit={(e) => {
          e.preventDefault();
          submit(question);
        }}
      >
        <input
          type="text"
          value={question}
          maxLength={500}
          placeholder={`e.g. How many calories in 2 servings of ${food.display_name.toLowerCase()}?`}
          aria-label="Your question"
          onChange={(e) => setQuestion(e.target.value)}
        />
        <button type="submit" disabled={busy || !question.trim()}>
          {busy ? "Thinking…" : "Ask"}
        </button>
      </form>

      <div className="suggestions">
        {SUGGESTIONS.map((s) => (
          <button key={s} type="button" disabled={busy} onClick={() => submit(s)}>
            {s}
          </button>
        ))}
      </div>
      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}
    </section>
  );
}
