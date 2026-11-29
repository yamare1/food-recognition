import { NUTRIENTS, formatAmount, macroSplit, scaleNutrition } from "../nutrition.js";

const MIN_G = 10;
const MAX_G = 1000;

export default function NutritionPanel({ food, grams, onGramsChange, estimatedGrams }) {
  const values = scaleNutrition(food, grams);
  const split = macroSplit(food);

  return (
    <section className="card" aria-labelledby="nutrition-heading">
      <div className="card__header">
        <h2 id="nutrition-heading">{food.display_name}</h2>
        <span className="tag">{food.vegetarian ? "Vegetarian" : "Contains meat or fish"}</span>
      </div>

      <div className="portion">
        <label htmlFor="grams">
          Portion: <strong>{grams} g</strong>
          {estimatedGrams != null && <span className="muted"> · estimated {estimatedGrams} g from the photo</span>}
        </label>
        <input
          id="grams"
          type="range"
          min={MIN_G}
          max={MAX_G}
          step={5}
          value={grams}
          onChange={(e) => onGramsChange(Number(e.target.value))}
        />
        <div className="portion__presets">
          <button type="button" onClick={() => onGramsChange(food.serving_g)}>
            1 serving ({food.serving_g} g)
          </button>
          <button type="button" onClick={() => onGramsChange(100)}>
            100 g
          </button>
          {estimatedGrams != null && (
            <button type="button" onClick={() => onGramsChange(estimatedGrams)}>
              Photo estimate
            </button>
          )}
        </div>
      </div>

      <p className="calories" aria-live="polite">
        <span className="calories__value">{Math.round(values.calories)}</span> kcal
      </p>

      <div className="macro-bar" role="img" aria-label="Share of calories from protein, carbs and fat">
        <span className="macro-bar__protein" style={{ flexGrow: split.protein }} />
        <span className="macro-bar__carbs" style={{ flexGrow: split.carbs }} />
        <span className="macro-bar__fat" style={{ flexGrow: split.fat }} />
      </div>
      <ul className="macro-legend">
        <li>
          <i className="swatch swatch--protein" /> Protein {Math.round(split.protein * 100)}%
        </li>
        <li>
          <i className="swatch swatch--carbs" /> Carbs {Math.round(split.carbs * 100)}%
        </li>
        <li>
          <i className="swatch swatch--fat" /> Fat {Math.round(split.fat * 100)}%
        </li>
      </ul>

      <table className="nutrition-table">
        <caption className="sr-only">Nutrition for {grams} g</caption>
        <tbody>
          {NUTRIENTS.filter((n) => n.key !== "calories").map(({ key, label, unit }) => (
            <tr key={key}>
              <th scope="row">{label}</th>
              <td>{formatAmount(values[key], unit)}</td>
            </tr>
          ))}
        </tbody>
      </table>

      {food.allergens.length > 0 && (
        <p className="allergens">
          <span className="muted">Commonly contains:</span>{" "}
          {food.allergens.map((a) => (
            <span key={a} className="pill">
              {a}
            </span>
          ))}
        </p>
      )}
      <p className="footnote">Typical values for this dish. Recipes vary, so treat these as estimates.</p>
    </section>
  );
}
