// The API returns nutrition per 100 g on each food; these helpers scale it on the client
// so the portion slider updates instantly without a round trip.
export const NUTRIENTS = [
  { key: "calories", label: "Calories", unit: "kcal" },
  { key: "protein_g", label: "Protein", unit: "g" },
  { key: "carbs_g", label: "Carbohydrates", unit: "g" },
  { key: "fat_g", label: "Fat", unit: "g" },
  { key: "fiber_g", label: "Fiber", unit: "g" },
  { key: "sugar_g", label: "Sugar", unit: "g" },
  { key: "sodium_mg", label: "Sodium", unit: "mg" },
];

export function scaleNutrition(food, grams) {
  const factor = grams / 100;
  return Object.fromEntries(NUTRIENTS.map(({ key }) => [key, Math.round(food[key] * factor * 10) / 10]));
}

export function formatAmount(value, unit) {
  return unit === "g" ? `${value.toFixed(1)} ${unit}` : `${Math.round(value)} ${unit}`;
}

// Share of calories from each macro, using 4/4/9 kcal per gram.
export function macroSplit(food) {
  const kcal = { protein: food.protein_g * 4, carbs: food.carbs_g * 4, fat: food.fat_g * 9 };
  const total = kcal.protein + kcal.carbs + kcal.fat || 1;
  return Object.fromEntries(Object.entries(kcal).map(([k, v]) => [k, v / total]));
}
