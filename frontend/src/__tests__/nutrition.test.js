import { formatAmount, macroSplit, scaleNutrition } from "../nutrition.js";
import { pizza } from "./fixtures.js";

test("scales per-100 g values to a portion", () => {
  const n = scaleNutrition(pizza, 250);
  expect(n.calories).toBe(665);
  expect(n.protein_g).toBe(27.5);
  expect(n.sodium_mg).toBe(1500);
});

test("macro split sums to 1", () => {
  const split = macroSplit(pizza);
  expect(split.protein + split.carbs + split.fat).toBeCloseTo(1);
  expect(split.carbs).toBeGreaterThan(split.protein);
});

test("formats grams with one decimal and other units as integers", () => {
  expect(formatAmount(3.14, "g")).toBe("3.1 g");
  expect(formatAmount(599.6, "mg")).toBe("600 mg");
});
