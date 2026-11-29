export const pizza = {
  name: "pizza",
  display_name: "Pizza",
  calories: 266,
  protein_g: 11,
  fat_g: 10,
  carbs_g: 33,
  fiber_g: 2.3,
  sugar_g: 3.6,
  sodium_mg: 600,
  serving_g: 200,
  vegetarian: true,
  allergens: ["gluten", "dairy"],
};

export const lasagna = { ...pizza, name: "lasagna", display_name: "Lasagna", calories: 165, vegetarian: false };

export const analysis = {
  analysis_id: 7,
  classifier: "efficientnet_b0",
  predictions: [
    { name: "pizza", display_name: "Pizza", probability: 0.82 },
    { name: "lasagna", display_name: "Lasagna", probability: 0.1 },
  ],
  food: pizza,
  portion: { grams: 150, fill_ratio: 0.34, method: "fill-ratio heuristic" },
  nutrition: { grams: 150, calories: 399 },
};

export function jsonResponse(body, status = 200) {
  return Promise.resolve(new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } }));
}

// Routes fetch calls by URL so a test only has to describe the responses it cares about.
export function mockFetch(routes) {
  return vi.spyOn(globalThis, "fetch").mockImplementation((url, options = {}) => {
    const key = `${options.method ?? "GET"} ${String(url).split("?")[0]}`;
    const handler = routes[key];
    if (!handler) return jsonResponse({ detail: `no mock for ${key}` }, 404);
    return handler(url, options);
  });
}
